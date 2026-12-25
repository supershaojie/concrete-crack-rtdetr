"""Bounded B1 checks on disposable models, synthetic inputs and temporary checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from b1_init import BASE_MODEL, MODEL, B1Trainer, build_model, check_optimizer, local_asset
from c19_lif_v1_cutoff import fusion_accepted
from c19_lif_v1_diagnostic import align_to_ids, compare_records, fusion_protocol, schema, selection_report
from c19_lif_v1_probe import capture
from ultralytics.nn.tasks import RTDETRDetectionModel, load_checkpoint


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _assert_exact(left, right):
    a, b = left.state_dict(), right.state_dict()
    _require(a.keys() == b.keys(), "State key mismatch")
    for name, value in a.items():
        _require(torch.equal(value.cpu(), b[name].cpu()), f"State mismatch: {name}")
    return len(a)


def _trainer(folder):
    # Exercise the training entry point's real model and optimizer factories.
    # Skip __init__ to avoid dataset scans and writes to any real run.
    trainer = B1Trainer.__new__(B1Trainer)
    trainer.args = SimpleNamespace(model=str(MODEL), pretrained=False, resume=False, seed=42,
                                   optimizer="AdamW", lr0=0.0005, momentum=0.937, weight_decay=0.0001)
    trainer.data = dict(nc=1, channels=3, names={0: "crack"})
    trainer.save_dir = folder
    return trainer


def _topology(model):
    layers = model.model
    _require(len(layers) == 24 and model.nc == 1, "Wrong B1 layer count or class count")
    _require(type(layers[0]).__name__ == "StarNetStem", "Wrong B1 stem")
    _require(all(type(m).__name__ == "StarNetStage" for m in layers[1:5]), "Wrong StarNet stages")
    backbone = layers[:5]
    depths = [len(m.blocks) for m in layers[1:5]]
    _require(depths == [1, 1, 3, 1], "S050 depth mismatch")
    _require(not any(isinstance(m, (nn.Linear, nn.AdaptiveAvgPool2d)) or
                     type(m).__name__ in {"BasicBlock", "Blocks", "ConvNormLayer"} for m in backbone.modules()),
             "Unexpected classifier or R18 layer")
    _require(isinstance(layers[0].act, nn.ReLU6) and layers[0].conv.stride == (2, 2), "Wrong S050 stem")
    _require(all(m.bias is not None for m in backbone.modules() if isinstance(m, nn.Conv2d)), "Missing S050 bias")
    for stage in layers[1:5]:
        _require(stage.downsample.conv.stride == (2, 2), "Wrong S050 downsampling")
        for block in stage.blocks:
            _require(isinstance(block.act, nn.ReLU6) and isinstance(block.drop_path, nn.Identity), "Block drift")
            for conv in (block.dwconv.conv, block.dwconv2):
                _require(conv.groups == conv.in_channels == conv.out_channels and conv.kernel_size == (7, 7),
                         "Expected two 7x7 depthwise convolutions")
            _require(block.f1.out_channels == block.f2.out_channels == 3 * block.f1.in_channels,
                     "S050 expansion mismatch")
    _require(sum(p.numel() for p in backbone.parameters() if p.requires_grad) == 413472,
             "Unexpected trainable backbone size")
    for i, source, channels in [(14, 2, 32), (9, 3, 64), (5, -1, 128)]:
        layer = layers[i]
        _require(layer.f == source and list(layer.conv.weight.shape) == [256, channels, 1, 1],
                 f"Projection {i} drift")
    _require((layers[6].fc1.out_features, layers[6].ma.num_heads) == (1024, 8), "AIFI drift")
    _require([m.i for m in layers if type(m).__name__ == "LIFDown"] == [17], "LIF topology drift")
    _require(type(layers[20]).__name__ == "Conv" and layers[20].conv.stride == (2, 2), "P4-P5 drift")
    head = layers[-1]
    _require(head.f == [16, 19, 22] and head.nc == 1 and head.num_queries == 300, "Decoder input drift")
    _require(len(head.decoder.layers) == 3 and all(
        (m.self_attn.num_heads, m.cross_attn.n_heads, m.cross_attn.n_points) == (8, 8, 4)
        for m in head.decoder.layers
    ), "Decoder depth, heads or sampling points changed")
    for weight in (layers[17].O_proj.weight, head.cbr.offset_out.weight, head.cbr.offset_out.bias):
        _require(torch.count_nonzero(weight) == 0, "LIF/CBR zero initialization lost")
    return depths


@torch.no_grad()
def _trace(model, image):
    rows = []

    def record(module, args, output):
        inputs = args[0] if isinstance(args[0], list) else [args[0]]
        value = output[0] if isinstance(output, tuple) else output
        rows.append(dict(index=module.i, source=module.f, type=type(module).__name__,
                         inputs=[list(x.shape) for x in inputs], output=list(value.shape),
                         params=sum(p.numel() for p in module.parameters())))

    model.eval()
    handles = [m.register_forward_hook(record) for m in model.model]
    try:
        prediction, taps = capture(model, image)
    finally:
        for handle in handles:
            handle.remove()
    _require([r["index"] for r in rows] == list(range(len(model.model))), "Skipped or repeated model layer")
    _require(list(prediction[0].shape) == [1, 300, 5] and torch.isfinite(prediction[0]).all(), "Bad FP32 output")
    _require(torch.equal(taps["lif_pre_bn"], taps["lif_conv"] + taps["lif_residual"]), "LIF pre-BN sum lost")
    _require(torch.equal(taps["cbr_p3"], taps["scale_0"]) and torch.equal(taps["cbr_query"], taps["query_layer_2"])
             and torch.equal(taps["cbr_before"], taps["raw_boxes"][-1]), "Incorrect CBR inputs")
    return rows, {k: list(taps[k].shape) for k in ("lif_input", "lif_pre_bn", "lif_post_bn", "cbr_p3",
                                                   "cbr_query", "cbr_before", "cbr_after")}


def _compare_topology(base, student):
    _require(sum(row["params"] for row in base) == 20149765, "Original model parameter count changed")
    for i, (channels, size) in enumerate(((32, 320), (16, 160), (32, 80), (64, 40), (128, 20))):
        _require(student[i]["output"] == [1, channels, size, size], f"Wrong S050 shape at {i}")
    _require(student[-1]["inputs"] == [[1, 256, side, side] for side in (80, 40, 20)], "Decoder shapes changed")

    def remap(index):
        return index - 3 if index >= 0 else index

    for old, new in zip(base[8:], student[5:]):
        source = old["source"]
        source = [remap(i) for i in source] if isinstance(source, list) else remap(source)
        _require(new["source"] == source and new["type"] == old["type"] and new["output"] == old["output"],
                 f"Unexpected change at original layer {old['index']}")


def _optimizer(trainer, model):
    return trainer.build_optimizer(model, name="AdamW", lr=0.0005, momentum=0.937, decay=0.0001)


def _steps(trainer, model, device, amp):
    model.train()
    opt = _optimizer(trainer, model)
    coverage = check_optimizer(model, opt)
    # Only the temporary smoke test uses a low initial loss scale.
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=16.0)
    else:  # torch 2.1
        scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=16.0)
    batch = dict(img=torch.rand(2, 3, 640, 640, device=device), batch_idx=torch.tensor([0, 1, 1], device=device),
                 cls=torch.zeros(3, 1, device=device),
                 bboxes=torch.tensor([[0.48, 0.52, 0.25, 0.09], [0.3, 0.25, 0.1, 0.31],
                                      [0.72, 0.65, 0.34, 0.14]], device=device))
    stem = model.model[0].conv.weight
    lif, cbr = model.model[17], model.model[-1].cbr
    watched = dict(stem=stem, lif_out=lif.O_proj.weight, cbr_out=cbr.offset_out.weight,
                   lif_in=lif.B_proj.weight, cbr_in=cbr.p3_proj.weight)
    model.criterion = model.init_criterion()
    _require(type(model.criterion.matcher).__name__ == "HungarianMatcher", "Matcher drift")
    expected = {f"loss_{key}{suffix}" for key in ("class", "bbox", "giou") for suffix in ("", "_aux", "_dn", "_aux_dn")}
    rows = []
    terms = {}

    def losses(module, args, output):
        terms.update({name: float(value.detach()) for name, value in output.items()})

    handle = model.criterion.register_forward_hook(losses)
    try:
        for i in range(2):
            opt.zero_grad(set_to_none=True)
            terms.clear()
            before = stem.detach().clone()
            with torch.autocast(device_type=device.type, enabled=amp):
                total, _ = model.loss(batch)
            _require(torch.isfinite(total) and set(terms) == expected and terms["loss_bbox_dn"] > 0,
                     "Missing auxiliary/DN supervision or non-finite loss")
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
            _require(not missing, f"Disconnected parameters: {missing}")
            norms = {name: float(p.grad.norm()) for name, p in watched.items()}
            _require(all(norms[k] > 0 for k in ("stem", "lif_out", "cbr_out")), "Missing gradient")
            for k in ("lif_in", "cbr_in"):
                _require((norms[k] == 0) if i == 0 else (norms[k] > 0), f"{k} gradient at step {i+1}")
            grad = nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
            delta = float((stem.detach() - before).abs().max())
            _require(delta > 0 and torch.isfinite(stem).all(), "Backbone not updated")
            rows.append(dict(loss=float(total.detach()), terms=terms.copy(), grad_norms=norms,
                             global_grad_norm=float(grad), max_stem_update=delta))
    finally:
        handle.remove()
    opt.zero_grad(set_to_none=True)
    empty = {k: v[:0] if k != "img" else v for k, v in batch.items()}
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=amp):
        loss, _ = model.loss(empty)
    _require(torch.isfinite(loss), "Non-finite empty GT loss")
    return dict(batch=2, imgsz=640, device=str(device), amp=amp, optimizer=coverage, steps=rows,
                smoke_initial_scale=16.0 if amp else None, empty_gt_loss=float(loss))


def _compare_640(a, b, device, stage):
    # At 640, RT-DETR masks P3 border anchors with +inf. The native probe
    # checks delta + anchor == reference. Check those logits against the
    # actual gathered validity mask, including sign, before comparing them.
    for taps in (a, b):
        valid = taps["valid_mask"].squeeze(-1).gather(1, taps["candidate_indices"])
        masked = (~valid).unsqueeze(-1).expand_as(taps["reference_boxes"])
        for key in ("reference_boxes", "selected_anchors"):
            _require(torch.equal(torch.isposinf(taps[key]), masked) and torch.isfinite(taps[key][~masked]).all(),
                     f"Unexpected nonfinite {key} in {stage}")
    torch.testing.assert_close(a["reference_boxes"], b["reference_boxes"], atol=2e-5, rtol=2e-4)
    keys = [k for k in schema(a) if k != "reference_boxes"]
    rows = compare_records(a, b, 2e-5, 2e-4, stage=stage, device=device, keys=keys)
    return dict(masked_queries=int((~valid).sum()), tensors=len(rows) + 1,
                boxes_max_abs=rows["boxes"]["max_abs_error"], logits_max_abs=rows["scores"]["max_abs_error"])


def _fusion_640(model, fused, image):
    _, a = capture(model, image)
    _, b = capture(fused, image)
    selection = selection_report(a, b)
    row = selection["images"][0]
    _require(row["cutoff_a"]["native_order_valid"] and row["cutoff_b"]["native_order_valid"], "Invalid native Top-K")
    _require(selection["kind"] != "SET_DRIFT", f"FP32 candidate set changed: {row['a_only']} vs {row['b_only']}")
    natural = _compare_640(a, align_to_ids(a, b), image.device.type, "640.aligned")
    ids = a["candidate_indices"]
    del a, b
    _, left = capture(model, image, fixed_ids=ids)
    _, right = capture(fused, image, fixed_ids=ids)
    replay = _compare_640(left, right, image.device.type, "640.replay")
    return dict(selection=selection["kind"], cutoff=row, aligned=natural, fixed_query_replay=replay)


@torch.no_grad()
def _reload_and_fuse(model, image, folder):
    model.eval()
    before = model(image)[0]
    path = folder / "probe.pt"
    torch.save(dict(model=model, train_args=dict(task="detect"), epoch=-1), path)
    with patch("ultralytics.utils.downloads.attempt_download_asset", local_asset):
        loaded, _ = load_checkpoint(str(path), device=image.device, fuse=False)
    exact = _assert_exact(model, loaded)
    torch.testing.assert_close(loaded(image)[0], before, atol=0, rtol=0)

    # Compare updated, nonzero LIF/CBR branches. Only the tensor-level protocol
    # is reused: no historical checkout, fixed C2 state counts or half exception.
    _require(torch.count_nonzero(loaded.model[17].O_proj.weight) and
             torch.count_nonzero(loaded.model[-1].cbr.offset_out.weight), "Inactive LIF/CBR after update")
    fused = deepcopy(loaded).fuse(verbose=False)
    _require(not any(isinstance(m, nn.BatchNorm2d) for m in fused.model[:5].modules()), "Unfused S050 BN")
    full_size = _fusion_640(loaded, fused, image)
    # Also run the unmodified C19 protocol at its original rectangular size.
    probe = image[:, :, :160, :192].contiguous()
    report = fusion_protocol(loaded, fused, probe, folder / "fp32", image.device.type, "fp32")
    _require(fusion_accepted(report, image.device.type, "fp32"), f"FP32 fusion blocked: {report['review']}")
    return dict(reload_states_exact=exact, reload_predictions_exact=True, fusion_640=full_size, fusion=report)


@contextmanager
def _fp32():
    """Disable TF32 for equivalence checks only. Restore the caller's math and CPU thread settings."""
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    settings = matmul.allow_tf32, cudnn.allow_tf32, torch.get_num_threads()
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = False
        torch.set_num_threads(4)
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32, threads = settings
        torch.set_num_threads(threads)


def run_checks(device="cpu"):
    """Verify the full YAML, Trainer rebuild, gradients, reload and candidate-aware FP32 fusion."""
    device = torch.device(device)
    with _fp32(), TemporaryDirectory(prefix="lcbr_b1_") as tmp:
        folder = Path(tmp)
        torch.manual_seed(42)
        image = torch.rand(1, 3, 640, 640, device=device)
        base = RTDETRDetectionModel(str(BASE_MODEL), nc=1, verbose=False).to(device)
        original, _ = _trace(base, image)
        del base
        reference, _ = build_model()
        trainer = _trainer(folder)
        model = trainer.get_model(cfg=str(MODEL), weights=None, verbose=False)
        exact = _assert_exact(reference, model)
        del reference
        depths = _topology(model)
        model.to(device)
        layers, features = _trace(model, image)
        _compare_topology(original, layers)
        torch.manual_seed(42)
        loss = _steps(trainer, model, device, amp=False)
        checks = _reload_and_fuse(model, image, folder)
        return dict(status="PASSED", trainer_states_exact=exact, initialization=trainer.init_report,
                    original=original, layers=layers, depths=depths, features=features, training=loss, **checks)


def run_amp(device="cuda:0"):
    """Run a separate CUDA autocast/GradScaler smoke test without touching formal weights."""
    device = torch.device(device)
    _require(device.type == "cuda" and torch.cuda.is_available(), "CUDA required for B1 AMP smoke test")
    with TemporaryDirectory(prefix="lcbr_b1_amp_") as tmp:
        torch.cuda.reset_peak_memory_stats(device)
        trainer = _trainer(Path(tmp))
        model = trainer.get_model(cfg=str(MODEL), weights=None, verbose=False).to(device)
        torch.manual_seed(42)
        training = _steps(trainer, model, device, amp=True)
        return dict(status="PASSED", peak_allocated_bytes=torch.cuda.max_memory_allocated(device), training=training)
