"""Bounded B3 probes. Use lcbr_b3.py check or preflight. Never enter an epoch loop."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from lcbr_b3_init import BASE_YAML, MODEL_YAML, B3Trainer, audit_optimizer, model_hash, verify_backbone, verify_student
from c19_lif_v1_cutoff import fusion_accepted
from c19_lif_v1_data import real_batch
from c19_lif_v1_diagnostic import align_to_ids, fusion_protocol, selection_report
from c19_lif_v1_probe import capture
from init_c19_lif_v1 import require, verify_model
from ultralytics import RTDETR
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.files import WorkingDirectory
from ultralytics.utils.torch_utils import TORCH_2_4


def sizes(module):
    params = list(module.parameters())
    buffers = list(module.buffers())
    return dict(total=sum(p.numel() for p in params), trainable=sum(p.numel() for p in params if p.requires_grad),
                tensors=len(params), buffers=len(buffers), buffer_elements=sum(b.numel() for b in buffers))


def inventory(model, fused):
    """Measure the live module tree, including requires_grad after native inference fusion."""
    net = model.model
    backbone = net[0]
    stages = {name: sizes(m) for name, m in backbone.named_children()}
    layers = [dict(index=m.i, module=type(m).__name__, **sizes(m)) for m in net]
    units = {name: sizes(m) for name, m in backbone.named_modules() if isinstance(m, Conv)}
    total, body = sizes(model), sizes(backbone)
    proj = sum(net[i].conv.weight.numel() for i in (4, 8, 13))
    common = total["total"] - body["total"] - proj
    counts = (body["total"], proj, common, total["total"])
    expected = (2475504, 110592, 8515621, 11101717) if fused else (2490960, 110592, 8720421, 11321973)
    require(counts == expected, f"Parameters (body, projections, shared, full): {counts} != {expected}")
    require(len(units) == 44 and sum(row["total"] for row in units.values()) == body["total"],
            "Extra or missing backbone parameters")
    if not fused:
        require(total["tensors"] == 408 and total["buffers"] == 270 and total["trainable"] == total["total"],
                f"Unexpected trainable/state inventory: {total}")
    endpoints = [sum(stages[n]["total"] for n in ["stem", "stage1", "stage2", "stage3", "stage4"][:i])
                 for i in (3, 4, 5)]
    if not fused:
        require(endpoints == [101136, 698304, 2490960], f"Unexpected body subtotals: {endpoints}")
    bn = [name for name, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    require(sum(name.startswith("model.0.") for name in bn) == (0 if fused else 44), "Backbone BN count")
    require("model.16.bn" in bn, "LIF-Down pre-sum BN disappeared")
    return dict(**total, backbone=body["total"], backbone_stats=body, through_p345=endpoints, projection_kernels=proj,
                common=common, bn=bn, layers=layers, backbone_stages=stages, backbone_units=units)


@torch.no_grad()
def complexity(model):
    """Measure one actual fused 640 forward, cross-checking each THOP conv rule against its output size."""
    import thop

    require(thop.__version__ == "2.1.6", f"Expected ultralytics-thop==2.1.6, found {thop.__version__}")
    verify_student(model)
    before = inventory(model, False)
    fused = deepcopy(model).cpu().float().eval().fuse(verbose=False)
    after = inventory(fused, True)
    image = torch.zeros(1, 3, 640, 640)
    observed = {}

    def conv_macs(name):
        def record(layer, inputs, output):
            require(layer.bias is not None and name not in observed, f"Unfused or reused convolution {name}")
            observed[name] = output.numel() * layer.weight[0].numel()
        return record

    handles = [m.register_forward_hook(conv_macs(name)) for name, m in fused.model[0].named_modules()
               if isinstance(m, nn.Conv2d)]
    try:
        macs, params, tree = thop.profile(fused, inputs=(image,), verbose=False, ret_layer_info=True)
    finally:
        for handle in handles:
            handle.remove()
    require(params == after["total"] and len(observed) == len(handles) == 44, "Incomplete THOP profile")
    body_macs, _, body_tree = tree["model"][2]["0"]
    for name, expected in observed.items():
        children = body_tree
        for key in name.split("."):
            measured, _, children = children[key]
        require(measured == expected, f"THOP {name} expected {expected} MACs, got {measured}")
    require(body_macs == sum(observed.values()), "Unexpected leaf coverage in THOP")
    after.update(macs=macs, gflops=2 * macs / 1e9, backbone_macs=body_macs, backbone_gflops=2 * body_macs / 1e9,
                 backbone_conv_macs=observed)
    return dict(nc=1, input=list(image.shape), dtype="FP32", ultralytics_thop=thop.__version__, thop_file=thop.__file__,
                unfused=before, fused=after,
                scope="2 x module-hook MACs. Functional ops including grid_sample, attention arithmetic, "
                      "Haar, concatenation, interpolation and residual additions may be omitted.")


def shape(value):
    return list(value.shape) if isinstance(value, torch.Tensor) else [shape(t) for t in value]


def check_blocks(backbone, taps):
    """Follow actual feature objects through the prescribed Conv-S stages, checking every shortcut."""
    info = verify_backbone(backbone)
    require(not any(isinstance(m, (nn.Linear, nn.MaxPool2d, nn.AdaptiveAvgPool2d))
                    or type(m).__name__ in {"BasicBlock", "Blocks", "ConvNormLayer"}
                    for m in backbone.modules()), "Unexpected R18 or classifier")
    for m in backbone.modules():
        if isinstance(m, nn.BatchNorm2d):
            require(torch.all(m.weight == 1) and torch.all(m.bias == 0), "Changed backbone BN init")

    def chain(name, x, c1, c2, k, width):
        if k == 0:
            require(type(backbone.get_submodule(name)) is nn.Identity, f"Unexpected operator at {name}")
            return x
        args, y = taps[name]
        conv = backbone.get_submodule(name).conv
        require(args[0] is x and x.shape[1] == conv.in_channels == c1 and conv.out_channels == c2
                and conv.kernel_size == (k, k) and y.shape == (1, c2, width, width), f"Wrong operator at {name}")
        return y

    x = taps[0][0][0]
    for spec in (("stem", 3, 48, 3, 320), ("stage1.0", 48, 48, 3, 160), ("stage1.1", 48, 48, 1, 160),
                 ("stage2.0", 48, 144, 3, 80), ("stage2.1", 144, 96, 1, 80)):
        x = chain(spec[0], x, *spec[1:])
    require(x is taps[1][1], "P3 did not use the last Stage 2 output")
    # (expanded channels, pre-expansion DW kernel, middle DW kernel)
    s3 = [(288, 5, 5)] + [(288, 0, 3)] * 4 + [(576, 3, 0)]
    s4 = [(864, 3, 3), (768, 5, 5), (768, 0, 5), (576, 0, 5), (768, 0, 3), (768, 0, 3)]
    blocks = []
    for stage, specs, c2, w in ((3, s3, 144, 40), (4, s4, 192, 20)):
        for j, (hidden, k1, k2) in enumerate(specs):
            name = f"stage{stage}.{j}"
            args, y = taps[name]
            c1 = x.shape[1]
            width = w if j else 2 * w
            z = chain(name + ".start_dw", x, c1, c1, k1, width)
            expanded = chain(name + ".expand", z, c1, hidden, 1, width)
            z = chain(name + ".middle_dw", expanded, hidden, hidden, k2, w)
            z = chain(name + ".project", z, hidden, c2, 1, w)
            require(args[0] is x and backbone.get_submodule(name).use_residual == (j != 0)
                    and torch.equal(y, z + x if j else z), f"Wrong UIB residual at {name}")
            blocks.append(dict(name=name, input=shape(x), expand=shape(expanded), output=shape(y),
                               k1=k1, k2=k2, residual=j != 0))
            x = y
        require(x is taps[stage - 1][1], f"Wrong endpoint for Stage {stage}")
    return dict(**info, plain=5, uib=blocks, start_dw=sum(b["k1"] > 0 for b in blocks),
                middle_dw=sum(b["k2"] > 0 for b in blocks), residuals=sum(b["residual"] for b in blocks),
                uib_pointwise=len(blocks) * 2)


@torch.no_grad()
def trace_graph(model, image, student):
    """Hook both native detectors and follow tensor identity through all merges and CBR."""
    net, taps, handles = model.model, {}, []
    head = net[-1]

    def observe(key, module):
        def save(module, args, result):
            require(key not in taps, f"Repeated forward: {key}")
            taps[key] = (args, result)
        handles.append(module.register_forward_hook(save))

    for layer in net:
        observe(layer.i, layer)
    if student:
        for name, module in net[0].named_modules():
            if type(module) is Conv or type(module).__name__ == "MobileNetV4UIB":
                observe(name, module)
    observe("cbr", head.cbr)
    try:
        prediction, records = capture(model, image)
    finally:
        for handle in handles:
            handle.remove()

    aifi = net[5 if student else 9]
    require(aifi.fc1.out_features == 1024 and aifi.ma.num_heads == 8, "AIFI changed")
    for layer in head.decoder.layers:
        require(layer.self_attn.num_heads == layer.cross_attn.n_heads == 8 and layer.cross_attn.n_points == 4,
                "Decoder attention changed")
    for index, width in zip(head.f, (80, 40, 20)):
        require(taps[index][1].shape == (1, 256, width, width), f"Decoder scale {index} changed")
    fine = head.f[0]
    require(taps["cbr"][0][0] is taps[fine][1] is taps[fine + 1][0][0], "CBR/LIF expected fused P3")
    require(torch.equal(records["lif_conv"] + records["lif_residual"], records["lif_pre_bn"]), "LIF pre-BN")
    require(prediction[0].shape == (1, 300, 5) and torch.isfinite(prediction[0]).all(), "Invalid eval prediction")
    rows = []
    cache = []
    for layer in net:
        i = layer.i
        args, out = taps[i]
        sources = layer.f if isinstance(layer.f, list) else [layer.f]
        tensors = args[0] if isinstance(layer.f, list) else [args[0]]
        require(len(tensors) == len(sources), f"Wrong arity at {i}")
        for src, value in zip(sources, tensors):
            token = (i + src) if src < 0 else src
            if src != -1:
                cache.append(token)
            require(value is (image if token < 0 else taps[token][1]), f"Wrong source {src} at {i}")
        rows.append(dict(index=i, source=layer.f, module=type(layer).__name__, parameters=sizes(layer)["total"],
                         input=shape(args[0]), output=shape(out[0] if layer is head else out)))
    require(model.save == sorted(cache), "Model caching does not match edges")
    graph = dict(layers=rows, cache=model.save, cbr_inputs=shape(taps["cbr"][0]), cbr_output=shape(records["cbr_after"]),
                 cbr_final_query_and_box=True, lif_pre_bn=True)
    if student:
        graph["blocks"] = check_blocks(net[0], taps)
    return graph


def loss_steps(trainer, batch, amp):
    """Exercise native matching, losses and Trainer.optimizer_step without constructing an epoch loop."""
    model = trainer.model.train()
    trainer.ema = None
    trainer.optimizer = trainer.build_optimizer(model, name="AdamW", lr=0.0005, momentum=0.937, decay=0.0001)
    coverage = audit_optimizer(model, trainer.optimizer)
    trainer.scaler = (torch.amp.GradScaler("cuda", enabled=amp, init_scale=128) if TORCH_2_4
                      else torch.cuda.amp.GradScaler(enabled=amp, init_scale=128))
    net = model.model
    lif, cbr = net[16], net[-1].cbr
    monitored = dict(stem=net[0].stem.conv.weight, lif_output=lif.O_proj.weight, cbr_output=cbr.offset_out.weight,
                     lif_input=lif.B_proj.weight, cbr_input=cbr.p3_proj.weight, proj3=net[13].conv.weight,
                     proj4=net[8].conv.weight, proj5=net[4].conv.weight)
    monitored.update({name: m.weight for name, m in net[0].named_modules()
                      if isinstance(m, nn.Conv2d) and m.groups > 1})
    model.criterion = model.init_criterion()
    parts = {}

    def record(module, args, out):
        parts.update({k: float(v.detach()) for k, v in out.items()})

    handle = model.criterion.register_forward_hook(record)
    steps = []
    for i in range(2):
        before = {k: p.detach().clone() for k, p in monitored.items()}
        with torch.autocast(device_type=batch["img"].device.type, enabled=amp):
            loss, displayed = model(batch)
        require(torch.isfinite(loss) and displayed.shape == (3,) and parts["loss_class_aux"] > 0
                and parts["loss_class_dn"] > 0, "Invalid loss or missing auxiliary/denoising supervision")
        trainer.scaler.scale(loss).backward()
        scale = trainer.scaler.get_scale()
        missing = [k for k, p in model.named_parameters() if p.grad is None]
        require(not missing, f"Disconnected gradient: {missing}")
        norm = torch.stack([p.grad.norm() for p in model.parameters()]).norm() / scale
        require(torch.isfinite(norm), "Nonfinite train gradient")
        gradients = {k: float(p.grad.norm()) / scale for k, p in monitored.items()}
        trainer.optimizer_step()
        updates = {k: float((p.detach() - before[k]).abs().max()) for k, p in monitored.items()}
        for name, value in gradients.items():
            if i == 0 and name in ("lif_input", "cbr_input"):
                require(value == 0, f"Expected initial zero from zero output at {name}")
            else:
                require(value > 0 and updates[name] > 0, f"Missing gradient or update at {name}")
        steps.append(dict(loss=float(loss.detach()), parts=parts.copy(), gradient_norm=float(norm),
                          gradients=gradients, max_updates=updates, missing_gradients=missing, scale=scale))
    handle.remove()
    require(len(trainer.optimizer.state) == coverage["covered"]
            and all(s["step"].item() == 2 for s in trainer.optimizer.state.values()), "Incomplete AdamW updates")

    # Empty-target regressions are always FP32 and never step the optimizer.
    edge_cases = {}
    indices = batch["batch_idx"]
    for kind, mask in (("all_empty", indices < 0), ("mixed", indices == indices[0])):
        trainer.optimizer.zero_grad(set_to_none=True)
        fixture = {k: v if k == "img" else v[mask] for k, v in batch.items()}
        loss, _ = model(fixture)
        require(torch.isfinite(loss), f"Nonfinite {kind} loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        edge_cases[kind] = dict(loss=float(loss.detach()), targets=int(mask.sum()), gradient_norm=float(norm))
    return dict(steps=steps, optimizer=coverage, input=shape(batch["img"]), targets=len(batch["cls"]),
                edge_cases_fp32=edge_cases, matcher=type(model.criterion.matcher).__name__)


@torch.no_grad()
def initial_fusion(model, image):
    """Measure raw cold-start numerics separately from the post-update full fusion protocol.

    Unit-variance BN buffers are uncalibrated at step zero. Record intermediate drift,
    require the same selected IDs and check the aligned predictions at the original FP32 bounds.
    """
    _, a = capture(model, image)
    _, b = capture(deepcopy(model).fuse(verbose=False), image)
    selection = selection_report(a, b)
    row = selection["images"][0]
    require(row["common_count"] == 300, f"Initial fusion changed the Top-K set: {row}")
    aligned = align_to_ids(a, b)
    diagnostics = {}
    for name in ("encoder_features", "candidate_scores", "boxes", "scores"):
        x, y = a[name], aligned[name]
        require(torch.isfinite(x).all() and torch.isfinite(y).all(), f"Nonfinite {name}")
        mismatch = ~torch.isclose(x, y, atol=2e-5, rtol=2e-4)
        diagnostics[name] = dict(peak=float(x.abs().max()), max_abs_error=float((x - y).abs().max()),
                                 outside_tolerance=int(mismatch.sum()), elements=x.numel())
        if name in ("boxes", "scores"):
            require(not mismatch.any(), f"Cold-start prediction drift: {diagnostics[name]}")
    return dict(selection=selection["kind"], changed_positions=row["changed_positions"],
                common_count=row["common_count"], tensors=diagnostics)


def check_reference_mask(records):
    """Validate the decoder's +inf logits against native gather IDs, before comparing any finite values."""
    ids = records["candidate_indices"]
    invalid = ~records["valid_mask"].squeeze(-1)
    selected = invalid.expand(ids.size(0), -1).gather(1, ids)
    for key, mask in (("anchors", invalid), ("selected_anchors", selected), ("reference_boxes", selected)):
        values = records[key]
        require(torch.equal(torch.isposinf(values), mask.unsqueeze(-1).expand_as(values))
                and not (values.isnan() | values.isneginf()).any(), f"Unexpected nonfinite {key}")
    delta = records["selected_bbox_delta"]
    require(torch.isfinite(delta).all() and torch.equal(records["reference_boxes"], records["selected_anchors"] + delta),
            "Invalid reference deltas")
    return sorted(ids[selected].tolist())


@torch.no_grad()
def reload_and_fuse(source, image, folder):
    """Test the actual two-update model with nonzero LIF and CBR, including its accumulated BN statistics."""
    model = deepcopy(source).eval()
    require(all(torch.count_nonzero(p) for p in (model.model[16].O_proj.weight, model.model[-1].cbr.offset_out.weight)),
            "Fusion fixture missing nonzero LIF/CBR")
    del model.criterion
    checkpoint = folder / "probe.pt"
    torch.save(dict(model=model.cpu(), epoch=-1, train_args=dict(task="detect")), checkpoint)
    # Use a relative name. The legacy loader strips apostrophes in Windows user paths.
    with WorkingDirectory(folder):
        restored = RTDETR(checkpoint.name).model.eval()
    verify_student(restored)
    state = restored.state_dict()
    require(state.keys() == model.state_dict().keys() and all(torch.equal(v, state[k]) for k, v in model.state_dict().items()),
            "Roundtrip changed state")
    model.to(image.device)
    restored.to(image.device)
    torch.testing.assert_close(model(image)[0], restored(image)[0], atol=0, rtol=0)
    fused = restored.fuse(verbose=False)
    device = image.device.type
    masked_ids = []

    def audited_capture(*args, **kwargs):
        # The baseline comparator accepts +inf for anchors but not for their pre-sigmoid
        # sum with finite deltas. Check that exact sentinel separately by candidate ID.
        # Only the recorded copy gets a finite placeholder. The decoder, predictions,
        # anchors, deltas, native Top-K and replay inputs remain bit-for-bit untouched.
        prediction, records = capture(*args, **kwargs)
        masked_ids.append(check_reference_mask(records))
        refs = records["reference_boxes"]
        return prediction, dict(records, reference_boxes=refs.masked_fill(refs.isposinf(), 0))

    with patch("c19_lif_v1_probe.capture", audited_capture):
        report = fusion_protocol(model, fused, image, folder / "fusion", device)
    topk = report["selection"]["images"][0]
    require(len(masked_ids) == 4 and all(row == masked_ids[0] for row in masked_ids),
            f"Different masked IDs in fusion/replay: {report['selection']['kind']}, "
            f"{topk['common_count']}/300 in common, cutoff {topk['cutoff_a']} vs {topk['cutoff_b']}")
    require(fusion_accepted(report, device, "fp32"), f"Fusion blocked: {report['review']}")
    return dict(status=report["status"], reload_exact=True, input=list(image.shape),
                masked_reference_ids=masked_ids[0], masked_reference_passes=len(masked_ids),
                invariants=report["fusion_invariants"], selection=report["selection"]["kind"],
                changed_positions=topk["changed_positions"], common_count=topk["common_count"],
                cutoff_before=topk["cutoff_a"], cutoff_after=topk["cutoff_b"],
                aligned_class_max_error=report["common_id_alignment"]["scores"]["max_abs_error"],
                tolerances=report["tolerances"], aligned_box_max_error=report["common_id_alignment"]["boxes"]["max_abs_error"],
                fixed_query_max_errors={k: v["max_abs_error"] for k, v in report["fixed_query_replay"].items()})


def _run(device, dataset):
    torch.manual_seed(42)
    image = torch.rand(1, 3, 640, 640, device=device)
    base = RTDETRDetectionModel(str(BASE_YAML), nc=1, verbose=False)
    verify_model(base, zero=True)
    regression = trace_graph(base.to(device).eval(), image, student=False)
    regression["unfused"] = sizes(base)
    regression["fused"] = sizes(base.fuse(verbose=False))
    require(regression["fused"]["total"] == 19944965, "Changed baseline fusion")
    del base

    trainer = B3Trainer.__new__(B3Trainer)
    trainer.args = SimpleNamespace(pretrained=False, warmup_bias_lr=0.1, lr0=0.0005, weight_decay=0.0001)
    trainer.data = dict(nc=1, channels=3)
    trainer.resume = False
    trainer.model = str(MODEL_YAML)
    trainer.setup_model()
    model = trainer.model
    initial = trainer.init_report["model_sha256"]
    stats = complexity(model)
    graph = trace_graph(model.to(device).eval(), image, student=True)
    with torch.random.fork_rng():
        initial_errors = initial_fusion(model, image)
    if dataset is None:
        samples = []
        batch = dict(img=torch.rand(2, 3, 640, 640), cls=torch.zeros(3, 1), batch_idx=torch.tensor([0, 1, 1]),
                     bboxes=torch.tensor([[0.2, 0.5, 0.1, 0.6], [0.5, 0.3, 0.4, 0.1], [0.8, 0.7, 0.1, 0.2]]))
    else:
        batch, samples = real_batch(Path(dataset), size=640, count=2)
    require(len(batch["cls"]) > 0 and torch.all(batch["cls"] == 0), "Need a nonempty single-class train batch")
    batch = {k: v.to(device) for k, v in batch.items()}
    results = {}
    for amp in ([False, True] if device.type == "cuda" else [False]):
        trainer.model = deepcopy(model)
        results["amp" if amp else "fp32"] = loss_steps(trainer, batch, amp)
        if not amp:
            with TemporaryDirectory(prefix="lcbr_b3_checks_") as folder:
                fusion = reload_and_fuse(trainer.model, image, Path(folder))
            fusion["cold_start"] = initial_errors
    require(model_hash(model) == initial, "Probe modified student state")
    return dict(status="PASSED", device=str(device), base_parameters=regression["unfused"]["total"],
                baseline=regression, complexity=stats, topology=graph, samples=samples, fp32=results["fp32"],
                amp=results.get("amp", "NOT_RUN_CPU"), fusion=fusion, initial_sha256=initial)


def run_checks(device="cpu", dataset=None):
    """Isolate FP32 settings and RNG from capacity and training jobs."""
    device = torch.device(device)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.random.fork_rng():
            return _run(device, dataset)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
