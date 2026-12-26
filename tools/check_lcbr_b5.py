"""Bounded acceptance for LCBR B5 ConvNeXtV2-Atto ×0.8. No epoch loop or split evaluation."""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from lcbr_b5_init import BASE_YAML, MODEL_YAML, B5Trainer, audit_optimizer, build_student, model_hash, verify_student
from c19_lif_v1_cutoff import fusion_accepted
from c19_lif_v1_data import real_batch
from c19_lif_v1_diagnostic import fusion_protocol, restore_rng, rng_state
from c19_lif_v1_probe import capture
from init_c19_lif_v1 import require
from ultralytics import RTDETR
from ultralytics.nn.modules.convnextv2_atto import ConvNeXtV2AttoBackbone, ConvNeXtV2GRN, ConvNeXtV2LayerNorm
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.files import WorkingDirectory
from ultralytics.utils.torch_utils import TORCH_2_4


def count(module):
    return sum(p.numel() for p in module.parameters())


def counts(model):
    def trainable(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    return dict(total=count(model), trainable=trainable(model), backbone=count(model.model[0]),
                backbone_trainable=trainable(model.model[0]),
                bn=[k for k, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)])


@torch.no_grad()
def complexity(model):
    """Use the actual fused 640 forward for both THOP and an independent Conv/Linear count."""
    import thop

    require(thop.__version__ == "2.1.6", f"Expected ultralytics-thop==2.1.6, found {thop.__version__}")
    verify_student(model)
    require(not model.is_fused(), "Expected an unfused training model")
    before = counts(model)
    projections = sum(model.model[i].conv.weight.numel() for i in (4, 8, 13))
    require((before["backbone"], projections, before["total"]) == (2187168, 114688, 11022277),
            "Unfused B5 parameter count mismatch")
    fused = deepcopy(model).cpu().float().eval().fuse(verbose=False)
    require(fused.is_fused(), "B5 is_fused() failed to recognize deployment model")
    after = counts(fused)
    require((after["backbone"], after["total"]) == (2187168, 10817477) and hasattr(fused.model[16], "bn"),
            "Unexpected B5 fusion path")
    image = torch.zeros(1, 3, 640, 640)
    terms = {"Conv2d": [], "Linear": []}

    def tally(module, args, result):
        # Each output scalar contracts one weight row, including every NHWC spatial position.
        terms[type(module).__name__].append(result.numel() * module.weight[0].numel())

    hooks = [m.register_forward_hook(tally) for m in fused.model[0].modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        macs, reported = thop.profile(fused, inputs=(image,), verbose=False)
    finally:
        for hook in hooks:
            hook.remove()
    manual = {name: sum(values) for name, values in terms.items()}
    require([len(v) for v in terms.values()] == [16, 24] and sum(manual.values()) == 2903859200,
            f"Conv/Linear MAC mismatch: {manual}")
    return dict(nc=1, input=list(image.shape), dtype="FP32", ultralytics_thop=thop.__version__,
                unfused=before, projection_kernels=projections, backbone_macs=manual,
                fused=dict(after, macs=macs, gflops=2 * macs / 1e9, thop_parameter_estimate=reported),
                scope="2 × THOP module MACs. Functional attention, grid_sample, Haar, GRN, GELU, residuals "
                      "and parts of normalization may be omitted. Parameter counts use model.parameters().")


def compare_gradients(actual, expected, parameters):
    """Compare values and vector-Jacobian products with identical nonconstant upstream gradients."""
    vector = torch.randn_like(actual)
    left = (actual, *torch.autograd.grad(actual, parameters, vector))
    right = (expected, *torch.autograd.grad(expected, parameters, vector))
    for a, b in zip(left, right):
        require(torch.isfinite(a).all() and torch.isfinite(b).all(), "Nonfinite normalization value or gradient")
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    return [float((a.detach() - b.detach()).abs().max()) for a, b in zip(left, right)]


def normalization_checks(backbone):
    """Use CPU FP64 and isolated copies. Each column reports output, input gradient, then affine gradients."""
    stem = deepcopy(backbone.downsample_layers[0][1]).cpu().double()
    block = deepcopy(backbone.stages[0][0].norm).cpu().double()
    with torch.no_grad():
        stem.weight.normal_()
        stem.bias.normal_()
        block.load_state_dict(stem.state_dict(), strict=True)
    x = torch.randn(2, 32, 5, 9, dtype=torch.float64, requires_grad=True)
    ln = {}
    for layout, layer in (("NCHW", stem), ("NHWC", block)):
        y = layer(x) if layout == "NCHW" else layer(x.movedim(1, -1)).movedim(-1, 1)
        var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
        normalized = (x - mean) * torch.rsqrt(var + 1e-6)
        expected = normalized * layer.weight[:, None, None] + layer.bias[:, None, None]
        ln[layout] = compare_gradients(y, expected, (x, layer.weight, layer.bias))

    grn = deepcopy(backbone.stages[0][0].grn).cpu().double()
    z = torch.randn(2, 3, 5, grn.gamma.numel(), dtype=torch.float64)
    require(torch.equal(grn(z), z), "Initial GRN is not identity")
    with torch.no_grad():
        grn.gamma.uniform_(-0.4, 0.4)
        grn.beta.normal_()
    single_zero = z.clone()
    single_zero[..., 7] = 0
    disparate = z.clone()
    disparate[1] *= 1e6
    require(torch.equal(grn(disparate)[0], grn(z)[0]), "GRN coupled two samples")
    results = {}
    for case, values in (("normal", z), ("zero", z * 0), ("zero_channel", single_zero),
                         ("tiny", z * 1e-12), ("large", z * 1e6), ("disparate", disparate)):
        values.requires_grad_()
        # Independent scalar norms on flattened 2D slices, one sample and channel at a time.
        response = []
        for sample in values:
            norms = torch.stack([channel.flatten().norm() for channel in sample.unbind(-1)])
            response.append(norms / (norms.sum() / len(norms) + 1e-6))
        expected = values + grn.gamma * (values * torch.stack(response)[:, None, None, :]) + grn.beta
        results[case] = compare_gradients(grn(values), expected, (values, grn.gamma, grn.beta))
    return dict(dtype="FP64", atol=1e-10, rtol=1e-10, max_abs_columns=["y", "dx", "dweight/gamma", "dbias/beta"],
                ln=ln, grn=results, initial_identity=True, samples_independent=True)


@torch.no_grad()
def check_blocks(backbone):
    require((backbone.width_mult, backbone.drop_path_rate, backbone.dims, backbone.depths) ==
            (0.8, 0.0, (32, 64, 128, 256), (2, 2, 6, 2)), "Unexpected Atto variant")
    types = (nn.Conv2d, nn.Linear, nn.LayerNorm, ConvNeXtV2GRN, nn.GELU)
    modules = list(backbone.modules())
    inventory = {kind.__name__: sum(isinstance(m, kind) for m in modules) for kind in types}
    require(list(inventory.values()) == [16, 24, 16, 12, 12] and not list(backbone.buffers())
            and len(list(backbone.parameters())) == 136, "Backbone inventory changed")
    require(all(isinstance(m, types) for m in modules if not list(m.children())), "Unexpected backbone leaf")
    for m in modules:
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.LayerNorm)):
            require(m.bias is not None and not torch.count_nonzero(m.bias), "Missing or nonzero bias")
        if isinstance(m, nn.LayerNorm):
            require(m.eps == 1e-6 and torch.all(m.weight == 1), "Changed LayerNorm")
        if isinstance(m, ConvNeXtV2GRN):
            require(not torch.count_nonzero(m.gamma) and not torch.count_nonzero(m.beta), "Changed GRN init")
    stages = []
    for i, (c, depth) in enumerate(zip(backbone.dims, backbone.depths)):
        down, stage = backbone.downsample_layers[i], backbone.stages[i]
        conv, norm = (down[1], down[0]) if i else (down[0], down[1])
        k = 2 if i else 4
        require(len(down) == 2 and len(stage) == depth and conv.kernel_size == conv.stride == (k, k)
                and conv.padding == (0, 0) and conv.out_channels == c and conv.groups == 1
                and isinstance(norm, ConvNeXtV2LayerNorm), f"Stage {i + 1} entry changed")
        for original in stage:
            # Break the initial GRN identity on a copy so moving GRN before GELU is observable.
            block = deepcopy(original)
            block.grn.gamma.fill_(0.1)
            block.grn.beta.fill_(-0.05)
            dw = block.dwconv
            require(dw.weight.shape == (c, 1, 7, 7) and dw.groups == c and dw.stride == (1, 1)
                    and dw.padding == (3, 3) and dw.dilation == (1, 1) and block.pwconv1.weight.shape == (4 * c, c)
                    and block.pwconv2.weight.shape == (c, 4 * c) and block.act.approximate == "none"
                    and block.grn.gamma.shape == block.grn.beta.shape == (1, 1, 1, 4 * c)
                    and count(block) == 8 * c**2 + 65 * c, "Block structure changed")
            x = torch.randn(2, c, 5, 9, device=dw.weight.device)
            expanded = block.act(block.pwconv1(block.norm(dw(x).movedim(1, -1))))
            torch.testing.assert_close(block(x), x + block.pwconv2(block.grn(expanded)).movedim(-1, 1))
        stages.append(dict(channels=c, depth=depth, down=count(down), per_block=count(stage[0]),
                           parameters=count(down) + count(stage)))
    require([r["parameters"] for r in stages] == [22176, 82176, 869376, 1213440], "Stage counts changed")
    return dict(inventory=inventory, stages=stages, width_mult=backbone.width_mult, drop_path=backbone.drop_path_rate)


def shape(value):
    return list(value.shape) if isinstance(value, torch.Tensor) else [shape(t) for t in value]


@torch.no_grad()
def trace_graph(model, image):
    """Trace each actual edge, preserving the identity of residual outputs before transition norms."""
    net, taps, handles = model.model, {}, []
    backbone, head = net[0], net[-1]
    b5 = isinstance(backbone, ConvNeXtV2AttoBackbone)

    def observe(key, module):
        def save(module, args, result):
            require(key not in taps, f"Repeated forward: {key}")
            taps[key] = (args[0], result)

        handles.append(module.register_forward_hook(save))

    for layer in net:
        observe(layer.i, layer)
    if b5:
        for i, stage in enumerate(backbone.stages):
            observe(f"stage{i}", stage)
            observe(f"residual{i}", stage[-1])
            if i < 3:
                observe(f"transition{i}", backbone.downsample_layers[i + 1][0])
    observe("cbr", head.cbr)
    try:
        prediction, records = capture(model, image)
    finally:
        for handle in handles:
            handle.remove()

    rows, saves = [], []
    for layer in net:
        i = layer.i
        inputs, out = taps[i]
        edges = layer.f if isinstance(layer.f, list) else [layer.f]
        for src, value in zip(edges, inputs if isinstance(layer.f, list) else [inputs]):
            j = src if src >= 0 else i + src
            require(value is (taps[j][1] if i else image), f"Incorrect routing at {i} from {src}")
            if src != -1:
                saves.append(j)
        rows.append(dict(index=i, source=layer.f, module=type(layer).__name__, parameters=count(layer),
                         input=shape(inputs), output=shape(out[0] if layer is head else out)))
    require(sorted(saves) == model.save, "Unexpected cached layers")
    h, w = image.shape[2:]
    raw = []
    if b5:
        require(len(taps[0][1]) == 3, "Expected 3 backbone taps")
        for i, c in enumerate(backbone.dims):
            feature = taps[f"stage{i}"][1]
            raw.append(shape(feature))
            stride = 4 << i
            require(feature is taps[f"residual{i}"][1] and feature.shape == (1, c, h // stride, w // stride),
                    f"Stage {i + 1} shape/residual mismatch")
            if i < 3:
                require(taps[f"transition{i}"][0] is feature, "Unexpected transition input")
            if i:
                proj = (13, 8, 4)[i - 1]
                require(feature is taps[0][1][i - 1] is taps[i][1] is taps[proj][0]
                        and isinstance(net[proj].bn, nn.BatchNorm2d), f"Incorrect P{i + 2} projection")
    aifi = net[5 if b5 else 9]
    require(aifi.fc1.out_features == 1024 and aifi.ma.num_heads == 8, "AIFI changed")
    for layer in head.decoder.layers:
        require(layer.self_attn.num_heads == layer.cross_attn.n_heads == 8 and layer.cross_attn.n_points == 4,
                "Decoder attention changed")
    require(head.f == ([15, 18, 21] if b5 else [19, 22, 25]), "Changed head inputs")
    for index, stride in zip(head.f, (8, 16, 32)):
        require(taps[index][1].shape == (1, 256, h // stride, w // stride), "Unexpected pyramid shape")
    fine = head.f[0]
    require(taps["cbr"][0] is taps[fine][1] is taps[fine + 1][0], "CBR/LIF expected fused P3")
    require(torch.equal(records["lif_conv"] + records["lif_residual"], records["lif_pre_bn"]), "LIF pre-BN")
    require(prediction[0].shape == (1, 300, 5) and torch.isfinite(prediction[0]).all(), "Invalid eval prediction")
    return dict(layers=rows, cache=model.save, stages=raw, backbone_calls=1 if b5 else None,
                cbr_inputs=[shape(records[k]) for k in ("cbr_p3", "cbr_query", "cbr_before")],
                cbr_output=shape(records["cbr_after"]), cbr_final_query_and_box=True, lif_pre_bn=True)


@torch.no_grad()
def reload_and_fuse(source, image, folder, nonzero):
    """Exercise the repository loader, production fusion and candidate-aware C19 checks."""
    model = deepcopy(source).eval()
    if nonzero:
        for layer in model.model[0].modules():
            if isinstance(layer, ConvNeXtV2GRN):
                layer.gamma.uniform_(-0.1, 0.1)
                layer.beta.normal_(std=0.01)
        lif = model.model[16]
        lif.O_proj.weight.normal_(std=0.01)
        lif.bn.running_mean.copy_(torch.linspace(-0.3, 0.4, 256))
        lif.bn.running_var.copy_(torch.linspace(0.4, 1.8, 256))
        out = model.model[-1].cbr.offset_out
        out.weight.normal_(std=0.02)
        out.bias.fill_(0.15)
    checkpoint = folder / "probe.pt"
    torch.save(dict(model=model.cpu(), epoch=-1, train_args=dict(task="detect")), checkpoint)
    # Relative paths avoid apostrophe stripping in the legacy Windows loader.
    with WorkingDirectory(folder):
        restored = RTDETR(checkpoint.name).model.eval()
    verify_student(restored)
    require(model_hash(restored) == model_hash(model), "Roundtrip changed state")
    model.load_state_dict(restored.state_dict(), strict=True)
    model.to(image.device)
    restored.to(image.device)
    torch.testing.assert_close(model(image)[0], restored(image)[0], atol=0, rtol=0)
    fused = restored.fuse(verbose=False)
    require(model_hash(fused.model[0]) == model_hash(model.model[0]), "Fusion modified backbone")
    raw_error = []
    for a, b in zip(model.model[0](image), fused.model[0](image)):
        raw_error.append(float((a - b).abs().max()))
        require(torch.equal(a, b), "Backbone feature changed after fuse")
    device = image.device.type
    report = fusion_protocol(model, fused, image, folder / "fusion", device)
    require(fusion_accepted(report, device, "fp32"), f"Fusion blocked: {report['review']}")
    state, output = model_hash(fused), fused(image)[0]
    fused.fuse(verbose=False)
    require(model_hash(fused) == state and torch.equal(output, fused(image)[0]), "Repeated fusion changed results")
    selection = report["selection"]
    row = selection["images"][0]
    aligned = report["common_id_alignment"]
    return dict(status=report["status"], reload_exact=True, repeated_fuse_exact=True, nonzero_grn=nonzero,
                input=shape(image), invariants=report["fusion_invariants"], selection=selection["kind"],
                topk={k: row[k] for k in ("cutoff_a", "cutoff_b", "changed_positions", "common_count")},
                tolerances=report["tolerances"], raw_feature_max_errors=raw_error,
                pyramid_max_errors=[report["pre_selection"][f"scale_{i}"]["max_abs_error"] for i in range(3)],
                aligned_box_max_error=aligned["boxes"]["max_abs_error"],
                aligned_logit_max_error=aligned["scores"]["max_abs_error"],
                fixed_query_max_errors={k: v["max_abs_error"] for k, v in report["fixed_query_replay"].items()})


def probe_trainer(folder, batch, amp):
    """Use the real Trainer setup with an in-memory batch instead of scanning splits or launching workers."""
    cuda = batch["img"].is_cuda
    args = dict(model=str(MODEL_YAML), pretrained=False, project=str(folder), name="two_steps", plots=False,
                device=(os.environ.get("CUDA_VISIBLE_DEVICES") or "0") if cuda else "cpu", amp=amp, seed=42,
                workers=0, batch=2, imgsz=640, optimizer="AdamW", lr0=0.0005, momentum=0.937, weight_decay=0.0001)
    data = dict(nc=1, names={0: "crack"}, channels=3, train="in-memory", val="unused")
    with patch.object(B5Trainer, "get_dataset", return_value=data), \
            patch.object(B5Trainer, "get_dataloader", return_value=SimpleNamespace(dataset=range(2))), \
            patch("ultralytics.engine.trainer.callbacks.add_integration_callbacks"):
        trainer = B5Trainer(overrides=args)
        trainer._setup_train()
    require(trainer.model.nc == 1 and trainer.model.names == data["names"] and trainer.amp == amp,
            "Incorrect Trainer metadata or precision")
    if amp:
        # Bound the diagnostic's initial scale for two steps. Leave the formal Trainer scaler untouched.
        trainer.scaler = torch.amp.GradScaler("cuda", init_scale=128) if TORCH_2_4 else torch.cuda.amp.GradScaler(
            init_scale=128
        )
    return trainer


def loss_steps(initial_hash, batch, folder, amp=False):
    trainer = probe_trainer(folder, batch, amp)
    batch = trainer.preprocess_batch(dict(batch, img=(batch["img"] * 255).round().byte()))
    model, optimizer = trainer.model.train(), trainer.optimizer
    require(trainer.init_report["model_sha256"] == initial_hash, "Trainer reconstructed a different B5")
    optimizer_report = audit_optimizer(model, optimizer)
    backbone, lif, cbr = model.model[0], model.model[16], model.model[-1].cbr
    monitored = {f"backbone.{k}": p for k, p in backbone.named_parameters()}
    monitored.update({f"proj{level}": model.model[index].conv.weight for level, index in zip((3, 4, 5), (13, 8, 4))})
    monitored.update(lif_output=lif.O_proj.weight, cbr_output=cbr.offset_out.weight,
                     lif_input=lif.B_proj.weight, cbr_input=cbr.p3_proj.weight)
    model.criterion = model.init_criterion()
    parts, norms = {}, []

    def loss_hook(module, args, out):
        parts.update({k: float(v.detach()) for k, v in out.items()})

    @torch.no_grad()
    def grn_hook(module, args, out):
        x = args[0]
        norm = torch.linalg.vector_norm(x.float(), dim=(1, 2))
        require(out.dtype == x.dtype and torch.isfinite(out).all() and torch.isfinite(norm).all(), "Invalid GRN")
        norms.append((str(x.dtype), float(norm.max())))

    handles = [m.register_forward_hook(grn_hook) for m in backbone.modules() if isinstance(m, ConvNeXtV2GRN)]
    handles.append(model.criterion.register_forward_hook(loss_hook))
    steps = []
    for i in range(2):
        optimizer.zero_grad(set_to_none=True)
        before = {k: p.detach().clone() for k, p in monitored.items()}
        ema_before = trainer.ema.ema.model[0].downsample_layers[0][0].weight.clone()
        norms.clear()
        parts.clear()
        with torch.autocast(device_type=trainer.device.type, enabled=amp):
            loss, _ = model(batch)
        require(torch.isfinite(loss) and parts["loss_class_aux"] > 0 and parts["loss_class_dn"] > 0,
                "Invalid loss or missing auxiliary/denoising supervision")
        require(len(norms) == 12 and (not amp or all(dt == "torch.float16" for dt, _ in norms)),
                "Wrong GRN call count or AMP path")
        scale = trainer.scaler.get_scale()
        trainer.scaler.scale(loss).backward()
        disconnected = [k for k, p in model.named_parameters() if p.grad is None]
        require(not disconnected, f"Disconnected training parameters: {disconnected}")
        grad_norm = torch.stack([p.grad.norm() for p in model.parameters()]).norm() / scale
        require(torch.isfinite(grad_norm), "Nonfinite gradient")
        gradients = {k: float(p.grad.norm()) / scale for k, p in monitored.items()}
        delayed = ("lif_input", "cbr_input")
        for key, norm in gradients.items():
            valid = norm == 0 if i == 0 and key in delayed else norm > 0
            require(valid, f"Unexpected gradient at {i + 1}: {key}")
        # Deliberately exercise two optimizer steps outside epoch warmup/gradient accumulation.
        trainer.optimizer_step()
        changes = {k: float((p.detach() - before[k]).abs().max()) for k, p in monitored.items()}
        require(all(v > 0 for k, v in changes.items() if i or k not in delayed), "Missing parameter update")
        require(trainer.ema.updates == i + 1 and not torch.equal(
            ema_before, trainer.ema.ema.model[0].downsample_layers[0][0].weight
        ), "EMA did not update")
        require(len(optimizer.state) == optimizer_report["covered"] and
                all(v["step"] == i + 1 for v in optimizer.state.values()), "Skipped or incomplete optimizer step")
        steps.append(dict(loss=float(loss.detach()), parts=parts.copy(), gradient_norm=float(grad_norm),
                          gradients=gradients, max_updates=changes, ema_updates=trainer.ema.updates,
                          scaler=scale, grn_max_norm=max(v for _, v in norms), grn_dtype=norms[0][0]))
    for handle in handles:
        handle.remove()

    robustness = {}
    for case, mask in (("empty", batch["batch_idx"] < 0), ("mixed", batch["batch_idx"] == batch["batch_idx"][0])):
        optimizer.zero_grad(set_to_none=True)
        items = {k: v if k == "img" else v[mask] for k, v in batch.items()}
        with torch.autocast(device_type=trainer.device.type, enabled=amp):
            loss, _ = model(items)
        require(torch.isfinite(loss), f"Nonfinite {case} loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        robustness[case] = dict(loss=float(loss.detach()), gradient_norm=float(norm), targets=len(items["cls"]))
    return dict(steps=steps, input=shape(batch["img"]), targets=len(batch["cls"]), robustness=robustness,
                matcher=type(model.criterion.matcher).__name__, optimizer_order=optimizer_report["order_sha256"],
                trainer=type(trainer).__name__, initial_sha256=initial_hash, disconnected=disconnected)


def run_checks(device="cpu", dataset=None):
    """Keep dry runs isolated from the caller's random streams, devices and numerical settings."""
    state = rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn
    flags = torch.backends.cuda.matmul.allow_tf32, cudnn.allow_tf32, cudnn.deterministic, torch.get_num_threads()
    try:
        with patch.dict(os.environ), TemporaryDirectory(prefix="lcbr_b5_checks_") as folder:
            torch.backends.cuda.matmul.allow_tf32 = cudnn.allow_tf32 = False
            torch.manual_seed(42)
            return _run_checks(torch.device(device), dataset, Path(folder))
    finally:
        torch.backends.cuda.matmul.allow_tf32, cudnn.allow_tf32, cudnn.deterministic, threads = flags
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)
        restore_rng(state)


def _run_checks(device, dataset, folder):
    image = torch.rand(1, 3, 640, 640, device=device)
    base = RTDETRDetectionModel(str(BASE_YAML), nc=1, verbose=False).to(device).eval()
    base_params = count(base)
    base_graph = trace_graph(base, image)
    base_fused = count(base.fuse(verbose=False))
    require((base_params, base_fused) == (20149765, 19944965), "Changed reference detector")
    del base

    model, initial = build_student()
    stats = complexity(model)
    blocks = check_blocks(model.model[0])
    normalization = normalization_checks(model.model[0])
    model.to(device).eval()
    graph = trace_graph(model, image)
    rectangular = trace_graph(model, torch.rand(1, 3, 640, 608, device=device))
    with torch.no_grad():
        odd = shape(model.model[0](torch.rand(1, 3, 641, 609, device=device)))
    require(odd == rectangular["stages"][1:] == [[1, 64, 80, 76], [1, 128, 40, 38], [1, 256, 20, 19]],
            "Unexpected ceil/floor behavior")
    fusion = {}
    for tag in ("initial", "nonzero"):
        (folder / tag).mkdir()
        fusion[tag] = reload_and_fuse(model, image, folder / tag, nonzero=tag == "nonzero")
    require(model_hash(model) == initial["model_sha256"], "Acceptance modified initial state")
    del model

    if dataset is None:
        samples = []
        batch = dict(img=torch.rand(2, 3, 640, 640), cls=torch.zeros(3, 1), batch_idx=torch.tensor([0, 1, 1]),
                     bboxes=torch.tensor([[0.2, 0.5, 0.1, 0.6], [0.5, 0.3, 0.4, 0.1], [0.8, 0.7, 0.1, 0.2]]))
    else:
        batch, samples = real_batch(Path(dataset), size=640, count=2)
    require(len(batch["cls"]) > 0, "Need nonempty targets for gradient checks")
    batch = {k: v.to(device) for k, v in batch.items()}
    fp32 = loss_steps(initial["model_sha256"], batch, folder / "fp32")
    amp = "NOT_RUN_CPU"
    if device.type == "cuda":
        amp = loss_steps(initial["model_sha256"], batch, folder / "amp", amp=True)
    return dict(status="PASSED", device=str(device), variant="ConvNeXtV2-Atto ×0.8", base_parameters=base_params,
                base_fused=base_fused, base_topology=base_graph, complexity=stats, topology=graph, blocks=blocks,
                normalization=normalization, rectangular=rectangular, odd_backbone=odd, samples=samples,
                fp32=fp32, amp=amp, fusion=fusion)
