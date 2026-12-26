"""Offline B6 acceptance against the original C19+LIF detector, without entering an epoch loop."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from lcbr_b6_init import (
    BASE_YAML, B6Trainer, amp_probe, audit_optimizer, build_student, model_hash, require, verify_student,
)
from c19_lif_v1_cutoff import fusion_accepted
from c19_lif_v1_data import real_batch
from c19_lif_v1_diagnostic import fusion_protocol, restore_rng, rng_state
from c19_lif_v1_probe import capture
from ultralytics import RTDETR
from ultralytics.nn.modules.efficientformerv2_s0 import EFV2Attention4D, EFV2Attention4DDownsample
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.files import WorkingDirectory
from ultralytics.utils.torch_utils import ModelEMA, TORCH_2_4

WIDTHS = (24, 40, 72, 136)
RATIOS = ((4, 4), (4, 4), (4, 3, 3, 3, 4, 4), (4, 3, 3, 4))


def count(module):
    return sum(p.numel() for p in module.parameters())


def named_type(module, kind):
    return {k: v for k, v in module.named_modules() if isinstance(v, kind)}


def accounting(model):
    backbone = model.model[0]
    conv = named_type(backbone, nn.Conv2d)
    bn = named_type(backbone, nn.BatchNorm2d)
    stages = [backbone.stem]
    cumulative = []
    for j, stage in enumerate(backbone.network):
        stages.append(stage)
        if j % 2 == 0:
            cumulative.append(dict(parameters=sum(map(count, stages)),
                                   conv=sum(len(named_type(m, nn.Conv2d)) for m in stages),
                                   bn=sum(len(named_type(m, nn.BatchNorm2d)) for m in stages)))
    params = dict(backbone.named_parameters())
    state = model.state_dict()
    persistent = state.keys() - dict(model.named_parameters()).keys()
    return dict(backbone=count(backbone), total=count(model), cumulative=cumulative,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                buffers=len(persistent), buffer_elements=sum(state[k].numel() for k in persistent),
                conv_weights=sum(m.weight.numel() for m in conv.values()),
                conv_bias=sum(m.bias.numel() for m in conv.values()),
                bn_affine=sum(map(count, bn.values())), bn=list(named_type(model, nn.BatchNorm2d)),
                layer_scales=sum(p.numel() for k, p in params.items() if ".layer_scale_" in k),
                relative_bias=sum(p.numel() for k, p in params.items() if k.endswith(".attention_biases")),
                projections=sum(model.model[i].conv.weight.numel() for i in (4, 8, 13)))


@torch.no_grad()
def complexity(model):
    """The primary comparison uses THOP on a real, fused 640 forward. Never profile the live model."""
    import thop
    from lcbr_b6_attention import measure_macs

    require(thop.__version__ == "2.1.6", f"Expected ultralytics-thop==2.1.6, found {thop.__version__}")
    verify_student(model)
    before = accounting(model)
    fused = deepcopy(model).cpu().float().eval().fuse(verbose=False)
    after = accounting(fused)
    for report, params, bns in ((before, [15312, 54792, 734488, 2256840], [8, 15, 46, 74]),
                                (after, [14376, 52336, 714160, 2213920], [0] * 4)):
        rows = report["cumulative"]
        require([r["parameters"] for r in rows] == params and [r["bn"] for r in rows] == bns
                and [r["conv"] for r in rows] == [8, 15, 50, 83], f"Stage accounting changed: {rows}")
        require([report[k] for k in ("conv_weights", "conv_bias", "layer_scales", "relative_bias", "projections")]
                == [2165204, 21596, 1520, 25600, 63488], "Unexpected backbone or projection tensor sizes")
    require((before["total"], after["total"], before["bn_affine"], after["bn_affine"]) ==
            (11040749, 10793029, 42920, 0), "Incorrect parameter totals")
    require(hasattr(fused.model[16], "bn"), "LIF pre-BN residual lost")
    image = torch.zeros(1, 3, 640, 640)
    supplement = measure_macs(fused, image)
    macs = thop.profile(fused, inputs=(image,), verbose=False)[0]
    return dict(nc=1, input=list(image.shape), dtype="FP32", ultralytics_thop=thop.__version__,
                width_mult=0.75, channels=list(WIDTHS), unfused=before, attention=supplement,
                fused=dict(**after, macs=macs, gflops=2 * macs / 1e9),
                scope="2 x module-hook MACs. Functional matmul, softmax, grid_sample, Haar, "
                      "interpolation, GELU and residual arithmetic may be omitted.")


def check_blocks(backbone):
    """Check the actual operators and initial state before any BN training updates."""
    require(len(backbone.network) == 7 and not any(
        isinstance(m, (nn.Linear, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.SiLU, nn.ReLU))
        or type(m).__name__ in {"BasicBlock", "Blocks", "ConvNormLayer"}
        for m in backbone.modules()), "Unexpected classifier, activation or legacy backbone")
    for layer in named_type(backbone, nn.BatchNorm2d).values():
        require(type(layer) is nn.BatchNorm2d and (layer.eps, layer.momentum) == (1e-5, 0.1), "BN changed")
        require(torch.all(layer.weight == 1) and torch.all(layer.bias == 0), "Changed BN init")
    require(all(c.bias is not None for c in named_type(backbone, nn.Conv2d).values()), "Missing Conv bias")
    stem = list(named_type(backbone.stem, nn.Conv2d).values())
    require([(m.in_channels, m.out_channels) for m in stem] == [(3, 12), (12, 24)]
            and all(m.kernel_size == (3, 3) and m.stride == (2, 2) and m.padding == (1, 1) for m in stem)
            and len(named_type(backbone.stem, nn.GELU)) == 2, "Wrong stem")
    biases = [v for k, v in backbone.named_parameters() if k.endswith(".attention_biases")]
    require(len(biases) == 5 and all(not v.any() for v in biases), "Relative bias initialization")
    rows = []
    for i, (c, ratios) in enumerate(zip(WIDTHS, RATIOS)):
        stage = backbone.network[2 * i]
        require(len(stage) == len(ratios), f"Stage {i + 1} depth changed")
        if i:
            down = backbone.network[2 * i - 1]
            conv = next(iter(named_type(down.conv, nn.Conv2d).values()))
            require(conv.weight.shape == (c, WIDTHS[i - 1], 3, 3) and conv.stride == (2, 2)
                    and conv.padding == (1, 1) and ((isinstance(down.attn, EFV2Attention4DDownsample))
                                                    if i == 3 else down.attn is None), "Wrong transition")
        for j, (block, ratio) in enumerate(zip(stage, ratios)):
            attn = i >= 2 and j >= len(stage) - 2
            require(isinstance(block.token_mixer, EFV2Attention4D) if attn else block.token_mixer is None,
                    f"Wrong token mixer at {i}.{j}")
            mlp, hidden = block.mlp, c * ratio
            up, mid, proj = [next(iter(named_type(m, nn.Conv2d).values())) for m in (mlp.fc1, mlp.mid, mlp.fc2)]
            require(up.weight.shape == (hidden, c, 1, 1) and mid.weight.shape == (hidden, 1, 3, 3)
                    and mid.groups == hidden and mid.stride == mid.padding == (1, 1)
                    and proj.weight.shape == (c, hidden, 1, 1)
                    and len(named_type(mlp, nn.BatchNorm2d)) == 3, "Wrong MLP")
            require(not up.bias.any() and not proj.bias.any() and mid.bias.any(), "Wrong bias init order")
            scales = [block.layer_scale_2] + ([block.layer_scale_1] if attn else [])
            require(all(v.shape == (c, 1, 1) and (v == 1e-5).all() for v in scales), "LayerScale init")
            x = torch.randn(2, c, 7, 11, device=up.weight.device)
            u = x + scales[1] * block.token_mixer(x) if attn else x
            expected = mlp.fc2(nn.functional.gelu(mlp.mid(nn.functional.gelu(mlp.fc1(u)))))
            torch.testing.assert_close(block(x), u + scales[0] * expected, atol=0, rtol=0)
            rows.append(dict(stage=i + 1, block=j + 1, hidden=hidden, ratio=ratio, attention=attn,
                             fc1_std=float(up.weight.detach().std()), fc2_std=float(proj.weight.detach().std())))
    return rows


@contextmanager
def finite_attention(model, backward=True):
    """Observe operation outputs and their gradients. Retain only scalars and shapes, even at B16."""
    records, handles = {}, []
    active = []

    def watch(key, value):
        row = records[key] = dict(shape=list(value.shape), dtype=str(value.dtype))

        def finite(tensor, phase):
            low, high = torch.aminmax(tensor.detach())
            require(torch.isfinite(low) & torch.isfinite(high), f"Nonfinite {key} {phase}")
            row[phase] = float(torch.maximum(low.abs(), high.abs()))

        finite(value, "max_abs")
        if backward:
            value.register_hook(lambda grad: finite(grad, "gradient_max_abs"))

    class Observe(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            value = func(*args, **(kwargs or {}))
            if active and func.__name__ in ("matmul", "__matmul__", "softmax"):
                layer = active[-1]
                op = "softmax" if func.__name__ == "softmax" else ("av" if layer + ".qk" in records else "qk")
                watch(layer + "." + op, value)
            return value

    for name, module in model.model[0].named_modules():
        if isinstance(module, (EFV2Attention4D, EFV2Attention4DDownsample)):
            handles.append(module.register_forward_pre_hook(lambda m, args, key=name: active.append(key)))
            handles.append(module.register_forward_hook(lambda *unused: active.clear()))
        if name.endswith((".talking_head1", ".talking_head2")):
            handles.append(module.register_forward_hook(lambda m, a, out, key=name: watch(key, out)))
    try:
        with Observe():
            yield records
        require(len(records) == 23 and (not backward or all("gradient_max_abs" in r for r in records.values())),
                f"Incomplete attention trace: {list(records)}")
    finally:
        for handle in handles:
            handle.remove()


def check_attention_shapes(records, h, w):
    p4 = ((h + 15) // 16) * ((w + 15) // 16)
    p5 = ((h + 31) // 32) * ((w + 31) // 32)
    shapes = [r["shape"] for k, r in records.items() if k.endswith(".qk")]
    require(shapes == [[1, 8, p5, p5]] * 2 + [[1, 8, p5, p4]] + [[1, 8, p5, p5]] * 2,
            f"Unexpected attention matrices for {h}x{w}: {shapes}")
    return shapes


@torch.no_grad()
def trace_graph(model, image, original=False):
    """Trace both native YAMLs and check tensor identity at the decoder and both residual branches."""
    from contextlib import nullcontext

    net, taps, handles = model.model, {}, []
    backbone, head = net[0], net[-1]
    h, w = image.shape[-2:]

    def observe(key, module):
        def save(module, args, result):
            require(key not in taps, f"Repeated forward: {key}")
            taps[key] = (args, result)
        handles.append(module.register_forward_hook(save))

    for layer in net:
        observe(layer.i, layer)
    if not original:
        observe("stem", backbone.stem)
        for i, stage in enumerate(backbone.network):
            observe(f"stage{i}", stage)
    observe("cbr", head.cbr)
    try:
        with (nullcontext() if original else finite_attention(model, backward=False)) as attn:
            prediction, records = capture(model, image)
    finally:
        for handle in handles:
            handle.remove()

    stages = []
    matrices = []
    if not original:
        require(taps["stem"][1].shape == (1, 24, h // 4, w // 4), "Wrong stem shape")
        matrices = check_attention_shapes(attn, h, w)
        for i, c in enumerate(WIDTHS):
            feature = taps[f"stage{2 * i}"][1]
            stride = 4 << i
            require(feature.shape == (1, c, h // stride, w // stride), f"Wrong stage output {i}")
            if i < 3:
                require(taps[f"stage{2 * i + 1}"][0][0] is feature, "Transition input changed")
            if i:
                require(taps[f"stage{2 * i - 1}"][1].shape == feature.shape, "Transition shape")
                require(taps[i][1] is feature is taps[{1: 13, 2: 8, 3: 4}[i]][0][0], "Wrong tap")
            stages.append(dict(shape=list(feature.shape), depth=len(RATIOS[i]), stride=stride))
    offset = 4 if original else 0
    aifi = net[5 + offset]
    require(aifi.fc1.out_features == 1024 and aifi.ma.num_heads == 8, "AIFI changed")
    for layer in head.decoder.layers:
        require(layer.self_attn.num_heads == layer.cross_attn.n_heads == 8 and layer.cross_attn.n_points == 4,
                "Decoder attention changed")
    for slot, (index, stride) in enumerate(zip((15, 18, 21), (8, 16, 32))):
        feature = taps[index + offset][1]
        require(taps[22 + offset][0][0][slot] is feature and feature.shape == (1, 256, h // stride, w // stride),
                "Decoder did not consume the fused pyramid")
    require(taps["cbr"][0][0] is taps[15 + offset][1] is taps[16 + offset][0][0], "CBR/LIF expected fused P3")
    require(torch.equal(records["lif_conv"] + records["lif_residual"], records["lif_pre_bn"]), "LIF pre-BN")
    require(prediction[0].shape == (1, 300, 5) and torch.isfinite(prediction[0]).all(), "Invalid eval prediction")

    def shape(value):
        return list(value.shape) if isinstance(value, torch.Tensor) else [shape(t) for t in value]

    rows = []
    for layer in net:
        args, out = taps[layer.i]
        rows.append(dict(index=layer.i, source=layer.f, module=type(layer).__name__, parameters=count(layer),
                         input=shape(args[0]), output=shape(out[0] if layer is head else out)))
    return dict(layers=rows, stages=stages, save=model.save, matrices=matrices, cbr_inputs=shape(taps["cbr"][0]),
                cbr_output=shape(records["cbr_after"]), cbr_final_query_and_box=True, lif_pre_bn=True)


@torch.no_grad()
def odd_shapes(model, device):
    rows = []
    for h, w in ((641, 609), (63, 47)):
        with finite_attention(model, backward=False) as records:
            features = model.model[0](torch.rand(1, 3, h, w, device=device))
        shapes = [list(f.shape) for f in features]
        require(shapes == [[1, c, (h + s - 1) // s, (w + s - 1) // s]
                           for c, s in zip(WIDTHS[1:], (8, 16, 32))], f"Wrong pyramid: {shapes}")
        rows.append(dict(input=[h, w], outputs=shapes, matrices=check_attention_shapes(records, h, w)))
    return rows


@torch.no_grad()
def fresh_bias(model, image):
    """Compare a post-eval edit on a copy against a newly constructed strict load."""
    backbone = deepcopy(model.model[0]).eval()
    before = backbone(image)[-1]
    table = backbone.network[5].attn.attention_biases
    table.copy_(torch.randn_like(table) * 2)
    after = backbone(image)[-1]
    fresh = RTDETRDetectionModel(deepcopy(model.yaml), nc=1, verbose=False).model[0].eval().to(image.device)
    fresh.load_state_dict(backbone.state_dict(), strict=True)
    reference = fresh(image)[-1]
    delta = float((after - before).abs().max())
    require(delta > 0 and torch.equal(after, reference), "Stale attention bias after eval")
    return dict(p5_edit_max_abs=delta, fresh_load_exact=True)


def select_weights(net):
    backbone, lif, cbr = net[0], net[16], net[-1].cbr
    monitored = dict(stem=next(backbone.stem.parameters()), lif_output=lif.O_proj.weight,
                     cbr_output=cbr.offset_out.weight, lif_input=lif.B_proj.weight, cbr_input=cbr.p3_proj.weight)
    for index in (4, 8, 13):
        monitored[f"projection_{index}"] = net[index].conv.weight
    for name, param in backbone.named_parameters():
        if ".layer_scale_" in name or name.endswith((".attention_biases", ".talking_head1.weight",
                                                    ".talking_head2.weight")):
            monitored[name] = param
    for i in (0, 2, 4, 6):
        for j, block in enumerate(backbone.network[i]):
            monitored[f"mlp_{i}_{j}"] = next(block.mlp.fc1.parameters())
    for name, layer in named_type(backbone, (EFV2Attention4D, EFV2Attention4DDownsample)).items():
        monitored[f"query_{name}"] = next(layer.q.parameters())
    return monitored


def loss_steps(source, batch, amp=False):
    """Exercise native RT-DETR setup, losses, gradient clipping, AdamW and EMA on a bounded batch."""
    trainer = B6Trainer.__new__(B6Trainer)
    trainer.model = model = deepcopy(source).train()
    trainer.optimizer = optimizer = trainer.build_optimizer(model, name="AdamW", lr=0.0005,
                                                            momentum=0.937, decay=0.0001)
    audit_optimizer(model, optimizer)
    trainer.scaler = scaler = (torch.amp.GradScaler("cuda", enabled=amp, init_scale=128) if TORCH_2_4
                               else torch.cuda.amp.GradScaler(enabled=amp, init_scale=128))
    trainer.ema = ModelEMA(model)
    require(model.model[0].training, "Frozen backbone")
    monitored = select_weights(model.model)
    model.criterion = model.init_criterion()
    parts, steps = {}, []
    bn = list(named_type(model.model[0], nn.BatchNorm2d).values())

    def record(module, args, out):
        parts.update({k: float(v.detach()) for k, v in out.items()})

    handle = model.criterion.register_forward_hook(record)
    for i in range(2):
        before = {k: p.detach().clone() for k, p in monitored.items()}
        means = [m.running_mean.clone() for m in bn]
        with finite_attention(model) as attention:
            with torch.autocast(device_type=batch["img"].device.type, enabled=amp):
                loss, _ = model.loss(batch)
            require(torch.isfinite(loss) and parts["loss_class_aux"] > 0 and parts["loss_class_dn"] > 0,
                    "Invalid loss or missing auxiliary/denoising supervision")
            scaler.scale(loss).backward()
        require(all(m.training and not torch.equal(m.running_mean, prev) for m, prev in zip(bn, means)),
                "BN did not update")
        missing = [k for k, p in model.named_parameters() if p.grad is None]
        require(not missing, f"Disconnected gradients: {missing}")
        scale = scaler.get_scale()
        norm = torch.stack([p.grad.norm() for p in model.parameters()]).norm() / scale
        require(torch.isfinite(norm), "Nonfinite gradient")
        gradients = {k: float(p.grad.norm()) / scale for k, p in monitored.items()}
        trainer.optimizer_step()
        changes = {k: float((p.detach() - before[k]).abs().max()) for k, p in monitored.items()}
        require(scaler.get_scale() >= scale and optimizer.state[monitored["stem"]]["step"] == i + 1,
                "Skipped optimizer step")
        require(trainer.ema.updates == i + 1 and not torch.equal(next(trainer.ema.ema.model[0].stem.parameters()),
                                                                 before["stem"]), "EMA update failed")
        for key in ("lif_input", "cbr_input"):
            require((gradients[key] == 0) if not i else (gradients[key] > 0), f"Zero-init issue: {key}")
        steps.append(dict(loss=float(loss.detach()), parts=parts.copy(), gradient_norm=float(norm),
                          gradients=gradients, max_updates=changes, attention=attention, grad_scale=scale,
                          optimizer_step=i + 1, all_connected=len(list(model.parameters()))))
    handle.remove()
    zero_grad = [k for k in monitored if not any(s["gradients"][k] for s in steps)]
    zero_update = [k for k in monitored if not any(s["max_updates"][k] for s in steps)]
    require(not zero_grad and not zero_update, f"No signal across two updates: {zero_grad=} {zero_update=}")
    empty_losses = {}
    for mode, keep in (("all_empty", batch["batch_idx"] < 0), ("mixed", batch["batch_idx"] == batch["batch_idx"][0])):
        sample = {k: v if k == "img" else v[keep] for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model.loss(sample)
        loss.backward()
        require(torch.isfinite(loss), f"{mode} loss failed")
        nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        empty_losses[mode] = float(loss.detach())
    return dict(steps=steps, input=list(batch["img"].shape), targets=len(batch["cls"]), ema=trainer.ema.updates,
                bn_updated=len(bn), empty_fp32_losses=empty_losses, matcher=type(model.criterion.matcher).__name__)


@torch.no_grad()
def reload_and_fuse(source, image, folder):
    """Nonzero branch and BN fixture, independent from the student supplied to the optimizer checks."""
    model = deepcopy(source).eval()
    lif = model.model[16]
    lif.O_proj.weight.normal_(std=0.01)
    lif.bn.running_mean.copy_(torch.linspace(-0.3, 0.4, 256))
    lif.bn.running_var.copy_(torch.linspace(0.4, 1.8, 256))
    out = model.model[-1].cbr.offset_out
    out.weight.normal_(std=0.02)
    out.bias.fill_(0.15)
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
    def specs(net):
        return [(m.weight.shape, m.groups, m.stride, m.padding, m.weight.dtype, m.weight.device)
                for m in named_type(net.model[0], nn.Conv2d).values()]

    before = specs(restored)
    fused = restored.fuse(verbose=False)
    require(specs(fused) == before and not named_type(fused.model[0], nn.BatchNorm2d), "Invalid fusion")
    digest = model_hash(fused)
    require(model_hash(fused.fuse(verbose=False)) == digest, "Non-idempotent fusion")
    device = image.device.type
    report = fusion_protocol(model, fused, image, folder / "fusion", device)
    require(fusion_accepted(report, device, "fp32"), f"Fusion blocked: {report['review']}")
    selection = report["selection"]
    cutoff = [{k: image_row[k] for k in ("changed_positions", "common_count", "cutoff_a", "cutoff_b")}
              for image_row in selection["images"]]
    return dict(status=report["status"], reload_exact=True, input=list(image.shape),
                invariants=report["fusion_invariants"], selection=selection["kind"], cutoff=cutoff,
                repeated_fuse_exact=True,
                tolerances=report["tolerances"], aligned_box_max_error=report["common_id_alignment"]["boxes"]["max_abs_error"],
                aligned_logit_max_error=report["common_id_alignment"]["scores"]["max_abs_error"],
                fixed_query_max_errors={k: v["max_abs_error"] for k, v in report["fixed_query_replay"].items()})


def run_checks(device="cpu", dataset=None):
    """Never enter an epoch loop. Restore caller RNG, TF32 flags and model settings on exit."""
    state = rng_state()
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(42)
        return _run_checks(torch.device(device), dataset)
    finally:
        restore_rng(state)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def _run_checks(device, dataset):
    from lcbr_b6_attention import check_attention

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    base = RTDETRDetectionModel(str(BASE_YAML), nc=1, verbose=False).to(device).eval()
    base_params = count(base)
    require(base_params == 20149765, "Original C19 + LIF model changed")
    image = torch.rand(1, 3, 640, 640, device=device)
    original = trace_graph(base, image, original=True)
    del base
    model, init = build_student()
    stats = complexity(model)
    attention = check_attention(deepcopy(model).eval())
    model.to(device).eval()
    graph = trace_graph(model, image)
    rect = trace_graph(model, image[:, :, :, :608].contiguous())
    odd = odd_shapes(model, device)
    with torch.no_grad():
        graph["blocks"] = check_blocks(model.model[0])
    edited = fresh_bias(model, image)
    if cuda:
        amp_probe(model)
    with TemporaryDirectory(prefix="lcbr_b6_checks_") as folder:
        fusion = reload_and_fuse(model, image, Path(folder))
    if dataset is None:
        samples = []
        batch = dict(img=torch.rand(2, 3, 640, 640), cls=torch.zeros(3, 1), batch_idx=torch.tensor([0, 1, 1]),
                     bboxes=torch.tensor([[0.2, 0.5, 0.1, 0.6], [0.5, 0.3, 0.4, 0.1], [0.8, 0.7, 0.1, 0.2]]))
    else:
        batch, samples = real_batch(Path(dataset), size=640, count=2)
    require(len(batch["cls"]) > 0, "Need nonempty targets")
    batch = {k: v.to(device) for k, v in batch.items()}
    fp32 = loss_steps(model, batch)
    amp = loss_steps(model, batch, amp=True) if cuda else "NOT_RUN_CPU"
    require(model_hash(model) == init["model_sha256"], "Original state changed during checks")
    return dict(status="PASSED", device=str(device), base_parameters=base_params, base=original, complexity=stats,
                topology=graph, rectangle=rect, odd=odd, fresh_bias=edited, attention=attention, samples=samples,
                fp32=fp32, amp=amp, fusion=fusion, eval_state_exact=True,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None)
