"""Bounded B4 model acceptance tests. No epoch loop, split evaluation or training gate."""
from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    _settings = TemporaryDirectory(prefix="lcbr_b4_check_config_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name, YOLO_OFFLINE="true",
                      YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

import torch
import torch.nn.functional as F
from torch import nn

from lcbr_b4_init import (
    BASE_YAML, MODEL_YAML, B4Trainer, audit_optimizer, build_student, check_rebuild,
    model_hash, verify_backbone, verify_student,
)
from c19_lif_v1_cutoff import fusion_accepted
from c19_lif_v1_data import real_batch
from c19_lif_v1_diagnostic import fusion_protocol, restore_rng, rng_state
from c19_lif_v1_probe import capture
from init_c19_lif_v1 import require, verify_model
from ultralytics import RTDETR
from ultralytics.nn.modules.efficientvit_m0 import (
    EViTBlock, EViTCGA, EViTConvBN, EViTSE, partition_windows, reverse_windows,
)
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.files import WorkingDirectory
from ultralytics.utils.torch_utils import TORCH_2_4, ModelEMA, select_device


def count(module, trainable=False):
    return sum(p.numel() for p in module.parameters() if not trainable or p.requires_grad)


def batchnorms(module):
    return [k for k, v in module.named_modules() if isinstance(v, nn.BatchNorm2d)]


def summary(model):
    b = model.model[0]
    return dict(backbone=count(b), backbone_trainable=count(b, True), total=count(model),
                trainable=count(model, True), bn=batchnorms(model))


def verify_fusion(original, fused):
    """Check actual folding, preserving all convolution attributes and nonfoldable state."""
    before, after = original.model[0], fused.model[0]
    pairs = 0
    for name, module in before.named_modules():
        if isinstance(module, EViTConvBN):
            folded = after.get_submodule(name)
            a, b = module.conv, folded.conv
            require(not hasattr(folded, "bn") and a.bias is None and b.bias is not None
                    and (a.weight.device, a.weight.dtype) == (b.weight.device, b.weight.dtype)
                    and all(getattr(a, k) == getattr(b, k) for k in ("stride", "kernel_size", "padding", "groups")),
                    f"Conv-BN folding mismatch at {name}")
            pairs += 1
    require(pairs == 112 and not batchnorms(after) and hasattr(fused.model[16], "bn"), "Unexpected BN fusion")
    state = fused.state_dict()
    for key, value in original.state_dict().items():
        if ".se." in key or ".attention_bias" in key or key.startswith(("model.16.", "model.22.")):
            require(torch.equal(state[key], value), f"Fusion changed protected state: {key}")


@torch.no_grad()
def complexity(model):
    """THOP is used for MACs only. Its hooks modify a disposable copy."""
    import thop

    require(thop.__version__ == "2.1.6", f"Expected ultralytics-thop 2.1.6, found {thop.__version__}")
    verify_student(model)
    source = deepcopy(model).cpu().float().eval()
    backbone = source.model[0]
    require(len(batchnorms(backbone)) == 112, "Expected unfused student")
    blocks = list(backbone.stages)
    cumulative = [count(backbone.stem)]
    for i, stage in enumerate(blocks):
        transition = count(backbone.transitions[i - 1]) if i else 0
        cumulative.append(cumulative[-1] + transition + count(stage))
    components = dict(conv=sum(m.conv.weight.numel() for m in backbone.modules() if isinstance(m, EViTConvBN)),
                      bn_channels=sum(m.num_features for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)),
                      se=sum(count(m) for m in backbone.modules() if isinstance(m, EViTSE)),
                      biases=sum(m.attention_biases.numel() for m in backbone.modules() if isinstance(m, EViTCGA)),
                      projections=sum(source.model[i].conv.weight.numel() for i in (13, 8, 4)))
    require(cumulative == [24648, 69068, 565204, 2155680] and components == dict(
        conv=1961432, bn_channels=14136, se=164800, biases=1176, projections=98304
    ), f"M0 parameter breakdown mismatch: {cumulative} {components}")
    fused = deepcopy(source).fuse(verbose=False)
    verify_fusion(source, fused)
    before, after = summary(source), summary(fused)
    require((before["backbone"], before["total"], after["backbone"], after["total"]) ==
            (2155680, 10974405, 2141544, 10755469), f"Wrong parameter counts: {before} {after}")
    image = torch.zeros(1, 3, 640, 640)
    windows = []

    def observe(module, inputs):
        n, channels, h, w = inputs[0].shape
        require(h == w == 7, "CGA did not use a 7x7 window")
        windows.append(dict(windows=n, channels=channels, macs=n * (h * w) ** 2 * (64 + channels)))

    handles = [m.register_forward_pre_hook(observe) for m in fused.model[0].modules() if isinstance(m, EViTCGA)]
    try:
        macs = thop.profile(fused, inputs=(image,), verbose=False)[0]
    finally:
        for handle in handles:
            handle.remove()
    matrix_macs = sum(w["macs"] for w in windows)
    require([w["windows"] for w in windows] == [144, 36, 36, 9, 9, 9] and matrix_macs == 94042368,
            f"Unexpected CGA profile: {windows}")

    class MatrixProbe(nn.Module):
        def forward(self, x):
            return EViTCGA.attend(x, x, x, x.new_zeros(49, 49))

    measured = thop.profile(MatrixProbe(), inputs=(torch.zeros(1, 16, 49),), verbose=False)[0]
    require(measured == 0, "THOP started counting functional CGA arithmetic; review comparison policy")
    return dict(nc=1, input=list(image.shape), dtype="FP32", ultralytics_thop=thop.__version__,
                cumulative=cumulative, components=components, unfused=before,
                fused=dict(**after, macs=macs, gflops=2 * macs / 1e9),
                cga=dict(blocks=windows, matrix_probe_thop_macs=measured, matrix_macs=matrix_macs,
                         supplementary_gflops=2 * matrix_macs / 1e9, included_in_main=False),
                scope="2 x hook MACs. Functional attention arithmetic, grid_sample, Haar, SE gates, "
                      "residual additions and other functional operations may be omitted.")


@torch.no_grad()
def check_windows(attention):
    """Compare the production window path with literal, row-major image slicing."""
    module = deepcopy(attention).eval()
    module.cga.proj[1].bn.weight.fill_(1)
    device = module.cga.attention_biases.device
    rows = []
    for h, w in ((7, 7), (5, 6), (8, 13), (14, 21), (80, 80), (40, 40), (20, 20)):
        x = torch.arange(1, 2 * 3 * h * w + 1, device=device).reshape(2, 3, h, w).float()
        padded = F.pad(x, (0, (-w) % 7, 0, (-h) % 7))
        expected = torch.stack([padded[b, :, i:i + 7, j:j + 7]
                                for b in range(2) for i in range(0, h, 7) for j in range(0, w, 7)])
        windows = partition_windows(x)
        require(torch.equal(windows, expected) and torch.equal(reverse_windows(windows, h, w), x),
                f"Window ordering, padding or inverse mismatch {h}x{w}")
        feature = torch.randn(1, 64, h, w, device=device)
        actual = module(feature)
        reference = reverse_windows(module.cga(partition_windows(feature)), h, w)
        torch.testing.assert_close(actual, reference)
        rows.append(dict(hw=[h, w], padded=list(padded.shape[-2:]), windows=len(windows) // 2,
                         max_error=float((actual - reference).abs().max())))
    return rows


def independent_cga(m, x):
    """Separate token-major computation, deriving all offsets without production buffers."""
    offsets = [[abs(i // 7 - j // 7) * 7 + abs(i % 7 - j % 7) for j in range(49)] for i in range(49)]
    indices = torch.tensor(offsets, device=x.device)
    require(torch.equal(m.attention_bias_idxs, indices) and m.attention_bias_idxs.dtype == torch.long,
            "Relative offset lookup mismatch")
    heads = []
    width = x.shape[1] // 4
    for i, part in enumerate(x.split(width, dim=1)):
        raw = m.qkvs[i](part if not heads else part + heads[-1])
        q = m.dws[i](raw[:, :16]).flatten(2).transpose(1, 2)
        k = raw[:, 16:32].flatten(2)
        v = raw[:, 32:].flatten(2).transpose(1, 2)
        weights = (torch.matmul(q, k) / 4 + m.attention_biases[i][indices]).softmax(-1)
        heads.append(torch.matmul(weights, v).transpose(1, 2).reshape_as(part))
    return m.proj(torch.cat(heads, 1))


def check_cga(original):
    """Unmask zero-gamma branches on isolated copies, including the cascade and eval-time updates."""
    m = deepcopy(original).eval()
    channels = 4 * m.qkvs[0].conv.in_channels
    device = m.attention_biases.device
    with torch.no_grad():
        m.proj[1].bn.weight.fill_(1.0)
        m.attention_biases.uniform_(-0.5, 0.5)
    x = torch.randn(2, channels, 7, 7, device=device, requires_grad=True)
    actual, reference = m(x), independent_cga(m, x)
    grad_out = torch.randn_like(actual)
    variables = (x, *m.parameters())
    ga = torch.autograd.grad(actual, variables, grad_out)
    gb = torch.autograd.grad(reference, variables, grad_out)
    tolerance = dict(atol=3e-5, rtol=2e-4)
    for a, b in [(actual, reference), *zip(ga, gb)]:
        torch.testing.assert_close(a, b, **tolerance)
    require(all(float(g.norm()) > 0 for g in ga), "Unexpected dead branch in nonzero CGA")
    with torch.no_grad():
        def shift_value(module, inputs, out):
            shifted = out.clone()
            shifted[:, 32:] += 0.25
            return shifted

        # A constant shift of head 0's V must pass through every row of softmax to the next head.
        inputs = []
        tap = m.qkvs[1].register_forward_pre_hook(lambda module, args: inputs.append(args[0].clone()))
        try:
            old = m(x)
            perturb = m.qkvs[0].register_forward_hook(shift_value)
            try:
                m(x)
            finally:
                perturb.remove()
        finally:
            tap.remove()
        torch.testing.assert_close(inputs[1] - inputs[0], torch.full_like(inputs[0], 0.25), atol=1e-6, rtol=1e-5)
        bias = m.attention_biases
        frozen = deepcopy(m.state_dict())
        ema = ModelEMA(m)
        ema.ema(x)
        bias.neg_()
        delta = float((m(x) - old).abs().max())
        require(delta > 1e-6, "Stale eval attention bias")
        ema.update(m)

        def compare_fresh(layer, tensor):
            fresh = EViTCGA(channels).to(device=tensor.device, dtype=tensor.dtype).eval()
            fresh.load_state_dict(layer.state_dict(), strict=True)
            require(layer.attention_bias_idxs.device == tensor.device and layer.attention_bias_idxs.dtype == torch.long
                    and not hasattr(layer, "ab"), "Device/dtype migration or eval cache failure")
            result = layer(tensor)
            require(result.dtype == tensor.dtype and torch.isfinite(result).all(), "Invalid CGA dtype or values")
            torch.testing.assert_close(result, fresh(tensor))

        compare_fresh(m, x)
        compare_fresh(ema.ema, x)
        require(not torch.equal(ema.ema.attention_biases, frozen["attention_biases"]), "EMA bias not updated")
        m.load_state_dict(frozen, strict=True)
        require(m.attention_biases is bias, "Parameter replaced")
        torch.testing.assert_close(m(x), old)
        m.train()
        require(all(module.training for module in m.modules()), "CGA did not resume training")
        compare_fresh(m.eval(), x)
        compare_fresh(m.cpu(), x.cpu())
        compare_fresh(m.to(device).half(), x.half())
    return dict(channels=channels, tolerances=tolerance, output_max_error=float((actual - reference).detach().abs().max()),
                gradient_max_error=max(float((a - b).abs().max()) for a, b in zip(ga, gb)),
                gradient_tensors=len(ga), cascade_shift=float((inputs[1] - inputs[0]).mean()),
                eval_bias_change=delta, ema_reload_half=True)


@torch.no_grad()
def attention_dtypes(backbone, image, amp):
    """Observe actual functional matrix multiplications, logits and probabilities on all 24 heads."""
    attend, bmm, softmax = EViTCGA.attend, torch.bmm, torch.softmax
    traces = []

    def instrument(q, k, v, bias):
        row = dict(input=str(v.dtype), bias=str(bias.dtype))

        def record(name, value):
            require(value.dtype == torch.float32 and torch.isfinite(value).all(), f"Invalid {name} arithmetic")
            row[name] = str(value.dtype)
            return value

        def product(*args, **kwargs):
            return record("qk" if "qk" not in row else "aggregate", bmm(*args, **kwargs))

        def normalize(x, *args, **kwargs):
            record("logits", x)
            return record("probabilities", softmax(x, *args, **kwargs))

        with patch.object(torch, "bmm", product), patch.object(torch, "softmax", normalize):
            value = attend(q, k, v, bias)
        require(value.dtype == v.dtype and torch.isfinite(value).all() and len(row) == 6, "CGA precision mismatch")
        traces.append(dict(**row, output=str(value.dtype)))
        return value

    with patch.object(EViTCGA, "attend", staticmethod(instrument)), \
         torch.autocast(device_type=image.device.type, enabled=amp):
        backbone(image)
    require(len(traces) == 24 and all(row == traces[0] for row in traces), "Missing or inconsistent CGA traces")
    require(traces[0]["input"] == ("torch.float16" if amp else "torch.float32"), "Wrong attention input dtype")
    return dict(heads=len(traces), **traces[0])


@torch.no_grad()
def check_blocks(backbone):
    """Check branch order on nonzero-gamma copies and verify both transitions explicitly."""
    require(not any(isinstance(m, (nn.Linear, nn.MaxPool2d, nn.SiLU))
                    or type(m).__name__ in {"BasicBlock", "Blocks", "ConvNormLayer"}
                    for m in backbone.modules()), "Unexpected R18, classifier or activation")
    probe = deepcopy(backbone).eval()
    device = next(probe.parameters()).device
    for m in probe.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.weight.fill_(1)
    rows = []
    for i, (c, depth) in enumerate(zip((64, 128, 192), (1, 2, 3))):
        require(len(probe.stages[i]) == depth, "M0 depth mismatch")
        x = torch.randn(2, c, 8, 13, device=device)
        for block in probe.stages[i]:
            require(type(block) is EViTBlock, "Unexpected main block")
            original = x.clone()
            expected = x
            for branch in (block.dw0, block.ffn0, block.attn, block.dw1, block.ffn1):
                expected = expected + branch(expected)
            actual = block(x)
            require(torch.equal(original, x), "Overwrote pre-transition feature")
            torch.testing.assert_close(actual, expected)
            rows.append(dict(stage=i + 1, channels=c, residual_max_error=float((actual - expected).abs().max())))
        if i < 2:
            trans = probe.transitions[i]
            original = x.clone()
            a = x + trans.pre[0](x)
            a = a + trans.pre[1](a)
            merge = trans.merge
            a = F.relu(merge.dw(F.relu(merge.expand(a))))
            scale = merge.se.expand(F.relu(merge.se.reduce(a.mean((2, 3), keepdim=True)))).sigmoid()
            a = merge.project(a * scale)
            a = a + trans.post[0](a)
            a = a + trans.post[1](a)
            torch.testing.assert_close(trans(x), a)
            require(torch.equal(original, x), "Transition modified the saved detector tap")
    return rows


@torch.no_grad()
def trace_graph(model, image, student=True):
    """Trace both native RT-DETR graphs, including the tensors actually received by LIF and CBR."""
    net, taps, handles, snapshots = model.model, {}, [], {}
    head = net[-1]
    h, w = image.shape[-2:]

    def observe(key, module, snapshot=False):
        def save(module, args, result):
            require(key not in taps, f"Repeated forward: {key}")
            taps[key] = (args, result)
            if snapshot:
                snapshots[key] = result.clone()

        handles.append(module.register_forward_hook(save))

    for layer in net:
        observe(layer.i, layer)
    observe("cbr", head.cbr)
    if student:
        backbone = net[0]
        for i, m in enumerate(backbone.stem):
            observe(("stem", i), m)
        for i, stage in enumerate(backbone.stages):
            observe(("stage", i), stage, snapshot=True)
            for j, block in enumerate(stage):
                observe((i, j), block)
                observe(("cga", i, j), block.attn.cga)
                for k, dw in enumerate(block.attn.cga.dws):
                    observe((i, j, k), dw.conv)
        for i, trans in enumerate(backbone.transitions):
            observe(("transition", i), trans)
    try:
        prediction, records = capture(model, image)
    finally:
        for handle in handles:
            handle.remove()
    require(len(taps) == len(handles), "Missing forward calls")
    stages, kernels = [], []
    if student:
        require(tuple(backbone.out_strides) == (8, 16, 32) and tuple(backbone.out_channels) == (64, 128, 192),
                "Backbone output metadata changed")
        for i, (c, stride) in enumerate(zip((8, 16, 32, 64), (2, 4, 8, 8))):
            require(taps["stem", i * 2][1].shape == (1, c, h // stride, w // stride), "Wrong stem shape")
            conv = backbone.stem[2 * i].conv
            s = (1, 1) if i == 3 else (2, 2)
            require(conv.stride == s and conv.kernel_size == (3, 3) and conv.padding == (1, 1), "Stem changed")
        for i, (c, stride, p) in enumerate(zip((64, 128, 192), (8, 16, 32), (13, 8, 4))):
            feature = taps["stage", i][1]
            require(feature.shape == (1, c, h // stride, w // stride)
                    and torch.equal(feature, snapshots["stage", i]), "Wrong shape or modified raw tap")
            require(taps[i, i][1] is feature is taps[0][1][i] is taps[i + 1][1] is taps[p][0][0],
                    "Index or projection received the wrong feature")
            if i < 2:
                args, result = taps["transition", i]
                require(args[0] is feature and taps["stage", i + 1][0][0] is result, "Transition input mismatch")
            n = ((h // stride + 6) // 7) * ((w // stride + 6) // 7)
            for j, block in enumerate(backbone.stages[i]):
                require(taps["cga", i, j][0][0].shape == (n, c, 7, 7), "Wrong CGA window batch")
                ks = []
                for k, expected in enumerate((7, 5, 3, 3)):
                    conv = block.attn.cga.dws[k].conv
                    require(taps[i, j, k][0][0].shape == (n, 16, 7, 7) and conv.groups == 16
                            and conv.kernel_size == (expected, expected), f"Invalid Q depthwise head {i}/{j}/{k}")
                    ks.append(conv.kernel_size[0])
                kernels.append(ks)
            stages.append(dict(shape=list(feature.shape), stride=stride, depth=len(backbone.stages[i]),
                               windows=n, projection=p))
        require(len(kernels) == 6 and len(backbone.transitions) == 2, "Wrong M0 topology")
    shift = 0 if student else 4
    aifi = net[5 + shift]
    require(aifi.fc1.out_features == 1024 and aifi.ma.num_heads == 8, "AIFI changed")
    for layer in head.decoder.layers:
        require(layer.self_attn.num_heads == layer.cross_attn.n_heads == 8 and layer.cross_attn.n_points == 4,
                "Decoder attention changed")
    for slot, (index, stride) in enumerate(zip((15, 18, 21), (8, 16, 32))):
        feature = taps[index + shift][1]
        require(taps[22 + shift][0][0][slot] is feature and feature.shape == (1, 256, h // stride, w // stride),
                "Decoder did not consume the fused pyramid")
    require(taps["cbr"][0][0] is taps[15 + shift][1] is taps[16 + shift][0][0], "CBR/LIF expected fused P3")
    require(torch.equal(records["lif_conv"] + records["lif_residual"], records["lif_pre_bn"]), "LIF pre-BN")
    require(prediction[0].shape == (1, 300, 5) and torch.isfinite(prediction[0]).all(), "Invalid eval prediction")

    def shape(value):
        return list(value.shape) if isinstance(value, torch.Tensor) else [shape(t) for t in value]

    rows = []
    for layer in net:
        args, out = taps[layer.i]
        rows.append(dict(index=layer.i, source=layer.f, module=type(layer).__name__, parameters=count(layer),
                         input=shape(args[0]), output=shape(out[0] if layer is head else out)))
    return dict(input=shape(image), layers=rows, stages=stages, save=model.save, q_kernels=kernels,
                cbr_inputs=shape(taps["cbr"][0]), cbr_output=shape(records["cbr_after"]),
                cbr_final_query_and_box=True, lif_pre_bn=True)


def loss_steps(source, batch, folder, amp=False):
    """Run native Trainer setup and optimizer_step with only the data source replaced by one in-memory batch."""
    device = next(source.parameters()).device
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") or str(device.index or 0)
    options = dict(model=str(MODEL_YAML), pretrained=False, data="in_memory.yaml", seed=42, optimizer="AdamW",
                   batch=2, imgsz=640, amp=amp, lr0=0.0005, momentum=0.937, weight_decay=0.0001, workers=0,
                   device=visible if device.type == "cuda" else "cpu", project=str(folder),
                   name="amp" if amp else "fp32", plots=False, save=False, cache=False)
    labels = dict(nc=1, channels=3, names={0: "crack"}, train="memory", val="unused")
    pixels = (255 * batch["img"]).round().clamp(0, 255).byte()
    loader = torch.utils.data.DataLoader([dict(batch, img=pixels)], batch_size=None)
    with patch.object(B4Trainer, "get_dataset", return_value=labels), \
         patch.object(B4Trainer, "get_dataloader", return_value=loader), \
         patch("ultralytics.engine.trainer.callbacks.add_integration_callbacks"):
        trainer = B4Trainer(overrides=options)
        trainer._setup_train()
    model = trainer.model.train()
    require(model_hash(model) == model_hash(source) and trainer.amp == amp and model.nc == 1,
            "Disposable Trainer initial state mismatch")
    require(all(m.training for m in model.model[0].modules()), "Frozen backbone or BN")
    audit = audit_optimizer(model, trainer.optimizer)
    if amp:
        # Bounded small-batch diagnostic only. The production Trainer retains its native scaler.
        trainer.scaler = (torch.amp.GradScaler("cuda", init_scale=128) if TORCH_2_4
                          else torch.cuda.amp.GradScaler(init_scale=128))
    batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
    require(len(batch["cls"]) and batch["cls"].eq(0).all() and batch["bboxes"][:, 2:].gt(0).all()
            and batch["bboxes"].ge(0).all() and batch["bboxes"].le(1).all(), "Invalid probe labels")
    backbone, lif, cbr = model.model[0], model.model[16], model.model[-1].cbr
    monitored = dict(stem=backbone.stem[0].conv.weight, lif_output=lif.O_proj.weight, lif_input=lif.B_proj.weight,
                     cbr_output=cbr.offset_out.weight, cbr_input=cbr.p3_proj.weight)
    for i, projection in enumerate((13, 8, 4)):
        monitored[f"proj{i + 3}"] = model.model[projection].conv.weight
    for i, trans in enumerate(backbone.transitions):
        monitored[f"merge{i}"] = trans.merge.dw.conv.weight
    for i, m in enumerate(module for module in backbone.modules() if isinstance(module, EViTCGA)):
        monitored[f"bias{i}"] = m.attention_biases
        for j, qkv in enumerate(m.qkvs):
            monitored[f"qkv{i}_{j}"] = qkv.conv.weight
    model.criterion = model.init_criterion()
    parts, steps, updates = {}, [], []

    def record(module, args, out):
        parts.update({k: float(v.detach()) for k, v in out.items()})

    def actual_step(optimizer, args, kwargs):
        # Gradients are unscaled and clipped here, before Trainer.zero_grad().
        missing = [k for k, p in model.named_parameters() if p.grad is None]
        require(not missing, f"Disconnected parameters: {missing}")
        gradients = {k: float(p.grad.norm()) for k, p in monitored.items()}
        norm = torch.stack([p.grad.norm() for p in model.parameters()]).norm()
        require(torch.isfinite(norm), "Non-finite gradient")
        updates.append(dict(gradients=gradients, clipped_gradient_norm=float(norm)))

    loss_hook = model.criterion.register_forward_hook(record)
    step_hook = trainer.optimizer.register_step_post_hook(actual_step)
    try:
        for i in range(2):
            before = {k: p.detach().clone() for k, p in monitored.items()}
            trainer.optimizer.zero_grad(set_to_none=True)
            parts.clear()
            with torch.autocast(device_type=device.type, enabled=amp):
                loss, components = model(batch)
            require(torch.isfinite(loss) and torch.isfinite(components).all() and parts["loss_class_aux"] > 0
                    and parts["loss_class_dn"] > 0, "Missing auxiliary/denoising supervision or invalid loss")
            trainer.scaler.scale(loss).backward()
            trainer.optimizer_step()
            require(len(updates) == trainer.ema.updates == i + 1, "Skipped optimizer step")
            change = {k: float((p.detach() - before[k]).abs().max()) for k, p in monitored.items()}
            keys = monitored if i else ("stem", "lif_output", "cbr_output", "merge0", "merge1", "proj3", "proj4", "proj5")
            for k in keys:
                require(updates[i]["gradients"][k] > 0 and change[k] > 0, f"Missing gradient/update {k} at step {i+1}")
            steps.append(dict(loss=float(loss.detach()), parts=parts.copy(), max_updates=change, **updates[i]))
    finally:
        step_hook.remove()
        loss_hook.remove()
    require(all(int(m.num_batches_tracked) == 2 for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)),
            "Backbone running statistics not updated twice")
    empty_checks = {}
    if not amp:
        for name, mask in (("empty", batch["batch_idx"] < 0), ("mixed", batch["batch_idx"] == batch["batch_idx"][0])):
            sample = {k: v if k == "img" else v[mask] for k, v in batch.items()}
            trainer.optimizer.zero_grad(set_to_none=True)
            loss, _ = model(sample)
            loss.backward()
            require(torch.isfinite(loss), f"Invalid {name} target loss")
            norm = nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            empty_checks[name] = dict(loss=float(loss.detach()), gradient_norm=float(norm), targets=len(sample["cls"]))
    return dict(steps=steps, executed_optimizer_steps=len(updates), optimizer=audit, input=list(batch["img"].shape),
                targets=len(batch["cls"]), matcher=type(model.criterion.matcher).__name__, fp32_empty=empty_checks,
                trainer=type(trainer).__name__, initial_state_verified=True, amp_probe_init_scale=128 if amp else None)


@torch.no_grad()
def reload_and_fuse(source, image, folder):
    """Use the original detector's native top-k, gather, alignment and fixed-query replay checks."""
    results = {}
    for fixture in ("initial", "nonzero"):
        model = deepcopy(source).eval()
        if fixture == "nonzero":
            for m in model.model[0].modules():
                if isinstance(m, nn.BatchNorm2d) and not torch.count_nonzero(m.weight):
                    m.weight.fill_(0.5)
                if isinstance(m, EViTCGA):
                    m.attention_biases.uniform_(-0.5, 0.5)
            lif = model.model[16]
            lif.O_proj.weight.normal_(std=0.01)
            lif.bn.running_mean.copy_(torch.linspace(-0.3, 0.4, 256))
            lif.bn.running_var.copy_(torch.linspace(0.4, 1.8, 256))
            out = model.model[-1].cbr.offset_out
            out.weight.normal_(std=0.02)
            out.bias.fill_(0.15)
        checkpoint = folder / f"{fixture}.pt"
        torch.save(dict(model=model.cpu(), epoch=-1, train_args=dict(task="detect")), checkpoint)
        # Relative name avoids the legacy loader's handling of apostrophes in Windows user paths.
        with WorkingDirectory(folder):
            restored = RTDETR(checkpoint.name).model.eval()
        verify_student(restored)
        require(model_hash(restored) == model_hash(model), "Roundtrip changed model state")
        model.to(image.device)
        restored.to(image.device)
        torch.testing.assert_close(model(image)[0], restored(image)[0], atol=0, rtol=0)
        fused = restored.fuse(verbose=False)
        verify_fusion(model, fused)
        report = fusion_protocol(model, fused, image, folder / f"fusion_{fixture}", image.device.type)
        require(fusion_accepted(report, image.device.type, "fp32"),
                f"Fusion blocked: {report.get('review')} {report.get('failure')}")
        selection = report["selection"]
        results[fixture] = dict(status=report["status"], reload_exact=True, input=list(image.shape),
                                invariants=report["fusion_invariants"], selection=selection["kind"],
                                cutoff={k: selection["images"][0][k] for k in ("cutoff_a", "cutoff_b", "changed_positions")},
                                tolerances=report["tolerances"],
                                aligned={k: report["common_id_alignment"][k]["max_abs_error"] for k in ("boxes", "scores")},
                                fixed_query_max_errors={k: v["max_abs_error"] for k, v in report["fixed_query_replay"].items()})
    return results


def _checks(device, dataset, folder):
    cuda = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    base = RTDETRDetectionModel(str(BASE_YAML), nc=1, verbose=False).eval()
    verify_model(base, zero=True)
    image = torch.rand(1, 3, 640, 640, device=device)
    original = trace_graph(base.to(device), image, student=False)
    original["parameters"] = count(base)
    original["fused_parameters"] = count(base.fuse(verbose=False))
    require(original["fused_parameters"] == 19944965, "Original detector fusion changed")
    del base
    model, initial = build_student()
    stats = complexity(model)
    model.to(device).eval()
    backbone = model.model[0]
    graph = trace_graph(model, image)
    graph["structure"] = verify_backbone(backbone, initial=True)
    graph["blocks"] = check_blocks(backbone)
    graph["windows"] = check_windows(backbone.stages[0][0].attn)
    graph["rectangular"] = trace_graph(model, image[:, :, :, :608].contiguous())
    with torch.no_grad():
        graph["odd_input"] = [list(x.shape) for x in backbone(torch.rand(1, 3, 641, 609, device=device))]
    require(graph["odd_input"] == [[1, 64, 81, 77], [1, 128, 41, 39], [1, 192, 21, 20]], "Odd input stride mismatch")
    graph["cga"] = [check_cga(m) for m in backbone.modules() if isinstance(m, EViTCGA)]
    graph["precision"] = dict(fp32=attention_dtypes(backbone, image, False),
                              amp=attention_dtypes(backbone, image, True) if cuda else "NOT_RUN_CPU")
    fusion = reload_and_fuse(model, image, folder)
    if dataset is None:
        samples = []
        batch = dict(img=torch.rand(2, 3, 640, 640), cls=torch.zeros(3, 1), batch_idx=torch.tensor([0, 1, 1]),
                     bboxes=torch.tensor([[0.2, 0.5, 0.1, 0.6], [0.5, 0.3, 0.4, 0.1], [0.8, 0.7, 0.1, 0.2]]))
    else:
        batch, samples = real_batch(Path(dataset), size=640, count=2)
    fp32 = loss_steps(model, batch, folder)
    amp = loss_steps(model, batch, folder, amp=True) if cuda else "NOT_RUN_CPU"
    require(model_hash(model) == initial["model_sha256"], "Probes polluted the original student")
    return dict(status="PASSED", device=str(device), base_parameters=original["parameters"], base=original,
                complexity=stats, topology=graph, samples=samples, fp32=fp32, amp=amp, fusion=fusion)


def run_checks(device="cpu", dataset=None):
    """Restore all probe RNG and deterministic settings before returning to B16 capacity checks."""
    state = rng_state()
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    deterministic = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic
    try:
        with TemporaryDirectory(prefix="lcbr_b4_checks_") as temp, patch.dict(os.environ):
            return _checks(torch.device(device), dataset, Path(temp).resolve())
    finally:
        restore_rng(state)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cudnn.deterministic = cudnn
        torch.use_deterministic_algorithms(deterministic[0], warn_only=deterministic[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    device = select_device(args.device)
    report = dict(initialization=check_rebuild(), checks=run_checks(device))
    if args.report:
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(report["checks"], indent=2))
