"""Finite B2 acceptance probes. Never opens an experiment directory or evaluates a split."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

from lcbr_b2_init import BASE_YAML, B2Trainer, audit_optimizer, build_student, verify_student
from c19_lif_v1_cutoff import fusion_accepted
from c19_lif_v1_data import real_batch
from c19_lif_v1_diagnostic import fusion_protocol
from c19_lif_v1_probe import capture
from init_c19_lif_v1 import require
from ultralytics import RTDETR
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.files import WorkingDirectory
from ultralytics.utils.torch_utils import TORCH_2_4


def count(module):
    return sum(p.numel() for p in module.parameters())


def batchnorms(module):
    return [k for k, v in module.named_modules() if isinstance(v, nn.BatchNorm2d)]


@torch.no_grad()
def complexity(model):
    """Profile an actual, fused 640 forward. THOP hooks may mutate their input module."""
    import thop

    require(thop.__version__ == "2.1.6", f"Expected ultralytics-thop==2.1.6, found {thop.__version__}")
    verify_student(model)
    require(len(batchnorms(model.model[0])) == 20, "Expected unfused student")
    fused = deepcopy(model).cpu().float().eval().fuse(verbose=False)
    require(set(batchnorms(fused.model[0])) == {"norm2", "norm4", "norm6"}, "T0 BN fusion mismatch")
    require(hasattr(fused.model[16], "bn"), "LIF pre-BN residual lost")
    image = torch.zeros(1, 3, 640, 640)
    macs = thop.profile(fused, inputs=(image,), verbose=False)[0]
    return dict(nc=1, input=list(image.shape), dtype="FP32", ultralytics_thop=thop.__version__,
                unfused=dict(backbone=count(model.model[0]), total=count(model), bn=batchnorms(model)),
                fused=dict(backbone=count(fused.model[0]), total=count(fused), bn=batchnorms(fused),
                           macs=macs, gflops=2 * macs / 1e9),
                scope="2 x module-hook MACs. Functional ops including grid_sample, attention arithmetic, "
                      "Haar, split/cat, interpolation and residual additions may be omitted.")


def check_blocks(backbone):
    """Exercise every partial convolution on a non-square input independent of the detector."""
    require(len(backbone.stages) == 7, "Missing stages")
    require(not any(isinstance(m, (nn.Linear, nn.MaxPool2d, nn.AdaptiveAvgPool2d))
                    or type(m).__name__ in {"BasicBlock", "Blocks", "ConvNormLayer"}
                    for m in backbone.modules()), "Unexpected R18 or classifier")
    for layer in backbone.modules():
        if isinstance(layer, nn.BatchNorm2d):
            require((layer.eps, layer.momentum) == (1e-5, 0.1), "Backbone BN settings changed")
            require(torch.all(layer.weight == 1) and torch.all(layer.bias == 0), "Changed BN init")
    rows = []
    for i, (c, depth) in enumerate(zip((40, 80, 160, 320), (1, 2, 8, 2))):
        down = backbone.stages[2 * i - 1] if i else backbone.patch_embed
        k = 2 if i else 4
        require(down.conv.kernel_size == down.conv.stride == (k, k) and down.conv.padding == (0, 0)
                and down.conv.bias is None and isinstance(down.bn, nn.BatchNorm2d)
                and isinstance(down.act, nn.Identity), "Wrong patch embedding/merge")
        blocks = backbone.stages[2 * i].blocks
        require(len(blocks) == depth, f"Stage {i + 1} depth changed")
        for j, block in enumerate(blocks):
            mix = block.spatial_mixing
            conv, d = mix.partial_conv3, c // 4
            require(conv.weight.shape == (d, d, 3, 3) and conv.groups == 1 and conv.bias is None
                    and conv.stride == conv.padding == (1, 1), "Expected dense quarter-width PConv")
            up, project = block.mlp
            require(up.conv.weight.shape == (2 * c, c, 1, 1) and isinstance(up.bn, nn.BatchNorm2d)
                    and isinstance(up.act, nn.GELU) and project.weight.shape == (c, 2 * c, 1, 1)
                    and project.bias is up.conv.bias is None, "T0 MLP changed")
            require(count(block) == 9 * d**2 + 4 * c**2 + 4 * c, "Block parameter mismatch")
            x = torch.randn(2, c, 7, 11, device=conv.weight.device)
            shortcut = x.clone()
            out = mix(x)
            require(torch.equal(out[:, d:], shortcut[:, d:]), "PConv changed bypass channels")
            with torch.no_grad():
                torch.testing.assert_close(out[:, :d], conv(shortcut[:, :d]))
                torch.testing.assert_close(block(x), shortcut + block.mlp(out))
            require(torch.equal(x, shortcut), "PConv overwrote residual")
            grad, = torch.autograd.grad(out[:, :d].square().mean(), conv.weight)
            require(torch.isfinite(grad).all() and grad.norm() > 0, "PConv gradient invalid")
            rows.append(dict(stage=i + 1, block=j, channels=d, parameters=count(block),
                             grad_norm=float(grad.norm()), bypass_exact=True, residual_exact=True))
    return rows


@torch.no_grad()
def trace_graph(model, image):
    """Validate tensor identity, including the raw branch into each merge and the normalized detector tap."""
    net, taps, handles = model.model, {}, []
    backbone, head = net[0], net[-1]

    def observe(key, module):
        def save(module, args, result):
            require(key not in taps, f"Repeated forward: {key}")
            taps[key] = (args, result)
        handles.append(module.register_forward_hook(save))

    for layer in net:
        observe(layer.i, layer)
    for i, stage in enumerate(backbone.stages):
        observe(f"stage{i}", stage)
        if i % 2 == 0:
            for j, block in enumerate(stage.blocks):
                observe((i, j), block.spatial_mixing.partial_conv3)
    for i in (2, 4, 6):
        observe(f"norm{i}", getattr(backbone, f"norm{i}"))
    observe("cbr", head.cbr)
    try:
        prediction, records = capture(model, image)
    finally:
        for handle in handles:
            handle.remove()

    stages = []
    for i, c, width in zip((0, 2, 4, 6), (40, 80, 160, 320), (160, 80, 40, 20)):
        feature = taps[f"stage{i}"][1]
        require(feature.shape == (1, c, width, width), f"Wrong stage output {i}")
        channels = [taps[i, j][0][0].shape[1] for j in range(len(backbone.stages[i].blocks))]
        require(all(d == c // 4 for d in channels), "Unexpected actual PConv input")
        if i < 6:
            require(taps[f"stage{i + 1}"][0][0] is feature, "Output BN leaked into main path")
        if i:
            args, output = taps[f"norm{i}"]
            require(args[0] is feature and taps[i // 2][1] is output
                    and taps[{2: 13, 4: 8, 6: 4}[i]][0][0] is output, "Misrouted detector feature")
        stages.append(dict(shape=list(feature.shape), depth=len(channels), pconv_channels=channels,
                           output_bn=f"norm{i}" if i else None, merge_uses_raw=i < 6))

    require(net[5].fc1.out_features == 1024 and net[5].ma.num_heads == 8, "AIFI changed")
    for layer in head.decoder.layers:
        require(layer.self_attn.num_heads == layer.cross_attn.n_heads == 8 and layer.cross_attn.n_points == 4,
                "Decoder attention changed")
    for slot, (index, width) in enumerate(zip((15, 18, 21), (80, 40, 20))):
        require(taps[22][0][0][slot] is taps[index][1] and taps[index][1].shape == (1, 256, width, width),
                "Decoder did not consume the fused pyramid")
    require(taps["cbr"][0][0] is taps[15][1] is taps[16][0][0], "CBR/LIF expected fused P3")
    require(torch.equal(records["lif_conv"] + records["lif_residual"], records["lif_pre_bn"]), "LIF pre-BN")
    require(prediction[0].shape == (1, 300, 5) and torch.isfinite(prediction[0]).all(), "Invalid eval prediction")

    def shape(value):
        return list(value.shape) if isinstance(value, torch.Tensor) else [shape(t) for t in value]

    rows = []
    for layer in net:
        args, out = taps[layer.i]
        rows.append(dict(index=layer.i, source=layer.f, module=type(layer).__name__, parameters=count(layer),
                         input=shape(args[0]), output=shape(out[0] if layer is head else out)))
    return dict(layers=rows, stages=stages, cbr_inputs=shape(taps["cbr"][0]),
                cbr_output=shape(records["cbr_after"]), cbr_final_query_and_box=True, lif_pre_bn=True)


def loss_steps(source, batch, amp=False):
    model = deepcopy(source).train()
    model.nc = model.model[-1].nc
    trainer = B2Trainer.__new__(B2Trainer)
    trainer.args = SimpleNamespace(warmup_bias_lr=0.1, lr0=0.0005, weight_decay=0.0001)
    optimizer = trainer.build_optimizer(model, name="AdamW", lr=0.0005, momentum=0.937, decay=0.0001)
    audit_optimizer(model, optimizer)
    # Match the native Trainer API across local and historical PyTorch versions.
    scaler = (torch.amp.GradScaler("cuda", enabled=amp, init_scale=128) if TORCH_2_4
              else torch.cuda.amp.GradScaler(enabled=amp, init_scale=128))
    backbone, lif, cbr = model.model[0], model.model[16], model.model[-1].cbr
    monitored = dict(embed=backbone.patch_embed.conv.weight, lif_output=lif.O_proj.weight,
                     cbr_output=cbr.offset_out.weight, lif_input=lif.B_proj.weight, cbr_input=cbr.p3_proj.weight)
    model.criterion = model.init_criterion()
    parts = {}

    def record(module, args, out):
        parts.update({k: float(v.detach()) for k, v in out.items()})

    handle = model.criterion.register_forward_hook(record)
    steps = []
    for i in range(2):
        optimizer.zero_grad(set_to_none=True)
        before = monitored["embed"].detach().clone()
        with torch.autocast(device_type=batch["img"].device.type, enabled=amp):
            loss, _ = model.loss(batch)
        require(torch.isfinite(loss) and parts["loss_class_aux"] > 0 and parts["loss_class_dn"] > 0,
                "Invalid loss or missing auxiliary/denoising supervision")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        require(all(p.grad is not None for p in monitored.values()), "Disconnected monitored gradient")
        gradients = {k: float(p.grad.norm()) for k, p in monitored.items()}
        require(all(gradients[k] > 0 for k in ("embed", "lif_output", "cbr_output")), "No output gradient")
        for k in ("lif_input", "cbr_input"):
            require((gradients[k] == 0) if i == 0 else (gradients[k] > 0), f"Zero-init gradient issue: {k}")
        norm = nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        change = float((monitored["embed"].detach() - before).abs().max())
        require(change > 0, "Backbone did not update")
        steps.append(dict(loss=float(loss.detach()), parts=parts.copy(), gradient_norm=float(norm),
                          gradients=gradients, embed_max_update=change))
    handle.remove()
    empty = {k: v if k == "img" else v[:0] for k, v in batch.items()}
    optimizer.zero_grad(set_to_none=True)
    no_gt, _ = model.loss(empty)
    no_gt.backward()
    require(torch.isfinite(no_gt), "No-GT loss failed")
    nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
    return dict(steps=steps, input=list(batch["img"].shape), targets=len(batch["cls"]),
                no_gt_fp32_loss=float(no_gt.detach()), matcher=type(model.criterion.matcher).__name__)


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
    fused = restored.fuse(verbose=False)
    device = image.device.type
    report = fusion_protocol(model, fused, image, folder / "fusion", device)
    require(fusion_accepted(report, device, "fp32"), f"Fusion blocked: {report['review']}")
    return dict(status=report["status"], reload_exact=True, input=list(image.shape),
                invariants=report["fusion_invariants"], selection=report["selection"]["kind"],
                tolerances=report["tolerances"], aligned_box_max_error=report["common_id_alignment"]["boxes"]["max_abs_error"],
                fixed_query_max_errors={k: v["max_abs_error"] for k, v in report["fixed_query_replay"].items()})


def run_checks(device="cpu", dataset=None):
    """Run in an isolated preflight process. Only bounded train examples can be read."""
    device = torch.device(device)
    cuda = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    base = RTDETRDetectionModel(str(BASE_YAML), nc=1, verbose=False)
    base_params = count(base)
    del base
    model, _ = build_student()
    stats = complexity(model)
    model.to(device).eval()
    image = torch.rand(1, 3, 640, 640, device=device)
    graph = trace_graph(model, image)
    graph["blocks"] = check_blocks(model.model[0])
    with TemporaryDirectory(prefix="lcbr_b2_checks_") as folder:
        fusion = reload_and_fuse(model, image, Path(folder))
    if dataset is None:
        samples = []
        batch = dict(img=torch.rand(2, 3, 640, 640), cls=torch.zeros(3, 1), batch_idx=torch.tensor([0, 1, 1]),
                     bboxes=torch.tensor([[0.2, 0.5, 0.1, 0.6], [0.5, 0.3, 0.4, 0.1], [0.8, 0.7, 0.1, 0.2]]))
    else:
        batch, samples = real_batch(Path(dataset), size=640, count=2)
    batch = {k: v.to(device) for k, v in batch.items()}
    fp32 = loss_steps(model, batch)
    amp = loss_steps(model, batch, amp=True) if cuda else "NOT_RUN_CPU"
    return dict(status="PASSED", device=str(device), base_parameters=base_params, complexity=stats,
                topology=graph, samples=samples, fp32=fp32, amp=amp, fusion=fusion)
