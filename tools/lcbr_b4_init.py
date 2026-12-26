"""Deterministic, supervised B4 initialization and native RT-DETR trainer integration."""
from __future__ import annotations

import hashlib
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ultralytics-main"))
from init_c19_lif_v1 import MODEL_DIR, require, source_contract
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.modules import Conv, EfficientViTM0Backbone, Index, LIFDown, RTDETRDecoderCBR
from ultralytics.nn.modules.efficientvit_m0 import EViTConvBN, EViTCGA, EViTSE
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import YAML

MODEL_YAML = MODEL_DIR / "rtdetr-efficientvit-m0-cbr-lif-down.yaml"
BASE_YAML = MODEL_DIR / "rtdetr-resnet18-lite-cbr-lif-down.yaml"
SEED = 42
# The two YAMLs have identical head operations. Give every operation a stable role
# and compare its incoming edges by role, even for ops without state.
HEAD = (
    "proj5", "aifi", "y5", "up5", "proj4", "cat4", "fpn4", "y4", "up4",
    "proj3", "cat3", "fpn3", "lif", "pan_cat4", "pan4", "down4", "pan_cat5", "pan5", "decoder_cbr",
)
PROJECTIONS = {"proj5": (512, 192), "proj4": (256, 128), "proj3": (128, 64)}


def head_roles(model):
    layers = model.model
    offset = len(model.yaml["backbone"])
    require(len(layers) == offset + len(HEAD), "Unexpected detector topology")
    roles = dict(zip(range(offset - 3, offset), ("p3", "p4", "p5")))
    result = {}
    for i, (role, definition) in enumerate(zip(HEAD, model.yaml["head"]), offset):
        layer = layers[i]
        sources = layer.f if isinstance(layer.f, list) else [layer.f]
        edges = tuple(roles[j if j >= 0 else i + j] for j in sources)
        result[role] = (layer, edges, definition[1:])
        roles[i] = role
    return result


def verify_backbone(backbone, initial=True):
    """Check the actual module tree after detector setup, including persistent indices and BN exceptions."""
    require(type(backbone) is EfficientViTM0Backbone, "Wrong backbone")
    require([len(s) for s in backbone.stages] == [1, 2, 3] and len(backbone.transitions) == 2, "M0 depth")
    stem = [m.conv for m in backbone.stem if isinstance(m, EViTConvBN)]
    require([(c.in_channels, c.out_channels, c.stride) for c in stem] ==
            [(3, 8, (2, 2)), (8, 16, (2, 2)), (16, 32, (2, 2)), (32, 64, (1, 1))], "M0 stem")
    zero = set()
    for stage in backbone.stages:
        for block in stage:
            zero.update((block.dw0.bn, block.dw1.bn, block.ffn0.project.bn, block.ffn1.project.bn,
                         block.attn.cga.proj[1].bn))
    for t in backbone.transitions:
        zero.update((t.pre[1].project.bn, t.post[1].project.bn))
    pairs = [m for m in backbone.modules() if isinstance(m, EViTConvBN)]
    norms = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    require(len(zero) == 34 and len(norms) == len(pairs) == 112, "Unexpected M0 BN topology")
    require(all(m.conv.bias is None for m in pairs), "Conv-BN bias")
    for bn in norms:
        require((bn.eps, bn.momentum) == (1e-5, 0.1), "M0 BN defaults overwritten")
        if initial:
            require(torch.all(bn.weight == (0 if bn in zero else 1)) and not torch.count_nonzero(bn.bias)
                    and not bn.num_batches_tracked and not torch.count_nonzero(bn.running_mean)
                    and torch.all(bn.running_var == 1), "M0 BN initialization or statistics changed")
    cgas = [m for m in backbone.modules() if isinstance(m, EViTCGA)]
    kernels = [[m.conv.kernel_size[0] for m in a.dws] for a in cgas]
    require(kernels == [[7, 5, 3, 3]] * 6, f"Wrong downstream Q kernels: {kernels}")
    positions = torch.arange(49, device=stem[0].weight.device)
    offsets = sum((x[:, None] - x).abs() * scale for x, scale in ((positions // 7, 7), (positions % 7, 1)))
    for a in cgas:
        require(a.attention_bias_idxs.dtype == torch.long and torch.equal(a.attention_bias_idxs, offsets)
                and "attention_bias_idxs" in a.state_dict() and a.attention_biases.shape == (4, 49)
                and not hasattr(a, "ab"), "Wrong CGA indices or stale bias cache")
        if initial:
            require(not torch.count_nonzero(a.attention_biases), "Nonzero initial CGA biases")
    params = list(backbone.parameters())
    counts = (len(params), len(list(backbone.buffers())), len(backbone.state_dict()), sum(p.numel() for p in params))
    require(counts == (350, 342, 692, 2155680), f"M0 state mismatch: {counts}")
    if initial:
        require(all(p.requires_grad for p in params), "Frozen backbone")
    conv = sum(m.conv.weight.numel() for m in pairs)
    bn_channels = sum(m.num_features for m in norms)
    se = sum(p.numel() for m in backbone.modules() if isinstance(m, EViTSE) for p in m.parameters())
    bias = sum(m.attention_biases.numel() for m in cgas)
    require((conv, bn_channels, se, bias) == (1961432, 14136, 164800, 1176), "Wrong parameter decomposition")
    return dict(parameter_tensors=counts[0], buffers=counts[1], states=counts[2], parameters=counts[3],
                pairs=len(pairs), conv=conv, bn_channels=bn_channels, se=se, attention_biases=bias,
                zero_gamma=[n for n, m in backbone.named_modules() if m in zero], q_kernels=kernels)


def verify_student(model):
    require(type(model) is RTDETRDetectionModel, "Expected native RT-DETR")
    spec = YAML.load(MODEL_YAML)
    require(all(model.yaml[k] == spec[k] for k in ("nc", "backbone", "head")), "Not the B4 YAML")
    net = model.model
    require(len(net) == 23 and type(net[0]) is EfficientViTM0Backbone, "Not B4 EfficientViT-M0")
    for i in (1, 2, 3):
        require(type(net[i]) is Index and net[i].f == 0 and net[i].index == i - 1, "Unexpected feature tap")
    require(sum(type(m) is LIFDown for m in model.modules()) == 1 and type(net[16]) is LIFDown
            and hasattr(net[16], "bn") and type(net[19]) is Conv, "Changed PAN downsampling")
    head = net[-1]
    require(type(head) is RTDETRDecoderCBR and head.f == [15, 18, 21] and head.nc == 1
            and head.num_queries == 300 and head.hidden_dim == 256 and len(head.decoder.layers) == 3
            and head.decoder.eval_idx == 2 and head.cbr.p3_proj.in_channels == 256, "Changed decoder")
    for i, channels in ((13, 64), (8, 128), (4, 192)):
        require(type(net[i]) is Conv and net[i].conv.weight.shape == (256, channels, 1, 1), "Changed projection")


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def digest(items):
    return hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(items.items())).encode()).hexdigest()


def model_hash(model):
    return digest({k: tensor_hash(v) for k, v in model.state_dict().items()})


def build_student(trainer=None):
    """Use separate CPU RNG scopes. Never load a checkpoint for a fresh student."""
    source_contract()
    if trainer is None:
        trainer = RTDETRTrainer.__new__(RTDETRTrainer)
        trainer.data = dict(nc=1, channels=3)
    require((trainer.data["nc"], trainer.data["channels"]) == (1, 3), "Expected crack RGB")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        base = RTDETRDetectionModel(str(BASE_YAML), nc=1, verbose=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        student = RTDETRTrainer.get_model(trainer, cfg=str(MODEL_YAML), weights=None, verbose=False)
    verify_student(student)
    audit = verify_backbone(student.model[0])
    student.nc, student.names = 1, {0: "crack"}
    origin, target = head_roles(base), head_roles(student)
    shared, rebuilt = {}, {}
    for key, value in student.model[0].state_dict().items():
        rebuilt["model.0." + key] = tensor_hash(value)
    with torch.no_grad():
        for role in HEAD:
            src, *before = origin[role]
            dst, *after = target[role]
            require(before == after and type(src) is type(dst), f"Head semantics changed at {role}")
            old, new = src.state_dict(), dst.state_dict()
            require(old.keys() == new.keys(), f"Changed state roles at {role}")
            params = dict(dst.named_parameters())
            require(params.keys() == dict(src.named_parameters()).keys(), f"Parameter roles changed at {role}")
            for name, value in new.items():
                key = f"model.{dst.i}.{name}"
                if role in PROJECTIONS and name == "conv.weight":
                    require((old[name].size(1), value.size(1)) == PROJECTIONS[role], f"Wrong widths at {role}")
                    rebuilt[key] = tensor_hash(value)
                    continue
                require(value.shape == old[name].shape and value.dtype == old[name].dtype, f"Mismatch at {key}")
                value.copy_(old[name])
                require(torch.equal(value, old[name]), f"Transfer failed at {key}")
                shared[key] = dict(role=role, source=f"model.{src.i}.{name}", shape=list(value.shape),
                                   kind="parameter" if name in params else "buffer", sha256=tensor_hash(value))

    require(set(student.state_dict()) == shared.keys() | rebuilt.keys(), "Unclassified state")
    require(all(torch.count_nonzero(p) == 0 for p in (
        student.model[16].O_proj.weight, *student.model[-1].cbr.offset_out.parameters()
    )), "Changed LIF/CBR zero initialization")
    common = {v["source"]: v["sha256"] for v in shared.values()}
    shared_tensors = sum(s["kind"] == "parameter" for s in shared.values())
    require(not shared.keys() & rebuilt.keys() and len(common) == len(shared), "Duplicate state assignment")
    require((len(shared), shared_tensors, len(rebuilt), len(list(student.parameters())),
             len(list(student.buffers())), len(student.state_dict())) == (411, 273, 695, 626, 480, 1106),
            "Wrong B4 parameter/buffer partition")
    report = dict(backbone=audit, shared_tensors=shared_tensors, shared_buffers=len(shared) - shared_tensors,
                  duplicate=[], shared_states=len(shared), rebuilt_states=len(rebuilt),
                  shared_parameters=sum(p.numel() for k, p in student.named_parameters() if k in shared),
                  seed=SEED, nc=1, pretrained=False, backbone_init="random",
                  source="fresh nc=1 C19+LIF (no checkpoint)", shared=shared, rebuilt=rebuilt,
                  missing=[], unexpected=[], mismatched=[], shared_sha256=digest(common),
                  model_sha256=model_hash(student))
    require(report["shared_parameters"] == 8720421, "Shared detector parameter count drift")
    if torch.__version__ == "2.7.1+cu118":
        require(report["shared_sha256"] == "5e72cd8b5662a117cb1b4ee0b3f758f1cb0c39572430cbb11cb20e1e0848a1de",
                "Shared initialization differs on the reference PyTorch build")
    return student, report


class B4Trainer(RTDETRTrainer):
    """Fresh runs initialize inside native setup_model. Only explicit resume restores weights."""

    def check_resume(self, overrides):
        if self.args.resume:
            path = Path(self.args.save_dir) / "weights/last.pt"
            require(self.args.resume == str(path) and path.is_file(), "Refuse implicit resume or unrelated weights")
        super().check_resume(overrides)

    def setup_model(self):
        expected = self.last if self.resume else MODEL_YAML
        require(self.args.pretrained is False and Path(self.model).resolve() == expected,
                "Unexpected pretraining or model path")
        return super().setup_model()

    def _handle_nan_recovery(self, epoch):
        # Native recovery can implicitly restore last.pt. Require explicit resume instead.
        require(torch.isfinite(self.loss).all() and torch.isfinite(torch.as_tensor(self.fitness)).all(),
                f"Nonfinite loss or fitness at epoch {epoch + 1}")
        return False

    def _setup_train(self):
        # Avoid the download of YOLO26n used by the stock AMP check. Probe an isolated B4 copy.
        with patch("ultralytics.engine.trainer.check_amp", amp_probe):
            super()._setup_train()
        require(model_hash(self.model) == self.init_report["model_sha256"], "State changed during Trainer setup")
        verify_backbone(self.model.model[0], initial=not self.resume)
        self.add_callback("on_train_batch_start", disable_oom_retry)

    def get_model(self, cfg=None, weights=None, verbose=True):
        require(self.args.pretrained is False, "External pretraining forbidden")
        if self.resume:
            require(weights is not None, "Resume requires B4 last.pt")
            verify_student(weights)
            model = super().get_model(cfg=deepcopy(cfg), weights=None, verbose=False)
            model.load_state_dict(weights.state_dict(), strict=True)
            verify_student(model)
            require(model_hash(weights) == model_hash(model), "Inexact B4 resume state")
            self.init_report = dict(resume=str(self.last), model_sha256=model_hash(model))
            return model
        require(weights is None and Path(cfg).resolve() == MODEL_YAML, "Unexpected initializer")
        model, self.init_report = build_student(self)
        return model


@torch.no_grad()
def amp_probe(model):
    device = next(model.parameters()).device
    require(device.type == "cuda", "CUDA required for AMP")
    x = torch.linspace(0, 1, 3 * 640 * 640, device=device).view(1, 3, 640, 640)
    probe = deepcopy(model).eval()
    with torch.autocast(device_type="cuda"):
        preds = probe(x)[0]
    require(preds.shape == (1, 300, 5) and torch.isfinite(preds).all(), "B4 AMP check failed")
    return True


def disable_oom_retry(trainer):
    # Native Trainer uses this counter to halve the batch on first-epoch OOM.
    trainer._oom_retries = 3


def audit_optimizer(model, optimizer):
    params = dict(model.named_parameters())
    require(type(optimizer) is torch.optim.AdamW, "AdamW required")
    counts = Counter(id(p) for group in optimizer.param_groups for p in group["params"])
    require(all(p.requires_grad and counts[id(p)] == 1 for p in params.values())
            and len(counts) == len(params), "Frozen, missing, foreign or duplicate optimizer parameter")
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    tables = {k: dict(group=groups[id(p)]["param_group"], decay=groups[id(p)]["weight_decay"])
              for k, p in params.items() if k.endswith(".attention_biases")}
    require(len(tables) == 6 and all(v == dict(group="bias", decay=0.0) for v in tables.values()),
            "Attention biases must follow the native no-decay bias policy")
    return dict(optimizer="AdamW", attention_biases=tables, covered=len(params), backbone=len(list(model.model[0].parameters())),
                groups=[dict(role=g["param_group"], count=len(g["params"]), decay=g["weight_decay"])
                        for g in optimizer.param_groups])


def check_rebuild():
    """Exercise BaseTrainer.setup_model with the same YAML/False pair used at launch."""
    expected, report = build_student()
    trainer = B4Trainer.__new__(B4Trainer)
    trainer.data = dict(nc=1, channels=3)
    trainer.model = str(MODEL_YAML)
    trainer.args = SimpleNamespace(pretrained=False)
    trainer.resume = False
    require(trainer.setup_model() is None and trainer.init_report == report, "Trainer initialization mismatch")
    actual = trainer.model.state_dict()
    require(all(torch.equal(v, actual[k]) for k, v in expected.state_dict().items()),
            "Trainer did not reconstruct the exact student")
    optimizer = trainer.build_optimizer(trainer.model, name="AdamW", lr=0.0005, momentum=0.937, decay=0.0001)
    return dict(**report, trainer_exact=True, optimizer=audit_optimizer(trainer.model, optimizer))
