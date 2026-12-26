"""Deterministic, supervised B5 initialization and native RT-DETR trainer integration."""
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
from ultralytics.nn.modules import Conv, ConvNeXtV2AttoBackbone, Index, LIFDown, RTDETRDecoderCBR
from ultralytics.nn.modules.convnextv2_atto import ConvNeXtV2GRN
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import LOGGER, YAML

MODEL_YAML = MODEL_DIR / "rtdetr-convnextv2-atto-0p8x-cbr-lif-down.yaml"
BASE_YAML = MODEL_DIR / "rtdetr-resnet18-lite-cbr-lif-down.yaml"
SEED = 42
# The two YAMLs have identical head operations. Give every operation a stable role
# and compare its incoming edges by role, even for ops without state.
HEAD = (
    "proj5", "aifi", "y5", "up5", "proj4", "cat4", "fpn4", "y4", "up4",
    "proj3", "cat3", "fpn3", "lif", "pan_cat4", "pan4", "down4", "pan_cat5", "pan5", "decoder_cbr",
)
PROJECTIONS = {"proj5": (512, 256), "proj4": (256, 128), "proj3": (128, 64)}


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


def verify_student(model):
    require(type(model) is RTDETRDetectionModel, "Expected native RT-DETR")
    spec = YAML.load(MODEL_YAML)
    require(all(model.yaml[k] == spec[k] for k in ("nc", "backbone", "head")), "Not the B5 YAML")
    net = model.model
    require(len(net) == 23 and type(net[0]) is ConvNeXtV2AttoBackbone, "Not B5 ConvNeXtV2-Atto ×0.8")
    for i in (1, 2, 3):
        require(type(net[i]) is Index and net[i].f == 0 and net[i].index == i - 1, "Unexpected feature tap")
    require(sum(type(m) is LIFDown for m in model.modules()) == 1 and type(net[16]) is LIFDown
            and hasattr(net[16], "bn") and type(net[19]) is Conv, "Changed PAN downsampling")
    head = net[-1]
    require(type(head) is RTDETRDecoderCBR and head.f == [15, 18, 21] and head.nc == 1
            and head.num_queries == 300 and head.hidden_dim == 256 and len(head.decoder.layers) == 3
            and head.decoder.eval_idx == 2 and head.cbr.p3_proj.in_channels == 256, "Changed decoder")
    for i, channels in ((13, 64), (8, 128), (4, 256)):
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
    student.nc, student.names = 1, {0: "crack"}
    origin, target = head_roles(base), head_roles(student)
    shared, rebuilt = {}, {}
    for module in student.model[0].modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear, torch.nn.LayerNorm)):
            require(torch.count_nonzero(module.bias) == 0, "Backbone bias overwritten")
        if isinstance(module, torch.nn.LayerNorm):
            require(module.eps == 1e-6 and torch.all(module.weight == 1), "Backbone LayerNorm changed")
        if isinstance(module, ConvNeXtV2GRN):
            require(all(torch.count_nonzero(p) == 0 for p in module.parameters()), "GRN must start at identity")
    for key, value in student.model[0].state_dict().items():
        rebuilt["model.0." + key] = tensor_hash(value)
    with torch.no_grad():
        for role in HEAD:
            src, *before = origin[role]
            dst, *after = target[role]
            require(before == after and type(src) is type(dst), f"Head semantics changed at {role}")
            require({k: type(m) for k, m in src.named_modules()} == {k: type(m) for k, m in dst.named_modules()},
                    f"Internal module type changed at {role}")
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
                                   kind="parameter" if name in params else "buffer",
                                   dtype=str(value.dtype), sha256=tensor_hash(value))

    require(set(student.state_dict()) == shared.keys() | rebuilt.keys(), "Unclassified state")
    require(all(torch.count_nonzero(p) == 0 for p in (
        student.model[16].O_proj.weight, *student.model[-1].cbr.offset_out.parameters()
    )), "Changed LIF/CBR zero initialization")
    common = {v["source"]: v["sha256"] for v in shared.values()}
    tensors = sum(v["kind"] == "parameter" for v in shared.values())
    require(len(common) == len(shared) == 411 and tensors == 273 and len(rebuilt) == 139
            and len(student.state_dict()) == 550 and len(list(student.parameters())) == 412
            and shared.keys().isdisjoint(rebuilt), "Unexpected or duplicate B5 state")
    if str(torch.__version__) == "2.7.1+cu118":
        require(digest(common) == "5e72cd8b5662a117cb1b4ee0b3f758f1cb0c39572430cbb11cb20e1e0848a1de",
                "Shared initialization differs from the same PyTorch build")
    report = dict(shared_tensors=tensors, buffers=len(shared) - tensors, duplicates=[], width_mult=0.8,
                  shared_states=len(shared), rebuilt_states=len(rebuilt),
                  shared_parameters=sum(p.numel() for k, p in student.named_parameters() if k in shared),
                  seed=SEED, nc=1, pretrained=False, backbone_init="random",
                  source="fresh nc=1 C19+LIF (no checkpoint)", shared=shared, rebuilt=rebuilt,
                  missing=[], unexpected=[], mismatched=[], shared_sha256=digest(common),
                  model_sha256=model_hash(student))
    require(report["shared_parameters"] == 8720421, "Changed shared parameter count")
    return student, report


class B5Trainer(RTDETRTrainer):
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

    def build_optimizer(self, model, name="AdamW", lr=0.0005, momentum=0.937, decay=0.0001, iterations=1e5):
        """Keep native group ordering and bias warmup. GRN affine tensors belong with norm weights."""
        require(name == "AdamW", "B5 requires AdamW")
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        weight, norm, bias = optimizer.param_groups
        require([g["param_group"] for g in (weight, norm, bias)] == ["weight", "bn", "bias"],
                "Trainer optimizer convention changed")
        affine = [p for m in model.model[0].modules() if isinstance(m, ConvNeXtV2GRN) for p in m.parameters()]
        ids = {id(p) for p in affine}
        require(len(ids) == 24 and ids <= {id(p) for p in weight["params"]}, "Unexpected GRN group")
        weight["params"] = [p for p in weight["params"] if id(p) not in ids]
        norm["params"].extend(affine)
        names = {id(p): k for k, p in model.named_parameters()}
        for group in optimizer.param_groups:
            group["param_names"] = [names[id(p)] for p in group["params"]]
        summary = audit_optimizer(model, optimizer)
        LOGGER.info("B5 AdamW after GRN regrouping: " + ", ".join(
            f"{g['role']}={g['count']} (decay={g['decay']})" for g in summary["groups"]
        ))
        return optimizer

    def _load_checkpoint_state(self, ckpt):
        """PyTorch maps optimizer state by position. Validate identities before loading it."""
        saved = ckpt["optimizer"]
        expected = self.optimizer.state_dict()["param_groups"]
        fields = ("params", "param_names", "param_group", "weight_decay")
        require(len(expected) == len(saved["param_groups"]) and all(
            group.get(k) == original[k] for original, group in zip(expected, saved["param_groups"]) for k in fields
        ), "AdamW membership, order or decay changed")
        require(isinstance(ckpt.get("scaler"), dict) and bool(ckpt["scaler"]) == self.scaler.is_enabled()
                and ckpt.get("ema") and ckpt["updates"] > 0, "Incomplete AMP/EMA checkpoint")
        require(set(saved["state"]) == {i for g in expected for i in g["params"]}, "Missing AdamW state")
        for original, group in zip(expected, self.optimizer.param_groups):
            for index, param in zip(original["params"], group["params"]):
                state = saved["state"][index]
                require(state["step"] > 0 and all(state[k].shape == param.shape and torch.isfinite(state[k]).all()
                        for k in ("exp_avg", "exp_avg_sq")), f"Invalid AdamW state at {index}")
        super()._load_checkpoint_state(ckpt)
        audit_optimizer(self.model, self.optimizer)
        require(self.scaler.state_dict() == ckpt["scaler"] and self.ema.updates == ckpt["updates"]
                and model_hash(self.ema.ema) == model_hash(ckpt["ema"]), "EMA or scaler restore mismatch")

    def _handle_nan_recovery(self, epoch):
        # Native recovery can implicitly restore last.pt. Require explicit resume instead.
        require(torch.isfinite(self.loss).all() and torch.isfinite(torch.as_tensor(self.fitness)).all(),
                f"Nonfinite loss or fitness at epoch {epoch + 1}")
        return False

    def _setup_train(self):
        # Avoid the download of YOLO26n used by the stock AMP check. Probe an isolated B5 copy.
        with patch("ultralytics.engine.trainer.check_amp", amp_probe):
            super()._setup_train()
        require(model_hash(self.model) == self.init_report["model_sha256"], "State changed during Trainer setup")
        self.add_callback("on_train_batch_start", disable_oom_retry)

    def get_model(self, cfg=None, weights=None, verbose=True):
        require(self.args.pretrained is False, "External pretraining forbidden")
        if self.resume:
            require(weights is not None, "Resume requires B5 last.pt")
            verify_student(weights)
            model = super().get_model(cfg=deepcopy(cfg), weights=None, verbose=False)
            model.load_state_dict(weights.state_dict(), strict=True)
            verify_student(model)
            require(model_hash(weights) == model_hash(model), "Inexact B5 resume state")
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
    require(preds.shape == (1, 300, 5) and torch.isfinite(preds).all(), "B5 AMP check failed")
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
    names = {id(p): k for k, p in params.items()}
    groups = []
    for group in optimizer.param_groups:
        ordered = [names[id(p)] for p in group["params"]]
        require(group.get("param_names") == ordered, "AdamW parameter order changed")
        groups.append(dict(role=group["param_group"], count=len(ordered), decay=group["weight_decay"],
                           lr=group["lr"], names=ordered, scalars=sum(p.numel() for p in group["params"])))
    grn = {k for k in params if k.startswith("model.0.") and ".grn." in k}
    scalars = sum(params[k].numel() for k in grn)
    require(len(params) == 412 and len(grn) == 24 and scalars == 11776 and grn <= set(groups[1]["names"])
            and groups[1]["role"] == "bn" and groups[1]["decay"] == 0, "Incorrect GRN optimizer coverage")
    order = "\n".join(f"{g['role']}:{key}" for g in groups for key in g["names"])
    return dict(optimizer="AdamW", covered=len(params), backbone=len(list(model.model[0].parameters())),
                grn_scalars=scalars, groups=groups, order_sha256=hashlib.sha256(order.encode()).hexdigest())


def check_rebuild():
    """Exercise BaseTrainer.setup_model with the same YAML/False pair used at launch."""
    expected, report = build_student()
    trainer = B5Trainer.__new__(B5Trainer)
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
