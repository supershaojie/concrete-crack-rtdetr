"""Deterministic, supervised B6 initialization and native RT-DETR trainer integration."""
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
from ultralytics.nn.modules import Conv, EfficientFormerV2S0Backbone, Index, LIFDown, RTDETRDecoderCBR
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import YAML

MODEL_YAML = MODEL_DIR / "rtdetr-efficientformerv2-s0-0p75x-cbr-lif-down.yaml"
BASE_YAML = MODEL_DIR / "rtdetr-resnet18-lite-cbr-lif-down.yaml"
SEED = 42
SHARED_REFERENCE = "5e72cd8b5662a117cb1b4ee0b3f758f1cb0c39572430cbb11cb20e1e0848a1de"
# The two YAMLs have identical head operations. Give every operation a stable role
# and compare its incoming edges by role, even for ops without state.
HEAD = (
    "proj5", "aifi", "y5", "up5", "proj4", "cat4", "fpn4", "y4", "up4",
    "proj3", "cat3", "fpn3", "lif", "pan_cat4", "pan4", "down4", "pan_cat5", "pan5", "decoder_cbr",
)
PROJECTIONS = {"proj5": (512, 136), "proj4": (256, 72), "proj3": (128, 40)}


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
    require(all(model.yaml[k] == spec[k] for k in ("nc", "backbone", "head")), "Not the B6 YAML")
    net = model.model
    require(len(net) == 23 and type(net[0]) is EfficientFormerV2S0Backbone, "Not B6 EfficientFormerV2-S0 x0.75")
    for i in (1, 2, 3):
        require(type(net[i]) is Index and net[i].f == 0 and net[i].index == i - 1, "Unexpected feature tap")
    require(sum(type(m) is LIFDown for m in model.modules()) == 1 and type(net[16]) is LIFDown
            and hasattr(net[16], "bn") and type(net[19]) is Conv, "Changed PAN downsampling")
    head = net[-1]
    require(type(head) is RTDETRDecoderCBR and head.f == [15, 18, 21] and head.nc == 1
            and head.num_queries == 300 and head.hidden_dim == 256 and len(head.decoder.layers) == 3
            and head.decoder.eval_idx == 2 and head.cbr.p3_proj.in_channels == 256, "Changed decoder")
    for i, channels in ((13, 40), (8, 72), (4, 136)):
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
    for key, value in student.model[0].state_dict().items():
        rebuilt["model.0." + key] = tensor_hash(value)
    with torch.no_grad():
        for role in HEAD:
            src, *before = origin[role]
            dst, *after = target[role]
            require(before == after and type(src) is type(dst), f"Head semantics changed at {role}")
            require([(k, type(m)) for k, m in src.named_modules()] ==
                    [(k, type(m)) for k, m in dst.named_modules()], f"Changed child type at {role}")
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
    params = dict(student.named_parameters())
    buffers = dict(student.named_buffers())
    state = student.state_dict()
    shared_params = params.keys() & shared.keys()
    indices = sorted(buffers.keys() - state.keys())
    require(all(k.endswith(".attention_bias_idxs") and buffers[k].dtype == torch.long for k in indices),
            "Unexpected nonpersistent buffers")
    require(len(common) == len(shared) and shared.keys().isdisjoint(rebuilt), "Duplicate state assignment")
    require(all(p.requires_grad for p in params.values()), "Frozen student parameter")
    counts = dict(shared_states=len(shared), shared_parameters=sum(params[k].numel() for k in shared_params),
                  shared_tensors=len(shared_params), shared_buffers=len(shared) - len(shared_params),
                  rebuilt_states=len(rebuilt), backbone_states=len(student.model[0].state_dict()),
                  parameters=len(params), buffers=len(state.keys() - params.keys()), nonpersistent=len(indices),
                  model_states=len(state))
    expected = dict(shared_states=411, shared_parameters=8720421, shared_tensors=273, shared_buffers=138,
                    rebuilt_states=562, backbone_states=559, parameters=613, buffers=360, nonpersistent=5,
                    model_states=973)
    require(counts == expected, f"Student state accounting changed: {counts} expected {expected}")
    if sys.platform == "win32" and torch.__version__ == "2.7.1+cu118":
        require(digest(common) == SHARED_REFERENCE, "Shared state differs on reference PyTorch build")
    report = dict(**counts, nonpersistent_keys=indices, shared_reference_match=digest(common) == SHARED_REFERENCE,
                  seed=SEED, nc=1, pretrained=False, backbone_init="random",
                  source="fresh nc=1 C19+LIF (no checkpoint)", shared=shared, rebuilt=rebuilt,
                  missing=[], unexpected=[], duplicates=[], mismatched=[], shared_sha256=digest(common),
                  model_sha256=model_hash(student))
    return student, report


class B6Trainer(RTDETRTrainer):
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
        # Avoid the download of YOLO26n used by the stock AMP check. Probe an isolated B6 copy.
        with patch("ultralytics.engine.trainer.check_amp", amp_probe):
            super()._setup_train()
        require(model_hash(self.model) == self.init_report["model_sha256"], "State changed during Trainer setup")
        self.add_callback("on_train_batch_start", disable_oom_retry)

    def get_model(self, cfg=None, weights=None, verbose=True):
        require(self.args.pretrained is False, "External pretraining forbidden")
        if self.resume:
            require(weights is not None, "Resume requires B6 last.pt")
            verify_student(weights)
            model = super().get_model(cfg=deepcopy(cfg), weights=None, verbose=False)
            model.load_state_dict(weights.state_dict(), strict=True)
            verify_student(model)
            require(model_hash(weights) == model_hash(model), "Inexact B6 resume state")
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
    require(preds.shape == (1, 300, 5) and torch.isfinite(preds).all(), "B6 AMP check failed")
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
    names = {id(p): name for name, p in params.items()}
    groups = []
    for group in optimizer.param_groups:
        members = [names[id(p)] for p in group["params"]]
        groups.append(dict(role=group["param_group"], count=len(members), lr=group["lr"],
                           decay=group["weight_decay"], parameters=members))
    roles = {k: g["role"] for g in groups for k in g["parameters"]}
    scales = {k: role for k, role in roles.items() if ".layer_scale_" in k}
    biases = {k: role for k, role in roles.items() if k.endswith(".attention_biases")}
    require(len(scales) == 18 and set(scales.values()) == {"weight"}, f"LayerScale group mismatch {scales}")
    require(len(biases) == 5 and set(biases.values()) == {"bias"}, f"Bias group mismatch {biases}")
    require(all(id(b) not in counts for b in model.buffers()), "Unexpected buffer in AdamW")
    return dict(optimizer="AdamW", covered=len(params), backbone=len(list(model.model[0].parameters())),
                groups=groups, layer_scales=scales, attention_biases=biases)


def check_rebuild():
    """Exercise BaseTrainer.setup_model with the same YAML/False pair used at launch."""
    rng = torch.get_rng_state()
    expected, report = build_student()
    trainer = B6Trainer.__new__(B6Trainer)
    trainer.data = dict(nc=1, channels=3)
    trainer.model = str(MODEL_YAML)
    trainer.args = SimpleNamespace(pretrained=False)
    trainer.resume = False
    require(trainer.setup_model() is None and trainer.init_report == report, "Trainer initialization mismatch")
    actual = trainer.model.state_dict()
    require(all(torch.equal(v, actual[k]) for k, v in expected.state_dict().items()),
            "Trainer did not reconstruct the exact student")
    require(torch.equal(rng, torch.get_rng_state()), "Setup changed caller CPU random state")
    # Index buffers are intentionally absent from state_dict but must be deterministic too.
    actual_buffers = dict(trainer.model.named_buffers())
    require(all(torch.equal(v, actual_buffers[k]) for k, v in expected.named_buffers()), "Trainer buffers changed")
    optimizer = trainer.build_optimizer(trainer.model, name="AdamW", lr=0.0005, momentum=0.937, decay=0.0001)
    return dict(**report, trainer_exact=True, optimizer=audit_optimizer(trainer.model, optimizer))
