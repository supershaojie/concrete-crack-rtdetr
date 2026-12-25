"""Deterministic, checkpoint-free B1 initialization and audited native RT-DETR training."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import time_ns
from unittest.mock import patch

import torch

U = Path(__file__).resolve().parents[1] / "ultralytics-main" / "ultralytics"
sys.path.insert(0, str(U.parent))
import ultralytics
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel

if Path(ultralytics.__file__).resolve().parent != U:
    raise RuntimeError(f"Wrong ultralytics import: {ultralytics.__file__}")

MODEL_DIR = U / "cfg/models/rt-detr"
BASE_MODEL = MODEL_DIR / "rtdetr-resnet18-lite-cbr-lif-down.yaml"
MODEL = MODEL_DIR / "rtdetr-starnet-s050-cbr-lif-down.yaml"
ROLES = (
    "project_p5", "aifi", "y5", "up5", "project_p4", "cat4", "fpn4", "y4",
    "up4", "project_p3", "cat3", "fpn3", "lif", "cat_y4", "pan4", "down4",
    "cat_y5", "pan5", "decoder_cbr",
)
# Only these three kernels change shape. Their BN affine parameters and buffers are shared.
INTERFACES = {"project_p5": (512, 128), "project_p4": (256, 64), "project_p3": (128, 32)}


def _head(model):
    """Identify head nodes by operation, arguments and named input edges, including skip connections."""
    start = len(model.yaml["backbone"])
    if len(model.model) != start + len(ROLES) or model.model[-1].nc != 1:
        raise ValueError("Expected the complete single-class LCBR detection path")
    names = dict(enumerate(("raw_p3", "raw_p4", "raw_p5") + ROLES, start - 3))
    result = {}
    for i, spec in enumerate(model.yaml["head"], start):
        module = model.model[i]
        refs = [module.f] if isinstance(module.f, int) else module.f
        inputs = [names[i + f if f < 0 else f] for f in refs]
        result[names[i]] = (module, (type(module), spec[1:], inputs))
    return result


def _digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(f"{key}:{value.dtype}:{tuple(value.shape)}:".encode())
        h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _random_model(path):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        return RTDETRDetectionModel(str(path), nc=1, ch=3, verbose=False)


def build_model():
    """Build both CPU models independently. Never read an initialization checkpoint."""
    source, model = _random_model(BASE_MODEL), _random_model(MODEL)
    origin, target = _head(source), _head(model)
    state = model.state_dict()
    params = dict(model.named_parameters())
    shared, rebuilt = [], []
    for role in ROLES:
        old, old_spec = origin[role]
        new, new_spec = target[role]
        before, after = old.state_dict(), new.state_dict()
        if old_spec != new_spec or before.keys() != after.keys():
            raise ValueError(f"Changed layer semantics or state inventory: {role}")
        if dict(old.named_parameters()).keys() != dict(new.named_parameters()).keys():
            raise ValueError(f"Parameter/buffer role changed: {role}")
        for suffix, value in after.items():
            key = f"model.{new.i}.{suffix}"
            src = before[suffix]
            if role in INTERFACES and suffix == "conv.weight":
                c1, c2 = INTERFACES[role]
                if src.shape != (256, c1, 1, 1) or value.shape != (256, c2, 1, 1):
                    raise ValueError(f"Projection shape changed: {role}")
                rebuilt.append(key)
                continue
            if value.shape != src.shape or value.dtype != src.dtype:
                raise ValueError(f"Unexpected state mismatch: {role}.{suffix}")
            value.copy_(src)
            if not torch.equal(state[key], src):
                raise RuntimeError(f"Transfer failed: {key}")
            shared.append(dict(role=role, source=f"model.{old.i}.{suffix}", target=key,
                               kind="parameter" if key in params else "buffer", shape=list(value.shape)))

    backbone_len = len(model.yaml["backbone"])
    rebuilt.extend(k for k in state if int(k.split(".")[1]) < backbone_len)
    copied = {row["target"] for row in shared}
    if len(set(rebuilt)) != len(rebuilt) or copied & set(rebuilt) or copied | set(rebuilt) != state.keys():
        raise RuntimeError("Incomplete or overlapping state assignment")
    zero = [target["lif"][0].O_proj.weight, *target["decoder_cbr"][0].cbr.offset_out.parameters()]
    if any(torch.count_nonzero(t) for t in zero):
        raise RuntimeError("LIF or CBR lost zero initialization")
    model.nc, model.names = 1, {0: "crack"}
    report = dict(
        seed=42, pretrained=False, backbone_init="random", source=BASE_MODEL.name, source_init="random_nc1",
        shared=shared, rebuilt=rebuilt, missing=[], unexpected=[], shape_mismatch=[], state_sha256=_digest(model),
        summary=dict(shared=len(shared), rebuilt=len(rebuilt), total=len(state),
                     shared_parameters=sum(params[k].numel() for k in copied if k in params),
                     rebuilt_parameters=sum(params[k].numel() for k in rebuilt if k in params)),
    )
    return model, report


def check_optimizer(model, optimizer):
    """Require every parameter, including the unfrozen backbone, exactly once."""
    names = {id(p): name for name, p in model.named_parameters()}
    counts = Counter(id(p) for g in optimizer.param_groups for p in g["params"])
    bad = {name: counts[k] for k, name in names.items() if counts[k] != 1}
    frozen = [name for name, p in model.named_parameters() if not p.requires_grad]
    extra = len(counts.keys() - names.keys())
    if bad or frozen or extra or type(optimizer) is not torch.optim.AdamW:
        raise ValueError(f"{type(optimizer).__name__} coverage: {bad=}, {frozen=}, {extra=}")
    return dict(optimizer="AdamW", tensors=len(names), frozen=frozen, missing_or_duplicate=bad, extra=extra,
                groups=[dict(lr=g["lr"], weight_decay=g["weight_decay"],
                             names=[names[id(p)] for p in g["params"]]) for g in optimizer.param_groups])


@torch.no_grad()
def _check_b1_amp(model):
    """Use a disposable B1 copy, avoiding the stock network download and any student buffer updates."""
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for the B1 AMP check")
    test = deepcopy(model).eval()
    x = torch.linspace(0, 1, 3 * 640 * 640, device=device).view(1, 3, 640, 640)
    with torch.autocast("cuda", dtype=torch.float16):
        pred = test(x)[0]
    if pred.shape != (1, 300, 5) or not torch.isfinite(pred).all():
        raise RuntimeError("Invalid B1 AMP predictions")
    return True


def _no_batch_retry(trainer):
    # BaseTrainer resets this counter each epoch and caps its batch-halving retries at three.
    trainer._oom_retries = 3


def local_asset(file):
    # The stock asset resolver removes apostrophes from existing Windows paths, then queries GitHub.
    if not Path(file).is_file():
        raise FileNotFoundError(file)
    return str(file)


class B1Trainer(RTDETRTrainer):
    """Use native setup, loss, optimizer and EMA. Only an explicit B1 resume may supply weights."""

    @patch("ultralytics.utils.downloads.attempt_download_asset", local_asset)
    def check_resume(self, overrides):
        path = self.args.resume
        if path and not (isinstance(path, (str, Path)) and Path(path).name == "last.pt" and Path(path).is_file()):
            raise ValueError("Resume requires an existing, explicit B1 last.pt")
        super().check_resume(overrides)
        if path and Path(path).resolve() != (Path(self.args.save_dir) / "weights/last.pt").resolve():
            raise ValueError("Checkpoint does not belong to the selected run")

    @patch("ultralytics.utils.downloads.attempt_download_asset", local_asset)
    def final_eval(self):
        return super().final_eval()

    @patch("ultralytics.utils.downloads.attempt_download_asset", local_asset)
    def setup_model(self):
        # Reject implicit sources before BaseTrainer has an opportunity to download/load them.
        allowed = self.last if self.resume else MODEL
        if (self.args.pretrained is not False or not isinstance(self.model, (str, Path))
                or Path(self.model).resolve() != allowed):
            raise ValueError(f"Expected pretrained=False and model={allowed}")
        return super().setup_model()

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.args.pretrained is not False or self.args.seed != 42 or (self.data["nc"], self.data["channels"]) != (1, 3):
            raise ValueError("Expected pretrained=False, seed=42, nc=1 and RGB input")
        if self.args.resume:
            if not isinstance(weights, RTDETRDetectionModel) or Path(weights.pt_path).resolve() != self.last:
                raise ValueError("Only this run's explicit last.pt may be restored")
            expected = weights
            self.init_report = dict(resume=str(self.last), state_sha256=_digest(expected))
        else:
            if weights is not None or Path(cfg or MODEL).resolve() != MODEL:
                raise ValueError("Fresh B1 training must use only the B1 YAML")
            expected, self.init_report = build_model()
        # Stock RTDETRTrainer constructs a fresh student. Strictly load all parameters and buffers,
        # without Model.train's optional weight selection or shape-based partial loading.
        with torch.random.fork_rng(devices=[]):
            model = super().get_model(cfg=str(MODEL), weights=None, verbose=verbose)
        if any(model.yaml[k] != expected.yaml[k] for k in ("backbone", "head", "nc")):
            raise ValueError("Checkpoint topology differs from B1")
        model.load_state_dict(expected.state_dict(), strict=True)
        model.nc, model.names = 1, {0: "crack"}
        if _digest(model) != self.init_report["state_sha256"]:
            raise RuntimeError("Native Trainer reconstruction changed initialized weights or buffers")
        self.init_report["trainer_exact"] = len(model.state_dict())
        return model

    def _setup_train(self):
        if self.batch_size < 1 or self.args.optimizer != "AdamW":
            raise ValueError("AutoBatch and optimizer changes are disabled for B1")
        # Scoped to this single-experiment process. The preflight separately exercises AMP loss/backprop.
        with patch("ultralytics.engine.trainer.check_amp", _check_b1_amp):
            super()._setup_train()
        if self.amp != self.args.amp or _digest(self.model) != self.init_report["state_sha256"]:
            raise RuntimeError("AMP or student initialization changed during Trainer setup")
        self.init_report.update(amp=self.amp, optimizer=check_optimizer(self.model, self.optimizer))
        name = f"resume_{self.start_epoch}_{time_ns()}.json" if self.resume else "initialization.json"
        with (self.save_dir / name).open("x", encoding="utf-8") as file:
            json.dump(self.init_report, file, indent=2)
        self.add_callback("on_train_batch_start", _no_batch_retry)

    def _handle_nan_recovery(self, epoch):
        # Stop before saving a corrupt epoch. Never silently replace the student with checkpoint EMA.
        if not torch.isfinite(self.loss).all() or not torch.isfinite(torch.as_tensor(self.fitness)).all():
            raise FloatingPointError(f"Nonfinite loss or fitness in epoch {epoch + 1}")
        return False
