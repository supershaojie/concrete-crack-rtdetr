"""Read-only crack_det and byte-verified replay of the 109-field C19+LIF recipe."""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT = "lcbr_b1_starnet_s050_v1_e200_b16_seed42"
ARGS_HASH = "31029c8d3bcf0e2dc3cb7107fa7db316f37cd954eba21bf4fc854e2070fc476b"


def recipe(root, data, device):
    from b1_init import MODEL
    from init_lif_down import require

    # The archived launch differs from the checked-in plan only in the old model path.
    raw = (ROOT / "docs/c19_lif_v1/resolved_formal_config.yaml").read_bytes().replace(b"\r\n", b"\n")
    raw = raw.replace(b"Crack_RTDETR-c19-lif-v1/", b"Crack_RTDETR-c19-lif-v1-gatefix/")
    require(hashlib.sha256(raw).hexdigest() == ARGS_HASH, "Historical training recipe changed")
    original = yaml.safe_load(raw)
    args = dict(original, model=str(MODEL), data=str(data), device=device, pretrained=False,
                name=EXPERIMENT, project=str(root / "runs"), save_dir=str(root / "runs" / EXPERIMENT))
    reasons = dict(model="S050 detection YAML", pretrained="seed 42, no external weights",
                   name="B1 identity", project="isolated runs", save_dir="isolated run",
                   data="explicit path, same inventory", device="explicit single GPU")
    diff = {k: dict(old=original[k], new=v, reason=reasons[k]) for k, v in args.items() if original[k] != v}
    return args, diff


def verify_data(path):
    from c19_lif_v1_data import dataset_inventory
    from init_lif_down import require, sha256

    spec = yaml.safe_load(path.read_bytes())
    expected = yaml.safe_load((ROOT / "docs/c19_lif_v1/c2_data.yaml").read_bytes())
    root = Path(spec["path"])
    expected["path"] = str(spec["path"])
    require(root.is_absolute() and spec == expected, f"Expected absolute crack_det path and splits {expected}, got {spec}")
    actual = dataset_inventory(root)
    frozen = json.loads((ROOT / "configs/b1_inventory.json").read_text(encoding="utf-8"))
    mismatches = {f"{split}.{k}": dict(expected=v, actual=actual[split][k])
                  for split, fields in frozen.items() for k, v in fields.items() if actual[split][k] != v}
    require(not mismatches, f"crack_det inventory mismatch: {mismatches}")
    return dict(inventory=actual, data_sha256=sha256(path), data_config=spec)


@contextmanager
def read_only():
    """No shared .cache loads/writes, JPEG repair, asset lookup or font downloads in this process."""
    from tempfile import TemporaryDirectory

    from matplotlib import font_manager

    from b1_init import local_asset
    from ultralytics.data import dataset, utils
    from ultralytics.models.rtdetr.val import RTDETRDataset
    from ultralytics.utils import callbacks, plotting

    font = font_manager.findfont("DejaVu Sans")
    verify = dataset.verify_image_label

    def scan(args):
        result = verify(args)
        if result[-2] or result[-5]:
            raise ValueError(f"Missing/corrupt input: {args[0]} {result[-1]}")
        return result

    def no_cache(*args):
        raise FileNotFoundError

    class ReadOnlyOps:
        @staticmethod
        def exif_transpose(image):
            raise ValueError("Input JPEG repair disabled")

    with ExitStack() as stack:
        # BaseDataset.load_image consults (and may delete) .npy files even with cache=False.
        # Point that lookup at a private empty directory before dataloader workers are started.
        blank = Path(stack.enter_context(TemporaryDirectory(prefix="b1_npy_"))) / "absent.npy"
        initialize = RTDETRDataset.__init__

        def no_disk_cache(self, *args, **kwargs):
            if kwargs.get("cache"):
                raise ValueError("B1 requires cache=False")
            initialize(self, *args, **kwargs)
            self.npy_files = [blank] * len(self.im_files)

        for obj, name, value in (
            (RTDETRDataset, "__init__", no_disk_cache),
            (callbacks, "add_integration_callbacks", lambda instance: None),
            (dataset, "load_dataset_cache_file", no_cache),
            (dataset, "save_dataset_cache_file", lambda prefix, path, x, version: x.update(version=version)),
            (dataset, "verify_image_label", scan),
            (utils, "ImageOps", ReadOnlyOps),
            (utils, "check_font", lambda *a: font),
            (plotting, "check_font", lambda *a: font),
        ):
            stack.enter_context(patch.object(obj, name, value))
        stack.enter_context(patch("ultralytics.utils.downloads.attempt_download_asset", local_asset))
        stack.enter_context(patch("ultralytics.nn.autobackend.attempt_download_asset", local_asset))
        yield


def make_trainer(args, resume=False):
    from b1_init import B1Trainer
    from init_lif_down import require

    expected = args.copy()
    if resume:
        last = str(Path(args["save_dir"]) / "weights/last.pt")
        expected.update(model=last, resume=last)
    trainer = B1Trainer(overrides=expected.copy())
    actual = vars(trainer.args)
    changes = {k: (v, actual.get(k)) for k, v in expected.items()
               if k not in actual or type(actual[k]) is not type(v) or actual[k] != v}
    require(not changes and actual.keys() == expected.keys(), f"Trainer recipe drift: {changes}, {actual.keys() ^ expected.keys()}")
    require(trainer.data["names"] == {0: "crack"} and not trainer.ddp, "Wrong class mapping or device count")
    return trainer


def capacity(identity, folder):
    """One real augmented B16 batch in a disposable native training setup. No loop or optimizer step."""
    import torch
    from init_lif_down import require

    args = dict(identity["args"], project=str(folder), save_dir=str(folder / EXPERIMENT))
    trainer = make_trainer(args)
    torch.cuda.reset_peak_memory_stats()
    trainer._setup_train()
    require(trainer.amp and trainer.model.nc == 1, "AMP/nc changed")
    for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
        expected = identity["inventory"][split]
        labels = loader.dataset.labels
        require(len(labels) == expected["images"] and sum(len(lb["cls"]) for lb in labels) == expected["boxes"],
                f"Unexpected effective {split} inventory after label scan")
    trainer.model.train()
    with torch.autocast("cuda", dtype=torch.float16):
        batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
        require(tuple(batch["img"].shape) == (16, 3, 640, 640) and len(batch["cls"]) > 0, "Capacity batch drift")
        loss, _ = trainer.model(batch)
    require(torch.isfinite(loss).all(), "Nonfinite B16 loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 10.0, error_if_nonfinite=True)
    require(norm > 0, "Empty B16 gradients")
    return dict(batch=16, imgsz=640, amp=True, loss=float(loss.detach()), grad_norm=float(norm),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), optimizer_steps=0,
                state_sha256=trainer.init_report["state_sha256"], status="PASSED")
