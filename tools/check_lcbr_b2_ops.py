"""Bounded CPU fixtures for B2 lifecycle checks. No epoch loop and no production files."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

# Initialize settings before importing the repository in this standalone test.
if __name__ == "__main__":
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b2_fixture_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b2 import (
    B2Trainer, EXPERIMENT, YAML, atomic_json, differences, postprocess, read_only_data, recipe,
    require, resume_args, sha256, train, training_record, verify_gate, verify_record,
)
from lcbr_b2_data import EXPECTED
from lcbr_b2_results import evaluate, package
from c19_lif_v1_data import dataset_inventory


def reject(func, *args):
    try:
        func(*args)
    except (RuntimeError, FileNotFoundError):
        return
    raise AssertionError(f"Expected rejection: {func.__name__}")


def check_gate(tmp):
    folder = tmp / "probe"
    reports = {
        "plan.json": {"test_fixture": True}, "checks.json": {"status": "PASSED"},
        "initialization.json": {"model_sha256": "fixture"},
        "capacity.json": {"batch": [16, 3, 640, 640]}, "complexity.json": {},
    }
    for name, value in reports.items():
        atomic_json(folder / name, value)
    files = {name: sha256(folder / name) for name in reports}
    atomic_json(tmp / "gate.json", dict(status="passed", files=files, folder=folder.name))
    require(verify_gate(tmp, reports["plan.json"]) == "fixture", "Gate did not accept unchanged evidence")
    reject(verify_gate, tmp, {"test_fixture": False})
    atomic_json(folder / "checks.json", dict(status="failed"))
    reject(verify_gate, tmp, reports["plan.json"])


def exercise(tmp):
    check_gate(tmp / "isolated_gate")
    data = tmp / "fixture.yaml"
    root = tmp / "fixture"
    splits = {}
    for split in EXPECTED:
        splits[split] = f"images/{split}"
        images, labels = root / splits[split], root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        Image.new("RGB", (160, 160), (123, 123, 123)).save(images / "frame.jpg")
        (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.1\n", encoding="utf-8")
    YAML.save(data, dict(path=str(root), names={0: "crack"}, **splits))
    cache = root / "labels/train.cache"
    cache.write_bytes(b"must not be read or overwritten")
    before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
    run, meta = tmp / EXPERIMENT, tmp / "metadata"
    args, delta = recipe(run, data, "0")
    require(set(delta) == {"model", "pretrained", "name", "data", "project", "save_dir"}, "Recipe drift")
    args.update(device="cpu", workers=0, amp=False, plots=False, imgsz=160)
    # Exercise native training setup and checkpoint serialization, without running train().
    trainer = B2Trainer(overrides=args.copy())
    trainer._setup_train()
    require(not differences(args, vars(trainer.args)), "Trainer changed fixture arguments")
    trainer.optimizer.zero_grad()
    first = next(trainer.model.parameters())
    first.grad = torch.ones_like(first)
    trainer.optimizer.step()
    trainer.ema.update(trainer.model)
    trainer.epoch = 0
    trainer.metrics = {}
    trainer.best_fitness = trainer.fitness = 0.01
    trainer.csv.write_text("epoch,time\n1,1\n", encoding="utf-8")
    trainer.save_model()
    atomic_json(meta / "checkpoint.json", dict(training_record(run, 1, "in_progress"), best_epoch=1))
    reject(train, run, meta, dict(args=args), False, "")
    reject(verify_gate, meta, {})
    reject(resume_args, run, meta, dict(args, seed=11))
    restored = resume_args(run, meta, args)
    resumed = B2Trainer(overrides=restored.copy())
    resumed._setup_train()
    require(not differences(restored, vars(resumed.args)), "Changed resume recipe")
    require(resumed.start_epoch == 1 and resumed.epochs == 200 and resumed.ema.updates == 1
            and len(resumed.optimizer.state) == 1, "Lost optimizer/EMA state on resume")
    require(not list((root / "labels").glob("val.cache")), "Shared cache write")
    with patch.dict(EXPECTED, dataset_inventory(root)):
        report = evaluate(trainer.best, data, "val", meta / "val", "cpu")
        require(report["status"] == "completed" and report["images"] == 1, "Synthetic validation failed")
    require({p: sha256(p) for p in root.rglob("*") if p.is_file()} == before, "Dataset changed")
    atomic_json(meta / "checkpoint.json", training_record(run, 1, "completed"))
    plan = dict(args=args, data_sha256=sha256(data))
    atomic_json(meta / "launch.json", plan)
    request = SimpleNamespace(action="test", frozen=False, sha=report["runtime"]["commit"])
    reject(postprocess, request, run, meta, tmp, plan)
    require(not (meta / "test").exists(), "Unrequested Test")
    reject(resume_args, run, meta, args)
    archive = package(tmp / "fixture.zip", {"training": run, "metadata": meta})
    reject(package, archive, {"training": run})
    trainer.csv.write_text("epoch,time\n1,2\n", encoding="utf-8")
    reject(verify_record, run, meta, "completed")


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="lcbr_b2_ops_") as work, read_only_data():
        exercise(Path(work))
    print("B2 lifecycle fixtures passed")
