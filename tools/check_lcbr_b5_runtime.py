"""Bounded CPU fixtures for B5 lifecycle checks. No epoch loop and no production files."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image

# Initialize settings before importing the repository in this standalone test.
if __name__ == "__main__":
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b5_fixture_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b5 import (
    B5Trainer, EXPERIMENT, YAML, atomic_json, checkpoint_state, differences, postprocess, read_only_data, recipe,
    require, restore_clock, resume_args, sha256, train, verify_gate, verify_record,
)
from lcbr_b5_data import EXPECTED, check_data, snapshot
from lcbr_b5_results import evaluate, package
from ultralytics.utils.patches import torch_load
from c19_lif_v1_data import dataset_inventory


def reject(func, *args):
    try:
        func(*args)
    except (RuntimeError, FileNotFoundError):
        return
    raise AssertionError(f"Expected rejection: {func.__name__}")


def check_gate(tmp):
    folder = tmp / "preflight_fixture"
    reports = {
        "plan.json": {"environment": {"commit": "local"}, "test_fixture": True}, "checks.json": {"status": "PASSED"},
        "initialization.json": {"model_sha256": "fixture"},
        "capacity.json": {"batch": [16, 3, 640, 640], "amp": True, "update": True, "finite": True, "updated_states": 412},
        "complexity.json": {}, "readonly.json": {"before": {}, "after": {}},
    }
    for name, value in reports.items():
        atomic_json(folder / name, value)
    files = {name: sha256(folder / name) for name in reports}
    gate = dict(status="passed", exit_code=0, commit="local", files=files, folder=folder.name)
    for changes in (dict(status="ready"), dict(exit_code=1), dict(commit="old"), dict(status="failed")):
        atomic_json(tmp / "gate.json", dict(gate, **changes))
        reject(verify_gate, tmp, reports["plan.json"])
    atomic_json(tmp / "gate.json", gate)
    require(verify_gate(tmp, reports["plan.json"]) == "fixture", "Gate did not accept unchanged evidence")
    reject(verify_gate, tmp, dict(reports["plan.json"], test_fixture=1))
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
    npy = root / "images/train/frame.npy"
    npy.write_bytes(b"corrupt sidecar, must be ignored even by a subprocess")
    with patch.dict(EXPECTED, dataset_inventory(root)):
        check_data(data)
        with patch.dict(EXPECTED["val"], boxes=9):
            reject(check_data, data)
    image_stats = snapshot(root / "images", images_only=True)
    require(image_stats["entries"] == 3, "Unexpected image set")
    original = snapshot(root)
    before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
    run, meta = tmp / EXPERIMENT, tmp / "metadata"
    args, delta = recipe(run, data, "0")
    require(set(delta) == {"model", "pretrained", "name", "data", "project", "save_dir"}, "Recipe drift")
    require(len(args) == 109 and args["pretrained"] is False and args["amp"] and args["imgsz"] == 640,
            "Wrong recipe")
    args.update(device="cpu", workers=0, amp=False, plots=False, imgsz=160)
    # Exercise native training setup and checkpoint serialization, without running train().
    trainer = B5Trainer(overrides=args.copy())
    trainer._setup_train()
    require(not differences(args, vars(trainer.args)), "Trainer changed fixture arguments")
    trainer.optimizer.zero_grad()
    # A fresh worker must also skip the stray .npy with no monkey-patches in its interpreter.
    worker = torch.utils.data.DataLoader(trainer.train_loader.dataset, batch_size=1, num_workers=1,
                                         multiprocessing_context="spawn", collate_fn=trainer.train_loader.dataset.collate_fn)
    require(len(list(worker)) == 1 and npy.exists(), "DataLoader worker touched the shared .npy")
    for param in trainer.model.parameters():
        param.grad = torch.ones_like(param)
    trainer.optimizer.step()
    trainer.ema.update(trainer.model)
    trainer.scheduler.step()
    trainer.epoch = 0
    trainer.stopper(1, 0.01)
    trainer.metrics = {}
    trainer.best_fitness = trainer.fitness = 0.01
    trainer.csv.write_text("epoch,time\n1,1\n", encoding="utf-8")
    trainer.save_model()
    row = checkpoint_state(trainer, run, "in_progress")
    atomic_json(meta / "checkpoint.json", row)
    broken = torch_load(trainer.last, map_location="cpu")
    broken["optimizer"]["param_groups"][0]["param_names"].reverse()
    reject(trainer._load_checkpoint_state, broken)
    del broken
    hold = tmp / "held.pt"
    trainer.last.rename(hold)
    reject(resume_args, run, meta, args)
    hold.rename(trainer.last)
    atomic_json(meta / "checkpoint.json", dict(row, hashes={}))
    reject(resume_args, run, meta, args)
    atomic_json(meta / "checkpoint.json", row)
    reject(train, run, meta, dict(args=args), False, "")
    reject(verify_gate, meta, {})
    reject(resume_args, run, meta, dict(args, seed=11))
    restored = resume_args(run, meta, args)
    resumed = B5Trainer(overrides=restored.copy())
    resumed._setup_train()
    restore_clock(resumed, row)
    require(not differences(restored, vars(resumed.args)), "Changed resume recipe")
    require(resumed.start_epoch == 1 and resumed.epochs == 200 and resumed.ema.updates == 1
            and resumed.stopper.best_epoch == 1 and len(resumed.optimizer.state) == 412, "Lost optimizer/EMA state on resume")
    require(not list((root / "labels").glob("val.cache")), "Shared cache write")
    with patch.dict(EXPECTED, dataset_inventory(root)):
        report = evaluate(trainer.best, data, "val", meta / "val", "cpu")
        require(report["status"] == "completed" and report["images"] == 1, "Synthetic validation failed")
    require({p: sha256(p) for p in root.rglob("*") if p.is_file()} == before and snapshot(root) == original,
            "Dataset changed")
    atomic_json(meta / "checkpoint.json", dict(row, status="completed", reason="fixture"))
    plan = dict(args=args, data_sha256=sha256(data))
    atomic_json(meta / "launch.json", plan)
    request = SimpleNamespace(action="test", frozen=False, sha=report["runtime"]["commit"])
    reject(postprocess, request, run, meta, tmp, plan)
    require(not (meta / "test").exists(), "Unrequested Test")
    reject(resume_args, run, meta, args)
    (tmp / "logs").mkdir()
    (tmp / "logs/train_fixture.log").write_text("training interrupted", encoding="utf-8")
    (tmp / "logs/secret.txt").write_text("fixture", encoding="utf-8")
    YAML.save(meta / "train_fixture/actual_train_args.yaml", args)
    request.action, request.root = "pack", tmp
    with patch.dict(EXPECTED, dataset_inventory(root)):
        postprocess(request, run, meta, tmp / "logs", plan)
        postprocess(request, run, meta, tmp / "logs", plan)
    archives = list((tmp / "downloads").glob("*.zip"))
    require(len(archives) == 2, "Old archive overwritten")
    archive = archives[0]
    with ZipFile(archive) as z:
        members = json.loads(z.read("MANIFEST.json"))
        summary = json.loads(z.read("summary/summary.json"))
        require("training/weights/last.pt" in members and "logs/secret.txt" not in members
                and summary["measurements"]["test"] == "not measured", "Archive scope or Test changed")
    reject(package, archive, {"training": run})
    trainer.csv.write_text("epoch,time\n1,2\n", encoding="utf-8")
    reject(verify_record, run, meta, "completed")


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="lcbr_b5_runtime_") as work, read_only_data():
        exercise(Path(work))
    print("B5 lifecycle fixtures passed")
