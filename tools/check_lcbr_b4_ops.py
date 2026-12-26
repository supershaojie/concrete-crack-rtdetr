"""Bounded CPU fixtures for B4 lifecycle checks. No epoch loop and no production files."""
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
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b4_fixture_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b4 import (
    B4Trainer, EXPERIMENT, YAML, atomic_json, differences, postprocess, read_only_data, recipe,
    require, restore_stopper, resume_args, sha256, train, training_record, verify_gate, verify_record,
)
from lcbr_b4_data import EXPECTED, dataset_snapshot
from lcbr_b4_session import archive_first, finish, read, verify_start
from lcbr_b4_results import evaluate, package
from c19_lif_v1_data import dataset_inventory
from c19_lif_v1_results import postprocess as sorted_mask


def reject(func, *args):
    try:
        func(*args)
    except (RuntimeError, FileNotFoundError):
        return
    raise AssertionError(f"Expected rejection: {func.__name__}")


def check_gate(tmp):
    folder = tmp / "preflight_fixture"
    commit = "a" * 40
    plan = {"environment": {"commit": commit}}
    reports = {
        "plan.json": plan, "checks.json": {"status": "PASSED"},
        "initialization.json": {"model_sha256": "fixture"},
        "capacity.json": dict(batch=[16, 3, 640, 640], optimizer_steps=1, amp=True, finite=True,
                              initial_sha256="fixture"), "complexity.json": {},
    }
    for name, value in reports.items():
        atomic_json(folder / name, value)
    files = {name: sha256(folder / name) for name in reports}
    gate = tmp / "gate.json"
    state = dict(action="preflight", log="preflight.log")
    atomic_json(gate, dict(status="ready", files=files, folder=folder.name, commit=commit, log=state["log"]))
    reject(verify_gate, tmp, plan)
    finish(tmp, state, 0, 0)
    verify_start(tmp / "run", tmp, "train", commit)
    reject(verify_start, tmp / "run", tmp, "train", "b" * 40)
    require(verify_gate(tmp, reports["plan.json"]) == "fixture", "Gate did not accept unchanged evidence")
    reject(verify_gate, tmp, dict(plan, changed=True))
    atomic_json(folder / "checks.json", dict(status="failed"))
    reject(verify_gate, tmp, plan)
    for worker, tee, status in ((0, 1, "failed"), (3, 0, "failed"), (130, 0, "interrupted")):
        finish(tmp, state, worker, tee)
        require(read(gate)["status"] == "failed" and read(tmp / "state.json")["status"] == status, "Exit code lost")
    reject(verify_start, tmp / "run", tmp, "train", commit)


def first_epoch(tmp):
    run, meta, logs = (tmp / name / EXPERIMENT for name in ("runs", "outputs", "logs"))
    for p in (run, meta, logs):
        p.mkdir(parents=True)
    atomic_json(meta / "launch.json", dict(args=dict(name=EXPERIMENT, save_dir=str(run))))
    atomic_json(meta / "gate.json", dict(status="passed", commit="fixture", exit_code=0))
    reject(verify_start, run, meta, "resume", "fixture")
    reject(verify_start, run, meta, "train", "fixture")
    (logs / "train_fixture.log").write_text("interrupted")
    weights = run / "weights"
    weights.mkdir()
    partial = weights / "last.pt"
    partial.write_bytes(b"partial")
    reject(archive_first, tmp)
    partial.rename(tmp / "deliberate_partial.fixture")
    csv = run / "results.csv"
    csv.write_text("epoch,time\n1,1\n", encoding="utf-8")
    reject(archive_first, tmp)
    csv.write_text("epoch,time\n", encoding="utf-8")
    archive = archive_first(tmp)
    require((archive / "logs/train_fixture.log").read_text() == "interrupted"
            and (archive / "outputs/gate.json").is_file() and not run.exists(), "Evidence was not preserved")
    reject(verify_start, run, meta, "train", "fixture")


def exercise(tmp):
    check_gate(tmp / "isolated_gate")
    first_epoch(tmp / "first_epoch")
    preds = torch.tensor([[[0.5, 0.5, 0.5, 0.5, c] for c in (0.0009, 0.92, 0.7)]])
    selected, affected = sorted_mask(preds, 640, 0.001)
    require(affected == 1 and torch.equal(selected[0]["conf"], torch.tensor([0.92, 0.7])), "Wrong score mask")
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
    (root / "images/train/frame.npy").write_bytes(b"unsafe sidecar")
    snapshot = dataset_snapshot(root)
    before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
    run, meta = tmp / EXPERIMENT, tmp / "metadata"
    args, delta = recipe(run, data, "0")
    require(set(delta) == {"model", "pretrained", "name", "data", "project", "save_dir"}, "Recipe drift")
    args.update(device="cpu", workers=0, amp=False, plots=False, imgsz=160)
    # Exercise native training setup and checkpoint serialization, without running train().
    trainer = B4Trainer(overrides=args.copy())
    trainer._setup_train()
    require(args.keys() == vars(trainer.args).keys() and not differences(args, vars(trainer.args)),
            "Trainer changed fixture arguments")
    require(tuple(next(iter(trainer.train_loader))["img"].shape) == (1, 3, 160, 160), "Synthetic batch")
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
    resumed = B4Trainer(overrides=restored.copy())
    resumed._setup_train()
    restore_stopper(resumed, read(meta / "checkpoint.json"))
    require(resumed.stopper.best_epoch == 1 and resumed.stopper.best_fitness == 0.01
            and not resumed.stopper.possible_stop, "Lost early-stopping state")
    require(restored.keys() == vars(resumed.args).keys() and not differences(restored, vars(resumed.args)),
            "Changed resume recipe")
    require(resumed.start_epoch == 1 and resumed.epochs == 200 and resumed.ema.updates == 1
            and len(resumed.optimizer.state) == 1, "Lost optimizer/EMA state on resume")
    require(not list((root / "labels").glob("val.cache")), "Shared cache write")
    missing = tmp / "missing_last.fixture"
    trainer.last.rename(missing)
    reject(resume_args, run, meta, args)
    missing.rename(trainer.last)
    with patch.dict(EXPECTED, dataset_inventory(root)):
        report = evaluate(trainer.best, data, "val", meta / "val", "cpu")
        require(report["status"] == "completed" and report["images"] == 1, "Synthetic validation failed")
    require(dataset_snapshot(root) == snapshot, "Shared dataset metadata changed")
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
    with ZipFile(archive) as z:
        require(json.loads(z.read("B4.json"))["evidence"]["test"] == "not measured"
                and z.testzip() is None and "training/weights/last.pt" in z.namelist(), "Bad ZIP metadata")
    trainer.csv.write_text("epoch,time\n1,2\n", encoding="utf-8")
    reject(verify_record, run, meta, "completed")


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="lcbr_b4_ops_") as work, read_only_data():
        exercise(Path(work))
    print("B4 lifecycle fixtures passed")
