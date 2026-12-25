"""Bounded CPU fixtures for B3 lifecycle checks. No epoch loop and no production files."""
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
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b3_fixture_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b3 import (
    B3Trainer, EXPERIMENT, YAML, atomic_json, differences, postprocess, read_only_data, recipe,
    require, restore_stopper, resume_args, sha256, train, training_record, verify_gate, verify_record,
)
from lcbr_b3_data import EXPECTED, dataset_snapshot
import lcbr_b3_worker as worker
from lcbr_b3_results import evaluate, package
from c19_lif_v1_data import dataset_inventory


def reject(func, *args):
    try:
        func(*args)
    except (RuntimeError, FileNotFoundError):
        return
    raise AssertionError(f"Expected rejection: {func.__name__}")


def check_gate(tmp):
    folder = tmp / "preflight_123"
    reports = {
        "plan.json": {"test_fixture": True, "dataset_snapshot": "unchanged"}, "checks.json": {"status": "PASSED"},
        "initialization.json": {"model_sha256": "fixture"},
        "capacity.json": {"batch": [16, 3, 640, 640], "amp": True}, "complexity.json": {},
        "dataset.json": {"before": "unchanged", "after": "unchanged"},
    }
    for name, value in reports.items():
        atomic_json(folder / name, value)
    files = {name: sha256(folder / name) for name in reports}
    state = dict(action="preflight", log="fixture")
    for rc, tee, outcome in ((0, 1, "failed"), (130, 0, "interrupted"), (7, 0, "failed"), (0, 0, "completed")):
        atomic_json(tmp / "gate.json", dict(status="checked", files=files, folder=folder.name))
        worker.finish(tmp, state, rc, tee)
        result = worker.read(tmp / "state.json")
        require(result["status"] == outcome and result["exit_code"] == (rc or tee), "Wrong worker status")
        if rc or tee:
            reject(verify_gate, tmp, reports["plan.json"])
    require(verify_gate(tmp, reports["plan.json"]) == "fixture", "Gate did not accept unchanged evidence")
    reject(verify_gate, tmp, dict(reports["plan.json"], test_fixture=False))
    atomic_json(folder / "checks.json", dict(status="failed"))
    reject(verify_gate, tmp, reports["plan.json"])


def check_archive(tmp):
    run, meta, logs = (tmp / p / EXPERIMENT for p in ("runs", "outputs", "logs"))
    run.mkdir(parents=True)
    logs.mkdir(parents=True)
    (logs / "train_mock.log").write_text("interrupted")
    atomic_json(meta / "launch.json", dict(args=dict(save_dir=str(run)), environment=dict(commit=os.environ.get("B3_SHA", "fixture"))))
    atomic_json(meta / "gate.json", dict(status="passed"))
    with patch.object(worker, "session", return_value=True) as session:
        reject(worker.archive_first, tmp, run, meta, logs)
        session.return_value = False
        with patch.object(worker, "alive", return_value=True):
            reject(worker.archive_first, tmp, run, meta, logs)
        (run / "last.pt.partial").touch()
        reject(worker.archive_first, tmp, run, meta, logs)
        (run / "last.pt.partial").unlink()
        (run / "results.csv").write_text("epoch,time\n1,1\n")
        reject(worker.archive_first, tmp, run, meta, logs)
        (run / "results.csv").write_text("epoch,time\n")
        worker.archive_first(tmp, run, meta, logs)
    archive, = (tmp / "archives" / EXPERIMENT).iterdir()
    require((archive / "logs/train_mock.log").read_text() == "interrupted" and
            (archive / "outputs/gate.json").is_file() and (archive / "runs/results.csv").is_file()
            and not meta.exists() and not run.exists(), "Incomplete archive")
    reject(verify_gate, meta, {})


def exercise(tmp):
    check_gate(tmp / "isolated_gate")
    check_archive(tmp / "first")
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
    (root / "images/train/frame.npy").write_bytes(b"do not load or unlink")
    baseline = dataset_snapshot(root)
    before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
    run, meta = tmp / EXPERIMENT, tmp / "metadata"
    args, delta = recipe(run, data, "0")
    require(set(delta) == {"model", "pretrained", "name", "data", "project", "save_dir"}, "Recipe drift")
    args.update(device="cpu", workers=0, amp=False, plots=False, imgsz=160)
    # Exercise native training setup and checkpoint serialization, without running train().
    trainer = B3Trainer(overrides=args.copy())
    trainer._setup_train()
    require(args.keys() == vars(trainer.args).keys() and not differences(args, vars(trainer.args)),
            "Trainer changed fixture arguments")
    next(iter(trainer.train_loader))  # exercise the poisoned .npy path with real native loading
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
    record = dict(training_record(run, 1, "in_progress"), best_epoch=1, ema_updates=1,
                  best_fitness=0.01, possible_stop=False)
    atomic_json(meta / "checkpoint.json", record)
    reject(train, run, meta, dict(args=args), False, "")
    reject(verify_gate, meta, {})
    reject(resume_args, run, meta, dict(args, seed=11))
    restored = resume_args(run, meta, args)
    resumed = B3Trainer(overrides=restored.copy())
    resumed._setup_train()
    restore_stopper(resumed, record)
    require(resumed.stopper.best_epoch == 1 and resumed.stopper.best_fitness == 0.01, "Early stopper lost")
    require(restored.keys() == vars(resumed.args).keys() and not differences(restored, vars(resumed.args)),
            "Changed resume recipe")
    require(resumed.start_epoch == 1 and resumed.epochs == 200 and resumed.ema.updates == 1
            and len(resumed.optimizer.state) == 1, "Lost optimizer/EMA state on resume")
    require(not list((root / "labels").glob("val.cache")), "Shared cache write")
    with patch.dict(EXPECTED, dataset_inventory(root)):
        report = evaluate(trainer.best, data, "val", meta / "val", "cpu")
        require(report["status"] == "completed" and report["images"] == 1, "Synthetic validation failed")
    require(dataset_snapshot(root) == baseline, "Shared dataset metadata changed")
    require({p: sha256(p) for p in root.rglob("*") if p.is_file()} == before, "Dataset changed")
    atomic_json(meta / "checkpoint.json", training_record(run, 1, "completed"))
    plan = dict(args=args, data_sha256=sha256(data), environment=report["runtime"])
    atomic_json(meta / "launch.json", plan)
    request = SimpleNamespace(action="test", frozen=False, sha=report["runtime"]["commit"])
    reject(postprocess, request, run, meta, tmp, plan)
    require(not (meta / "test").exists(), "Unrequested Test")
    reject(resume_args, run, meta, args)
    import thop
    if thop.__version__ == "2.1.6":
        request.action = "complexity"
        postprocess(request, run, meta, tmp, plan)
        reject(postprocess, request, run, meta, tmp, plan)
    archive = package(tmp / "fixture.zip", {"training": run, "metadata": meta})
    reject(package, archive, {"training": run})
    with ZipFile(archive) as z:
        require(z.testzip() is None and json.loads(z.read("source/experiment.json"))["results"]["test"]
                == "not measured", "Invalid archive or false Test result")
    trainer.last.rename(trainer.last.with_suffix(".missing"))
    reject(verify_record, run, meta, "completed")
    trainer.last.with_suffix(".missing").rename(trainer.last)
    trainer.csv.write_text("epoch,time\n1,2\n", encoding="utf-8")
    reject(verify_record, run, meta, "completed")


if __name__ == "__main__":
    os.environ.setdefault("B3_SHA", "fixture")
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="lcbr_b3_ops_") as work, read_only_data():
        exercise(Path(work))
    print("B3 lifecycle fixtures passed")
