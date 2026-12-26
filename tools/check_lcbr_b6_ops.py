"""Bounded CPU fixtures for B6 lifecycle checks. No epoch loop and no production files."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

# Initialize settings before importing the repository in this standalone test.
if __name__ == "__main__":
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b6_fixture_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b6_control import archive_first, demo_worker, forward, read
from lcbr_b6 import (
    checkpoint, restore_check,
    B6Trainer, EXPERIMENT, YAML, atomic_json, differences, postprocess, read_only_data, recipe,
    require, resume_args, sha256, train, training_record, verify_gate, verify_record,
)
from lcbr_b6_data import EXPECTED, snapshot
from lcbr_b6_results import evaluate, package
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
        "plan.json": {"test_fixture": True}, "checks.json": {"status": "PASSED"},
        "initialization.json": {"model_sha256": "fixture"},
        "capacity.json": {"batch": [16, 3, 640, 640], "optimizer_updated": True},
        "complexity.json": {}, "terminal.json": [{"action": "train", "exit_code": 0}, {"action": "resume", "exit_code": 7}],
    }
    for name, value in reports.items():
        atomic_json(folder / name, value)
    files = {name: sha256(folder / name) for name in reports}
    gate = dict(status="passed", files=files, folder=folder.name, exit_code=0)
    atomic_json(tmp / "gate.json", dict(gate, exit_code=7))
    reject(verify_gate, tmp, reports["plan.json"])
    atomic_json(tmp / "gate.json", dict(gate, status="checking"))
    reject(verify_gate, tmp, reports["plan.json"])
    atomic_json(tmp / "gate.json", gate)
    require(verify_gate(tmp, reports["plan.json"]) == "fixture", "Gate did not accept unchanged evidence")
    reject(verify_gate, tmp, {"test_fixture": False})
    atomic_json(folder / "checks.json", dict(status="failed"))
    reject(verify_gate, tmp, reports["plan.json"])


def lifecycle(root):
    state_path = root / "state.json"
    for i in (0, 7, 130):
        state = dict(action="train", commit="fixture", device="cpu")
        log = root / f"{i}.log"
        cmd = [sys.executable, "-u", "-c", "import sys; print('\\r1\\r2'); print('stderr',file=sys.stderr);"
               + ("sys.exit(130)" if i == 130 and sys.platform == "win32" else
                  "raise KeyboardInterrupt" if i == 130 else f"sys.exit({i})")]
        code = forward(cmd, log, state, state_path)
        done = read(state_path)
        expected = {0: "completed", 7: "failed", 130: "interrupted"}
        require(done["status"] == expected[i] and code == i and b"\r1\r2" in log.read_bytes()
                and b"stderr" in log.read_bytes(), f"Failed logfile or state: {done}")
    # A failed log open must not report success or overwrite prior evidence.
    require(forward([sys.executable, "-c", "pass"], log, state.copy(), state_path) != 0, "Bad log accepted")
    state = dict(action="resume", commit="fixture", device="cpu")
    log = root / "tqdm.log"
    require(forward(demo_worker("resume"), log, state, state_path) == 7, "Lost progress fixture error")
    raw = log.read_bytes()
    require(raw.count(b"\r\033[Kbatch-") == 30 and b"30/30" in raw and b"stderr-marker" in raw,
            "Ultralytics TQDM or stderr not preserved")
    run, meta, logs = (root / name / EXPERIMENT for name in ("runs", "outputs", "logs"))
    atomic_json(meta / "launch.json", {"args": {"save_dir": str(run)}})
    atomic_json(meta / "gate.json", {"status": "passed"})
    logs.mkdir(parents=True)
    (logs / "train_fixture.log").write_bytes(b"interrupted")
    run.mkdir(parents=True)
    csv = run / "results.csv"
    csv.write_bytes(b"epoch,time\n1,1\n")
    reject(archive_first, root)
    csv.write_bytes(b"epoch,time\n")
    partial = run / "last.pt.tmp"
    partial.touch()
    reject(archive_first, root)
    partial.unlink()
    archive = archive_first(root)
    require(not meta.exists() and not run.exists() and not logs.exists()
            and (archive / "logs/train_fixture.log").read_bytes() == b"interrupted"
            and (archive / "outputs/gate.json").is_file(), "First-epoch evidence lost")


def exercise(tmp):
    lifecycle(tmp / "first_epoch")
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
    # Bypass inventory only for the synthetic fixture. Native loader must ignore this sidecar.
    (root / "images/train/frame.npy").write_bytes(b"foreign")
    snapshot_before = snapshot(root)
    before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
    run, meta = tmp / EXPERIMENT, tmp / "metadata"
    args, delta = recipe(run, data, "0")
    require(set(delta) == {"model", "pretrained", "name", "data", "project", "save_dir"}, "Recipe drift")
    args.update(device="cpu", workers=0, amp=False, plots=False, imgsz=160)
    # Exercise native training setup and checkpoint serialization, without running train().
    trainer = B6Trainer(overrides=args.copy())
    trainer._setup_train()
    require(vars(trainer.args).keys() == args.keys() and not differences(args, vars(trainer.args)),
            f"Trainer changed fixture arguments: {vars(trainer.args).keys() ^ args.keys()}")
    require(not trainer.train_loader.dataset.npy_files[0].exists(), "Unexpected shared image cache")
    next(iter(trainer.train_loader))
    worker_test = torch.utils.data.DataLoader(trainer.train_loader.dataset, batch_size=1, num_workers=1,
                                              collate_fn=trainer.train_loader.dataset.collate_fn)
    require(len(list(worker_test)) == 1, "Process-isolated image load failed")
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
    trainer.stopper.best_epoch = 1
    record = checkpoint(trainer, run, "in_progress")
    atomic_json(meta / "checkpoint.json", record)
    hidden = trainer.last.with_suffix(".absent")
    trainer.last.rename(hidden)
    reject(resume_args, run, meta, args)
    hidden.rename(trainer.last)
    reject(train, run, meta, dict(args=args), False, "")
    reject(verify_gate, meta, {})
    reject(resume_args, run, meta, dict(args, seed=11))
    restored = resume_args(run, meta, args)
    resumed = B6Trainer(overrides=restored.copy())
    resumed._setup_train()
    restore_check(resumed, record)
    reject(restore_check, resumed, dict(record, optimizer_order="wrong"))
    reject(restore_check, resumed, dict(record, scaler={"scale": 1.0}))
    require(resumed.stopper.best_epoch == 1 and resumed.stopper.best_fitness == 0.01, "Stopper not restored")
    require(not differences(restored, vars(resumed.args)), "Changed resume recipe")
    require(resumed.start_epoch == 1 and resumed.epochs == 200 and resumed.ema.updates == 1
            and len(resumed.optimizer.state) == 1, "Lost optimizer/EMA state on resume")
    require(not list((root / "labels").glob("val.cache")), "Shared cache write")
    with patch.dict(EXPECTED, dataset_inventory(root)):
        report = evaluate(trainer.best, data, "val", meta / "val", "cpu")
        require(report["status"] == "completed" and report["images"] == 1, "Synthetic validation failed")
    require(snapshot(root) == snapshot_before, "Dataset metadata changed")
    require({p: sha256(p) for p in root.rglob("*") if p.is_file()} == before, "Dataset changed")
    atomic_json(meta / "checkpoint.json", training_record(run, 1, "completed"))
    plan = dict(args=args, data_sha256=sha256(data))
    atomic_json(meta / "launch.json", plan)
    request = SimpleNamespace(action="test", frozen=False, sha=report["runtime"]["commit"])
    reject(postprocess, request, run, meta, tmp, plan)
    require(not (meta / "test").exists(), "Unrequested Test")
    reject(resume_args, run, meta, args)
    archive = package(tmp / "fixture.zip", {"training": run, "metadata": meta})
    with zipfile.ZipFile(archive) as z:
        require(json.loads(z.read("PACKAGE.json"))["evaluations"]["test"] == "not_run", "Test status drift")
        require(z.testzip() is None and "MANIFEST.json" in z.namelist(), "Archive readback failed")
    reject(package, archive, {"training": run})
    trainer.csv.write_text("epoch,time\n1,2\n", encoding="utf-8")
    reject(verify_record, run, meta, "completed")


if __name__ == "__main__":
    os.environ["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "ultralytics-main"),
                                                os.environ.get("PYTHONPATH", "")])
    os.environ["PYTHONUTF8"] = "1"
    os.environ.pop("GITHUB_ACTIONS", None)
    os.environ.pop("RUNPOD_POD_ID", None)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="lcbr_b6_ops_") as work, read_only_data():
        exercise(Path(work))
    print("B6 lifecycle fixtures passed")
