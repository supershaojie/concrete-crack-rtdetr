"""Local B2 acceptance and isolated AutoDL lifecycle. No action implicitly starts training or Test."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import time_ns

# Keep local probes independent of user settings, fonts and editable installations.
if __name__ == "__main__":
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b2_settings_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b2_data import EXPECTED, EXPERIMENT, check_data, differences, read_only_data, recipe
from lcbr_b2_init import (
    BASE_YAML, MODEL_YAML, ROOT, B2Trainer, YAML, audit_optimizer, build_student,
    check_rebuild, require, verify_student,
)
from c19_lif_v1_diagnostic import atomic_json
from check_lcbr_b2 import complexity, run_checks
from init_c19_lif_v1 import runtime, sha256
import torch
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import TORCH_2_4, select_device

BASE = "a0459d6a652cb702699087c88fa39a3e4c4087ec"
BRANCH = "exp-lcbr-kd-fasternet-t0-v1"
HISTORICAL_DATA = "/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml"
DEFAULT_ROOT = "/root/autodl-tmp/projects/LCBR-DETR-KD"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def environment(expected=None):
    info = runtime()
    info["platform"] = platform.platform()
    info["packages"] = {name: version(name) for name in
                        ("numpy", "scipy", "torchvision", "ultralytics-thop", "Pillow", "PyYAML")}
    info["branch"] = git("branch", "--show-current")
    info["model_yaml"] = str(MODEL_YAML)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
    require(Path(info["ultralytics"]).resolve() == ROOT / "ultralytics-main/ultralytics/__init__.py",
            "Non-local Ultralytics")
    protected = {
        BASE_YAML: "b4c6db7e186d9bae9e7cabec40eeee57e1858a45",
        ROOT / "ultralytics-main/ultralytics/nn/modules/cbr.py": "0ee2885f64d529d6563903f4dff34ff3ab137f4e",
        ROOT / "ultralytics-main/ultralytics/nn/modules/lif_down.py": "f81c99eaa623b67615307c7c18c1148ffbf7d5d2",
    }
    for path, blob in protected.items():
        relative = path.relative_to(ROOT).as_posix()
        require(git("rev-parse", "HEAD:" + relative) == git("hash-object", "--path=" + relative, relative) == blob,
                f"Changed source: {relative}")
    if expected is not None:
        require(len(expected) == 40 and info["commit"] == expected, "Expected the exact external B2 SHA")
        require(info["branch"] in ("", BRANCH) and git("rev-parse", "HEAD^") == BASE, "Wrong branch or B2 parent")
        require(not git("status", "--porcelain"), "Use a clean, dedicated B2 checkout")
    return info


def check_local(args):
    """No preflight pass file is issued by a local acceptance test."""
    report = dict(environment=environment(args.sha), initialization=check_rebuild())
    dataset = None
    if args.data:
        dataset, report["inventory"] = check_data(args.data)
    report["checks"] = run_checks(str(select_device(args.device)), dataset)
    if args.report:
        require(not args.report.exists(), f"Preserve existing report: {args.report}")
        atomic_json(args.report, report)
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))


@contextmanager
def exclusive(lock):
    import fcntl
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another B2 operation holds {lock}") from error
        yield  # file descriptor closes on exit, including process death


def check_setup(trainer, args, expected_hash=None):
    actual = vars(trainer.args)
    delta = differences(args, actual)
    require(not delta, f"Trainer changed recipe [planned, actual]: {delta}")
    require(trainer.amp and trainer.batch_size == 16 and trainer.epochs == 200, "Training budget/AMP changed")
    verify_student(trainer.model)
    require(trainer.model.nc == 1 and trainer.model.names == {0: "crack"}, "Wrong trainer classes")
    for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
        ds = loader.dataset
        counts = dict(images=len(ds), boxes=sum(len(d["cls"]) for d in ds.labels))
        require(not differences(counts, EXPECTED[split]), f"Native dataset changed: {split} {counts}")
    if expected_hash:
        require(trainer.init_report["model_sha256"] == expected_hash, "Initialization changed since preflight")
    return audit_optimizer(trainer.model, trainer.optimizer)


def capacity(args, initial_hash):
    """Disposable Trainer and one real batch, without entering the epoch loop or touching production runs."""
    with tempfile.TemporaryDirectory(prefix="lcbr_b2_capacity_") as tmp:
        run = Path(tmp).resolve() / EXPERIMENT
        probe = dict(args, project=str(run.parent), save_dir=str(run))
        trainer = B2Trainer(overrides=probe.copy())
        trainer._setup_train()
        optimizer = check_setup(trainer, probe, initial_hash)
        torch.cuda.reset_peak_memory_stats()
        batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
        require(tuple(batch["img"].shape) == (16, 3, 640, 640), "Expected B16 RGB/640")
        trainer.model.train()
        with torch.autocast("cuda"):
            loss = trainer.model(batch)[0].sum()
        require(torch.isfinite(loss), "Nonfinite capacity loss")
        scaler = (torch.amp.GradScaler("cuda", init_scale=128) if TORCH_2_4
                  else torch.cuda.amp.GradScaler(init_scale=128))
        scaler.scale(loss).backward()
        scaler.unscale_(trainer.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 10.0, error_if_nonfinite=True)
        scaler.step(trainer.optimizer)
        scaler.update()
        torch.cuda.synchronize()
        return dict(optimizer=optimizer, amp=True, batch=list(batch["img"].shape), loss=float(loss.detach()),
                    gradient_norm=float(norm), peak_allocated_bytes=torch.cuda.max_memory_allocated())


def preflight(meta, plan, dataset):
    folder = meta / f"preflight_{time_ns()}"
    folder.mkdir(parents=True)
    gate = meta / "gate.json"
    atomic_json(gate, dict(status="checking", folder=folder.name))
    init = check_rebuild()
    atomic_json(folder / "initialization.json", init)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        checks = run_checks("cuda:0", dataset)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    atomic_json(folder / "checks.json", checks)
    atomic_json(folder / "complexity.json", checks["complexity"])
    torch.cuda.empty_cache()
    probe = capacity(plan["args"], init["model_sha256"])
    atomic_json(folder / "capacity.json", probe)
    atomic_json(folder / "plan.json", plan)
    files = {p.name: sha256(p) for p in folder.iterdir()}
    atomic_json(gate, dict(status="passed", folder=folder.name, files=files))
    print(f"B2 preflight passed. No epoch loop started. Evidence: {folder}")


def verify_gate(meta, plan):
    gate = read(meta / "gate.json")
    require(gate["status"] == "passed", "B2 preflight required")
    folder = meta / gate["folder"]
    files = {"initialization.json", "checks.json", "complexity.json", "capacity.json", "plan.json"}
    require(gate["files"] == {name: sha256(folder / name) for name in files}, "Preflight evidence changed")
    require(read(folder / "plan.json") == plan, "Code, environment, paths, recipe or data changed since preflight")
    require(read(folder / "checks.json")["status"] == "PASSED"
            and read(folder / "capacity.json")["batch"] == [16, 3, 640, 640], "Incomplete preflight")
    return read(folder / "initialization.json")["model_sha256"]


def epochs(csv_file):
    with csv_file.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    require([int(r["epoch"]) for r in rows] == list(range(1, len(rows) + 1)), "Incomplete results.csv")
    return len(rows)


def training_record(run, completed, status):
    files = [run / "weights" / name for name in ("last.pt", "best.pt")] + [run / "results.csv"]
    require(epochs(files[-1]) == completed, "Epoch/CSV mismatch")
    return dict(epochs_completed=completed, status=status, hashes={p.name: sha256(p) for p in files})


def verify_record(run, meta, status):
    record = read(meta / "checkpoint.json")
    expected = training_record(run, record["epochs_completed"], status)
    require(not differences(expected, record),
            f"Expected {status} B2 run with recorded CSV and weight hashes")
    return record


def resume_args(run, meta, args):
    record = verify_record(run, meta, "in_progress")
    last = run / "weights/last.pt"
    ckpt = torch_load(last, map_location="cpu")
    require(0 <= ckpt["epoch"] < args["epochs"] - 1 and ckpt["epoch"] + 1 == record["epochs_completed"]
            and all(ckpt.get(k) is not None for k in ("optimizer", "ema", "updates", "scaler")),
            "Checkpoint stripped, incomplete or budget exhausted")
    require(0 < record["best_epoch"] <= record["epochs_completed"]
            and record["epochs_completed"] - record["best_epoch"] < args["patience"], "Patience exhausted")
    verify_student(ckpt["ema"])
    saved = ckpt["train_args"]
    restored = dict(args, resume=str(last), model=str(last))
    require(not differences(restored if saved["resume"] else args, saved), "Foreign resume recipe")
    return restored


def train(run, meta, plan, resume, initial_hash):
    args = plan["args"]
    if resume:
        require(read(meta / "launch.json") == plan, "Resume plan differs from original launch")
        args = resume_args(run, meta, args)
    else:
        require(not run.exists() and not (meta / "launch.json").exists(), "Preserve existing B2 run")
        atomic_json(meta / "launch.json", plan)
    attempt = meta / f"{'resume' if resume else 'train'}_{time_ns()}"
    attempt.mkdir()

    def start(t):
        setup = check_setup(t, args, None if resume else initial_hash)
        if resume:
            # The stock checkpoint carries best_fitness but omits the early-stopper clock.
            t.stopper.best_epoch = read(meta / "checkpoint.json")["best_epoch"]
            t.stopper.best_fitness = t.best_fitness
        YAML.save(attempt / "actual_train_args.yaml", vars(t.args))
        atomic_json(attempt / "setup.json", dict(optimizer=setup, initialization=t.init_report,
                                                start_epoch=t.start_epoch, amp=t.amp))

    def record(t):
        row = training_record(run, t.epoch + 1, "in_progress")
        atomic_json(meta / "checkpoint.json", dict(row, best_epoch=t.stopper.best_epoch))

    trainer = B2Trainer(overrides=args.copy())
    trainer.add_callback("on_train_start", start)
    trainer.add_callback("on_model_save", record)
    trainer.train()
    # Native final_eval strips optimizer state and changes both file hashes.
    row = training_record(run, trainer.epoch + 1, "completed")
    atomic_json(meta / "checkpoint.json", dict(row, best_epoch=trainer.stopper.best_epoch))


def postprocess(args, run, meta, logs, plan):
    from lcbr_b2_results import benchmark, evaluate, package
    from c19_lif_v1_results import EVAL, POLICY

    require(read(meta / "launch.json") == plan, "Training metadata changed")
    record = verify_record(run, meta, "completed")
    best = run / "weights/best.pt"
    digest = record["hashes"]["best.pt"]
    action = args.action

    def verify_output(report):
        require(report["status"] == "completed" and report["checkpoint_sha256"] == digest
                and report["runtime"]["commit"] == args.sha, "Changed best.pt or source")

    def verify_split(split):
        report = read(meta / split / "metrics.json")
        verify_output(report)
        expected = EXPECTED[split]
        require(report["policy"] == POLICY and report["split"] == split
                and report["data_sha256"] == plan["data_sha256"] and not differences(EVAL, report["settings"])
                and report["split_paths_sha256"] == expected["split_paths_sha256"]
                and (report["images"], report["ground_truth"]) == (expected["images"], expected["boxes"])
                and report["predictions_gt_sha256"] == sha256(meta / split / "predictions_gt.jsonl.gz"),
                f"Evaluation evidence mismatch for {split}")

    if action in ("val", "test", "speed"):
        final = meta / action
        require(not final.exists(), f"Preserve previous result: {final}")
        if action == "test":
            require(args.frozen, "Explicit --frozen required after selecting a backbone")
            verify_split("val")
        # Preserve incomplete attempts without blocking a new evaluation.
        output = meta / f"attempt_{action}_{time_ns()}"
        if action == "speed":
            verify_output(benchmark(best, output, args.device))
        else:
            verify_output(evaluate(best, args.data, action, output, args.device))
        output.rename(final)
        if action != "speed":
            verify_split(action)
    elif action == "pack":
        verify_split("val")
        verify_output(read(meta / "speed/speed.json"))
        require((run / "args.yaml").is_file() and any(meta.glob("train_*/actual_train_args.yaml")),
                "Missing training configuration")
        if (meta / "test").exists():
            verify_split("test")
        require(any(logs.glob("train_*.log")), "Missing AutoDL training log")
        destination = args.root / "downloads" / f"{EXPERIMENT}_{time_ns()}.zip"
        inputs = {"training": run, "metadata": meta, "logs": logs}
        print(package(destination, inputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = ("check", "preflight", "train", "resume", "status", "val", "test", "complexity", "speed", "pack")
    parser.add_argument("action", choices=actions)
    parser.add_argument("--sha", help="Exact external 40-character B2 commit")
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    parser.add_argument("--data", type=Path, help="Original single-class crack_det YAML with absolute path")
    parser.add_argument("--device", help="One CUDA index, or cpu for local checks")
    parser.add_argument("--report", type=Path, help="Optional new local check report file")
    parser.add_argument("--frozen", action="store_true", help="Explicitly authorize independent Test")
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.device = args.device or ("cpu" if args.action == "check" else "0")
    if args.data:
        args.data = args.data.resolve(strict=True)
    torch.set_num_threads(4)
    run = args.root / "runs" / EXPERIMENT
    meta = args.root / "outputs" / EXPERIMENT
    logs = args.root / "logs" / EXPERIMENT
    lock = args.root / "locks" / (EXPERIMENT + ".lock")
    if args.action == "status":
        print(f"Run: {run}\nLogs: {logs}\nLock: {lock}")
        for name in ("state.json", "gate.json", "checkpoint.json"):
            if (meta / name).is_file():
                print(name, read(meta / name))
        if lock.exists():
            try:
                with exclusive(lock):
                    print("Worker inactive")
            except RuntimeError:
                print("Worker active")
        return
    with read_only_data():
        if args.action == "check":
            return check_local(args)
        if args.action == "complexity":
            environment(args.sha)
            print(json.dumps(complexity(build_student()[0]), indent=2))
            return
        require(sys.platform == "linux" and args.sha and args.device.isdigit(), "Linux, --sha and one GPU required")
        args.data = args.data or Path(HISTORICAL_DATA)
        with exclusive(lock):
            select_device(args.device)
            info = environment(args.sha)
            dataset, inventory = check_data(args.data)
            train_args, delta = recipe(run, args.data, args.device)
            plan = dict(environment=info, args=train_args, changes=delta, backbone_init="random",
                        data_sha256=sha256(args.data), inventory=inventory, model_sha256=sha256(MODEL_YAML))
            state = dict(action=args.action, pid=os.getpid(), started_ns=time_ns(), commit=args.sha)
            atomic_json(meta / "state.json", dict(state, status="running"))
            try:
                if args.action == "preflight":
                    require(not run.exists(), "Do not alter evidence of an existing run")
                    preflight(meta, plan, dataset)
                else:
                    initial_hash = verify_gate(meta, plan)
                    if args.action in ("train", "resume"):
                        train(run, meta, plan, args.action == "resume", initial_hash)
                    else:
                        postprocess(args, run, meta, logs, plan)
            except BaseException as exc:
                atomic_json(meta / "state.json", dict(state, status="failed", error=repr(exc), ended_ns=time_ns()))
                raise
            atomic_json(meta / "state.json", dict(state, status="success", ended_ns=time_ns()))


if __name__ == "__main__":
    main()
