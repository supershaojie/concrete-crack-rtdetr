"""Local B5 acceptance and isolated AutoDL lifecycle. No action implicitly starts training or Test."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import time_ns
from unittest.mock import patch

# Keep local probes independent of user settings, fonts and editable installations.
if __name__ == "__main__" and ("--sha" not in sys.argv or sys.argv[1] == "check"):
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b5_settings_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b5_data import EXPECTED, EXPERIMENT, check_data, differences, read_only_data, recipe, snapshot
from lcbr_b5_init import (
    BASE_YAML, MODEL_YAML, ROOT, B5Trainer, YAML, audit_optimizer, build_student,
    check_rebuild, model_hash, require, verify_student,
)
from c19_lif_v1_diagnostic import atomic_json
from check_lcbr_b5 import complexity, run_checks
from init_c19_lif_v1 import runtime, sha256
import torch
from ultralytics.nn.modules import ConvNeXtV2AttoBackbone
from ultralytics.utils import GIT
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import TORCH_2_4, select_device

BASE = "a0459d6a652cb702699087c88fa39a3e4c4087ec"
BRANCH = "exp-lcbr-kd-convnextv2-atto-v1"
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
    source = Path(inspect.getfile(ConvNeXtV2AttoBackbone)).resolve()
    require(source == ROOT / "ultralytics-main/ultralytics/nn/modules/convnextv2_atto.py", "Wrong B5 backbone import")
    info.update(model_yaml=str(MODEL_YAML), backbone=str(source), backbone_sha256=sha256(source),
                base=BASE, tree=git("rev-parse", "HEAD^{tree}"), cudnn=torch.backends.cudnn.version(),
                origin="https://github.com/supershaojie/concrete-crack-rtdetr")
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        info.update(gpu_memory=gpu.total_memory, compute_capability=[gpu.major, gpu.minor])
    require(info["packages"]["ultralytics-thop"] == "2.1.6", "Expected ultralytics-thop==2.1.6")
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
        require(len(expected) == 40 and info["commit"] == expected, "Expected the exact external B5 SHA")
        require(info["branch"] in ("", BRANCH) and git("show", "-s", "--format=%P", "HEAD") == BASE
                and git("rev-parse", BASE + "^{tree}") == "f0733a0224d6412fef8c33b42871d2035f9eb5a1",
                "Wrong B5 branch, parent or base tree")
        require(not git("status", "--porcelain"), "Use a clean, dedicated B5 checkout")
        if os.getenv("B5_PYTHON"):
            require(Path(sys.executable).samefile(os.environ["B5_PYTHON"]), "Unexpected Python interpreter")
    return info


def check_local(args):
    """No preflight pass file is issued by a local acceptance test."""
    report = dict(environment=environment(args.sha), initialization=check_rebuild())
    dataset = None
    if args.data:
        dataset, report["inventory"] = check_data(args.data)
        before = snapshot(dataset)
    report["checks"] = run_checks(str(select_device(args.device)), dataset)
    if dataset:
        require(snapshot(dataset) == before, "Shared data changed during local acceptance")
        report["unchanged_dataset"] = before
    if args.report:
        require(not args.report.exists(), f"Preserve existing report: {args.report}")
        atomic_json(args.report, report)
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))


def check_setup(trainer, args, expected_hash=None):
    actual = vars(trainer.args)
    delta = differences(args, actual)
    require(actual.keys() == args.keys() and not delta,
            f"Trainer changed recipe: {delta}, extra={actual.keys() - args.keys()}")
    require(trainer.amp and trainer.batch_size == 16 and trainer.epochs == 200, "Training budget/AMP changed")
    verify_student(trainer.model)
    require(trainer.model.nc == 1 and trainer.model.names == {0: "crack"}, "Wrong trainer classes")
    for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
        ds = loader.dataset
        counts = dict(images=len(ds), boxes=sum(len(d["cls"]) for d in ds.labels))
        require(not differences(counts, EXPECTED[split]), f"Native dataset changed: {split} {counts}")
    if expected_hash:
        require(trainer.init_report["model_sha256"] == expected_hash, "Initialization changed since preflight")
    require(model_hash(trainer.model) == trainer.init_report["model_sha256"], "State drift before first batch")
    return audit_optimizer(trainer.model, trainer.optimizer)


def capacity(args, initial_hash):
    """Disposable Trainer and one real batch, without entering the epoch loop or touching production runs."""
    with tempfile.TemporaryDirectory(prefix="lcbr_b5_capacity_") as tmp:
        run = Path(tmp).resolve() / EXPERIMENT
        probe = dict(args, project=str(run.parent), save_dir=str(run))
        free_before, total = torch.cuda.mem_get_info()
        trainer = B5Trainer(overrides=probe.copy())
        trainer._setup_train()
        optimizer = check_setup(trainer, probe, initial_hash)
        torch.cuda.reset_peak_memory_stats()
        batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
        require(tuple(batch["img"].shape) == (16, 3, 640, 640), "Expected B16 RGB/640")
        require(batch["cls"].numel() > 0, "Capacity batch unexpectedly has no GT")
        trainer.model.train()
        with torch.autocast("cuda"):
            loss = trainer.model(batch)[0].sum()
        require(torch.isfinite(loss), "Nonfinite capacity loss")
        scaler = (torch.amp.GradScaler("cuda", init_scale=128) if TORCH_2_4
                  else torch.cuda.amp.GradScaler(init_scale=128))
        scaler.scale(loss).backward()
        scaler.unscale_(trainer.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 10.0, error_if_nonfinite=True)
        stem = next(trainer.model.model[0].parameters())
        before = stem.detach().clone()
        scaler.step(trainer.optimizer)
        scaler.update()
        torch.cuda.synchronize()
        free_after, _ = torch.cuda.mem_get_info()
        steps = [int(row["step"].item()) for row in trainer.optimizer.state.values()]
        require(not torch.equal(stem, before) and len(steps) == optimizer["covered"] and set(steps) == {1},
                "Capacity optimizer step skipped or incomplete")
        require(all(torch.isfinite(p).all() for p in trainer.model.parameters()), "Nonfinite weights after step")
        return dict(optimizer=optimizer, amp=True, update=True, updated_states=len(steps), finite=True, scale=128,
                    batch=list(batch["img"].shape), loss=float(loss.detach()), gradient_norm=float(norm),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    total_bytes=total, free_before_bytes=free_before, free_after_bytes=free_after,
                    trainer_args=vars(trainer.args))


def preflight(meta, plan, dataset):
    folder = meta / f"preflight_{time_ns()}"
    folder.mkdir(parents=True)
    gate = meta / "gate.json"
    before = snapshot(dataset)
    atomic_json(folder / "plan.json", plan)
    try:
        init = check_rebuild()
        atomic_json(folder / "initialization.json", init)
        checks = run_checks("cuda:0", dataset)
        atomic_json(folder / "checks.json", checks)
        atomic_json(folder / "complexity.json", checks["complexity"])
        torch.cuda.empty_cache()
        probe = capacity(plan["args"], init["model_sha256"])
        atomic_json(folder / "capacity.json", probe)
    finally:
        after = snapshot(dataset)
        atomic_json(folder / "readonly.json", dict(before=before, after=after))
        require(before == after, "Shared data changed during preflight")
    files = {p.name: sha256(p) for p in folder.iterdir()}
    # The lock owner publishes "passed" only after both the worker and its log writer exit cleanly.
    atomic_json(gate, dict(status="ready", folder=folder.name, files=files, commit=plan["environment"]["commit"]))
    print(f"B5 preflight evidence ready. No epoch loop started. Evidence: {folder}")


def verify_gate(meta, plan):
    gate = read(meta / "gate.json")
    require(gate["status"] == "passed" and type(gate.get("exit_code")) is int and gate["exit_code"] == 0
            and gate["commit"] == plan["environment"]["commit"], "B5 preflight required")
    folder = meta / gate["folder"]
    require(folder.parent == meta and folder.name.startswith("preflight_") and not folder.is_symlink(),
            "Wrong preflight evidence directory")
    files = {"initialization.json", "checks.json", "complexity.json", "capacity.json", "plan.json", "readonly.json"}
    require(gate["files"] == {name: sha256(folder / name) for name in files}, "Preflight evidence changed")
    require(json.dumps(read(folder / "plan.json"), sort_keys=True) == json.dumps(plan, sort_keys=True),
            "Code, environment, paths, recipe or data changed since preflight")
    probe = read(folder / "capacity.json")
    readonly = read(folder / "readonly.json")
    require(read(folder / "checks.json")["status"] == "PASSED"
            and probe["batch"] == [16, 3, 640, 640] and probe["amp"] and probe["finite"] and probe["update"]
            and probe.get("updated_states") == 412 and readonly["before"] == readonly["after"], "Incomplete preflight")
    return read(folder / "initialization.json")["model_sha256"]


def epochs(csv_file):
    with csv_file.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    require(rows and all(None not in r and all(v and math.isfinite(float(v)) for v in r.values()) for r in rows),
            "Missing or partial CSV row")
    require([int(r["epoch"]) for r in rows] == list(range(1, len(rows) + 1)), "Incomplete results.csv")
    return len(rows)


def training_record(run, completed, status):
    files = [run / "weights" / name for name in ("last.pt", "best.pt")] + [run / "results.csv"]
    require(not run.is_symlink() and all(p.is_file() and p.resolve() == p and p.stat().st_size > 0 for p in files),
            "Missing, empty or redirected CSV/last.pt/best.pt")
    require(epochs(files[-1]) == completed, "Epoch/CSV mismatch")
    return dict(epochs_completed=completed, status=status, hashes={p.name: sha256(p) for p in files})


def verify_record(run, meta, status):
    record = read(meta / "checkpoint.json")
    expected = training_record(run, record["epochs_completed"], status)
    require(not differences(expected, record),
            f"Expected {status} B5 run with recorded CSV and weight hashes")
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
    require(saved.keys() == args.keys() and not differences(restored if saved["resume"] else args, saved),
            "Foreign resume recipe")
    require(ckpt["best_fitness"] == record["best_fitness"] and ckpt["updates"] == record["ema_updates"]
            and ckpt["updates"] > 0 and ckpt["scaler"] == record["scaler"]
            and (not args["amp"] or ckpt["scaler"].get("scale", 0) > 0), "EMA, fitness or scaler mismatch")
    groups = ckpt["optimizer"]["param_groups"]
    names = [g["param_names"] for g in groups]
    require(names == record["param_names"], "Optimizer group order mismatch")
    return restored


def checkpoint_state(t, run, status):
    row = training_record(run, t.epoch + 1, status)
    return dict(row, best_epoch=t.stopper.best_epoch, best_fitness=t.best_fitness, ema_updates=t.ema.updates,
                scaler=t.scaler.state_dict(), param_names=[g["param_names"] for g in t.optimizer.param_groups],
                scheduler_last_epoch=t.scheduler.last_epoch)


def restore_clock(t, record):
    """Native restore sets scheduler.last_epoch. Restore the missing early-stop clock before the first batch."""
    require(t.start_epoch == record["epochs_completed"] and t.ema.updates == record["ema_updates"]
            and t.scaler.state_dict() == record["scaler"] and t.best_fitness == record["best_fitness"]
            and t.scheduler.last_epoch == record["scheduler_last_epoch"] == t.start_epoch - 1,
            "Resume clocks, EMA or scaler changed")
    t.stopper.best_epoch = record["best_epoch"]
    t.stopper.best_fitness = t.best_fitness
    t.stopper.possible_stop = t.start_epoch - t.stopper.best_epoch >= t.stopper.patience - 1


def train(run, meta, plan, resume, initial_hash):
    args = plan["args"]
    if resume:
        require(read(meta / "launch.json") == plan, "Resume plan differs from original launch")
        args = resume_args(run, meta, args)
    else:
        require(not run.exists() and not (meta / "launch.json").exists(), "Preserve existing B5 run")
        atomic_json(meta / "launch.json", plan)
    attempt = meta / f"{'resume' if resume else 'train'}_{time_ns()}"
    attempt.mkdir()

    def start(t):
        setup = check_setup(t, args, None if resume else initial_hash)
        if resume:
            restore_clock(t, read(meta / "checkpoint.json"))
        init = read(meta / read(meta / "gate.json")["folder"] / "initialization.json")
        require(setup["order_sha256"] == init["optimizer"]["order_sha256"], "Changed AdamW group order")
        YAML.save(attempt / "actual_train_args.yaml", vars(t.args))
        atomic_json(attempt / "setup.json", dict(optimizer=setup, initialization=t.init_report,
                                                changes=differences(plan["args"], vars(t.args)),
                                                start_epoch=t.start_epoch, amp=t.amp))

    def record(t):
        atomic_json(meta / "checkpoint.json", checkpoint_state(t, run, "in_progress"))

    trainer = B5Trainer(overrides=args.copy())
    trainer.add_callback("on_train_start", start)
    trainer.add_callback("on_model_save", record)
    # Native checkpoints embed git metadata. Never copy a credential-bearing remote URL into them.
    identity = plan["environment"]
    with patch.object(GIT, "origin", identity["origin"]), patch.object(GIT, "commit", identity["commit"]):
        trainer.train()
    # Native final_eval strips optimizer state and changes both file hashes.
    row = checkpoint_state(trainer, run, "completed")
    patience = row["epochs_completed"] - row["best_epoch"] >= args["patience"]
    require(patience or row["epochs_completed"] == args["epochs"], "Unexpected early termination")
    row["reason"] = "patience" if patience else "epoch_budget"
    atomic_json(meta / "checkpoint.json", row)


def postprocess(args, run, meta, logs, plan):
    from lcbr_b5_results import benchmark, evaluate, measure_complexity, package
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

    if action in ("val", "test", "speed", "complexity"):
        final = meta / action
        require(not final.exists(), f"Preserve previous result: {final}")
        if action == "test":
            require(args.frozen, "Explicit --frozen required after selecting a backbone")
            verify_split("val")
        # Preserve incomplete attempts without blocking a new evaluation.
        output = meta / f"attempt_{action}_{time_ns()}"
        if action in ("speed", "complexity"):
            measure = benchmark if action == "speed" else measure_complexity
            verify_output(measure(best, output, args.device))
        else:
            verify_output(evaluate(best, args.data, action, output, args.device))
        output.rename(final)
        if action in ("val", "test"):
            verify_split(action)
    elif action == "pack":
        measured = {}
        for name in ("val", "test", "speed", "complexity"):
            present = (meta / name).exists()
            measured[name] = "completed" if present else "not measured"
            if present and name in ("val", "test"):
                verify_split(name)
            elif present:
                verify_output(read(meta / name / (name + ".json")))
        require((run / "args.yaml").is_file() and any(meta.glob("train_*/actual_train_args.yaml")),
                "Missing training configuration")
        require(any(logs.glob("train_*.log")), "Missing AutoDL training log")
        destination = args.root / "downloads" / f"{EXPERIMENT}_{time_ns()}.zip"
        inputs = {"training": run, "metadata": meta, "logs": logs}
        with tempfile.TemporaryDirectory(prefix="lcbr_b5_summary_") as tmp:
            atomic_json(Path(tmp) / "summary.json", dict(experiment=EXPERIMENT, commit=args.sha,
                        selection="training Val fitness", best_sha256=digest, measurements=measured,
                        completed=record["epochs_completed"], reason=record["reason"]))
            print(package(destination, dict(inputs, summary=Path(tmp))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = ("check", "preflight", "train", "resume", "val", "test", "complexity", "speed", "pack")
    parser.add_argument("action", choices=actions)
    parser.add_argument("--sha", help="Exact external 40-character B5 commit")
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
    with read_only_data():
        if args.action == "check":
            return check_local(args)
        if args.action == "complexity" and not args.sha:
            environment()
            print(json.dumps(complexity(build_student()[0]), indent=2))
            return
        require(sys.platform == "linux" and args.sha and args.device.isdigit(), "Linux, --sha and one GPU required")
        from lcbr_b5_ops import verify_inherited_lock

        verify_inherited_lock(args.root)
        args.data = args.data or Path(HISTORICAL_DATA)
        select_device(args.device)
        info = environment(args.sha)
        dataset, inventory = check_data(args.data)
        train_args, delta = recipe(run, args.data, args.device)
        plan = dict(environment=info, args=train_args, changes=delta, backbone_init="random",
                    experiment="B5 ConvNeXtV2-Atto ×0.8", width_mult=0.8, dims=[32, 64, 128, 256], depths=[2, 2, 6, 2],
                    data_sha256=sha256(args.data), inventory=inventory, model_sha256=sha256(MODEL_YAML),
                    images_metadata=snapshot(dataset / "images", images_only=True))
        if args.action == "preflight":
            require(not run.exists() and not (meta / "launch.json").exists(), "Do not alter an existing run")
            preflight(meta, plan, dataset)
        else:
            initial_hash = verify_gate(meta, plan)
            if args.action in ("train", "resume"):
                train(run, meta, plan, args.action == "resume", initial_hash)
            else:
                postprocess(args, run, meta, logs, plan)


if __name__ == "__main__":
    main()
