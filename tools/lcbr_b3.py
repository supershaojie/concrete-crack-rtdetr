"""Local B3 acceptance and isolated AutoDL lifecycle. No action implicitly starts training or Test."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import time_ns

# Keep local probes independent of user settings, fonts and editable installations.
if __name__ == "__main__":
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b3_settings_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b3_data import EXPECTED, EXPERIMENT, check_data, dataset_snapshot, differences, read_only_data, recipe
from lcbr_b3_init import (
    BASE_YAML, MODEL_YAML, ROOT, B3Trainer, YAML, audit_optimizer, build_student,
    check_rebuild, require, verify_student,
)
from c19_lif_v1_diagnostic import atomic_json
from check_lcbr_b3 import complexity, run_checks
from init_c19_lif_v1 import runtime, sha256
import torch
from ultralytics.nn.modules import MobileNetV4ConvSmall
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import TORCH_2_4, select_device

BASE = "a0459d6a652cb702699087c88fa39a3e4c4087ec"
BRANCH = "exp-lcbr-kd-mobilenetv4-v1"
HISTORICAL_DATA = "/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml"
DEFAULT_ROOT = "/root/autodl-tmp/projects/LCBR-DETR-KD"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def environment(expected=None):
    info = runtime()
    info["platform"] = platform.platform()
    info["torch_threads"] = torch.get_num_threads()
    info["packages"] = {name: version(name) for name in
                        ("numpy", "scipy", "torchvision", "ultralytics-thop", "Pillow", "PyYAML")}
    info["branch"] = git("branch", "--show-current")
    info["model_yaml"] = str(MODEL_YAML)
    info["backbone"] = str(Path(inspect.getfile(MobileNetV4ConvSmall)).resolve())
    require(Path(info["backbone"]) == ROOT / "ultralytics-main/ultralytics/nn/modules/mobilenetv4_conv_small.py",
            "Non-local MobileNetV4 source")
    info["deps"] = os.environ.get("B3_DEPS", "")
    info["cudnn"] = torch.backends.cudnn.version()
    info["tree"] = git("rev-parse", "HEAD^{tree}")
    info["parent"] = git("rev-parse", "HEAD^")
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
        # Native Trainer embeds origin in checkpoints. Reject credentials and unrelated remotes before saving.
        repo = "supershaojie/concrete-crack-rtdetr"
        allowed = {prefix + repo + suffix for prefix in ("https://github.com/", "git@github.com:",
                                                        "ssh://git@github.com/") for suffix in ("", ".git")}
        require(git("config", "--get-all", "remote.origin.url") in allowed, "Expected credential-free B3 origin")
        require(len(expected) == 40 and info["commit"] == expected, "Expected the exact external B3 SHA")
        require(info["branch"] in ("", BRANCH) and git("rev-list", "--parents", "-1", "HEAD") == f"{expected} {BASE}"
                and git("rev-parse", "HEAD^^{tree}") == "f0733a0224d6412fef8c33b42871d2035f9eb5a1", "Wrong branch or B3 parent")
        require(not git("status", "--porcelain"), "Use a clean, dedicated B3 checkout")
    return info


def check_local(args):
    """No preflight pass file is issued by a local acceptance test."""
    # The generic CPU selector rewrites CUDA_VISIBLE_DEVICES and resets the
    # thread pool. Use an explicit CPU device to preserve both audit settings.
    device = torch.device("cpu") if args.device == "cpu" else select_device(args.device)
    torch.set_num_threads(4)
    report = dict(environment=environment(args.sha), initialization=check_rebuild())
    dataset = None
    if args.data:
        dataset, report["inventory"] = check_data(args.data)
    before = dataset_snapshot(dataset) if dataset else None
    report["checks"] = run_checks(str(device), dataset)
    if dataset:
        require(before == dataset_snapshot(dataset), "Shared dataset changed during local checks")
        report["dataset_snapshot"] = before
    if args.report:
        require(not args.report.exists(), f"Preserve existing report: {args.report}")
        atomic_json(args.report, report)
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))


def check_setup(trainer, args, expected_hash=None):
    actual = vars(trainer.args)
    delta = differences(args, actual)
    require(args.keys() == actual.keys() and not delta, f"Trainer changed recipe [planned, actual]: {delta}")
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
    with tempfile.TemporaryDirectory(prefix="lcbr_b3_capacity_") as tmp:
        run = Path(tmp).resolve() / EXPERIMENT
        probe = dict(args, project=str(run.parent), save_dir=str(run))
        trainer = B3Trainer(overrides=probe.copy())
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
        require(trainer.optimizer.state and float(norm) > 0, "No capacity update")
        return dict(optimizer=optimizer, amp=True, actual_args=vars(trainer.args), batch=list(batch["img"].shape),
                    loss=float(loss.detach()),
                    gradient_norm=float(norm), peak_allocated_bytes=torch.cuda.max_memory_allocated())


def preflight(meta, plan, dataset):
    folder = meta / f"preflight_{time_ns()}"
    folder.mkdir(parents=True)
    gate = meta / "gate.json"
    atomic_json(gate, dict(status="checking", folder=folder.name))
    atomic_json(folder / "plan.json", plan)
    init = check_rebuild()
    require(init["width_mult"] == 1.5 and init["trainer_exact"], "Unexpected B3 initialization")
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
    after = dataset_snapshot(dataset)
    atomic_json(folder / "dataset.json", dict(before=plan["dataset_snapshot"], after=after))
    require(after == plan["dataset_snapshot"], "Shared dataset changed during preflight")
    files = {p.name: sha256(p) for p in folder.iterdir()}
    # Only the launcher may publish 'passed', and only after both Python and tee exited cleanly.
    atomic_json(gate, dict(status="checked", folder=folder.name, files=files))
    print(f"B3 checks complete. No epoch loop started. Evidence: {folder}")


def verify_gate(meta, plan):
    gate = read(meta / "gate.json")
    require(gate["status"] == "passed" and gate["worker_exit"] == gate["log_exit"] == 0,
            "Require successful B3 preflight and log")
    require(Path(gate["folder"]).name == gate["folder"] and gate["folder"].startswith("preflight_"),
            "Invalid preflight folder")
    folder = meta / gate["folder"]
    files = {"initialization.json", "checks.json", "complexity.json", "capacity.json", "plan.json", "dataset.json"}
    require(gate["files"] == {name: sha256(folder / name) for name in files}, "Preflight evidence changed")
    require(json.dumps(read(folder / "plan.json"), sort_keys=True) == json.dumps(plan, sort_keys=True),
            "Code, environment, paths, recipe or data changed since preflight")
    probe = read(folder / "capacity.json")
    snapshot = read(folder / "dataset.json")
    require(snapshot["after"] == snapshot["before"] == plan["dataset_snapshot"]
            and read(folder / "checks.json")["status"] == "PASSED"
            and probe["amp"] is True and probe["batch"] == [16, 3, 640, 640], "Incomplete preflight")
    return read(folder / "initialization.json")["model_sha256"]


def epochs(csv_file):
    with csv_file.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    require(rows and all(None not in row and all(row.values()) for row in rows)
            and [int(r["epoch"]) for r in rows] == list(range(1, len(rows) + 1)), "Incomplete results.csv")
    return len(rows)


def training_record(run, completed, status):
    files = [run / "weights" / name for name in ("last.pt", "best.pt")] + [run / "results.csv"]
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in files),
            "Require full best.pt, last.pt and results.csv. Preserve partial runs for review.")
    require(epochs(files[-1]) == completed, "Epoch/CSV mismatch")
    return dict(experiment=EXPERIMENT, epochs_completed=completed, status=status, hashes={p.name: sha256(p) for p in files})


def verify_record(run, meta, status):
    record = read(meta / "checkpoint.json")
    expected = training_record(run, record["epochs_completed"], status)
    require(not differences(expected, record),
            f"Expected {status} B3 run with recorded CSV and weight hashes")
    return record


def resume_args(run, meta, args):
    record = verify_record(run, meta, "in_progress")
    last = run / "weights/last.pt"
    ckpt = torch_load(last, map_location="cpu")
    require(0 <= ckpt["epoch"] < args["epochs"] - 1 and ckpt["epoch"] + 1 == record["epochs_completed"]
            and all(ckpt.get(k) is not None for k in ("optimizer", "ema", "updates", "scaler")),
            "Checkpoint stripped, incomplete or budget exhausted")
    require(ckpt["optimizer"].get("state") and ckpt["updates"] > 0 and (not args["amp"] or ckpt["scaler"]),
            "Missing optimizer, AMP scaler or EMA updates")
    require(0 < record["best_epoch"] <= record["epochs_completed"]
            and record["epochs_completed"] - record["best_epoch"] < args["patience"], "Patience exhausted")
    verify_student(ckpt["ema"])
    saved = ckpt["train_args"]
    restored = dict(args, resume=str(last), model=str(last))
    require(saved.keys() == args.keys() and not differences(restored if saved["resume"] else args, saved),
            "Foreign resume recipe")
    return restored


def restore_stopper(t, record):
    require(t.start_epoch == record["epochs_completed"] and t.scheduler.last_epoch == t.start_epoch - 1
            and t.optimizer.state and t.ema.updates == record["ema_updates"]
            and t.best_fitness == record["best_fitness"], "Optimizer, EMA, scheduler or epoch changed on resume")
    t.stopper.best_epoch = record["best_epoch"]
    t.stopper.best_fitness = record["best_fitness"]
    t.stopper.possible_stop = record["possible_stop"]


def train(run, meta, plan, resume, initial_hash):
    args = plan["args"]
    if resume:
        require(read(meta / "launch.json") == plan, "Resume plan differs from original launch")
        args = resume_args(run, meta, args)
    else:
        require(not run.exists() and not (meta / "launch.json").exists(), "Preserve existing B3 run")
        require(check_rebuild()["model_sha256"] == initial_hash, "Fresh model differs from preflight")
        atomic_json(meta / "launch.json", plan)
    attempt = meta / f"{'resume' if resume else 'train'}_{time_ns()}"
    attempt.mkdir()

    def start(t):
        setup = check_setup(t, args, None if resume else initial_hash)
        if resume:
            # The stock checkpoint carries best_fitness but omits the early-stopper clock.
            restore_stopper(t, read(meta / "checkpoint.json"))
        YAML.save(attempt / "actual_train_args.yaml", vars(t.args))
        atomic_json(attempt / "setup.json", dict(optimizer=setup, initialization=t.init_report,
                                                changes=differences(plan["args"], vars(t.args)),
                                                start_epoch=t.start_epoch, amp=t.amp))

    def record(t):
        row = training_record(run, t.epoch + 1, "in_progress")
        atomic_json(meta / "checkpoint.json", dict(row, best_epoch=t.stopper.best_epoch,
                                                   best_fitness=float(t.stopper.best_fitness),
                                                   possible_stop=t.stopper.possible_stop, ema_updates=t.ema.updates))

    trainer = B3Trainer(overrides=args.copy())
    trainer.add_callback("on_train_start", start)
    trainer.add_callback("on_model_save", record)
    trainer.train()
    # Native final_eval strips optimizer state and changes both file hashes.
    row = training_record(run, trainer.epoch + 1, "completed")
    reason = "epoch_budget" if row["epochs_completed"] == args["epochs"] else "early_stopping"
    atomic_json(meta / "checkpoint.json", dict(row, best_epoch=trainer.stopper.best_epoch, stop_reason=reason,
                                               best_fitness=float(trainer.stopper.best_fitness)))


def postprocess(args, run, meta, logs, plan):
    from lcbr_b3_results import benchmark, evaluate, package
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

    if action == "complexity":
        output = meta / "complexity.json"
        require(not output.exists(), "Preserve existing complexity report")
        model = torch_load(best, map_location="cpu")
        model = (model.get("ema") or model["model"]).float()
        model.requires_grad_(True)  # final_eval strips gradients from the serialized model
        verify_student(model)
        result = complexity(model)
        require(sha256(best) == digest, "Checkpoint changed during measurement")
        report = dict(status="completed", checkpoint_sha256=digest, runtime=plan["environment"], results=result)
        atomic_json(output, report)
        print(json.dumps(report, indent=2))
    elif action in ("val", "test", "speed"):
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
            verify_output(evaluate(best, args.data, action, output, args.device, frozen=args.frozen))
        output.rename(final)
        if action != "speed":
            verify_split(action)
    elif action == "pack":
        verify_split("val")
        verify_output(read(meta / "speed/speed.json"))
        verify_output(read(meta / "complexity.json"))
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
    actions = ("check", "preflight", "train", "resume", "val", "test", "complexity", "speed", "pack")
    parser.add_argument("action", choices=actions)
    parser.add_argument("--sha", help="Exact external 40-character B3 commit")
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
        # Do not allow direct calls that skip the dedicated lock, tee and status journal.
        from lcbr_b3_worker import verify_worker
        verify_worker(args.root, args.action, args.sha)
        args.data = args.data or Path(HISTORICAL_DATA)
        select_device(args.device)
        info = environment(args.sha)
        require(Path(info["executable"]).resolve() == Path(os.environ["B3_PYTHON"]).resolve(),
                "Unexpected Python executable")
        dataset, inventory = check_data(args.data)
        train_args, delta = recipe(run, args.data, args.device)
        plan = dict(environment=info, args=train_args, changes=delta, backbone_init="random",
                    width_mult=1.5, channels=[96, 144, 192], model="MobileNetV4-Conv-Small",
                    data_sha256=sha256(args.data), inventory=inventory, model_sha256=sha256(MODEL_YAML),
                    dataset_snapshot=dataset_snapshot(dataset))
        if args.action == "preflight":
            require(not run.exists(), "Do not alter evidence of an existing run")
            preflight(meta, plan, dataset)
        else:
            initial_hash = verify_gate(meta, plan)
            if args.action in ("train", "resume"):
                train(run, meta, plan, args.action == "resume", initial_hash)
            else:
                postprocess(args, run, meta, logs, plan)


if __name__ == "__main__":
    main()
