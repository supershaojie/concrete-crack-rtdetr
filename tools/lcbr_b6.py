"""Local B6 acceptance and isolated AutoDL lifecycle. No action implicitly starts training or Test."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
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
if __name__ == "__main__" and "--lock-fd" not in sys.argv:
    _settings = tempfile.TemporaryDirectory(prefix="lcbr_b6_settings_")
    os.environ.update(YOLO_CONFIG_DIR=_settings.name, MPLCONFIGDIR=_settings.name,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1")

from lcbr_b6_data import EXPECTED, EXPERIMENT, check_data, differences, read_only_data, recipe, snapshot
from lcbr_b6_init import (
    BASE_YAML, MODEL_YAML, ROOT, B6Trainer, YAML, audit_optimizer, build_student,
    check_rebuild, model_hash, require, verify_student,
)
from c19_lif_v1_diagnostic import atomic_json
from check_lcbr_b6 import complexity, run_checks
from init_c19_lif_v1 import runtime, sha256
import torch
from ultralytics.nn.modules import EfficientFormerV2S0Backbone
from ultralytics.utils import GIT, USER_CONFIG_DIR
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import TORCH_2_4, select_device

BASE = "a0459d6a652cb702699087c88fa39a3e4c4087ec"
BRANCH = "exp-lcbr-kd-efficientformerv2-s0-v1"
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
    source = Path(inspect.getfile(EfficientFormerV2S0Backbone)).resolve()
    require(source == ROOT / "ultralytics-main/ultralytics/nn/modules/efficientformerv2_s0.py", "Wrong B6 source")
    import thop
    info.update(backbone=str(source), width_mult=0.75, channels=[24, 40, 72, 136], thop=thop.__file__)
    if "--lock-fd" in sys.argv:
        require(Path(sys.executable).resolve() == Path(os.environ["B6_PYTHON"]).resolve(), "Unexpected Python")
        require(USER_CONFIG_DIR.parent.resolve() == Path(os.environ["YOLO_CONFIG_DIR"]).resolve(),
                "Refuse shared Ultralytics settings")
        info["config_dir"] = str(USER_CONFIG_DIR)
        info["deps"] = os.environ["B6_DEPS"]
        info["cuda_visible_devices"] = os.environ["CUDA_VISIBLE_DEVICES"]
        require(info["cuda_visible_devices"] == os.environ["B6_DEVICE"] and torch.cuda.device_count() == 1
                and torch.cuda.current_device() == 0, "Expected exactly the requested physical GPU as cuda:0")
        # Native save_model serializes GIT.origin verbatim; refuse secrets in checkpoint metadata.
        origins = ("https://github.com/", "git@github.com:", "ssh://git@github.com/")
        require(not GIT.origin or GIT.origin.rstrip("/").removesuffix(".git") in
                {p + "supershaojie/concrete-crack-rtdetr" for p in origins}, "Unsafe checkpoint origin URL")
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
        require(info["packages"]["ultralytics-thop"] == "2.1.6", "Need isolated ultralytics-thop==2.1.6")
        require(len(expected) == 40 and info["commit"] == expected, "Expected the exact external B6 SHA")
        require(info["branch"] in ("", BRANCH) and git("rev-parse", "HEAD^") == BASE, "Wrong branch or B6 parent")
        require(not git("status", "--porcelain"), "Use a clean, dedicated B6 checkout")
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


def check_setup(trainer, args, expected_hash=None):
    actual = vars(trainer.args)
    delta = differences(args, actual)
    extra = actual.keys() - args.keys()
    require(not delta and not extra, f"Trainer changed recipe [planned, actual]: {delta}, extra: {extra}")
    require(trainer.amp and trainer.batch_size == 16 and trainer.epochs == 200, "Training budget/AMP changed")
    require(str(trainer.device) == "cuda:0" and os.environ["CUDA_VISIBLE_DEVICES"] == args["device"],
            "Trainer GPU differs from the launch plan")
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
    with tempfile.TemporaryDirectory(prefix="lcbr_b6_capacity_") as tmp:
        run = Path(tmp).resolve() / EXPERIMENT
        probe = dict(args, project=str(run.parent), save_dir=str(run))
        trainer = B6Trainer(overrides=probe.copy())
        trainer._setup_train()
        optimizer = check_setup(trainer, probe, initial_hash)
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
        require(tuple(batch["img"].shape) == (16, 3, 640, 640), "Expected B16 RGB/640")
        trainer.model.train()
        from check_lcbr_b6 import finite_attention
        first = next(trainer.model.parameters())
        before = first.detach().clone()
        # Isolated probe only. Use bounded scaling to distinguish capacity from warmup overflows.
        scaler = (torch.amp.GradScaler("cuda", init_scale=128) if TORCH_2_4
                  else torch.cuda.amp.GradScaler(init_scale=128))
        with finite_attention(trainer.model) as attention:
            with torch.autocast("cuda"):
                loss = trainer.model(batch)[0].sum()
            require(torch.isfinite(loss), "Nonfinite capacity loss")
            scaler.scale(loss).backward()
        scaler.unscale_(trainer.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 10.0, error_if_nonfinite=True)
        scaler.step(trainer.optimizer)
        scaler.update()
        torch.cuda.synchronize()
        require(not torch.equal(first, before) and trainer.optimizer.state[first]["step"].item() == 1
                and all(torch.isfinite(p).all() for p in trainer.model.parameters()), "AMP update skipped or nonfinite")
        return dict(optimizer=optimizer, amp=True, batch=list(batch["img"].shape), loss=float(loss.detach()),
                    gradient_norm=float(norm), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), free_before_bytes=free,
                    free_after_bytes=torch.cuda.mem_get_info()[0], total_bytes=total, probe_scale=128,
                    optimizer_updated=True, attention=attention, actual_args=vars(trainer.args))


def preflight(meta, plan, dataset):
    folder = meta / f"preflight_{time_ns()}"
    folder.mkdir(parents=True)
    gate = meta / "gate.json"
    atomic_json(gate, dict(status="checking", folder=folder.name))
    atomic_json(folder / "plan.json", plan)
    atomic_json(folder / "terminal.json", read(meta / "terminal.json"))
    print("Checking B6 rebuild, FP32, AMP, dynamic shapes, attention, fusion and complexity", flush=True)
    init = check_rebuild()
    atomic_json(folder / "initialization.json", init)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        checks = run_checks("cuda:0", dataset)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    atomic_json(folder / "checks.json", checks)
    atomic_json(folder / "complexity.json", checks["complexity"])
    print("Disposable B16/640 AMP Trainer update", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    probe = capacity(plan["args"], init["model_sha256"])
    atomic_json(folder / "capacity.json", probe)
    require(snapshot(dataset) == plan["shared_snapshot"], "Shared data changed during preflight")
    _, inventory = check_data(Path(plan["args"]["data"]))
    require(inventory == plan["inventory"], "Dataset inventory changed during preflight")
    files = {p.name: sha256(p) for p in folder.iterdir()}
    atomic_json(gate, dict(status="ready", folder=folder.name, files=files))
    print(f"B6 checks complete, awaiting log flush. Evidence: {folder}")


def verify_gate(meta, plan):
    gate = read(meta / "gate.json")
    require(gate["status"] == "passed" and gate.get("exit_code") == 0, "B6 preflight required")
    folder = meta / gate["folder"]
    files = {"initialization.json", "checks.json", "complexity.json", "capacity.json", "plan.json", "terminal.json"}
    require(folder.resolve().parent == meta.resolve() and folder.name.startswith("preflight_"), "Foreign gate")
    require(gate["files"] == {name: sha256(folder / name) for name in files}, "Preflight evidence changed")
    require(read(folder / "plan.json") == plan, "Code, environment, paths, recipe or data changed since preflight")
    require([(r["action"], r["exit_code"]) for r in read(folder / "terminal.json")]
            == [("train", 0), ("resume", 7)], "Missing live tmux evidence")
    require(read(folder / "checks.json")["status"] == "PASSED"
            and read(folder / "capacity.json")["optimizer_updated"]
            and read(folder / "capacity.json")["batch"] == [16, 3, 640, 640], "Incomplete preflight")
    return read(folder / "initialization.json")["model_sha256"]


def epochs(csv_file):
    with csv_file.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    require(all(None not in row and all(v is not None and v.strip() for v in row.values()) for row in rows),
            "Truncated CSV record")
    require([int(r["epoch"]) for r in rows] == list(range(1, len(rows) + 1)), "Incomplete results.csv")
    return len(rows)


def training_record(run, completed, status):
    files = [run / "weights" / name for name in ("last.pt", "best.pt")] + [run / "results.csv"]
    require(run.name == EXPERIMENT and all(p.resolve() == p and p.is_file() for p in files),
            "Missing or linked run files")
    require(epochs(files[-1]) == completed, "Epoch/CSV mismatch")
    return dict(epochs_completed=completed, status=status, hashes={p.name: sha256(p) for p in files})


def verify_record(run, meta, status):
    record = read(meta / "checkpoint.json")
    expected = training_record(run, record["epochs_completed"], status)
    require(not differences(expected, record),
            f"Expected {status} B6 run with recorded CSV and weight hashes")
    return record


def optimizer_order(trainer):
    names = {id(p): k for k, p in trainer.model.named_parameters()}
    groups = [[names[id(p)] for p in g["params"]] for g in trainer.optimizer.param_groups]
    return hashlib.sha256(json.dumps(groups).encode()).hexdigest()


def checkpoint(trainer, run, status):
    row = training_record(run, trainer.epoch + 1, status)
    return dict(row, best_epoch=trainer.stopper.best_epoch, optimizer_order=optimizer_order(trainer),
                optimizer_states=len(trainer.optimizer.state),
                updates=trainer.ema.updates, scaler=trainer.scaler.state_dict())


def restore_check(t, record):
    require(t.start_epoch == record["epochs_completed"] and t.scheduler.last_epoch == t.start_epoch - 1
            and len(t.optimizer.state) == record["optimizer_states"]
            and t.ema.updates == record["updates"] and t.scaler.state_dict() == record["scaler"]
            and optimizer_order(t) == record["optimizer_order"]
            and model_hash(t.ema.ema) == model_hash(t.model), "Optimizer/EMA/scaler/scheduler restore mismatch")
    t.stopper.best_epoch = record["best_epoch"]
    t.stopper.best_fitness = t.best_fitness
    t.stopper.possible_stop = t.start_epoch - t.stopper.best_epoch >= t.args.patience - 1


def resume_args(run, meta, args):
    record = verify_record(run, meta, "in_progress")
    last = run / "weights/last.pt"
    ckpt = torch_load(last, map_location="cpu")
    require(0 <= ckpt["epoch"] < args["epochs"] - 1 and ckpt["epoch"] + 1 == record["epochs_completed"]
            and all(ckpt.get(k) is not None for k in ("optimizer", "ema", "updates", "scaler")),
            "Checkpoint stripped, incomplete or budget exhausted")
    require(0 < record["best_epoch"] <= record["epochs_completed"]
            and record["epochs_completed"] - record["best_epoch"] < args["patience"], "Patience exhausted")
    require(ckpt["updates"] == record["updates"] > 0 and ckpt["scaler"] == record["scaler"]
            and len(ckpt["optimizer"]["state"]) == record["optimizer_states"] > 0
            and len(record["optimizer_order"]) == 64, "Optimizer or EMA incomplete")
    require(not args["amp"] or ckpt["scaler"].get("scale", 0) > 0, "Invalid scaler")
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
        require(not run.exists() and not (meta / "launch.json").exists(), "Preserve existing B6 run")
        atomic_json(meta / "launch.json", plan)
    attempt = meta / f"{'resume' if resume else 'train'}_{time_ns()}"
    attempt.mkdir()

    def start(t):
        setup = check_setup(t, args, None if resume else initial_hash)
        if resume:
            # The stock checkpoint carries best_fitness but omits the early-stopper clock.
            restore_check(t, read(meta / "checkpoint.json"))
        atomic_json(attempt / "recipe_diff.json", differences(plan["args"], vars(t.args)))
        YAML.save(attempt / "actual_train_args.yaml", vars(t.args))
        atomic_json(attempt / "setup.json", dict(optimizer=setup, initialization=t.init_report,
                                                start_epoch=t.start_epoch, amp=t.amp))

    def record(t):
        atomic_json(meta / "checkpoint.json", checkpoint(t, run, "in_progress"))

    trainer = B6Trainer(overrides=args.copy())
    trainer.add_callback("on_train_start", start)
    trainer.add_callback("on_model_save", record)
    trainer.train()
    # Native final_eval strips optimizer state and changes both file hashes.
    row = checkpoint(trainer, run, "completed")
    row["stop_reason"] = "epoch_budget" if row["epochs_completed"] == trainer.epochs else "early_stopping"
    atomic_json(meta / "checkpoint.json", row)


def postprocess(args, run, meta, logs, plan):
    from lcbr_b6_results import benchmark, evaluate, package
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
                and report["label_inventory_sha256"] == expected["label_inventory_sha256"]
                and (report["images"], report["ground_truth"]) == (expected["images"], expected["boxes"])
                and report["predictions_gt_sha256"] == sha256(meta / split / "predictions_gt.jsonl.gz"),
                f"Evaluation evidence mismatch for {split}")

    if action in ("val", "test", "speed"):
        final = meta / action
        if action == "speed" and final.exists():
            old = read(final / "speed.json")
            verify_output(old)
            require(old["timing_scope"] != "no_other_compute_pid_observed", "Preserve uncontended speed result")
        else:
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
        if action == "speed" and final.exists():
            final.rename(meta / f"speed_prior_{time_ns()}")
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
    actions = ("check", "preflight", "train", "resume", "val", "test", "complexity", "speed", "pack")
    parser.add_argument("action", choices=actions)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sha", help="Exact external 40-character B6 commit")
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
    with read_only_data():
        if args.action == "check":
            return check_local(args)
        require(sys.platform == "linux" and args.sha and args.device.isdigit() and args.lock_fd is not None,
                "Use the locked AutoDL shell entry point")
        require(os.path.samestat(os.fstat(args.lock_fd), lock.stat()), "Wrong B6 lock")
        args.data = args.data or Path(HISTORICAL_DATA)
        select_device(args.device)
        info = environment(args.sha)
        if args.action == "complexity":
            report = complexity(build_student()[0])
            atomic_json(meta / f"complexity_{time_ns()}" / "complexity.json", report)
            print(json.dumps(report, indent=2))
            return
        dataset, inventory = check_data(args.data)
        train_args, delta = recipe(run, args.data, args.device)
        plan = dict(environment=info, args=train_args, changes=delta, backbone_init="random",
                    data_sha256=sha256(args.data), inventory=inventory, model_sha256=sha256(MODEL_YAML),
                    shared_snapshot=snapshot(dataset))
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
