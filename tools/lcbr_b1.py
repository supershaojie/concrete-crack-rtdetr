"""B1 CLI. Only start/resume enter the native training loop. See docs/b1_starnet_s050.md."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ultralytics-main"))
DEFAULT_DATA = "/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml"
BRANCH = "exp-lcbr-kd-starnet-s050-v1"
BLOBS = {
    "nn/modules/lif_down.py": "f81c99eaa623b67615307c7c18c1148ffbf7d5d2",
    "nn/modules/cbr.py": "0ee2885f64d529d6563903f4dff34ff3ab137f4e",
    "cfg/models/rt-detr/rtdetr-resnet18-lite-cbr-lif-down.yaml": "b4c6db7e186d9bae9e7cabec40eeee57e1858a45",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def runtime(options):
    import torch
    import ultralytics
    from init_lif_down import require

    path = ROOT / "ultralytics-main/ultralytics"
    require(Path(ultralytics.__file__).resolve() == path / "__init__.py", "Wrong Ultralytics import")
    info = dict(commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                worktree=str(ROOT), python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], thop=version("ultralytics-thop"),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                ultralytics=ultralytics.__file__, ultralytics_version=ultralytics.__version__,
                dirty=bool(git("status", "--porcelain")))
    print(json.dumps(info, indent=2))
    require(re.fullmatch("[a-f0-9]{40}", options.sha) and info["commit"] == options.sha, "Expected full SHA != HEAD")
    require(info["branch"] in {"", BRANCH}, "Wrong branch")
    for name, digest in BLOBS.items():
        file = (path / name).relative_to(ROOT).as_posix()
        require(git("rev-parse", "HEAD:" + file) == digest and git("hash-object", "--", file) == digest,
                f"Original source changed: {file}")
    if options.mode not in ("check", "complexity", "status"):
        require(sys.platform == "linux" and (ROOT / ".git").is_file(), "Formal actions require Linux linked worktree")
        require(not info["dirty"] and info["gpu"] and "LOCAL_RANK" not in os.environ,
                "Expected clean delivery and one visible GPU, no DDP")
    return info


@contextmanager
def lock(folder, mode):
    """The kernel releases this per-ID lock even if the worker dies."""
    if sys.platform != "linux":
        yield False  # only disposable checks can run here
        return
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if mode != "status":
                raise RuntimeError("B1 worker already active") from None
            yield True
            return
        yield False


def preflight(identity, folder, server):
    import torch
    from b1_data import capacity
    from b1_results import complexity
    from check_b1 import run_amp, run_checks
    from init_lif_down import require, write_json

    checks = {}
    for device in ("cpu", "cuda:0") if torch.cuda.is_available() else ("cpu",):
        report = run_checks(device)
        checks[device] = report["status"]
        write_json(folder / f"checks_{device.split(':')[0]}.json", report)
        if device == "cpu":
            print("B1 layers", json.dumps(report["layers"]))
            print("Initialization", report["initialization"]["summary"])
        print(device, checks[device], report["fusion"]["status"])
    if torch.cuda.is_available():
        amp = run_amp()
        checks["amp"] = amp["status"]
        write_json(folder / "amp.json", amp)
    profile = complexity()
    write_json(folder / "complexity.json", profile)
    print("B1 GFLOPs", profile["B1"]["GFLOPs"])
    if server:
        require(checks == {"cpu": "PASSED", "cuda:0": "PASSED", "amp": "PASSED"}, "Incomplete checks")
        gc.collect()
        torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory(prefix="b1_capacity_") as tmp:
            cap = capacity(identity, Path(tmp))
        require(cap["state_sha256"] == report["initialization"]["state_sha256"], "Trainer state drift")
        write_json(folder / "capacity.json", cap)
    else:
        from check_b1_results import check_results

        check_results()
        print("Synthetic single-image Val and archive read-back PASSED")
    return checks


def evidence(folder):
    from init_lif_down import sha256

    return {p.name: sha256(p) for p in sorted(folder.glob("*.json"))}


def checkpoint_record(run, epoch):
    from init_lif_down import require, sha256

    with (run / "results.csv").open(encoding="utf-8") as f:
        epochs = [int(row[0]) for row in list(csv.reader(f))[1:]]
    require(epochs == list(range(1, epoch + 1)) and 1 <= epoch <= 200, "Unexpected completed epochs")
    hashes = {n: sha256(run / n) for n in ("results.csv", "weights/last.pt", "weights/best.pt", "initialization.json")}
    return dict(epochs=epoch, hashes=hashes)


def train(identity, out, folder, resume):
    from b1_data import make_trainer
    from c19_lif_v1_diagnostic import atomic_json
    from init_lif_down import require, sha256, write_json

    args = identity["args"]
    run = Path(args["save_dir"])
    require((out / "gate.json").is_file(), "Run the server preflight first")
    gate = load(out / "gate.json")
    passed = out / gate["folder"]
    required = {"checks_cpu.json", "checks_cuda.json", "amp.json", "capacity.json", "complexity.json",
                "runtime.json", "identity.json"}
    require(gate["status"] == "PASSED" and gate["identity"] == identity and
            gate["checks"] == {"cpu": "PASSED", "cuda:0": "PASSED", "amp": "PASSED"} and
            required <= gate["files"].keys() and gate["files"] == evidence(passed),
            "Missing/stale server preflight. Run preflight again")
    cap = load(passed / "capacity.json")
    require(cap["status"] == "PASSED" and cap["batch"] == 16 and cap["imgsz"] == 640 and cap["amp"] is True,
            "Required B16/640 AMP preflight missing")
    launch = out / "launch.json"
    if resume:
        require(not (out / "completed.json").exists() and load(launch)["identity"] == identity,
                "Completed run or changed resume inputs")
        prior = load(out / "progress.json")
        require(not prior["stopped"] and prior["epochs"] < args["epochs"] and
                prior["hashes"] == checkpoint_record(run, prior["epochs"])["hashes"],
                "Not resumable or last/best/CSV changed")
        shutil.copyfile(run / "args.yaml", folder / "previous_args.yaml")
    else:
        require(not launch.exists() and not run.exists(), f"Preserve prior B1 run at {run}")
        write_json(launch, dict(identity=identity, gate=gate, launch_folder=folder.name))
    shutil.copyfile(args["data"], folder / "data.yaml")
    require(sha256(folder / "data.yaml") == identity["data_sha256"], "Data config changed")
    trainer = make_trainer(args, resume=resume)
    shutil.copyfile(run / "args.yaml", folder / "actual_args.yaml")

    def ready(t):
        if resume:
            require(t.start_epoch == prior["epochs"], "Wrong resume epoch")
            # Upstream last.pt omits the patience counter. Carry it across explicit resumes.
            for key in ("best_epoch", "best_fitness", "possible_stop"):
                setattr(t.stopper, key, prior["stopper"][key])
        else:
            require(t.init_report["state_sha256"] == cap["state_sha256"], "Initial weights changed")
        require(t.amp and t.batch_size == 16 and t.epochs == 200 and t.model.nc == 1, "Training setup changed")

    def progress(t):
        record = checkpoint_record(run, t.epoch + 1)
        record.update(stopped=bool(t.stop), stopper=dict(best_epoch=int(t.stopper.best_epoch),
                      best_fitness=float(t.stopper.best_fitness), possible_stop=bool(t.stopper.possible_stop)))
        atomic_json(out / "progress.json", record)

    trainer.add_callback("on_pretrain_routine_end", ready)
    trainer.add_callback("on_model_save", progress)
    trainer.train()
    # Native final_eval strips optimizer state, so record the final file hashes anew.
    atomic_json(out / "completed.json", checkpoint_record(run, trainer.epoch + 1))


def dispatch(options, info, out, folder):
    from b1_data import ARGS_HASH, EXPERIMENT, recipe, verify_data
    from b1_results import EVAL, POLICY, archive, complexity, evaluate, speed
    from c19_lif_v1_diagnostic import atomic_json
    from init_lif_down import require, sha256, write_json

    mode = options.mode
    if mode == "complexity":
        profile = complexity()
        write_json(folder / "complexity.json", profile)
        print(json.dumps(profile))
        return
    if mode == "preflight":
        atomic_json(out / "gate.json", dict(status="PENDING", folder=folder.name))
    identity = dict(runtime=info)
    if options.data or mode != "check":
        data = Path(options.data or DEFAULT_DATA).resolve()
        args, diff = recipe(options.root, data, options.device)
        identity.update(args=args, diff=diff, historical_args_sha256=ARGS_HASH, **verify_data(data))
        print("Inventory", identity["inventory"], "recipe changes", diff)
    # Integer YAML class keys must compare equal after JSON round-trips.
    identity = json.loads(json.dumps(identity))
    write_json(folder / "identity.json", identity)
    if mode in {"check", "preflight"}:
        checks = preflight(identity, folder, mode == "preflight")
        if mode == "preflight":
            atomic_json(out / "gate.json", dict(status="PASSED", identity=identity, folder=folder.name,
                                                 checks=checks, files=evidence(folder)))
        return
    if mode in {"start", "resume"}:
        train(identity, out, folder, mode == "resume")
        return
    run = Path(args["save_dir"])
    launch, done = load(out / "launch.json"), load(out / "completed.json")
    require(launch["identity"] == identity and done == checkpoint_record(run, done["epochs"]),
            "Source, data, recipe or completed weights changed")
    weights = run / "weights/best.pt"
    best = done["hashes"]["weights/best.pt"]

    def selected(action):
        record = load(out / f"{action}.json")
        path = out / record["file"]
        require(sha256(path) == record["sha256"], f"{action} report changed")
        report = load(path)
        require(report["checkpoint_sha256"] == best, "Different best.pt")
        if action in {"val", "test"}:
            require(report["status"] == "completed" and report["split"] == action and report["policy"] == POLICY
                    and report["data_sha256"] == identity["data_sha256"] and report["commit"] == info["commit"]
                    and all(report["settings"][k] == v for k, v in EVAL.items()), "Evaluation provenance changed")
        return path.parent

    if mode == "pack":
        require(all(p.is_file() and p.stat().st_size for p in (run / "args.yaml",
                    out / launch["launch_folder"] / "actual_args.yaml", out / launch["launch_folder"] / "data.yaml")),
                "Missing training arguments or data YAML")
        gate = launch["gate"]
        passed = out / gate["folder"]
        require(evidence(passed) == gate["files"], "Preflight files changed")
        folders = dict(training=run, preflight=passed, validation=selected("val"), speed=selected("speed"))
        if (out / "test.json").exists():
            folders["test"] = selected("test")
        for name in ("launch", "progress", "completed", "val", "speed", "test"):
            if (out / f"{name}.json").exists():
                shutil.copyfile(out / f"{name}.json", folder / f"{name}.json")
        for name in ("start", "resume"):
            for command in out.glob(name + "-*"):
                if (command / "actual_args.yaml").is_file():
                    folders[command.name] = command
        logs = options.root / "logs" / EXPERIMENT
        require(any(p.stat().st_size for p in logs.glob("start-*.log")), "Training log missing, use autodl_b1.sh")
        # Do not read the current pack log while tee is still writing it.
        for pattern in ("start-*.log", "resume-*.log"):
            for log in logs.glob(pattern):
                shutil.copyfile(log, folder / log.name)
        folders["metadata"] = folder
        print(archive(options.root / "downloads" / f"{EXPERIMENT}-{folder.name}.tar.gz", folders))
        return
    marker = out / f"{mode}.json"
    require(not marker.exists(), f"Preserve completed {mode} evidence")
    if mode == "speed":
        report = speed(weights)
        path = folder / "speed.json"
        write_json(path, report)
    else:
        if mode == "test":
            selected("val")
            require(options.frozen, "Explicit --frozen required for Test")
        report = evaluate(weights, mode, folder, identity, options.device)
        path = folder / "metrics.json"
    require(report["checkpoint_sha256"] == sha256(weights) == best, "Weight changed during evaluation")
    print(json.dumps(report))
    atomic_json(marker, dict(file=path.relative_to(out).as_posix(), sha256=sha256(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices="check preflight start resume status val test complexity speed pack".split())
    parser.add_argument("--root", type=Path, required=True, help="B1 output root. Use a scratch path for local checks")
    parser.add_argument("--data", help="crack_det YAML with absolute path and images/train, images/val, images/test")
    parser.add_argument("--sha", required=True, help="Full externally pinned Git commit")
    parser.add_argument("--device", default="0", help="One CUDA index or cpu for local checks")
    parser.add_argument("--frozen", action="store_true", help="Confirm selection is frozen before independent Test")
    args = parser.parse_args()
    if not (args.device.isdecimal() or args.device == "cpu" and args.mode in {"check", "complexity", "status"}):
        parser.error("Select a single GPU")
    args.root = args.root.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES="" if args.device == "cpu" else args.device,
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    # Configure before importing Ultralytics. Never write global settings.
    from b1_data import EXPERIMENT

    out = args.root / "outputs" / EXPERIMENT
    with lock(out, args.mode) as busy:
        if args.mode == "status":
            head = git("rev-parse", "HEAD")
            print("HEAD", head, "worker_active", busy, "output", out)
            if args.sha != head:
                parser.error("Expected full SHA != HEAD")
            for name in ("gate", "launch", "progress", "completed", "val", "test", "speed"):
                path = out / f"{name}.json"
                if path.exists():
                    record = load(path)
                    print(name, record.get("status", record.get("epochs", record.get("file", "present"))))
            return
        cache = args.root / "cache" / EXPERIMENT
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.update(YOLO_CONFIG_DIR=str(cache), MPLCONFIGDIR=str(cache / "mpl"))
        info = runtime(args)
        from b1_data import read_only
        from init_lif_down import write_json

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        folder = out / (args.mode + "-" + stamp)
        folder.mkdir(parents=True, exist_ok=False)
        print("Evidence:", folder)
        write_json(folder / "runtime.json", info)
        try:
            with read_only():
                dispatch(args, info, out, folder)
        except BaseException as exc:
            write_json(folder / "failure.json", dict(error=repr(exc)))
            if args.mode == "preflight":
                from c19_lif_v1_diagnostic import atomic_json

                atomic_json(out / "gate.json", dict(status="FAILED", folder=folder.name))
            raise
        print(args.mode, "PASSED", folder)


if __name__ == "__main__":
    main()
