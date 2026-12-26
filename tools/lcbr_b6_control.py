"""Lightweight B6 supervisor. One parent owns the lock through worker exit and log flush."""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

SESSION = "lcbr_b6_efficientformerv2_s0_0p75x_v1"
EXPERIMENT = SESSION + "_e200_b16_seed42"
HERE = Path(__file__).resolve()
REPO = HERE.parents[1]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False, encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def active(pid):
    if not pid or sys.platform != "linux":
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[-1][0] != "Z"
    except FileNotFoundError:
        return False


@contextmanager
def exclusive(path, wait=False):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f"Another B6 action holds {path}") from exc
        yield lock.fileno()


def archive_first(root):
    """Caller holds the ID lock and has ruled out a live worker/session. No automatic restart."""
    run, meta, logs = (root / name / EXPERIMENT for name in ("runs", "outputs", "logs"))
    require(all(p.resolve() == p for p in (run, meta, logs)), "Refuse linked run directories")
    plan = read(meta / "launch.json")
    require(plan.get("args", {}).get("save_dir") == str(run), "Missing matching launch evidence")
    require(not (meta / "checkpoint.json").exists(), "Checkpoint exists; inspect resume")
    require(not any(p.is_file() and ("weights" in p.parts or ".pt" in p.name.lower())
                    for p in run.rglob("*")), "Possible complete or partial weight file; preserve it")
    if (run / "results.csv").exists():
        with (run / "results.csv").open(encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        require(not rows or len(rows) == 1 and rows[0] and rows[0][0].strip() == "epoch",
                "CSV contains complete or partial results; manual inspection required")
    destination = root / "archive" / EXPERIMENT / str(time.time_ns())
    require(destination.resolve() == destination, "Refuse linked archive destination")
    destination.mkdir(parents=True)
    for path in (run, logs, meta):
        if path.exists():
            path.rename(destination / path.parent.name)
    write(destination / "archive.json", {"id": EXPERIMENT, "reason": "explicit first epoch restart"})
    print(f"Preserved {destination}. A new preflight is required.")
    return destination


def forward(cmd, log, state, state_path, fd=None):
    """Like tee, but pass bytes unchanged, own the child PID, and track both errors explicitly."""
    code = 1
    child = None
    state.update(supervisor=os.getpid(), started_ns=time.time_ns(), status="starting", log=str(log))
    write(state_path, state)
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("xb") as stream:
            def emit(block):
                stream.write(block)
                stream.flush()
                sys.stdout.buffer.write(block)
                sys.stdout.buffer.flush()

            emit((f"{EXPERIMENT} {state['action']} SHA={state['commit']} device={state['device']}\n"
                  f"Log {log}\nB6 EfficientFormerV2-S0 x0.75 [24,40,72,136] checking launch\n").encode())
            kwargs = dict(pass_fds=(fd,)) if fd is not None else {}
            child = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)
            state.update(pid=child.pid, status="running")
            write(state_path, state)
            interrupted = False
            with child.stdout:
                try:
                    while chunk := child.stdout.read1(65536):
                        emit(chunk)
                except KeyboardInterrupt:
                    # Keep draining stderr so an interrupted Trainer can still report its traceback.
                    interrupted = True
                    if child.poll() is None:
                        child.send_signal(signal.SIGINT)
                    while chunk := child.stdout.read1(65536):
                        emit(chunk)
            result = child.wait()
            state["worker_exit"] = result
            os.fsync(stream.fileno())
        state["log_exit"] = 0
        code = 130 if interrupted else result if result >= 0 else 128 - result
    except BaseException as exc:
        state.update(error=repr(exc), log_exit=None if isinstance(exc, KeyboardInterrupt) else 1)
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        traceback.print_exc()
        if child and child.poll() is None:
            child.send_signal(signal.SIGINT if code == 130 else signal.SIGTERM)
            child.wait()
    state.update(ended_ns=time.time_ns(), exit_code=code,
                 status="completed" if code == 0 else "interrupted" if code in (129, 130, 143) else "failed")
    write(state_path, state)
    write(state_path.parent / log.stem / "exit_code.json", state)
    return code


def session_alive(tmux):
    return subprocess.run([*tmux, "has-session", "-t", "=" + SESSION], stderr=subprocess.DEVNULL).returncode == 0


def dispatch(tmux, root, state, test=False):
    """Pass argv and a clean environment, even when a tmux daemon predates this checkout."""
    allowed = ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
               "PYTHONPATH", "PYTHONUTF8", "PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE", "NO_ALBUMENTATIONS_UPDATE",
               "YOLO_OFFLINE", "YOLO_AUTOINSTALL", "YOLO_VERBOSE", "MPLCONFIGDIR", "YOLO_CONFIG_DIR",
               "B6_DEVICE", "B6_SHA", "B6_PYTHON", "B6_DATA", "B6_DEPS")
    env = [f"{k}={os.environ[k]}" for k in allowed if k in os.environ]
    command = [sys.executable, "-B", "-u", str(HERE), state["action"], "--worker", state["ticket"]]
    if test:
        command.append("--fixture")
    subprocess.run([*tmux, "new-session", "-d", "-x", "180", "-y", "42", "-s", SESSION, "-c", str(REPO),
                    "env", "-i", *env, f"B6_ROOT={root}", "TERM=screen-256color", *command], check=True)


def demo_worker(action):
    """Same repository progress object as Trainer, with synthetic metrics and no model or data."""
    script = """
import sys
import time
from ultralytics.utils import TQDM
with TQDM(total=30, desc='batch-fixture', mininterval=0.05) as bar:
    for _ in range(30):
        time.sleep(0.1)
        bar.update(1)
print('Val P R mAP50 mAP50-95')
print('stderr-marker', file=sys.stderr)
time.sleep(1)
sys.exit(int(sys.argv[1]))
"""
    return [sys.executable, "-B", "-u", "-c", script, "7" if action == "resume" else "0"]


def terminal_check():
    """Use isolated sockets, roots, fake batches and a real read-only PTY client."""
    import pty
    import fcntl
    import struct
    import termios
    outcomes = []
    with tempfile.TemporaryDirectory(prefix="b6_terminal_") as tmp:
        root = Path(tmp)
        for action, expected in (("train", 0), ("resume", 7)):
            tmux = ["tmux", "-L", f"b6check_{time.time_ns()}", "-f", "/dev/null"]
            state = dict(action=action, status="submitted", ticket=str(time.time_ns()), device="fixture", commit="test")
            path = root / "outputs" / EXPERIMENT / "state.json"
            write(path, state)
            dispatch(tmux, root, state, test=True)
            # A cold torch import can take several seconds. Attach once progress actually begins.
            for _ in range(600):
                current = read(path)
                if current.get("exit_code") is not None:
                    raise RuntimeError(f"tmux test worker ended before attach: {current}")
                if current.get("log") and Path(current["log"]).exists() and b"batch-" in Path(current["log"]).read_bytes():
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("No B6 terminal progress after 60s")
            master, slave = pty.openpty()
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 42, 180, 0, 0))
            try:
                for i in range(2):
                    client = subprocess.Popen([*tmux, "attach", "-r", "-t", SESSION], stdin=slave, stdout=slave,
                                              stderr=slave, env=dict(os.environ, TERM="xterm-256color", TMUX=""))
                    time.sleep(0.65)
                    require(client.poll() is None, "tmux attach failed")
                    pane = subprocess.check_output([*tmux, "capture-pane", "-p", "-t", SESSION])
                    log = Path(read(path)["log"]).read_bytes()
                    require(b"batch-" in pane and b"\r\033[Kbatch-" in log and (i == 0 or pane != first),
                            "No live progress after attach")
                    first = pane
                    subprocess.run([*tmux, "detach-client", "-s", SESSION], check=True)
                    client.wait(timeout=4)
                for _ in range(60):
                    if not session_alive(tmux):
                        break
                    pane = subprocess.check_output([*tmux, "capture-pane", "-p", "-t", SESSION])
                    if b"stderr-marker" in pane and b"Val P R mAP50 mAP50-95" in pane:
                        break
                    time.sleep(0.1)
                require(b"stderr-marker" in pane and b"Val P R mAP50 mAP50-95" in pane, "Missing tmux validation")
                for _ in range(50):
                    if not session_alive(tmux):
                        break
                    time.sleep(0.1)
            finally:
                os.close(master)
                os.close(slave)
            done = read(path)
            log = Path(done["log"]).read_bytes()
            require(done.get("exit_code") == expected and done.get("worker_exit") == expected
                    and done.get("log_exit") == 0 and log.count(b"\r\033[Kbatch-") == 30 and b"30/30" in log
                    and b"Val P R mAP50 mAP50-95" in log and b"stderr-marker" in log,
                    f"Terminal/log/exit mismatch: {done}")
            outcomes.append(dict(action=action, exit_code=expected, captured_panes=3, refreshes=30))
    return outcomes


def status(root, tmux):
    meta = root / "outputs" / EXPERIMENT
    state = read(meta / "state.json")
    alive = active(state.get("pid")) and state.get("status") == "running"
    session = session_alive(tmux)
    if state.get("status") in ("running", "starting", "submitted") and not (alive or session or active(state.get("supervisor"))):
        state["status"] = "interrupted (no exit record)"
    print(json.dumps(dict(state=state, worker_alive=alive, session=SESSION, session_alive=session,
                          gate=read(meta / "gate.json").get("status"), run=str(root / "runs" / EXPERIMENT),
                          epochs=read(meta / "checkpoint.json").get("epochs_completed", 0)), indent=2))
    if state.get("log") and Path(state["log"]).is_file():
        with open(state["log"], "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 4096))
            print("\n".join(f.read().decode(errors="replace").splitlines()[-5:]))


def interrupt(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = ("train", "start", "resume", "status", "archive-first", "preflight", "terminal-check",
               "val", "test", "speed", "pack", "complexity")
    parser.add_argument("action", choices=actions, nargs="?", default="status")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--fixture", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    action = "train" if args.action == "start" else args.action
    require(args.confirm == (action == "archive-first") and args.frozen == (action == "test"),
            "Only archive-first --confirm and test --frozen take flags")
    root = Path(os.environ["B6_ROOT"]).resolve()
    tmux = ["tmux"]
    if action == "status":
        return status(root, tmux)
    if action == "terminal-check":
        print(terminal_check())
        return
    run, meta, logs = (root / name / EXPERIMENT for name in ("runs", "outputs", "logs"))
    gate, path = meta / "gate.json", meta / "state.json"
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    with exclusive(root / "locks" / f"{EXPERIMENT}.lock", wait=bool(args.worker)) as fd:
        old = read(path)
        if args.worker:
            require(action in ("train", "resume") and old.get("action") == action and old.get("status") == "submitted"
                    and old["ticket"] == args.worker, "Invalid tmux worker ticket")
            if args.fixture:
                require(old["commit"] == "test" and root.name.startswith("b6_terminal_"), "Not an isolated fixture")
                return forward(demo_worker(action), logs / f"{action}_fixture.log", old, path, fd)
        else:
            require(not session_alive(tmux), f"Existing tmux session {SESSION}")
            require(old.get("status") not in ("starting", "running") or
                    not (active(old.get("pid")) or active(old.get("supervisor"))), "B6 process active")
        if action == "preflight":
            require(not run.exists() and not (meta / "launch.json").exists(), "Preserve existing launch evidence")
            write(gate, {"status": "checking"})
        sha, device = os.environ.get("B6_SHA"), os.environ["B6_DEVICE"]
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        require(sha == actual and len(sha) == 40 and device.isdigit(), "Set the full B6_SHA and one B6_DEVICE")
        if action == "archive-first":
            require(read(meta / "launch.json").get("environment", {}).get("commit") == sha,
                    "Only archive the original B6 launch from this commit")
            archive_first(root)
            return
        state = old if args.worker else dict(action=action, commit=sha, device=device, ticket=str(time.time_ns()))
        if action in ("train", "resume") and not args.worker:
            evidence = read(gate)
            require(evidence.get("status") == "passed" and evidence.get("exit_code") == 0, "Run preflight first")
            if action == "train":
                require(not run.exists() and not (meta / "launch.json").exists(), "Launch already exists")
            else:
                require(read(meta / "checkpoint.json").get("status") == "in_progress"
                        and (run / "weights/last.pt").is_file(), "No resumable checkpoint")
            state.update(status="submitted", submitted_ns=time.time_ns())
            write(path, state)
            try:
                dispatch(tmux, root, state)
            except BaseException:
                write(path, dict(state, status="failed", exit_code=1))
                raise
            print(f"Submitted {action} to {SESSION}. Check status for actual worker and first batch.")
            return
        log = logs / f"{action}_{state['ticket']}.log"
        cmd = [sys.executable, "-B", "-u", str(HERE.with_name("lcbr_b6.py")), action, "--root", str(root),
               "--data", os.environ["B6_DATA"], "--device", device, "--sha", sha, "--lock-fd", str(fd)]
        if args.frozen:
            cmd.append("--frozen")
        if action == "preflight":
            try:
                write(path, dict(state, status="starting", supervisor=os.getpid(), step="terminal-check"))
                print("Checking live tmux display, reattachment, log and exit status...")
                write(meta / "terminal.json", terminal_check())
                code = forward(cmd, log, state, path, fd)
                evidence = read(gate)
                require(code == 0 and evidence.get("status") == "ready", "Preflight did not complete")
                write(gate, dict(evidence, status="passed", exit_code=0))
            except BaseException as exc:
                code = state.get("exit_code") or (130 if isinstance(exc, KeyboardInterrupt) else 1)
                write(gate, {"status": "failed", "exit_code": code})
                write(path, dict(state, status="interrupted" if code == 130 else "failed",
                                 exit_code=code, error=repr(exc)))
                raise
            print("B6 preflight passed. No training started.")
            return
        code = forward(cmd, log, state, path, fd)
        if code and action == "train" and not run.exists() and not (meta / "launch.json").exists():
            write(gate, dict(read(gate), status="failed", launch_exit=code))
        return code


if __name__ == "__main__":
    sys.exit(main())
