"""Foreground B5 worker supervision. Only the real preflight exit and a complete log can promote a gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION = "lcbr_b5_convnextv2_atto_0p8x_v1"
EXPERIMENT = SESSION + "_e200_b16_seed42"
ASYNC = {"train", "resume"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{time.time_ns()}")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def lock_path(root):
    return root / "locks" / (EXPERIMENT + ".lock")


@contextmanager
def exclusive(root, handoff=False):
    path = lock_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":  # Windows fixtures only
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | (0 if handoff else fcntl.LOCK_NB))
        except OSError as exc:
            raise RuntimeError(f"Another B5 operation holds {path}") from exc
        yield lock.fileno()


def verify_inherited_lock(root):
    """The worker shares the supervisor's locked open file description, even if the supervisor dies."""
    import fcntl
    fd = int(os.environ.get("B5_LOCK_FD", "-1"))
    if fd < 3 or not os.path.samestat(os.fstat(fd), lock_path(root).stat()):
        raise RuntimeError("Use bash tools/autodl_lcbr_b5.sh for all server actions")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(fd, False)


def process_start(pid):
    if not pid:
        return None
    if os.name == "nt":
        return "fixture" if pid == os.getpid() else None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None  # Linux starttime, field 22
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(state):
    return bool(state.get("process_start") and process_start(state.get("pid")) == state["process_start"])


def archive_first(root, sha):
    """Only called under the B5 lock, after checking for a live session and process."""
    meta = root / "outputs" / EXPERIMENT
    run = root / "runs" / EXPERIMENT
    state = read(meta / "state.json")
    if state.get("commit") != sha or state.get("action") != "train" or state.get("status") not in (
            "failed", "interrupted", "running"):
        raise RuntimeError("Expected an interrupted initial B5 training attempt")
    if read(meta / "launch.json").get("args", {}).get("name") != EXPERIMENT:
        raise RuntimeError("Missing B5 launch identity")
    if any(meta.glob("*checkpoint.json*")) or any(run.rglob("*.pt*")) or any((run / "weights").glob("*")):
        raise RuntimeError("Checkpoint or partial weights found. Preserve the run and inspect before resuming.")
    csv = run / "results.csv"
    if csv.exists():
        rows = csv.read_text(encoding="utf-8").strip().splitlines()
        if rows and (len(rows) > 1 or not rows[0].startswith("epoch,")):
            raise RuntimeError("Found an epoch or partial CSV record. Refusing archive.")
    target = root / "archives" / EXPERIMENT / str(time.time_ns())
    sources = [root / category / EXPERIMENT for category in ("runs", "logs", "outputs", "cache")]
    hashes = {}
    for source in [target, *sources]:
        if source.resolve() != source:
            raise RuntimeError(f"Linked archive path: {source}")
        for path in source.rglob("*"):
            if path.is_symlink():
                raise RuntimeError(f"Linked archive member: {path}")
            if path.is_file():
                hashes[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    target.mkdir(parents=True)
    save(target / "manifest.json", dict(commit=sha, sha256=hashes))
    for source in sources:
        if source.exists():
            dest = target / source.relative_to(root)
            dest.parent.mkdir()
            source.rename(dest)
    print(f"Archived B5 attempt at {target}. Run a new preflight before train.")
    return target


def worker_env():
    """Drop stale tmux server variables and unrelated credentials, including other experiments' paths."""
    keys = ("HOME", "PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_HOME",
            "TMPDIR", "CONDA_PREFIX", "CUDA_DEVICE_ORDER",
            "B5_ROOT", "B5_SHA", "B5_PYTHON", "B5_DEVICE", "B5_DATA", "B5_DEPS", "PYTHONPATH", "PYTHONUNBUFFERED",
            "PYTHONDONTWRITEBYTECODE", "YOLO_VERBOSE", "YOLO_OFFLINE", "YOLO_AUTOINSTALL", "NO_ALBUMENTATIONS_UPDATE")
    return {k: os.environ[k] for k in keys if k in os.environ}


class Controller:
    def __init__(self, root, sha):
        self.root, self.sha = root.resolve(), sha
        self.run = self.root / "runs" / EXPERIMENT
        self.meta = self.root / "outputs" / EXPERIMENT
        self.logs = self.root / "logs" / EXPERIMENT
        self.state = self.meta / "state.json"
        self.gate = self.meta / "gate.json"
        self.tmux = ["tmux"]
        self.entry = [sys.executable, "-B", "-u", str(Path(__file__).resolve())]

    def session_active(self):
        return subprocess.run([*self.tmux, "has-session", "-t", "=" + SESSION],
                              stderr=subprocess.DEVNULL).returncode == 0

    def status(self):
        state = read(self.state)
        pid_active = alive(state)
        session_active = self.session_active()
        if state.get("status") in {"submitted", "running"} and not (pid_active or session_active):
            state["status"] = "interrupted"
        gate = read(self.gate)
        state.update(pid_active=pid_active, session=SESSION, session_active=session_active, run=str(self.run),
                     preflight=gate.get("status"), preflight_exit_code=gate.get("exit_code"),
                     epochs_completed=read(self.meta / "checkpoint.json").get("epochs_completed", 0))
        if state.get("log") and Path(state["log"]).is_file():
            with open(state["log"], "rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 8192))
                state["recent"] = stream.read().decode("utf-8", "replace").replace("\033[K", "").splitlines()[-4:]
        return state

    def dispatch(self, action, state):
        args = [*self.tmux, "new-session", "-d", "-s", SESSION, "-c", str(ROOT), "-x", "170", "-y", "42",
                "/usr/bin/env", "-i", "TERM=screen-256color", *(f"{k}={v}" for k, v in worker_env().items()),
                *self.entry, action, "--handoff", str(state["started_ns"])]
        subprocess.run(args, check=True)
        print(f"Submitted {action} to {SESSION}. Check status for the worker PID, evidence checks and first batch.")

    def worker_command(self, action):
        return [sys.executable, "-B", "-u", str(ROOT / "tools/lcbr_b5.py"), action, "--root", str(self.root),
                "--sha", self.sha, "--device", os.environ["B5_DEVICE"], "--data", os.environ["B5_DATA"],
                *(["--frozen"] if action == "test" else [])]

    def supervise(self, state, fd):
        """Like python -u ... 2>&1 | tee, with the real child PID and separate log/worker exit codes."""
        action = state["action"]
        state.update(status="running", pid=os.getpid(), process_start=process_start(os.getpid()), log_exit_code=0)
        save(self.state, state)
        worker, received = None, []
        env = worker_env()
        cache = self.root / "cache" / EXPERIMENT
        env.update(B5_LOCK_FD=str(fd), PYTHONIOENCODING="utf-8", TERM=os.environ.get("TERM", "screen-256color"),
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="42",
                   CUDA_VISIBLE_DEVICES=env["B5_DEVICE"], YOLO_CONFIG_DIR=str(cache / "ultralytics"),
                   MPLCONFIGDIR=str(cache / "matplotlib"))
        heading = (f"{EXPERIMENT}  SHA={self.sha}  device={env.get('B5_DEVICE')}\n"
                   f"log={state['log']}\n{action}: verifying environment, data and experiment evidence\n")

        def forward(signum, _frame):
            received.append(signum)
            if worker and worker.poll() is None:
                worker.send_signal(signum)

        signals = [signal.SIGINT, signal.SIGTERM]
        if os.name == "posix":
            signals.append(signal.SIGHUP)
        original = {s: signal.signal(s, forward) for s in signals}
        try:
            for key in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
                Path(env[key]).mkdir(parents=True, exist_ok=True)
            self.logs.mkdir(parents=True, exist_ok=True)
            with open(state["log"], "xb") as log:
                def tee(data):
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                    log.write(data)
                    log.flush()

                tee(heading.encode())
                worker = subprocess.Popen(self.worker_command(action), cwd=ROOT, env=env,
                                          pass_fds=(fd,) if os.name == "posix" else (),
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                state.update(pid=worker.pid, process_start=process_start(worker.pid))
                save(self.state, state)
                if received:
                    worker.send_signal(received[-1])
                with worker.stdout:
                    while chunk := worker.stdout.read1(65536):
                        tee(chunk)  # Preserve native \r and ANSI sequences, including stderr and tracebacks.
                worker.wait()
                os.fsync(log.fileno())
        except BaseException as exc:
            state.update(error=repr(exc), log_exit_code=74 if isinstance(exc, OSError) else 1)
            traceback.print_exc()
            if worker and worker.poll() is None:
                worker.terminate()
                worker.wait()
        finally:
            for s, handler in original.items():
                signal.signal(s, handler)
        rc = worker.returncode if worker else None
        state["worker_exit_code"] = rc
        if os.name == "nt" and rc in (3221225786, -1073741510):
            return 130
        if received or rc in (-2, -15, -1, 130, 143):
            return 128 + received[0] if received else (128 - rc if rc < 0 else rc)
        return state["log_exit_code"] or (128 - rc if rc < 0 else rc)

    def execute(self, action, handoff=None):
        action = "train" if action == "start" else action
        with exclusive(self.root, handoff is not None) as fd:
            prior = read(self.state)
            if handoff is not None:
                if (action not in ASYNC or prior.get("status") != "submitted" or prior.get("action") != action
                        or prior.get("started_ns") != handoff or prior.get("commit") != self.sha):
                    raise RuntimeError("Stale tmux handoff")
            elif self.session_active() or (prior.get("status") == "running" and alive(prior)):
                raise RuntimeError(f"Active B5 session or process: {SESSION}")
            if action == "preflight":
                if self.run.exists() or (self.meta / "launch.json").exists():
                    raise RuntimeError("Preserve existing B5 training evidence. Inspect status before recovery.")
                save(self.gate, {"status": "checking"})
            if len(self.sha) != 40 or subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != self.sha:
                if action == "preflight":
                    save(self.gate, {"status": "failed", "exit_code": 1, "error": "B5_SHA mismatch"})
                raise RuntimeError("Set B5_SHA to the complete B5 HEAD")
            if action == "archive-first":
                archive_first(self.root, self.sha)
                return 0
            if action in {"val", "test", "complexity", "speed", "pack"}:
                if read(self.meta / "checkpoint.json").get("status") != "completed":
                    raise RuntimeError("Training must finish before postprocessing")
            now = time.time_ns()
            state = prior if handoff else dict(action=action, status="submitted", started_ns=now, commit=self.sha,
                                               log=str(self.logs / f"{action}_{now}.log"), pid=None, exit_code=None)
            if action in ASYNC and not handoff:
                gate = read(self.gate)
                if (gate.get("status") != "passed" or gate.get("commit") != self.sha
                        or type(gate.get("exit_code")) is not int or gate["exit_code"] != 0):
                    raise RuntimeError("Run a successful B5 preflight first")
                if action == "train" and (self.run.exists() or (self.meta / "launch.json").exists()):
                    raise RuntimeError("B5 already launched. Inspect status and use resume only with a valid checkpoint.")
                if action == "resume" and (read(self.meta / "checkpoint.json").get("status") != "in_progress"
                                           or not (self.run / "weights/last.pt").is_file()):
                    raise RuntimeError("Missing or completed checkpoint. Preserve all files and inspect status.")
                save(self.state, state)
                try:
                    self.dispatch(action, state)
                except BaseException as exc:
                    save(self.state, dict(state, status="failed", error=repr(exc), exit_code=1))
                    raise
                return 0
            code = self.supervise(state, fd)
            if action == "preflight":
                gate = read(self.gate)
                if gate.get("status") != "ready" or gate.get("commit") != self.sha:
                    code = code or 1
                save(self.gate, dict(gate, status="failed" if code else "passed", exit_code=code))
            outcome = "interrupted" if code in (129, 130, 143) else "failed" if code else "completed"
            save(self.state, dict(state, status=outcome, exit_code=code, ended_ns=time.time_ns()))
            print(f"{action} {outcome}, exit={code}, log={state['log']}")
            return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="status",
                        choices="status preflight train start resume val complexity speed pack test archive-first".split())
    parser.add_argument("--handoff", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.frozen != (args.action == "test") or args.confirm != (args.action == "archive-first"):
        parser.error("Only test --frozen or archive-first --confirm accepts an extra flag")
    ctl = Controller(Path(os.environ["B5_ROOT"]), os.environ.get("B5_SHA", ""))
    if args.action == "status":
        print(json.dumps(ctl.status(), indent=2, ensure_ascii=False))
        return 0
    return ctl.execute(args.action, args.handoff)


if __name__ == "__main__":
    raise SystemExit(main())
