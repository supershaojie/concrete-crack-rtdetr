"""Isolated B5 supervisor checks. --tmux also exercises both training actions in a private Linux tmux server."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

from lcbr_b5_ops import Controller, EXPERIMENT, ROOT, SESSION, exclusive, read, save, verify_inherited_lock

HERE = Path(__file__).resolve()


def wait_for(probe, seconds=12):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = probe()
        if value:
            return value
        time.sleep(0.05)
    raise TimeoutError(str(probe))


def rejected(f, *args):
    try:
        f(*args)
    except RuntimeError:
        return
    raise AssertionError(f"Unexpected acceptance: {args}")


def fake_worker(root, action, mode):
    if os.name == "posix":
        verify_inherited_lock(root)
    assert Path.cwd() == ROOT
    for key in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
        directory = Path(os.environ[key])
        assert directory.is_dir() and directory.parent == root / "cache" / EXPERIMENT
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["B5_DEVICE"]
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and os.environ["PYTHONHASHSEED"] == "42"
    meta = root / "outputs" / EXPERIMENT
    if action == "preflight":
        assert read(meta / "gate.json") == {"status": "checking"}
        save(meta / "gate.json", {"status": "ready", "commit": os.environ["B5_SHA"]})
    print("fixture stderr", file=sys.stderr)
    # Exercise the exact bundled progress implementation without importing the training stack.
    spec = importlib.util.spec_from_file_location("b5_progress", ROOT / "ultralytics-main/ultralytics/utils/tqdm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with module.TQDM(total=3, disable=False, mininterval=3600) as bar:
        bar.mininterval = 0
        for n in (1, 2, 3):
            bar.desc = f"BATCH={n}/3 | 1/200 | giou cls l1"
            bar.update()
            if mode == "live":
                wait_for((root / f"step-{n}").exists)
    print("Validation P R mAP50 mAP50-95", flush=True)
    if mode == "live":
        wait_for((root / "finish").exists)
    if mode == "interrupted":
        raise KeyboardInterrupt
    if mode == "failed":
        try:
            raise RuntimeError("simulated worker failure")
        except RuntimeError:
            traceback.print_exc()
            return 23
    return 0


class Fixture(Controller):
    def __init__(self, root, sha, live=False):
        assert root.name.startswith("lcbr_b5_ops_") and (root / "fixture").is_file()
        super().__init__(root, sha)
        self.live = live
        self.tmux = ["tmux", "-S", str(root / "tmux.sock"), "-f", "/dev/null"]
        self.entry = [sys.executable, "-B", "-u", str(HERE), "--handoff-session", str(root), sha]
        self.active = False
        self.mode = "ok"

    def worker_command(self, action):
        mode = ("failed" if action == "resume" else "live") if self.live and action in {"train", "resume"} else self.mode
        return [sys.executable, "-B", "-u", str(HERE), "--fake", str(self.root), action, mode]

    def session_active(self):
        return super().session_active() if self.live else self.active

    def dispatch(self, action, state):
        if self.live:
            super().dispatch(action, state)
        else:
            self.active = True  # Parent and tmux worker run sequentially for the portable fixture.
            self.ticket = state["started_ns"]


def portable(ctl):
    with exclusive(ctl.root):
        rejected(ctl.execute, "start")
        assert not ctl.status()["pid_active"]
    rejected(ctl.execute, "train")
    save(ctl.gate, {"status": "passed", "exit_code": 0, "commit": "0" * 40})
    rejected(ctl.execute, "start")
    save(ctl.gate, {"status": "passed", "exit_code": 1, "commit": ctl.sha})
    rejected(ctl.execute, "start")
    assert ctl.execute("preflight") == 0
    ctl.mode = "failed"
    assert ctl.execute("preflight") == 23 and read(ctl.gate)["status"] == "failed"
    rejected(ctl.execute, "train")
    ctl.mode = "ok"
    with patch("lcbr_b5_ops.os.fsync", side_effect=OSError("simulated log flush failure")):
        assert ctl.execute("preflight") == 74 and read(ctl.gate)["status"] == "failed"
    assert ctl.execute("preflight") == 0
    assert read(ctl.gate) == {"status": "passed", "exit_code": 0, "commit": ctl.sha}
    rejected(ctl.execute, "resume")
    for mode, code, status in (("ok", 0, "completed"), ("failed", 23, "failed"), ("interrupted", 130, "interrupted")):
        ctl.mode = mode
        assert ctl.execute("start") == 0 and ctl.status()["status"] == "submitted"
        rejected(ctl.execute, "train")
        rejected(ctl.execute, "train", ctl.ticket + 1)
        assert ctl.execute("train", ctl.ticket) == code
        ctl.active = False
        state = ctl.status()
        assert state["status"] == status and state["exit_code"] == code and not state["pid_active"]
        raw = Path(state["log"]).read_bytes()
        assert raw.count(b"\r\033[K") == 3 and b"fixture stderr" in raw and b"Validation" in raw
        assert (mode == "ok") == (b"Traceback" not in raw)
    ctl.run.mkdir(parents=True)
    save(ctl.meta / "launch.json", {"args": {"name": EXPERIMENT}})
    rejected(ctl.execute, "train")
    rejected(ctl.execute, "preflight")
    rejected(ctl.execute, "pack")
    ctl.active = True
    rejected(ctl.execute, "archive-first")
    ctl.active = False
    csv = ctl.run / "results.csv"
    csv.write_text("epoch,time\n1,10\n")
    rejected(ctl.execute, "archive-first")
    csv.write_text("epoch,time\n")
    weight = ctl.run / "weights/last.pt.partial"
    weight.parent.mkdir()
    weight.write_bytes(b"truncated")
    rejected(ctl.execute, "archive-first")
    weight.unlink()
    assert ctl.execute("archive-first") == 0
    rejected(ctl.execute, "start")
    receipt, = (ctl.root / "archives" / EXPERIMENT).glob("*/manifest.json")
    for name, digest in read(receipt)["sha256"].items():
        assert hashlib.sha256((receipt.parent / name).read_bytes()).hexdigest() == digest
    assert not ctl.gate.exists() and not ctl.run.exists()


def attach_readonly(ctl):
    """Attach and detach a real read-only client on the private socket, leaving the pane intact."""
    import pty
    pid, master = pty.fork()
    if not pid:
        os.environ["TERM"] = "xterm-256color"
        os.environ.pop("TMUX", None)
        os.execvp("tmux", [*ctl.tmux, "attach", "-r", "-t", SESSION])
    try:
        wait_for(lambda: subprocess.check_output([*ctl.tmux, "list-clients", "-F", "#{client_tty}"]).strip())
        subprocess.run([*ctl.tmux, "detach-client", "-s", SESSION], check=True)
    finally:
        os.close(master)
        os.waitpid(pid, 0)


def live_tmux(ctl):
    assert ctl.execute("preflight") == 0
    assert ctl.execute("start") == 0
    wait_for(lambda: ctl.status().get("pid_active"))
    rejected(ctl.execute, "train")
    raw = Path(ctl.status()["log"])
    for index, token in enumerate(("BATCH=1", "BATCH=2", "BATCH=3", "Validation P R mAP50 mAP50-95"), start=1):
        if index in (1, 3):
            attach_readonly(ctl)
        pane = lambda: subprocess.check_output([*ctl.tmux, "capture-pane", "-p", "-t", SESSION], text=True)
        wait_for(lambda: token in pane() and token.encode() in raw.read_bytes())
        assert "fixture stderr" in pane() and b"fixture stderr" in raw.read_bytes()
        assert ctl.status()["pid_active"] and ctl.status()["status"] == "running"
        print(f"Live pane and raw log matched {token}")
        (ctl.root / (f"step-{index}" if index < 4 else "finish")).touch()
    wait_for(lambda: not ctl.session_active())
    assert ctl.status()["exit_code"] == 0 and raw.read_bytes().count(b"\r\033[K") == 3
    save(ctl.meta / "checkpoint.json", {"status": "in_progress"})
    (ctl.run / "weights").mkdir(parents=True)
    (ctl.run / "weights/last.pt").write_bytes(b"fixture only")
    assert ctl.execute("resume") == 0
    wait_for(lambda: not ctl.session_active())
    state = ctl.status()
    assert state["status"] == "failed" and state["exit_code"] == state["worker_exit_code"] == 23
    assert b"Traceback" in Path(state["log"]).read_bytes()


def main(args):
    if args and args[0] == "--fake":
        return fake_worker(Path(args[1]), args[2], args[3])
    if args and args[0] == "--handoff-session":
        return Fixture(Path(args[1]), args[2], True).execute(args[3], int(args[5]))
    if args not in ([], ["--tmux"]):
        raise SystemExit("Expected --tmux or no arguments")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    print("Intentional fixture failures follow (worker 23, log 74, interrupt 130). Expect PASSED at the end.")
    for test in ([portable, live_tmux] if args else [portable]):
        with tempfile.TemporaryDirectory(prefix="lcbr_b5_ops_") as tmp:
            root = Path(tmp).resolve()
            (root / "fixture").touch()
            with patch.dict(os.environ, B5_ROOT=str(root), B5_DEVICE="0", B5_SHA=sha, B5_PYTHON=sys.executable):
                test(Fixture(root, sha, test == live_tmux))
            print(f"{test.__name__} PASSED")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
