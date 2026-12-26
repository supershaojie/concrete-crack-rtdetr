#!/usr/bin/env bash
# Invoked via "bash tools/autodl_lcbr_b4.sh tmux-selftest". Never address the shared tmux server.
set -Eeuo pipefail
command -v tmux >/dev/null
command -v flock >/dev/null
"$B4_PYTHON" -u - <<'PY'
import fcntl
import json
import os
import pty
import struct
import subprocess
import tempfile
import termios
import time
from pathlib import Path

root = Path(tempfile.mkdtemp(prefix="lcbr_b4_tmux_", dir="/tmp"))
(root / ".fixture").touch()
print("Private tmux test evidence:", root)
session = os.environ["B4_SESSION"]
state_file = root / "outputs" / os.environ["B4_ID"] / "state.json"
env = dict(os.environ, B4_ROOT=str(root), B4_WORKER="", TERM="xterm-256color")
env.pop("TMUX", None)
env.pop("TMUX_PANE", None)
tm = ["tmux", "-S", str(root / "socket")]
launch = ["bash", "tools/autodl_lcbr_b4.sh"]


def check(ok, why):
    if not ok:
        raise RuntimeError(f"{why}. Inspect {root}")


def wait_for(condition, why):
    for _ in range(240):
        if condition():
            return
        time.sleep(0.05)
    check(False, why)


def query(*args):
    return subprocess.run([*tm, *args], env=env, capture_output=True, text=True, timeout=5).stdout


def attach_then_detach():
    pid, fd = pty.fork()
    if pid == 0:
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 42, 180, 0, 0))
        os.execvpe("tmux", [*tm, "attach", "-r", "-t", session], env)
    try:
        wait_for(lambda: session in query("list-clients", "-F", "#{client_session}"), "Read-only attach failed")
        query("detach-client", "-s", session)
        wait_for(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid, "Read-only detach failed")
    finally:
        os.close(fd)


def state():
    return json.loads(state_file.read_text())


def pane():
    return query("capture-pane", "-p", "-t", session)


for case, expected, code in (("probe-ok", "completed", 0), ("probe-fail", "failed", 1),
                             ("probe-interrupt", "interrupted", 130)):
    subprocess.run([*launch, case], check=True, env=env, timeout=10)
    wait_for(lambda: state()["status"] == "running" and "B4_PROGRESS" in pane(), "No live main pane")
    log = Path(state()["log"])
    if case == "probe-ok":
        before = pane()
        print(before.strip())
        duplicate = subprocess.run([*launch, case], env=env, timeout=5)
        check(duplicate.returncode != 0, "Duplicate dispatch accepted")
        attach_then_detach()
        time.sleep(0.3)
        attach_then_detach()
        after = pane()
        check(after != before and "B4_PROGRESS" in after, "Pane stopped updating")
        print(after.strip())
        check(log.read_bytes().count(b"\rB4_PROGRESS") >= 2, "No live carriage returns")
    wait_for(lambda: "B4_VAL" in pane() and "B4_STDERR" in pane(), "Missing validation/stderr in tmux")
    wait_for(lambda: state()["status"] == expected, f"Expected {expected}, got {state()}")
    wait_for(lambda: not query("list-sessions"), "Test worker did not exit")
    check(state()["worker_exit"] == state()["exit_code"] == code and state()["tee_exit"] == 0, "Wrong exit status")
    blob = log.read_bytes()
    check(blob.count(b"\rB4_PROGRESS") == 20 and b"B4_VAL" in blob and b"B4_STDERR" in blob, "Incomplete log")
    check(not code or b"Traceback" in blob, "No traceback")
    print(case, state())
print("B4 tmux self-test passed")
PY
