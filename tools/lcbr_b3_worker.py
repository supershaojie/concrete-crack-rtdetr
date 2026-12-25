"""B3 shell journal, dispatch safeguards and tmux test. No imports from the training environment."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ID = "lcbr_b3_mobilenetv4_conv_small_1p5x_v1_e200_b16_seed42"
SESSION = "lcbr_b3_mobilenetv4_conv_small_1p5x_v1"
SCRIPT = Path(__file__).resolve().with_name("autodl_lcbr_b3.sh")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def process_start(pid):
    """Disambiguate PID reuse and zombies under Linux."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def alive(state):
    return bool(state.get("ticks") and process_start(state["pid"]) == state["ticks"])


def session():
    result = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"], capture_output=True, text=True)
    if result.returncode:
        reason = result.stderr.lower()
        require(any(x in reason for x in ("no server running", "no such file", "connection refused")),
                "Cannot determine tmux state: " + reason)
    return SESSION in result.stdout.splitlines()


def verify_lock(root):
    import fcntl
    lock = root / "locks" / (ID + ".lock")
    require(os.path.samestat(os.fstat(9), lock.stat()), "Use the B3 launcher with its experiment lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)


def verify_worker(root, action, sha):
    verify_lock(root)
    state = read(root / "outputs" / ID / "state.json")
    require(state["status"] == "running" and state["ticket"] == os.environ["B3_TICKET"]
            and state["commit"] == sha and state["pid"] == os.getpid() and state["action"] == action,
            "Expected locked B3 worker")


def archive_first(root, run, meta, logs):
    """Caller holds the experiment lock. Never rename weights or partial epoch records."""
    require(not session() and not alive(read(meta / "state.json")), "B3 session or worker is active")
    launch = read(meta / "launch.json")
    require(launch.get("args", {}).get("save_dir") == str(run)
            and launch["environment"]["commit"] == os.environ["B3_SHA"], "Expected the original B3 launch")
    require(not (meta / "checkpoint.json").exists(), "Preserve checkpoint metadata")
    folders = [run, meta, logs]
    for p in folders:
        require(not p.is_symlink() and p.resolve().is_relative_to(root), f"Unsafe source {p}")
    require(not any(p.is_symlink() or ".pt" in p.name.lower() or (p.parent == run / "weights" and p.is_file())
                    for p in run.rglob("*")), "Preserve suspicious files or weights")
    csv_file = run / "results.csv"
    if csv_file.exists():
        with csv_file.open(encoding="utf-8") as stream:
            rows = [r for r in csv.reader(stream) if r]
        require(not rows or (len(rows) == 1 and rows[0][0].strip() == "epoch"), "Preserve CSV rows")
    archive = root / "archives" / ID / str(time.time_ns())
    require(archive.resolve().is_relative_to(root), "Unsafe archive path")
    archive.mkdir(parents=True)
    for p in folders:
        if p.is_dir():
            p.rename(archive / p.parent.name)
    print(f"Archived first attempt in {archive}. A new preflight is required.")


def prepare(action, root, run, meta, logs):
    state = read(meta / "state.json")
    require(not alive(state), f"Live B3 PID: {state.get('pid')}")
    launch = meta / "launch.json"
    if action in ("train", "preflight"):
        require(not run.exists() and not launch.exists(), "Preserve existing launch. Check resume or archive-first.")
    gate = meta / "gate.json"
    if action == "preflight":
        write(gate, {"status": "checking"})
    require(not session(), f"Existing tmux session {SESSION}")
    sha = os.environ["B3_SHA"]
    require(len(sha) == 40 and subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == sha,
            "Set B3_SHA to the full reviewed commit and check HEAD")
    if action != "preflight":
        evidence = read(gate)
        require(evidence.get("status") == "passed" and evidence.get("worker_exit") == evidence.get("log_exit") == 0,
                "Require successful preflight and gate.json")
    if action == "resume":
        require(launch.is_file() and read(meta / "checkpoint.json").get("status") == "in_progress"
                and all((run / p).is_file() for p in ("results.csv", "weights/best.pt", "weights/last.pt")),
                "Need intact in-progress checkpoint. No automatic restart. Check status and archive-first.")
    ticket = str(time.time_ns())
    logs.mkdir(exist_ok=True, parents=True)
    (root / "cache" / ID).mkdir(exist_ok=True, parents=True)
    log = logs / f"{action}_{ticket}.log"
    log.touch(exist_ok=False)
    write(meta / "state.json", dict(action=action, ticket=ticket, commit=sha, status="submitted", pid=None,
                                   submitted_ns=int(ticket), log=str(log), exit_code=None))
    print(ticket)


def finish(meta, state, worker, tee):
    code = worker or tee
    outcome = "interrupted" if worker in (129, 130, 143) else ("failed" if code else "completed")
    exits = dict(worker_exit=worker, log_exit=tee, exit_code=code)
    if state["action"] == "preflight":
        gate = read(meta / "gate.json")
        passed = gate.get("status") == "checked" and code == 0
        write(meta / "gate.json", dict(gate, status="passed" if passed else "failed", **exits))
        require(passed or code, "Worker returned success without preflight evidence")
    write(meta / "state.json", dict(state, status=outcome, ended_ns=time.time_ns(), **exits))
    print(f"{state['action']} {outcome}: worker={worker}, tee={tee}, log={state['log']}")


def status(run, meta):
    state = read(meta / "state.json")
    live = alive(state)
    attached = session()
    if (state.get("status") == "running" and not live) or (
            state.get("status") == "submitted" and not attached and time.time_ns() - state["submitted_ns"] > 15e9):
        state["status"] = "interrupted"
    print(json.dumps(dict(state, pid_active=live, session=SESSION, session_active=attached, run=str(run),
                          gate=read(meta / "gate.json").get("status"), checkpoint=read(meta / "checkpoint.json")),
                     indent=2))
    if state.get("log") and Path(state["log"]).is_file():
        with open(state["log"], "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 4096))
            print("\n".join(f.read().decode(errors="replace").splitlines()[-5:]))


def main():
    command, *params = sys.argv[1:]
    if command == "selftest":
        return selftest()
    root = Path(os.environ["B3_ROOT"]).resolve()
    run, meta, logs = (root / d / ID for d in ("runs", "outputs", "logs"))
    if command == "status":
        return status(run, meta)
    verify_lock(root)
    if command == "archive-first":
        return archive_first(root, run, meta, logs)
    if command == "prepare":
        try:
            return prepare(params[0], root, run, meta, logs)
        except Exception:
            if params[0] == "preflight" and not run.exists() and not (meta / "launch.json").exists():
                write(meta / "gate.json", {"status": "failed"})
            raise
    state = read(meta / "state.json")
    require(state["action"] == params[0] and state["ticket"] == os.environ["B3_TICKET"], "Stale worker")
    if command == "begin":
        require(state["status"] == "submitted", "Duplicate worker")
        pid = int(params[1])
        write(meta / "state.json", dict(state, status="running", pid=pid, ticks=process_start(pid),
                                        started_ns=time.time_ns()))
    elif command == "finish":
        finish(meta, state, int(params[1]), int(params[2]))
    else:
        raise ValueError(command)


def selftest():
    """Run an unmodified copy of the launcher with a stand-in worker on a private tmux socket."""
    import pty
    import fcntl
    import struct
    import termios

    def wait_for(predicate):
        for _ in range(200):
            if predicate():
                return
            time.sleep(0.1)
        raise RuntimeError(f"Timed out waiting for B3 test. State: {read(meta / 'state.json')}")

    with tempfile.TemporaryDirectory(prefix="b3_tty_", dir="/tmp") as tmp:
        root = Path(tmp)
        tools = root / "tools"
        tools.mkdir()
        meta = root / "outputs" / ID
        shutil.copy2(SCRIPT, tools)
        shutil.copy2(__file__, tools)
        # Only this temporary stub is present at the model entry point. No real data, models or GPU.
        (tools / "lcbr_b3.py").write_text("""
import os, sys, time
from pathlib import Path
from lcbr_b3_worker import ID, write, verify_worker
root = Path(os.environ['B3_ROOT'])
meta = root / 'outputs' / ID
verify_worker(root, sys.argv[1], os.environ["B3_SHA"])
assert '/stale' not in sys.path and '/stale' not in str(root)
if sys.argv[1] == 'preflight':
    write(meta / 'gate.json', {'status': 'checked'})
    sys.exit(0)
if sys.argv[1] == 'train':
    run = root / 'runs' / ID
    (run / 'weights').mkdir(parents=True)
    for p in ('results.csv', 'weights/last.pt', 'weights/best.pt'):
        (run / p).touch()
    write(meta / 'launch.json', {'fixture': True})
    write(meta / 'checkpoint.json', {'status': 'in_progress'})
if (root / "interrupt").exists():
    raise KeyboardInterrupt
for n in range(30):
    print(f'\\rB3 batch {n:02}/30 {n*100//30}%', end='', flush=True)
    time.sleep(.15)
print('\\nVal P R mAP50 mAP50-95')
print('B3 stderr marker', file=sys.stderr)
time.sleep(1)
sys.exit(17 if sys.argv[1] == 'resume' else 0)
""", encoding="utf-8")
        env = dict(os.environ, B3_ROOT=tmp, TMUX_TMPDIR=tmp, TERM="xterm",
                   GIT_DIR=subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], text=True).strip(),
                   B3_SHA=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        for key in ("TMUX", "TMUX_PANE", "B3_TICKET"):
            env.pop(key, None)

        def tmux(*arguments):
            return subprocess.check_output(["tmux", *arguments], env=env, text=True)

        def launch(action):
            subprocess.run(["bash", str(tools / SCRIPT.name), action], env=env, check=True)

        def pane():
            return tmux("capture-pane", "-p", "-t", SESSION)

        def reconnect():
            pid, fd = pty.fork()
            if not pid:
                fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 140, 0, 0))
                os.execvpe("tmux", ["tmux", "attach", "-r", "-t", SESSION], env)
            try:
                wait_for(lambda: tmux("list-clients", "-t", SESSION).strip())
                tmux("detach-client", "-s", SESSION)
            finally:
                os.close(fd)
                os.waitpid(pid, 0)

        # Keep only this private test server alive between attempts and seed stale environment values.
        guard_env = dict(env, PYTHONPATH="/stale", B3_ROOT="/stale")
        subprocess.run(["tmux", "-f", "/dev/null", "new-session", "-d", "-s", "guard", "sleep", "90"],
                       env=guard_env, check=True)
        try:
            launch("preflight")
            for action, code in (("start", 0), ("resume", 17)):
                launch(action)
                wait_for(lambda: "B3 batch" in pane())
                state = read(meta / "state.json")
                log = Path(state["log"])
                require(alive(state) and b"\rB3 batch" in log.read_bytes(), "Missing live PID or progress")
                launch("status")
                duplicate = subprocess.run(["bash", str(tools / SCRIPT.name), "train"], env=env, capture_output=True)
                require(duplicate.returncode and b"already active" in duplicate.stdout, "Duplicate was not locked out")
                first = pane()
                reconnect()
                time.sleep(0.3)
                reconnect()
                require(first != pane(), "No refresh after detach and reattach")
                wait_for(lambda: "B3 stderr marker" in pane())
                require("Val P R mAP50 mAP50-95" in pane(), "Missing Val output in pane")
                wait_for(lambda: read(meta / "state.json").get("exit_code") == code)
                data = log.read_bytes()
                require(data.count(b"\rB3 batch") == 30 and b"\nVal P R mAP50 mAP50-95" in data
                        and b"B3 stderr marker" in data, "Lost raw tty output")
                wait_for(lambda: SESSION not in tmux("list-sessions", "-F", "#{session_name}").splitlines())
            (root / "interrupt").touch()
            launch("resume")
            wait_for(lambda: read(meta / "state.json").get("exit_code") == 130)
            require(read(meta / "state.json")["status"] == "interrupted", "Wrong interrupt status")
            wait_for(lambda: SESSION not in tmux("list-sessions", "-F", "#{session_name}").splitlines())
        finally:
            subprocess.run(["tmux", "kill-session", "-t", "=guard"], env=env, check=False)
        print("B3 tmux selftest passed: raw CR, capture-pane, reattach, Val, stderr, lock and exits 0/17/130")


if __name__ == "__main__":
    main()
