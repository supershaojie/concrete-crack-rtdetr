"""Lightweight control plane for the Bash launcher. Status never imports Torch or requests the worker lock."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import sleep, time_ns

EXPERIMENT = "lcbr_b4_efficientvit_m0_v1_e200_b16_seed42"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def proc_token(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None  # Linux starttime, disambiguates PID reuse.
    except (OSError, IndexError):
        return None


def active(state):
    token = state.get("proc_token")
    return token is not None and proc_token(state["pid"]) == token


def duplicate_pids():
    result = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = path.read_bytes().split(b"\0")
            if any(p.endswith(b"lcbr_b4.py") for p in argv) and (b"train" in argv or b"resume" in argv):
                result.append(int(path.parent.name))
        except OSError:
            continue
    return result


def tail(log):
    if not log or not Path(log).is_file():
        return []
    with Path(log).open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 8192))
        lines = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", f.read().decode("utf-8", "replace")).splitlines()
    return [s.strip() for s in lines if s.strip()][-4:]


def verify_start(run, meta, action, sha):
    gate = read(meta / "gate.json")
    require(gate.get("status") == "passed" and gate.get("commit") == sha and gate.get("exit_code") == 0,
            "Require successful preflight for this SHA")
    if action == "train":
        require(not run.exists() and not (meta / "launch.json").exists(), "Preserve B4 run. Check status / resume.")
    elif action == "resume":
        require(read(meta / "checkpoint.json").get("status") == "in_progress"
                and (run / "weights/last.pt").is_file() and (run / "weights/best.pt").is_file(),
                "No resumable B4 checkpoint. Preserve the run and inspect first-epoch evidence.")


def archive_first(root):
    """Under the experiment lock and with no tmux session. Preserve any uncertain or partial checkpoint in situ."""
    run, meta, logs = (root / name / EXPERIMENT for name in ("runs", "outputs", "logs"))
    require((meta / "launch.json").is_file() and not (meta / "checkpoint.json").exists(),
            "Expected B4 launch without a completed-epoch record")
    plan = read(meta / "launch.json")
    require(plan["args"]["name"] == EXPERIMENT and plan["args"]["save_dir"] == str(run), "Wrong run identity")
    require(not any(run.rglob("*.pt*")) and not any((run / "weights").glob("*")),
            "Potential weights found. Refusing automatic recovery.")
    csv_file = run / "results.csv"
    if csv_file.exists():
        rows = [r.strip() for r in csv_file.read_text(encoding="utf-8").splitlines() if r.strip()]
        require(not rows or len(rows) == 1 and rows[0].split(",")[0].strip() == "epoch",
                "A complete or partial results row exists")
    target = root / "archives" / EXPERIMENT / str(time_ns())
    paths = (run, logs, meta)
    require(all(p.resolve() == p for p in (*paths, target)), "Unexpected symlink in paths")
    target.mkdir(parents=True)
    for p in paths:
        if p.exists():
            p.rename(target / p.parent.name)
    print(f"Archived first-epoch evidence at {target}. Run preflight before a new train.")
    return target


def finish(meta, state, worker, tee):
    code = worker or tee
    status = "interrupted" if worker in (129, 130, 143) else "failed" if code else "completed"
    result = dict(state, status=status, worker_exit=worker, tee_exit=tee, exit_code=code, ended_ns=time_ns())
    write(meta / "events" / Path(state["log"]).stem / "state.json", result)
    write(meta / "state.json", result)
    if state["action"] == "preflight":
        gate = read(meta / "gate.json")
        if not code:
            require(gate.get("status") == "ready" and gate.get("log") == state["log"], "No fresh gate evidence")
        write(meta / "gate.json", dict(gate, status="failed" if code else "passed", exit_code=code))
    print(f"{state['action']} {status}, worker={worker}, tee={tee}, log={state['log']}")


def begin():
    """Called in the actual foreground Python process, before heavyweight imports."""
    env = os.environ
    meta = Path(env["B4_ROOT"]) / "outputs" / EXPERIMENT
    state = read(meta / "state.json")
    require(state.get("status") == "submitted" and state["log"] == env["B4_LOG"]
            and state["action"] == env["B4_ACTION"], "Stale B4 submission")
    write(meta / "state.json", dict(state, status="running", pid=os.getpid(), started_ns=time_ns(),
                                   proc_token=proc_token(os.getpid())))
    print(f"{EXPERIMENT} {state['action']} SHA={state['commit']} device={env['B4_DEVICE']}\n"
          f"Log {state['log']}\nPID {os.getpid()} checking code, environment and inputs", flush=True)


def probe(action):
    begin()
    for i in range(1, 21):
        print(f"\rB4_PROGRESS batch {i}/20 {i * 5}%", end="", flush=True)
        sleep(0.18)
    print("\nB4_VAL P R mAP50 mAP50-95")
    print("B4_STDERR", file=sys.stderr)
    sleep(1)
    if action == "probe-fail":
        raise RuntimeError("Intentional B4 probe failure")
    if action == "probe-interrupt":
        raise KeyboardInterrupt


def main():
    mode = sys.argv[1]
    env = os.environ
    root = Path(env["B4_ROOT"]).resolve()
    action, sha = env["B4_ACTION"], env["B4_SHA"]
    run, meta = (root / name / EXPERIMENT for name in ("runs", "outputs"))
    statefile = meta / "state.json"
    state = read(statefile)
    if mode == "status":
        alive = active(state)
        if state.get("status") == "running" and not alive:
            state = dict(state, status="worker_gone_without_exit_record")
        print(json.dumps(dict(state=state, pid_active=alive, run=str(run), session=env["B4_SESSION"],
                              gate=read(meta / "gate.json").get("status", "absent"),
                              checkpoint=read(meta / "checkpoint.json"), tail=tail(state.get("log"))),
                         indent=2, ensure_ascii=False))
        return
    if mode == "finish":
        require(state.get("log") == env["B4_LOG"], "Stale completion")
        return finish(meta, state, *map(int, sys.argv[2:]))
    if mode == "probe":
        return probe(action)
    if not action.startswith("probe-"):
        workers = duplicate_pids()
        require(not workers and not active(state), f"B4 process still live: {workers}")
    if action == "preflight":
        require(not run.exists() and not (meta / "launch.json").exists(), "Preserve existing launch and gate")
        write(meta / "gate.json", dict(status="checking", commit=sha, log=env["B4_LOG"]))
    require(re.fullmatch(r"[a-f0-9]{40}", sha) and subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip() == sha, "Set B4_SHA to this exact commit")
    if mode == "archive":
        import fcntl
        require(action == "archive-first" and sys.argv[2:] == ["--confirm"]
                and Path("/proc/self/fd/9").resolve() == root / "locks" / (EXPERIMENT + ".lock"),
                "Require explicit archive-first --confirm under the B4 lock")
        fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(read(meta / "launch.json").get("environment", {}).get("commit") == sha,
                "Archive only this B4 launch")
        return archive_first(root)
    require(mode == "submit", "Unknown lifecycle action")
    if action in ("train", "resume"):
        verify_start(run, meta, action, sha)
    write(statefile, dict(status="submitted", submitted_ns=time_ns(), action=action, commit=sha,
                          pid=None, exit_code=None, log=env["B4_LOG"]))


if __name__ == "__main__":
    main()
