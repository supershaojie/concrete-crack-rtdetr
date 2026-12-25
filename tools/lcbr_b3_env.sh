#!/usr/bin/env bash
# Source with the reviewed full SHA as the sole argument. This file never starts a job.
if [[ $# != 1 || ! "$1" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Source this file with the complete B3 delivery SHA" >&2
    return 2
fi
export B3_SHA="$1"
export B3_ROOT="${B3_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
export B3_PYTHON="${B3_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
export B3_DATA="${B3_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
export B3_DEVICE="${B3_DEVICE:-0}"
export B3_ID=lcbr_b3_mobilenetv4_conv_small_1p5x_v1_e200_b16_seed42
export B3_WORKTREE="$B3_ROOT/worktrees/mobilenetv4"
export B3_META="$B3_ROOT/outputs/$B3_ID"
export B3_LOGS="$B3_ROOT/logs/$B3_ID"
export B3_DEPS="${B3_DEPS:-$B3_ROOT/deps/$B3_ID/thop216}"
unset B3_TICKET

b3() {
    bash "$B3_WORKTREE/tools/autodl_lcbr_b3.sh" "$@"
}

b3_check_thop() {
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$B3_DEPS" "$B3_PYTHON" -c \
        'import thop, sys; print(thop.__version__, thop.__file__); sys.exit(thop.__version__ != "2.1.6")'
}

b3_prepare_thop() {
    if ! b3_check_thop; then
        if [[ -e "$B3_DEPS" || -L "$B3_DEPS" ]]; then
            echo "Unexpected THOP in $B3_DEPS. Preserve it and specify a fresh B3_DEPS directory." >&2
            return 1
        fi
        "$B3_PYTHON" -m pip install --no-deps --target "$B3_DEPS" ultralytics-thop==2.1.6 || return 1
        b3_check_thop || return 1
    fi
}

b3_gate() {
    "$B3_PYTHON" -B - "$B3_META/gate.json" "$B3_SHA" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
gate = json.loads(path.read_text())
if (gate.get("status"), gate.get("worker_exit"), gate.get("log_exit")) != ("passed", 0, 0):
    raise SystemExit("Preflight or logging failed")
plan = json.loads((path.parent / gate["folder"] / "plan.json").read_text())
if plan["environment"]["commit"] != sys.argv[2]:
    raise SystemExit("Stale B3 gate")
print("B3 preflight passed", gate["folder"], sys.argv[2])
PY
}
