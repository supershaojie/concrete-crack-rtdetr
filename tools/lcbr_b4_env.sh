#!/usr/bin/env bash
# Source with the immutable delivery SHA as the only argument. No package installation on source.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use source tools/lcbr_b4_env.sh with the delivered commit as argument' >&2
    exit 2
fi
export B4_ROOT="${B4_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
export B4_PYTHON="${B4_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
export B4_DATA="${B4_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
export B4_DEVICE="${B4_DEVICE:-0}"
export B4_ID=lcbr_b4_efficientvit_m0_v1_e200_b16_seed42
export B4_SHA="${1:-}"
B4_WORKTREE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
if [[ $# != 1 || ! "$B4_SHA" =~ ^[0-9a-f]{40}$ || $(git -C "$B4_WORKTREE" rev-parse HEAD) != "$B4_SHA" ||
      $(git -C "$B4_WORKTREE" rev-parse HEAD^) != a0459d6a652cb702699087c88fa39a3e4c4087ec ||
      ! -x "$B4_PYTHON" ]]; then
    echo 'Verify B4 commit, parent and interpreter' >&2
    return 1
fi
export B4_DEPS="${B4_DEPS:-$B4_ROOT/deps/$B4_ID/thop216}"

b4() {
    bash "$B4_WORKTREE/tools/autodl_lcbr_b4.sh" "$@"
}

b4_thop_version() {
    PYTHONPATH="$B4_WORKTREE/ultralytics-main:$B4_DEPS" "$B4_PYTHON" -B -c '
import thop, importlib.metadata as m
print(thop.__file__, thop.__version__)
raise SystemExit(0 if thop.__version__ == m.version("ultralytics-thop") == "2.1.6" else 1)'
}

b4_prepare_thop() {
    if b4_thop_version; then return 0; fi
    if [[ "$B4_DEPS" != "$B4_ROOT/deps/$B4_ID/thop216" || -e "$B4_DEPS" ]]; then
        echo "Preserve existing or custom dependency path $B4_DEPS. Check its contents." >&2
        return 1
    fi
    "$B4_PYTHON" -m pip install --no-deps --disable-pip-version-check --target "$B4_DEPS" ultralytics-thop==2.1.6 || return 1
    b4_thop_version
}

b4_check_gate() {
    "$B4_PYTHON" -B - "$B4_ROOT/outputs/$B4_ID/gate.json" "$B4_SHA" <<'PY'
import json
import sys
from pathlib import Path
gate = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if gate.get("status") != "passed" or gate.get("exit_code") != 0 or gate.get("commit") != sys.argv[2]:
    raise SystemExit("B4 preflight did not pass for the delivered commit")
print("B4 gate passed", gate["folder"])
PY
}
