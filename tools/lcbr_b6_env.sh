#!/usr/bin/env bash
# Source with the external delivery SHA and optional GPU index. No downloads or jobs on source.
export B6_ROOT=/root/autodl-tmp/projects/LCBR-DETR-KD
export B6_PYTHON=/root/miniconda3/envs/rtdetr/bin/python
export B6_DATA=/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml
export B6_ID=lcbr_b6_efficientformerv2_s0_0p75x_v1_e200_b16_seed42
export B6_WORKTREE="$B6_ROOT/worktrees/efficientformerv2-s0"
export B6_DEPS="$B6_ROOT/deps/$B6_ID/thop216"
export B6_SHA="${1:?Missing external B6 delivery SHA}"
export B6_DEVICE="${2:-0}"

b6_verify_checkout() {
    [[ "$B6_SHA" =~ ^[0-9a-f]{40}$ && "$B6_DEVICE" =~ ^[0-9]+$ && -x "$B6_PYTHON" ]] &&
    [[ "$(git -C "$B6_WORKTREE" rev-parse HEAD)" == "$B6_SHA" ]] &&
    [[ "$(git -C "$B6_WORKTREE" rev-parse HEAD^)" == a0459d6a652cb702699087c88fa39a3e4c4087ec ]]
}

b6_run() {
    b6_verify_checkout || { echo "Check B6_SHA, B6_DEVICE, B6_PYTHON and checkout" >&2; return 1; }
    bash "$B6_WORKTREE/tools/autodl_lcbr_b6.sh" "$@"
}

b6_prepare() (
    set -euo pipefail
    b6_verify_checkout || exit 1
    cd "$B6_WORKTREE"
    export PYTHONPATH="$B6_WORKTREE/ultralytics-main:$B6_DEPS"
    check='import thop,importlib.metadata as m,sys
print("THOP", thop.__version__, thop.__file__)
sys.exit(0 if thop.__version__ == m.version("ultralytics-thop") == "2.1.6" else 1)'
    if ! "$B6_PYTHON" -B -c "$check"; then
        # Preserve any earlier install and publish a complete new target atomically.
        if [[ -e "$B6_DEPS" || -L "$B6_DEPS" ]]; then
            echo "Incompatible existing B6_DEPS. Preserve it and select a new B6_DEPS path." >&2
            exit 1
        fi
        mkdir -p -- "$(dirname "$B6_DEPS")"
        tmp="$(mktemp -d "$B6_DEPS.install.XXXXXXXX")"
        "$B6_PYTHON" -m pip install --disable-pip-version-check --no-deps --target "$tmp" ultralytics-thop==2.1.6
        PYTHONPATH="$tmp" "$B6_PYTHON" -B -c "$check"
        mv -Tn -- "$tmp" "$B6_DEPS"
        "$B6_PYTHON" -B -c "$check"
    fi
)

b6_require_gate() {
    "$B6_PYTHON" -B - "$B6_ROOT/outputs/$B6_ID/gate.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    gate = json.load(stream)
if gate.get("status") != "passed" or gate.get("exit_code") != 0:
    raise SystemExit("Missing or failed B6 preflight")
print("B6 gate passed", gate["folder"])
PY
}
