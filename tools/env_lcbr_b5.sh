#!/usr/bin/env bash
# Source with the externally pinned delivery commit. No installs, GPU work or git changes on source.
if [[ $# != 1 || ! $1 =~ ^[0-9a-f]{40}$ ]]; then
    echo "Source env_lcbr_b5.sh with the full B5 delivery commit" >&2
    return 2
fi
export B5_SHA="$1"
export B5_ROOT=/root/autodl-tmp/projects/LCBR-DETR-KD
export B5_ID=lcbr_b5_convnextv2_atto_0p8x_v1_e200_b16_seed42
export B5_TREE="$B5_ROOT/worktrees/convnextv2-atto"
export B5_PYTHON=/root/miniconda3/envs/rtdetr/bin/python
export B5_DATA=/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml
export B5_DEVICE=0
export B5_DEPS="$B5_ROOT/deps/$B5_ID/thop216"
export B5_META="$B5_ROOT/outputs/$B5_ID"

b5() {
    bash "$B5_TREE/tools/autodl_lcbr_b5.sh" "$@"
}

b5_gate() {
    "$B5_PYTHON" -I -B - "$B5_META/gate.json" "$B5_SHA" <<'PY'
import json, sys
from pathlib import Path
gate = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if (gate.get("status") != "passed" or gate.get("commit") != sys.argv[2]
        or type(gate.get("exit_code")) is not int or gate["exit_code"] != 0):
    raise SystemExit("B5 preflight did not pass for this commit")
print("B5 preflight passed", gate["folder"])
PY
}

b5_dependencies() (
    set -euo pipefail
    cd "$B5_TREE"
    check_thop() {
        PYTHONPATH="$B5_DEPS" "$B5_PYTHON" -B -c '
import thop
from importlib.metadata import version
print(thop.__file__, thop.__version__)
raise SystemExit(0 if thop.__version__ == version("ultralytics-thop") == "2.1.6" else 1)'
    }
    if check_thop; then return 0; fi
    if [[ -e "$B5_DEPS" || -L "$B5_DEPS" ]]; then
        echo "Inspect existing B5 dependency directory, preserved at $B5_DEPS" >&2
        return 1
    fi
    mkdir -p -- "$(dirname "$B5_DEPS")"
    temp=$(mktemp -d "$B5_DEPS.XXXXXXXX")
    "$B5_PYTHON" -I -B -m pip install --no-deps --no-cache-dir --disable-pip-version-check \
        --target "$temp" 'ultralytics-thop==2.1.6'
    mv -Tn -- "$temp" "$B5_DEPS"
    check_thop
)
