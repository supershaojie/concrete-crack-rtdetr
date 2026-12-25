#!/usr/bin/env bash
# One worker per B2 session. Never starts training as a side effect of preflight.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="${B2_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
python="${B2_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
data="${B2_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
device="${B2_DEVICE:-0}"
id=lcbr_b2_fasternet_t0_v1_e200_b16_seed42
session=lcbr_b2_fasternet_t0_v1
action="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
    train|resume|status|preflight|complexity|speed|pack|val) [[ $# == 0 ]] || exit 2 ;;
    test) [[ $# == 1 && "$1" == --frozen ]] || { echo "Test requires --frozen"; exit 2; } ;;
    *) echo "Use preflight, train, resume, status, complexity, val, test --frozen, speed or pack"; exit 2 ;;
esac
[[ "$root" == /* && "$data" == /* && "$python" == /* && -x "$python" ]] || exit 2
export PYTHONPATH="$PWD/ultralytics-main${B2_DEPS:+:$B2_DEPS}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
cmd=("$python" -u "$PWD/tools/lcbr_b2.py" "$action" --root "$root")
if [[ "$action" == status ]]; then
    "${cmd[@]}"
    if tmux has-session -t "=$session" 2>/dev/null; then echo "tmux $session active"; fi
    exit 0
fi
: "${B2_SHA:?Set B2_SHA to the full reviewed B2 commit}"
[[ "$(git rev-parse HEAD)" == "$B2_SHA" ]] || { echo "B2 HEAD mismatch"; exit 1; }
cmd+=(--sha "$B2_SHA" --device "$device" --data "$data" "$@")
mkdir -p "$root/logs/$id"
log=$(mktemp "$root/logs/$id/${action}_XXXXXXXX.log")
echo "Log $log"
if [[ "$action" == train || "$action" == resume ]]; then
    # Pass the command plus its environment explicitly, even when another experiment owns the tmux server.
    [[ -s "$root/outputs/$id/gate.json" ]] || { echo "Run preflight first"; exit 1; }
    printf -v launch '%q ' env "PYTHONPATH=$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
        "PATH=$PATH" "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" "${cmd[@]}"
    printf -v logfile '%q' "$log"
    tmux new-session -d -s "$session" -c "$PWD" "exec $launch >$logfile 2>&1"
    echo "Dispatched $session. Check status and the log for worker-side preflight verification."
else
    "${cmd[@]}" 2>&1 | tee "$log"
fi
