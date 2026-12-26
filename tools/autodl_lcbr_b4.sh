#!/usr/bin/env bash
# Only train/start and resume dispatch the production tmux worker.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export B4_ROOT="${B4_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
export B4_PYTHON="${B4_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
export B4_DATA="${B4_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
export B4_DEVICE="${B4_DEVICE:-0}" B4_SHA="${B4_SHA:-}" B4_DEPS="${B4_DEPS:-}"
export B4_ID=lcbr_b4_efficientvit_m0_v1_e200_b16_seed42 B4_SESSION=lcbr_b4_efficientvit_m0_v1
export PYTHONPATH="$PWD/ultralytics-main${B4_DEPS:+:$B4_DEPS}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 YOLO_VERBOSE=true YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
unset GITHUB_ACTIONS RUNPOD_POD_ID
[[ "$B4_ROOT" == /* && "$B4_DATA" == /* && "$B4_PYTHON" == /* && -x "$B4_PYTHON" ]] || exit 2

action="${1:-status}"
if (( $# )); then shift; fi
[[ "$action" != start ]] || action=train
tm=(tmux)
case "$action" in
    train|resume|status|preflight|complexity|speed|pack|val) (( $# == 0 )) || exit 2 ;;
    test) [[ $# == 1 && "$1" == --frozen ]] || { echo "Test requires --frozen"; exit 2; } ;;
    archive-first) [[ $# == 1 && "$1" == --confirm ]] || { echo "Use archive-first --confirm"; exit 2; } ;;
    tmux-selftest) (( $# == 0 )) || exit 2; exec bash tools/check_lcbr_b4_tmux.sh ;;
    probe-ok|probe-fail|probe-interrupt)
        # Only the isolated self-test uses these actions. Never accept a production output directory.
        [[ "$B4_ROOT" == /tmp/lcbr_b4_tmux_* && -f "$B4_ROOT/.fixture" ]] || exit 2
        tm=(tmux -S "$B4_ROOT/socket" -f /dev/null) ;;
    *) echo "Use preflight, train/start, resume, status, archive-first --confirm, val, test --frozen, complexity, speed, pack or tmux-selftest"; exit 2 ;;
esac
export B4_ACTION="$action"
session=("$B4_PYTHON" -u tools/lcbr_b4_session.py)
if [[ "$action" == status ]]; then
    "${session[@]}" status
    if tmux has-session -t "=$B4_SESSION" 2>/dev/null; then echo "Session $B4_SESSION present"
    else echo "Session $B4_SESSION absent"; fi
    exit 0
fi

lock="$B4_ROOT/locks/$B4_ID.lock"
logdir="$B4_ROOT/logs/$B4_ID"
mkdir -p "$(dirname "$lock")"
exec 9>>"$lock"
if [[ "${B4_WORKER:-}" == "$B4_ID" ]]; then
    flock -w 8 9 || { echo "B4 busy"; exit 1; }
else
    flock -n 9 || { echo "B4 busy"; exit 1; }
    if "${tm[@]}" has-session -t "=$B4_SESSION" 2>/dev/null; then echo "B4 tmux already active"; exit 1; fi
    if [[ "$action" == archive-first ]]; then
        command -v tmux >/dev/null
        exec "${session[@]}" archive --confirm
    fi
    mkdir -p "$logdir"
    B4_LOG=$(mktemp "$logdir/${action}_$(date -u +%Y%m%dT%H%M%S)_XXXXXXXX.log")
    export B4_LOG
    "${session[@]}" submit
    if [[ "$action" == train || "$action" == resume || "$action" == probe-* ]]; then
        # Explicit argv, fresh environment. Never inherit another tmux client's PYTHONPATH.
        if "${tm[@]}" new-session -d -s "$B4_SESSION" -x 180 -y 42 -c "$PWD" \
            env -i HOME="$HOME" PATH="$PATH" LANG="${LANG:-C.UTF-8}" TERM=screen-256color \
            LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" B4_WORKER="$B4_ID" B4_SHA="$B4_SHA" B4_ROOT="$B4_ROOT" \
            B4_PYTHON="$B4_PYTHON" B4_DATA="$B4_DATA" B4_DEVICE="$B4_DEVICE" B4_DEPS="$B4_DEPS" \
            B4_LOG="$B4_LOG" bash "$PWD/tools/autodl_lcbr_b4.sh" "$action" 9>&-; then
            echo "Submitted $action to $B4_SESSION. Check status for worker PID and progress. Log $B4_LOG"
            exit 0
        else
            "${session[@]}" finish 1 0
            exit 1
        fi
    fi
fi

# Leave TMPDIR short for DataLoader's Unix-domain sockets (sun_path is limited to 108 bytes).
export B4_CACHE="$B4_ROOT/cache/$B4_ID" CUDA_VISIBLE_DEVICES="$B4_DEVICE"
mkdir -p "$B4_CACHE"
cmd=("$B4_PYTHON" -u tools/lcbr_b4.py "$action" --root "$B4_ROOT" --data "$B4_DATA"
    --device "$B4_DEVICE" --sha "$B4_SHA" "$@")
if [[ "$action" == probe-* ]]; then cmd=("${session[@]}" probe); fi
# The in-tree TQDM uses raw CR updates on pipes. Forward stderr and preserve both exit codes.
trap ':' INT
set +e
"${cmd[@]}" 2>&1 | tee -i -a "$B4_LOG"
codes=("${PIPESTATUS[@]}")
set -e
trap - INT
"${session[@]}" finish "${codes[@]}"
(( codes[0] == 0 )) || exit "${codes[0]}"
exit "${codes[1]}"
