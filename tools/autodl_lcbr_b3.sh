#!/usr/bin/env bash
# The tmux pane itself owns the foreground training pipeline. tee preserves native CR progress.
set -Eeuo pipefail
cd -- "$(dirname -- "$0")/.."
export B3_ROOT="${B3_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
export B3_PYTHON="${B3_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
export B3_DATA="${B3_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
export B3_DEVICE="${B3_DEVICE:-0}" B3_DEPS="${B3_DEPS:-}" B3_SHA="${B3_SHA:-}"
id=lcbr_b3_mobilenetv4_conv_small_1p5x_v1_e200_b16_seed42
session=lcbr_b3_mobilenetv4_conv_small_1p5x_v1
action="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
    train|start|resume|status|preflight|complexity|speed|pack|val|archive-first|selftest) [[ $# == 0 ]] || exit 2 ;;
    test) [[ $# == 1 && "${1:-}" == --frozen ]] || { echo "Test requires --frozen"; exit 2; } ;;
    *) echo "Use preflight, train/start, resume, status, archive-first, selftest, complexity, val, test --frozen, speed or pack"; exit 2 ;;
esac
if [[ "$action" == start ]]; then action=train; fi
[[ "$B3_ROOT" == /* && "$B3_DATA" == /* && "$B3_PYTHON" == /* && -x "$B3_PYTHON" ]] || exit 2
export PYTHONPATH="$PWD/ultralytics-main${B3_DEPS:+:$B3_DEPS}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_VERBOSE=true
unset GITHUB_ACTIONS RUNPOD_POD_ID
control=("$B3_PYTHON" -B -u "$PWD/tools/lcbr_b3_worker.py")
if [[ "$action" == status || "$action" == selftest ]]; then
    exec "${control[@]}" "$action"
fi
mkdir -p "$B3_ROOT/locks"
exec 9>>"$B3_ROOT/locks/$id.lock"
if [[ -n "${B3_TICKET:-}" ]]; then
    # The submitter releases this descriptor immediately after new-session returns.
    flock -w 15 9
else
    flock -n 9 || { echo "B3 operation already active"; exit 1; }
    if [[ "$action" == archive-first ]]; then exec "${control[@]}" archive-first; fi
    B3_TICKET=$("${control[@]}" prepare "$action")
    export B3_TICKET
    if [[ "$action" == train || "$action" == resume ]]; then
        # Direct argv and an explicit environment avoid tmux's stale startup environment.
        if tmux new-session -d -s "$session" -c "$PWD" env -i HOME="$HOME" PATH="$PATH" \
            LANG="${LANG:-C.UTF-8}" TERM=screen-256color LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" \
            TMUX_TMPDIR="${TMUX_TMPDIR:-/tmp}" B3_ROOT="$B3_ROOT" B3_PYTHON="$B3_PYTHON" \
            B3_SHA="$B3_SHA" B3_DATA="$B3_DATA" B3_DEVICE="$B3_DEVICE" B3_DEPS="$B3_DEPS" \
            B3_TICKET="$B3_TICKET" bash "$PWD/tools/autodl_lcbr_b3.sh" "$action" 9>&-; then
            echo "Submitted $action to $session. Use status to verify the running PID and first batch."
            exit 0
        else
            rc=$?
            "${control[@]}" finish "$action" "$rc" 0
            exit "$rc"
        fi
    fi
fi
log="$B3_ROOT/logs/$id/${action}_$B3_TICKET.log"
export TMPDIR="$B3_ROOT/cache/$id"
worker() {
    "${control[@]}" begin "$action" "$BASHPID" || return "$?"
    echo "B3 $id  SHA=$B3_SHA  device=$B3_DEVICE"
    echo "Log $log"
    echo "Step $action: verifying checkout, environment, recipe and data"
    exec "$B3_PYTHON" -B -u "$PWD/tools/lcbr_b3.py" "$action" --root "$B3_ROOT" \
        --sha "$B3_SHA" --device "$B3_DEVICE" --data "$B3_DATA" "$@"
}
# Keep the journal writer alive on Ctrl+C while the foreground Python receives SIGINT.
interrupted=0
trap 'interrupted=130' INT
set +e
worker "$@" 2>&1 | tee -ia --output-error=warn "$log"
codes=("${PIPESTATUS[@]}")
set -e
if (( interrupted && codes[0] == 0 )); then codes[0]=$interrupted; fi
"${control[@]}" finish "$action" "${codes[0]}" "${codes[1]}"
(( codes[0] == 0 )) || exit "${codes[0]}"
exit "${codes[1]}"
