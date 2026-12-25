#!/usr/bin/env bash
# Run from the SHA-pinned linked worktree. Only start/resume dispatch a training worker.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mode="${1:-status}"
sha="${B1_SHA:?Set B1_SHA to the full delivered commit}"
root="${B1_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
python="${B1_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
data="${B1_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
device="${B1_DEVICE:-0}"
id=lcbr_b1_starnet_s050_v1_e200_b16_seed42

case "$mode" in
    start|resume|preflight|status|val|complexity|speed|pack)
        [[ $# == 1 ]] || { echo "Expected exactly one mode"; exit 2; } ;;
    test) [[ $# == 2 && ${2:-} == --frozen ]] || { echo "Use test --frozen after Val and selection freeze"; exit 2; } ;;
    *) echo "Use preflight, start, resume, status, val, test --frozen, complexity, speed or pack"; exit 2 ;;
esac
[[ "$sha" =~ ^[0-9a-f]{40}$ && $(git rev-parse HEAD) == "$sha" ]] || { echo "SHA mismatch"; exit 2; }
[[ -x "$python" && "$root" == /* && "$data" == /* ]] || { echo "Check absolute B1 paths"; exit 2; }
export PYTHONPATH="$PWD/ultralytics-main${B1_DEPS:+:$B1_DEPS}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
args=("$python" -B -u tools/lcbr_b1.py "$@" --sha "$sha" --root "$root" --data "$data" --device "$device")
logs="$root/logs/$id"
if [[ "$mode" == status ]]; then
    "${args[@]}"
    if tmux has-session -t "=$id" 2>/dev/null; then echo "tmux $id active"; fi
    echo "Logs $logs"
    exit 0
fi
mkdir -p "$logs"
if [[ "$mode" == start || "$mode" == resume ]]; then
    if [[ "${B1_WORKER:-}" != "$id" ]]; then
        [[ -s "$root/outputs/$id/gate.json" ]] || { echo "Run preflight first"; exit 1; }
        # Pass argv directly. A prior tmux server may have stale environment variables.
        tmux new-session -d -s "$id" -c "$PWD" env B1_WORKER="$id" B1_SHA="$sha" B1_ROOT="$root" \
            B1_PYTHON="$python" B1_DATA="$data" B1_DEVICE="$device" B1_DEPS="${B1_DEPS:-}" \
            bash "$PWD/tools/autodl_b1.sh" "$mode"
        echo "Dispatched $id. The worker verifies preflight evidence before training. Logs $logs"
        exit 0
    fi
fi
log=$(mktemp "$logs/$mode-$(date -u +%Y%m%dT%H%M%S)-XXXXXX.log")
echo "Log $log"
set +e
"${args[@]}" 2>&1 | tee "$log"
codes=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${codes[0]}" > "$log.exit_code"
(( codes[0] == 0 )) || exit "${codes[0]}"
exit "${codes[1]}"
