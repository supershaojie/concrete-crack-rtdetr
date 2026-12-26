#!/usr/bin/env bash
# B5 single-GPU entry point. Only train/start and resume create a training pane.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export B5_ROOT="${B5_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
export B5_PYTHON="${B5_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
export B5_DATA="${B5_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
export B5_DEVICE="${B5_DEVICE:-0}" B5_DEPS="${B5_DEPS:-}"
[[ "$B5_ROOT" == /* && "$B5_PYTHON" == /* && -x "$B5_PYTHON" && "$B5_DATA" == /* ]] ||
    { echo "Check absolute B5 paths and interpreter"; exit 2; }
[[ -z "$B5_DEPS" || ( "$B5_DEPS" == /* && "$B5_DEPS" != *:* ) ]] || exit 2
export PYTHONPATH="$PWD/ultralytics-main${B5_DEPS:+:$B5_DEPS}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_VERBOSE=true
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false NO_ALBUMENTATIONS_UPDATE=1
# The bundled TQDM suppresses in-place updates in these two non-interactive environments.
unset GITHUB_ACTIONS RUNPOD_POD_ID RANK LOCAL_RANK WORLD_SIZE
if [[ "${1:-}" == selftest && $# == 1 ]]; then
    exec "$B5_PYTHON" -B -u tools/check_lcbr_b5_ops.py --tmux
fi
exec "$B5_PYTHON" -B -u tools/lcbr_b5_ops.py "$@"
