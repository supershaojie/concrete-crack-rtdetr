#!/usr/bin/env bash
# Invoke via bash. No shared checkout, environment, or tmux settings are changed.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export B6_ROOT="${B6_ROOT:-/root/autodl-tmp/projects/LCBR-DETR-KD}"
export B6_PYTHON="${B6_PYTHON:-/root/miniconda3/envs/rtdetr/bin/python}"
export B6_DATA="${B6_DATA:-/root/autodl-tmp/projects/Crack_RTDETR/configs/crack_autodl.yaml}"
export B6_DEVICE="${B6_DEVICE:-0}"
id=lcbr_b6_efficientformerv2_s0_0p75x_v1_e200_b16_seed42
export B6_DEPS="${B6_DEPS:-$B6_ROOT/deps/$id/thop216}"
[[ "$B6_ROOT" == /* && "$B6_DATA" == /* && "$B6_PYTHON" == /* && -x "$B6_PYTHON" && "$B6_DEPS" == /* ]] || exit 2
export PYTHONPATH="$PWD/ultralytics-main:$B6_DEPS"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$B6_ROOT/cache/$id/ultralytics" MPLCONFIGDIR="$B6_ROOT/cache/$id/matplotlib"
export YOLO_VERBOSE=true NO_ALBUMENTATIONS_UPDATE=1 CUDA_VISIBLE_DEVICES="$B6_DEVICE"
mkdir -p -- "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
unset GITHUB_ACTIONS RUNPOD_POD_ID RANK LOCAL_RANK WORLD_SIZE
exec "$B6_PYTHON" -B -u "$PWD/tools/lcbr_b6_control.py" "$@"
