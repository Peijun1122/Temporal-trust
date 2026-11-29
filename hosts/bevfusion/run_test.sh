#!/usr/bin/env bash
# Runs mmdetection3d's tools/test.py for one BEVFusion config on one GPU with Paper 11's BEVFusion environment
# (analysis C, 2026-11-29). Usage:
#   run_test.sh <name> <config, relative to the clone> <checkpoint> <gpu> <work dir> [--cfg-options items ...]
# Output also goes to <work dir>/test.log. torch 2.6 and later load checkpoints with weights_only=True unless told
# otherwise and mmengine 0.10's loader does not pass the flag, so TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 restores the old
# default for these openmmlab checkpoints. Writes only below the work dir.
set -uo pipefail
[ $# -ge 5 ] || { echo "usage: run_test.sh <name> <config> <ckpt> <gpu> <work_dir> [cfg options ...]"; exit 2; }
NAME=$1; CFG=$2; CKPT=$3; GPU=$4; WORK=$5
shift 5
P11_ROOT="${P11_ROOT:-/root/autodl-tmp/paper11}"
ENV_DIR="${ENV_DIR:-$P11_ROOT/envs/bevfusion}"
MM3D="${MM3D:-$P11_ROOT/third_party/mmdetection3d}"
PY="$ENV_DIR/bin/python"
[ -f "$ENV_DIR/P11_BEVFUSION_ENV" ] || { echo "[!] $ENV_DIR is not a finished BEVFusion environment (setup_env.sh)"; exit 1; }
[ -f "$CKPT" ] || { echo "[!] no checkpoint $CKPT"; exit 1; }
case "$WORK" in "$P11_ROOT"/*) ;; *) echo "[!] the work dir must lie below $P11_ROOT"; exit 1 ;; esac
mkdir -p "$WORK" || exit 1
cd "$MM3D" || exit 1
[ $# -gt 0 ] && set -- --cfg-options "$@"
echo "== $(date '+%F %T') $NAME: $CFG with $CKPT on GPU $GPU -> $WORK $*" | tee "$WORK/test.log"
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$MM3D" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  "$PY" tools/test.py "$CFG" "$CKPT" --work-dir "$WORK" "$@" 2>&1 | tee -a "$WORK/test.log"
rc=${PIPESTATUS[0]}
echo "== $(date '+%F %T') $NAME: exit code $rc" | tee -a "$WORK/test.log"
exit "$rc"
