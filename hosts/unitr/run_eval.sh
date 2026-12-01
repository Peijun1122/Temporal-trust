#!/usr/bin/env bash
# Evaluates UniTR on the nuScenes validation set with UniTR's own tools/test.py (synchronous inputs, the published
# setting) on one GPU with Paper 11's UniTR environment (2026-12-01). Usage:
#   run_eval.sh <checkpoint> <gpu> <tag> [more test.py options]
# The config is UniTR's tools/cfgs/nuscenes_models/unitr.yaml; DATA_PATH points at the OpenPCDet layout that
# nusc_val_infos.py made ($P11_ROOT/unitr/data). Output goes to UniTR's own folder,
# $UNITR/output/nuscenes_models/unitr/<tag>/eval/.../final_result/data/metrics_summary.json, and the log to
# $P11_ROOT/logs/unitr_eval_<tag>_<time>.log. torch 2.6 and later load checkpoints with weights_only=True unless told
# otherwise and OpenPCDet's loader does not pass the flag, so TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 restores the old
# default for this checkpoint. Writes only below P11_ROOT.
set -uo pipefail
[ $# -ge 3 ] || { echo "usage: run_eval.sh <checkpoint> <gpu> <tag> [test.py options]"; exit 2; }
CKPT="$1"; GPU="$2"; TAG="$3"
shift 3
P11_ROOT="${P11_ROOT:-/root/autodl-tmp/paper11}"
UNITR="${UNITR:-$P11_ROOT/third_party/UniTR}"
PY="${UNITR_PY:-$P11_ROOT/envs/unitr/bin/python}"
DATA_ROOT="${DATA_ROOT:-$P11_ROOT/unitr/data}"
BATCH="${BATCH:-4}"
[ -x "$PY" ] || { echo "[!] no UniTR environment at $PY (bash hosts/unitr/setup_env.sh)"; exit 1; }
[ -f "$CKPT" ] || { echo "[!] no checkpoint $CKPT"; exit 1; }
[ -f "$DATA_ROOT/v1.0-trainval/nuscenes_infos_10sweeps_val.pkl" ] \
  || { echo "[!] no validation infos below $DATA_ROOT (nusc_val_infos.py)"; exit 1; }
mkdir -p "$P11_ROOT/logs"
LOG="$P11_ROOT/logs/unitr_eval_${TAG}_$(date +%Y%m%d_%H%M%S).log"
echo "[run_eval] UniTR test.py, checkpoint $CKPT, GPU $GPU, tag $TAG, batch $BATCH; log $LOG"
cd "$UNITR/tools" || exit 1
CUDA_VISIBLE_DEVICES="$GPU" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONNOUSERSITE=1 \
  "$PY" test.py --cfg_file cfgs/nuscenes_models/unitr.yaml --ckpt "$CKPT" --batch_size "$BATCH" --workers 4 \
  --extra_tag "$TAG" "$@" --set DATA_CONFIG.DATA_PATH "$DATA_ROOT" > "$LOG" 2>&1
rc=$?
tail -n 25 "$LOG"
exit $rc
