#!/usr/bin/env bash
# Step 4 (GPUs): UniTR and UniTR+LSS on the nuScenes validation set with the stale camera and LiDAR inputs of step 3.
# Needs the environment of hosts/unitr/setup_env.sh with its UniTR clone at $UNITR, nuScenes at $DATA, and at $W the
# two checkpoints of the UniTR README: unitr_nuscenes.pth (row unitr.yaml) and unitr_lss_nuscenes.pth (row
# unitr+lss.yaml). Probe shards go to $P11_ROOT/unitr/c2/ (UniTR) and $P11_ROOT/unitr/c3/ (UniTR+LSS), the accuracy
# checks of both checkpoints to $P11_ROOT/unitr/acceptance/.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R="${P11_ROOT:-/root/autodl-tmp/paper11}"
PY="${UNITR_PYTHON:-$R/envs/unitr/bin/python}"
BASE_PY="${BASE_PYTHON:-/root/miniconda3/bin/python}"
UNITR="${UNITR:-$R/third_party/UniTR}"
DATA="${DATA:-$R/data/nuscenes}"
W="${W:-$R/weights/unitr}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
BATCH="${BATCH:-4}"
WORKERS="${WORKERS:-6}"
H="$CODE/hosts/unitr"
UDATA=$R/unitr/data
VAR=$R/unitr/variants_unitr_val.pkl
ACC=$R/unitr/acceptance
CK_U=$W/unitr_nuscenes.pth
CK_L=$W/unitr_lss_nuscenes.pth
export P11_ROOT="$R" UNITR UNITR_PY="$PY"
[ -x "$PY" ] || { echo "no UniTR environment at $PY: run bash hosts/unitr/setup_env.sh first"; exit 1; }

# validation infos in OpenPCDet's layout (6,019 keyframes, linked to $DATA)
env PYTHONNOUSERSITE=1 "$PY" "$H/nusc_val_infos.py" --unitr "$UNITR" --data "$DATA" --root "$UDATA"
# accuracy of both checkpoints against the values the UniTR README publishes (skip with ACCEPT=0)
newest_summary() {  # newest metrics_summary.json below UniTR's output folder of one evaluation
  find "$UNITR/output/nuscenes_models/$1" -name metrics_summary.json -printf '%T@ %p\n' | sort -n | tail -n 1 \
    | cut -d' ' -f2-
}
if [ "${ACCEPT:-1}" = 1 ]; then
  bash "$H/run_eval.sh" "$CK_U" "$GPU_A" accept_unitr &
  pid=$!
  bash "$H/run_eval.sh" "$CK_L" "$GPU_B" accept_lss --cfg_file cfgs/nuscenes_models/unitr+lss.yaml
  wait "$pid"
  mkdir -p "$ACC"
  "$BASE_PY" -I "$H/acceptance.py" --out "$ACC/unitr.json" "$(newest_summary unitr/accept_unitr)"
  "$BASE_PY" -I "$H/acceptance_lss.py" --out "$ACC/unitr_lss.json" "$(newest_summary unitr+lss/accept_lss)"
fi
# stale-input variants of every validation keyframe with the arms of step 3 (CPU)
(cd "$R" && env PYTHONNOUSERSITE=1 "$PY" "$H/make_variants_unitr.py" --unitr "$UNITR" --root "$UDATA" --out "$VAR")
# probes of both models, half of the scenes on each GPU; a rerun skips the finished shards
probe() {  # script checkpoint folder part gpu
  (cd "$R" && env CUDA_VISIBLE_DEVICES="$5" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONNOUSERSITE=1 "$PY" "$H/$1" \
     --ckpt "$2" --variants "$VAR" --out "$3" --data "$UDATA" --unitr "$UNITR" --part "$4" --batch "$BATCH" \
     --workers "$WORKERS")
}
probe probe_unitr.py "$CK_U" "$R/unitr/c2" 0/2 "$GPU_A" &
pid=$!
probe probe_unitr.py "$CK_U" "$R/unitr/c2" 1/2 "$GPU_B"
wait "$pid"
probe probe_unitr_lss.py "$CK_L" "$R/unitr/c3" 0/2 "$GPU_A" &
pid=$!
probe probe_unitr_lss.py "$CK_L" "$R/unitr/c3" 1/2 "$GPU_B"
wait "$pid"
echo "scene shards: $(ls "$R"/unitr/c2/*.npz | wc -l) UniTR, $(ls "$R"/unitr/c3/*.npz | wc -l) UniTR+LSS (150 each)"
