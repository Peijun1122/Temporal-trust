#!/usr/bin/env bash
# Paper 11 entry point on the server. Runs scripts/p11.py in the background with a log under $P11_ROOT/logs.
#   STAGE=check    bash scripts/p11.sh                         (foreground, about a minute)
#   STAGE=try      GPUS=0 bash scripts/p11.sh                  (before the registration: sync-only try, one recording)
#   STAGE=phase0   GPUS=0 bash scripts/p11.sh                  (count-only runs, sync replicates, event density)
#   STAGE=manifest WHAT=phase2 bash scripts/p11.sh             (foreground; WHAT=dagr before the blind DAGr probe)
#   STAGE=train    GPUS=0,1 TRAIN=era_pku_ft SEEDS=0,1,2 bash scripts/p11.sh   (after the registration)
#                  TRAIN: era_pku_ft | faod_pku_ts_ft | cafr_pku | cafr_dsecdet_ft | era_dsec_hr_ft; TRAIN_ARGS="..."
#   STAGE=accept   GPUS=0 CELLS=era_pku_ft,era_pku_ft_s1 bash scripts/p11.sh
#   STAGE=try_full GPUS=0 CELLS=phase2 bash scripts/p11.sh     (after the registration and the acceptance)
#   STAGE=pilot    GPUS=0 bash scripts/p11.sh
#   STAGE=probe    GPUS=0 CELLS=core bash scripts/p11.sh       (CELLS: core | all | phase1..phase4 | a,b,c; PER_GPU=2)
#   STAGE=convert  bash scripts/p11.sh                         (DSEC-Det labels in FRN's CSV form, CPU)
#   STAGE=density  [CELLS=era_pku_s0] bash scripts/p11.sh      (event density of count cells, CPU)
#   STAGE=latency  GPUS=0 [RECS=a,b] bash scripts/p11.sh       (gate C timing on one idle card)
#   STAGE=analyze  TAG=main bash scripts/p11.sh
#   STAGE=simulate INTRINSICS=/path/cam_to_cam.yaml bash scripts/p11.sh
# GPUS is required for every stage that uses a card: name a card that no other job uses. FG=1 runs any stage in
# the foreground. Nothing here shuts the machine down.
set -euo pipefail
export P11_ROOT="${P11_ROOT:-/root/autodl-tmp/paper11}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${BASE_PYTHON:-/root/miniconda3/bin/python}"
STAGE="${STAGE:?set STAGE=check, try, try_full, phase0, pilot, probe, train, accept, convert, density, latency, manifest, analyze or simulate}"
case "$P11_ROOT" in
  /root/autodl-tmp/paper11|/root/autodl-tmp/paper11/*) ;;
  *) echo "[!] P11_ROOT=$P11_ROOT is not under /root/autodl-tmp/paper11; refusing" >&2; exit 1 ;;
esac
mkdir -p "$P11_ROOT/logs"
LOG="$P11_ROOT/logs/p11_${STAGE}_$(date +%Y%m%d_%H%M%S).log"
args=("$STAGE")
[ -n "${GPUS:-}" ] && args+=(--gpus "$GPUS")
[ -n "${CELLS:-}" ] && args+=(--cells "$CELLS")
[ -n "${PER_GPU:-}" ] && args+=(--per-gpu "$PER_GPU")
[ -n "${TAG:-}" ] && args+=(--tag "$TAG")
[ -n "${B:-}" ] && args+=(--B "$B")
[ -n "${TRAIN:-}" ] && args+=(--train "$TRAIN")
[ -n "${SEEDS:-}" ] && args+=(--seeds "$SEEDS")
[ -n "${TRAIN_ARGS:-}" ] && args+=(--train-args "$TRAIN_ARGS")
[ -n "${WHAT:-}" ] && args+=(--what "$WHAT")
[ -n "${RECS:-}" ] && args+=(--recs "$RECS")
[ -n "${INTRINSICS:-}" ] && args+=(--intrinsics "$INTRINSICS")
if [ "$STAGE" = "check" ] || [ "$STAGE" = "manifest" ] || [ "${FG:-0}" = "1" ]; then
  "$PY" "$CODE/scripts/p11.py" "${args[@]}" 2>&1 | tee "$LOG"
  exit "${PIPESTATUS[0]}"
fi
nohup "$PY" "$CODE/scripts/p11.py" "${args[@]}" > "$LOG" 2>&1 &
echo "started $STAGE (pid $!); log: $LOG"
echo "follow it with: tail -f $LOG"
