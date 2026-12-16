#!/usr/bin/env bash
# Step 5 (CPU): every analysis of the paper on the probe outputs of the released archives (or of steps 2 to 4)
# extracted into $P11_ROOT, checked against the registration of step 1. Each analysis writes
# $P11_ROOT/explore/results/<analysis>_<time>/ with a json and a markdown summary. The BEVFusion and UniTR analyses
# compute the nuScenes metrics with the environments of hosts/bevfusion/setup_env.sh and hosts/unitr/setup_env.sh and
# the nuScenes validation annotations. A failed analysis is named at the end; the others still run.
set -uo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CODE"
R="${P11_ROOT:-/root/autodl-tmp/paper11}"
PY="${BASE_PYTHON:-/root/miniconda3/bin/python}"
BEV_PY="${BEV_PYTHON:-$R/envs/bevfusion/bin/python}"
UNITR_PY="${UNITR_PYTHON:-$R/envs/unitr/bin/python}"
UNITR="${UNITR:-$R/third_party/UniTR}"
DATA="${DATA:-$R/data/nuscenes}"
WORKERS="${WORKERS:-24}"
UNITR_WORKERS="${UNITR_WORKERS:-6}"
FAILED=()
step() { echo "== $*"; "$@" || FAILED+=("$*"); }
newest() { ls -td "$R"/explore/results/"$1"_* 2> /dev/null | head -n 1; }

# temporal trust, internal delay and correction of every analysis cell, timing audit, the pilot gates
for s in xcal xaudit xap xbase; do
  step env STAGE="$s" WORKERS="$WORKERS" FG=1 bash xscripts/x11.sh
done
step env STAGE=xgates bash xscripts/x11.sh
# confirmatory round (criteria block confirm_v3)
step "$PY" xscripts/xconfirm_run.py --xcal "$(newest xcal)" --xbase "$(newest xbase)"
# trust law (law_v1): fit on PKU-DAVIS-SOD, test on DSEC-Det, seed replication
REG=$(ls -td "$R"/explore/registration/xcal_* | head -n 1)
step env P11_ROOT="$R" "$PY" xscripts/xlaw_run.py --workers "$WORKERS" --registration "$REG"
# BEVFusion: c1_v1 (frozen before the probes) and c1_v2 (radius 2 m + 1.2 |v| age, speed bins); radius sensitivity
C1="${C1:-$(ls -td "$R"/bevfusion/c1* 2> /dev/null | head -n 1)}"
for block in c1_v1 c1_v2; do
  step env PYTHONPATH="$CODE" PYTHONNOUSERSITE=1 "$BEV_PY" xscripts/xc1_run.py --block "$block" --fusion "$C1/fusion" \
    --lidar "$C1/lidar" --registration "$REG" --data "$DATA"
done
step env P11_ROOT="$R" PYTHONNOUSERSITE=1 "$PY" xscripts/xc1_sens_run.py --block c1_sens_v2 --fusion "$C1/fusion" \
  --lidar "$C1/lidar" --registration "$REG"
# UniTR under the stale inputs of c1_v2 (c2_unitr) and UniTR+LSS against UniTR (c3_unitr_lss); the accuracy check of
# each checkpoint is reported next to the results
C2="${C2:-$(ls -td "$R"/unitr/c2* 2> /dev/null | head -n 1)}"
C3="${C3:-$(ls -td "$R"/unitr/c3* 2> /dev/null | head -n 1)}"
A2=$(ls -t "$R"/unitr/acceptance/unitr.json "$R"/unitr/v18a_*/acceptance.json 2> /dev/null | head -n 1)
A3=$(ls -t "$R"/unitr/acceptance/unitr_lss.json "$R"/unitr/v19_*/acceptance.json 2> /dev/null | head -n 1)
step env PYTHONPATH="$CODE" PYTHONNOUSERSITE=1 "$UNITR_PY" xscripts/xc2_run.py --block c2_unitr --shards "$C2" \
  --registration "$REG" --workers "$UNITR_WORKERS" --data "$DATA" --unitr "$UNITR" ${A2:+--acceptance "$A2"}
step env PYTHONPATH="$CODE" PYTHONNOUSERSITE=1 "$UNITR_PY" xscripts/xc3_run.py --block c3_unitr_lss --shards "$C3" \
  --base "$C2" --registration "$REG" --workers "$UNITR_WORKERS" --data "$DATA" --unitr "$UNITR" \
  ${A3:+--acceptance "$A3"}
# compensation against trust, sensitivity of the trust rule and precision of the label-free trust, from the results above
step "$PY" scripts/derived_results.py --results "$R/explore/results"
if [ ${#FAILED[@]} -gt 0 ]; then
  printf '[!] failed: %s\n' "${FAILED[@]}"
  exit 1
fi
echo "all analyses written below $R/explore/results"
