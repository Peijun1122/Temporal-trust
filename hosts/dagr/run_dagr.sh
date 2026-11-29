#!/usr/bin/env bash
# Starts probe_dagr.py with Paper 11's DAGr environment on one GPU and keeps its log in
# $P11_ROOT/logs/dagr_<cell>_<time>_<pid>.log.
#
# The cell dagr_dsec runs through scripts/p11.sh (arguments of config/cells.yaml), and only after
# $P11_ROOT/registration/blind_manifest_dagr_dsec.json exists and verifies. A manual run uses a scratch cell and root
# and also waits for that manifest:
#   GPUS=0 bash run_dagr.sh --cell dagr_try --ckpt /root/autodl-tmp/paper11/weights/dagr/dagr_s_50.pth \
#       --data /root/autodl-tmp/DSEC --out /root/autodl-tmp/paper11/try --max-recs 1 --stride 20 --dets
# Phase 0 counts need no GPU and no torch: GPUS=none with --count-only runs the base python, which only reads the
# labels (nothing is installed into it).
#
# Every argument goes to probe_dagr.py (its --help lists them). Variables [defaults]: GPUS [0] (one GPU id, or none
# with --count-only), P11_ROOT [/root/autodl-tmp/paper11], DAGR_PY [$P11_ROOT/envs/dagr/bin/python], BASE_PY
# [/root/miniconda3/bin/python], EXT [$P11_ROOT/ext: the clones of setup_env.sh]. Only the GPU of GPUS is visible, so
# the probe's --gpu stays 0.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P11_CODE="$(cd "$HERE/../.." && pwd)"
export P11_ROOT="${P11_ROOT:-/root/autodl-tmp/paper11}"
EXT="${EXT:-$P11_ROOT/ext}"
DAGR_PY="${DAGR_PY:-$P11_ROOT/envs/dagr/bin/python}"
BASE_PY="${BASE_PY:-/root/miniconda3/bin/python}"
GPUS="${GPUS:-0}"
LOGS="$P11_ROOT/logs"
unset P11_LOCAL_TEST   # with it set, p11.guard would not check where it writes

die() { echo "[!] $*"; exit 1; }

count_only=0
for a in "$@"; do [ "$a" = "--count-only" ] && count_only=1; done
if [ "$GPUS" = "none" ]; then
  [ "$count_only" = 1 ] || die "GPUS=none runs only with --count-only"
  PY="$BASE_PY"
  [ -x "$PY" ] || die "no base python at $PY (BASE_PY)"
else
  case "$GPUS" in
    ""|*[!0-9]*) die "GPUS=$GPUS: one GPU id per run, or none with --count-only" ;;
  esac
  PY="$DAGR_PY"
  [ -x "$PY" ] && [ -f "$P11_ROOT/envs/dagr/P11_DAGR_ENV" ] \
    || die "no finished DAGr environment at $P11_ROOT/envs/dagr: bash $HERE/setup_env.sh"
fi

# the log is named after the cell (--cell NAME or --cell=NAME)
cell=dagr_probe
prev=""
for a in "$@"; do
  [ "$prev" = "--cell" ] && cell="$a"
  case "$a" in --cell=*) cell="${a#--cell=}" ;; esac
  prev="$a"
done
cell="${cell//[^A-Za-z0-9_.-]/_}"
LOG="$LOGS/dagr_${cell}_$(date +%Y%m%d_%H%M%S)_$$.log"
"$PY" -I -B -c 'import sys
sys.path.insert(0, sys.argv[1])
from p11 import guard
guard.makedirs(sys.argv[2])
guard.check_write(sys.argv[3])' "$P11_CODE" "$LOGS" "$LOG" || die "p11.guard refuses $LOG (P11_ROOT=$P11_ROOT)"

if [ "$GPUS" = "none" ]; then
  export CUDA_VISIBLE_DEVICES=""
else
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH   # nothing but the three pinned clones
export PYTHONPATH="$EXT/dagr/src:$EXT/dsec-det/src:$EXT/YOLOX"
echo "== $(date '+%F %T') DAGr probe on GPU ${GPUS} with $PY; log $LOG"
"$PY" "$HERE/probe_dagr.py" "$@" >> "$LOG" 2>&1
rc=$?
echo "== $(date '+%F %T') exit code $rc; last lines of $LOG:"
tail -n 5 "$LOG" | sed 's/^/   /'
exit $rc
