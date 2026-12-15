#!/usr/bin/env bash
# Runs xscripts/x11.py, the launcher of the stages, with a log $P11_ROOT/logs/x11_<STAGE>_<YYYYmmdd_HHMMSS>.log.
#   STAGE=xfreeze bash xscripts/x11.sh                     (foreground; SUPERSEDE="reason" for a new freeze)
#   STAGE=xstamp  [REG=<dir>] bash xscripts/x11.sh         (foreground: RFC 3161 token of the newest registration)
#   STAGE=xprobe  GPUS=0,1 [CELLS=a,b] [PER_GPU=1] bash xscripts/x11.sh    (the DAGr probe cells)
#   STAGE=xcal    [CELLS=a,b] [WORKERS=N] [TAG=t] bash xscripts/x11.sh
#   STAGE=xaudit  [WORKERS=N] [TAG=t] bash xscripts/x11.sh
#   STAGE=xap     [CELLS=a,b] [WORKERS=N] [TAG=t] bash xscripts/x11.sh    (AP before/after the label-free correction)
#   STAGE=xbase   [CELLS=a,b] [WORKERS=N] [TAG=t] bash xscripts/x11.sh    (baselines, oracles, paired tests)
#   STAGE=xgates  [XCAL=<dir>] [XAUDIT=<dir>] [TAG=t] bash xscripts/x11.sh   (foreground)
# Variables become x11.py flags when set: GPUS --gpus, CELLS --cells, PER_GPU --per-gpu, WORKERS --workers, REG --reg,
# XCAL --xcal, XAUDIT --xaudit, TAG --tag, SUPERSEDE --supersede, DRY=1 --dry-run (prints the commands and job lists,
# starts nothing; foreground). Every stage after xstamp needs a registration that verifies against this code (REG
# names one; default the newest) and its time-stamp token SHA256SUMS.tsr; ALLOW_UNSTAMPED=1 runs a stage without the
# token behind a warning. FG=1 runs any stage in the foreground; xprobe, xcal, xaudit, xap and xbase run with nohup
# otherwise, and when such a stage has already ended after 5 s (a refusal, say) the end of its log is printed here.
# Uses the base python (BASE_PYTHON, default /root/miniconda3/bin/python).
set -euo pipefail
export P11_ROOT="${P11_ROOT:-/root/autodl-tmp/paper11}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${BASE_PYTHON:-/root/miniconda3/bin/python}"
STAGE="${STAGE:?set STAGE=xfreeze, xstamp, xprobe, xcal, xaudit, xap, xbase or xgates}"
case "$STAGE" in
  xfreeze|xstamp|xprobe|xcal|xaudit|xap|xbase|xgates) ;;
  *) echo "[!] STAGE=$STAGE is not an x11 stage (xfreeze, xstamp, xprobe, xcal, xaudit, xap, xbase, xgates)" >&2
     exit 1 ;;
esac
case "$P11_ROOT" in
  /root/autodl-tmp/paper11|/root/autodl-tmp/paper11/*) ;;
  *) echo "[!] P11_ROOT=$P11_ROOT is not under /root/autodl-tmp/paper11; refusing" >&2; exit 1 ;;
esac
[ -x "$PY" ] || { echo "[!] no base python at $PY (set BASE_PYTHON)" >&2; exit 1; }
mkdir -p "$P11_ROOT/logs"
LOG="$P11_ROOT/logs/x11_${STAGE}_$(date +%Y%m%d_%H%M%S).log"
args=("$STAGE")
[ -n "${GPUS:-}" ] && args+=(--gpus "$GPUS")
[ -n "${CELLS:-}" ] && args+=(--cells "$CELLS")
[ -n "${PER_GPU:-}" ] && args+=(--per-gpu "$PER_GPU")
[ -n "${WORKERS:-}" ] && args+=(--workers "$WORKERS")
[ -n "${REG:-}" ] && args+=(--reg "$REG")
[ -n "${XCAL:-}" ] && args+=(--xcal "$XCAL")
[ -n "${XAUDIT:-}" ] && args+=(--xaudit "$XAUDIT")
[ -n "${TAG:-}" ] && args+=(--tag "$TAG")
[ -n "${SUPERSEDE:-}" ] && args+=(--supersede "$SUPERSEDE")
[ "${DRY:-0}" = "1" ] && args+=(--dry-run)
fg="${FG:-0}"
case "$STAGE" in
  xfreeze|xstamp|xgates) fg=1 ;;
esac
[ "${DRY:-0}" = "1" ] && fg=1
if [ "$fg" = "1" ]; then
  "$PY" "$CODE/xscripts/x11.py" "${args[@]}" 2>&1 | tee "$LOG"
  exit "${PIPESTATUS[0]}"
fi
nohup "$PY" "$CODE/xscripts/x11.py" "${args[@]}" > "$LOG" 2>&1 &
pid=$!
echo "started $STAGE (pid $pid); log: $LOG"
# x11.py refuses within a second or two when something is missing (registration, token, cell, GPU list); show that
# here instead of only in the log.
sleep 5
if kill -0 "$pid" 2>/dev/null; then
  echo "follow it with: tail -f $LOG"
  exit 0
fi
rc=0
wait "$pid" || rc=$?
if [ "$rc" = "0" ]; then
  echo "$STAGE finished within 5 s (exit 0); end of the log:"
else
  echo "[!] $STAGE stopped within 5 s (exit $rc); end of the log:"
fi
tail -n 30 "$LOG"
exit "$rc"
