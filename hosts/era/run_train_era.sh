#!/usr/bin/env bash
# Starts the ERA-Det dropout fine-tune (train_era_dropout.py) on one GPU with the base environment; ERA-Flex is
# imported read-only from ERA_ROOT and every output lies below P11_ROOT. The log goes to
# $P11_ROOT/logs/train_era_<entry>_s<seed>_<time>_<pid>.log.
#
#   GPUS=0 bash run_train_era.sh --entry era_pku_ft --seed 0
#   GPUS=0 bash run_train_era.sh --entry era_pku_ft --seed 0 --export-only     (export a finished run again)
#
# Every argument goes to train_era_dropout.py (its --help lists them). Variables [defaults]: GPUS (one GPU id that
# no other job uses; required), P11_ROOT [/root/autodl-tmp/paper11], ERA_ROOT [/root/ERA-Flex], BASE_PY
# [/root/miniconda3/bin/python]. Only the GPU of GPUS is visible, so --gpu stays 0. The script refuses to start while
# registration.frozen is false in config/analysis.yaml: training follows the OSF registration. It never shuts the
# machine down.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P11_CODE="$(cd "$HERE/../.." && pwd)"
export P11_ROOT="${P11_ROOT:-/root/autodl-tmp/paper11}"
export ERA_ROOT="${ERA_ROOT:-/root/ERA-Flex}"
BASE_PY="${BASE_PY:-/root/miniconda3/bin/python}"
GPUS="${GPUS:-}"
LOGS="$P11_ROOT/logs"
unset P11_LOCAL_TEST   # with it set, p11.guard would not check where it writes

die() { echo "[!] $*"; exit 1; }

case "$GPUS" in
  ""|*[!0-9]*) die "GPUS=$GPUS: name one GPU id that no other job uses (GPUS=0 bash $0 --entry era_pku_ft --seed 0)" ;;
esac
[ -x "$BASE_PY" ] || die "no base python at $BASE_PY (BASE_PY)"
[ -f "$ERA_ROOT/train.py" ] || die "no ERA-Flex at $ERA_ROOT (ERA_ROOT)"

# registration gate: training follows the frozen OSF registration (scripts/p11.py applies the same rule)
frozen="$("$BASE_PY" -I -c 'import sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    reg = (yaml.safe_load(f) or {}).get("registration") or {}
print("yes" if reg.get("frozen") is True else "no")' "$P11_CODE/config/analysis.yaml")" \
  || die "cannot read registration.frozen from $P11_CODE/config/analysis.yaml"
export_only=0
for a in "$@"; do [ "$a" = "--export-only" ] && export_only=1; done
if [ "$frozen" != "yes" ] && [ "$export_only" = 0 ]; then
  die "registration.frozen is false in config/analysis.yaml: the dropout fine-tunes start after the OSF registration"
fi

# the log is named after the entry and the seed (--entry NAME / --entry=NAME, --seed S / --seed=S)
entry=era
seed=x
prev=""
for a in "$@"; do
  [ "$prev" = "--entry" ] && entry="$a"
  [ "$prev" = "--seed" ] && seed="$a"
  case "$a" in --entry=*) entry="${a#--entry=}" ;; --seed=*) seed="${a#--seed=}" ;; esac
  prev="$a"
done
entry="${entry//[^A-Za-z0-9_.-]/_}"
seed="${seed//[^A-Za-z0-9_.-]/_}"
LOG="$LOGS/train_era_${entry}_s${seed}_$(date +%Y%m%d_%H%M%S)_$$.log"
"$BASE_PY" -I -B -c 'import sys
sys.path.insert(0, sys.argv[1])
from p11 import guard
guard.makedirs(sys.argv[2])
guard.check_write(sys.argv[3])' "$P11_CODE" "$LOGS" "$LOG" || die "p11.guard refuses $LOG (P11_ROOT=$P11_ROOT)"

export CUDA_VISIBLE_DEVICES="$GPUS"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # Lightning checkpoints hold more than tensors (as ERA-Flex's env.sh)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1   # no byte code written into ERA-Flex
cd "$ERA_ROOT" || die "cannot enter $ERA_ROOT"   # ERA-Flex's relative paths resolve as in its own runs
echo "== $(date '+%F %T') ERA-Det dropout fine-tune on GPU $GPUS with $BASE_PY; log $LOG"
"$BASE_PY" "$HERE/train_era_dropout.py" "$@" >> "$LOG" 2>&1
rc=$?
echo "== $(date '+%F %T') exit code $rc; last lines of $LOG:"
tail -n 5 "$LOG" | sed 's/^/   /'
exit $rc
