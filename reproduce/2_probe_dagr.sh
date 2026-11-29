#!/usr/bin/env bash
# Step 2 (GPU): frame probe of DAGr on the DSEC-Det test recordings (cell x_dagr_dsec of config/explore.yaml),
# one shard per recording in $P11_ROOT/explore/dumps/x_dagr_dsec/. Needs the environment and checkpoint of
# hosts/dagr/setup_env.sh and DSEC at /root/autodl-tmp/DSEC. The probe outputs of the other detectors are in the
# released data archive.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STAGE=xprobe CELLS=x_dagr_dsec GPUS="${GPUS:-0}" PER_GPU=1 FG=1 bash xscripts/x11.sh
