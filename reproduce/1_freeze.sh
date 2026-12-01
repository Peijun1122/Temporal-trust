#!/usr/bin/env bash
# Step 1 (CPU): freeze the criteria (config/xcal_criteria.yaml) and the analysis code in a registration below
# $P11_ROOT/explore/registration, then time-stamp it (RFC 3161, needs network access). Every later stage checks the
# newest registration against the code; without the time stamp, run the later steps with ALLOW_UNSTAMPED=1. The
# registrations restored from the data archives stay in place for comparison and the new one supersedes them;
# SUPERSEDE="<reason>" sets the reason recorded with it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if ls "${P11_ROOT:-/root/autodl-tmp/paper11}"/explore/registration/xcal_* > /dev/null 2>&1; then
  export SUPERSEDE="${SUPERSEDE:-freeze of this code tree for a reproduction run}"
fi
STAGE=xfreeze bash xscripts/x11.sh
STAGE=xstamp bash xscripts/x11.sh
