#!/usr/bin/env bash
# Step 1 (CPU): freeze the criteria (config/xcal_criteria.yaml) and the analysis code in a registration below
# $P11_ROOT/explore/registration, then time-stamp it (RFC 3161, needs network access). Every later stage checks the
# newest registration against the code; without the time stamp, run the later steps with ALLOW_UNSTAMPED=1. A second
# freeze needs SUPERSEDE="<reason>".
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STAGE=xfreeze bash xscripts/x11.sh
STAGE=xstamp bash xscripts/x11.sh
