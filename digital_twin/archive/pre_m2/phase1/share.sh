#!/usr/bin/env bash
# Open the validated Phase 1 folder to the Digital Twin team group (read-only); run as apmc5 after the release run is approved.
set -euo pipefail
SRC="/data/groups/digital_twin/phase_1_week_1_2"
chgrp -R jwst-digital_twin "$SRC"
chmod -R g+rX "$SRC"
chmod 750 "$SRC"
echo "shared read-only with group jwst-digital_twin; members rerun interactively on the shared jwst-dt kernel (single-GPU profile) with DT_P1_P1_ROOT pointing at a folder they own, then run src/package_run.py"
