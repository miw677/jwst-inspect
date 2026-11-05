#!/usr/bin/env bash
# Non-administrator reproduction drill (admin-executed infrastructure verification, not member evidence):
# copy the release tree to scratch, hand it to the unprivileged dtdrill account, run the notebook end to
# end through Slurm from a clean kernel, then compare deterministic artifacts against the reference run
# and write reviews/reproduction_drill.json. Run as apmc5: assets/drill/run_drill.sh <reference_run_id>
set -euo pipefail
REF_RUN_ID="$1"
SRC="${DT_P1_P1_ROOT:-/data/groups/digital_twin/phase_1_week_1_2}"
DRILL_ROOT="${DRILL_ROOT:-/data/scratch/phase1_drill}"
DRILL_USER="${DRILL_USER:-dtdrill}"
PY=/data/shared/env/miniforge3/envs/jwst-dt/bin

echo "drill: staging a clean copy of the release tree at ${DRILL_ROOT} for ${DRILL_USER}"
sudo rm -rf "${DRILL_ROOT}"
sudo mkdir -p "${DRILL_ROOT}" "/data/scratch/${DRILL_USER}/logs"
sudo rsync -a --exclude "outputs/phase1_artifact_bundle_*" "${SRC}/" "${DRILL_ROOT}/"
sudo chown -R "${DRILL_USER}:${DRILL_USER}" "${DRILL_ROOT}" "/data/scratch/${DRILL_USER}"

echo "drill: submitting the notebook as ${DRILL_USER} (no MLflow credentials by design; the drill proves paths, environment, and determinism)"
JOB_ID=$(sudo -u "${DRILL_USER}" bash -c "cd '${DRILL_ROOT}' && DT_P1_P1_ROOT='${DRILL_ROOT}' DT_P1_RUN_MODE=full sbatch --parsable --export=ALL,DT_P1_P1_ROOT='${DRILL_ROOT}',DT_P1_RUN_MODE=full run_full.sbatch")
echo "drill: job ${JOB_ID} submitted; log /data/scratch/${DRILL_USER}/logs/p1_full_${JOB_ID}.log"
echo "drill: watch it with: squeue -j ${JOB_ID}; then run assets/drill/compare_drill.py '${SRC}' '${DRILL_ROOT}' '${REF_RUN_ID}' '${DRILL_USER}' '${JOB_ID}'"
