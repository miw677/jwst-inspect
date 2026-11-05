#!/bin/bash
#SBATCH --job-name=g1-24-core-episodes
#SBATCH --partition=batch
set -euo pipefail
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate with experiment g1_24_core_fault_episodes_v1}"
: "${DT_FAULT_GRAVITY_SOURCE:?Set the accessible EGM96 input directory matching the encounter pins}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE=full
export DT_FAULT_TARGETS=jwst
export DT_NOTEBOOK_STAGE=g1_24_fault_episodes_v1
export DT_NOTEBOOK_STUDY=semantics_zones_anomalies
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
