#!/bin/bash
#SBATCH --job-name=g1-24-core-pack
#SBATCH --partition=interactive
#SBATCH --time=01:00:00
set -euo pipefail
# Assembles the JWST core fault pack from the sealed core visual and temporal records. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=4 --mem=32G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_G1_24_CORE_VISUAL_ATTEMPT=<sealed>/attempt,DT_G1_24_CORE_TEMPORAL_ATTEMPT=<sealed>/attempt sbatch/run_g1_24_core_fault_pack_v3.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A Slurm allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the pack attempt with tools/allocate_attempt.py}"
: "${DT_G1_24_CORE_VISUAL_ATTEMPT:?Name the sealed core visual record}"
: "${DT_G1_24_CORE_TEMPORAL_ATTEMPT:?Name the sealed temporal record}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export DT_PACKAGE_ROOT="$PKG"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE=full
export DT_NOTEBOOK_STAGE=g1_24_core_fault_pack_v3
export DT_NOTEBOOK_STUDY=semantics_zones_anomalies
echo "[g1-24-core-pack] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
