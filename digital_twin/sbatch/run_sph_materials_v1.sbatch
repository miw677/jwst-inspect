#!/bin/bash
#SBATCH --job-name=sph-materials
#SBATCH --partition=interactive
set -euo pipefail
# Builds the SPH material models of the mirror crater runs from public shock data (checkpoint CP1 inputs). Allocate the attempt first:
#   srun -p interactive --gres=shard:1 --cpus-per-task=4 --mem=16G --export=ALL,DT_ATTEMPT_ROOT=<attempt> bash sbatch/run_sph_materials_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=sph_materials_v1
echo "[sph-materials] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
