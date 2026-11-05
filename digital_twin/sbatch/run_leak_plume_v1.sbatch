#!/bin/bash
#SBATCH --job-name=leak-plume-v1
#SBATCH --partition=interactive
#SBATCH --time=01:00:00
set -euo pipefail
# Runs the inspector leak dynamics in NVIDIA Warp and the free-jet SPARTA DSMC cases on one GPU. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=4 --mem=32G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<leak catalog attempt> sbatch/run_leak_plume_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt of the leak catalog}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=leak_plume_v1
echo "[leak-plume-v1] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
