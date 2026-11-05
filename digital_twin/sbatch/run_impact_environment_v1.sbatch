#!/bin/bash
#SBATCH --job-name=impact-env-v1
#SBATCH --partition=interactive
#SBATCH --time=01:00:00
set -euo pipefail
# Samples the meteoroid impact environment of each target on one GPU and gates the JWST rate against the recorded impacts. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=4 --mem=16G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<a> sbatch/run_impact_environment_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt of config/damage/sources_environment_v1.yaml}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=impact_environment_v1
echo "[impact-env-v1] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT sources=$DT_DAMAGE_SOURCES_ATTEMPT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
