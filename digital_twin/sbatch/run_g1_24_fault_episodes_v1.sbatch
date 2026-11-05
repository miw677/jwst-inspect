#!/bin/bash
#SBATCH --job-name=g1-24-fault-episodes
#SBATCH --partition=batch
set -euo pipefail
# One job replays every planned unit for every target. Allocate the attempt first, size the workers from the measured ladder and submit with the GPU plan:
#   sbatch --gres=shard:6 --cpus-per-task=32 --mem=96G --comment="$(jwst-gpu-plan comment /abs/path/plan.json)" --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_FAULT_WORKERS=<workers> sbatch/run_g1_24_fault_episodes_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=g1_24_fault_episodes_v1
echo "[g1-24-episodes] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT workers=${DT_FAULT_WORKERS:-default} cpus=${SLURM_CPUS_PER_TASK:-none} gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
