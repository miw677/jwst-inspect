#!/bin/bash
#SBATCH --job-name=g1-24-fault-pack-v2
#SBATCH --partition=batch
set -euo pipefail
# Assembles fault pack v2 from the stage runs of record. Allocate the attempt first and submit with the measured GPU plan:
#   sbatch --gres=shard:user:2 --cpus-per-task=8 --mem=32G --comment="$(jwst-gpu-plan comment /abs/path/plan.json)" --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_FAULT_PACK_STAGE_ATTEMPTS=<stage list> sbatch/run_g1_24_fault_pack_v2.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_FAULT_PACK_STAGE_ATTEMPTS:?List the stage attempts}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=g1_24_fault_pack_v2
echo "[g1-24-pack-v2] job=$SLURM_JOB_ID mode=$DT_RUN_MODE attempt=$DT_ATTEMPT_ROOT stages=$DT_FAULT_PACK_STAGE_ATTEMPTS gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
