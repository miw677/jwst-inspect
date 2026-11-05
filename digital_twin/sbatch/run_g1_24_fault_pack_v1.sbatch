#!/bin/bash
#SBATCH --job-name=g1-24-fault-pack
#SBATCH --partition=batch
set -euo pipefail
# Assembles the fault pack from the variant and episode runs. Allocate the attempt first and submit with the measured GPU plan:
#   sbatch --gres=shard:2 --cpus-per-task=8 --mem=48G --comment="$(jwst-gpu-plan comment /abs/path/plan.json)" --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_FAULT_VARIANT_ATTEMPTS=<list>,DT_FAULT_EPISODE_ATTEMPT=<episodes attempt> sbatch/run_g1_24_fault_pack_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_FAULT_VARIANT_ATTEMPTS:?List the variant attempts}"
: "${DT_FAULT_EPISODE_ATTEMPT:?Name the episode attempt}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=g1_24_fault_pack_v1
echo "[g1-24-pack] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT variants=$DT_FAULT_VARIANT_ATTEMPTS episodes=$DT_FAULT_EPISODE_ATTEMPT gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
