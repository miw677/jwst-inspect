#!/bin/bash
#SBATCH --job-name=fault-pack-walkthrough
#SBATCH --partition=interactive
#SBATCH --time=00:30:00
set -euo pipefail
# Runs the fault pack v2 walkthrough on one slice: it reads the pipeline, the stage cards and the preview manifests, verifies every linked run, and reruns no stage. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:1 --cpus-per-task=4 --mem=16G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_RUN_MODE=<full|test>,DT_WALKTHROUGH_TARGET=<target> sbatch/run_fault_pack_v2_walkthrough.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=fault_pack_v2_walkthrough
echo "[fault-pack-walkthrough] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE target=${DT_WALKTHROUGH_TARGET:-jwst} gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
