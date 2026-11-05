#!/bin/bash
#SBATCH --job-name=inspector-faults-v2
#SBATCH --partition=interactive
set -euo pipefail
# Flies the inspector temporal faults along the recorded JWST and Roman encounters on one GPU slice. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:1 --cpus-per-task=16 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_IF_SOURCES_ATTEMPT=<sources_temporal_v1 attempt> sbatch/run_inspector_faults_v2.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_IF_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt of config/damage/sources_temporal_v1.yaml}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=inspector_faults_v2
# the replay workers integrate one encounter each, so their numerical libraries stay single threaded
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OBS_ENCOUNTER_KERNEL=numba
echo "[inspector-faults-v2] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT sources=$DT_IF_SOURCES_ATTEMPT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} cpus=${SLURM_CPUS_PER_TASK:-unset} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
