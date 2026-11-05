#!/bin/bash
#SBATCH --job-name=g1-24-core-visual-v4
#SBATCH --partition=interactive
#SBATCH --time=03:00:00
set -euo pipefail
# Renders and measures the visual core of the JWST fault pack on the pinned JWST scene with the anomaly scenes v3 damage re-based onto it, with Kit capture steps inside this allocation. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=16 --mem=96G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<sealed>,DT_TEAR_ENERGY_MAP_ATTEMPT=<sealed>,DT_CORE_PREVIOUS_VISUAL_ATTEMPT=<sealed> sbatch/run_g1_24_core_visual_v4.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the sealed damage sources record}"
: "${DT_TEAR_ENERGY_MAP_ATTEMPT:?Name the sealed tear energy map record}"
: "${DT_CORE_PREVIOUS_VISUAL_ATTEMPT:?Name the sealed scene v2 visual core record}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export DT_PACKAGE_ROOT="$PKG"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=g1_24_core_visual_v4
echo "[g1-24-core-visual-v4] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
