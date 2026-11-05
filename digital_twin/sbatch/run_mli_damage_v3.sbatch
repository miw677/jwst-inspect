#!/bin/bash
#SBATCH --job-name=mli-damage-v3
#SBATCH --partition=interactive
#SBATCH --time=01:00:00
set -euo pipefail
# Runs MLI v3 (outer-layer physics plus the empirical Bay 5 depth chain, pre-registered gates) on one GPU with CuPy. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=4 --mem=32G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<damage_sources_v1 attempt>,DT_MLI_V3_PREREG_COMMIT=<commit> sbatch/run_mli_damage_v3.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt carrying the Neish-Kibe equation 1 and Bay 5 facts}"
: "${DT_MLI_V3_PREREG_COMMIT:?Name the MLI v3 pre-registration commit}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_PACKAGE_ROOT="$PKG"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=mli_damage_v3
echo "[mli-damage-v3] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT sources=$DT_DAMAGE_SOURCES_ATTEMPT prereg=$DT_MLI_V3_PREREG_COMMIT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) budget_mib=$(jwst-gpu-budget --mib 2>/dev/null || echo unknown)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
