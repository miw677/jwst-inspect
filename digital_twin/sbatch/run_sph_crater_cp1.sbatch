#!/bin/bash
#SBATCH --job-name=sph-crater-cp1
#SBATCH --partition=interactive
# the interactive partition's default limit is one hour, which cancelled the first full run at 98 percent of one case
#SBATCH --time=12:00:00
set -euo pipefail
# Runs the CP1 hydrocode impacts (planar verification, test-condition ladder, C3 energy) on one GPU. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:admin:<n> --cpus-per-task=8 --mem=96G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b> sbatch/run_sph_crater_cp1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_SPH_MATERIALS_ATTEMPT:?Name the sph_materials_v1 attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=sph_crater_cp1
echo "[sph-crater-cp1] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
