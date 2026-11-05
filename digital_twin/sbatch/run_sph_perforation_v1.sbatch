#!/bin/bash
#SBATCH --job-name=sph-perforation-v1
#SBATCH --partition=interactive
#SBATCH --time=03:00:00
set -euo pipefail
# Runs the Kapton film perforation cases against the Neish-Kibe and Kent holes on one GPU; cases the driver already ran are cache hits. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b> sbatch/run_sph_perforation_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_SPH_MATERIALS_ATTEMPT:?Name the sph_materials_v1 attempt of catalog v2}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=sph_perforation_v1
echo "[sph-perforation-v1] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
