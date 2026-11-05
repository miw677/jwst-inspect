#!/bin/bash
#SBATCH --job-name=sph-crater-ladder
#SBATCH --partition=interactive
#SBATCH --time=03:00:00
set -euo pipefail
# Runs the crater ladder's coating calibration (latex cases with gold and oxide spall cutoffs) on one GPU; cases the driver already ran are cache hits. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b>,DT_SPH_SPALL_ATTEMPT=<c>,DT_SPH_CP1B_ATTEMPT=<d> sbatch/run_sph_crater_ladder.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_SPH_MATERIALS_ATTEMPT:?Name the sph_materials_v1 attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt}"
: "${DT_SPH_SPALL_ATTEMPT:?Name the damage_sources_v1 attempt of catalog v3 with the coating spall strengths}"
: "${DT_SPH_CP1B_ATTEMPT:?Name the approved sph_crater_cp1b attempt the substrate is compared with}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=sph_crater_ladder
echo "[sph-crater-ladder] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
