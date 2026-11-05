#!/bin/bash
#SBATCH --job-name=tear-energy-map-v1
#SBATCH --partition=interactive
#SBATCH --time=02:00:00
set -euo pipefail
# Maps each impact-energy band to the sunshield tear it leaves: Griffith margins and peridynamic runs on one GPU in NVIDIA Warp. Allocate the attempt first:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:<type>:<n> --cpus-per-task=8 --mem=32G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b>,DT_PERFORATION_ATTEMPT=<c> sbatch/run_tear_energy_map_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_SPH_MATERIALS_ATTEMPT:?Name the sph_materials_v1 attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt}"
: "${DT_PERFORATION_ATTEMPT:?Name the anomaly_scene_perforation_v2 run of record whose holes the map reads}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export DT_PACKAGE_ROOT="$PKG"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=tear_energy_map_v1
echo "[tear-energy-map-v1] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
