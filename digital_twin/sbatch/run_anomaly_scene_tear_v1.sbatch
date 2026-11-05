#!/bin/bash
#SBATCH --job-name=anomaly-scene-tear-v1
#SBATCH --partition=interactive
set -euo pipefail
# Re-solves the pd_tear_v1 film for the recorded and the rip-stop-arrested tear, cuts both through sunshield layer 1 over the pinned target, renders healthy and torn states with RTX path tracing as steps of this allocation and measures observability per capture and channel.
# Allocate the attempt first, then submit on the team card with an explicit time limit:
#   ROOT=$(python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment anomaly_scene_tear_v1 | tail -1)
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:4 --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE=test,DT_TEAR_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b>,DT_SPH_MATERIALS_ATTEMPT=<c> sbatch/run_anomaly_scene_tear_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_TEAR_ATTEMPT:?Name the pd_tear_v1 attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt the tear run read}"
: "${DT_SPH_MATERIALS_ATTEMPT:?Name the sph_materials_v1 attempt the tear run read}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=anomaly_scene_tear_v1
echo "[anomaly-scene-tear-v1] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) budget=$(jwst-gpu-budget --mib 2>/dev/null || echo unknown)MiB cp2=${DT_TEAR_CP2_DECISION-D-apmc5-390}"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
