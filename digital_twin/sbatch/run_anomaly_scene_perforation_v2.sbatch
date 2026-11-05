#!/bin/bash
#SBATCH --job-name=anomaly-perforation-v2
#SBATCH --partition=interactive
set -euo pipefail
# Composes the sunshield perforation scenes of every severity band at the median and 90th-percentile hole of a seeded impactor distribution, renders them with RTX path tracing as steps of this allocation, renders the LWIR channel with Warp and measures observability and the through view per scene and channel.
# Allocate the attempt first, then submit on the team card with an explicit time limit:
#   ROOT=$(python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment anomaly_scene_perforation_v2 | tail -1)
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:4 --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE=test,DT_CP3_ATTEMPT=<sunshield_thermal_v1 attempt> sbatch/run_anomaly_scene_perforation_v2.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_CP3_ATTEMPT:?Name the sunshield_thermal_v1 attempt}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=anomaly_scene_perforation_v2
echo "[anomaly-perforation-v2] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) budget=$(jwst-gpu-budget --mib 2>/dev/null || echo unknown)MiB cp3=$DT_CP3_ATTEMPT"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
