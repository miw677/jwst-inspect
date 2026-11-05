#!/bin/bash
#SBATCH --job-name=anomaly-combined-v1
#SBATCH --partition=interactive
set -euo pipefail
# Composes the combined JWST anomaly scene from anomaly-scene runs of record, checks isolation and interference, renders healthy and combined with RTX path tracing as steps of this allocation and measures RGB, camera, range and LWIR observability per anomaly.
# Allocate the attempt first, then submit on the team card with an explicit time limit:
#   ROOT=$(python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment anomaly_scene_combined_v1 | tail -1)
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:4 --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE=test,DT_COMBINED_SCENE_ATTEMPTS=<a,b,...>,DT_COMBINED_THERMAL_ATTEMPT=<CP3>,DT_COMBINED_LEAK_ATTEMPT=<leak> sbatch/run_anomaly_scene_combined_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_COMBINED_SCENE_ATTEMPTS:?Name the anomaly-scene attempts to compose}"
: "${DT_COMBINED_THERMAL_ATTEMPT:?Name the CP3 sunshield_thermal_v1 attempt}"
: "${DT_COMBINED_LEAK_ATTEMPT:?Name the leak_plume_v2 attempt whose signatures the leak row cites}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=anomaly_scene_combined_v1
echo "[anomaly-combined-v1] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) budget=$(jwst-gpu-budget --mib 2>/dev/null || echo unknown)MiB"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
