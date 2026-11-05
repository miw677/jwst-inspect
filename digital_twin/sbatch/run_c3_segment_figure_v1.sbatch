#!/bin/bash
#SBATCH --job-name=c3-segment-figure
#SBATCH --partition=interactive
set -euo pipefail
# Imposes the measured flight figure change of JWST segment C3 on the scene as an isolated displacement layer, renders healthy and figure states with RTX path tracing as steps of this allocation and measures observability per view and channel.
# Allocate the attempt first, then submit on the team card with an explicit time limit:
#   ROOT=$(python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment c3_segment_figure_v1 | tail -1)
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:4 --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=$ROOT,DT_RUN_MODE=test,DT_C3FIG_MAPS_ATTEMPT=<maps>,DT_C3FIG_OPD_DIR=<wss> sbatch/run_c3_segment_figure_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_C3FIG_MAPS_ATTEMPT:?Name the c3_segment_change maps attempt}"
: "${DT_C3FIG_OPD_DIR:?Name the folder of pinned WSS products}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=c3_segment_figure_v1
echo "[c3-segment-figure] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) budget=$(jwst-gpu-budget --mib 2>/dev/null || echo unknown)MiB"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
