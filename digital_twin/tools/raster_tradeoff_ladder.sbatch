#!/bin/bash
#SBATCH --job-name=dt-tradeoff-ladder
#SBATCH --partition=batch
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Measure raster_tradeoff_v1's worker ladder with tools/raster_tradeoff_ladder.py: DT_ATTEMPT_ROOT names an allocated raster_tradeoff_v1 attempt, DT_TRADEOFF_LADDER_WORKERS the counts (1,2,3 by default).
# A cold-cache Kit launch peaked at 21.3 GB resident and under seven busy cores while it compiled (sacct, job 8208), so the host grant covers three concurrent launches warming at once.
# The partition ceiling is the outside limit; each container step is bounded by its own stall window.
set -euo pipefail
: "${DT_ATTEMPT_ROOT:?set DT_ATTEMPT_ROOT to an allocated raster_tradeoff_v1 attempt}"
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PY="${DT_LADDER_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
cd "$PKG"
# the container steps read the source live, so the ladder runs from a committed tree
if [ -n "$(git status --porcelain -- src tools config 2>/dev/null)" ]; then
  git status --short -- src tools config >&2
  echo "ladder refused: uncommitted source under $PKG" >&2
  exit 2
fi
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}" PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
mkdir -p "$DT_ATTEMPT_ROOT/outputs"
scontrol show job "$SLURM_JOB_ID" > "$DT_ATTEMPT_ROOT/outputs/allocation_${SLURM_JOB_ID}.txt" 2>/dev/null || true
echo "[LADDER job] job_id=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT workers=${DT_TRADEOFF_LADDER_WORKERS:-1,2,3} commit=$(git rev-parse HEAD) start=$(date -u +%FT%TZ)"
jwst-gpu-budget || true
nvidia-smi --query-gpu=uuid,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
"$PY" tools/raster_tradeoff_ladder.py
echo "[LADDER job] done=$(date -u +%FT%TZ)"
