#!/bin/bash
#SBATCH -J dt-week
#SBATCH -p batch
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH -o /data/scratch/%u/logs/dt_week_%j.log

# Operator submit path for one weekly script. A notebook never submits; it runs inside the allocation this
# script holds, which is the same position JupyterHub puts a member's kernel in.
#   sbatch run_week.sbatch notebooks/week_05.py
set -euo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
TEAM="${DT_TEAM_ROOT:-/data/groups/digital_twin}"
# The largest GPU ask in phase 2 is a 1080p path-traced set; override for a stage that needs more.
REQUIRED_MIB="${DT_REQUIRED_MIB:-11602}"

# The directive above is a slice count and a slice is a site knob, so what it buys is checked rather than assumed.
SHARD_ENV="${DT_SHARD_ENV:-/data/shared/project/gpu-shard.env}"
if [ -r "$SHARD_ENV" ]; then
  SLICE_MIB=$(sed -n 's/^GPU_SHARD_BUDGET_MIB=//p' "$SHARD_ENV")
  WANT=$(( (REQUIRED_MIB + SLICE_MIB - 1) / SLICE_MIB ))
  HAVE="${SLURM_SHARDS_ON_NODE:-0}"
  if [ "$HAVE" -lt "$WANT" ]; then
    echo "this job holds ${HAVE} slice(s) of ${SLICE_MIB} MiB and the stage needs ${WANT} for ${REQUIRED_MIB} MiB; resubmit with --gres=shard:user:${WANT} rather than running the stage smaller" >&2
    exit 2
  fi
fi

export MPLBACKEND="${MPLBACKEND:-Agg}"
export DT_RUNS_ROOT="${DT_RUNS_ROOT:-$TEAM/runs}"
mkdir -p "/data/scratch/$USER/logs"
cd "$TEAM"
echo "dt week start $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} target $* slices ${SLURM_SHARDS_ON_NODE:-0} cpus ${SLURM_CPUS_ON_NODE:-0} visible ${CUDA_VISIBLE_DEVICES:-unset}"
"$PY/python" "$@"
echo "dt week done $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} target $*"
