#!/bin/bash
#SBATCH -J dt-dep-render
#SBATCH -p batch
#SBATCH --gres=shard:user:16
#SBATCH --cpus-per-task=24
#SBATCH --mem=112G
#SBATCH --time=01:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_dep_render_%j.log

# Render the dependency-case layers of one telescope_package_handoff_v1 run, one capture_suite launch per case run concurrently,
# and record what the renderer made of each module path form (tools/handoff_dependency_render.py).
# Submit from the personal clone with a measured plan:
#   DT_ATTEMPT_ROOT=$ROOT HANDOFF_RUN=$ROOT/outputs/runs/<run> sbatch --comment="$(jwst-gpu-plan comment <plan path>)" sbatch/run_handoff_dependency_render.sbatch
# Sized from job 7699, the first render with all six launches started together: their pid-attributed peaks were 6,669 to 6,993 MiB, 41,445 MiB
# together inside the 46,880 MiB 16 slices buy at one slice's 2,930 MiB (7490's five concurrent peaks, the earlier basis, reached 6,789 MiB),
# and 112G covers 7480's 15.6 GB largest step MaxRSS six times over a cold shader cache. The 1 h limit is the batch partition's required directive.
set -euo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin/python
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root}"
RUN="${HANDOFF_RUN:?Set the telescope_package_handoff_v1 run directory whose dependency cases to render}"
OUT="${DEP_RENDER_OUT:-$ATTEMPT/outputs/analysis/dependency_render}"
test -f "$ATTEMPT/attempt.json" || { echo "dependency render refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
test -d "$RUN/dependency_cases" || { echo "dependency render refused: $RUN holds no dependency_cases/" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}" MPLBACKEND=Agg
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}" DT_CONTAINER_IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
cd "$PKG"
echo "dependency render start $(date -u +%FT%TZ) job=$SLURM_JOB_ID commit=$(git rev-parse HEAD) run=$RUN out=$OUT"
"$PY" tools/handoff_dependency_render.py --run "$RUN" --out "$OUT"
echo "dependency render done $(date -u +%FT%TZ) job=$SLURM_JOB_ID"
