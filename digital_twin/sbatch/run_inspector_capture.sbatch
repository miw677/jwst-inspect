#!/bin/bash
#SBATCH --job-name=inspector-capture
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH -o /data/scratch2/%u/logs/inspector_capture_%j.log

# Inspector validation renders through the project capture contract (programs.capture_suite under dtlib.renderstage).
# Submit from the personal clone after `capture_inspector.py prepare` has written the lit stage and views:
#   DT_ATTEMPT_ROOT=$ROOT INSPECTOR_LABEL=<label> sbatch --gres=shard:user:N sbatch/run_inspector_capture.sbatch
# The job fails when the render step is not MEASURED, when any view is missing, or when any view's depth foreground
# carries no colour; a scheduler COMPLETED state therefore means every declared view passed the verdict.
# The 6 h directive is the partition's own requirement sized from the published JWST set (170.8 s for 12 views at
# 1080p/128 spp, validation_renders/mirror_specular/capture_report.json) with wide headroom for two sets and orbit views.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin/python
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root}"
LABEL="${INSPECTOR_LABEL:?Set the render set label used at prepare}"
SETS="${INSPECTOR_SETS:-mission alternate}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
test -f "$ATTEMPT/attempt.json" || { echo "inspector capture refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
export MPLBACKEND=Agg
cd "$PKG"
OUT="$ATTEMPT/outputs/renders/$LABEL"
mkdir -p "$OUT" "$ATTEMPT/logs"
scontrol show job "$SLURM_JOB_ID" > "$OUT/allocation_${SLURM_JOB_ID}.txt"

# Budget check against the configured requirement; a shortfall blocks the render rather than shrinking it.
if ! "$PY" - <<'PYEOF'
import os, sys
sys.path.insert(0, "src")
from dtlib import allocation
from observatory import inspector_capture
required = int(inspector_capture.registry().values()["INSPECTOR_CAPTURE_REQUIRED_MIB"])
alloc = allocation.detect()
print(f"inspector capture budget source={alloc.source} seats={alloc.shards} seat_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} required_mib={required} devices={len(alloc.device_uuids)}", flush=True)
if not (alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids):
    print("inspector capture refused: no physical GPU in this allocation", file=sys.stderr); sys.exit(3)
if alloc.budget_mib < required:
    want = -(-required // alloc.slice_mib) if alloc.slice_mib > 0 else 0
    print(f"inspector capture refused: {alloc.budget_mib} MiB granted, {required} MiB required; resubmit with --gres=shard:user:{want}", file=sys.stderr); sys.exit(2)
PYEOF
then
  exit 2
fi

GPU_UUID="$("$PY" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; print(allocation.detect().device_uuids[0])')"
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(sha256sum "$PKG/src/programs/capture_suite.py" | cut -d' ' -f1)"
FIRST_SET="${SETS%% *}"
VIEWS="$("$PY" -c "import json; print(len(json.load(open('$OUT/$FIRST_SET/prepared.json'))['views']))")"
read -r W H SPP <<< "$("$PY" -c 'import sys; sys.path.insert(0, "src"); from observatory import inspector_capture as ic; k = ic.registry().values(); print(k["INSPECTOR_CAPTURE_WIDTH"], k["INSPECTOR_CAPTURE_HEIGHT"], k["INSPECTOR_CAPTURE_TOTAL_SPP"])')"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "capture_suite_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "label=$LABEL" \
  --set 'workers=1:protocol:one Kit application, one render product, views rendered in declared order' \
  --set "frames_per_process=${VIEWS}:protocol:declared inspector view set per lighting set (prepared.json)" \
  --set "resolution=[${W},${H}]:protocol:INSPECTOR_CAPTURE_WIDTH/HEIGHT, G1-14 floor 1920x1080" \
  --set "spp=${SPP}:prior_probe:/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json:matched to the published JWST validation set" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "inspector capture start $(date -u +%FT%TZ) job=$SLURM_JOB_ID label=$LABEL sets=[$SETS] gpu=$GPU_UUID mode=$MODE views=$VIEWS px=${W}x${H} spp=$SPP"
"$PY" tools/observatory/capture_inspector.py render --label "$LABEL" --sets $SETS
RENDER_CODE=$?
echo "inspector capture render exit=$RENDER_CODE"
"$PY" tools/observatory/capture_inspector.py verify --label "$LABEL" --sets $SETS
VERIFY_CODE=$?
echo "inspector capture verify exit=$VERIFY_CODE"
if [ "$RENDER_CODE" -ne 0 ] || [ "$VERIFY_CODE" -ne 0 ]; then
  echo "inspector capture FAILED job=$SLURM_JOB_ID render=$RENDER_CODE verify=$VERIFY_CODE; see $OUT/*/capture_verdict.json" >&2
  exit 1
fi
echo "inspector capture PASSED job=$SLURM_JOB_ID label=$LABEL $(date -u +%FT%TZ)"
