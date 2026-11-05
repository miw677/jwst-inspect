#!/bin/bash
#SBATCH -J dt-build-up-turntable
#SBATCH -p batch
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_build_up_turntable_%j.log

# G1-15S build-up turntable: the pinned JWST release rendered at each time code of the build-up layer, in resumable chunks,
# then encoded (protocol research/studies/scene_reconstruction/protocols/build_up_turntable_v1.md). Submit from the personal
# clone's digital_twin package after allocating, with the measured GPU plan:
#   ROOT=$(python tools/allocate_attempt.py --study scene_reconstruction --experiment build_up_turntable_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --gres=shard:user:<N> --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_build_up_turntable.sbatch
# Resubmitting with the same DT_ATTEMPT_ROOT resumes: finished chunks are skipped. The 12 h directive is the partition's
# requirement; each capture launch is bounded by its own stall-aware timeout, never this wall clock.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
test -f "$ATTEMPT/attempt.json" || { echo "turntable refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PKG"
OUT="$ATTEMPT/outputs"
mkdir -p "$OUT/reports" "$ATTEMPT/logs"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"
GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "turntable refused: no physical GPU in this allocation" >&2; exit 3; }
eval "$(jwst-gpu-budget --export)" || true
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "tool_sha256=$(sha256sum tools/render_build_up_turntable.py | cut -d' ' -f1)" --identity "commit=$(git rev-parse HEAD)" \
  --set "workers=${DT_TURNTABLE_WORKERS:-1}:measured:the worker ladder of the GPU plan in the comment of this job" \
  --set "frames_per_process=${DT_TURNTABLE_CHUNK_FRAMES:-32}:protocol:one chunk, the checkpoint interval" \
  --set "resolution=[${DT_TURNTABLE_WIDTH:-3840},${DT_TURNTABLE_HEIGHT:-2160}]:protocol:G1-15S 4K shots" \
  --set "spp=${DT_TURNTABLE_TOTAL_SPP:-128}:protocol:config/render/production_settings_v1.yaml" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"
echo "turntable start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE commit=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l) attempt=$ATTEMPT"
"$PY/python" -u tools/render_build_up_turntable.py --out-dir "$OUT" 2>&1 | tee -a "$ATTEMPT/logs/turntable_${SLURM_JOB_ID}.log"
code=${PIPESTATUS[0]}
echo "turntable end $(date -u +%FT%TZ) job=$SLURM_JOB_ID exit=$code"
exit "$code"
