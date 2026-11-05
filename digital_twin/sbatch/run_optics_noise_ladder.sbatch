#!/bin/bash
#SBATCH -J dt-optics-ladder
#SBATCH -p batch
#SBATCH --time=01:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_optics_ladder_%j.log
# One point of the G1-11S noise-arm owner ladder: the v1 reference, repeat and anchor arms rendered with DT_LADDER_WORKERS
# concurrent Kit owners under the measured_optics_v2 capture contract, scored by the notebook's own glare estimator and
# tolerance rule (tools/optics_noise_ladder.py). Size slices and the plan per point at submit; points run one after another:
#   ROOT=$(python tools/allocate_attempt.py --study materials_radiometry --experiment measured_optics_v2 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" DT_LADDER_WORKERS=2 DT_LADDER_LABEL=owners2 sbatch --gres=shard:user:6 --cpus-per-task=12 --mem=64G --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_optics_noise_ladder.sbatch
# The 1 h directive is the partition's own requirement, sized well above the measured launch times; a step dies only after
# its log stops growing and no attempt output changes for the stall window.
set -uo pipefail
PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
WORKERS="${DT_LADDER_WORKERS:?Set the concurrent owner count for this ladder point}"
LABEL="${DT_LADDER_LABEL:?Set the label for this ladder point}"
ARMS="${DT_LADDER_ARMS:-v1_reference,v1_repeat,v1_anchor}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_OPTICS_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_OPTICS_PROBE_DELAY_S:-240}"
test -f "$ATTEMPT/attempt.json" || { echo "ladder refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_CONTAINER_IMAGE="$IMAGE" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"
GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "ladder refused: no physical GPU in this allocation" >&2; exit 3; }
echo "ladder start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID workers=$WORKERS arms=$ARMS label=$LABEL slices=${SLURM_SHARDS_ON_NODE:-0} attempt=$ATTEMPT stall_s=$STALL_S"
( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$OUT/reports/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
PROBE_PID=$!
LOG="$LOGDIR/optics_noise_ladder_${LABEL}_${SLURM_JOB_ID}.log"
"$PY/python" tools/optics_noise_ladder.py --workers "$WORKERS" --label "$LABEL" --arms "$ARMS" > "$LOG" 2>&1 &
pid=$! last_size=0 stalled_s=0
marker=$(mktemp)
while kill -0 "$pid" 2>/dev/null; do
  sleep "$POLL_S"
  size=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  if [ "$size" -gt "$last_size" ] || [ -n "$(find "$OUT" -type f -newer "$marker" -print -quit 2>/dev/null)" ]; then
    last_size=$size; stalled_s=0; touch "$marker"
  else
    stalled_s=$(( stalled_s + POLL_S ))
    if [ "$stalled_s" -ge "$STALL_S" ]; then
      state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
      nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/ladder stall gpu /'
      echo "ladder stall verdict pid=$pid state=$state log_bytes=$size stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
      kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
      sleep 30
      kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
      break
    fi
  fi
  echo "ladder heartbeat $(date -u +%FT%TZ) log=$LOG bytes=$last_size stalled_s=$stalled_s"
done
wait "$pid"; rc=$?
kill "$PROBE_PID" 2>/dev/null; wait "$PROBE_PID" 2>/dev/null
tail -3 "$LOG"
echo "ladder finished $(date -u +%FT%TZ) job=$SLURM_JOB_ID rc=$rc log=$LOG probe=$OUT/reports/probe_${SLURM_JOB_ID}.json"
exit "$rc"
