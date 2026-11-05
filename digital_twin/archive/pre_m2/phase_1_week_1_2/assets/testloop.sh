#!/bin/bash
# Monitored test-run submission: one run, actively watched from submission to terminal state.
# The watchdog kills the job the moment a cell exception lands in the run log, when the run log
# goes quiet past the stall window (the hung-step class that held the admin GPU idle), or at the
# wall ceiling.
#
#   ./assets/testloop.sh                    fresh test run
#   ./assets/testloop.sh <run-id>           resume that run: every committed step is skipped in
#                                           seconds and execution continues at the frontier
#
# Both paths take eight slices of the shared team card (CUDA index 1, the Max-Q) on the batch
# partition, so the run queues behind other work rather than holding a card whole. --no-requeue,
# because a requeued attempt would re-enter the same run directory behind this script's back.
set -uo pipefail
cd "/data/groups/digital_twin/phase_1_week_1_2"
RESUME="${1:-}"
STALL_S="${TESTLOOP_STALL_S:-720}"
WALL_S="${TESTLOOP_WALL_S:-3300}"
# A slice is a fraction of a card and what the fraction is worth is a site knob: the same card was
# republished from 16 slices to 32 on 2026-08-10 and every slice count written down halved in meaning
# without being edited. So this asks for an amount and lets the site say how many slices that is.
SHARD_ENV="${SHARD_ENV:-/data/shared/project/gpu-shard.env}"
GPU_MEM_MIB="${GPU_MEM_MIB:-23440}"
SLICE_MIB="$(sed -n 's/^GPU_SHARD_BUDGET_MIB=//p' "$SHARD_ENV" 2>/dev/null)"
SLICE_MIB="${SLICE_MIB:-2930}"
SHARDS=$(( (GPU_MEM_MIB + SLICE_MIB - 1) / SLICE_MIB ))
GRES="${TESTLOOP_GRES:-shard:user:$SHARDS}"
QOS="${TESTLOOP_QOS:-admin}"
PARTITION="${TESTLOOP_PARTITION:-batch}"
# An hour is the frontier-chasing default: a resume skips its committed steps in seconds and executes a few.
# An attempt that has to redo a capture lane, which a knob change invalidates, needs the room to finish it,
# because a lane killed mid-flight commits nothing and the next attempt starts it again.
TIME_LIMIT="${TESTLOOP_TIME:-01:00:00}"

if [ -n "$RESUME" ]; then
  if [ ! -d "runs/$RESUME" ]; then
    echo "no run directory runs/$RESUME to resume; the id is <utc timestamp>_<mode>, for example $(ls -1t runs 2>/dev/null | head -1)" >&2
    exit 2
  fi
  COMMITTED=$(ls runs/"$RESUME"/checkpoints/step_*.json 2>/dev/null | wc -l)
  echo "resuming $RESUME ($COMMITTED committed step checkpoint(s) to skip)"
  EXPORTS="ALL,DT_P1_RESUME_RUN_ID=$RESUME,DT_P1_RUN_ID=$RESUME"
  NAME="p1-resume"
else
  EXPORTS="ALL,DT_P1_RUN_MODE=test,DT_P1_RUN_ID=,DT_P1_RESUME_RUN_ID="
  NAME="p1-test-run"
fi

JID=$(sbatch --parsable --no-requeue -p "$PARTITION" --time="$TIME_LIMIT" \
      --gres="$GRES" --qos="$QOS" \
      --export="$EXPORTS" -J "$NAME" run_full.sbatch)
LOG="/data/scratch/$USER/logs/p1_full_${JID}.log"
echo "job $JID on $PARTITION with $GRES under the $QOS qos for $TIME_LIMIT, log $LOG (watched: exception tripwire, ${STALL_S}s stall window, ${WALL_S}s ceiling)"
./assets/watch_run.sh "$JID" "$STALL_S" "$WALL_S"
echo "terminal state $(sacct -j "$JID" -n -X -o State -P | head -1) elapsed $(sacct -j "$JID" -n -X -o Elapsed -P | head -1)"
echo "--- tail ---"
tail -20 "$LOG" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-220
