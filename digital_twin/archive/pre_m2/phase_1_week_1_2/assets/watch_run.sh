#!/bin/bash
# Active watchdog for one Phase 1 run: kills the job the moment it is provably doomed or hung, so a
# broken run can never sit on the admin GPU until a distant timeout. Three tripwires, all knobs:
#   1. A cell exception in the run log (the run cannot recover; nbconvert only unwinds slowly).
#   2. No new run-log output inside the stall window (the hung-profiler class: GPU held, nothing happening).
#   3. A hard wall ceiling as the final backstop.
# Usage: watch_run.sh <jobid> [stall_s] [wall_s]
set -uo pipefail
JID="$1"
STALL_S="${2:-720}"
WALL_S="${3:-3300}"
P1="/data/groups/digital_twin/phase_1_week_1_2"
SLURM_LOG="/data/scratch/$USER/logs/p1_full_${JID}.log"
START_TS=""
RUN_LOG=""

while :; do
  STATE=$(squeue -j "$JID" -h -o %T 2>/dev/null)
  if [ "$STATE" = "RUNNING" ] && [ -z "$START_TS" ]; then
    START_TS=$(date +%s)
    # A resumed run appends to the previous attempt's run log, so the exception
    # tripwire must ignore lines older than this attempt (30s margin covers the
    # poll interval); otherwise a prior attempt's crash kills a healthy resume.
    START_HUMAN=$(date -d "@$(( START_TS - 30 ))" '+%Y-%m-%d %H:%M:%S')
    echo "watchdog: job $JID started running; wall clock and stall window begin now"
  fi
  if [ -z "$STATE" ]; then
    echo "watchdog: job $JID left the queue with state $(sacct -j "$JID" -n -X -o State -P 2>/dev/null)"
    tail -4 "$SLURM_LOG" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-200
    exit 0
  fi
  if [ -z "$RUN_LOG" ] && [ -r "$SLURM_LOG" ]; then
    RID=$(grep -ao "run 20[0-9TZ]*_[a-z_]*" "$SLURM_LOG" | head -1 | cut -d" " -f2)
    [ -n "$RID" ] && RUN_LOG=$(ls "$P1/runs/$RID/outputs/logs/"run_*.log 2>/dev/null | head -1)
  fi
  NOW=$(date +%s)
  if [ -n "$RUN_LOG" ] && [ -r "$RUN_LOG" ] && [ -n "$START_TS" ]; then
    NEW_EXC=$(awk -v s="$START_HUMAN" 'substr($0,1,19) >= s && /ERROR cell exception/' "$RUN_LOG" | head -2)
    if [ -n "$NEW_EXC" ]; then
      echo "watchdog: cell exception detected, cancelling job $JID immediately:"
      echo "$NEW_EXC" | cut -c1-220
      scancel "$JID"
      exit 3
    fi
    # A resumed run appends to the previous attempt's run log, so that file is already as old as the gap
    # between the two attempts before this one writes a line. Silence is only silence from this attempt's
    # own start; measuring it from the file alone cancelled a healthy resume 20 seconds in.
    LAST_WRITE=$(stat -c %Y "$RUN_LOG")
    [ "$LAST_WRITE" -lt "$START_TS" ] && LAST_WRITE="$START_TS"
    AGE=$(( NOW - LAST_WRITE ))
    if [ "$AGE" -gt "$STALL_S" ]; then
      LAST_STEP=$(grep -a "step .* done" "$RUN_LOG" | tail -1 | cut -c1-140)
      echo "watchdog: no run-log output for ${AGE}s (stall window ${STALL_S}s), cancelling job $JID; last completed step: ${LAST_STEP:-none}"
      scancel "$JID"
      exit 4
    fi
  fi
  if [ -n "$START_TS" ] && [ $(( NOW - START_TS )) -gt "$WALL_S" ]; then
    echo "watchdog: wall ceiling ${WALL_S}s reached, cancelling job $JID"
    scancel "$JID"
    exit 5
  fi
  sleep 20
done
