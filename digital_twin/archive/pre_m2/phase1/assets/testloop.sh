#!/bin/bash
# Monitored test-run submission: one run, actively watched from submission to terminal state.
# The watchdog kills the job the moment a cell exception lands in the run log, when the run log
# goes quiet past the stall window (the hung-step class that held the admin GPU idle), or at the
# wall ceiling. Admin QoS on interactive, --no-requeue, run id owned by the batch script.
set -uo pipefail
cd "/data/groups/digital_twin/phase_1_week_1_2"
STALL_S="${TESTLOOP_STALL_S:-720}"
WALL_S="${TESTLOOP_WALL_S:-3300}"
JID=$(sbatch --parsable --no-requeue -p interactive --qos=admin --time=01:00:00 \
      --export=ALL,DT_P1_RUN_MODE=test,DT_P1_RUN_ID= -J p1-test-run run_full.sbatch)
LOG="/data/scratch/$USER/logs/p1_full_${JID}.log"
echo "job $JID log $LOG (watched: exception tripwire, ${STALL_S}s stall window, ${WALL_S}s ceiling)"
./assets/watch_run.sh "$JID" "$STALL_S" "$WALL_S"
echo "terminal state $(sacct -j "$JID" -n -X -o State -P | head -1) elapsed $(sacct -j "$JID" -n -X -o Elapsed -P | head -1)"
echo "--- tail ---"
tail -20 "$LOG" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-220
