#!/bin/bash
# Cooperative gate: waits until no other job is running or queued against the admin card
# (whole card or admin shards), holds for two consecutive quiet checks, then hands off to the
# monitored runner. This is how a verification run coexists with the owner's fleets instead of
# jumping them with the admin QoS.
set -uo pipefail
cd "/data/groups/digital_twin/phase_1_week_1_2"
POLL_S="${QUIET_POLL_S:-120}"
quiet_streak=0
while :; do
  contenders=$(squeue -h -o "%j %b" | grep -vE "^p1-test-run" | grep -cE "gpu:admin|shard:admin|gres/gpu:1|gres/gpu:admin" || true)
  if [ "$contenders" -eq 0 ]; then
    quiet_streak=$((quiet_streak + 1))
  else
    quiet_streak=0
  fi
  echo "$(date +%H:%M:%S) admin-card contenders: $contenders (quiet streak $quiet_streak/2)"
  if [ "$quiet_streak" -ge 2 ]; then
    echo "admin card quiet; submitting the monitored verification run"
    exec ./assets/testloop.sh
  fi
  sleep "$POLL_S"
done
