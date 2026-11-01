#!/bin/bash
#SBATCH --job-name=dfin-wait
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=08:00:00
# Start another truth chain once other work has left the queue: chain-when.sbatch <job-name regex> [per_pack]. Checks
# squeue every 5 min; when no job of this account has a name matching the regex, it starts
# `dmg.sh fly-final truth <per_pack> <first>` with <first> the middle of the truth lines still to fly, so the new chain
# and the running one split what is left (claims keep them off each other's missions). After 7.5 h of waiting it
# resubmits itself. It is a waiting job, so it is refused while the account is over its submit limit; the
# $DMG_WORK/chain-spawn file (fly-pack.sbatch) does the same from a running chain without one.
source "$DMG_HERE/env.sh"
q="$DMG_CODE/configs/final/queue-final-truth.txt"; t0=$(date +%s)
while squeue -u "$USER" -h -o %j | grep -q -E "$1"; do
  if [ $(( $(date +%s) - t0 )) -gt 27000 ]; then
    sbatch --parsable --export=ALL --output="$DMG_WORK/logs/%x-%j.out" "$DMG_HERE/jobs/chain-when.sbatch" "$@"; exit 0
  fi
  sleep 300
done
first=$(dmg_mid_line "$q") || { echo "truth queue already done"; exit 0; }
echo "$(date -u +%m-%dT%H:%M) no job matches '$1': new chain from line $first"
DMG_JOBNAME=dfin-truth-b bash "$DMG_HERE/dmg.sh" fly-final truth "${2:-20}" "$first"
