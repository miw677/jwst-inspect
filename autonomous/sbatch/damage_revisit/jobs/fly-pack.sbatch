#!/bin/bash
#SBATCH --job-name=dfin-pack
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:55:00
# Several missions in one job, one after another: fly-pack.sbatch <queue.txt> <first line> <count> (host path to the
# queue; lines are "name dmg.mission-args", comments skipped). The FINAL registry check runs first; finished missions
# (score.json present) are skipped, so a pack can be resubmitted after a stop. Without Slurm, run it with bash inside
# the container with DMG_RUNNER=direct (see the README, "FINAL run"). With DMG_CHAIN=1 the job submits the next pack
# of the same size when it ends, so one pack at a time is queued (the member job limit is shared by all your work).
# Missions another pack or chain is flying (a live claim, env.sh dmg_claim) are skipped, so chains may overlap.
# A second chain: write a job-name regex to $DMG_WORK/chain-spawn. At its handover a chain pack checks it; when no job
# of yours matches and fewer than 2 other chain jobs are queued, it also starts <job name>-b from the middle of what is left
# (env.sh dmg_mid_line) and removes the file. This adds no waiting job, so it works when the submit limit is full.
source "$DMG_HERE/env.sh"; dmg_check || exit 1
python3 "$DMG_CODE/tools/final_registry.py" check "$DMG_WORK" "$DMG_CODE" || exit 1
tried=0; done_ok=0
while read -r name args; do
  [ -e "$DMG_WORK/missions/$name/score.json" ] && { echo "$name already finished"; continue; }
  dmg_claim "$name" || { echo "$name is being flown by $(cat "$DMG_WORK/claims/$name/owner" 2>/dev/null)"; continue; }
  tried=$((tried + 1))
  rm -rf "$DMG_WORK/missions/$name"; t0=$(date +%s)
  # shellcheck disable=SC2086
  dmg_py -m dmg.mission --out "/work/missions/$name" --labels /pack/labels/damage_labels.csv --tris /work/stage1/tris.npz $args \
    > "$DMG_WORK/logs/$name.out" 2>&1 </dev/null; rc=$?
  echo "$(date -u +%m-%dT%H:%M) $name rc=$rc $(( $(date +%s) - t0 )) s"
  [ -e "$DMG_WORK/missions/$name/score.json" ] && done_ok=$((done_ok + 1))
  dmg_release "$name"
done < <(grep -v -E '^\s*(#|$)' "$1" | tail -n +"$2" | head -n "$3")
if [ "$tried" -gt 0 ] && [ "$done_ok" -eq 0 ]; then echo "no mission of this pack finished: chain stopped"; exit 1; fi
if [ "${DMG_CHAIN:-0}" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  next=$(( $2 + $3 )); left=$(grep -c -v -E '^\s*(#|$)' "$1")
  if [ "$next" -le "$left" ]; then
    for try in $(seq 60); do
      id=$(sbatch --parsable --export=ALL --job-name="$SLURM_JOB_NAME" --output="$DMG_WORK/logs/%x-%j.out" ${DMG_SBATCH_OPTS:-} "$DMG_HERE/jobs/fly-pack.sbatch" "$1" "$next" "$3") && { echo "next pack $next: job $id"; break; }
      sleep 60
    done
  fi
  spawn="$DMG_WORK/chain-spawn"
  if [ -s "$spawn" ] && ! squeue -u "$USER" -h -o %j | grep -q -E "$(cat "$spawn")" \
     && [ "$(squeue -u "$USER" -h -o '%i %j' | awk -v me="$SLURM_JOB_ID" '$1 != me && $2 ~ /^dfin-truth/' | wc -l)" -lt 2 ] && first=$(dmg_mid_line "$1") && [ -n "$first" ]; then
    id=$(sbatch --parsable --export=ALL --job-name="${SLURM_JOB_NAME%-b}-b" --output="$DMG_WORK/logs/%x-%j.out" ${DMG_SBATCH_OPTS:-} "$DMG_HERE/jobs/fly-pack.sbatch" "$1" "$first" "$3") \
      && { rm -f "$spawn"; echo "second chain from line $first: job $id"; }
  fi
fi
