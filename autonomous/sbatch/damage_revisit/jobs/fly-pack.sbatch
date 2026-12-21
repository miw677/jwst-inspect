#!/bin/bash
#SBATCH --job-name=dfin-pack
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:55:00
# Several missions in one job, one after another: fly-pack.sbatch <queue.txt> <first line> <count> (host path to the
# queue; lines are "name dmg.mission-args", comments skipped). The pack flies the next <count> missions from line
# <first> on that have no score.json and no live claim (env.sh dmg_claim), so a pack can be resubmitted after a stop and
# chains may overlap. The FINAL registry check runs first. Without Slurm, run it with bash inside the container with
# DMG_RUNNER=direct (see the README, "FINAL run").
# With DMG_CHAIN=1 the pack submits its successor (same arguments) when it starts, held with afterany until this job
# ends, so the chain goes on after a time limit or a node failure; a mission cut off is flown again, since its claim
# dies with the job. A pack that finds nothing left exits without a successor; a pack in which no mission finished
# cancels its successor. When the submit limit refuses the successor, the pack tries again when it ends.
# A second chain: write a job-name regex to $DMG_WORK/chain-spawn. When a chain pack starts it checks it; when no job
# of yours matches and fewer than 2 other chain jobs are queued, it also starts <job name>-b from the middle of what is
# left (env.sh dmg_mid_line) and removes the file. This adds no waiting job, so it works when the submit limit is full.
source "$DMG_HERE/env.sh"; dmg_check || exit 1
python3 "$DMG_CODE/tools/final_registry.py" check "$DMG_WORK" "$DMG_CODE" || exit 1

todo() {   # missions from line <first> on with neither a score.json nor a live claim
  grep -v -E '^\s*(#|$)' "$1" | tail -n +"$2" | while read -r name _; do
    [ -e "$DMG_WORK/missions/$name/score.json" ] && continue
    [ -d "$DMG_WORK/claims/$name" ] && dmg_alive "$(cat "$DMG_WORK/claims/$name/owner" 2>/dev/null)" && continue
    echo "$name"; done | wc -l
}
successor() {
  sbatch --parsable --export=ALL --job-name="$SLURM_JOB_NAME" --output="$DMG_WORK/logs/%x-%j.out" "$@" ${DMG_SBATCH_OPTS:-} \
    "$DMG_HERE/jobs/fly-pack.sbatch" "$Q" "$FIRST" "$N"
}
Q=$1; FIRST=$2; N=$3; next=""
chain=0; [ "${DMG_CHAIN:-0}" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ] && chain=1
if [ "$chain" = 1 ]; then
  [ "$(todo "$Q" "$FIRST")" -gt 0 ] || { echo "nothing left from line $FIRST: chain ends"; exit 0; }
  mark="$DMG_WORK/logs/.next-$SLURM_JOB_ID"     # a requeued pack keeps the successor it already submitted
  if [ -s "$mark" ] && [ -n "$(squeue -h -j "$(cat "$mark")" -o %i 2>/dev/null)" ]; then next=$(cat "$mark")
  else
    # shellcheck disable=SC2086
    next=$(successor --dependency=afterany:"$SLURM_JOB_ID") && echo "$next" > "$mark" && echo "successor: job $next" || next=""
  fi
  spawn="$DMG_WORK/chain-spawn"
  if [ -s "$spawn" ] && ! squeue -u "$USER" -h -o %j | grep -q -E "$(cat "$spawn")" \
     && [ "$(squeue -u "$USER" -h -o '%i %j' | awk -v me="$SLURM_JOB_ID" -v nx="$next" '$1 != me && $1 != nx && $2 ~ /^dfin-truth/' | wc -l)" -lt 2 ] \
     && first=$(dmg_mid_line "$Q") && [ -n "$first" ]; then
    # shellcheck disable=SC2086
    id=$(sbatch --parsable --export=ALL --job-name="${SLURM_JOB_NAME%-b}-b" --output="$DMG_WORK/logs/%x-%j.out" ${DMG_SBATCH_OPTS:-} "$DMG_HERE/jobs/fly-pack.sbatch" "$Q" "$first" "$N") \
      && { rm -f "$spawn"; echo "second chain from line $first: job $id"; }
  fi
fi

tried=0; done_ok=0
while read -r name args; do
  [ "$tried" -ge "$N" ] && break
  [ -e "$DMG_WORK/missions/$name/score.json" ] && continue
  dmg_claim "$name" || { echo "$name is being flown by $(cat "$DMG_WORK/claims/$name/owner" 2>/dev/null)"; continue; }
  tried=$((tried + 1))
  rm -rf "$DMG_WORK/missions/$name"; t0=$(date +%s)
  # shellcheck disable=SC2086
  dmg_py -m dmg.mission --out "/work/missions/$name" --labels /pack/labels/damage_labels.csv --tris /work/stage1/tris.npz $args \
    > "$DMG_WORK/logs/$name.out" 2>&1 </dev/null; rc=$?
  echo "$(date -u +%m-%dT%H:%M) $name rc=$rc $(( $(date +%s) - t0 )) s"
  [ -e "$DMG_WORK/missions/$name/score.json" ] && done_ok=$((done_ok + 1))
  dmg_release "$name"
done < <(grep -v -E '^\s*(#|$)' "$Q" | tail -n +"$FIRST")
[ "$chain" = 1 ] && rm -f "$mark"
if [ "$tried" -gt 0 ] && [ "$done_ok" -eq 0 ]; then
  echo "no mission of this pack finished: chain stopped"; [ -n "$next" ] && scancel "$next"; exit 1
fi
if [ "$chain" = 1 ] && [ -z "$next" ] && [ "$(todo "$Q" "$FIRST")" -gt 0 ]; then
  for try in $(seq 60); do
    id=$(successor) && { echo "successor: job $id"; break; }
    sleep 60
  done
fi
