#!/bin/bash
#SBATCH --job-name=dfin-camera
#SBATCH --partition=long
#SBATCH --gres=shard:admin:32
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4-00:00:00
# A queue of missions on one whole card: fly-card.sbatch <queue.txt> [workers] (host path; default 3 workers, the
# measured best point of plans/fly-camera-card.json). Each worker flies the next queue line that has no score.json and
# no live claim, until none is left. Submitted by `dmg.sh fly-final camera-card`, which rebuilds and checks the plan
# first. CPU and memory: a camera mission averages 1.0 core and peaks at 2.9 GB RSS (sacct of 29 flown missions),
# so 3 at once ask for 8 cores and 16 GB. A stopped job can be resubmitted: finished missions are skipped and the claims of ended jobs are taken over.
source "$DMG_HERE/env.sh"; dmg_check || exit 1
python3 "$DMG_CODE/tools/final_registry.py" check "$DMG_WORK" "$DMG_CODE" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DMG_SRUN_OPTS="--overlap"     # the workers' steps share the job's card, cores and memory
queue=$1; workers=${2:-3}

worker() {
  export DMG_WORKER=$1
  local name args took fails=0 t0 rc
  while :; do
    took=0
    while read -r name args; do
      [ -e "$DMG_WORK/missions/$name/score.json" ] && continue
      dmg_claim "$name" || continue
      took=1; rm -rf "$DMG_WORK/missions/$name"; t0=$(date +%s)
      # shellcheck disable=SC2086
      dmg_py -m dmg.mission --out "/work/missions/$name" --labels /pack/labels/damage_labels.csv --tris /work/stage1/tris.npz $args \
        > "$DMG_WORK/logs/$name.out" 2>&1 </dev/null; rc=$?
      echo "$(date -u +%m-%dT%H:%M) w$1 $name rc=$rc $(( $(date +%s) - t0 )) s"
      if [ -e "$DMG_WORK/missions/$name/score.json" ]; then fails=0; else fails=$((fails + 1)); fi
      dmg_release "$name"
      break                              # back to the top of the queue, so claims taken elsewhere are seen
    done < <(grep -v -E '^\s*(#|$)' "$queue")
    [ "$took" = 0 ] && { echo "w$1: queue done"; return 0; }
    [ "$fails" -ge 3 ] && { echo "w$1: 3 missions in a row did not finish: worker stopped"; return 1; }
  done
}

for w in $(seq 1 "$workers"); do
  worker "$w" &
  sleep 120                              # stagger the Isaac Sim start-ups
done
wait
