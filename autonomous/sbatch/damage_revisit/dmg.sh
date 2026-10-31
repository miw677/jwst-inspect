#!/bin/bash
# Entry point for the damage-revisit study on the workstation (Stage 1 known-target checks and the Stage 3 learned
# revisit). Every GPU step is a Slurm job; paths after the step name are container paths (/work is DMG_WORK,
# /pack the fault pack, /root/dmg this package). Needs the camera-navigation runtime (sbatch/camera_nav/cnav.sh setup).
#   dmg.sh stage1                       scene triangles, revisit sweep, target list, decoys   -> /work/stage1
#   dmg.sh audit <run_dir>...           Stage 1 audit of flown missions (instruments, captures) -> /work/stage1/flights.json
#   dmg.sh fly <name> <dmg.mission args...>   one mission into /work/missions/<name>; a camera mission (about 5 h on
#                                       the shared card) goes to the batch partition with the measured plan plans/fly-camera.json
#   dmg.sh fly-queue <queue.txt>        one fly job per queue line (configs/queue-*.txt)
#   dmg.sh fit [run_dir...]             travel model from flown revisit legs, start states, leg matrix -> /work/stage1
#   dmg.sh cues <n> <auc>               n cue files (Stage 2 stand-in) on test decoys -> /work/cues
#   dmg.sh train <seed> [args...]       one PPO seed on the revisit environment -> /work/policies
#   dmg.sh eval                         PPO seeds vs scripted baselines on held-out starts and decoys -> /work/policies/eval.json
#   dmg.sh summary                      mission table (coverage, confirmed damage, delta-v, safety) -> /work/summary.csv
#   dmg.sh pairs                        Stage 3 matched pairs, PPO vs S1 and vs S2, both arms -> /work/pairs-{s,t}{1,2}.json
# Extra sbatch options go in DMG_SBATCH_OPTS (a --dependency, or a longer --time with its measured plan in --comment).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$DMG_WORK/logs"
OPTS=()   # per-step sbatch options (an array, so a plan comment keeps its spaces)
submit() {
  # shellcheck disable=SC2086
  sbatch --parsable --export=ALL --output="$DMG_WORK/logs/%x-%j.out" "${OPTS[@]}" ${DMG_SBATCH_OPTS:-} "$DMG_HERE/jobs/$1" "${@:2}"
}
fly() {   # fly <name> <args...>: camera missions carry the measured GPU plan
  local plan
  OPTS=()
  if [[ " ${*:2} " == *" --arm camera "* ]]; then
    plan=$(jwst-gpu-plan comment "$DMG_HERE/plans/fly-camera.json") || return 1
    OPTS=(--partition=batch --time=07:00:00 --gres=shard:user:4 "--comment=$plan")
  fi
  submit fly.sbatch "$@"
}
step="${1:-}"; shift || true
case "$step" in
  stage1)  submit stage1.sbatch ;;
  audit)   submit py.sbatch tools/audit.py flights /pack/labels/damage_labels.csv /work/stage1/tris.npz /work/stage1/flights.json "$@" ;;
  fly)     fly "$@" ;;
  fly-queue)
    grep -v -E '^\s*(#|$)' "$1" | while read -r name args; do
      # shellcheck disable=SC2086
      echo "$name $(fly "$name" $args)"
    done ;;
  fit)     submit fit.sbatch "$@" ;;
  cues)    submit cues.sbatch "$@" ;;
  train)   submit py.sbatch tools/train_revisit.py train /work/stage1/legs.npz /work/stage1/travel.json /work/policies --seed "$@" ;;
  eval)    submit py.sbatch tools/train_revisit.py eval /work/stage1/legs.npz /work/stage1/travel.json /work/policies/eval.json $(cd "$DMG_WORK/policies" && ls policy-seed*.pt | sed 's#^#/work/policies/#') ;;
  summary) submit py.sbatch tools/summarize.py /work/missions /work/summary.csv ;;
  pairs)   for arm in s t; do for a in s1 s2; do
             submit py.sbatch tools/pairs.py /work/missions /work/pairs-$arm${a#s}.json --a ${arm}3-$a --b ${arm}3-ppo; done; done ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac
