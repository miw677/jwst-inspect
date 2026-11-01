#!/bin/bash
# Entry point for the damage-revisit study on the workstation (Stage 1 known-target checks and the Stage 3 learned
# revisit). Every GPU step is a Slurm job; paths after the step name are container paths (/work is DMG_WORK,
# /pack the fault pack, /root/dmg this package). Needs the camera-navigation runtime (sbatch/camera_nav/cnav.sh setup).
#   dmg.sh stage1                       scene triangles, revisit sweep, target list, decoys   -> /work/stage1
#   dmg.sh audit <run_dir>...           Stage 1 audit of flown missions (instruments, captures) -> /work/stage1/flights.json
#   dmg.sh fly <name> <dmg.mission args...>   one mission into /work/missions/<name>; a camera mission (up to 4 h on
#                                       the shared card) goes to the batch partition with the measured plan plans/fly-camera.json
#   dmg.sh fly-queue <queue.txt>        one fly job per queue line (configs/queue-*.txt)
#   dmg.sh fit [run_dir...]             travel model from flown revisit legs, start states, leg matrix -> /work/stage1
#   dmg.sh cues <n> <auc>               n candidate files (15 targets + 15 test decoys) -> /work/cues
#   dmg.sh detector                     Stage 2 detector: patches from Group 1's renders, leave-sites-out CNN -> /work/detector/v1
#   dmg.sh looks [run_dir...]           coverage looks per candidate from flown missions (default t1-*) -> /work/detector/looks.json
#   dmg.sh train <seed> [args...]       one PPO seed on the revisit environment, detector cues -> /work/policies
#   dmg.sh eval                         PPO seeds vs scripted baselines on held-out starts and decoys -> /work/policies/eval.json
#   dmg.sh summary                      mission table (coverage, confirmed damage, delta-v, safety) -> /work/summary.csv
#   dmg.sh draws                       pre-registered decoy draws, their coverage looks, start points, legs -> /work/draws
#   dmg.sh env-draws [sens]            environment across the draws, flown-mission replay, delta-v cap (CPU) -> /work/draws
#   dmg.sh final-starts                FINAL start configs dfin000-099 -> configs/final/starts (CPU)
#   dmg.sh final-registry              FINAL candidate files, queues and registry.json with input hashes (CPU)
#   dmg.sh fly-final <arm> [per_pack] [first]  FINAL missions of one arm: truth as self-chaining packs of per_pack
#                                       (default 16) unflown missions from line first (each pack queues the next when
#                                       it starts; a second chain may run, claims keep them apart);
#                                       camera as one batch job per mission with the measured plan, at most DMG_MAXQ queued;
#                                       camera-card as one whole-card job on the admin GPU, DMG_WORKERS missions at once
#                                       (default 3); DMG_DRYRUN=1 builds and checks its plan and runs sbatch --test-only
#   dmg.sh chain-when <regex> [per_pack]  start a second truth chain once no job of yours matches the regex
#   dmg.sh tests [policy.pt...]         truth-firewall and injected-abort tests of the revisit actor (CPU)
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
    OPTS=(--partition=batch --time=07:00:00 --gres=shard:user:7 "--comment=$plan")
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
  detector) submit detector.sbatch ;;
  looks)   runs=("$@"); [ ${#runs[@]} -gt 0 ] || mapfile -t runs < <(cd "$DMG_WORK" && ls -d missions/t1-* | sed "s#^#/work/#")
           submit py.sbatch tools/looks.py /pack/labels/damage_labels.csv /work/stage1/tris.npz /work/stage1/targets.json /work/stage1/decoys.json /work/detector/looks.json "${runs[@]}" ;;
  train)   submit py.sbatch tools/train_revisit.py train /work/stage1/legs.npz /work/stage1/travel.json /work/policies --seed "$@" --detector /work/detector/v1/cue_table.json /work/detector/looks.json /work/stage1/targets.json /work/stage1/decoys.json ;;
  eval)    submit py.sbatch tools/train_revisit.py eval /work/stage1/legs.npz /work/stage1/travel.json /work/policies/eval.json $(cd "$DMG_WORK/policies" && ls policy-seed*.pt | sed 's#^#/work/policies/#') --detector /work/detector/v1/cue_table.json /work/detector/looks.json /work/stage1/targets.json /work/stage1/decoys.json ;;
  summary) submit py.sbatch tools/summarize.py /work/missions /work/summary.csv ;;
  draws)   submit draws.sbatch ;;
  env-draws) submit env-draws.sbatch "$@" ;;
  final-starts)   submit cpu.sbatch tools/final_starts.py /root/v3/configs/start-final000-private-environment.json /root/dmg/configs/final/starts ;;
  final-registry) submit cpu.sbatch tools/final_registry.py build /work /root/dmg ;;
  fly-final)
    arm=${1:?truth, camera or camera-card}; per=${2:-16}; first=${3:-1}; q="$DMG_CODE/configs/final/queue-final-${arm%-card}.txt"
    python3 "$DMG_CODE/tools/final_registry.py" check "$DMG_WORK" "$DMG_CODE" || exit 1
    n=$(grep -c -v -E "^\s*(#|$)" "$q")
    if [ "$arm" = truth ]; then
      OPTS=(--job-name="${DMG_JOBNAME:-dfin-truth}"); export DMG_CHAIN=1      # each pack queues the next one when it starts
      echo "$per of the unflown missions from line $first of $n: job $(submit fly-pack.sbatch "$q" "$first" "$per")"
    elif [ "$arm" = camera-card ]; then
      plan="$DMG_HERE/plans/fly-camera-card.json"; w=${DMG_WORKERS:-3}
      python3 "$DMG_CODE/tools/camera_ladder.py" "$DMG_WORK" "$q" "$plan" "$w"
      jwst-gpu-plan check "$plan"
      h=$(python3 -c "import json, math; print(max(25, math.ceil(json.load(open('$plan'))['expected_wall_s']['value'] * 1.25 / 3600) + 2))")
      OPTS=(--time="$h:00:00" "--comment=$(jwst-gpu-plan comment "$plan")")
      if [ "${DMG_DRYRUN:-0}" = 1 ]; then
        sbatch --test-only --export=ALL "${OPTS[@]}" "$DMG_HERE/jobs/fly-card.sbatch" "$q" "$w"; exit
      fi
      echo "camera arm on the admin GPU, $w missions at once, --time $h h: job $(submit fly-card.sbatch "$q" "$w")"
    else
      [ $(( $(date +%s) - $(stat -c %Y "$DMG_HERE/plans/fly-camera.json") )) -lt 36000 ] || {
        echo "plans/fly-camera.json is over 10 h old: run sbatch/damage_revisit/replan.sh while a camera mission runs"; exit 1; }
      grep -v -E "^\s*(#|$)" "$q" | while read -r name args; do
        [ -e "$DMG_WORK/missions/$name/score.json" ] && continue
        while [ "$(squeue -u "$USER" -h -o %j | grep -c "^dmg-fly")" -ge "${DMG_MAXQ:-1}" ]; do sleep 60; done
        # shellcheck disable=SC2086
        echo "$name $(fly "$name" $args </dev/null)"
      done
    fi ;;
  chain-when) submit chain-when.sbatch "$@" ;;
  tests)   submit tests.sbatch "$@" ;;
  pairs)   for arm in s t; do for a in s1 s2; do
             submit py.sbatch tools/pairs.py /work/missions /work/pairs-$arm${a#s}.json --a ${arm}3-$a --b ${arm}3-ppo; done; done ;;
  *) sed -n '2,26p' "$0"; exit 1 ;;
esac
