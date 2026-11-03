#!/bin/bash
# Entry point for the camera-navigation demo on the workstation. Every GPU step is a Slurm job; paths after the step
# name are container paths (/work is CNAV_WORK, /root/v3 is the code). Logs go to $CNAV_WORK/logs.
#   cnav.sh setup                                  build the runtime root from the kit (login node, no GPU)
#   cnav.sh tests                                  unit tests inside the container
#   cnav.sh fly <name> <oa.loop args...>           one mission into /work/mission/runs/<name>
#   cnav.sh fly-queue <queue.txt>                  one fly job per queue line (configs/queue-*.txt)
#   cnav.sh render <run_dir> <frames_dir> [render_video_frames.py args...]
#   cnav.sh compose <run_dir> <frames_dir> [compose_video.py args...]
#   cnav.sh assemble                               title cards and ffmpeg encode into /work/out (CPU)
#   cnav.sh demo-video                             the whole video chain from the flights in /work/mission/runs
#   cnav.sh use-recorded                           copy the demo's recorded flights from the kit into /work/mission/runs
#   cnav.sh dataset <out_dir> [make_dataset.py args...]
#   cnav.sh train <out_dir> <shard_dir>... [train_detector.py args...]
# Extra sbatch options (a longer --time with its measured GPU plan in --comment, a --dependency) go in CNAV_SBATCH_OPTS.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$CNAV_WORK/logs"

submit() {   # submit <job script> [args...]; prints the job id
  # shellcheck disable=SC2086
  sbatch --parsable --export=ALL --output="$CNAV_WORK/logs/%x-%j.out" ${CNAV_SBATCH_OPTS:-} "$CNAV_HERE/jobs/$1" "${@:2}"
}

step="${1:-}"; shift || true
case "$step" in
  setup)    exec "$CNAV_HERE/setup_runtime.sh" ;;
  tests)    submit tests.sbatch ;;
  fly)      submit fly.sbatch "$@" ;;
  fly-queue)
    grep -v -E '^\s*(#|$)' "$1" | while read -r name args; do
      # shellcheck disable=SC2086
      echo "$name $(submit fly.sbatch "$name" $args)"
    done ;;
  render)   submit render.sbatch "$@" ;;
  compose)  submit compose.sbatch "$@" ;;
  assemble) submit assemble.sbatch ;;
  use-recorded)
    for r in pt-dev000-g1 pt-hover-dev000; do
      [ -e "$CNAV_WORK/mission/runs/$r/score.json" ] || cp -a "$CNAV_KIT/missions/$r" "$CNAV_WORK/mission/runs/"
      echo "$CNAV_WORK/mission/runs/$r"
    done ;;
  demo-video)
    # Same frame selection and layout as the demo: mission every 4 s, hover every 2 s, chase camera 8 m back, 2.5 m up, 3 m aside.
    # Each render part is submitted twice: frames on disk are skipped, so the second pass finishes whatever a timed-out first pass left.
    view=(--back 8 --up 2.5 --side 3); M=/work/mission/runs/pt-dev000-g1; H=/work/mission/runs/pt-hover-dev000; done_ids=()
    for t0 in 0 1000 2000 3000 4000 5000 6000; do
      t1=$((t0 + 999)); [ $t0 = 6000 ] && t1=1e9
      a=$(submit render.sbatch $M /work/frames/dev000 --t0 $t0 --t1 $t1 --every 4 "${view[@]}")
      done_ids+=($(CNAV_SBATCH_OPTS="--dependency=afterany:$a ${CNAV_SBATCH_OPTS:-}" submit render.sbatch $M /work/frames/dev000 --t0 $t0 --t1 $t1 --every 4 "${view[@]}"))
    done
    hover_ids=()
    for r in "0 189" "190 1e9"; do
      set -- $r
      a=$(submit render.sbatch $H /work/frames/hover --t0 $1 --t1 $2 --every 2 "${view[@]}")
      hover_ids+=($(CNAV_SBATCH_OPTS="--dependency=afterany:$a ${CNAV_SBATCH_OPTS:-}" submit render.sbatch $H /work/frames/hover --t0 $1 --t1 $2 --every 2 "${view[@]}"))
    done
    dep_m=$(IFS=:; echo "${done_ids[*]}"); dep_h=$(IFS=:; echo "${hover_ids[*]}"); comp_ids=()
    for k in 0 1 2; do
      comp_ids+=($(CNAV_SBATCH_OPTS="--dependency=afterok:$dep_m" submit compose.sbatch $M /work/frames/dev000 --speed-note "(shown at 96x)" --part $k/3))
    done
    comp_ids+=($(CNAV_SBATCH_OPTS="--dependency=afterok:$dep_h" submit compose.sbatch $H /work/frames/hover \
      --title "Hover demo: fly to a point in front of the primary mirror and hold it" \
      --target 0.927,0.088,5.605 --goal 14.899,0.057,6.206 --speed-note "(shown at 24x)"))
    dep_c=$(IFS=:; echo "${comp_ids[*]}")
    echo "render ${done_ids[*]} ${hover_ids[*]}; compose ${comp_ids[*]}; assemble $(CNAV_SBATCH_OPTS="--dependency=afterok:$dep_c" submit assemble.sbatch)" ;;
  dataset)  submit dataset.sbatch "$@" ;;
  train)    submit train.sbatch "$@" ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac
