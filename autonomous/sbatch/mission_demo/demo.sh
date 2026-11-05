#!/bin/bash
# Entry point for the mission demo video: one continuous camera-navigated mission with coverage, damage revisits and a
# hover, then the frames and the compositor. Needs the camera-navigation runtime (sbatch/camera_nav/cnav.sh setup).
# Paths after a step name are container paths: /work is MD_WORK, /root/demo this package, /pack the fault pack.
#   demo.sh setup                  copy stage 1 tables, the PPO policies and the detector data to MD_WORK
#   demo.sh fly <name> <start> <seed> [--hover-key K]   the mission into /work/missions/<name>, frames in /work/frames/<name>
#                                  (batch partition with the measured plan DMG_PLAN; up to 4 h on the shared card)
#   demo.sh smoke                  short check of the flight wrapper: revisits from 200 s, a 30 s hover, stops at 900 s
#   demo.sh folds                  leave-sites-out detector fold models -> /work/detector/folds
#   demo.sh shots <name>           list the telephoto shots from the mission log -> /work/site/<name>/shots.json
#   demo.sh check                  re-render one of Group 1's poses and compare with their frames -> /work/site-check
#   demo.sh site <name>            telephoto frames at the flown poses, damaged and healthy -> /work/site/<name>
#   demo.sh score <name>           detector on those frames -> /work/site/<name>/scores.json
#   demo.sh lwir <name>            thermal zoom frames of the tears at the flown poses -> /work/lwir/<name>
#   demo.sh chase <name> [t0 t1 every]  path-traced third-person frames -> /work/chase/<name>
#   demo.sh chase-all <name>       the three spans the video uses, each as one job
#   demo.sh video <name> [--preview t1,t2]  the video -> /work/out/<name> (CPU; without --preview it encodes)
# Extra sbatch options go in MD_SBATCH_OPTS (a --dependency, or a longer --time with its measured plan in --comment).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$MD_WORK/logs"
OPTS=()
submit() {
  # shellcheck disable=SC2086
  sbatch --parsable --export=ALL --output="$MD_WORK/logs/%x-%j.out" "${OPTS[@]}" ${MD_SBATCH_OPTS:-} "$MD_HERE/jobs/$1" "${@:2}"
}
step="${1:-}"; shift || true
case "$step" in
  setup)
    mkdir -p "$MD_WORK/stage1" "$MD_WORK/policies" "$MD_WORK/detector" "$MD_WORK/assets" "$CNAV_CODE/data"
    cp --update=none "$CNAV_KIT"/data/detector-dr-v2.ts "$CNAV_KIT"/data/landmarks-v4.json "$CNAV_KIT"/data/mesh_clearance_geom.npz "$CNAV_CODE/data/" 2>/dev/null || true
    cp --update=none "$MD_INPUTS"/stage1/* "$MD_WORK/stage1/"; cp --update=none "$MD_INPUTS"/policies/policy-seed*.pt "$MD_WORK/policies/"
    cp -r --update=none "$MD_INPUTS"/detector/v1 "$MD_WORK/detector/"; cp --update=none "$MD_INPUTS"/detector/patches.npz "$MD_WORK/detector/"
    PYTHONPATH="$CNAV_ROOT/pydeps" python3 "$MD_CODE/tools/schematic_geometry.py" "$MD_WORK/assets"
    echo "put the credited backdrop photo at $MD_WORK/assets/eso0932a-milky-way.jpg (assets/SOURCE-backdrop.txt)" ;;
  fly)
    plan=$(jwst-gpu-plan comment "${DMG_PLAN:-$MD_HERE/../damage_revisit/plans/fly-camera.json}")
    OPTS=(--partition=batch --time=07:00:00 --gres=shard:user:7 "--comment=$plan"); submit fly.sbatch "$@" ;;
  smoke)   OPTS=(--time=01:30:00); submit fly.sbatch smoke-"$(date +%s)" dfin070 53 --hover-s 30 --revisit-at-s 200 --max-sim-s 900 ;;
  folds)   OPTS=(--job-name=md-folds --time=00:40:00); submit gpu.sbatch /root/demo/tools/detector_folds.py /work/detector/patches.npz /work/detector/folds ;;
  shots)   OPTS=(--job-name=md-shots --gres=shard:user:1 --time=00:10:00); submit gpu.sbatch /root/demo/tools/site_frames.py shots "/work/missions/$1" "/work/site/$1" --hover-every 5 ;;
  check)   OPTS=(--job-name=md-check --gres=shard:user:6 --time=01:00:00); submit gpu.sbatch /root/demo/tools/site_frames.py check /work/site-check "${1:-/g1/frames/pairs/A0507__site__mirror_specular__D0}" --stage "$MD_G1_STAGE" ;;
  site)    OPTS=(--job-name=md-site --gres=shard:user:6 --time=02:55:00); submit gpu.sbatch /root/demo/tools/site_frames.py render "/work/site/$1/shots.json" "/work/site/$1" --stage "$MD_G1_STAGE" ;;
  score)   OPTS=(--job-name=md-score --time=01:00:00); submit gpu.sbatch /root/demo/tools/score_frames.py "/work/site/$1" /work/detector/folds ;;
  lwir)    OPTS=(--job-name=md-lwir --time=00:40:00 --gres=shard:user:2 --mem=48G); submit lwir.sbatch "$MD_WORK/missions/$1" "$MD_WORK/lwir/$1" ;;
  chase)   OPTS=(--job-name=md-chase --gres=shard:user:6 --time=02:55:00); submit gpu.sbatch /root/v3/tools/render_video_frames.py "/work/missions/$1" "/work/chase/$1" --t0 "${2:-0}" --t1 "${3:-1e9}" --every "${4:-6}" ;;
  chase-all)
    # coverage every 6 s, the revisit phase every 3 s (the hover inside it included), the way home every 6 s
    read -r t_rev t_home < <(python3 - "$MD_WORK/missions/$1/events.jsonl" <<'PY'
import json, sys
ev = [json.loads(l) for l in open(sys.argv[1])]
get = lambda k: next(e['t'] for e in ev if e.get('event') == k)
print(get('revisit_start'), get('revisit_home'))
PY
)
    "$0" chase "$1" 0 "$t_rev" 6; "$0" chase "$1" "$t_rev" "$t_home" 3; "$0" chase "$1" "$t_home" 1e9 6 ;;
  video)
    name=$1; shift
    OPTS=(--job-name=md-video --partition=cpu --time=02:00:00); [ $# -gt 0 ] || set -- --encode
    submit video.sbatch "$name" "$@" ;;
  *) sed -n 2,18p "$0"; exit 1 ;;
esac
