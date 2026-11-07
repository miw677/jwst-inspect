#!/bin/bash
#SBATCH --job-name=g3-cnav-pt-views
#SBATCH --partition=interactive
#SBATCH --time=00:30:00
# Path-traced science images of chosen views of Christian's scene (render_views_pt.py) in his Isaac Sim 6.1 container,
# through his launcher settings (sbatch/camera_nav/env.sh: image, runtime root, kit caches, OptiX weights) plus four
# mounts: this checkout (/g3repo), the poses' folder (/g3poses), the output folder (/g3out) and his fresh-view
# metadata (/g3fresh, for the lights and camera to match).
# Submit from autonomous/src/jwst_code of the checkout, sized from a measurement (render_views_pt.py's report gives
# the process's GPU peak and seconds per view):
#   sbatch --gres=shard:N -c C --mem=MG [-t T] ../camera_nav_vp/cnav_pt_views.sbatch OUT POSES.jsonl [options]
# Options go to render_views_pt.py (--part k/n, --limit N, --arms rt,pt, --pt-spp 128, ...).
set -euo pipefail
OUT=$(realpath -m "$1"); POSES=$(realpath "$2"); shift 2
REPO=${REPO:-$(cd "${SLURM_SUBMIT_DIR:-$PWD}/../../.." && pwd)}
FRESH12=${FRESH12:-/data/scratch2/$USER/g3_dr/camera_nav_work/fresh12}
CNAV_HERE=$REPO/autonomous/sbatch/camera_nav
source "$CNAV_HERE/env.sh"
for p in "$REPO/autonomous/src/camera_nav_vp/render_views_pt.py" "$CNAV_ROOT/o2" "$CNAV_ROOT/isaacpy.sh" "$CNAV_IMAGE" \
         "$FRESH12/metadata/FRESH12-POSES.json" "$POSES"; do
  [ -e "$p" ] || { echo "missing $p"; exit 2; }
done
mkdir -p "$OUT" "$CNAV_ROOT/kit/cache" "$CNAV_ROOT/kit/data" "$CNAV_ROOT/kit/logs"
CNAV_WORK=$OUT
CNAV_MOUNTS="$CNAV_ROOT:/root,$CNAV_CODE:/root/v3,$OUT:/work"
CNAV_MOUNTS="$CNAV_MOUNTS,$CNAV_ROOT/kit/cache:/isaac-sim/kit/cache,$CNAV_ROOT/kit/data:/isaac-sim/kit/data"
CNAV_MOUNTS="$CNAV_MOUNTS,$CNAV_ROOT/kit/logs:/isaac-sim/kit/logs,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin"
CNAV_MOUNTS="$CNAV_MOUNTS,$REPO:/g3repo,$(dirname "$POSES"):/g3poses,$OUT:/g3out,$FRESH12/metadata:/g3fresh"
echo "[pt-views] job=${SLURM_JOB_ID:-} repo=$REPO head=$(git -C "$REPO" rev-parse --short HEAD) out=$OUT poses=$POSES args=$*"
cnav_srun /root/isaacpy.sh /g3repo/autonomous/src/camera_nav_vp/render_views_pt.py /g3out \
  --poses "/g3poses/$(basename "$POSES")" --like /g3fresh/FRESH12-POSES.json \
  --scene /root/o2/assets/mission_scene_flat.usdc --spec /root/o2/assets/inspector_spec.yaml \
  --native-source /root/o2/runtime/native63-working-v1/source \
  --live-helper /root/o2/runtime/native63-working-v1/campaign/native/live_capture.py \
  --canonical-source /g3repo "$@"
