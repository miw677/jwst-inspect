#!/usr/bin/env bash
#SBATCH --job-name=g3-cnav-unet-dr
#SBATCH --partition=aws
#SBATCH --no-requeue
#
# U-Nets for Christian's scene with and without our domain randomization, trained on his own science raster and
# tested on his path-traced fresh views (camera_nav_vp/README.md). One allocation, five stages; each skips what is
# already on disk, so the same command resumes after an interruption:
#   1 poses     make_poses.py: training and validation cameras, away from his 12 test and 192 mission views
#   2 renders   render_set.py: his fixed2k science raster with family labels; the 12 test cameras first, where at
#               least RENDER_MIN_AGREEMENT of his truth's target pixels must get the same family (a misplaced camera
#               fails; small differences between his path-traced and raster scenes pass) before anything else;
#               then the training and validation views and his 192 mission views (never trained on: build_dataset.py
#               keeps train and val only)
#   3 dataset   build_dataset.py, then the RGB cache (G2_benchmark.dataset.images) on the node's local disk
#   4 training  G2_benchmark.training.campaign: no DR and our DR recipe (the shape run's), same start, seed and length
#   5 scores    score_fresh12.py: both snapshots and the reference models on his 12 views, Raster and path traced
# Usage, from the package root (autonomous/src/jwst_code) of a Git Temu checkout bound to the pull request:
#   sbatch -p aws --gres=shard:aws:32 -c 32 --mem=200G --time=11:00:00 -o <root>/logs/job_%j.log \
#       --comment="aws_inputs=<inputs> aws_outputs=<root>" ../camera_nav_vp/cnav_unet_dr.sbatch <root>
# Knobs (environment): CNAV_O2, CNAV_WORK, RASTER_SITE, TRAIN_PYTHON, CACHE_ROOT, TRAIN_VIEWS, VAL_VIEWS, SEED,
# TARGET_EPOCHS, RENDER_PARTS, RENDER_MIN_AGREEMENT, REFERENCE_MODELS ("name=checkpoint ..." scored beside them).

set -euo pipefail
umask 002
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "submit with sbatch: this needs a GPU allocation" >&2; exit 64; }
ROOT="${1:?usage: cnav_unet_dr.sbatch <run root>}"
export CNAV_O2="${CNAV_O2:-$HOME/camera-nav-runtime/o2}"
CNAV_WORK="${CNAV_WORK:-/data/scratch2/$USER/g3_dr/camera_nav_work}"
# The renders run on the training interpreter plus nvdiffrast and usd-core alone (copied from the raster-nvdiffrast
# venv, built for the same Python 3.11 and torch), so no second environment has to exist on the node.
RASTER_SITE="${RASTER_SITE:-$CNAV_WORK/envs/raster_site}"
TRAIN_PYTHON="${TRAIN_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
CACHE_ROOT="${CACHE_ROOT:-$CNAV_WORK/cache_cnav_raster_v1}"
TRAIN_VIEWS="${TRAIN_VIEWS:-1900}" VAL_VIEWS="${VAL_VIEWS:-400}" SEED="${SEED:-50}"
TARGET_EPOCHS="${TARGET_EPOCHS:-120}" RENDER_PARTS="${RENDER_PARTS:-4}" RENDER_MIN_AGREEMENT="${RENDER_MIN_AGREEMENT:-0.90}"
REFERENCE_MODELS="${REFERENCE_MODELS:-}"
[[ -f G2_benchmark/training/campaign.py ]] || { echo "run from autonomous/src/jwst_code" >&2; exit 66; }
CODE=$PWD
VP=$(cd ../camera_nav_vp && pwd)
ATLAS=$CNAV_O2/resources/live-nav-mission200-assets-v1/atlas/atlas.npz
FRESH=$CNAV_WORK/fresh12
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$CODE:$VP OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$ROOT/logs"
log() { echo "[cnav-unet-dr] $(date -u +%FT%TZ) $*"; }
log "job=$SLURM_JOB_ID host=$(hostname) head=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)" \
    "cpus=${SLURM_CPUS_ON_NODE:-?} root=$ROOT"
nvidia-smi --query-gpu=name,memory.total,ecc.errors.uncorrected.volatile.total --format=csv || true

# 1 poses
if [[ ! -f $ROOT/poses/poses.json ]]; then
    "$TRAIN_PYTHON" "$VP/make_poses.py" "$ATLAS" "$FRESH" "$ROOT/poses" --train "$TRAIN_VIEWS" --val "$VAL_VIEWS" \
        --seed "$SEED"
fi
cat "$ROOT/poses/poses_train.jsonl" "$ROOT/poses/poses_val.jsonl" "$ROOT/poses/poses_atlas192.jsonl" \
    > "$ROOT/poses/poses_all.jsonl"
TOTAL=$(wc -l < "$ROOT/poses/poses_all.jsonl")

# 2 renders: the registration check first, then the training views in RENDER_PARTS processes on the card
PYTHONPATH=$PYTHONPATH:$RASTER_SITE "$TRAIN_PYTHON" "$VP/render_set.py" "$ROOT/render_fresh12" --fresh "$FRESH"
"$TRAIN_PYTHON" - "$ROOT/render_fresh12" "$RENDER_MIN_AGREEMENT" <<'EOF'
import json, sys
from pathlib import Path
rows = [json.loads(line) for line in open(Path(sys.argv[1]) / "index-part0of1.jsonl")]
key = "target_agreement_with_his_truth"
low = [(r["view_id"], r[key]) for r in rows if r[key] is None or r[key] < float(sys.argv[2])]
print(f"[cnav-unet-dr] registration: {len(rows)} test views; his target pixels labelled alike: lowest "
      f"{min(r[key] for r in rows if r[key] is not None):.4f}, mean "
      f"{sum(r[key] for r in rows if r[key] is not None) / len(rows):.4f}; below {sys.argv[2]}: {low}")
sys.exit(4 if low or len(rows) != 12 else 0)
EOF
for ((k = 0; k < RENDER_PARTS; k++)); do
    PYTHONPATH=$PYTHONPATH:$RASTER_SITE "$TRAIN_PYTHON" "$VP/render_set.py" "$ROOT/render" \
        --poses "$ROOT/poses/poses_all.jsonl" --part "$k/$RENDER_PARTS" \
        > "$ROOT/logs/render_part${k}_${SLURM_JOB_ID}.log" 2>&1 &
done
wait
DONE=$(find "$ROOT/render/frames" -name frame.json | wc -l)
log "renders: $DONE of $TOTAL views"
[[ $DONE -eq $TOTAL ]] || exit 5

# 3 dataset and its RGB cache (node-local)
if [[ ! -f $ROOT/dataset/dataset.json ]]; then
    "$TRAIN_PYTHON" "$VP/build_dataset.py" "$ROOT/render" "$ROOT/dataset" --g2-root "$CNAV_WORK/g2_root" --atlas "$ATLAS"
fi
"$TRAIN_PYTHON" -m G2_benchmark.dataset.images --dataset "$ROOT/dataset" --cache-root "$CACHE_ROOT"

# 4 training: one campaign, two runs, the same start, seed and length; only the randomization differs. The campaign
# file is rewritten with this submission's target as its only decision point, so a later submission with a larger
# TARGET_EPOCHS resumes both runs from their last checkpoint to the new target (the rule never compares two points:
# the dataset has no path-traced rows for it).
"$TRAIN_PYTHON" - "$ROOT" "$CACHE_ROOT" "$CNAV_WORK" "$TARGET_EPOCHS" "$SEED" <<'EOF'
import json, sys
root, cache, work, target, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
common = ["--epochs", "1024", "--seed", seed, "--init-seed", "3"]
dr = ["--aug", "sensor", "--sensor-config", f"{work}/configs/targeted_cam_v3_1x.json",
      "--part-config", f"{work}/configs/targeted_parts_v2.json",
      "--geometry-p", "1", "--affine-p", "0.7", "--background-p", "0.8", "--reflection-p", "0.5"]
campaign = {
    "schema": "g3-seg-campaign-v1", "root": root, "dataset": f"{root}/dataset", "model": "unet_ft",
    "train_renderers": ["raster"], "score_set": "val", "doublings": [target], "cache_root": cache,
    "g2_root": f"{work}/g2_root", "base_args": ["--min-slices", "2", "--train-renderers", "raster", "--val-every", "2"],
    "rule": {"pt_gain_pts": 1.0, "other_gain_pts": 3.0, "metric": "mIoU_8class", "mask_scope": "own", "subset": "all",
             "source": "one decision point per run (target = max_epoch): each run stops at the target"},
    "note": "Christian's scene, his fixed2k science raster; the dataset's rt rows only carry the Raster labels "
            "(build_dataset.py), so the campaign's rt scores repeat the Raster ones",
    "runs": [
        {"name": f"cnav_nodr_s{seed}", "target": target, "max_epoch": target, "slices": 8, "cpus": 6, "workers": 7,
         "mem_gb": 32, "args": common},
        {"name": f"cnav_shape_s{seed}", "target": target, "max_epoch": target, "slices": 8, "cpus": 20,
         "workers": 21, "mem_gb": 64, "args": common + dr}]}
with open(f"{root}/campaign.json", "w", encoding="utf-8") as f:
    json.dump(campaign, f, indent=1)
EOF
status=0
"$TRAIN_PYTHON" -u -B -m G2_benchmark.training.campaign "$ROOT/campaign.json" || status=$?
log "campaign exit $status"

# 5 scores on his 12 views: the two new models at every 120-epoch multiple reached, beside the reference models
MODELS=()
for ((epoch = 120; epoch <= TARGET_EPOCHS; epoch *= 2)); do
    for run in "cnav_nodr_s$SEED" "cnav_shape_s$SEED"; do
        snap=$ROOT/models/$run/snapshots/epoch_$(printf %03d "$epoch")_ema.pt
        [[ -f $snap ]] && MODELS+=("${run}_e${epoch}=$snap")
    done
done
# shellcheck disable=SC2206
MODELS+=($REFERENCE_MODELS)
"$TRAIN_PYTHON" "$VP/score_fresh12.py" "$FRESH" "$ROOT/fresh12_scores_e$TARGET_EPOCHS" "${MODELS[@]}" \
    --raster-root "$ROOT/render_fresh12" --his-bundle "$FRESH/candidate/bundle" --device cuda
log "done (campaign exit $status)"
exit "$status"
