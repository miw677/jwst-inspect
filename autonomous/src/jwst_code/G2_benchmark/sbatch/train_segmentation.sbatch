#!/usr/bin/env bash
#SBATCH --job-name=g3-seg-train
#SBATCH --partition=interactive
#SBATCH --requeue
#SBATCH --signal=TERM@180
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/models/logs/%x_%j.log
#
# Train one contender (G2_benchmark.training.train) on a dataset. The slice count is set at submit:
# --gres=shard:3 unet_ft, shard:4 deeplab_ft, shard:5 deeplabv3plus (to be confirmed by a probe run). Submit from the
# package root (Slurm does not create the log folder):
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/models/logs
#   MODEL=unet_ft DATASET=/data/scratch/$USER/jwst_output/G2_model_output/datasets/g2seg_t18 \
#   sbatch --export=ALL --gres=shard:3 G2_benchmark/sbatch/train_segmentation.sbatch
# Interactive at 3 h or less needs no GPU plan. Probe first (writes probe.json, then stops):
#   ... TRAIN_ARGS="--probe-steps 200" sbatch --export=ALL --gres=shard:3 --time=01:00:00 ...
# Full runs past 3 h go to batch with a measured plan (at most 6 slices, plan under 12 h old):
#   ... sbatch --export=ALL -p batch --time=06:00:00 --gres=shard:4 \
#       --comment="$(jwst-gpu-plan comment plan_deeplab_ft.json)" G2_benchmark/sbatch/train_segmentation.sbatch
# Optional: OUT (default <G2>/models/<MODEL>/run_<job id>; a requeue keeps the job id, so a preempted run resumes),
# TRAIN_PYTHON (default the shared jwst-base interpreter), TRAIN_ARGS (extra trainer flags, e.g. "--consistency js",
# "--bn train", "--deterministic" (slower deterministic CUDA settings), "--min-slices 2" (after a probe shows that
# fewer slices than the recipe's suffice; otherwise a job granted fewer exits 64 at start) or "--allow-uncached"
# (train although the RGB cache misses images)), WORKERS (loader workers, default 8, at least 4; cpus-per-task should
# be workers + 2), JWST_OUTPUT_ROOT. Use --mem=24G when the job shares the interactive pool with Raster jobs. On the
# time limit the trainer saves at the next optimizer step (or right after the epoch, when the signal comes during its
# scoring) and exits 75; resubmit with the same OUT to continue. Python never runs with -S, which would skip the
# VRAM-cap sitecustomize.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Training needs a GPU Slurm allocation; submit with sbatch, not bash on the login node." >&2
    exit 64
fi
TRAIN_PYTHON="${TRAIN_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
if [[ ! -x "${TRAIN_PYTHON}" ]]; then
    echo "TRAIN_PYTHON=${TRAIN_PYTHON} is not an interpreter (expected jwst-base: torch, torchvision, PIL)." >&2
    exit 64
fi
case "${MODEL:-}" in
    unet_ft|deeplab_ft|deeplabv3plus) ;;
    *) echo "Set MODEL to unet_ft, deeplab_ft or deeplabv3plus." >&2; exit 64 ;;
esac
if [[ -z "${DATASET:-}" || ! -f "${DATASET}/dataset.json" ]]; then
    echo "Set DATASET to a built dataset folder (rows.csv, dataset.json)." >&2
    exit 66
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/training/train.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi
G2_ROOT="${JWST_OUTPUT_ROOT:-/data/scratch/${USER}/jwst_output}/G2_model_output"
OUT="${OUT:-${G2_ROOT}/models/${MODEL}/run_${SLURM_JOB_ID}}"
read -r -a extra <<< "${TRAIN_ARGS:-}"
echo "[g3-seg train] job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) model=${MODEL}" \
    "dataset=${DATASET} out=${OUT} gres=${SLURM_JOB_GRES:-?} extra=${TRAIN_ARGS:-}"

status=0
srun --kill-on-bad-exit=1 "${TRAIN_PYTHON}" -u -B -m G2_benchmark.training.train --model "${MODEL}" \
    --dataset "${DATASET}" --out "${OUT}" --resume auto --workers "${WORKERS:-8}" "${extra[@]}" || status=$?
if [[ "${status}" == 75 ]]; then
    echo "[g3-seg train] stopped and saved; continue with OUT=${OUT} MODEL=${MODEL} DATASET=${DATASET} sbatch ..." >&2
fi
exit "${status}"
