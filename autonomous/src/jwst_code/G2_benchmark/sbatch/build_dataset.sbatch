#!/usr/bin/env bash
#SBATCH --job-name=g3-seg-dataset
#SBATCH --partition=cpu
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/datasets/logs/%x_%j.log
#
# Build one segmentation dataset (rows.csv + dataset.json) from a split spec, then fill the RGB cache of its training
# split. CPU only. Submit from the package root (Slurm does not create the log folder):
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/datasets/logs
#   SPLITS=/data/scratch/$USER/jwst_output/G2_model_output/datasets/splits/t15.json \
#   OUT=/data/scratch/$USER/jwst_output/G2_model_output/datasets/g2seg_t15 \
#   sbatch --export=ALL G2_benchmark/sbatch/build_dataset.sbatch
# Optional: TRAIN_PYTHON (default the shared jwst-base interpreter), EXPECT_TRAIN_FINGERPRINT (refuse a build whose
# training rows differ, e.g. a val/test wave built over a frozen training set), CACHE_ROOT (default
# <G2>/datasets/cache), CACHE_SPLITS (default "train"), SKIP_CACHE=1, JWST_OUTPUT_ROOT (default
# /data/scratch/$USER/jwst_output). The cache needs about 15.2 MB per training image (T15 ~54 GB, T18 ~70 GB): check
# the quota (du on the large folders) first. A requeued job (cpu-partition preemption) skips a finished build
# (dataset.json present) and resumes the cache, which reuses finished entries; a partial build is refused.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Building a dataset hashes tens of GB; submit with sbatch, not bash on the login node." >&2
    exit 64
fi
TRAIN_PYTHON="${TRAIN_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
if [[ ! -x "${TRAIN_PYTHON}" ]]; then
    echo "TRAIN_PYTHON=${TRAIN_PYTHON} is not an interpreter (expected jwst-base: torch, numpy, PIL)." >&2
    exit 64
fi
if [[ -z "${SPLITS:-}" || ! -f "${SPLITS}" || -z "${OUT:-}" ]]; then
    echo "Set SPLITS to a g3-seg-splits-v1 JSON and OUT to the new dataset folder <G2>/datasets/<dataset_id>." >&2
    exit 66
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
# Slurm spools this script elsewhere: submit from the package root or set INSPECTION_ROOT explicitly.
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/dataset/build.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi
G2_ROOT="${JWST_OUTPUT_ROOT:-/data/scratch/${USER}/jwst_output}/G2_model_output"
echo "[g3-seg dataset] job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) splits=${SPLITS}" \
    "out=${OUT} g2_root=${G2_ROOT}"

if [[ -f "${OUT}/dataset.json" ]]; then
    echo "[g3-seg dataset] ${OUT} already holds a finished build; only the cache is filled."
elif [[ -d "${OUT}" && -n "$(ls -A -- "${OUT}")" ]]; then
    echo "${OUT} holds a partial build (no dataset.json); inspect and remove it before resubmitting." >&2
    exit 65
else
    args=(--splits "$(realpath -- "${SPLITS}")" --out "${OUT}" --g2-root "${G2_ROOT}" --workers 16)
    if [[ -n "${EXPECT_TRAIN_FINGERPRINT:-}" ]]; then
        args+=(--expect-train-fingerprint "${EXPECT_TRAIN_FINGERPRINT}")
    fi
    srun --kill-on-bad-exit=1 "${TRAIN_PYTHON}" -u -B -m G2_benchmark.dataset.build "${args[@]}"
fi
if [[ "${SKIP_CACHE:-0}" != 1 ]]; then
    read -r -a cache_splits <<< "${CACHE_SPLITS:-train}"
    cache_args=(--dataset "${OUT}" --workers 16 --splits "${cache_splits[@]}")
    if [[ -n "${CACHE_ROOT:-}" ]]; then
        cache_args+=(--cache-root "${CACHE_ROOT}")
    fi
    srun --kill-on-bad-exit=1 "${TRAIN_PYTHON}" -u -B -m G2_benchmark.dataset.images "${cache_args[@]}"
fi
