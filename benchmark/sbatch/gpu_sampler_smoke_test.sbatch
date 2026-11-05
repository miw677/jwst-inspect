#!/bin/bash
#SBATCH --partition=interactive
#SBATCH --time=00:20:00
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=gpu-sampler-smoke
#SBATCH --output=/data/scratch/chuang/gpu_sampler_smoke_%j.log

# Smoke test for sample_gpu_utilization.py, before trusting it on the real
# 1,000-frame drill. Runs the Factory's known-good 20-frame config, same
# container invocation as slurm_generate_dataset.sh, with the sampler
# backgrounded around it. Does not touch the Factory's own live tree.
set -euo pipefail

PROJECT_ROOT="/data/groups/benchmark/synthetic_data_factory"
CONTAINER="/data/shared/containers/isaac-sim-6.0.1.sqsh"
CONFIG_NAME="jwst_advanced_engineering.yaml"
REPO="${JWST_REPO:-${SLURM_SUBMIT_DIR:-${PWD}}}"
SAMPLER="${REPO}/benchmark/src/validation/sample_gpu_utilization.py"
if [ ! -f "${SAMPLER}" ]; then
  echo "Set JWST_REPO to the repository root containing benchmark/, or submit from it." >&2
  exit 1
fi

OUT_DIR="/data/scratch/chuang/gpu_sampler_smoke_${SLURM_JOB_ID}"
mkdir -p "${OUT_DIR}"
GPU_SAMPLES="${OUT_DIR}/gpu_samples.jsonl"

echo "Slurm Job ID: ${SLURM_JOB_ID}"
echo "GPU samples path: ${GPU_SAMPLES}"

python3 "${SAMPLER}" --out "${GPU_SAMPLES}" &
SAMPLER_PID=$!
echo "GPU sampler PID: ${SAMPLER_PID}"

srun \
    --container-image="${CONTAINER}" \
    --no-container-entrypoint \
    --container-writable \
    --container-mounts=/data:/data \
    bash -c "
        cd '${PROJECT_ROOT}' &&
        /isaac-sim/python.sh \
            scripts/generate_dataset.py \
            'configs/${CONFIG_NAME}' \
            --/renderer/multiGpu/enabled=false
    "

kill "${SAMPLER_PID}" || true
wait "${SAMPLER_PID}" 2>/dev/null || true

echo "GPU sampler stopped, samples at ${GPU_SAMPLES}"
echo "sample count: $(wc -l < "${GPU_SAMPLES}" 2>/dev/null || echo 0)"
