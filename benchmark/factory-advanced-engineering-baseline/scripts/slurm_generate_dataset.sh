#!/bin/bash

#SBATCH --partition=interactive
#SBATCH --time=00:20:00
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=factory-run
#SBATCH --output=/home/agamboa/omniverse-learning/12_synthetic_data_factory/output/factory_slurm_%j.log

set -euo pipefail

PROJECT_ROOT="/home/agamboa/omniverse-learning/12_synthetic_data_factory"
CONTAINER="/data/shared/containers/isaac-sim-6.0.1.sqsh"

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <config.yaml>"
    exit 2
fi

CONFIG_NAME="$1"
CONFIG_PATH="${PROJECT_ROOT}/configs/${CONFIG_NAME}"

# Only allow a simple YAML filename.
if [[ ! "${CONFIG_NAME}" =~ ^[A-Za-z0-9._-]+\.yaml$ ]]; then
    echo "ERROR: Invalid config filename: ${CONFIG_NAME}"
    exit 2
fi

if [ ! -f "${CONFIG_PATH}" ]; then
    echo "ERROR: Config does not exist: ${CONFIG_PATH}"
    exit 2
fi

echo "========================================"
echo "SYNTHETIC DATA FACTORY"
echo "========================================"
echo "Slurm Job ID: ${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "Config: ${CONFIG_NAME}"
echo "Started: $(date -Is)"
echo "========================================"

srun \
    --container-image="${CONTAINER}" \
    --no-container-entrypoint \
    --container-writable \
    --container-mounts=/data:/data,/home/agamboa:/home/agamboa \
    bash -c "
        cd '${PROJECT_ROOT}' &&
        /isaac-sim/python.sh \
            scripts/generate_dataset.py \
            'configs/${CONFIG_NAME}' \
            --/renderer/multiGpu/enabled=false
    "

echo "========================================"
echo "Factory completed"
echo "Completed: $(date -Is)"
echo "========================================"
