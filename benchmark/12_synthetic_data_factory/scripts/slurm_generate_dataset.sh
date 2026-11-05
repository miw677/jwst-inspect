#!/bin/bash

#SBATCH --partition=interactive
#SBATCH --time=00:20:00
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=factory-run
#SBATCH --output=/data/groups/benchmark/synthetic_data_factory/output/factory_slurm_%j.log

set -euo pipefail

PROJECT_ROOT="${FACTORY_PROJECT_ROOT:-/data/groups/benchmark/synthetic_data_factory}"
CONTAINER="/data/shared/containers/isaac-sim-6.0.1.sqsh"

if [ "$#" -ne 1 ] && [ "$#" -ne 3 ]; then
    echo "Usage: $0 <config.yaml> [--prod <name>]"
    exit 2
fi

CONFIG_NAME="$1"
CONFIG_PATH="${PROJECT_ROOT}/configs/${CONFIG_NAME}"

# --prod <name> publishes to /data/shared/datasets/<name>, e.g.
# --prod jwst_synth_v0.1. Omitting it writes to /data/groups/benchmark/runs
# (FACTORY_DEV_OUTPUT_ROOT), the default for every test/dev submission.
PROD_ARGS=""
if [ "$#" -eq 3 ]; then
    if [ "$2" != "--prod" ]; then
        echo "ERROR: second argument must be --prod, got: $2"
        exit 2
    fi
    if [[ ! "$3" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "ERROR: Invalid dataset name: $3"
        exit 2
    fi
    PROD_ARGS="--prod $3"
fi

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
echo "Mode: ${PROD_ARGS:-dev}"
echo "Started: $(date -Is)"
echo "========================================"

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
            ${PROD_ARGS} \
            --/renderer/multiGpu/enabled=false
    "

echo "========================================"
echo "Factory completed"
echo "Completed: $(date -Is)"
echo "========================================"
