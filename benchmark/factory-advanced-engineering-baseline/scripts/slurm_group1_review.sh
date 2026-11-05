#!/bin/bash
#SBATCH --partition=interactive
#SBATCH --time=00:20:00
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=g2-group1-30
set -euo pipefail
umask 0002
if [ "$#" -ne 1 ]; then
    echo "Usage: sbatch --output=<shared-path>/slurm-%j.out $0 <shared-config.yaml>"
    exit 2
fi
JOBS_PYTHON="${FACTORY_REVIEW_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
# The prepared shared config lives beside source/ and source_hashes.json.
ATTEMPT_DIR="$(dirname "$(readlink -f "$1")")"
exec "$JOBS_PYTHON" "$ATTEMPT_DIR/source/factory-advanced-engineering-baseline/scripts/run_shared_job.py" "$1"
