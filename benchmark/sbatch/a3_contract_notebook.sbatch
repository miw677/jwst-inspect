#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=a3-e2e-30
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH=/data/shared/env/miniforge3/envs/jwst-dt/bin:$PATH
repo=${JWST_REPO:-$HOME/jwst_inspect}
python "$repo/benchmark/src/experiments/execute_a3_contract_notebook.py" "$@"
