#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --job-name=g2-rgb-notebook
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH=/data/shared/env/miniforge3/envs/jwst-dt/bin:$PATH
repo=${JWST_REPO:-$HOME/jwst_inspect}
python "$repo/benchmark/src/experiments/execute_rgb_capture_notebook.py" "$@"
