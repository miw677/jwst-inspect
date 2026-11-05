#!/bin/bash
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=g2-rgb-trial
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 FACTORY_RESUME_SKIP_EXISTING=1 FACTORY_SRUN_EXTRA=--overlap
unset FACTORY_RESUME_RUN_ID FACTORY_SKIP_QA_PREVIEWS
jwst-gpu-budget
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw --format=csv -l "${RGB_TELEMETRY_SECONDS:-2}" > "$1/telemetry.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
/data/shared/env/miniforge3/envs/jwst-dt/bin/python "$1/source/benchmark/src/generation/run_shared_job.py" "$1/group1_smoke.yaml"
