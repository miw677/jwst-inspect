#!/bin/bash
#SBATCH --job-name=tear-shading-probe
#SBATCH --partition=interactive
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -euo pipefail
# Tear shading probe: five capture launches of the tear closeups in the pinned container on one GPU. Allocate the attempt first, then:
#   sbatch --gres=shard:user:1 --export=ALL,DT_ATTEMPT_ROOT=<attempt> -o <attempt>/logs/slurm-%j.out sbatch/run_tear_shading_probe.sbatch
# The 2 h directive is the interactive partition limit the scheduler requires, sized above five capture launches; a stalled step is caught by its heartbeat, not by this limit.
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}" DT_SEED="${DT_SEED:-50}"
mkdir -p "$DT_ATTEMPT_ROOT/outputs" "$DT_ATTEMPT_ROOT/logs"
echo "[tear-shading-probe] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) start=$(date -u +%FT%TZ)"
scontrol show job "$SLURM_JOB_ID" > "$DT_ATTEMPT_ROOT/outputs/allocation_${SLURM_JOB_ID}.txt"
jwst-gpu-budget > "$DT_ATTEMPT_ROOT/outputs/gpu_budget_${SLURM_JOB_ID}.txt" 2>&1 || echo "[tear-shading-probe] jwst-gpu-budget returned non-zero; see the file"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv > "$DT_ATTEMPT_ROOT/outputs/gpu_state_${SLURM_JOB_ID}.csv" 2>&1 || true
squeue -h -o "%i %u %j %b %T" > "$DT_ATTEMPT_ROOT/outputs/cotenants_${SLURM_JOB_ID}.txt" 2>&1 || true
cd "$PKG"
/data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/tear_shading_probe.py
echo "[tear-shading-probe] end=$(date -u +%FT%TZ)"
