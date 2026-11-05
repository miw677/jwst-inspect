#!/bin/bash
#SBATCH --job-name=mount-clearance
#SBATCH --partition=interactive
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
# G1-08 mount clearance of the published inspector with Warp mesh queries on one GPU. Allocate the attempt first, then:
#   sbatch --gres=shard:user:1 --export=ALL,DT_ATTEMPT_ROOT=<attempt> -o <attempt>/logs/slurm-%j.out sbatch/run_inspector_mount_clearance.sbatch
# The 30 min directive is the interactive partition's required limit, sized well above the check; a short job needs no GPU plan.
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}" DT_SEED="${DT_SEED:-50}" DT_MOUNT_OUT="$DT_ATTEMPT_ROOT/outputs"
mkdir -p "$DT_ATTEMPT_ROOT/outputs" "$DT_ATTEMPT_ROOT/logs"
echo "[mount-clearance] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT mode=$DT_RUN_MODE gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) start=$(date -u +%FT%TZ)"
scontrol show job "$SLURM_JOB_ID" > "$DT_ATTEMPT_ROOT/outputs/allocation_${SLURM_JOB_ID}.txt"
jwst-gpu-budget > "$DT_ATTEMPT_ROOT/outputs/gpu_budget_${SLURM_JOB_ID}.txt" 2>&1 || echo "[mount-clearance] jwst-gpu-budget returned non-zero; see the file"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv > "$DT_ATTEMPT_ROOT/outputs/gpu_state_${SLURM_JOB_ID}.csv" 2>&1 || true
squeue -h -o "%i %u %j %b %T" > "$DT_ATTEMPT_ROOT/outputs/cotenants_${SLURM_JOB_ID}.txt" 2>&1 || true
cd "$PKG"
/data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/inspector_mount_clearance.py
echo "[mount-clearance] end=$(date -u +%FT%TZ)"
