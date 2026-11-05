#!/bin/bash
#SBATCH --job-name=sph-crater-c3
#SBATCH --partition=batch
set -euo pipefail
# Runs named sph_crater_cp1b C3 cases (DT_SPH_CASES, space separated, for example "c3_a30 c3_a30_r15mm") one after another through tools/run_crater_case.py into an allocated attempt, sampling the device for the job's life; a finished case is a cache hit and an unfinished one resumes from its last complete dump. The C3 ladder knobs (DT_SPH_C3_ACROSS, DT_SPH_C3_RADIUS_MM) must name every case. Submit on batch or long with a measured plan:
#   sbatch --gres=shard:user:<n> --cpus-per-task=4 --mem=<m>G --comment="$(jwst-gpu-plan comment plan.json)" --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b>,DT_SPH_C3_ACROSS=20,30,DT_SPH_C3_RADIUS_MM=5,15,DT_SPH_CASES="c3_a30" sbatch/run_sph_crater_c3_cases.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_SPH_MATERIALS_ATTEMPT:?Name the sph_materials_v1 attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt}"
: "${DT_SPH_CASES:?Name the C3 cases to run}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
PY="${DT_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
SAMPLE_S="${DT_GPU_SAMPLE_S:-30}"  # device sampling cadence for the job's life
mkdir -p "$DT_ATTEMPT_ROOT/logs"
GPU_LOG="$DT_ATTEMPT_ROOT/logs/gpu_${SLURM_JOB_ID}.csv"
APPS_LOG="$DT_ATTEMPT_ROOT/logs/gpu_apps_${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit --format=csv,noheader -l "$SAMPLE_S" > "$GPU_LOG" &
SMI_PID=$!
( while sleep "$SAMPLE_S"; do nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,process_name,used_memory --format=csv,noheader; done ) > "$APPS_LOG" &
APPS_PID=$!
trap 'kill $SMI_PID $APPS_PID 2>/dev/null || true' EXIT
echo "[sph-crater-c3] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT cases=$DT_SPH_CASES across=${DT_SPH_C3_ACROSS:-default} radius_mm=${DT_SPH_C3_RADIUS_MM:-default} dumps=${DT_SPH_DUMPS:-default} end_frac=${DT_SPH_END_FRAC_RETURN:-default} gpu=${CUDA_VISIBLE_DEVICES:-none} smi='$(nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader)' host=$(hostname) gpu_log=$GPU_LOG"
cd "$PKG"
for CASE in $DT_SPH_CASES; do
  echo "[sph-crater-c3] case $CASE start $(date -u +%FT%TZ)"
  "$PY" -u tools/run_crater_case.py --experiment sph_crater_cp1b --attempt "$DT_ATTEMPT_ROOT" --materials-attempt "$DT_SPH_MATERIALS_ATTEMPT" --sources-attempt "$DT_DAMAGE_SOURCES_ATTEMPT" --case "$CASE"
  echo "[sph-crater-c3] case $CASE end $(date -u +%FT%TZ)"
done
