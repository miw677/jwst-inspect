#!/bin/bash
#SBATCH --job-name=sev-cases
#SBATCH --partition=batch
set -euo pipefail
# Runs a list of perforation severity cases through a queue of concurrent solver workers on one GPU grant; a case already finished with identical inputs is a cache hit.
#   sbatch -p <batch|long> --time=<hh:mm:ss> --gres=shard:user:<n> --cpus-per-task=<c> --mem=<m> --comment="$(jwst-gpu-plan comment plan.json)" \
#     --export=ALL,DT_ATTEMPT_ROOT=<v2 attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b>,DT_SEV_DRAWS=<band_draws.parquet>,DT_SEV_CASES_FILE=<one case per line, longest last>,DT_SEV_WORKERS=<w> sbatch/run_sph_perforation_v2_cases.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?}" "${DT_SPH_MATERIALS_ATTEMPT:?}" "${DT_DAMAGE_SOURCES_ATTEMPT:?}" "${DT_SEV_DRAWS:?}" "${DT_SEV_CASES_FILE:?Name the case file, one case per line, since sbatch --export splits on commas}"
WORKERS="${DT_SEV_WORKERS:-1}"  # concurrent solver processes on the grant, from the plan's measured ladder
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}" DT_RUN_MODE="${DT_RUN_MODE:-full}"
LOGS="$DT_ATTEMPT_ROOT/logs/cases_$SLURM_JOB_ID"
mkdir -p "$LOGS"
cd "$PKG"
echo "[sev-cases] job=$SLURM_JOB_ID workers=$WORKERS cases=$(paste -sd, "$DT_SEV_CASES_FILE") gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) logs=$LOGS"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
jwst-gpu-budget || true
( while true; do ts=$(date +%s)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$ts,mem,/"
    nvidia-smi pmon -c 1 -s u | awk -v ts="$ts" '!/^#/ && $2 ~ /^[0-9]+$/ {print ts",sm,"$2","$4}'
    sleep "${DT_SEV_SAMPLE_S:-5}"; done ) > "$LOGS/gpu_samples.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
grep -v '^ *$' "$DT_SEV_CASES_FILE" | xargs -P "$WORKERS" -I{} sh -c \
  "/data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/run_crater_case.py --experiment sph_perforation_v2 --attempt '$DT_ATTEMPT_ROOT' --materials-attempt '$DT_SPH_MATERIALS_ATTEMPT' --sources-attempt '$DT_DAMAGE_SOURCES_ATTEMPT' --draws '$DT_SEV_DRAWS' --case {} > '$LOGS/{}.log' 2>&1 && echo \"[sev-cases] {} finished \$(date -u +%FT%TZ)\" || echo \"[sev-cases] {} FAILED \$(date -u +%FT%TZ) log=$LOGS/{}.log\""
echo "[sev-cases] queue drained $(date -u +%FT%TZ)"
grep -L "cache=" "$LOGS"/sev_*.log | sed 's/^/[sev-cases] no final record: /' || true
