#!/bin/bash
#SBATCH --job-name=sph-c3-perf
#SBATCH --partition=interactive
set -euo pipefail
# Runs one sph_c3_perforation_v1 plate case (the C3 half-space case cut at a sourced facesheet thickness) and measures its completed dumps. Allocate the attempt first, then:
#   sbatch -p interactive --time=<hh:mm:ss> --gres=shard:user:<n> --cpus-per-task=4 --mem=96G --export=ALL,DT_ATTEMPT_ROOT=<attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b>,DT_C3PERF_BRACKET=<sources dir>,DT_C3PERF_ROW=<bracket row>,DT_C3PERF_HALFSPACE=<half-space run dir> sbatch/run_sph_c3_perforation_v1.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_SPH_MATERIALS_ATTEMPT:?Name the sph_materials_v1 attempt}"
: "${DT_DAMAGE_SOURCES_ATTEMPT:?Name the damage_sources_v1 attempt}"
: "${DT_C3PERF_BRACKET:?Name the c3 perforation sources directory with facesheet_bracket.csv}"
: "${DT_C3PERF_ROW:?Name the facesheet bracket row}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
# the half-space case ran without flaws on the crater_v2 build and resumed on crater_v2_restart; the plate keeps both so the cut is the only difference
export DT_SPH_FRACTURE="${DT_SPH_FRACTURE:-0}"
BUILDS="/data/scratch/$USER/g1_24_fault_pack_v2/codes/miluphcuda-build"
export DT_MILUPH_BINARY_V2="${DT_MILUPH_BINARY_V2:-$BUILDS/crater_v2/build/miluphcuda}"
export DT_MILUPH_BINARY_V2_RESUME="${DT_MILUPH_BINARY_V2_RESUME:-$BUILDS/crater_v2_restart/build/miluphcuda}"
PY="${DT_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
CASE="${DT_C3PERF_CASE:-c3_a20}"
RUN="${CASE}_plate_${DT_C3PERF_ROW}"
RDIR="$DT_ATTEMPT_ROOT/outputs/runs/$RUN"
LOGS="$DT_ATTEMPT_ROOT/logs"
mkdir -p "$LOGS" "$RDIR"
SAMPLE_S="${DT_PLATE_GPU_SAMPLE_S:-5}"  # GPU sampling cadence
# the probe bound is the job's own time limit, an outside constraint; the solver stops this long before it so the completed dumps are measured inside the job
RESERVE_S="${DT_PLATE_MEASURE_RESERVE_S:-1200}"
LIMIT_S=$(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{n=NF; s=$n+60*$(n-1); if(n>2)s+=3600*$(n-2); if(n>3)s+=86400*$(n-3); print s}')
BOUND_S=$(( LIMIT_S - RESERVE_S ))
echo "[sph-c3-perf] job=$SLURM_JOB_ID attempt=$DT_ATTEMPT_ROOT run=$RUN row=$DT_C3PERF_ROW bracket=$DT_C3PERF_BRACKET gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname) time_left_s=$LIMIT_S solver_bound_s=$BOUND_S fracture=$DT_SPH_FRACTURE binary=$DT_MILUPH_BINARY_V2"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader
jwst-gpu-budget || true
cd "$PKG"
setsid "$PY" -u tools/run_crater_case.py --experiment sph_c3_perforation_v1 --attempt "$DT_ATTEMPT_ROOT" --materials-attempt "$DT_SPH_MATERIALS_ATTEMPT" --sources-attempt "$DT_DAMAGE_SOURCES_ATTEMPT" \
  --case "$CASE" --run-name "$RUN" --bracket-attempt "$DT_C3PERF_BRACKET" --facesheet-row "$DT_C3PERF_ROW" ${DT_C3PERF_HALFSPACE:+--halfspace-reference "$DT_C3PERF_HALFSPACE"} &
RUNPID=$!
SID=$(ps -o sid= -p "$RUNPID" | tr -d ' ')
SAMPLES="$LOGS/${RUN}_gpu_samples.csv"
echo "utc,elapsed_s,pid,proc_mem_mib,gpu_util_pct,gpu_mem_used_mib,gpu_mem_total_mib" > "$SAMPLES"
( jwst-gpu-preflight probe --seconds "${DT_PLATE_PROBE_S:-300}" --warmup-s "${DT_PLATE_PROBE_WARMUP_S:-120}" --out "$LOGS/${RUN}_preflight_probe.json" > "$LOGS/${RUN}_preflight_probe.log" 2>&1 || true ) &
START=$(date +%s)
while kill -0 "$RUNPID" 2>/dev/null; do
  NOW=$(date +%s)
  GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  # only the solver processes of this job's session, never another job's
  for P in $(pgrep -s "$SID" -f build/miluphcuda || true); do
    MEM=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', *' -v p="$P" '$1==p{print $2}')
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$((NOW-START)),$P,${MEM:-},$GPU" >> "$SAMPLES"
  done
  if (( NOW - START > BOUND_S )); then
    echo "[sph-c3-perf] solver bound ${BOUND_S}s reached; liveness: $(tail -c 300 "$RDIR/miluphcuda.output" 2>/dev/null | tr '\n' ' ') output_age_s=$((NOW - $(stat -c %Y "$RDIR/miluphcuda.output" 2>/dev/null || echo $NOW))) gpu=$GPU; stopping session $SID"
    kill -TERM -- "-$SID" || true
    break
  fi
  sleep "$SAMPLE_S"
done
wait "$RUNPID" && RC=0 || RC=$?
echo "[sph-c3-perf] solver driver exit=$RC elapsed_s=$(( $(date +%s) - START ))"
"$PY" -u tools/measure_plate_case.py --run-dir "$RDIR" --bracket-attempt "$DT_C3PERF_BRACKET"
exit "$RC"
