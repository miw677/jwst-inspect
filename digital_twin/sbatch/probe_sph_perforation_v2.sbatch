#!/bin/bash
#SBATCH --job-name=sev-probe
#SBATCH --partition=interactive
#SBATCH --time=02:30:00
set -euo pipefail
# Sizing probe of the perforation severity ladder: rebuild the EOS tables, run one case to completion with per-process GPU sampling, and step 1, 2 and 3 concurrent copies of it over equal windows.
#   sbatch -p interactive --gres=shard:user:<n> --cpus-per-task=8 --mem=64G --export=ALL,DT_ATTEMPT_ROOT=<v2 attempt>,DT_MATERIALS_ROOT=<new sph_materials_v1 attempt>,DT_DAMAGE_SOURCES_ATTEMPT=<a>,DT_SEV_DRAWS=<band_draws.parquet> sbatch/probe_sph_perforation_v2.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
: "${DT_ATTEMPT_ROOT:?}" "${DT_MATERIALS_ROOT:?}" "${DT_DAMAGE_SOURCES_ATTEMPT:?}" "${DT_SEV_DRAWS:?}"
PY=/data/shared/env/miniforge3/envs/jwst-dt/bin/python
CASE="${DT_PROBE_CASE:-sev_v20.5_a45_r8.54_L6}"
WINDOW_S="${DT_PROBE_WINDOW_S:-300}"  # steady window per worker-ladder point, after the warm-up
WARMUP_S="${DT_PROBE_WARMUP_S:-120}"  # table load, neighbour search set-up and first-step effects excluded from each window
SAMPLE_S="${DT_PROBE_SAMPLE_S:-1}"
LADDER="${DT_PROBE_LADDER:-1,2,3}"
TAG="${DT_PROBE_TAG:-}"  # prefix of ladder copy roots and logs, so a second ladder keeps the first one's evidence
MAIN_WAIT="${DT_PROBE_MAIN_WAIT:-1}"  # 1 runs the main case to completion; 0 stops it after the ladder, a size point for memory and step cost
MAIN_ROOT="${DT_PROBE_MAIN_ROOT:-$DT_ATTEMPT_ROOT}"
MAIN_LOG="${DT_PROBE_MAIN_LOG:-main}"
PROBE="$DT_ATTEMPT_ROOT/outputs/probe"
mkdir -p "$PROBE/logs"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}" DT_RUN_MODE="${DT_RUN_MODE:-full}"
cd "$PKG"
echo "[sev-probe] job=$SLURM_JOB_ID host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} case=$CASE window_s=$WINDOW_S warmup_s=$WARMUP_S ladder=$LADDER"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
jwst-gpu-budget || true

if [[ ! -f "$DT_MATERIALS_ROOT/outputs/materials.json" ]]; then
  echo "[sev-probe] rebuilding EOS tables eta_cap=${DT_EOS_ETA_CAP:-1.0} e_max=${DT_EOS_E_MAX_JKG:-3e9} into $DT_MATERIALS_ROOT"
  DT_ATTEMPT_ROOT="$DT_MATERIALS_ROOT" DT_SPH_MATERIALS=config/damage/sph_materials_v2.yaml DT_EOS_ETA_CAP="${DT_EOS_ETA_CAP:-1.0}" DT_EOS_E_MAX_JKG="${DT_EOS_E_MAX_JKG:-3e9}" \
    DT_NOTEBOOK_STAGE=sph_materials_v1 $PY -u tools/execute_anomaly_notebook.py > "$PROBE/logs/materials.log" 2>&1
  tail -3 "$PROBE/logs/materials.log"
fi

# per-process memory and SM use of the whole card, every sample; other tenants are kept and told apart by pid
( while true; do ts=$(date +%s.%N)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$ts,mem,/"
    nvidia-smi pmon -c 1 -s u | awk -v ts="$ts" '!/^#/ && $2 ~ /^[0-9]+$/ {print ts",sm,"$2","$4}'
    sleep "$SAMPLE_S"; done ) > "$PROBE/gpu_samples_${SLURM_JOB_ID}.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT

run() {  # $1 run root, $2 log name; sets RUN_PID in this shell so the solver stays a child that wait can reap
  setsid $PY -u tools/run_crater_case.py --experiment sph_perforation_v2 --attempt "$1" --materials-attempt "$DT_MATERIALS_ROOT" \
    --sources-attempt "$DT_DAMAGE_SOURCES_ATTEMPT" --draws "$DT_SEV_DRAWS" --case "$CASE" > "$PROBE/logs/$2.log" 2>&1 &
  RUN_PID=$!
}

run "$MAIN_ROOT" "$MAIN_LOG"
MAIN=$RUN_PID
echo "[sev-probe] main pid=$MAIN log=$PROBE/logs/main.log start=$(date +%s)"
IFS=":," read -ra POINTS <<< "$LADDER"  # colon-separated in --export, which splits on commas
for w in "${POINTS[@]}"; do
  COPIES=()
  for ((k = 2; k <= w; k++)); do run "$PROBE/${TAG}ladder_w${w}_k${k}" "${TAG}ladder_w${w}_k${k}"; COPIES+=("$RUN_PID"); done
  t0=$(date +%s); sleep "$WARMUP_S"; t1=$(date +%s); sleep "$WINDOW_S"; t2=$(date +%s)
  echo "[sev-probe] ladder workers=$w copies=${COPIES[*]:-none} warmup_start=$t0 window_start=$t1 window_end=$t2"
  for ((k = 2; k <= w; k++)); do
    p=${COPIES[k - 2]}
    # liveness before stopping a probe copy: process state and its last heartbeat line
    echo "[sev-probe] stop copy pid=$p state=$(ps -o stat= -p "$p" || echo gone) last=$(tail -1 "$PROBE/logs/${TAG}ladder_w${w}_k${k}.log" 2>/dev/null | cut -c1-160)"
    kill -TERM -- "-$p" 2>/dev/null || true
  done
done
if [[ "$MAIN_WAIT" == 0 ]]; then
  echo "[sev-probe] stop main pid=$MAIN state=$(ps -o stat= -p "$MAIN" || echo gone) last=$(tail -1 "$PROBE/logs/$MAIN_LOG.log" | cut -c1-160)"
  kill -TERM -- "-$MAIN" 2>/dev/null || true
fi
echo "[sev-probe] ladder done; waiting for the main case pid=$MAIN"
wait "$MAIN" && rc=0 || rc=$?
[[ "$MAIN_WAIT" == 0 ]] && rc=0
echo "[sev-probe] main exit=$rc end=$(date +%s)"
tail -2 "$PROBE/logs/$MAIN_LOG.log"
exit "$rc"
