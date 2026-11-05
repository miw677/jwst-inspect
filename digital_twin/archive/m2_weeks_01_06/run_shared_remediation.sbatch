#!/bin/bash
#SBATCH -J dt-remediate
#SBATCH -p batch
#SBATCH --gres=shard:user:32
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=30:00:00
#SBATCH -o /data/scratch/%u/logs/dt_remediate_%j.log

# Full shared-GPU release regeneration followed by acceptance, interface, and non-mutation gates.
set -euo pipefail

TEAM="${DT_TEAM_ROOT:-/data/groups/digital_twin}"
PY="${DT_PYTHON_ROOT:-/data/shared/env/miniforge3/envs/jwst-dt/bin}"
EXPECTED_UUID="${DT_EXPECTED_SHARED_GPU_UUID:-GPU-0663d34b-8e26-1cbf-1839-95829593d38c}"
EXPECTED_SHARDS="${DT_EXPECTED_SHARED_SHARDS:-32}"
EXPECTED_CPUS="${DT_EXPECTED_CAPTURE_CPUS:-32}"
EXPECTED_MIN_MIB="${DT_EXPECTED_SHARED_GPU_MIN_MIB:-97887}"
PACKAGE="${DT_RELEASE_PACKAGE:-/data/shared/assets/jwst_inspect_scene_v1_1}"
EVIDENCE="${DT_REMEDIATION_EVIDENCE:-$TEAM/docs/evidence/remediation_${SLURM_JOB_ID}}"
LOGDIR="${DT_REMEDIATION_LOGDIR:-/data/scratch/$USER/logs}"
GPU_SAMPLE_INTERVAL_S="${DT_GPU_SAMPLE_INTERVAL_S:-5}"
export ENROOT_DATA_PATH="${DT_ENROOT_DATA_PATH:-/data/scratch/$USER/enroot-data}"
mkdir -p "$EVIDENCE" "$LOGDIR" "$ENROOT_DATA_PATH"

unset MLFLOW_TRACKING_USERNAME MLFLOW_TRACKING_PASSWORD MLFLOW_CRED_FILE
readarray -t GPU_ROWS < <(nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader,nounits)
if [ "${#GPU_ROWS[@]}" -ne 1 ]; then
  echo "shared remediation refused: detected ${#GPU_ROWS[@]} visible GPUs, expected 1" >&2
  exit 10
fi
IFS=',' read -r DETECTED_UUID DETECTED_NAME DETECTED_MIB <<< "${GPU_ROWS[0]}"
DETECTED_UUID="${DETECTED_UUID// /}"
DETECTED_MIB="${DETECTED_MIB// /}"
if [ "$DETECTED_UUID" != "$EXPECTED_UUID" ] || [ "$DETECTED_MIB" -lt "$EXPECTED_MIN_MIB" ]; then
  echo "shared remediation refused: detected uuid=$DETECTED_UUID memory_mib=$DETECTED_MIB expected_uuid=$EXPECTED_UUID expected_min_mib=$EXPECTED_MIN_MIB" >&2
  exit 11
fi
if [ "${SLURM_SHARDS_ON_NODE:-0}" -ne "$EXPECTED_SHARDS" ]; then
  echo "shared remediation refused: detected shards=${SLURM_SHARDS_ON_NODE:-0} expected=$EXPECTED_SHARDS" >&2
  exit 12
fi
if [ "${SLURM_CPUS_ON_NODE:-0}" -lt "$EXPECTED_CPUS" ]; then
  echo "shared remediation refused: detected cpus=${SLURM_CPUS_ON_NODE:-0} expected_min=$EXPECTED_CPUS" >&2
  exit 13
fi
echo "shared remediation preflight job=${SLURM_JOB_ID} shards=${SLURM_SHARDS_ON_NODE} cpus=${SLURM_CPUS_ON_NODE} release_workers=${DT_RELEASE_CAPTURE_WORKERS:-3} filmstrip_workers=${DT_FILMSTRIP_CAPTURE_WORKERS:-1} uuid=$DETECTED_UUID name=${DETECTED_NAME# } memory_mib=$DETECTED_MIB mlflow=optional_disabled evidence=$EVIDENCE"

GPU_SAMPLES="$EVIDENCE/gpu_samples.csv"
if [ ! -s "$GPU_SAMPLES" ]; then
  printf 'timestamp,uuid,utilization_gpu_pct,memory_used_mib,memory_total_mib,temperature_c,power_w\n' > "$GPU_SAMPLES"
fi
nvidia-smi -i "$EXPECTED_UUID" --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits --loop="$GPU_SAMPLE_INTERVAL_S" >> "$GPU_SAMPLES" &
GPU_MONITOR_PID=$!
cleanup() {
  kill "$GPU_MONITOR_PID" 2>/dev/null || true
  wait "$GPU_MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT

export DT_RUN_MODE=full
export DT_WEEKS="${DT_WEEKS:-01 02 03 04 05 06}"
export DT_CACHE_REFRESH="${DT_CACHE_REFRESH:-false}"
export DT_EXPORT_ON_GREEN="${DT_EXPORT_ON_GREEN:-1}"
export DT_KIT_WARMUP_MAX_STEPS="${DT_KIT_WARMUP_MAX_STEPS:-16}"
export DT_RENDER_BASELINE_WARMUP_MAX_FRAMES="${DT_RENDER_BASELINE_WARMUP_MAX_FRAMES:-16}"
bash "$TEAM/run_weeks_optimized.sbatch"

CHAIN_JOBS="${DT_CHAIN_BASE_JOB_IDS:+${DT_CHAIN_BASE_JOB_IDS},}$SLURM_JOB_ID"
"$PY/python" "$TEAM/src/programs/acceptance_matrix.py" --team-root "$TEAM" --job "$CHAIN_JOBS" --out "$EVIDENCE/acceptance_matrix.csv"
"$PY/python" "$TEAM/src/programs/x01_artifact_gate.py" --out "$EVIDENCE/x01_artifact_gate.json"
"$PY/python" "$TEAM/src/programs/interface_verify.py" --team-root "$TEAM" --job "$CHAIN_JOBS" --out "$TEAM/interface/interface_verification_v1.json"

PROTECTED="$TEAM/interface/downstream_smoke_records.json $TEAM/interface/glare_review_record.json"
sha256sum $PROTECTED > "$EVIDENCE/interface_before.sha256"
PYTHONDONTWRITEBYTECODE=1 "$PY/python" -m pytest -p no:cacheprovider "$TEAM/tests" -q -rs | tee "$EVIDENCE/pytest.log"
sha256sum $PROTECTED > "$EVIDENCE/interface_after.sha256"
if ! diff -u "$EVIDENCE/interface_before.sha256" "$EVIDENCE/interface_after.sha256" > "$EVIDENCE/interface_hash_diff.txt"; then
  echo "shared remediation failed: full pytest changed the published interface; see $EVIDENCE/interface_hash_diff.txt" >&2
  exit 14
fi

"$PY/python" "$TEAM/src/programs/interface_verify.py" --team-root "$TEAM" --job "$CHAIN_JOBS" --out "$TEAM/interface/interface_verification_v1.json"
"$PY/python" "$TEAM/src/programs/acceptance_report.py" \
  --stage "$PACKAGE/jwst_inspect_scene_v1_1.usda" \
  --contract "$PACKAGE/scene_contract_v1.yaml" \
  --renders "$PACKAGE/validation_renders" \
  --manifest "$PACKAGE/asset_manifest.csv" \
  --package-root "$PACKAGE" \
  --frames-doc "$PACKAGE/coordinate_frames.md" \
  --min-renders "${DT_ACCEPTANCE_MIN_RENDERS:-12}" \
  --min-bound-fraction "${DT_ACCEPTANCE_MIN_BOUND_FRACTION:-0.95}" \
  --out "$EVIDENCE/acceptance_report.json"

cp "$TEAM/interface/interface_verification_v1.json" "$EVIDENCE/interface_verification_v1.json"
echo "shared remediation finished job=${SLURM_JOB_ID} package=$PACKAGE evidence=$EVIDENCE interface_unchanged=true"
