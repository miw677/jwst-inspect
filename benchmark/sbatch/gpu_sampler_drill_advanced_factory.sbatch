#!/bin/bash
#SBATCH --partition=batch
#SBATCH --time=2-00:00:00
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=g2-02-frame-drill-advanced
#SBATCH --output=/data/scratch/chuang/g2_02_drill_advanced_%j.log

# Ported from gpu_sampler_drill.sbatch to run factory-advanced-engineering-baseline
# instead of the retired 12_synthetic_data_factory. Same crash-retry loop.
# Requires the config's randomization.frame_indexed_reseed: true, and uses
# FACTORY_RESUME_RUN_ID / FACTORY_SKIP_EXISTING_FRAMES to resume across
# retries (see factory/experiment.py and scripts/generate_dataset.py).
set -euo pipefail

# Fixed hash seed: set/dict iteration order otherwise varies per
# process and breaks byte-identical reruns.
export PYTHONHASHSEED=0

REPO="${JWST_REPO:-${SLURM_SUBMIT_DIR:-${PWD}}}"
# Prefers the benchmark/ copy: the root tree may be the pre-MR-10 version, and this
# drill depends on the G2-02 RNG-resume fix that only the benchmark/ copy carries.
PROJECT_ROOT=""
for _c in "${REPO}/benchmark/factory-advanced-engineering-baseline" "${REPO}/factory-advanced-engineering-baseline"; do
  if [ -d "${_c}" ]; then PROJECT_ROOT="${_c}"; break; fi
done
if [ -z "${PROJECT_ROOT}" ]; then
  echo "ERROR: factory-advanced-engineering-baseline not found under ${REPO}[/benchmark]." >&2
  exit 1
fi
CONTAINER="/data/shared/containers/isaac-sim-6.0.1.sqsh"
CONFIG_NAME="${CONFIG_NAME:-jwst_advanced_engineering.yaml}"
RESUME_RUN_ID="${FACTORY_RESUME_RUN_ID:-}"
SAMPLER="${REPO}/benchmark/src/validation/sample_gpu_utilization.py"
if [ ! -f "${SAMPLER}" ]; then
  echo "Set JWST_REPO to the repository root containing benchmark/, or submit from it." >&2
  exit 1
fi

MAX_RETRIES="${FACTORY_MAX_CRASH_RETRIES:-5}"
STALL_WINDOW_SECONDS="${FACTORY_STALL_WINDOW_SECONDS:-1200}"
POLL_INTERVAL_SECONDS="${FACTORY_POLL_INTERVAL_SECONDS:-30}"

OUT_DIR="/data/scratch/chuang/g2_02_drill_advanced_${SLURM_JOB_ID}"
mkdir -p "${OUT_DIR}"
GPU_SAMPLES="${OUT_DIR}/gpu_samples.jsonl"

echo "Slurm Job ID: ${SLURM_JOB_ID}"
echo "Project root: ${PROJECT_ROOT}"
echo "Config: ${CONFIG_NAME}"
echo "Resume run id: ${RESUME_RUN_ID:-<none, fresh run>}"
echo "GPU samples path: ${GPU_SAMPLES}"

python3 "${SAMPLER}" --out "${GPU_SAMPLES}" &
SAMPLER_PID=$!

attempt=0
final_exit_code=1

while [ "${attempt}" -le "${MAX_RETRIES}" ]; do

    attempt_log="${OUT_DIR}/attempt_${attempt}.log"
    echo ""
    echo "=== Attempt ${attempt}/${MAX_RETRIES}, resume_run_id=${RESUME_RUN_ID:-<none>}, log=${attempt_log} ==="

    srun \
        --container-image="${CONTAINER}" \
        --no-container-entrypoint \
        --container-writable \
        --container-mounts=/data:/data \
        --export=ALL,FACTORY_RESUME_RUN_ID="${RESUME_RUN_ID}",FACTORY_SKIP_EXISTING_FRAMES=1 \
        bash -c "
            cd '${PROJECT_ROOT}' &&
            /isaac-sim/python.sh \
                scripts/generate_dataset.py \
                'configs/${CONFIG_NAME}' \
                --/renderer/multiGpu/enabled=false
        " > "${attempt_log}" 2>&1 &
    SRUN_PID=$!

    crash_detected=0

    while kill -0 "${SRUN_PID}" 2>/dev/null; do

        sleep "${POLL_INTERVAL_SECONDS}"

        if grep -q "Out of resource descriptors" "${attempt_log}" 2>/dev/null; then
            echo "Liveness probe: RTX descriptor error, killing"
            crash_detected=1
            kill "${SRUN_PID}" 2>/dev/null || true
            sleep 5
            kill -9 "${SRUN_PID}" 2>/dev/null || true
            break
        fi

        last_write_epoch=$(stat -c %Y "${attempt_log}" 2>/dev/null || echo 0)
        now_epoch=$(date +%s)
        quiet_seconds=$((now_epoch - last_write_epoch))

        if [ "${quiet_seconds}" -ge "${STALL_WINDOW_SECONDS}" ]; then
            echo "Liveness probe: no output for ${quiet_seconds}s, killing"
            crash_detected=1
            kill "${SRUN_PID}" 2>/dev/null || true
            sleep 5
            kill -9 "${SRUN_PID}" 2>/dev/null || true
            break
        fi

    done

    if wait "${SRUN_PID}"; then
        exit_code=0
    else
        exit_code=$?
    fi

    cat "${attempt_log}"

    if [ "${crash_detected}" -eq 0 ] && [ "${exit_code}" -eq 0 ]; then
        echo "Attempt ${attempt} succeeded"
        final_exit_code=0
        break
    fi

    echo "Attempt ${attempt} failed (exit_code=${exit_code}, crash_detected=${crash_detected})"

    if [ "${attempt}" -eq "${MAX_RETRIES}" ]; then
        echo "Retry budget exhausted"
        break
    fi

    new_run_id=$(grep -A1 "^Run ID:$" "${attempt_log}" 2>/dev/null | tail -1 | tr -d ' ' || true)

    if [ -n "${new_run_id}" ]; then
        RESUME_RUN_ID="${new_run_id}"
        echo "Will resume run_id=${RESUME_RUN_ID} on next attempt"
    else
        echo "Could not extract run_id, cannot retry"
        break
    fi

    attempt=$((attempt + 1))

done

kill "${SAMPLER_PID}" || true
wait "${SAMPLER_PID}" 2>/dev/null || true

echo "GPU sampler stopped, samples at ${GPU_SAMPLES}"

if [ "${final_exit_code}" -ne 0 ]; then
    echo "FATAL: did not reach a clean completion within ${MAX_RETRIES} retries"
fi

exit "${final_exit_code}"
