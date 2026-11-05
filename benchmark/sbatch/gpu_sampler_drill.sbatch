#!/bin/bash
#SBATCH --partition=batch
#SBATCH --time=2-00:00:00
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=g2-02-frame-drill
#SBATCH --output=/data/scratch/chuang/g2_02_drill_%j.log

# G2-02 1,000-frame drill with the GPU sampler attached. Generalized version
# of gpu_sampler_smoke_test.sbatch: config and frame count are knobs, not
# hardcoded, so the same script serves the 20-frame smoke test and the real
# drill. Runs the git-tracked Factory copy (12_synthetic_data_factory), never
# the live tree at /data/groups/benchmark/synthetic_data_factory, so
# FACTORY_RESUME_RUN_ID checkpoint/resume applies. project.root in the config
# is inert here (scene.usd and output.directory both resolve absolute), so
# PROJECT_ROOT only has to be right for config-path resolution and cwd.
#
# Supervised retry: the "Out of resource descriptors!" RTX crash
# (2026-09-03, jobs 3953/3958/3959) does not always exit the container
# process, it can hang instead (job 3959 sat "RUNNING" in Slurm for ~3h
# after the fatal with no new frames). This script watches each attempt's
# own log for that fatal marker or a stall, kills the attempt if either
# fires, extracts the run_id it was working on, and resumes it as the next
# attempt, up to a bounded retry count. Every kill is preceded by a printed
# liveness probe, per the project's timeout discipline: nothing is killed
# on a wall-clock guess alone.
set -euo pipefail

REPO="${JWST_REPO:-${SLURM_SUBMIT_DIR:-${PWD}}}"
# Prefers the benchmark/ copy: the root tree may be the pre-MR-10 version, and this
# drill depends on the G2-02 RNG-resume fix that only the benchmark/ copy carries.
PROJECT_ROOT=""
for _c in "${REPO}/benchmark/12_synthetic_data_factory" "${REPO}/12_synthetic_data_factory"; do
  if [ -d "${_c}" ]; then PROJECT_ROOT="${_c}"; break; fi
done
if [ -z "${PROJECT_ROOT}" ]; then
  echo "ERROR: 12_synthetic_data_factory not found under ${REPO}[/benchmark]." >&2
  exit 1
fi
CONTAINER="/data/shared/containers/isaac-sim-6.0.1.sqsh"
CONFIG_NAME="${CONFIG_NAME:-jwst_advanced_engineering.yaml}"
FRAMES="${FRAMES:-1000}"
RESUME_RUN_ID="${FACTORY_RESUME_RUN_ID:-}"
SAMPLER="${REPO}/benchmark/src/validation/sample_gpu_utilization.py"
if [ ! -f "${SAMPLER}" ]; then
  echo "Set JWST_REPO to the repository root containing benchmark/, or submit from it." >&2
  exit 1
fi

# Retry/liveness knobs. Stall window default (1200s) is sized with ~2x
# headroom over the largest quiet gap measured in a real healthy 1000-frame
# completion (565s, job 3970, /data/scratch/chuang/g2_02_drill_3970.log).
MAX_RETRIES="${FACTORY_MAX_CRASH_RETRIES:-5}"
STALL_WINDOW_SECONDS="${FACTORY_STALL_WINDOW_SECONDS:-1200}"
POLL_INTERVAL_SECONDS="${FACTORY_POLL_INTERVAL_SECONDS:-30}"

OUT_DIR="/data/scratch/chuang/g2_02_drill_${SLURM_JOB_ID}"
mkdir -p "${OUT_DIR}"
GPU_SAMPLES="${OUT_DIR}/gpu_samples.jsonl"

echo "Slurm Job ID: ${SLURM_JOB_ID}"
echo "Project root: ${PROJECT_ROOT}"
echo "Config: ${CONFIG_NAME}"
echo "Frames: ${FRAMES}"
echo "Resume run id: ${RESUME_RUN_ID:-<none, fresh run>}"
echo "GPU samples path: ${GPU_SAMPLES}"
echo "Max crash retries: ${MAX_RETRIES}"
echo "Stall window seconds: ${STALL_WINDOW_SECONDS}"
echo "Poll interval seconds: ${POLL_INTERVAL_SECONDS}"

python3 "${SAMPLER}" --out "${GPU_SAMPLES}" &
SAMPLER_PID=$!
echo "GPU sampler PID: ${SAMPLER_PID}"

attempt=0
final_exit_code=1

while [ "${attempt}" -le "${MAX_RETRIES}" ]; do

    attempt_log="${OUT_DIR}/attempt_${attempt}.log"
    echo ""
    echo "=== Attempt ${attempt}/${MAX_RETRIES}, resume_run_id=${RESUME_RUN_ID:-<none, fresh run>}, log=${attempt_log} ==="

    srun \
        --container-image="${CONTAINER}" \
        --no-container-entrypoint \
        --container-writable \
        --container-mounts=/data:/data \
        --export=ALL,FACTORY_FRAMES_OVERRIDE="${FRAMES}",FACTORY_PROJECT_ROOT="${PROJECT_ROOT}",FACTORY_RESUME_RUN_ID="${RESUME_RUN_ID}" \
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

            echo "Liveness probe: Fatal RTX descriptor error found in ${attempt_log}, pid ${SRUN_PID} process state: $(ps -o stat= -p "${SRUN_PID}" 2>/dev/null || echo gone), killing"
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

            echo "Liveness probe: no log output for ${quiet_seconds}s (stall window ${STALL_WINDOW_SECONDS}s), pid ${SRUN_PID} process state: $(ps -o stat= -p "${SRUN_PID}" 2>/dev/null || echo gone), log mtime epoch ${last_write_epoch}, killing"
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

        echo "Attempt ${attempt} succeeded (exit_code=0)"
        final_exit_code=0
        break

    fi

    echo "Attempt ${attempt} failed (exit_code=${exit_code}, crash_detected=${crash_detected})"

    if [ "${attempt}" -eq "${MAX_RETRIES}" ]; then

        echo "Retry budget exhausted at attempt ${attempt}, not retrying further"
        break

    fi

    new_run_id=$(grep -A1 "^Run ID:$" "${attempt_log}" 2>/dev/null | tail -1 | tr -d ' ' || true)

    if [ -n "${new_run_id}" ]; then

        RESUME_RUN_ID="${new_run_id}"
        echo "Will resume run_id=${RESUME_RUN_ID} on next attempt"

    else

        echo "Could not extract a run_id from ${attempt_log}; cannot safely retry, stopping"
        break

    fi

    attempt=$((attempt + 1))

done

kill "${SAMPLER_PID}" || true
wait "${SAMPLER_PID}" 2>/dev/null || true

echo ""
echo "GPU sampler stopped, samples at ${GPU_SAMPLES}"
echo "sample count: $(wc -l < "${GPU_SAMPLES}" 2>/dev/null || echo 0)"

if [ "${final_exit_code}" -ne 0 ]; then
    echo "FATAL: did not reach a clean completion within ${MAX_RETRIES} retries"
fi

exit "${final_exit_code}"
