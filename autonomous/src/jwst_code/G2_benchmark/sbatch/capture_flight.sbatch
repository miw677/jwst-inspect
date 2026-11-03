#!/usr/bin/env bash
#SBATCH --job-name=g2-capture-flight
#SBATCH --partition=interactive
#SBATCH --gres=shard:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:30:00
#SBATCH --signal=USR1@180
#SBATCH --no-requeue
#SBATCH --output=/data/scratch/%u/jwst_output/G2_model_output/captures/logs/%x_%j.log
#
# Fly one segmentation collection flight and publish its capture source (G2_benchmark/capture/collect_flight.py):
# Scripted on JWST, Option B RT/PT/GT archived every 50 steps, one Isaac process in the Isaac Lab environment (not the
# Isaac Sim container), closed when the region flow is done (or at MAX_STEPS with TOTAL=1). Interactive jobs up to
# 3 h need no GPU plan. Slurm opens the log before this script runs, so create its folder first, then submit from the
# package root:
#   mkdir -p /data/scratch/$USER/jwst_output/G2_model_output/captures/logs
#   RUN_ID=<new id> SEED=<seed> REGIONS="mirror solar_array" KIT_CACHE_SLOT=0 \
#     sbatch --job-name=g2cap-<seed> --export=ALL G2_benchmark/sbatch/capture_flight.sbatch
# Required: RUN_ID (new raw/<RUN_ID>), SEED, KIT_CACHE_SLOT ('default' reuses the warm cache of Live flights; N gives
# this flight $HOME/.cache/jwst_inspect/g2_capture_N, cold the first time), and REGIONS (1-3 regions in flight order)
# or TOTAL=1 (whole-JWST Total NBV to MAX_STEPS, no region flow).
# Optional: MAX_STEPS (16000), CAPTURES_ROOT (default <output root>/G2_model_output/captures; a test root keeps the
# training index clean, and captures are never moved afterwards because archive paths are literal), SOURCE_EXPORT=0
# (TOTAL=1 only: fly without the export, the A/B check), INSPECTION_ROOT, ISAACLAB_ROOT, JWST_STREAM_PUBLIC_IP.
# Concurrent flights need different KIT_CACHE_SLOTs (a busy slot is refused at start). Running jobs share the
# account's slice ceiling (6 by default, 12 with an admin grant); a job past it waits in the queue.
# The wrapper drops inherited JWST_REGION_FLOW, JWST_BC_CASE_REQUEST, GROUP2_MANUAL_STORAGE_ROOT, KIT_PORTABLE_ROOT,
# ENABLE_CAMERAS, HEADLESS, LIVESTREAM and XR and gives every flight path explicitly; PYTHONPATH and JWST_OUTPUT_ROOT
# (the default captures root) still pass through --export=ALL.
# Signals: USR1 180 s before the time limit and TERM become a cooperative Stop once the flight runs (it saves, then the
# export is checked and published). Isaac starts with USR1 ignored, so that warning cannot kill it during startup or
# shutdown; a TERM then still ends the Isaac process, and that flight is not published.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "A capture flight needs a GPU Slurm allocation; submit with sbatch, not bash." >&2
    exit 64
fi
if [[ -z "${RUN_ID:-}" || -z "${SEED:-}" || -z "${KIT_CACHE_SLOT:-}" ]]; then
    echo "Set RUN_ID, SEED and KIT_CACHE_SLOT (default or a slot number)." >&2
    exit 64
fi
if [[ "${TOTAL:-0}" == 1 && -n "${REGIONS:-}" ]] || [[ "${TOTAL:-0}" != 1 && -z "${REGIONS:-}" ]]; then
    echo "Set either REGIONS (1-3 regions in flight order) or TOTAL=1, not both (--export=ALL passes stale values)." >&2
    exit 64
fi
if [[ "${SOURCE_EXPORT:-1}" != 0 && "${SOURCE_EXPORT:-1}" != 1 ]] \
        || [[ "${SOURCE_EXPORT:-1}" == 0 && "${TOTAL:-0}" != 1 ]]; then
    echo "SOURCE_EXPORT=0 is only the A/B check of TOTAL=1 flights (--export=ALL passes stale values)." >&2
    exit 64
fi

export OMNI_KIT_ACCEPT_EULA=Y ACCEPT_EULA=Y PRIVACY_CONSENT=Y
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1

INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
if [[ ! -f "${INSPECTION_ROOT}/G2_benchmark/capture/collect_flight.py" ]]; then
    echo "Submit from the jwst_code package root or set INSPECTION_ROOT: ${INSPECTION_ROOT}" >&2
    exit 66
fi
if [[ ! -r "${ISAACLAB_ROOT}/env_isaaclab/bin/activate" ]]; then
    echo "Isaac Lab environment not found under ${ISAACLAB_ROOT}" >&2
    exit 66
fi

args=(--run-id "${RUN_ID}" --seed "${SEED}" --kit-cache-slot "${KIT_CACHE_SLOT}")
if [[ "${TOTAL:-0}" == 1 ]]; then
    args+=(--total)
else
    read -r -a regions <<< "${REGIONS}"
    args+=(--regions "${regions[@]}")
fi
if [[ -n "${MAX_STEPS:-}" ]]; then args+=(--max-steps "${MAX_STEPS}"); fi
if [[ -n "${CAPTURES_ROOT:-}" ]]; then args+=(--captures-root "${CAPTURES_ROOT}"); fi
if [[ "${SOURCE_EXPORT:-1}" == 0 ]]; then args+=(--no-source-export); fi

source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"
echo "[g2-capture] job=${SLURM_JOB_ID} host=$(hostname) package=${INSPECTION_ROOT} ${args[*]}"
srun --kill-on-bad-exit=1 python -u -B -m G2_benchmark.capture.collect_flight "${args[@]}"
