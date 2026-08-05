#!/usr/bin/env bash
#SBATCH --job-name=hzhang-scripted-headless
#SBATCH --partition=batch
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/scratch/%u/scripted_headless_%j.log

set -euo pipefail
umask 077

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

SCRIPTED_ROOT="${SCRIPTED_ROOT:-/home/${USER}/jwst_inspect/autonomous/src/scripted}"
ISAAC_IMAGE="${ISAAC_IMAGE:-/data/shared/containers/isaac-sim-6.0.1.sqsh}"
PILOT_CACHE="${PILOT_CACHE:-/data/shared/ov-cache/kit-6.0/${USER}}"
EPISODES="${EPISODES:-2}"
SEED="${SEED:-20260904}"
ABORT_EVERY="${ABORT_EVERY:-2}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES}}"
MAX_STEPS="${MAX_STEPS:-2400}"
OUT_DIR="${OUT_DIR:-/data/scratch/${USER}/scripted_headless_${SLURM_JOB_ID}}"
REQUIRE_GREEN="${REQUIRE_GREEN:-1}"
TARGET_USD="${TARGET_USD:-}"
INSPECTOR_USD="${INSPECTOR_USD:-}"

mkdir -p "${OUT_DIR}"

export SCRIPTED_ROOT EPISODES SEED ABORT_EVERY ABORT_TRIGGER_STEP
export GATE_MIN_EPISODES MAX_STEPS OUT_DIR REQUIRE_GREEN
export TARGET_USD INSPECTOR_USD

echo "Scripted Headless output: ${OUT_DIR}"
srun \
    --container-image="${ISAAC_IMAGE}" \
    --no-container-entrypoint \
    --container-writable \
    --container-mounts="/data:/data,/home/${USER}:/home/${USER},${PILOT_CACHE}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin" \
    --container-env="OMNI_KIT_ACCEPT_EULA,ACCEPT_EULA,PRIVACY_CONSENT,SCRIPTED_ROOT,EPISODES,SEED,ABORT_EVERY,ABORT_TRIGGER_STEP,GATE_MIN_EPISODES,MAX_STEPS,OUT_DIR,REQUIRE_GREEN,TARGET_USD,INSPECTOR_USD" \
    bash -lc '
        set -euo pipefail
        unset CONDA_PREFIX PYTHONPATH
        cd "${SCRIPTED_ROOT}"

        command=(
            /isaac-sim/python.sh -u -B benchmark/run_scripted.py
            --mode headless
            --episodes "${EPISODES}"
            --seed "${SEED}"
            --abort-every "${ABORT_EVERY}"
            --abort-trigger-step "${ABORT_TRIGGER_STEP}"
            --gate-min-episodes "${GATE_MIN_EPISODES}"
            --max-steps "${MAX_STEPS}"
            --out-dir "${OUT_DIR}"
        )
        if [[ -n "${TARGET_USD}" ]]; then
            command+=(--target-usd "${TARGET_USD}")
        fi
        if [[ -n "${INSPECTOR_USD}" ]]; then
            command+=(--inspector-usd "${INSPECTOR_USD}")
        fi
        if [[ "${REQUIRE_GREEN}" == "1" ]]; then
            command+=(--require-green)
        fi

        printf "Running:"
        printf " %q" "${command[@]}"
        printf "\n"
        "${command[@]}"
    '
