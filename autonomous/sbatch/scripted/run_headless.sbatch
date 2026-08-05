#!/usr/bin/env bash
#SBATCH --job-name=hzhang-scripted-headless
#SBATCH --partition=batch
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/scratch/%u/scripted_headless_%j.log

set -euo pipefail
umask 077

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

SCRIPTED_ROOT="${SCRIPTED_ROOT:-/home/${USER}/jwst_inspect/autonomous/src/scripted}"
PILOT_SCRIPT="${PILOT_SCRIPT:-/data/shared/project/bin/_pilot_microsat.py}"
ISAAC_IMAGE="${ISAAC_IMAGE:-/data/shared/containers/isaac-sim-6.0.1.sqsh}"
PILOT_CACHE="${PILOT_CACHE:-/data/shared/ov-cache/kit-6.0/${USER}}"
EPISODES="${EPISODES:-2}"
SEED="${SEED:-20260904}"
ABORT_EVERY="${ABORT_EVERY:-2}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES}}"
MAX_STEPS="${MAX_STEPS:-2400}"
CONTROL_DT="${CONTROL_DT:-0.1}"
OUT_DIR="${OUT_DIR:-/data/scratch/${USER}/scripted_headless_${SLURM_JOB_ID}}"
REQUIRE_GREEN="${REQUIRE_GREEN:-1}"

export PILOT_POLICY_PATH="${SCRIPTED_ROOT}"
export PILOT_POLICY="policy.pilot_policy:create"
export PILOT_POLICY_EPISODES="${EPISODES}"
# The Group 3 adapter owns timeout so it can persist the final state first.
export PILOT_POLICY_MAX_STEPS=0
export PILOT_CONTROL_DT="${CONTROL_DT}"
export PILOT_HIDE_UI=1
export PILOT_OUT="${OUT_DIR}/pilot_native"
export PILOT_SCRIPTED_OUT_DIR="${OUT_DIR}"
export PILOT_SCRIPTED_MODE=headless
export PILOT_SCRIPTED_MAX_STEPS="${MAX_STEPS}"
export PILOT_SCRIPTED_ABORT_EVERY="${ABORT_EVERY}"
export PILOT_SCRIPTED_ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP}"
export PILOT_SCRIPTED_GATE_MIN_EPISODES="${GATE_MIN_EPISODES}"
export PILOT_START="${PILOT_START:-27.6,-3.2,25.2}"
export JWST_KEEPOUT_M="${JWST_KEEPOUT_M:-20.0}"
# The native Pilot computes and prints 2*pi/N_CW, so zero is invalid.
# A warp of 1 keeps the real L2 CW term effectively negligible for this demo.
export PILOT_TIME_WARP="${PILOT_TIME_WARP:-1.0}"
export PILOT_PHYS_HZ="${PILOT_PHYS_HZ:-60}"
export PILOT_THRUST_N="${PILOT_THRUST_N:-6.0}"
export PILOT_TORQUE_NM="${PILOT_TORQUE_NM:-0.6}"
export PILOT_PHOTOMETER_RES="${PILOT_PHOTOMETER_RES:-64}"
export PILOT_MAX_SESSION_S="${PILOT_MAX_SESSION_S:-3600}"
export PILOT_JWST="${TARGET_USD:-}"
export PILOT_CRAFT_USD="${INSPECTOR_USD:-}"

mkdir -p "${OUT_DIR}"
echo "Scripted Headless output: ${OUT_DIR}"
echo "Canonical Pilot runtime: ${PILOT_SCRIPT}"

srun \
    --container-image="${ISAAC_IMAGE}" \
    --no-container-entrypoint \
    --container-writable \
    --container-mounts="/data:/data,/home/${USER}:/home/${USER},${PILOT_CACHE}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin" \
    --container-env="OMNI_KIT_ACCEPT_EULA,ACCEPT_EULA,PRIVACY_CONSENT,SEED,PILOT_SCRIPT,PILOT_POLICY_PATH,PILOT_POLICY,PILOT_POLICY_EPISODES,PILOT_POLICY_MAX_STEPS,PILOT_CONTROL_DT,PILOT_HIDE_UI,PILOT_OUT,PILOT_SCRIPTED_OUT_DIR,PILOT_SCRIPTED_MODE,PILOT_SCRIPTED_MAX_STEPS,PILOT_SCRIPTED_ABORT_EVERY,PILOT_SCRIPTED_ABORT_TRIGGER_STEP,PILOT_SCRIPTED_GATE_MIN_EPISODES,PILOT_START,JWST_KEEPOUT_M,PILOT_TIME_WARP,PILOT_PHYS_HZ,PILOT_THRUST_N,PILOT_TORQUE_NM,PILOT_PHOTOMETER_RES,PILOT_MAX_SESSION_S,PILOT_JWST,PILOT_CRAFT_USD" \
    bash -lc '
        set -euo pipefail
        unset CONDA_PREFIX PYTHONPATH
        cd /data/shared/project/bin
        /isaac-sim/python.sh -u -B "${PILOT_SCRIPT:-/data/shared/project/bin/_pilot_microsat.py}"
    '

gate_path="$(find "${OUT_DIR}/metrics" -maxdepth 1 -name '*_gate.json' -type f | sort | tail -n 1)"
if [[ -z "${gate_path}" ]]; then
    echo "No scripted gate JSON was produced" >&2
    exit 1
fi
echo "Scripted gate: ${gate_path}"
if [[ "${REQUIRE_GREEN}" == "1" ]] && ! grep -q '"gate_green": true' "${gate_path}"; then
    echo "Scripted gate is not green" >&2
    exit 2
fi
