#!/usr/bin/env bash
#SBATCH --job-name=hzhang-autonomous-batch
#SBATCH --partition=batch
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/scratch/%u/autonomous_batch_%j.log

set -euo pipefail
umask 077

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

INSPECTION_ROOT="${INSPECTION_ROOT:-/home/${USER}/jwst_inspect/autonomous/src/jwst_code}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
SCENE_USD="${SCENE_USD:-${INSPECTION_ROOT}/scenes/simple_scene.usd}"
SCENE_SOURCE="${SCENE_SOURCE:-simple}"
GROUP1_SCENE_USD="${GROUP1_SCENE_USD:-/data/shared/assets/jwst_inspect_scene_v1.usd}"
TARGET_USD="${TARGET_USD:-}"
CONTROLLER="${CONTROLLER:-scripted}"
PPO_CHECKPOINT="${PPO_CHECKPOINT:-}"
RUN_CONFIG="${RUN_CONFIG:-}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID}}"
if [[ -n "${RUN_CONFIG}" ]]; then
    RUN_CONFIG="$(realpath -- "${RUN_CONFIG}")"
    [[ -r "${RUN_CONFIG}" ]] || exit 66
fi
export RUN_CONFIG RUN_ID
OBSERVATION_SOURCE="${OBSERVATION_SOURCE:-truth}"
EPISODES="${EPISODES:-2}"
SEED="${SEED:-20260904}"
ABORT_EVERY="${ABORT_EVERY:-2}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES}}"
MAX_STEPS="${MAX_STEPS:-2400}"
if [[ -z "${OUT_DIR:-}" ]]; then
    RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-/data/scratch/${USER}/jwst_batch}"
    OUT_DIR="${RUN_OUTPUT_ROOT}/${RUN_ID}/${SCENE_SOURCE}"
    if [[ -z "${GROUP2_STORAGE_ROOT:-}" ]]; then
        GROUP2_STORAGE_ROOT="${RUN_OUTPUT_ROOT}/${RUN_ID}/group2_capture"
        GROUP2_RETENTION_ROOT="${GROUP2_RETENTION_ROOT:-${RUN_OUTPUT_ROOT}}"
    fi
fi
GROUP2_STORAGE_ROOT="${GROUP2_STORAGE_ROOT:-}"
GROUP2_RETENTION_ROOT="${GROUP2_RETENTION_ROOT:-}"
REQUIRE_GREEN="${REQUIRE_GREEN:-1}"

case "${SCENE_SOURCE}" in
    simple|group1) ;;
    *)
        echo "SCENE_SOURCE must be simple or group1" >&2
        exit 64
        ;;
esac
case "${CONTROLLER}" in
    scripted|ppo) ;;
    *)
        echo "CONTROLLER must be scripted or ppo" >&2
        exit 64
        ;;
esac
if [[ "${CONTROLLER}" == "ppo" ]]; then
    if [[ -z "${PPO_CHECKPOINT}" || ! -f "${PPO_CHECKPOINT}" || ! -r "${PPO_CHECKPOINT}" ]]; then
        echo "CONTROLLER=ppo requires a readable PPO_CHECKPOINT file" >&2
        exit 66
    fi
    PPO_CHECKPOINT="$(realpath -- "${PPO_CHECKPOINT}")"
    if [[ ! -r "$(dirname -- "${PPO_CHECKPOINT}")/params/agent.yaml" ]]; then
        echo "PPO_CHECKPOINT requires sibling params/agent.yaml" >&2
        exit 66
    fi
elif [[ -n "${PPO_CHECKPOINT}" ]]; then
    echo "PPO_CHECKPOINT requires CONTROLLER=ppo" >&2
    exit 64
fi
case "${OBSERVATION_SOURCE}" in
    truth) ;;
    group2_rt|group2_pt)
        echo "OBSERVATION_SOURCE=${OBSERVATION_SOURCE} is reserved but not runnable: Group 2 has not published a compatible target-relative state model/checkpoint" >&2
        exit 64
        ;;
    *)
        echo "OBSERVATION_SOURCE must currently be truth" >&2
        exit 64
        ;;
esac
if [[ "${SCENE_SOURCE}" == "group1" && -n "${TARGET_USD}" ]]; then
    echo "TARGET_USD is only valid with SCENE_SOURCE=simple" >&2
    exit 64
fi

# Fail before requesting Isaac imports when the selected scene contract cannot
# be composed.  Group 1 still needs the local scene as the Inspector template.
if [[ ! -d "${INSPECTION_ROOT}" ]]; then
    echo "INSPECTION_ROOT does not exist: ${INSPECTION_ROOT}" >&2
    exit 66
fi
if [[ ! -r "${ISAACLAB_ROOT}/env_isaaclab/bin/activate" ]]; then
    echo "Isaac Lab environment is not readable under ${ISAACLAB_ROOT}" >&2
    exit 66
fi
if [[ ! -r "${SCENE_USD}" ]]; then
    echo "Local Inspector scene is not readable: ${SCENE_USD}" >&2
    exit 66
fi
if [[ "${SCENE_SOURCE}" == "group1" && ! -r "${GROUP1_SCENE_USD}" ]]; then
    echo "Group 1 scene is not readable: ${GROUP1_SCENE_USD}" >&2
    exit 66
fi
if [[ -n "${TARGET_USD}" && ! -r "${TARGET_USD}" ]]; then
    echo "Target-only USD is not readable: ${TARGET_USD}" >&2
    exit 66
fi

mkdir -p "${OUT_DIR}"
source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"

run_args=(
    python -u -B -m autonomous.run_autonomous
    # Isaac Lab 3.0 is headless by default when --viz/--livestream is absent.
    --device cuda:0
    --episodes "${EPISODES}"
    --seed "${SEED}"
    --abort-every "${ABORT_EVERY}"
    --abort-trigger-step "${ABORT_TRIGGER_STEP}"
    --gate-min-episodes "${GATE_MIN_EPISODES}"
    --max-steps "${MAX_STEPS}"
    --out-dir "${OUT_DIR}"
    --group2-storage-root "${GROUP2_STORAGE_ROOT}"
    --group2-retention-root "${GROUP2_RETENTION_ROOT}"
    --controller "${CONTROLLER}"
    --observation-source "${OBSERVATION_SOURCE}"
    --scene-source "${SCENE_SOURCE}"
    --scene-usd "${SCENE_USD}"
    --group1-scene-usd "${GROUP1_SCENE_USD}"
)
if [[ -n "${RUN_CONFIG}" ]]; then
    run_args+=(--run-config "${RUN_CONFIG}")
fi
if [[ -n "${RUN_ID}" ]]; then
    run_args+=(--run-id "${RUN_ID}")
fi
if [[ -n "${TARGET_USD}" ]]; then
    run_args+=(--target-usd "${TARGET_USD}")
fi
if [[ "${CONTROLLER}" == "ppo" ]]; then
    run_args+=(--checkpoint "${PPO_CHECKPOINT}")
fi
if [[ "${REQUIRE_GREEN}" == "1" ]]; then
    run_args+=(--require-green)
fi

echo "Autonomous Isaac/PhysX output: ${OUT_DIR}"
echo "Scene source: ${SCENE_SOURCE}"
echo "Observation source: ${OBSERVATION_SOURCE}"
echo "Controller: ${CONTROLLER}"
echo "PPO checkpoint: ${PPO_CHECKPOINT:-none}"
echo "Local inspector template: ${SCENE_USD}"
echo "Group 1 scene: ${GROUP1_SCENE_USD}"
echo "Target-only override: ${TARGET_USD:-none}"
srun "${run_args[@]}"
