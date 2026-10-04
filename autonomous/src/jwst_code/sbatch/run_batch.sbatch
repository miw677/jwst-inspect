#!/usr/bin/env bash
#SBATCH --job-name=jwst-autonomous-batch
#SBATCH --partition=batch
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/scratch/%u/autonomous_batch_%j.log

set -euo pipefail
umask 077
if [[ -z "${SLURM_JOB_ID:-}" || "${SLURM_JOB_PARTITION:-}" == "cpu" || "${SLURM_JOB_QOS:-}" == "cpuonly" ]]; then
    echo "Headless requires a GPU Slurm allocation; submit with sbatch, not bash on the login/CPU node." >&2
    exit 64
fi

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

# Slurm spools this script elsewhere: submit from the package root or set INSPECTION_ROOT explicitly.
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
SCENE_USD="${SCENE_USD:-${INSPECTION_ROOT}/autonomous/scenes/simple_scene.usd}"
SCENE_SOURCE="${SCENE_SOURCE:-group1}"
GROUP1_SCENE_MODE="${GROUP1_SCENE_MODE:-jwst}"
GROUP1_SCENE_USD="${GROUP1_SCENE_USD:-}"
TARGET_USD="${TARGET_USD:-}"
CONTROLLER="${CONTROLLER:-scripted}"
# POLICY_CHECKPOINT is shared by learned policies; retain the existing shell option.
POLICY_CHECKPOINT="${POLICY_CHECKPOINT-${PPO_CHECKPOINT:-}}"
RUN_CONFIG="${RUN_CONFIG:-}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID}}"
if [[ -n "${RUN_CONFIG}" ]]; then
    RUN_CONFIG="$(realpath -- "${RUN_CONFIG}")"
    [[ -r "${RUN_CONFIG}" ]] || exit 66
fi
export RUN_CONFIG RUN_ID
OBSERVATION_SOURCE="${OBSERVATION_SOURCE:-truth}"
# Shared Python defaults or saved JSON supply omitted episode/seed/step controls.
if [[ -v CONTINUOUS && "${CONTINUOUS}" != "0" && "${CONTINUOUS}" != "1" ]]; then
    echo "CONTINUOUS must be 0 or 1 when supplied" >&2
    exit 64
fi
ABORT_EVERY="${ABORT_EVERY:-0}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES:-1}}"
DISPLAY_SPEED="${DISPLAY_SPEED:-4}"
if [[ -z "${OUT_DIR:-}" ]]; then
    RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-${JWST_OUTPUT_ROOT:-${JWST_DASHBOARD_ROOT:-${JWST_CLI_ROOT:-/data/scratch/${USER}/jwst_output}}}}"
    policy_output="${CONTROLLER}"
    if [[ "${CONTROLLER}" != "scripted" ]]; then policy_output="${CONTROLLER}/flights"; fi
    OUT_DIR="${RUN_OUTPUT_ROOT}/${policy_output}/cli/headless/${RUN_ID}/metrics"
    export JWST_OUTPUT_ROOT="${RUN_OUTPUT_ROOT}"
    if [[ "${CONTROLLER}" == "scripted" && -z "${GROUP2_STORAGE_ROOT:-}" ]]; then
        GROUP2_STORAGE_ROOT="${RUN_OUTPUT_ROOT}/group2/auto_capture/${RUN_ID}"
        GROUP2_RETENTION_ROOT="${GROUP2_RETENTION_ROOT:-${RUN_OUTPUT_ROOT}/group2/auto_capture}"
        export GROUP2_MANUAL_STORAGE_ROOT="${RUN_OUTPUT_ROOT}/group2/manual_capture/${RUN_ID}"
    fi
    if [[ "${CONTROLLER}" =~ ^(scripted|bc)$ && -z "${U2_HANDOFF_ROOT:-}" ]]; then
        U2_HANDOFF_ROOT="${RUN_OUTPUT_ROOT}/group2/u2_handoff/${CONTROLLER}/${RUN_ID}"
    fi
fi
GROUP2_STORAGE_ROOT="${GROUP2_STORAGE_ROOT:-}"
GROUP2_RETENTION_ROOT="${GROUP2_RETENTION_ROOT:-}"
U2_HANDOFF_ROOT="${U2_HANDOFF_ROOT:-}"
REQUIRE_GREEN="${REQUIRE_GREEN:-0}"

case "${SCENE_SOURCE}" in
    simple|group1) ;;
    *)
        echo "SCENE_SOURCE must be simple or group1" >&2
        exit 64
        ;;
esac
# Policy names and model bundle contents are validated by the registered Python integration.
# Resolve an explicit file here so changing directories cannot reinterpret a caller-relative path.
if [[ -n "${POLICY_CHECKPOINT}" ]]; then
    if [[ ! -f "${POLICY_CHECKPOINT}" || ! -r "${POLICY_CHECKPOINT}" ]]; then
        echo "POLICY_CHECKPOINT must be a readable model file" >&2
        exit 66
    fi
    POLICY_CHECKPOINT="$(realpath -- "${POLICY_CHECKPOINT}")"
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

# Check explicit paths here; the Python scene adapter selects Group 1's default composition by mode.
if [[ ! -d "${INSPECTION_ROOT}" ]]; then
    echo "INSPECTION_ROOT does not exist: ${INSPECTION_ROOT}" >&2
    exit 66
fi
if [[ ! -r "${ISAACLAB_ROOT}/env_isaaclab/bin/activate" ]]; then
    echo "Isaac Lab environment is not readable under ${ISAACLAB_ROOT}" >&2
    exit 66
fi
if [[ "${SCENE_SOURCE}" == "simple" && ! -r "${SCENE_USD}" ]]; then
    echo "Simple scene is not readable: ${SCENE_USD}" >&2
    exit 66
fi
if [[ "${SCENE_SOURCE}" == "group1" && -n "${GROUP1_SCENE_USD}" && ! -r "${GROUP1_SCENE_USD}" ]]; then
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

if [[ -n "${BC_WORKFLOW_REQUEST:-}" ]]; then
    srun python -u -B -m launchers.run_bc_workflow --request "${BC_WORKFLOW_REQUEST}"
    exit $?
fi

run_args=(
    python -u -B -m launchers.run_autonomous
    # Force physics-only even when the login shell inherits livestream/visualizer settings.
    --livestream 0
    --viz none
)
if [[ -v EPISODES ]]; then run_args+=(--episodes "${EPISODES}"); fi
if [[ -v SEED ]]; then run_args+=(--seed "${SEED}"); fi
run_args+=(
    --abort-every "${ABORT_EVERY}"
    --abort-trigger-step "${ABORT_TRIGGER_STEP}"
    --gate-min-episodes "${GATE_MIN_EPISODES}"
)
if [[ -v MAX_STEPS ]]; then run_args+=(--max-steps "${MAX_STEPS}"); fi
run_args+=(
    --display-speed "${DISPLAY_SPEED}"
    --out-dir "${OUT_DIR}"
    --group2-storage-root "${GROUP2_STORAGE_ROOT}"
    --group2-retention-root "${GROUP2_RETENTION_ROOT}"
    --u2-handoff-root "${U2_HANDOFF_ROOT}"
    --controller "${CONTROLLER}"
    --observation-source "${OBSERVATION_SOURCE}"
    --scene-source "${SCENE_SOURCE}"
    --scene-usd "${SCENE_USD}"
    --group1-scene-usd "${GROUP1_SCENE_USD}"
    --group1-scene-mode "${GROUP1_SCENE_MODE}"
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
if [[ -n "${POLICY_CHECKPOINT}" ]]; then
    run_args+=(--checkpoint "${POLICY_CHECKPOINT}")
fi
if [[ "${REQUIRE_GREEN}" == "1" ]]; then
    run_args+=(--require-green)
fi
if [[ -v CONTINUOUS ]]; then
    run_args+=(--continuous "${CONTINUOUS}")
fi
# Pass terminal options as arguments, preserving spaces and avoiding shell re-evaluation.
run_args+=("$@")

echo "Autonomous Isaac/PhysX output: ${OUT_DIR}"
echo "Scene source: ${SCENE_SOURCE}"
echo "Observation source: ${OBSERVATION_SOURCE}"
echo "Controller: ${CONTROLLER}"
echo "Policy checkpoint: ${POLICY_CHECKPOINT:-none}"
echo "Local inspector template: ${SCENE_USD}"
echo "Group 1 scene: ${GROUP1_SCENE_USD}"
echo "Target-only override: ${TARGET_USD:-none}"
srun "${run_args[@]}"
