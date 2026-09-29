#!/usr/bin/env bash

set -euo pipefail
umask 077

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

INSPECTION_ROOT="${INSPECTION_ROOT:-/home/${USER}/jwst_inspect/autonomous/src/jwst_code}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
SCENE_USD="${SCENE_USD:-${INSPECTION_ROOT}/autonomous/scenes/simple_scene.usd}"
SCENE_SOURCE="${SCENE_SOURCE:-simple}"
GROUP1_SCENE_USD="${GROUP1_SCENE_USD:-/data/shared/assets/jwst_inspect_scene_v1.usd}"
TARGET_USD="${TARGET_USD:-}"
CONTROLLER="${CONTROLLER:-scripted}"
# POLICY_CHECKPOINT is shared by learned policies; retain the existing shell option.
POLICY_CHECKPOINT="${POLICY_CHECKPOINT-${PPO_CHECKPOINT:-}}"
RUN_CONFIG="${RUN_CONFIG:-}"
RUN_ID="${RUN_ID:-}"
if [[ -n "${RUN_CONFIG}" ]]; then
    RUN_CONFIG="$(realpath -- "${RUN_CONFIG}")"
    [[ -r "${RUN_CONFIG}" ]] || exit 66
fi
export RUN_CONFIG RUN_ID
OBSERVATION_SOURCE="${OBSERVATION_SOURCE:-truth}"
GROUP2_FACTORY_ROOT="${GROUP2_FACTORY_ROOT:-}"
GROUP2_CAPTURE_EVERY="${GROUP2_CAPTURE_EVERY:-1}"
GROUP2_PT_SPP="${GROUP2_PT_SPP:-128}"
GROUP2_WIDTH="${GROUP2_WIDTH:-1920}"
GROUP2_HEIGHT="${GROUP2_HEIGHT:-1080}"
GROUP2_SAVE_MODE="${GROUP2_SAVE_MODE:-0}"
GROUP2_KEEP_EPISODES="${GROUP2_KEEP_EPISODES:-3}"
GROUP2_STORAGE_ROOT="${GROUP2_STORAGE_ROOT:-}"
GROUP2_RETENTION_ROOT="${GROUP2_RETENTION_ROOT:-}"
EPISODES="${EPISODES:-3}"
SEED="${SEED:-20260904}"
ABORT_EVERY="${ABORT_EVERY:-0}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES}}"
MAX_STEPS="${MAX_STEPS:-2400}"
DISPLAY_SPEED="${DISPLAY_SPEED:-4}"
REQUIRE_GREEN="${REQUIRE_GREEN:-0}"
# 1 keeps continuous inspection (gate not applicable); 0 runs bounded episodes for the gate.
CONTINUOUS="${CONTINUOUS:-1}"
# Control steps between a commanded and an applied wrench; 1 is the FreeFlyerConfig default.
LATENCY_STEPS="${LATENCY_STEPS:-1}"
STREAM_PARTITION="${STREAM_PARTITION:-interactive}"
GPU_SHARDS="${GPU_SHARDS:-}"
TIME_LIMIT="${TIME_LIMIT:-01:00:00}"
if [[ -n "${SLURM_JOB_ID:-}" && ( "${SLURM_JOB_PARTITION:-}" == "cpu" || "${SLURM_JOB_QOS:-}" == "cpuonly" ) ]]; then
    echo "WebRTC requires a GPU allocation; leave the CPU job and launch from the login shell or Dashboard." >&2
    exit 64
fi
JWST_STREAM_PUBLIC_IP="${JWST_STREAM_PUBLIC_IP:-}"
JWST_STREAM_SIGNAL_PORT="${JWST_STREAM_SIGNAL_PORT:-49100}"
JWST_STREAM_UDP_PORT="${JWST_STREAM_UDP_PORT:-47998}"
STREAM_WIDTH="${STREAM_WIDTH:-1920}"
STREAM_HEIGHT="${STREAM_HEIGHT:-1080}"
VALIDATION_FRAME="${VALIDATION_FRAME:-}"
run_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ID="${RUN_ID:-${run_stamp}_$$}"
if [[ -z "${OUT_DIR:-}" ]]; then
    RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-${JWST_DASHBOARD_ROOT:-/data/scratch/${USER}/jwst_dashboard}}"
    OUT_DIR="${RUN_OUTPUT_ROOT}/${RUN_ID}/metrics"
    if [[ -z "${GROUP2_STORAGE_ROOT}" ]]; then
        GROUP2_STORAGE_ROOT="${RUN_OUTPUT_ROOT}/${RUN_ID}/group2_capture"
        GROUP2_RETENTION_ROOT="${GROUP2_RETENTION_ROOT:-${RUN_OUTPUT_ROOT}}"
    fi
fi

case "${SCENE_SOURCE}" in
    simple|group1) ;;
    *)
        echo "SCENE_SOURCE must be simple or group1" >&2
        exit 64
        ;;
esac
case "${CONTINUOUS}" in
    0|1) ;;
    *)
        echo "CONTINUOUS must be 0 or 1" >&2
        exit 64
        ;;
esac
case "${LATENCY_STEPS}" in
    ''|*[!0-9]*)
        echo "LATENCY_STEPS must be a non-negative integer" >&2
        exit 64
        ;;
esac
if [[ -z "${GPU_SHARDS}" ]]; then
    if [[ "${SCENE_SOURCE}" == "group1" ]]; then
        GPU_SHARDS=8
    else
        GPU_SHARDS=2
    fi
fi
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
if ! [[ "${DISPLAY_SPEED}" =~ ^[1-9][0-9]*$ ]]; then
    echo "DISPLAY_SPEED must be a positive integer" >&2
    exit 64
fi
if [[ -z "${SLURM_JOB_ID:-}" ]] && ! [[ "${GPU_SHARDS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPU_SHARDS must be a positive integer" >&2
    exit 64
fi
if [[ -n "${GROUP2_FACTORY_ROOT}" ]]; then
    if ! [[ "${GROUP2_SAVE_MODE}" =~ ^[0-3]$ && "${GROUP2_KEEP_EPISODES}" =~ ^[1-5]$ ]]; then
        echo "GROUP2_SAVE_MODE must be 0/1/2/3; GROUP2_KEEP_EPISODES must be 1/2/3/4/5" >&2
        exit 64
    fi
fi
for value_name in JWST_STREAM_SIGNAL_PORT JWST_STREAM_UDP_PORT STREAM_WIDTH STREAM_HEIGHT; do
    value="${!value_name}"
    if ! [[ "${value}" =~ ^[1-9][0-9]*$ ]]; then
        echo "${value_name} must be a positive integer" >&2
        exit 64
    fi
done
if (( JWST_STREAM_SIGNAL_PORT > 65535 || JWST_STREAM_UDP_PORT > 65535 )); then
    echo "WebRTC ports must be between 1 and 65535" >&2
    exit 64
fi

# Validate both the selected target and the Group 3 Inspector template before
# starting an interactive allocation.  The Group 1 composition reuses the
# local Inspector while replacing the surrounding scene.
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

if [[ -z "${JWST_STREAM_PUBLIC_IP}" ]] && command -v ip >/dev/null 2>&1; then
    JWST_STREAM_PUBLIC_IP="$(
        ip -4 -o addr show dev tailscale0 2>/dev/null \
            | awk 'NR == 1 { split($4, address, "/"); print address[1] }' \
            || true
    )"
fi
if [[ -z "${JWST_STREAM_PUBLIC_IP}" ]]; then
    echo "Could not determine the Tailscale IPv4 address; set JWST_STREAM_PUBLIC_IP" >&2
    exit 64
fi

export INSPECTION_ROOT ISAACLAB_ROOT SCENE_USD SCENE_SOURCE
export GROUP1_SCENE_USD TARGET_USD
export CONTROLLER OBSERVATION_SOURCE POLICY_CHECKPOINT
export GROUP2_FACTORY_ROOT GROUP2_CAPTURE_EVERY GROUP2_PT_SPP GROUP2_WIDTH GROUP2_HEIGHT
export GROUP2_SAVE_MODE GROUP2_KEEP_EPISODES GROUP2_STORAGE_ROOT GROUP2_RETENTION_ROOT
export EPISODES SEED ABORT_EVERY ABORT_TRIGGER_STEP GATE_MIN_EPISODES
export MAX_STEPS DISPLAY_SPEED REQUIRE_GREEN CONTINUOUS LATENCY_STEPS OUT_DIR
export JWST_STREAM_PUBLIC_IP JWST_STREAM_SIGNAL_PORT JWST_STREAM_UDP_PORT
export STREAM_WIDTH STREAM_HEIGHT
export VALIDATION_FRAME
mkdir -p "${OUT_DIR}"

cat <<EOF
------------------------------------------------------------------
Autonomous inspection interactive WebRTC run through Isaac/PhysX
  Scene source: ${SCENE_SOURCE}
  Observation:  ${OBSERVATION_SOURCE}
  Controller:   ${CONTROLLER}
  Policy checkpoint: ${POLICY_CHECKPOINT:-none}
  Local scene:  ${SCENE_USD}
  Group 1 USD:  ${GROUP1_SCENE_USD}
  Target-only:  ${TARGET_USD:-none}
  Episodes:     ${EPISODES}
  Display speed: ${DISPLAY_SPEED}x render stride
  Output:       ${OUT_DIR}
  Server IP:    ${JWST_STREAM_PUBLIC_IP}
  Signal port:  ${JWST_STREAM_SIGNAL_PORT}
  Stream port:  ${JWST_STREAM_UDP_PORT}
  Resolution:   ${STREAM_WIDTH}x${STREAM_HEIGHT}
  Dynamic resize: enabled
  Validation frame: ${VALIDATION_FRAME:-disabled}
  Group 2 capture root: ${GROUP2_FACTORY_ROOT:-disabled}
  Group 2 image cache: ${GROUP2_STORAGE_ROOT}
  Group 2 save mode / episodes per mode: ${GROUP2_SAVE_MODE} / ${GROUP2_KEEP_EPISODES}

Do not click Connect until "VIEWPORT READY" appears below. First-launch
shader compilation can take several minutes. Reconnect after readiness if needed.
Press Ctrl-C here to stop this run.
------------------------------------------------------------------
EOF

# Request resources only at the allocation boundary. The submit policy may
# clamp shard counts; each step must inherit the
# actual allocation instead of repeating the original shard request.
launch=(srun)
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    launch=(salloc
        --partition="${STREAM_PARTITION}"
        --gres="shard:${GPU_SHARDS}"
        --cpus-per-task=8
        --mem=32G
        --time="${TIME_LIMIT}"
        srun)
fi
"${launch[@]}" bash -lc '
        set -euo pipefail
        source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
        cd "${INSPECTION_ROOT}"
        # The Python entrypoint owns runtime checks and the versioned cache for every flight mode.
        kit_args="--/exts/omni.kit.livestream.app/primaryStream/publicIp=${JWST_STREAM_PUBLIC_IP} --/exts/omni.kit.livestream.app/primaryStream/signalPort=${JWST_STREAM_SIGNAL_PORT} --/exts/omni.kit.livestream.app/primaryStream/streamPort=${JWST_STREAM_UDP_PORT} --/exts/omni.kit.livestream.app/primaryStream/allowDynamicResize=true --/app/window/width=${STREAM_WIDTH} --/app/window/height=${STREAM_HEIGHT} --/app/renderer/resolution/width=${STREAM_WIDTH} --/app/renderer/resolution/height=${STREAM_HEIGHT}"
        run_args=(
            python -u -B -m launchers.run_autonomous
            # Livestream opens the WebRTC service; the Kit visualizer keeps
            # the viewport render loop advancing during DirectRLEnv.step().
            # Do not add --enable_cameras: this demo streams a USD viewport,
            # not the minimal Isaac Lab offscreen sensor-camera experience.
            --livestream 2
            --viz kit
            --kit_args "${kit_args}"
            --device cuda:0
            --episodes "${EPISODES}"
            --seed "${SEED}"
            --abort-every "${ABORT_EVERY}"
            --abort-trigger-step "${ABORT_TRIGGER_STEP}"
            --gate-min-episodes "${GATE_MIN_EPISODES}"
            --max-steps "${MAX_STEPS}"
            --continuous "${CONTINUOUS}"
            --latency-steps "${LATENCY_STEPS}"
            --display-speed "${DISPLAY_SPEED}"
            --out-dir "${OUT_DIR}"
            --controller "${CONTROLLER}"
            --observation-source "${OBSERVATION_SOURCE}"
            --scene-source "${SCENE_SOURCE}"
            --scene-usd "${SCENE_USD}"
            --group1-scene-usd "${GROUP1_SCENE_USD}"
            --group2-storage-root "${GROUP2_STORAGE_ROOT}"
            --group2-retention-root "${GROUP2_RETENTION_ROOT}"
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
        if [[ -n "${GROUP2_FACTORY_ROOT}" ]]; then
            run_args+=(--group2-factory-root "${GROUP2_FACTORY_ROOT}"
                       --group2-capture-every "${GROUP2_CAPTURE_EVERY}"
                       --group2-resolution "${GROUP2_WIDTH}" "${GROUP2_HEIGHT}"
                       --group2-pt-spp "${GROUP2_PT_SPP}"
                       --group2-save-mode "${GROUP2_SAVE_MODE}"
                       --group2-keep-episodes "${GROUP2_KEEP_EPISODES}")
        fi
        if [[ "${REQUIRE_GREEN}" == "1" ]]; then
            run_args+=(--require-green)
        fi
        if [[ -n "${VALIDATION_FRAME}" ]]; then
            run_args+=(--capture-frame "${VALIDATION_FRAME}")
        fi
        "${run_args[@]}"
        if [[ -n "${VALIDATION_FRAME}" && ! -s "${VALIDATION_FRAME}" ]]; then
            echo "Viewport validation frame was not created: ${VALIDATION_FRAME}" >&2
            exit 1
        fi
    '
