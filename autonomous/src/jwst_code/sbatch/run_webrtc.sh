#!/usr/bin/env bash

set -euo pipefail
umask 077

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

INSPECTION_ROOT="${INSPECTION_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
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
RUN_ID="${RUN_ID:-}"
if [[ -n "${RUN_CONFIG}" ]]; then
    RUN_CONFIG="$(realpath -- "${RUN_CONFIG}")"
    [[ -r "${RUN_CONFIG}" ]] || exit 66
fi
export RUN_CONFIG RUN_ID
OBSERVATION_SOURCE="${OBSERVATION_SOURCE:-truth}"
GROUP2_FACTORY_ROOT="${GROUP2_FACTORY_ROOT:-}"
GROUP2_CAPTURE_EVERY="${GROUP2_CAPTURE_EVERY:-100}"
GROUP2_PT_SPP="${GROUP2_PT_SPP:-128}"
GROUP2_WIDTH="${GROUP2_WIDTH:-2464}"
GROUP2_HEIGHT="${GROUP2_HEIGHT:-2056}"
GROUP2_SAVE_MODE="${GROUP2_SAVE_MODE:-0}"
GROUP2_KEEP_EPISODES="${GROUP2_KEEP_EPISODES:-5}"
GROUP2_STORAGE_ROOT="${GROUP2_STORAGE_ROOT:-}"
GROUP2_RETENTION_ROOT="${GROUP2_RETENTION_ROOT:-}"
U2_HANDOFF_ROOT="${U2_HANDOFF_ROOT:-}"
# Shared Python defaults or saved JSON supply omitted episode/seed/step controls.
if [[ -v CONTINUOUS && "${CONTINUOUS}" != "0" && "${CONTINUOUS}" != "1" ]]; then
    echo "CONTINUOUS must be 0 or 1 when supplied" >&2
    exit 64
fi
ABORT_EVERY="${ABORT_EVERY:-0}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES:-1}}"
DISPLAY_SPEED="${DISPLAY_SPEED:-4}"
REQUIRE_GREEN="${REQUIRE_GREEN:-0}"
STREAM_PARTITION="${STREAM_PARTITION:-interactive}"
GPU_SHARDS="${GPU_SHARDS:-}"
TIME_LIMIT="${TIME_LIMIT:-01:00:00}"
# Resource flags are consumed before salloc; the Python flight cannot resize an existing allocation.
flight_args=()
while (( $# )); do
    case "$1" in
        --gpu-slices|--gpu-time-limit)
            if (( $# < 2 )); then echo "$1 requires a value" >&2; exit 64; fi
            if [[ -n "${SLURM_JOB_ID:-}" ]]; then
                echo "$1 belongs to the outer allocation; use sbatch --gres/--time before starting this job." >&2
                exit 64
            fi
            if [[ "$1" == --gpu-slices ]]; then GPU_SHARDS="$2"; else TIME_LIMIT="$2"; fi
            shift 2 ;;
        *) flight_args+=("$1"); shift ;;
    esac
done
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
    RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-${JWST_OUTPUT_ROOT:-${JWST_DASHBOARD_ROOT:-${JWST_CLI_ROOT:-/data/scratch/${USER}/jwst_output}}}}"
    policy_output="${CONTROLLER}"
    if [[ "${CONTROLLER}" != "scripted" ]]; then policy_output="${CONTROLLER}/flights"; fi
    OUT_DIR="${RUN_OUTPUT_ROOT}/${policy_output}/cli/webrtc/${RUN_ID}/metrics"
    export JWST_OUTPUT_ROOT="${RUN_OUTPUT_ROOT}"
    # Python resolves capture paths after JSON and terminal delivery-option overrides.
fi
# The stream server must not see interrupted epoll waits: the workstation's power governor freezes and thaws a GPU
# job's step cgroups every second to apply a GPU share, and NVIDIA's StreamSDK (Poco PollSet) doubles its event vector
# on every interrupted wait until the worker is killed at its memory limit (2026-10-29). sbatch/eintr_shim.c restarts
# such waits on worker threads; it is built here, next to the run's metrics, and preloaded into the worker.
# JWST_EINTR_SHIM=0 runs without it (an unattended streamed flight then dies within a minute of the first freeze).
EINTR_SHIM_SO=""
if [[ "${JWST_EINTR_SHIM:-1}" != "0" ]]; then
    shim_dir="${OUT_DIR%/metrics}"
    shim_src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/eintr_shim.c"
    if mkdir -p "${shim_dir}" 2>/dev/null && command -v gcc >/dev/null 2>&1 \
       && gcc -O2 -shared -fPIC -o "${shim_dir}/eintr_shim.so" "${shim_src}" -ldl 2>/dev/null; then
        EINTR_SHIM_SO="${shim_dir}/eintr_shim.so"
    else
        echo "eintr_shim.so was not built (no gcc, or ${shim_dir} not writable); the stream worker runs without it" >&2
    fi
fi
export EINTR_SHIM_SO

case "${SCENE_SOURCE}" in
    simple|group1) ;;
    *)
        echo "SCENE_SOURCE must be simple or group1" >&2
        exit 64
        ;;
esac
if [[ -z "${GPU_SHARDS}" ]]; then
    GPU_SHARDS=4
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
export GROUP1_SCENE_MODE GROUP1_SCENE_USD TARGET_USD
export CONTROLLER OBSERVATION_SOURCE POLICY_CHECKPOINT
export GROUP2_FACTORY_ROOT GROUP2_CAPTURE_EVERY GROUP2_PT_SPP GROUP2_WIDTH GROUP2_HEIGHT
export GROUP2_SAVE_MODE GROUP2_KEEP_EPISODES GROUP2_STORAGE_ROOT GROUP2_RETENTION_ROOT
export U2_HANDOFF_ROOT
export EPISODES SEED ABORT_EVERY ABORT_TRIGGER_STEP GATE_MIN_EPISODES
export MAX_STEPS CONTINUOUS DISPLAY_SPEED REQUIRE_GREEN OUT_DIR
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
  Episodes:     ${EPISODES:-from run configuration}
  Display speed: ${DISPLAY_SPEED}x render stride
  Output:       ${OUT_DIR}
  Server IP:    ${JWST_STREAM_PUBLIC_IP}
  Signal port:  ${JWST_STREAM_SIGNAL_PORT}
  Stream port:  ${JWST_STREAM_UDP_PORT}
  Resolution:   ${STREAM_WIDTH}x${STREAM_HEIGHT}
  Stream size:    fixed; browser display scales to fit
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
        kit_args="--/exts/omni.kit.livestream.app/primaryStream/publicIp=${JWST_STREAM_PUBLIC_IP} --/exts/omni.kit.livestream.app/primaryStream/signalPort=${JWST_STREAM_SIGNAL_PORT} --/exts/omni.kit.livestream.app/primaryStream/streamPort=${JWST_STREAM_UDP_PORT} --/exts/omni.kit.livestream.app/primaryStream/allowDynamicResize=false --/app/window/width=${STREAM_WIDTH} --/app/window/height=${STREAM_HEIGHT} --/app/renderer/resolution/width=${STREAM_WIDTH} --/app/renderer/resolution/height=${STREAM_HEIGHT}${JWST_KIT_EXTRA_ARGS:+ ${JWST_KIT_EXTRA_ARGS}}"
        run_args=(
            ${JWST_WORKER_PREFIX:-}
            python -u -B -m launchers.run_autonomous
            # Livestream opens the WebRTC service; the Kit visualizer keeps
            # the viewport render loop advancing during DirectRLEnv.step().
            # Do not add --enable_cameras: this demo streams a USD viewport,
            # not the minimal Isaac Lab offscreen sensor-camera experience.
            --livestream 2
            --viz kit
            --kit_args "${kit_args}"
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
            --controller "${CONTROLLER}"
            --observation-source "${OBSERVATION_SOURCE}"
            --scene-source "${SCENE_SOURCE}"
            --scene-usd "${SCENE_USD}"
            --group1-scene-usd "${GROUP1_SCENE_USD}"
            --group1-scene-mode "${GROUP1_SCENE_MODE}"
            --group2-storage-root "${GROUP2_STORAGE_ROOT}"
            --group2-retention-root "${GROUP2_RETENTION_ROOT}"
            --u2-handoff-root "${U2_HANDOFF_ROOT}"
        )
        if [[ -n "${GROUP2_OPTION:-}" ]]; then run_args+=(--group2-option "${GROUP2_OPTION}"); fi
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
        if [[ -v CONTINUOUS ]]; then
            run_args+=(--continuous "${CONTINUOUS}")
        fi
        if [[ -n "${VALIDATION_FRAME}" ]]; then
            run_args+=(--capture-frame "${VALIDATION_FRAME}")
        fi
        run_args+=("$@")
        if [[ -n "${EINTR_SHIM_SO:-}" ]]; then export LD_PRELOAD="${EINTR_SHIM_SO}${LD_PRELOAD:+:${LD_PRELOAD}}"; fi
        "${run_args[@]}"
        if [[ -n "${VALIDATION_FRAME}" && ! -s "${VALIDATION_FRAME}" ]]; then
            echo "Viewport validation frame was not created: ${VALIDATION_FRAME}" >&2
            exit 1
        fi
    ' jwst-webrtc "${flight_args[@]}"
