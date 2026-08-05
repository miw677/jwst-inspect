#!/usr/bin/env bash

set -euo pipefail
umask 077

SLOT_BASE_TCP="${JWST_STREAM_TCP_BASE:-49100}"
SLOT_BASE_UDP="${JWST_STREAM_UDP_BASE:-47998}"
SLOT_MAX="${JWST_STREAM_SLOTS:-10}"

if [[ -z "${JWST_STREAM_PUBLIC_IP:-}" ]]; then
    TS_IFACE="${JWST_TS_IFACE:-tailscale0}"
    JWST_STREAM_PUBLIC_IP="$(
        ip -4 -o addr show "${TS_IFACE}" 2>/dev/null \
            | awk '{print $4}' \
            | cut -d/ -f1 \
            | head -n 1
    )"
fi
if [[ -z "${JWST_STREAM_PUBLIC_IP}" ]]; then
    echo "Could not determine the WebRTC IP from ${TS_IFACE:-tailscale0}" >&2
    exit 1
fi

if [[ -z "${JWST_STREAM_SIGNAL_PORT:-}" ]]; then
    start_slot=$(( $(id -u) % SLOT_MAX ))
    for ((offset = 0; offset < SLOT_MAX; offset++)); do
        slot=$(( (start_slot + offset) % SLOT_MAX ))
        candidate=$(( SLOT_BASE_TCP + slot ))
        if ! ss -tln "( sport = :${candidate} )" | grep -q ":${candidate}"; then
            JWST_STREAM_SIGNAL_PORT="${candidate}"
            JWST_STREAM_UDP_PORT=$(( SLOT_BASE_UDP + slot ))
            break
        fi
    done
fi

if [[ -z "${JWST_STREAM_SIGNAL_PORT:-}" ]]; then
    echo "No free WebRTC signaling port was found" >&2
    exit 1
fi
if [[ -z "${JWST_STREAM_UDP_PORT:-}" ]]; then
    JWST_STREAM_UDP_PORT=$((
        SLOT_BASE_UDP + JWST_STREAM_SIGNAL_PORT - SLOT_BASE_TCP
    ))
fi

export JWST_STREAM_PUBLIC_IP JWST_STREAM_SIGNAL_PORT JWST_STREAM_UDP_PORT
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

SCRIPTED_ROOT="${SCRIPTED_ROOT:-/home/${USER}/jwst_inspect/autonomous/src/scripted}"
ISAAC_IMAGE="${ISAAC_IMAGE:-/data/shared/containers/isaac-sim-6.0.1.sqsh}"
PILOT_CACHE="${PILOT_CACHE:-/data/shared/ov-cache/kit-6.0/${USER}}"
EPISODES="${EPISODES:-3}"
SEED="${SEED:-20260904}"
ABORT_EVERY="${ABORT_EVERY:-3}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES}}"
MAX_STEPS="${MAX_STEPS:-2400}"
CONTROLLER="${CONTROLLER:-scripted}"
LINGER_SECONDS="${LINGER_SECONDS:-300}"
REQUIRE_GREEN="${REQUIRE_GREEN:-1}"
PILOT_PHYS_HZ="${PILOT_PHYS_HZ:-60}"
PILOT_ENABLE_PHOTOMETER="${PILOT_ENABLE_PHOTOMETER:-0}"
GPU_SHARDS="${GPU_SHARDS:-4}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEMORY="${MEMORY:-48G}"
TIME_LIMIT="${TIME_LIMIT:-00:30:00}"
STREAM_PARTITION="${STREAM_PARTITION:-interactive}"
run_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-/data/scratch/${USER}/scripted_webrtc_${run_stamp}}"

export SCRIPTED_ROOT EPISODES SEED ABORT_EVERY ABORT_TRIGGER_STEP
export GATE_MIN_EPISODES MAX_STEPS CONTROLLER LINGER_SECONDS
export REQUIRE_GREEN OUT_DIR PILOT_PHYS_HZ PILOT_ENABLE_PHOTOMETER
export TARGET_USD="${TARGET_USD:-}" INSPECTOR_USD="${INSPECTOR_USD:-}"

mkdir -p "${OUT_DIR}"

cat <<EOF
------------------------------------------------------------------
Scripted WebRTC
  Server:      ${JWST_STREAM_PUBLIC_IP}
  Signal port: ${JWST_STREAM_SIGNAL_PORT}
  Stream port: ${JWST_STREAM_UDP_PORT}
  Output:      ${OUT_DIR}
  Physics:     ${PILOT_PHYS_HZ} Hz
  Photometer:  ${PILOT_ENABLE_PHOTOMETER} (set 1 for live luminance)

Open Isaac Sim WebRTC Streaming Client 2.0 and connect after the
terminal prints PILOT ready. Press Ctrl-C here to stop.
------------------------------------------------------------------
EOF

srun \
    -p "${STREAM_PARTITION}" \
    --job-name=hzhang-scripted-webrtc \
    --gres=shard:"${GPU_SHARDS}" \
    --cpus-per-task="${CPUS_PER_TASK}" \
    --mem="${MEMORY}" \
    --time="${TIME_LIMIT}" \
    --container-image="${ISAAC_IMAGE}" \
    --no-container-entrypoint \
    --container-writable \
    --container-mounts="/data:/data,/home/${USER}:/home/${USER},${PILOT_CACHE}:/isaac-sim/kit/cache,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin" \
    --container-env="OMNI_KIT_ACCEPT_EULA,ACCEPT_EULA,PRIVACY_CONSENT,JWST_STREAM_PUBLIC_IP,JWST_STREAM_SIGNAL_PORT,JWST_STREAM_UDP_PORT,SCRIPTED_ROOT,EPISODES,SEED,ABORT_EVERY,ABORT_TRIGGER_STEP,GATE_MIN_EPISODES,MAX_STEPS,CONTROLLER,LINGER_SECONDS,REQUIRE_GREEN,OUT_DIR,TARGET_USD,INSPECTOR_USD,PILOT_PHYS_HZ,PILOT_ENABLE_PHOTOMETER" \
    bash -lc '
        set -euo pipefail
        unset CONDA_PREFIX PYTHONPATH
        cd "${SCRIPTED_ROOT}"

        command=(
            /isaac-sim/python.sh -u -B benchmark/run_scripted.py
            --mode webrtc
            --episodes "${EPISODES}"
            --seed "${SEED}"
            --abort-every "${ABORT_EVERY}"
            --abort-trigger-step "${ABORT_TRIGGER_STEP}"
            --gate-min-episodes "${GATE_MIN_EPISODES}"
            --max-steps "${MAX_STEPS}"
            --out-dir "${OUT_DIR}"
            --controller "${CONTROLLER}"
            --linger-seconds "${LINGER_SECONDS}"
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
