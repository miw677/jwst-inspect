#!/usr/bin/env bash

set -euo pipefail
umask 077

SCRIPTED_ROOT="${SCRIPTED_ROOT:-/home/${USER}/jwst_inspect/autonomous/src/scripted}"
EPISODES="${EPISODES:-3}"
SEED="${SEED:-20260904}"
ABORT_EVERY="${ABORT_EVERY:-3}"
ABORT_TRIGGER_STEP="${ABORT_TRIGGER_STEP:-600}"
GATE_MIN_EPISODES="${GATE_MIN_EPISODES:-${EPISODES}}"
MAX_STEPS="${MAX_STEPS:-2400}"
CONTROL_DT="${CONTROL_DT:-0.1}"
REQUIRE_GREEN="${REQUIRE_GREEN:-1}"
run_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-/data/scratch/${USER}/scripted_webrtc_${run_stamp}}"

export SEED
export PILOT_POLICY_PATH="${SCRIPTED_ROOT}"
export PILOT_POLICY="policy.pilot_policy:create"
export PILOT_POLICY_EPISODES="${EPISODES}"
# The Group 3 adapter owns timeout so it can persist the final state first.
export PILOT_POLICY_MAX_STEPS=0
export PILOT_CONTROL_DT="${CONTROL_DT}"
export PILOT_HIDE_UI=0
export PILOT_OUT="${OUT_DIR}/pilot_native"
export PILOT_SCRIPTED_OUT_DIR="${OUT_DIR}"
export PILOT_SCRIPTED_MODE=webrtc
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
export PILOT_W="${PILOT_W:-1280}"
export PILOT_H="${PILOT_H:-720}"
export PILOT_MAX_SESSION_S="${PILOT_MAX_SESSION_S:-3600}"
export PILOT_JWST="${TARGET_USD:-}"
export PILOT_CRAFT_USD="${INSPECTOR_USD:-}"
export STREAM_PARTITION="${STREAM_PARTITION:-interactive}"
export GPU_SHARDS="${GPU_SHARDS:-4}"

mkdir -p "${OUT_DIR}"
cat <<EOF
------------------------------------------------------------------
Scripted WebRTC through canonical jwst-gui Pilot
  Policy:       ${PILOT_POLICY}
  Episodes:     ${EPISODES}
  Output:       ${OUT_DIR}
  Physics:      ${PILOT_PHYS_HZ} Hz
  Control:      ${PILOT_CONTROL_DT} s

Connect with the Server and Signal port printed by jwst-gui.
Press Ctrl-C here to stop.
------------------------------------------------------------------
EOF

jwst-gui pilot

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
