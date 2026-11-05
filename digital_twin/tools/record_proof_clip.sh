#!/usr/bin/env bash
# Record one desktop proof clip: open a seat launcher, wait for the streaming client window on the workstation
# display, start an x11grab of that window, drive the demo director's rehearsal script over the seat's control
# port until it reports done, then stop the recording and write a sidecar. The clip shows the real launcher
# and the real streamed application; the clean films come from tools/make_demo_film.py.
#
#   tools/record_proof_clip.sh <launcher: jwst-replay|jwst-epoch|roman-replay|roman-epoch|dual> [out_dir]
#
# Knobs: DT_PROOF_DISPLAY (:0), DT_PROOF_FPS (30), DT_PROOF_CLIENT_WAIT_S (90, stall window for the client
# window to appear), DT_PROOF_CONNECT_WAIT_S (25, time given to the client to connect before the rehearsal
# starts), DT_PROOF_REHEARSE_SCALE (1.0), DT_PROOF_STALL_S (120, no rehearsal step progress for this long ends
# the clip), DT_PROOF_AUTOCONNECT (1: press Return in the client window so the remembered server connects).
set -uo pipefail
LAUNCHER="${1:?launcher name}"
OUT_DIR="${2:-${JWST_SCRATCH_ROOT:-/data/scratch2}/${USER}/digital_twin/demo_proof_clips/$(date -u +%Y%m%dT%H%M%SZ)_${LAUNCHER}}"
DISPLAY_ID="${DT_PROOF_DISPLAY:-:0}"
FPS="${DT_PROOF_FPS:-30}"
CLIENT_WAIT_S="${DT_PROOF_CLIENT_WAIT_S:-90}"
CONNECT_WAIT_S="${DT_PROOF_CONNECT_WAIT_S:-25}"
SCALE="${DT_PROOF_REHEARSE_SCALE:-1.0}"
STALL_S="${DT_PROOF_STALL_S:-120}"
AUTOCONNECT="${DT_PROOF_AUTOCONNECT:-1}"
PKG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${DT_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
case "${LAUNCHER}" in
  jwst-replay) SCRIPT=replay_jwst ;; roman-replay) SCRIPT=replay_roman ;;
  jwst-epoch) SCRIPT=epoch_jwst ;; roman-epoch) SCRIPT=epoch_roman ;; dual) SCRIPT=dual ;;
  *) echo "unknown launcher ${LAUNCHER}" >&2; exit 2 ;;
esac
DESKTOP="${HOME}/Desktop/jwst-seat-flight-${LAUNCHER}.desktop"
[ -f "${DESKTOP}" ] || { echo "launcher missing: ${DESKTOP}" >&2; exit 2; }
mkdir -p "${OUT_DIR}"
export DISPLAY="${DISPLAY_ID}"
echo "[PROOF] launcher=${DESKTOP} script=${SCRIPT} out=${OUT_DIR} display=${DISPLAY_ID}"
# the Exec line of the desktop entry, run exactly as the desktop would run it (minus the terminal wrapper)
EXEC_LINE="$(sed -n 's/^Exec=//p' "${DESKTOP}")"
T0=$(date +%s)
bash -c "${EXEC_LINE}" > "${OUT_DIR}/launcher.log" 2>&1 &
LAUNCH_PID=$!
# wait for the client window with a stall window, not a wall clock
WIN=""
DEADLINE=$(( $(date +%s) + CLIENT_WAIT_S ))
while [ -z "${WIN}" ] && [ "$(date +%s)" -lt "${DEADLINE}" ]; do
  WIN="$(xdotool search --onlyvisible --name 'Isaac Sim WebRTC Streaming Client' 2>/dev/null | head -1)"
  [ -z "${WIN}" ] && sleep 1
done
[ -n "${WIN}" ] || { echo "[PROOF] no streaming client window within ${CLIENT_WAIT_S}s; launcher log:"; tail -n 20 "${OUT_DIR}/launcher.log"; exit 1; }
sleep 2
eval "$(xdotool getwindowgeometry --shell "${WIN}")"
# even dimensions for yuv420p
W=$(( WIDTH - WIDTH % 2 )); H=$(( HEIGHT - HEIGHT % 2 ))
echo "[PROOF] client window ${WIN} at ${X},${Y} ${W}x${H}; launcher log so far:"; tail -n 6 "${OUT_DIR}/launcher.log"
if [ "${AUTOCONNECT}" = "1" ]; then
  # the launcher printed the connect values; type them into the client's fields and press Connect. The field
  # centres are fractions of the client window measured on the 1855x1289 layout; a connected client shows no
  # form, and typing into the streamed viewport would reach Kit, so the form is only filled when it is visible
  # (the launcher log says whether a client was already open and connected)
  CONNECT_LINE="$(rg -o 'Server = [0-9.]+ +Signal port = [0-9]+ +Stream port = [0-9]+' "${OUT_DIR}/launcher.log" | tail -1)"
  SERVER="$(printf '%s' "${CONNECT_LINE}" | sed -n 's/.*Server = \([0-9.]*\).*/\1/p')"
  SIGNAL="$(printf '%s' "${CONNECT_LINE}" | sed -n 's/.*Signal port = \([0-9]*\).*/\1/p')"
  STREAM="$(printf '%s' "${CONNECT_LINE}" | sed -n 's/.*Stream port = \([0-9]*\).*/\1/p')"
  if [ -n "${SERVER}" ] && ! rg -q 'already open' "${OUT_DIR}/launcher.log"; then
    xdotool windowactivate --sync "${WIN}" 2>/dev/null; sleep 0.8
    fill_field() { xdotool mousemove "$1" "$2" click 1; sleep 0.3; xdotool key ctrl+a; sleep 0.1; xdotool type --delay 40 "$3"; sleep 0.2; }
    fill_field $(( X + WIDTH * 537 / 1000 )) $(( Y + HEIGHT * 438 / 1000 )) "${SERVER}"
    fill_field $(( X + WIDTH * 473 / 1000 )) $(( Y + HEIGHT * 500 / 1000 )) "${SIGNAL}"
    fill_field $(( X + WIDTH * 603 / 1000 )) $(( Y + HEIGHT * 500 / 1000 )) "${STREAM}"
    sleep 0.3; xdotool mousemove $(( X + WIDTH * 500 / 1000 )) $(( Y + HEIGHT * 607 / 1000 )) click 1
    echo "[PROOF] connect form filled: server ${SERVER} signal ${SIGNAL} stream ${STREAM}"
  else
    echo "[PROOF] client already open; assuming it is connected to ${SERVER:-the seat}"
  fi
fi
ffmpeg -loglevel error -y -f x11grab -framerate "${FPS}" -video_size "${W}x${H}" -i "${DISPLAY_ID}+${X},${Y}" -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "${OUT_DIR}/proof_${LAUNCHER}.mp4" &
FF_PID=$!
echo "[PROOF] recording pid ${FF_PID}; giving the client ${CONNECT_WAIT_S}s to connect"
sleep "${CONNECT_WAIT_S}"
# drive the rehearsal over the seat's control port and wait on its step progress
PYTHONPATH="${PKG}/src" "${PY}" - "${SCRIPT}" "${SCALE}" "${STALL_S}" "${OUT_DIR}" <<'PYEOF'
import json, sys, time
from dtlib import seatcontrol
script, scale, stall_s, out_dir = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
client = seatcontrol.SeatClient.for_seat("spare")
plan = client.call("jwst.director.rehearse", {"script": script, "scale": scale})
print(f"[PROOF] rehearsal {script} scheduled: {len(plan.get('steps', []))} steps, holds {plan.get('hold_total_s')} s", flush=True)
last_step, last_change, t0 = -1, time.time(), time.time()
while True:
    time.sleep(2.0)
    state = client.call("jwst.director.state", {})
    reh = state.get("rehearsal") or {}
    step = int(reh.get("step", 0))
    if step != last_step:
        last_step, last_change = step, time.time()
        print(f"[PROOF] step {step}/{reh.get('steps')} {reh.get('current')} epoch={state.get('epoch_tdb')} preset={state.get('preset')} playing={state.get('playing')}", flush=True)
    if reh.get("phase") in ("done", "failed"):
        print(f"[PROOF] rehearsal {reh.get('phase')} after {time.time() - t0:.0f}s error={reh.get('error', 'none')}", flush=True)
        break
    if time.time() - last_change > stall_s:
        print(f"[PROOF] rehearsal stalled at step {step} for {stall_s:.0f}s", flush=True)
        break
with open(f"{out_dir}/rehearsal.json", "w") as fh:
    json.dump({"script": script, "scale": scale, "rehearsal": reh, "final_state": state}, fh, indent=1, default=str)
PYEOF
sleep 3
kill -INT "${FF_PID}" 2>/dev/null; wait "${FF_PID}" 2>/dev/null
kill "${LAUNCH_PID}" 2>/dev/null
INFO="$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames,duration -of json "${OUT_DIR}/proof_${LAUNCHER}.mp4" 2>/dev/null)"
cat > "${OUT_DIR}/proof_${LAUNCHER}.json" <<EOF
{"launcher": "${DESKTOP}", "exec": $(printf '%s' "${EXEC_LINE}" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'), "script": "${SCRIPT}", "display": "${DISPLAY_ID}", "window": {"id": "${WIN}", "x": ${X}, "y": ${Y}, "width": ${W}, "height": ${H}}, "fps": ${FPS}, "recorded_utc": "$(date -u +%FT%TZ)", "elapsed_s": $(( $(date +%s) - T0 )), "video": ${INFO:-null}}
EOF
echo "[PROOF done] ${OUT_DIR}/proof_${LAUNCHER}.mp4"; echo "${INFO}"
