#!/bin/bash
#SBATCH -J dt-lane-film
#SBATCH -p interactive
#SBATCH --gres=shard:user:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_lane_film_%j.log

# One camera move over the published JWST v1.1 scene rendered in each RTX lane (path tracer, RTX Real-Time, RTX
# Real-Time 2.0) under the paired_render_v1 lane contract, then composed into one side-by-side film. Submit from the
# personal clone's digital_twin package after allocating the attempt:
#   ROOT=$(python tools/allocate_attempt.py --study render_fidelity_regression --experiment lane_film_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_lane_film.sbatch
# The lanes are timed launches run one at a time, as in paired_render_v1, so one owner holds the card; the interactive
# tier carries such a run without the batch worker ladder (D-apmc5-103, D-apmc5-117). The 4 h directive is the
# partition's own requirement with wide headroom over the job 7746 per-frame times; nothing is killed for elapsed
# time: a step dies only after nothing under the attempt changes for the stall window, and the liveness evidence
# prints before any termination.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_FILM_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:-14400}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_FILM_PROBE_DELAY_S:-120}"
# one Kit launch at a time is the lane comparison's own condition, so the grant is sized to one launch's memory
BOTTLENECK="${DT_FILM_VERDICT_BOTTLENECK-memory_bound}"
STAGE=lane_film_v1
NB="$PKG/notebooks/experiments/render_fidelity_regression/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "film refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
export MPLBACKEND=Agg
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

# What the directive bought is checked rather than assumed; a shortfall blocks the render instead of shrinking the frame.
if ! "$PY/python" - <<'PYEOF'
import os, sys, yaml
sys.path.insert(0, "src")
from dtlib import allocation
knobs = (yaml.safe_load(open("config/experiments/lane_film_v1.yaml")) or {}).get("knobs", {})
required = int(os.environ.get("DT_FILM_REQUIRED_MIB", knobs["FILM_REQUIRED_MIB"]["value"]))
alloc = allocation.detect()
print(f"film budget source={alloc.source} seats={alloc.shards} seat_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} required_mib={required} devices={len(alloc.device_uuids)}", flush=True)
if not (alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids):
    print("film refused: no physical GPU in this allocation", file=sys.stderr); sys.exit(3)
if alloc.budget_mib < required:
    want = -(-required // alloc.slice_mib) if alloc.slice_mib > 0 else 0
    print(f"film refused: {alloc.budget_mib} MiB granted, {required} MiB required; resubmit with --gres=shard:user:{want}", file=sys.stderr); sys.exit(2)
PYEOF
then
  exit 2
fi

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; print(allocation.detect().device_uuids[0])')"
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(sha256sum "$NB" | cut -d' ' -f1)"
read -r W H SPP FPS FILM_S LANES <<< "$("$PY/python" - <<'PYEOF'
import os, yaml
knobs = (yaml.safe_load(open("config/experiments/lane_film_v1.yaml")) or {}).get("knobs", {})
def value(name):
    return os.environ.get(f"DT_{name}", knobs[name]["value"])
test = os.environ.get("DT_RUN_MODE", "full") == "test"
print(value("FILM_WIDTH"), value("FILM_HEIGHT"), value("FILM_TOTAL_SPP_TEST" if test else "FILM_TOTAL_SPP"), value("FILM_FPS"), value("FILM_SECONDS_TEST" if test else "FILM_SECONDS"), value("FILM_LANES"))
PYEOF
)"
FRAMES="$("$PY/python" -c "print(int(round(${FPS} * ${FILM_S})))")"
PAIRED=/data/groups/digital_twin/docs/notebooks/paired_render_v1_full_5f6d2a/manifest.json
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "notebook_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" \
  --set 'workers=1:protocol:one Kit application per lane, one at a time, because a render mode is only honoured when written at launch and lane costs are read one owner at a time' \
  --set "frames_per_process=${FRAMES}:derived:FILM_FPS ${FPS} times FILM_SECONDS ${FILM_S}" \
  --set "lanes=$(awk -F, '{print NF}' <<< "$LANES"):protocol:${LANES}" \
  --set "resolution=[${W},${H}]:prior_probe:${PAIRED}:the paired render configuration the film shares" \
  --set "spp=${SPP}:prior_probe:${PAIRED}:the paired render sample count, held identical on every lane" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation" \
  --set "expected_peak_vram_gib=$("$PY/python" -c "print(round(5901 / 1024, 1))"):prior_probe:job 7707 renders/reference/capture_report.json memory_peak:the largest pid-attributed launch peak at 1920x1080, one launch at a time"

echo "film start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID run_mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S px=${W}x${H} spp=$SPP frames=$FRAMES fps=$FPS lanes=[$LANES]"

# One step under a stall window: the process dies only after its log and the attempt stop changing, never for elapsed time alone.
run_watched() {
  local command_log="$1"; shift
  "$@" > "$command_log" 2>&1 &
  local pid=$! last_size=0 stalled_s=0 size state age
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    size=$(stat -c %s "$command_log" 2>/dev/null || echo 0)
    if [ "$size" -gt "$last_size" ]; then
      last_size=$size; stalled_s=0
    else
      stalled_s=$(( stalled_s + POLL_S ))
      if [ -n "$(find "$ATTEMPT" -newermt "-${POLL_S} seconds" -print -quit 2>/dev/null)" ]; then
        stalled_s=0
      fi
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$command_log" 2>/dev/null || date +%s) ))
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/film stall gpu /'
        echo "film stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age attempt_quiet_s=$stalled_s window_s=$STALL_S: nothing written under $ATTEMPT either, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "film heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  wait "$pid"
}

( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$OUT/reports/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
PROBE_PID=$!

# The run of record is the executed notebook: built from the source, executed end to end in this allocation, and
# exported from the executed .ipynb, never from the .py.
EXPORT_DIR="$ATTEMPT/exports/$STAGE"
EXPORT_LOG="$LOGDIR/${STAGE}_export_${SLURM_JOB_ID}.log"
mkdir -p "$EXPORT_DIR"
cp "$NB" "$EXPORT_DIR/"
IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
PDF_STEP=true
if [ "$EXPORT_PDF" = "1" ]; then
  PDF_STEP="timeout $EXPORT_PDF_TIMEOUT_S $PY/jupyter nbconvert --to webpdf $IPYNB"
fi
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1
BUILD_CODE=$?
EXECUTE_CODE=1
EXECUTE_LOG="$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log"
if [ "$BUILD_CODE" -eq 0 ]; then
  set -m
  export MPLBACKEND="$EXPORT_MPLBACKEND"
  run_watched "$EXECUTE_LOG" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
    --ExecutePreprocessor.timeout="$EXPORT_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
  EXECUTE_CODE=$?
  export MPLBACKEND=Agg
  set +m
  tail -n 4 "$EXECUTE_LOG"
fi
echo "film notebook build=$BUILD_CODE execute=$EXECUTE_CODE ipynb=$IPYNB log=$EXECUTE_LOG"
if kill -0 "$PROBE_PID" 2>/dev/null; then
  pkill -TERM -P "$PROBE_PID" 2>/dev/null; kill -TERM "$PROBE_PID" 2>/dev/null
  echo "film probe still pending when the notebook ended; stopped"
fi
wait "$PROBE_PID" 2>/dev/null
if [ -s "$OUT/reports/probe_${SLURM_JOB_ID}.json" ]; then
  jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
    ${BOTTLENECK:+--bottleneck "$BOTTLENECK"} > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1 || true
  cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
else
  echo "film probe wrote no sample; see $LOGDIR/probe_${SLURM_JOB_ID}.log"
fi
if [ "$BUILD_CODE" -eq 0 ] && [ "$EXECUTE_CODE" -eq 0 ] \
  && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
  echo "film export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "film FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
# A green export proves the notebook ran, not that it rendered: the verdict reads the run's own summary and refuses on it.
RUN_DIR="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)"
if ! "$PY/python" - "$RUN_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1]) if sys.argv[1] else None
summary = run / "reports/run_summary.json" if run else None
if summary is None or not summary.is_file():
    print(f"film refused: no run summary under {run}", file=sys.stderr); raise SystemExit(2)
payload = json.loads(summary.read_text(encoding="utf-8"))
print(f"film verdict lanes_rendered={payload.get('lanes_rendered')}/{payload.get('lanes_expected')} acceptance={payload.get('acceptance_passed')}/{payload.get('acceptance_total')} film={payload.get('film')}", flush=True)
if payload.get("lanes_rendered", 0) < payload.get("lanes_expected", 1) or payload.get("acceptance_passed") != payload.get("acceptance_total"):
    print("film refused: not every lane rendered or an acceptance criterion failed", file=sys.stderr); raise SystemExit(1)
PYEOF
then
  echo "film FAILED job=$SLURM_JOB_ID; see $RUN_DIR" >&2
  exit 1
fi
echo "film PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) film=$RUN_DIR/film/lane_film.mp4"
