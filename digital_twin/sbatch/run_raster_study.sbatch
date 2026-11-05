#!/bin/bash
#SBATCH --job-name=dt-raster
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x_%j.out
# The G1-27 rasterization study stages (raster_verdict_v1, lane_fixtures_v1, raster_tradeoff_v1, lane_explainer_v1), one executed
# notebook per job: DT_STAGE names the stage, DT_ATTEMPT_ROOT its allocated attempt. Submit from the package root with
#   sbatch --gres=shard:user:<N> --comment="$(jwst-gpu-plan comment plan.json)" --export=ALL,DT_STAGE=<stage>,DT_ATTEMPT_ROOT=<root> sbatch/run_raster_study.sbatch
# Host resources from the bring-up's accounting (sacct, job 8208): a cold-cache lane peaked at 21.3 GB resident and
# averaged under seven busy cores while it compiled shaders; a warm lane stayed near 3 GB.
# Every lane is one Kit application, one Storm process or one nvdiffrast process at a time on one device, so the
# grant is sized from the largest single launch the bring-up measured, not from the lane count; raster_tradeoff_v1
# runs DT_TRADEOFF_RENDER_WORKERS appearance launches at once and needs that budget per worker. Nothing is killed
# for elapsed time: a step dies only after nothing under the attempt changes for the stall window, and the liveness
# evidence prints before any termination. The partition's two-day ceiling is the outside limit, not the budget.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
STAGE="${DT_STAGE:?Set DT_STAGE to raster_verdict_v1, lane_fixtures_v1, raster_tradeoff_v1 or lane_explainer_v1}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_RASTER_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:-43200}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_RASTER_PROBE_DELAY_S:-240}"
# the device idles through each launch's Kit start-up and stage composition on the host and saturates only while it renders
# (job 8229 probe: SM median 9, p95 100), so the preflight verdict names the host-bound phase; one launch runs at a time
BOTTLENECK="${DT_RASTER_VERDICT_BOTTLENECK-cpu_bound}"
NB="$PKG/notebooks/experiments/render_fidelity_regression/${STAGE}.py"
CONFIG="$PKG/config/experiments/${STAGE}.yaml"
case "$STAGE" in
  raster_verdict_v1) REQUIRED_KNOB=VERDICT_REQUIRED_MIB ;;
  lane_fixtures_v1) REQUIRED_KNOB=FIXTURE_REQUIRED_MIB ;;
  raster_tradeoff_v1) REQUIRED_KNOB=TRADEOFF_REQUIRED_MIB ;;
  lane_explainer_v1) REQUIRED_KNOB=EXPLAINER_REQUIRED_MIB ;;
  *) echo "raster refused: unknown stage $STAGE" >&2; exit 2 ;;
esac

test -f "$NB" || { echo "raster refused: no notebook source $NB" >&2; exit 2; }
test -f "$ATTEMPT/attempt.json" || { echo "raster refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
export MPLBACKEND=Agg
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

# A stage runs from a committed tree: the container steps read the source live, so an edit during the run would
# change the lanes that follow it.
if [ -n "$(git -C "$PKG" status --porcelain -- src notebooks config tools sbatch 2>/dev/null)" ] && [ "${DT_ALLOW_DIRTY:-0}" != "1" ]; then
  git -C "$PKG" status --short -- src notebooks config tools sbatch >&2
  echo "raster refused: uncommitted source under $PKG; commit it or set DT_ALLOW_DIRTY=1 for a debugging run" >&2
  exit 2
fi

if ! "$PY/python" - "$CONFIG" "$REQUIRED_KNOB" <<'PYEOF'
import os, sys, yaml
sys.path.insert(0, "src")
from dtlib import allocation
knobs = (yaml.safe_load(open(sys.argv[1])) or {}).get("knobs", {})
per_launch = int(os.environ.get(f"DT_{sys.argv[2]}", knobs[sys.argv[2]]["value"]))
# the trade-off runs TRADEOFF_RENDER_WORKERS appearance launches at once, each needing the per-launch budget
workers = int(os.environ.get("DT_TRADEOFF_RENDER_WORKERS", knobs.get("TRADEOFF_RENDER_WORKERS", {}).get("value", 1))) if sys.argv[2] == "TRADEOFF_REQUIRED_MIB" else 1
required = per_launch * workers
alloc = allocation.detect()
print(f"raster budget source={alloc.source} seats={alloc.shards} seat_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} required_mib={required} per_launch_mib={per_launch} workers={workers} devices={len(alloc.device_uuids)}", flush=True)
if not (alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids):
    print("raster refused: no physical GPU in this allocation", file=sys.stderr); sys.exit(3)
if alloc.budget_mib < required:
    want = -(-required // alloc.slice_mib) if alloc.slice_mib > 0 else 0
    print(f"raster refused: {alloc.budget_mib} MiB granted, {required} MiB required; resubmit with --gres=shard:user:{want}", file=sys.stderr); sys.exit(2)
PYEOF
then
  exit 2
fi

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; print(allocation.detect().device_uuids[0])')"
eval "$(jwst-gpu-budget --export)" || true
NB_SHA="$(sha256sum "$NB" | cut -d' ' -f1)"
PEAK_MIB="$("$PY/python" -c "import yaml; k=yaml.safe_load(open('$CONFIG'))['knobs']; print(k['$REQUIRED_KNOB']['value'])")"
WORKERS=1
WORKERS_SOURCE='protocol:one renderer process at a time, because every lane is timed on the same device and a render mode is only honoured when it is written at launch'
if [ "$STAGE" = raster_tradeoff_v1 ]; then
  WORKERS="${DT_TRADEOFF_RENDER_WORKERS:-$("$PY/python" -c "import yaml; k=yaml.safe_load(open('$CONFIG'))['knobs']; print(k['TRADEOFF_RENDER_WORKERS']['value'])")}"
  [ "$WORKERS" -gt 1 ] && WORKERS_SOURCE='derived:TRADEOFF_RENDER_WORKERS, the operating point of the measured worker ladder in this job GPU plan; the cost and gain captures stay one at a time'
fi
# the render sizing keys, read from the stage's own knobs so the record describes the frames this job renders
read -r RES FRAMES SPP SIZING_NOTE <<< "$("$PY/python" - "$STAGE" "$CONFIG" "$MODE" <<'PYEOF'
import csv, os, sys, yaml
stage, path, mode = sys.argv[1:4]
knobs = yaml.safe_load(open(path))["knobs"]
def value(name):
    test = knobs.get(f"{name}_TEST")
    return os.environ.get(f"DT_{name}", test["value"] if mode == "test" and test else knobs[name]["value"])
if stage == "raster_verdict_v1":
    views = len(str(value("VERDICT_VIEWS")).split(","))
    horizon = max(int(v) for v in str(value("VERDICT_CAPTURE_FRAMES")).split(","))
    print(f"[{value('VERDICT_WIDTH')},{value('VERDICT_HEIGHT')}] {views * horizon} {value('VERDICT_SPP_PER_FRAME')} views_times_still_pose_frames_per_lane")
elif stage == "lane_fixtures_v1":
    camera = yaml.safe_load(open(value("FIXTURE_SENSOR_SPEC")))["camera"]
    ranges = sum(1 for _ in csv.DictReader(open(value("FIXTURE_RANGE_TABLE"))))
    width, height = camera["resolution_pixels"]
    print(f"[{width},{height}] {ranges} {value('FIXTURE_TOTAL_SPP')} one_view_per_published_range_per_lane")
elif stage == "lane_explainer_v1":
    frames = int(round(float(value("EXPLAINER_FILM_FPS")) * float(value("EXPLAINER_FILM_SECONDS"))))
    print(f"[{value('EXPLAINER_WIDTH')},{value('EXPLAINER_HEIGHT')}] {frames} {value('EXPLAINER_TOTAL_SPP')} film_frames_per_lane_beside_the_retained_views")
else:
    presets = len(str(value("TRADEOFF_PRESETS")).split(","))
    print(f"[{value('TRADEOFF_WIDTH')},{value('TRADEOFF_HEIGHT')}] {int(value('TRADEOFF_VIEWS')) * presets} {value('TRADEOFF_TOTAL_SPP')} retained_views_times_lighting_presets_per_lane")
PYEOF
)"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "notebook_sha256=$NB_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" --identity "commit=$(git -C "$PKG" rev-parse HEAD)" \
  --set "workers=${WORKERS}:${WORKERS_SOURCE}" \
  --set "frames_per_process=${FRAMES}:protocol:$CONFIG:${SIZING_NOTE}" \
  --set "resolution=${RES}:protocol:$CONFIG:the frame every lane renders" \
  --set "spp=${SPP}:protocol:$CONFIG:the reference path tracer's samples, the real-time lanes sample per effect" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation" \
  --set "expected_peak_vram_gib=$("$PY/python" -c "print(round($PEAK_MIB * $WORKERS / 1024, 1))"):prior_probe:$CONFIG:$REQUIRED_KNOB, the largest single launch the bring-up measured, times the concurrent launches"

echo "raster start $(date -u +%FT%TZ) job=$SLURM_JOB_ID stage=$STAGE gpu=$GPU_UUID run_mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S commit=$(git -C "$PKG" rev-parse --short HEAD)"

SELF_OUT=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*StdOut=\([^ ]*\).*/\1/p')
SELF_ERR=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*StdErr=\([^ ]*\).*/\1/p')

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
      # the job's own output may sit under the attempt, and its heartbeat lines are not the work's progress
      if [ -n "$(find "$ATTEMPT" -newermt "-${POLL_S} seconds" ! -path "$SELF_OUT" ! -path "$SELF_ERR" -print -quit 2>/dev/null)" ]; then
        stalled_s=0
      fi
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$command_log" 2>/dev/null || date +%s) ))
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/raster stall gpu /'
        echo "raster stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age attempt_quiet_s=$stalled_s window_s=$STALL_S: nothing written under $ATTEMPT either, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "raster heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  wait "$pid"
}

( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$OUT/reports/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
PROBE_PID=$!

# The executed notebook is the run of record: built from the committed source, executed end to end in this
# allocation, exported from the executed .ipynb and never from the .py.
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
# the executor holds cell output until each cell ends, so every stage line also lands here as it happens, which the stall watch reads
mkdir -p "$ATTEMPT/heartbeats"
export DT_PROGRESS_LOG="$ATTEMPT/heartbeats/${STAGE}_${SLURM_JOB_ID}.progress.log"
echo "raster progress log=$DT_PROGRESS_LOG"
if [ "$BUILD_CODE" -eq 0 ]; then
  set -m
  export MPLBACKEND="$EXPORT_MPLBACKEND"
  run_watched "$EXECUTE_LOG" "$PY/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout="$EXPORT_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
  EXECUTE_CODE=$?
  export MPLBACKEND=Agg
  set +m
  tail -n 4 "$EXECUTE_LOG"
fi
echo "raster notebook build=$BUILD_CODE execute=$EXECUTE_CODE ipynb=$IPYNB log=$EXECUTE_LOG"
if kill -0 "$PROBE_PID" 2>/dev/null; then
  pkill -TERM -P "$PROBE_PID" 2>/dev/null; kill -TERM "$PROBE_PID" 2>/dev/null
  echo "raster probe still pending when the notebook ended; stopped"
fi
wait "$PROBE_PID" 2>/dev/null
if [ -s "$OUT/reports/probe_${SLURM_JOB_ID}.json" ]; then
  jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
    ${BOTTLENECK:+--bottleneck "$BOTTLENECK"} > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1 || true
  cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
else
  echo "raster probe wrote no sample; see $LOGDIR/probe_${SLURM_JOB_ID}.log"
fi
if [ "$BUILD_CODE" -eq 0 ] && [ "$EXECUTE_CODE" -eq 0 ] \
  && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
  echo "raster export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "raster FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
# A green export proves the notebook ran, not that it measured: the run's own summary decides.
RUN_DIR="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)"
if ! "$PY/python" - "$RUN_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1]) if sys.argv[1] else None
summary = run / "reports/run_summary.json" if run else None
if summary is None or not summary.is_file():
    print(f"raster refused: no run summary under {run}", file=sys.stderr); raise SystemExit(2)
payload = json.loads(summary.read_text(encoding="utf-8"))
measured, expected = payload.get("lanes_measured", 0), payload.get("lanes_expected", 0)
print(f"raster verdict lanes_measured={measured}/{expected} controls_ok={payload.get('controls_ok')} summary={summary}", flush=True)
if expected < 1 or measured < expected or not payload.get("controls_ok"):
    print(f"raster refused: {measured} of {expected} lanes measured, controls_ok={payload.get('controls_ok')}", file=sys.stderr); raise SystemExit(1)
PYEOF
then
  echo "raster FAILED job=$SLURM_JOB_ID the run produced no measurement; see $RUN_DIR" >&2
  exit 1
fi
echo "raster PASSED job=$SLURM_JOB_ID stage=$STAGE $(date -u +%FT%TZ) tables=$RUN_DIR/reports"
