#!/bin/bash
#SBATCH -J dt-paired
#SBATCH -p batch
#SBATCH --gres=shard:user:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_paired_%j.log

# The open register item on render-mode naming, answered with evidence: every mode the pinned build offers is
# probed for whether it is honoured at startup, whether the path-tracing sample knobs move its output and cost,
# and whether repeated frames accumulate, with the reference path tracer probed as the control; then the same
# views render through the fast lane, the real-time path tracer and the reference for the paired evidence G1-18
# and G1-27 consume. Submit from the personal clone's digital_twin package after allocating the attempt, with the
# measured GPU plan the batch partition requires (jwst-gpu-plan template prints its fields):
#   ROOT=$(python tools/allocate_attempt.py --study render_fidelity_regression --experiment paired_render_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --gres=shard:user:3 --comment="$(jwst-gpu-plan comment "$ROOT/plan.json")" sbatch/run_paired_render.sbatch
# Every probe and lane is a timed launch and they run one at a time, because a second launch on the card would
# confound the cost being compared. A run expected past GPU_PLAN_LONG_RUN_S (cold shader caches, the two-rung ladder
# and three lanes) cannot carry the worker ladder the batch gate asks for, so it goes to the interactive tier with
# one owner, as a matched-cost measurement does under D-apmc5-103:
#   DT_ATTEMPT_ROOT="$ROOT" sbatch -p interactive --gres=shard:user:3 --time=04:00:00 sbatch/run_paired_render.sbatch
# The refusal path is taken the same way with DT_PROBE_MODES=RaytracedLighting DT_PROBE_FLAG_VARIANTS=rt_disabled
# DT_PROBE_SUBSTITUTION_VARIANTS= , which refuses at the first probe and blocks the paired render.
# The 4 h directive is the partition's own requirement, sized from the 285.8 s a 12-view 1080p capture took on
# 2026-09-22 (job 6334), every probe the ladder and the flag variants plan plus three lanes plus the notebook
# execution, with wide headroom. Nothing is killed for elapsed time: a step dies only after nothing under the
# attempt changes for the stall window, and the liveness evidence prints before any termination.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_PAIRED_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:-14400}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
# nbconvert's webpdf renders through playwright's own browser, which a clean job environment does not find;
# the shared install is where the other proof sets were exported from.
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
SCRIPT_PHASE="${DT_SCRIPT_PHASE:-0}"
# the in-job device probe, taken once the notebook is past setup, and the bottleneck its verdict names: one Kit
# launch at a time is the measurement's own condition, so the device is memory-bound by the grant, not by the work
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_PAIRED_PROBE_DELAY_S:-240}"
BOTTLENECK="${DT_PAIRED_VERDICT_BOTTLENECK-memory_bound}"
STAGE=paired_render_v1
NB="$PKG/notebooks/experiments/render_fidelity_regression/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "paired refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
export MPLBACKEND=Agg
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

# What the directive bought is checked rather than assumed; a shortfall blocks the capture instead of shrinking the frame.
if ! "$PY/python" - <<'PYEOF'
import os, sys, yaml
sys.path.insert(0, "src")
from dtlib import allocation
knobs = (yaml.safe_load(open("config/experiments/paired_render_v1.yaml")) or {}).get("knobs", {})
required = int(os.environ.get("DT_PAIRED_REQUIRED_MIB", knobs["PAIRED_REQUIRED_MIB"]["value"]))
alloc = allocation.detect()
print(f"paired budget source={alloc.source} seats={alloc.shards} seat_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} required_mib={required} devices={len(alloc.device_uuids)}", flush=True)
if not (alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids):
    print("paired refused: no physical GPU in this allocation", file=sys.stderr); sys.exit(3)
if alloc.budget_mib < required:
    want = -(-required // alloc.slice_mib) if alloc.slice_mib > 0 else 0
    print(f"paired refused: {alloc.budget_mib} MiB granted, {required} MiB required; resubmit with --gres=shard:user:{want}", file=sys.stderr); sys.exit(2)
PYEOF
then
  exit 2
fi

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; print(allocation.detect().device_uuids[0])')"
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(sha256sum "$PKG/src/programs/rendermode_probe.py" | cut -d' ' -f1)"
read -r W H SPP VIEWS REPEATS MODES LADDER <<< "$("$PY/python" - <<'PYEOF'
import os, yaml
knobs = (yaml.safe_load(open("config/experiments/paired_render_v1.yaml")) or {}).get("knobs", {})
def value(name):
    return os.environ.get(f"DT_{name}", knobs[name]["value"])
print(value("PAIRED_WIDTH"), value("PAIRED_HEIGHT"), value("PAIRED_TOTAL_SPP"), value("PAIRED_VIEWS"), value("PROBE_REPEATS"), value("PROBE_MODES"), value("PROBE_SPP_LADDER"))
PYEOF
)"
RETAINED=/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json
MODE_COUNT="$(awk -F, '{print NF}' <<< "$MODES")"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "rendermode_probe_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" \
  --set 'workers=1:protocol:one Kit application per probed mode and per lane, because a render mode is only honoured when it is written at launch' \
  --set "frames_per_process=${VIEWS}:protocol:the retained validation view set rendered on each lane, G1-14 floor of 12 declared views per release" \
  --set "probe_modes=${MODE_COUNT}:protocol:every mode the build offers plus the reference as the control" \
  --set "probe_frames_per_mode=$(( ${REPEATS} + 4 )):protocol:the sample ladder plus the repeat set plus warm-up, per probed mode" \
  --set "resolution=[${W},${H}]:prior_probe:${RETAINED}:the retained validation configuration both lanes render at" \
  --set "spp=${SPP}:prior_probe:${RETAINED}:the sample count every retained validation render carries, held identical on both lanes" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation" \
  --set "expected_peak_vram_gib=$("$PY/python" -c "print(round(5901 / 1024, 1))"):prior_probe:job 7707 renders/reference/capture_report.json memory_peak:the largest pid-attributed launch peak at 1920x1080, one launch at a time"

echo "paired start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID run_mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S px=${W}x${H} spp=$SPP views=$VIEWS probe_modes=[$MODES] ladder=$LADDER repeats=$REPEATS"

# One step under a stall window: the process dies only after its log stops growing, never for elapsed time alone.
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
      # The notebook's own prints land in its cells, not on stdout, so a silent log is not a silent job: anything
      # written under the attempt (a container log, a sidecar, a render) is progress and resets the window.
      if [ -n "$(find "$ATTEMPT" -newermt "-${POLL_S} seconds" -print -quit 2>/dev/null)" ]; then
        stalled_s=0
      fi
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$command_log" 2>/dev/null || date +%s) ))
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/paired stall gpu /'
        echo "paired stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age attempt_quiet_s=$stalled_s window_s=$STALL_S: nothing written under $ATTEMPT either, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "paired heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  wait "$pid"
}

# The executed notebook is the run of record, so by default it is the thing that does the work: a separate script
# pass would fill the attempt cache first and leave the notebook reporting cache hits for frames it never rendered.
# DT_SCRIPT_PHASE=1 restores the script pass for debugging, at the cost of that provenance.
if [ "$SCRIPT_PHASE" = "1" ]; then
  SCRIPT_LOG="$LOGDIR/${STAGE}_script_${SLURM_JOB_ID}.log"
  set -m
  run_watched "$SCRIPT_LOG" "$PY/python" "$NB"
  SCRIPT_CODE=$?
  set +m
  tail -n 6 "$SCRIPT_LOG"
  echo "paired script exit=$SCRIPT_CODE log=$SCRIPT_LOG"
  if [ "$SCRIPT_CODE" -ne 0 ]; then
    echo "paired FAILED job=$SLURM_JOB_ID script exit=$SCRIPT_CODE; see $SCRIPT_LOG" >&2
    exit 1
  fi
fi

# The device is sampled once the notebook is past setup, so the probe sees the probes and lanes rendering.
( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$OUT/reports/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
PROBE_PID=$!

# The run of record is the executed notebook: build it from the same source, execute it end to end in this
# allocation where the caches the script run just filled make the re-execution cheap, then export from the
# executed .ipynb and never from the .py.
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
# The execution is the run itself now, so it is watched on the stall window like any other long step rather than
# ridden on a wall-clock deadline; the per-cell ExecutePreprocessor timeout is the one nbconvert insists on.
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
echo "paired notebook build=$BUILD_CODE execute=$EXECUTE_CODE ipynb=$IPYNB log=$EXECUTE_LOG"
# A run that ends before its probe window (a refusal, say) stops the pending probe instead of holding the grant idle.
if kill -0 "$PROBE_PID" 2>/dev/null; then
  pkill -TERM -P "$PROBE_PID" 2>/dev/null; kill -TERM "$PROBE_PID" 2>/dev/null
  echo "paired probe still pending when the notebook ended; stopped after $(( $(date +%s) - $(stat -c %Y "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>/dev/null || date +%s) )) s since its log was written"
fi
wait "$PROBE_PID" 2>/dev/null
if [ -s "$OUT/reports/probe_${SLURM_JOB_ID}.json" ]; then
  jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
    ${BOTTLENECK:+--bottleneck "$BOTTLENECK"} > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1 || true
  cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
else
  echo "paired probe wrote no sample; see $LOGDIR/probe_${SLURM_JOB_ID}.log"
fi
if [ "$BUILD_CODE" -eq 0 ] && [ "$EXECUTE_CODE" -eq 0 ] \
  && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
  echo "paired export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "paired FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
# A green export proves the notebook ran, not that it measured anything: a container that never starts leaves every
# probe and lane failed inside a notebook that completes. The verdict reads the run's own summary and refuses on it.
RUN_DIR="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)"
if ! "$PY/python" - "$RUN_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1]) if sys.argv[1] else None
summary = run / "reports/run_summary.json" if run else None
if summary is None or not summary.is_file():
    print(f"paired refused: no run summary under {run}", file=sys.stderr); raise SystemExit(2)
payload = json.loads(summary.read_text(encoding="utf-8"))
probed, failed = payload.get("probes_measured", 0), payload.get("probes_failed", 0)
rendered, expected = payload.get("lanes_rendered", 0), payload.get("lanes_expected", 0)
print(f"paired verdict probes_measured={probed} probes_failed={failed} lanes_rendered={rendered}/{expected} summary={summary}", flush=True)
if failed or probed < 1:
    print(f"paired refused: {failed} probe(s) did not measure", file=sys.stderr); raise SystemExit(1)
if expected < 1 or rendered < expected:
    print(f"paired refused: {rendered} of {expected} lanes rendered", file=sys.stderr); raise SystemExit(1)
PYEOF
then
  echo "paired FAILED job=$SLURM_JOB_ID the run produced no measurement; see $RUN_DIR" >&2
  exit 1
fi
echo "paired PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) tables=$RUN_DIR/reports"
