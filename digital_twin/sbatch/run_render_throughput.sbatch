#!/bin/bash
#SBATCH -J dt-throughput
#SBATCH -p batch
#SBATCH --gres=shard:user:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_throughput_%j.log

# The measured answer to plan section 8.2: valid frames per GPU-hour, memory, startup overhead and bytes per
# complete sensor sample for the proposed configurations, from retained evidence plus one paired capture on the
# current card. Submit from the personal clone's digital_twin package after allocating the attempt:
#   ROOT=$(python tools/allocate_attempt.py --study render_fidelity_regression --experiment render_throughput_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_render_throughput.sbatch
# The 4 h directive is the partition's own requirement, sized from the retained 12-view 1080p set (170.8 s,
# validation_renders/mirror_specular/capture_report.json) scaled by the 2.44x pixel count of the sensor frame,
# both captures plus the notebook execution, with wide headroom. Nothing is killed for elapsed time: a step dies
# only after its log stops growing for the stall window, and the liveness evidence prints before any termination.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_THROUGHPUT_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:-14400}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
# nbconvert's webpdf renders through playwright's own browser, which a clean job environment does not find;
# the shared install is where the other proof sets were exported from.
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
SCRIPT_PHASE="${DT_SCRIPT_PHASE:-0}"
STAGE=render_throughput_v1
NB="$PKG/notebooks/experiments/render_fidelity_regression/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "throughput refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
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
knobs = (yaml.safe_load(open("config/experiments/render_throughput_v1.yaml")) or {}).get("knobs", {})
required = int(os.environ.get("DT_THROUGHPUT_REQUIRED_MIB", knobs["THROUGHPUT_REQUIRED_MIB"]["value"]))
alloc = allocation.detect()
print(f"throughput budget source={alloc.source} seats={alloc.shards} seat_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} required_mib={required} devices={len(alloc.device_uuids)}", flush=True)
if not (alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids):
    print("throughput refused: no physical GPU in this allocation", file=sys.stderr); sys.exit(3)
if alloc.budget_mib < required:
    want = -(-required // alloc.slice_mib) if alloc.slice_mib > 0 else 0
    print(f"throughput refused: {alloc.budget_mib} MiB granted, {required} MiB required; resubmit with --gres=shard:user:{want}", file=sys.stderr); sys.exit(2)
PYEOF
then
  exit 2
fi

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; print(allocation.detect().device_uuids[0])')"
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(sha256sum "$PKG/src/dtlib/throughput.py" | cut -d' ' -f1)"
read -r SW SH MW MH SPP VIEWS <<< "$("$PY/python" - <<'PYEOF'
import os, yaml
knobs = (yaml.safe_load(open("config/experiments/render_throughput_v1.yaml")) or {}).get("knobs", {})
def value(name):
    return os.environ.get(f"DT_{name}", knobs[name]["value"])
print(value("THROUGHPUT_SENSOR_WIDTH"), value("THROUGHPUT_SENSOR_HEIGHT"), value("THROUGHPUT_MATCHED_WIDTH"), value("THROUGHPUT_MATCHED_HEIGHT"), value("THROUGHPUT_TOTAL_SPP"), value("THROUGHPUT_FRESH_VIEWS"))
PYEOF
)"
RETAINED=/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "throughput_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" \
  --set 'workers=1:protocol:one Kit application per configuration, views rendered in the retained order so the repeat is matched' \
  --set "frames_per_process=${VIEWS}:protocol:the retained validation view set, G1-14 floor of 12 declared views per release" \
  --set "resolution=[${MW},${MH}]:prior_probe:${RETAINED}:the retained validation configuration, repeated on the current card" \
  --set "resolution_sensor=[${SW},${SH}]:protocol:inspector camera resolution published in benchmark/interface/inspector_sensor_reference_v1.json" \
  --set "spp=${SPP}:prior_probe:${RETAINED}:the sample count every retained validation render carries" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation" \
  --set "expected_peak_vram_gib=$("$PY/python" -c "print(round(13243.4 * (${SW} * ${SH}) / (${MW} * ${MH}) / 1024, 1))"):derived:the 13243.4 MiB peak delta the retained 1080p set measured, scaled by the pixel ratio of the sensor frame"

echo "throughput start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S px=${MW}x${MH} and ${SW}x${SH} spp=$SPP views=$VIEWS"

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
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/throughput stall gpu /'
        echo "throughput stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age attempt_quiet_s=$stalled_s window_s=$STALL_S: nothing written under $ATTEMPT either, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "throughput heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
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
  echo "throughput script exit=$SCRIPT_CODE log=$SCRIPT_LOG"
  if [ "$SCRIPT_CODE" -ne 0 ]; then
    echo "throughput FAILED job=$SLURM_JOB_ID script exit=$SCRIPT_CODE; see $SCRIPT_LOG" >&2
    exit 1
  fi
fi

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
echo "throughput notebook build=$BUILD_CODE execute=$EXECUTE_CODE ipynb=$IPYNB log=$EXECUTE_LOG"
if [ "$BUILD_CODE" -eq 0 ] && [ "$EXECUTE_CODE" -eq 0 ] \
  && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
  echo "throughput export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "throughput FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG and $EXECUTE_LOG" >&2
  exit 1
fi
echo "throughput PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) tables=$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)/reports"
