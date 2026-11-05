#!/bin/bash
#SBATCH -J dt-optics-v3
#SBATCH -p batch
#SBATCH --gres=shard:user:12
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_measured_optics_jwst_v3_%j.log

# G1-11S reopened: the measured-optics v2 families carried onto JWST v3 through a family map, with the overcoat checked
# against the published OTE throughput, the rip-stop width measured in the flight-sunshield photograph, the glare noise
# floor and tolerance on v3, and the v2 and overcoat arms against that floor. Submit from the personal clone's
# digital_twin package after allocating the attempt:
#   ROOT=$(python tools/allocate_attempt.py --study materials_radiometry --experiment measured_optics_jwst_v3_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_measured_optics_jwst_v3.sbatch
# The executed notebook is the run that renders: no script pass fills a cache ahead of it. A step dies only after its
# log stops growing and no output changes for the stall window, and the liveness evidence prints before any termination.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_OPTICS_STALL_WINDOW_S:-1200}"
POLL_S="${DT_STALL_POLL_S:-60}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_OPTICS_PROBE_DELAY_S:-600}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=measured_optics_jwst_v3_v1
NB="$PKG/notebooks/experiments/materials_radiometry/${STAGE}.py"
V3_REPORT=/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v3/validation_renders/mirror_specular/capture_report.json
LADDER=/data/groups/digital_twin/records/runs/render_fidelity_regression/raster_tradeoff_v1__20261024T002253Z__apmc5__06766a/attempt/outputs/ladder/ladder.json

test -f "$ATTEMPT/attempt.json" || { echo "optics refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "optics refused: no physical GPU in this allocation" >&2; exit 3; }
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(cat "$PKG/src/dtlib/optics_v2.py" "$PKG/src/dtlib/glare.py" "$PKG/src/dtlib/thinfilm.py" "$PKG/src/dtlib/surface_detail.py" "$PKG/src/dtlib/seam_width.py" "$PKG/src/dtlib/ote_fit.py" "$PKG/src/dtlib/renderstage.py" "$NB" | sha256sum | cut -d' ' -f1)"
# The ladder's best point is the default; another worker count is a measurement condition and must say why.
WORKERS="${DT_OPTICS_CAPTURE_WORKERS:-3}"
if [ "$WORKERS" = "3" ]; then
  WORKERS_SET="workers=3:prior_probe:$LADDER:path-traced Kit launches of one JWST preset's 12 views at 1920x1080 and 128 spp, 15.8, 24.1 and 25.3 launches per hour at one, two and three workers, each on its own warmed shader-cache lane, the device at 100 percent from one worker; measured on JWST v2, this job's probe measures v3"
else
  WORKERS_SET="workers=$WORKERS:protocol:${DT_OPTICS_WORKERS_REASON:?set DT_OPTICS_WORKERS_REASON when the worker count departs from the ladder point}"
fi
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "source_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" --identity "run_mode=$MODE" \
  --set "$WORKERS_SET" \
  --set "frames_per_process=12:protocol:the published v3 validation set, three presets by twelve views, one launch per arm and preset with the exposure probe on the preset calibration view" \
  --set "resolution=[1920,1080]:prior_probe:$V3_REPORT:the published v3 validation frame" \
  --set "spp=128:prior_probe:$V3_REPORT:the published sample count; the anchor arm accumulates four times it through --accumulate-total" \
  --set "expected_s_per_frame=14.0:prior_probe:$V3_REPORT:the median view_total_s of the v3 release capture of mirror_specular" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "optics start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S probe_s=$PROBE_S workers=$WORKERS"

# One step under a stall window: the process dies only after its log stops growing and no file under the attempt's
# outputs changes for the window, never for elapsed time alone.
run_watched() {
  local command_log="$1"; shift
  "$@" > "$command_log" 2>&1 &
  local pid=$! last_size=0 stalled_s=0 size state age marker
  marker=$(mktemp)
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    size=$(stat -c %s "$command_log" 2>/dev/null || echo 0)
    if [ "$size" -gt "$last_size" ] || [ -n "$(find "$OUT" -type f -newer "$marker" -print -quit 2>/dev/null)" ]; then
      last_size=$size; stalled_s=0; touch "$marker"
    else
      stalled_s=$(( stalled_s + POLL_S ))
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$command_log" 2>/dev/null || date +%s) ))
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/optics stall gpu /'
        echo "optics stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "optics heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  rm -f "$marker"
  wait "$pid"
}

# The device is sampled once the notebook is past setup, lane warm-up and into its captures.
( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$OUT/reports/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
PROBE_PID=$!

EXPORT_DIR="$ATTEMPT/exports/$STAGE"
EXPORT_LOG="$LOGDIR/${STAGE}_export_${SLURM_JOB_ID}.log"
mkdir -p "$EXPORT_DIR"
cp "$NB" "$EXPORT_DIR/"
IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 || { tail -n 20 "$EXPORT_LOG"; echo "optics FAILED job=$SLURM_JOB_ID notebook build" >&2; exit 1; }
set -m
run_watched "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log" env MPLBACKEND="$EXPORT_MPLBACKEND" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
EXEC_CODE=$?
set +m
tail -n 8 "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log"
[ "$EXEC_CODE" -eq 0 ] || kill "$PROBE_PID" 2>/dev/null
wait "$PROBE_PID" 2>/dev/null
BOTTLENECK="${DT_OPTICS_VERDICT_BOTTLENECK-}"
jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
  ${BOTTLENECK:+--bottleneck "$BOTTLENECK"} > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1 || true
cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
if [ "$EXEC_CODE" -ne 0 ]; then
  echo "optics FAILED job=$SLURM_JOB_ID notebook execution exit=$EXEC_CODE; the partially executed notebook is $IPYNB" >&2
  "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 || true
  exit 1
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/jupyter" nbconvert --to webpdf "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
  echo "optics export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "optics FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
REPORTS="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)/reports"
GREEN="$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["green"])' "$REPORTS/acceptance.json" 2>/dev/null || echo missing)"
if [ "$GREEN" = "True" ]; then
  echo "optics PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=green reports=$REPORTS"
else
  echo "optics NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$REPORTS" >&2
  exit 1
fi
