#!/bin/bash
#SBATCH -J dt-golden
#SBATCH -p batch
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_golden_set_design_%j.log

# G1-18 golden set design freeze: the golden views and a repeat launch of every preset of the release DT_TARGET names
# (config/targets/<target>/golden_set_design.yaml), an accumulated anchor on the fixture preset for the noise floor, the
# derived structural similarity, pixel-difference and embedding thresholds per preset, and the sun, material, geometry and
# label fixtures against them. Submit from the personal clone's digital_twin package after allocating,
# with the measured GPU plan the scheduler requires on this partition:
#   ROOT=$(python tools/allocate_attempt.py --study render_fidelity_regression --experiment golden_set_design | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_golden_set_design.sbatch
# The executed notebook is the run that renders (D-sbaral-001). The 4 h directive is the partition's own requirement,
# sized from the 3.806 s per delivered 1080p frame and the warm Kit start measured in job 6513 (D-sbaral-002) over
# seven launches of twelve views, one at four times the samples, with wide headroom for the shared card. A step dies
# only after its log and outputs stop changing for the stall window, and the liveness evidence prints first.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_GOLDEN_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_GOLDEN_PROBE_DELAY_S:-240}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=golden_set_design
NB="$PKG/notebooks/experiments/render_fidelity_regression/${STAGE}.py"
export DT_TARGET="${DT_TARGET:-jwst}"
TARGET_LAYER="$PKG/config/targets/$DT_TARGET/${STAGE}.yaml"
test -f "$TARGET_LAYER" || { echo "golden refused: no target layer $TARGET_LAYER" >&2; exit 2; }
# the sizing record cites the release this run renders, read from its target layer
knob() { "$PY/python" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["knobs"][sys.argv[2]]["value"])' "$TARGET_LAYER" "$1"; }
VIEWS_DIR="$(knob REGRESSION_VIEWS_DIR)"; REQUIRED_MIB="$(knob REGRESSION_REQUIRED_MIB)"

test -f "$ATTEMPT/attempt.json" || { echo "golden refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "golden refused: no physical GPU in this allocation" >&2; exit 3; }
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(cat "$PKG/src/dtlib/regression.py" "$PKG/src/programs/embed_views.py" "$NB" | sha256sum | cut -d' ' -f1)"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "source_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" --identity "run_mode=$MODE" --identity "target=$DT_TARGET" \
  --set "workers=1:measured:one Kit render owner per grant; the release's 1080p validation captures peaked at ${REQUIRED_MIB} MiB in their process (largest device_memory.process_mib over $VIEWS_DIR/*/*.sidecar.json), so two owners exceed the four-slice floor of 11720 MiB" \
  --set 'frames_per_process=12:protocol:the published validation views of one preset, one launch per arm' \
  --set "resolution=[1920,1080]:prior_probe:$VIEWS_DIR/mirror_specular/capture_report.json:the published validation frame" \
  --set "spp=128:prior_probe:$VIEWS_DIR/mirror_specular/capture_report.json:the published sample count; the anchor arm renders four times it" \
  --set 'expected_s_per_frame=3.806:prior_probe:D-sbaral-002 job 6513:the single-job validation-frame rate on this card' \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "golden start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE target=$DT_TARGET views=$VIEWS_DIR attempt=$ATTEMPT stall_s=$STALL_S probe_s=$PROBE_S"

# One step under a stall window: the process dies only after its log stops growing and no file under the attempt's
# outputs changes for the window, never for elapsed time alone. nbconvert prints little until it finishes, so the
# capture logs and render outputs the notebook writes are the progress signal.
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
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/golden stall gpu /'
        echo "golden stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "golden heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  rm -f "$marker"
  wait "$pid"
}

# The device is sampled once the notebook is past setup and into its captures, so the probe sees steady rendering.
( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$OUT/reports/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
PROBE_PID=$!

EXPORT_DIR="$ATTEMPT/exports/$STAGE"
EXPORT_LOG="$LOGDIR/${STAGE}_export_${SLURM_JOB_ID}.log"
mkdir -p "$EXPORT_DIR"
cp "$NB" "$EXPORT_DIR/"
IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 || { tail -n 20 "$EXPORT_LOG"; echo "golden FAILED job=$SLURM_JOB_ID notebook build" >&2; exit 1; }
set -m
run_watched "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log" env MPLBACKEND="$EXPORT_MPLBACKEND" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
EXEC_CODE=$?
set +m
tail -n 8 "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log"
# a failed notebook releases the allocation now rather than holding it for a probe of nothing
[ "$EXEC_CODE" -eq 0 ] || kill "$PROBE_PID" 2>/dev/null
wait "$PROBE_PID" 2>/dev/null
jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
  --bottleneck memory_bound > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1 || true
cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
if [ "$EXEC_CODE" -ne 0 ]; then
  echo "golden FAILED job=$SLURM_JOB_ID notebook execution exit=$EXEC_CODE; the partially executed notebook is $IPYNB" >&2
  "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 || true
  exit 1
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/jupyter" nbconvert --to webpdf "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
  echo "golden export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "golden FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
REPORTS="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)/reports"
# an executed notebook is not a passed run: the acceptance record decides
GREEN="$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["green"])' "$REPORTS/acceptance.json" 2>/dev/null || echo missing)"
if [ "$GREEN" = "True" ]; then
  echo "golden PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=green reports=$REPORTS"
else
  echo "golden NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$REPORTS" >&2
  exit 1
fi
