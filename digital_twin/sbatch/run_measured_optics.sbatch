#!/bin/bash
#SBATCH -J dt-optics-v2
#SBATCH -p batch
#SBATCH --gres=shard:user:12
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_measured_optics_%j.log

# G1-11S measured optics: the glare noise floor, the derived release-gate tolerance, and the v2 coating and surface
# detail against that floor. Submit from the personal clone's digital_twin package after allocating the attempt:
#   ROOT=$(python tools/allocate_attempt.py --study materials_radiometry --experiment measured_optics_v2 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_measured_optics.sbatch
# A matched-cost run compares cost across arms and needs one launch owner (protocol cost revision, D-apmc5-071); the plan
# gate's best-point rule refuses one worker on batch, long and admin, so it runs on the interactive tier as a measurement
# under D-apmc5-069, as job 7245 did (D-apmc5-103):
#   DT_ATTEMPT_ROOT="$ROOT" DT_OPTICS_CAPTURE_WORKERS=1 DT_OPTICS_WORKERS_REASON="<why one owner>" DT_OPTICS_VERDICT_BOTTLENECK= \
#     sbatch -p interactive --gres=shard:user:3 --cpus-per-task=8 --mem=32G --time=04:00:00 sbatch/run_measured_optics.sbatch
# Three slices are what one owner's OPTICS_REQUIRED_MIB needs, above the two-slice envelope, so the approval gate would review a
# member's submission (slurm_policy.md section 6; it runs in observe mode today and records a would-hold); 32 GB holds job 7245's measured peaks of 15.9 GiB for
# the batch step and 6.3 GiB for a capture step.
# The executed notebook is the run that renders (D-sbaral-001): no script pass fills a cache ahead of it. The 6 h
# directive is the partition's own requirement, sized from the 3.806 s per delivered 1080p frame and the warm Kit
# start measured in job 6513 (D-sbaral-002) over the plan's frame count, with wide headroom. A step dies only after
# its log stops growing for the stall window, and the liveness evidence prints before any termination.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_OPTICS_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_OPTICS_PROBE_DELAY_S:-240}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=measured_optics_v2
NB="$PKG/notebooks/experiments/materials_radiometry/${STAGE}.py"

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
ENTRY_SHA="$(cat "$PKG/src/dtlib/optics_v2.py" "$PKG/src/dtlib/glare.py" "$PKG/src/dtlib/thinfilm.py" "$PKG/src/dtlib/surface_detail.py" "$NB" | sha256sum | cut -d' ' -f1)"
# The ladder's best point is the default; another owner count is a measurement condition and must say why.
WORKERS="${DT_OPTICS_CAPTURE_WORKERS:-4}"
if [ "$WORKERS" = "4" ]; then
  WORKERS_SET='workers=4:measured:noise-arm owner ladder attempt 1826ca jobs 6786-6789: 35.1, 48.5 and 63.3 launches per hour at one, two and four owners with the repeat level with the anchor at every point; each owner peaks at 7606.8 MiB, four at OPTICS_REQUIRED_MIB 7700 need 30800 MiB of the twelve-slice 35160 MiB, about 12 percent headroom against the preflight'"'"'s 10'
else
  WORKERS_SET="workers=$WORKERS:protocol:${DT_OPTICS_WORKERS_REASON:?set DT_OPTICS_WORKERS_REASON when the owner count departs from the ladder point}"
fi
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "source_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" --identity "run_mode=$MODE" \
  --set "$WORKERS_SET" \
  --set 'frames_per_process=12:protocol:the published JWST validation set, three presets by twelve views, one launch per arm and preset with the exposure probe on the preset calibration view' \
  --set 'resolution=[1920,1080]:prior_probe:/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json:the published validation frame' \
  --set 'spp=128:prior_probe:/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json:the published sample count; the anchor arm requests four times it and, until its launches pass --accumulate-total, reaches 128 (D-apmc5-101)' \
  --set 'expected_s_per_frame=3.806:prior_probe:D-sbaral-002 job 6513:the single-job validation-frame rate on this card' \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "optics start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S probe_s=$PROBE_S"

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

# The device is sampled once the notebook is past setup and into its captures, so the probe sees steady rendering.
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
# a failed notebook releases the allocation now rather than holding it for a probe of nothing
[ "$EXEC_CODE" -eq 0 ] || kill "$PROBE_PID" 2>/dev/null
wait "$PROBE_PID" 2>/dev/null
# memory_bound holds at the four-owner point, where VRAM stops a fifth owner; a one-owner measurement names none
BOTTLENECK="${DT_OPTICS_VERDICT_BOTTLENECK-memory_bound}"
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
# an executed notebook is not a passed run: the acceptance record decides
GREEN="$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["green"])' "$REPORTS/acceptance.json" 2>/dev/null || echo missing)"
if [ "$GREEN" = "True" ]; then
  echo "optics PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=green reports=$REPORTS"
else
  echo "optics NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$REPORTS" >&2
  exit 1
fi
