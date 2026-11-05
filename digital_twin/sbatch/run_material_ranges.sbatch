#!/bin/bash
#SBATCH -J dt-material-ranges
#SBATCH -p batch
#SBATCH --gres=shard:user:12
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_material_ranges_%j.log

# G1-05 material randomization ranges: every endpoint of both targets' ranges rendered against a nominal and a repeat
# on the published views, with the midpoint rung of any endpoint that fails the render check. Submit from the
# personal clone's digital_twin package after allocating the attempt and checking the plan:
#   ROOT=$(python tools/allocate_attempt.py --study materials_radiometry --experiment material_ranges_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_material_ranges.sbatch
# The executed notebook is the run that renders. The 6 h directive is the partition's own requirement: 102 launches at
# the owner ladder's 63.3 per hour at four owners plus the lane warm-up is the plan's expected wall, and the directive
# also holds a midpoint rung for every endpoint and one relaunch round. A step
# dies only after its log stops growing and no output changes for the stall window, and the liveness evidence prints
# before any termination. The same script runs the test pass under srun on the interactive partition.
# A re-execution at another capture worker count sets DT_RANGES_CAPTURE_WORKERS with DT_RANGES_WORKERS_SOURCE naming its
# evidence, and sizes --gres, the CPUs, the memory and the plan to that count; the script refuses a count without a source.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_RANGES_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_RANGES_PROBE_DELAY_S:-240}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
WORKERS="${DT_RANGES_CAPTURE_WORKERS:-4}"
# a count other than the ladder's four carries its own source, since the ladder text describes four owners
WORKERS_SOURCE="${DT_RANGES_WORKERS_SOURCE:-measured:capture owner ladder attempt measured_optics_v2__20260924T191359Z__apmc5__1826ca jobs 6786-6789 on the same capture path (one Kit launch per arm and preset, twelve 1080p views): 35.1, 48.5 and 63.3 launches per hour at one, two and four owners (outputs/ladder/*/ladder_point.json and ladder_part.json), with the device at a 100 percent SM median from two owners (probe_6788.json) and at four (probe_6804.json, job 6804 GO)}"
test "$WORKERS" = 4 || test -n "${DT_RANGES_WORKERS_SOURCE:-}" || { echo "ranges refused: DT_RANGES_CAPTURE_WORKERS=$WORKERS needs DT_RANGES_WORKERS_SOURCE naming its evidence" >&2; exit 2; }
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=material_ranges_v1
NB="$PKG/notebooks/experiments/materials_radiometry/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "ranges refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "ranges refused: no physical GPU in this allocation" >&2; exit 3; }
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(cat "$PKG/src/dtlib/material_ranges.py" "$PKG/src/dtlib/optics_v2.py" "$PKG/src/dtlib/glare.py" "$PKG/src/dtlib/spectral.py" "$PKG/config/targets/jwst/material_ranges_v1.yaml" "$PKG/config/targets/roman/material_ranges_v1.yaml" "$NB" | sha256sum | cut -d' ' -f1)"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "source_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" --identity "run_mode=$MODE" \
  --set "workers=${WORKERS}:${WORKERS_SOURCE}" \
  --set 'frames_per_process=12:protocol:each published preset carries twelve views; one launch per arm and preset with the exposure probe on the preset calibration view' \
  --set 'resolution=[1920,1080]:prior_probe:/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json:the published validation frame' \
  --set 'spp=128:prior_probe:/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/mirror_specular/capture_report.json:the published sample count' \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "ranges start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE workers=$WORKERS attempt=$ATTEMPT stall_s=$STALL_S probe_s=$PROBE_S"

# One step under a stall window: the process dies only after its log stops growing and no file under the attempt's
# outputs changes for the window, never for elapsed time alone. The capture logs and renders are the progress signal.
run_watched() {
  local command_log="$1"; shift
  "$@" > "$command_log" 2>&1 &
  local pid=$! last_size=0 stalled_s=0 size state age marker
  marker=$(mktemp)
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    size=$(stat -c %s "$command_log" 2>/dev/null || echo 0)
    # the script's own probe, sizing and allocation files are not the step's progress
    if [ "$size" -gt "$last_size" ] || [ -n "$(find "$OUT" -type f -newer "$marker" ! -name "probe_${SLURM_JOB_ID}*" ! -name "sizing_${SLURM_JOB_ID}.json" ! -name "allocation_${SLURM_JOB_ID}.txt" -print -quit 2>/dev/null)" ]; then
      last_size=$size; stalled_s=0; touch "$marker"
    else
      stalled_s=$(( stalled_s + POLL_S ))
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$command_log" 2>/dev/null || date +%s) ))
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/ranges stall gpu /'
        echo "ranges stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "ranges heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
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
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 || { tail -n 20 "$EXPORT_LOG"; echo "ranges FAILED job=$SLURM_JOB_ID notebook build" >&2; exit 1; }
set -m
run_watched "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log" env MPLBACKEND="$EXPORT_MPLBACKEND" DT_RANGES_CAPTURE_WORKERS="$WORKERS" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
EXEC_CODE=$?
set +m
tail -n 8 "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log"
# a failed notebook releases the allocation now rather than holding it for a probe of nothing
[ "$EXEC_CODE" -eq 0 ] || kill "$PROBE_PID" 2>/dev/null
wait "$PROBE_PID" 2>/dev/null
jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
  > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1 || true
cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
if [ "$EXEC_CODE" -ne 0 ]; then
  echo "ranges FAILED job=$SLURM_JOB_ID notebook execution exit=$EXEC_CODE; the partially executed notebook is $IPYNB" >&2
  "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 || true
  exit 1
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/jupyter" nbconvert --to webpdf "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
  echo "ranges export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "ranges FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
REPORTS="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)/reports"
# an executed notebook is not a passed run: the acceptance record decides
GREEN="$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["green"])' "$REPORTS/acceptance.json" 2>/dev/null || echo missing)"
if [ "$GREEN" = "True" ]; then
  echo "ranges PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=green reports=$REPORTS"
else
  echo "ranges NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$REPORTS" >&2
  exit 1
fi
