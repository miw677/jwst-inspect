#!/bin/bash
#SBATCH -J dt-regate
#SBATCH -p batch
#SBATCH --gres=shard:user:6
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_prefix_regate_v1_%j.log

# OI-02 pre-fix re-gate (G1-06, G1-14): every package the release gate certified before its packaged-root fix,
# re-examined read-only. Each renderable composition and preset renders its root, REGATE_REPEATS repeats of it and,
# where its frames name one, the upstream stage that rendered them; the verdict is composition only and pipeline drift
# is measured beside it. Submit from the personal clone's digital_twin package after allocating, with the measured
# plan copied into the attempt, which is also where this script reads its worker count and sizing sources:
#   ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment prefix_regate_v1 | tail -1)
#   cp plan.json "$ROOT/plan.json"
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --gres=shard:user:6 --comment="$(jwst-gpu-plan comment "$ROOT/plan.json")" sbatch/run_prefix_regate_v1.sbatch
# The executed notebook is the run that renders. A step dies only after its log and outputs stop changing for the
# stall window, and the liveness evidence prints first.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
IMAGE="${DT_CONTAINER_IMAGE:-/data/shared/containers/isaac-sim-6.1.0.sqsh}"
STALL_S="${DT_REGATE_STALL_WINDOW_S:-900}"
POLL_S="${DT_STALL_POLL_S:-60}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_REGATE_PROBE_DELAY_S:-240}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=prefix_regate_v1
NB="$PKG/notebooks/experiments/reuse_reproduction/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "regate refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_CONTAINER_IMAGE="$IMAGE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
test -n "$GPU_UUID" || { echo "regate refused: no physical GPU in this allocation" >&2; exit 3; }
eval "$(jwst-gpu-budget --export)" || true
PLAN="$ATTEMPT/plan.json"
test -f "$PLAN" || { echo "regate refused: no measured plan at $PLAN" >&2; exit 2; }
# the plan the scheduler admitted is the one source of the worker count and the sizing figures
export DT_REGATE_CAPTURE_WORKERS="$("$PY/python" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["workers"]))' "$PLAN")"
mapfile -t PLAN_SETS < <("$PY/python" - "$PLAN" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
w, v, u = p["workers"], p["per_worker_vram_mib"], p["single_worker_profile"]
print(f"workers={w}:measured:ladder in {sys.argv[1]}: " + "; ".join(f"{pt['workers']} worker(s) {pt['units_per_hour']} launches/h ({pt['source']})" for pt in p.get("ladder", [])))
print(f"per_worker_vram_mib={v['value']}:measured:{v['source']}")
print(f"unit_wall_s={u['unit_wall_s']['value']}:measured:{u['unit_wall_s']['source']}")
print(f"gpu_util_pct_one_worker={u['gpu_util_pct']['value']}:measured:{u['gpu_util_pct']['source']}")
print(f"launches={p['independent_units']}:derived:{p['job']}")
EOF
)
# the verdict names a bottleneck only when the plan measured one; its own vocabulary has no word for none
VERDICT_BOTTLENECK=()
case "$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["bottleneck"])' "$PLAN")" in
  vram) VERDICT_BOTTLENECK=(--bottleneck memory_bound) ;;
  cpu) VERDICT_BOTTLENECK=(--bottleneck cpu_bound) ;;
  io) VERDICT_BOTTLENECK=(--bottleneck io_bound) ;;
esac
SHIPPED_REPORT=/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/validation_renders/mirror_specular/capture_report.json
read -r SHIPPED_VIEWS SHIPPED_SPP < <("$PY/python" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(int(r["views"]), int(r["total_spp"]))' "$SHIPPED_REPORT")
ENTRY_SHA="$(cat "$PKG/src/dtlib/regate.py" "$PKG/src/programs/capture_suite.py" "$NB" | sha256sum | cut -d' ' -f1)"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "source_sha256=$ENTRY_SHA" --identity "container=$IMAGE" --identity "stage=$STAGE" --identity "run_mode=$MODE" \
  "${PLAN_SETS[@]/#/--set=}" \
  --set 'resolution=[1920,1080]:prior_probe:/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/validation_renders/mirror_specular/capture_report.json:the shipped frame every arm renders' \
  --set "spp=${SHIPPED_SPP}:prior_probe:${SHIPPED_REPORT}:the shipped sample count every arm renders" \
  --set "frames_per_process=${SHIPPED_VIEWS}:prior_probe:${SHIPPED_REPORT}:the shipped views of one preset, one launch per arm" \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "regate start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID mode=$MODE workers=$DT_REGATE_CAPTURE_WORKERS attempt=$ATTEMPT stall_s=$STALL_S probe_s=$PROBE_S"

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
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/regate stall gpu /'
        echo "regate stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "regate heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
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
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 || { tail -n 20 "$EXPORT_LOG"; echo "regate FAILED job=$SLURM_JOB_ID notebook build" >&2; exit 1; }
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
  "${VERDICT_BOTTLENECK[@]}" > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1 || true
cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
if [ "$EXEC_CODE" -ne 0 ]; then
  echo "regate FAILED job=$SLURM_JOB_ID notebook execution exit=$EXEC_CODE; the partially executed notebook is $IPYNB" >&2
  "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 || true
  exit 1
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/jupyter" nbconvert --to webpdf "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
  echo "regate export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "regate FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
REPORTS="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)/reports"
# an executed notebook is not a passed run: the acceptance record decides
GREEN="$("$PY/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["green"])' "$REPORTS/acceptance.json" 2>/dev/null || echo missing)"
if [ "$GREEN" = "True" ]; then
  echo "regate PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=green reports=$REPORTS"
else
  echo "regate NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$REPORTS" >&2
  exit 1
fi
