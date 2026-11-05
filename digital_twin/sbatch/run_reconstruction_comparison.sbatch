#!/bin/bash
#SBATCH -J dt-reconstruction-compare
#SBATCH -p batch
#SBATCH --gres=shard:user:12
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_reconstruction_compare_%j.log

# The three-way reconstruction comparison of one target: the delivered NASA model, the first rebuild and the corrected
# rebuild side by side in one stage, rendered through the release's cameras under one calibrated exposure, with the
# chain's reconstruction stages, both rebuilds audited, and the photo-consistency evidence. Submit from the personal
# clone's digital_twin package after allocating the attempt, with the chain attempt that built the corrected release:
#   ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment reconstruction_comparison_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" DT_TARGET=jwst DT_COMPARE_CHAIN_ATTEMPT=<target_build_v1 attempt> \
#     sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_reconstruction_comparison.sbatch
# The device work is the capture wave: independent launches at DT_COMPARE_RENDER_WORKERS owners, each admitted at
# DT_COMPARE_RENDER_REQUIRED_MIB, which the twelve slices hold. The 6 h directive is the partition's requirement;
# nothing is killed for elapsed time, a step dies only after nothing under the attempt changes for the stall window,
# and the liveness evidence prints before any termination.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
TARGET="${DT_TARGET:-jwst}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_COMPARE_STALL_WINDOW_S:-1800}"
POLL_S="${DT_STALL_POLL_S:-30}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:--1}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_COMPARE_PROBE_DELAY_S:-240}"
STAGE=reconstruction_comparison_v1
NB="$PKG/notebooks/experiments/reuse_reproduction/${STAGE}.py"
WORKERS="${DT_COMPARE_RENDER_WORKERS:-4}"

test -n "${DT_COMPARE_CHAIN_ATTEMPT:-}" || { echo "comparison refused: DT_COMPARE_CHAIN_ATTEMPT names no chain attempt" >&2; exit 2; }
test -f "$ATTEMPT/attempt.json" || { echo "comparison refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_TARGET="$TARGET"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
mkdir -p "$LOGDIR" "$OUT/reports"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"

# A grant with no visible device blocks the stage rather than running the device work on the host.
if ! "$PY/python" - <<'PYEOF'
import sys
sys.path.insert(0, "src")
from dtlib import allocation
alloc = allocation.detect()
print(f"comparison allocation source={alloc.source} seats={alloc.shards} seat_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} devices={len(alloc.device_uuids)}", flush=True)
if not (alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids):
    print("comparison refused: no physical GPU in this allocation", file=sys.stderr); sys.exit(3)
PYEOF
then
  exit 2
fi

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; print(allocation.detect().device_uuids[0])')"
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(sha256sum "$NB" | cut -d' ' -f1)"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "notebook_sha256=$ENTRY_SHA" --identity "stage=$STAGE" --identity "target=$TARGET" \
  --set "workers=$WORKERS:prior_probe:/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260924T031004Z__apmc5__959e27/attempt/plan_gate_head_w4_i12.json" \
  --set 'frames_per_process=0:derived:each launch renders every requested view of one subject or one reconstruction stage' \
  --set 'resolution=[1920,1080]:protocol:the release preset frame size, COMPARE_WIDTH and COMPARE_HEIGHT' \
  --set 'spp=128:protocol:the release preset sample count, COMPARE_TOTAL_SPP' \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "comparison start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID target=$TARGET run_mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S chain=${DT_COMPARE_CHAIN_ATTEMPT} workers=$WORKERS"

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
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/comparison stall gpu /'
        echo "comparison stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age attempt_quiet_s=$stalled_s window_s=$STALL_S: nothing written under $ATTEMPT either, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "comparison heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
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
  run_watched "$EXECUTE_LOG" "$PY/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout="$EXPORT_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
  EXECUTE_CODE=$?
  export MPLBACKEND=Agg
  set +m
  tail -n 4 "$EXECUTE_LOG"
fi
echo "comparison notebook build=$BUILD_CODE execute=$EXECUTE_CODE ipynb=$IPYNB log=$EXECUTE_LOG"
if kill -0 "$PROBE_PID" 2>/dev/null; then
  pkill -TERM -P "$PROBE_PID" 2>/dev/null; kill -TERM "$PROBE_PID" 2>/dev/null
  echo "comparison probe still pending when the notebook ended; stopped"
fi
wait "$PROBE_PID" 2>/dev/null
if [ -s "$OUT/reports/probe_${SLURM_JOB_ID}.json" ]; then
  # a named bottleneck uses the preflight vocabulary (client_starved, launch_bound_eager, memory_bound, io_bound, cpu_bound)
  BOTTLENECK="${DT_COMPARE_VERDICT_BOTTLENECK-}"
  jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
    ${BOTTLENECK:+--bottleneck "$BOTTLENECK"} > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1
  VERDICT_CODE=$?
  cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
  echo "comparison preflight verdict exit=$VERDICT_CODE bottleneck=${BOTTLENECK:-none} report=$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
else
  echo "comparison probe wrote no sample; see $LOGDIR/probe_${SLURM_JOB_ID}.log"
fi
if [ "$BUILD_CODE" -eq 0 ] && [ "$EXECUTE_CODE" -eq 0 ] \
  && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
  echo "comparison export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "comparison FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
# A green export proves the notebook ran; the verdict reads the run's own summary and refuses on a failed criterion.
RUN_DIR="$(ls -d "$OUT"/runs/*_${STAGE}_* 2>/dev/null | tail -1)"
if ! "$PY/python" - "$RUN_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1]) if sys.argv[1] else None
summary = run / "reports/run_summary.json" if run else None
if summary is None or not summary.is_file():
    print(f"comparison refused: no run summary under {run}", file=sys.stderr); raise SystemExit(2)
payload = json.loads(summary.read_text(encoding="utf-8"))
print(f"comparison verdict target={payload.get('target')} findings={payload.get('findings')} photo={payload.get('photo_pairs')} acceptance={payload.get('acceptance_passed')}/{payload.get('acceptance_total')}", flush=True)
if payload.get("acceptance_passed") != payload.get("acceptance_total"):
    print("comparison refused: an acceptance criterion failed", file=sys.stderr); raise SystemExit(1)
PYEOF
then
  echo "comparison FAILED job=$SLURM_JOB_ID; see $RUN_DIR" >&2
  exit 1
fi
echo "comparison PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) run=$RUN_DIR"
