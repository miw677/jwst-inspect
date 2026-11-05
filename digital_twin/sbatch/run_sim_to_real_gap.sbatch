#!/bin/bash
#SBATCH -J dt-sim-to-real-gap
#SBATCH -p batch
#SBATCH --gres=shard:user:6
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_sim_to_real_gap_%j.log

# The sim-to-real gap analysis: camera fitted to the reference photograph, then a seeded clean-room lighting search
# scored by ResNet-50 embedding distance to it (G1-04). Submit from the personal clone's digital_twin package after
# allocating the attempt:
#   ROOT=$(python tools/allocate_attempt.py --study lighting_epochs --experiment sim_to_real_gap_analysis | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_sim_to_real_gap.sbatch
# The photograph defaults to its ingested copy under /data/shared/raw; DT_S2R_PHOTO with DT_S2R_PHOTO_SHA256 names another,
# and DT_S2R_PROFILE=<name> loads a photograph's settings from config/experiments/sim_to_real_gap_analysis_profiles/<name>.env
# (goddard_2016, chamber_a_2017), each value yielding to one already set.
# Add DT_S2R_LIGHTING_SOURCE_RUN=<finished full run> to hold the lighting of that run and search only the gold.
# The device work is one Kit owner per generation at DT_S2R_RENDER_REQUIRED_MIB, which the six slices hold. The 12 h
# directive is the partition's requirement; a step dies only after nothing under the attempt changes for the stall window.

set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_S2R_STALL_WINDOW_S:-1800}"
POLL_S="${DT_STALL_POLL_S:-30}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:--1}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_S2R_PROBE_DELAY_S:-240}"
STAGE=sim_to_real_gap_analysis
NBNAME=sim-to-real-gap-analysis
NB="$PKG/notebooks/experiments/lighting_epochs/${NBNAME}.py"
WORKERS="${DT_S2R_RENDER_WORKERS:-1}"

if [ -n "${DT_S2R_PROFILE:-}" ]; then
  PROFILE_FILE="$PKG/config/experiments/sim_to_real_gap_analysis_profiles/${DT_S2R_PROFILE}.env"
  test -f "$PROFILE_FILE" || { echo "s2r refused: DT_S2R_PROFILE=$DT_S2R_PROFILE names no profile at $PROFILE_FILE" >&2; exit 2; }
  # shellcheck source=/dev/null
  . "$PROFILE_FILE"
  echo "s2r profile $DT_S2R_PROFILE loaded from $PROFILE_FILE photo=$DT_S2R_PHOTO"
fi
test -z "${DT_S2R_PHOTO:-}" || test -f "$DT_S2R_PHOTO" || { echo "s2r refused: DT_S2R_PHOTO names no photograph file" >&2; exit 2; }
PHOTO="${DT_S2R_PHOTO:-$("$PY/python" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["knobs"]["S2R_PHOTO"]["value"])' "$PKG/config/experiments/sim_to_real_gap_analysis.yaml")}"
test -f "$PHOTO" || { echo "s2r refused: the photograph $PHOTO is not a file" >&2; exit 2; }
test -f "$ATTEMPT/attempt.json" || { echo "s2r refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE"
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
print(f"s2r allocation source={alloc.source} seats={alloc.shards} seat_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} devices={len(alloc.device_uuids)}", flush=True)
if not (alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids):
    print("s2r refused: no physical GPU in this allocation", file=sys.stderr); sys.exit(3)
PYEOF
then
  exit 2
fi

GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; print(allocation.detect().device_uuids[0])')"
PHOTO_WH="$("$PY/python" -c 'import sys; from PIL import Image; w, h = Image.open(sys.argv[1]).size; print(f"[{w},{h}]")' "$PHOTO")"
eval "$(jwst-gpu-budget --export)" || true
ENTRY_SHA="$(sha256sum "$NB" | cut -d' ' -f1)"
# the sizing record names the grant this job holds, read from its own allocation
GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
jwst-gpu-preflight record --workload render --out "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
  --identity "notebook_sha256=$ENTRY_SHA" --identity "stage=$STAGE" \
  --set "workers=$WORKERS:measured:one Kit owner peaks near DT_S2R_RENDER_REQUIRED_MIB and six slices hold one; see the test-mode capture reports" \
  --set 'frames_per_process=0:derived:each launch renders one generation of the lighting search' \
  --set "resolution=$PHOTO_WH:protocol:the reference photograph frame size, read from DT_S2R_PHOTO" \
  --set 'spp=128:protocol:the release validation sample count, S2R_TOTAL_SPP' \
  --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
  --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation"

echo "s2r start $(date -u +%FT%TZ) job=$SLURM_JOB_ID gpu=$GPU_UUID run_mode=$MODE attempt=$ATTEMPT stall_s=$STALL_S workers=$WORKERS"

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
        nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/s2r stall gpu /'
        echo "s2r stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age attempt_quiet_s=$stalled_s window_s=$STALL_S: nothing written under $ATTEMPT either, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "s2r heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  wait "$pid"
}

( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$OUT/reports/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
PROBE_PID=$!

# The run of record is the executed notebook: built from the source, executed end to end in this allocation, and
# exported from the executed .ipynb, never from the .py.
EXPORT_DIR="$ATTEMPT/exports/$NBNAME"
EXPORT_LOG="$LOGDIR/${STAGE}_export_${SLURM_JOB_ID}.log"
mkdir -p "$EXPORT_DIR"
cp "$NB" "$EXPORT_DIR/"
IPYNB="$EXPORT_DIR/${NBNAME}.ipynb"
rm -f "$IPYNB" "$EXPORT_DIR/${NBNAME}.html" "$EXPORT_DIR/${NBNAME}.pdf"
PDF_STEP=true
if [ "$EXPORT_PDF" = "1" ]; then
  PDF_STEP="timeout $EXPORT_PDF_TIMEOUT_S $PY/jupyter nbconvert --to webpdf $IPYNB"
fi
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${NBNAME}.py" > "$EXPORT_LOG" 2>&1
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
echo "s2r notebook build=$BUILD_CODE execute=$EXECUTE_CODE ipynb=$IPYNB log=$EXECUTE_LOG"
if kill -0 "$PROBE_PID" 2>/dev/null; then
  pkill -TERM -P "$PROBE_PID" 2>/dev/null; kill -TERM "$PROBE_PID" 2>/dev/null
  echo "s2r probe still pending when the notebook ended; stopped"
fi
wait "$PROBE_PID" 2>/dev/null
if [ -s "$OUT/reports/probe_${SLURM_JOB_ID}.json" ]; then
  # a named bottleneck uses the preflight vocabulary (client_starved, launch_bound_eager, memory_bound, io_bound, cpu_bound)
  BOTTLENECK="${DT_S2R_VERDICT_BOTTLENECK-}"
  jwst-gpu-preflight verdict --record "$OUT/reports/sizing_${SLURM_JOB_ID}.json" --probe "$OUT/reports/probe_${SLURM_JOB_ID}.json" \
    ${BOTTLENECK:+--bottleneck "$BOTTLENECK"} > "$OUT/reports/verdict_${SLURM_JOB_ID}.txt" 2>&1
  VERDICT_CODE=$?
  cat "$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
  echo "s2r preflight verdict exit=$VERDICT_CODE bottleneck=${BOTTLENECK:-none} report=$OUT/reports/verdict_${SLURM_JOB_ID}.txt"
else
  echo "s2r probe wrote no sample; see $LOGDIR/probe_${SLURM_JOB_ID}.log"
fi
if [ "$BUILD_CODE" -eq 0 ] && [ "$EXECUTE_CODE" -eq 0 ] \
  && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
  echo "s2r export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "s2r FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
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
    print(f"s2r refused: no run summary under {run}", file=sys.stderr); raise SystemExit(2)
payload = json.loads(summary.read_text(encoding="utf-8"))
print(f"s2r verdict release_cosine={payload.get('release_cosine')} best_cosine={payload.get('best_cosine')} render_iou={payload.get('fit_rendered_iou')} acceptance={payload.get('acceptance_passed')}/{payload.get('acceptance_total')}", flush=True)
if payload.get("acceptance_passed") != payload.get("acceptance_total"):
    print("s2r refused: an acceptance criterion failed", file=sys.stderr); raise SystemExit(1)
PYEOF
then
  echo "s2r FAILED job=$SLURM_JOB_ID; see $RUN_DIR" >&2
  exit 1
fi
echo "s2r PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) run=$RUN_DIR"
