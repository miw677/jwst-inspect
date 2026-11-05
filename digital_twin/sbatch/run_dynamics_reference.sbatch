#!/bin/bash
#SBATCH -J dt-dynamics-reference
#SBATCH -p batch
#SBATCH --gres=shard:user:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_dynamics_reference_%j.log

# Operator submit path for dynamics_reference_v1 (G1-22): one notebook run in a one-slice grant, the fixed-step ladders on
# the device as one fused CUDA launch per rung (one thread per fixture case) and the adaptive DOP853 references in CPU
# worker processes sized from the grant, then a green-only executed export into the attempt root.
#   ROOT=$(python tools/allocate_attempt.py --study inspector_physics --experiment dynamics_reference_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment <plan.json>)" sbatch/run_dynamics_reference.sbatch
# The stage is killed only when its log stops growing for the stall window, never for elapsed time alone; the 4 h
# directive is the scheduler's own requirement, sized well above the measured test-mode run.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_STAGE_STALL_S:-1800}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_ON_GREEN="${DT_EXPORT_ON_GREEN:-1}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:-14400}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
# an inherited browser path the job cannot see falls back to the shared browsers, so the PDF export finds Chromium
[ -d "${PLAYWRIGHT_BROWSERS_PATH:-}" ] || PLAYWRIGHT_BROWSERS_PATH="${DT_PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
export PLAYWRIGHT_BROWSERS_PATH

STAGE="dynamics_reference_v1"
NB="notebooks/experiments/inspector_physics/dynamics_reference_v1.py"

if [ -z "${DT_ATTEMPT_ROOT:-}" ] || [ ! -f "${DT_ATTEMPT_ROOT}/attempt.json" ]; then
  echo "dt dynamics reference refused: DT_ATTEMPT_ROOT must name an allocated attempt root (tools/allocate_attempt.py)" >&2
  exit 2
fi
export DT_ATTEMPT_ROOT DT_RUN_MODE="$MODE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
WORKSPACE="$DT_ATTEMPT_ROOT/outputs"
LOGDIR="$DT_ATTEMPT_ROOT/logs"
export DT_RUNS_ROOT="${DT_RUNS_ROOT:-$WORKSPACE/runs}"
mkdir -p "$LOGDIR"
cd "$PKG"

echo "dt dynamics reference start $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} mode $MODE slices ${SLURM_SHARDS_ON_NODE:-0} cpus ${SLURM_CPUS_PER_TASK:-unset} devices ${CUDA_VISIBLE_DEVICES:-none} stall_s $STALL_S attempt $DT_ATTEMPT_ROOT"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,utilization.gpu --format=csv,noheader 2>&1 | sed 's/^/dt dynamics reference device /'

# Run the stage under a stall window: the process dies only after its log stops growing for STALL_S,
# and the liveness evidence (log bytes, mtime age, process state) is printed before any termination.
run_stage() {
  local script="$1" log="$2"
  "$PY/python" "$script" > "$log" 2>&1 &
  local pid=$!
  local last_size=0 stalled_s=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    local size
    size=$(stat -c %s "$log" 2>/dev/null || echo 0)
    if [ "$size" -gt "$last_size" ]; then
      last_size=$size; stalled_s=0
    else
      stalled_s=$(( stalled_s + POLL_S ))
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        local state age
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || date +%s) ))
        echo "dt dynamics reference stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "dt dynamics reference heartbeat $(date -u +%FT%TZ) stage_log=$log bytes=$last_size stalled_s=$stalled_s $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1)"
  done
  wait "$pid"
}

LOG="$LOGDIR/dt_${STAGE}_${SLURM_JOB_ID:-local}.log"
T0=$(date +%s)
echo "dt dynamics reference stage start $(date -u +%FT%TZ) notebook=$NB log=$LOG"
set -m
run_stage "$NB" "$LOG"
CODE=$?
set +m
RUN_DIR=$(grep -o 'root=[^ ]*' "$LOG" | tail -1 | cut -d= -f2)
GREEN=$(grep -o "\[$STAGE done\] status=[A-Z]* green=[A-Za-z]*" "$LOG" | tail -1 | sed 's/.*green=//')
echo "dt dynamics reference script done exit=$CODE green=${GREEN:-unknown} elapsed_s=$(( $(date +%s) - T0 )) run_dir=${RUN_DIR:-none}"
tail -n 3 "$LOG"
if [ "$CODE" -ne 0 ] || [ "${GREEN:-false}" != "True" ]; then
  echo "dt dynamics reference stop: exit=$CODE green=${GREEN:-unknown}; see $LOG" >&2
  exit 1
fi

# Green-only export: build and execute the notebook inside the attempt root, where the identity cache the script run
# just filled makes re-execution cheap, so the clone never carries executed payloads.
if [ "$EXPORT_ON_GREEN" = "1" ]; then
  EXPORT_DIR="$WORKSPACE/notebook"
  EXPORT_LOG="$LOGDIR/dt_${STAGE}_export_${SLURM_JOB_ID:-local}.log"
  mkdir -p "$EXPORT_DIR"
  cp "$NB" "$EXPORT_DIR/"
  E0=$(date +%s)
  IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
  rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
  PDF_STEP=true
  if [ "$EXPORT_PDF" = "1" ]; then
    PDF_STEP="timeout $EXPORT_PDF_TIMEOUT_S $PY/jupyter nbconvert --to webpdf $IPYNB"
  fi
  if JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 \
    && MPLBACKEND="$EXPORT_MPLBACKEND" DT_CACHE_REFRESH=false timeout "$EXPORT_TIMEOUT_S" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
         --ExecutePreprocessor.timeout="$EXPORT_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
    && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
    && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
    echo "dt dynamics reference export ok elapsed_s=$(( $(date +%s) - E0 )) ipynb=$IPYNB html=$EXPORT_DIR/${STAGE}.html pdf=$EXPORT_DIR/${STAGE}.pdf log=$EXPORT_LOG"
  else
    echo "dt dynamics reference stop: export failed after a green run; see $EXPORT_LOG" >&2
    exit 1
  fi
fi
echo "dt dynamics reference finished $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} run_dir=${RUN_DIR:-none}"
