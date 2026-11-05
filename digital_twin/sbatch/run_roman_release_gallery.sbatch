#!/bin/bash
#SBATCH -J dt-roman-gallery
#SBATCH -p batch
#SBATCH --gres=shard:user:7
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_roman_gallery_%j.log

# Operator submit path for roman_release_gallery_v1: the notebook is built from its script and executed once,
# end to end, as the run of record inside this GPU grant (silhouettes and renders at the published SVS cameras, comparison stills and two orbit
# loops all run here), then exported to HTML and PDF from the executed notebook.
# Submit from the personal clone's digital_twin package after allocating the attempt and writing the measured plan:
#   ROOT=$(python tools/allocate_attempt.py --study scene_reconstruction --experiment roman_release_gallery_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch --gres=shard:user:<N> --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_roman_release_gallery.sbatch
# The run ends only when its log and its attempt outputs stop changing for the stall window, never for elapsed time;
# the 24 h directive above is the partition's own requirement, sized with wide headroom over the measured probe.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_STAGE_STALL_S:-2700}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
# -1 disables nbclient's per-cell deadline: the stall window below bounds the notebook execution
EXPORT_CELL_TIMEOUT_S="${DT_EXPORT_CELL_TIMEOUT_S:--1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE="roman_release_gallery_v1"
NB="notebooks/experiments/scene_reconstruction/${STAGE}.py"

if [ -z "${DT_ATTEMPT_ROOT:-}" ] || [ ! -f "${DT_ATTEMPT_ROOT}/attempt.json" ]; then
  echo "dt roman-gallery refused: DT_ATTEMPT_ROOT must name an allocated attempt root (tools/allocate_attempt.py)" >&2
  exit 2
fi
export DT_ATTEMPT_ROOT DT_RUN_MODE="$MODE"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
WORKSPACE="$DT_ATTEMPT_ROOT/outputs"
LOGDIR="$DT_ATTEMPT_ROOT/logs"
export DT_RUNS_ROOT="${DT_RUNS_ROOT:-$WORKSPACE/runs}"
mkdir -p "$LOGDIR" "$WORKSPACE"
cd "$PKG"

echo "dt roman-gallery start $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} mode $MODE slices ${SLURM_SHARDS_ON_NODE:-0} cpus ${SLURM_CPUS_ON_NODE:-0} stall_s $STALL_S attempt $DT_ATTEMPT_ROOT commit $(git -C "$PKG" rev-parse HEAD) worktree $( [ -z "$(git -C "$PKG" status --porcelain -- .)" ] && echo clean || echo dirty)"
jwst-gpu-budget 2>&1 | sed 's/^/dt roman-gallery budget /'

# A command dies only after its log stops growing and nothing under the attempt outputs is written for STALL_S;
# the liveness evidence (log bytes, mtime age, newest output, process state) is printed before any termination.
watch_run() {
  local log="$1"; shift
  "$@" >> "$log" 2>&1 &
  local pid=$!
  local last_size=0 stalled_s=0 stamp
  stamp=$(mktemp "$LOGDIR/.watch_XXXXXX")
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    local size wrote
    size=$(stat -c %s "$log" 2>/dev/null || echo 0)
    wrote=$(find "$WORKSPACE" -newer "$stamp" -type f -print -quit 2>/dev/null)
    touch "$stamp"
    if [ "$size" -gt "$last_size" ] || [ -n "$wrote" ]; then
      last_size=$size; stalled_s=0
    else
      stalled_s=$(( stalled_s + POLL_S ))
      if [ "$stalled_s" -ge "$STALL_S" ]; then
        local state age
        state=$(ps -o stat= -p "$pid" 2>/dev/null || echo gone)
        age=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || date +%s) ))
        echo "dt roman-gallery stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age outputs_written=none stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        rm -f "$stamp"
        return 124
      fi
    fi
    echo "dt roman-gallery heartbeat $(date -u +%FT%TZ) log=$log bytes=$last_size outputs_written=${wrote:+yes} stalled_s=$stalled_s"
  done
  rm -f "$stamp"
  wait "$pid"
}

EXPORT_DIR="$DT_ATTEMPT_ROOT/exports/$STAGE"
EXPORT_LOG="$LOGDIR/dt_${STAGE}_export_${SLURM_JOB_ID:-local}.log"
mkdir -p "$EXPORT_DIR"
cp "$NB" "$EXPORT_DIR/"
IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
T0=$(date +%s)
if ! JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1; then
  echo "dt roman-gallery stop: notebook build failed; see $EXPORT_LOG" >&2
  exit 1
fi
set -m
watch_run "$EXPORT_LOG" env MPLBACKEND="$EXPORT_MPLBACKEND" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
  --ExecutePreprocessor.timeout="$EXPORT_CELL_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
CODE=$?
set +m
echo "dt roman-gallery execute exit=$CODE elapsed_s=$(( $(date +%s) - T0 ))"
SUMMARY=$(ls -t "$DT_RUNS_ROOT"/*_"${STAGE}"_"${MODE}"/reports/run_summary.json 2>/dev/null | head -1)
GREEN=$("$PY/python" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('acceptance_green') and d.get('slurm_job_id')==sys.argv[2])" "${SUMMARY:-/dev/null}" "${SLURM_JOB_ID:-}" 2>/dev/null)
echo "dt roman-gallery summary=${SUMMARY:-none} green=${GREEN:-unknown}"
if [ "$CODE" -ne 0 ] || [ "${GREEN:-False}" != "True" ]; then
  echo "dt roman-gallery stop: exit=$CODE green=${GREEN:-unknown}; the executed notebook keeps every output up to the failure at $IPYNB" >&2
  exit 1
fi
PDF_STEP=true
if [ "$EXPORT_PDF" = "1" ]; then
  PDF_STEP="timeout $EXPORT_PDF_TIMEOUT_S $PY/jupyter nbconvert --to webpdf $IPYNB"
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
  echo "dt roman-gallery export ok ipynb=$IPYNB html=$EXPORT_DIR/${STAGE}.html pdf=$EXPORT_DIR/${STAGE}.pdf"
else
  echo "dt roman-gallery stop: export failed after a green run; see $EXPORT_LOG" >&2
  exit 1
fi
echo "dt roman-gallery finished $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} elapsed_s=$(( $(date +%s) - T0 ))"
