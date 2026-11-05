#!/bin/bash
#SBATCH -J dt-inspector-validate
#SBATCH -p batch
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_inspector_validate_%j.log

# Operator submit path for the inspector_microsat_v2 validation notebook inside a GPU allocation: the notebook
# re-reads and re-hashes the retained artifacts of the inspector attempt, recomputes the appearance metrics on the
# granted device with CuPy and cross-checks them against the judgement receipt, records the acceptance sheet, then
# a green-only executed export (ipynb, HTML, PDF) from the same allocation. The run is data-parallel array work over
# twenty-one 1920x1080 buffer sets per render set, so it holds a shard grant with its CPU and memory and puts that
# work on the granted device; resize slices at submit with `sbatch --gres=shard:user:N`.
#   DT_ATTEMPT_ROOT="$R" sbatch sbatch/run_inspector_validation.sbatch
# The stage is killed only when its log stops growing for the stall window, never for elapsed time alone;
# the 1 h directive is the scheduler's own requirement, sized well above the minutes the run takes.
set -uo pipefail

PY="${DT_NOTEBOOK_BIN:-/data/shared/env/miniforge3/envs/jwst-dt/bin}"
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_STAGE_STALL_S:-1800}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_ON_GREEN="${DT_EXPORT_ON_GREEN:-1}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:-14400}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_CONVERTER="${DT_EXPORT_CONVERTER:-/data/shared/admin/JWST_Inspect/assets/docs/md_to_pdf_shared.py}"
EXPORT_CSS="${DT_EXPORT_CSS:-/data/shared/admin/JWST_Inspect/assets/docs/shared_pdf_dark.css}"
EXPORT_MERMAID_CFG="${DT_EXPORT_MERMAID_CONFIG:-/data/shared/admin/JWST_Inspect/assets/docs/mermaid_dark_config.json}"
EXPORT_WEASYPRINT="${DT_EXPORT_WEASYPRINT:-/data/shared/env/miniforge3/envs/jwst-base/bin/weasyprint}"
EXPORT_TITLE="${DT_EXPORT_TITLE:-Inspector Microsat v2 Validation}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

STAGE="inspector_microsat_v2"
NB="notebooks/experiments/reuse_reproduction/inspector_microsat_v2.py"

if [ -z "${DT_ATTEMPT_ROOT:-}" ] || [ ! -f "${DT_ATTEMPT_ROOT}/attempt.json" ]; then
  echo "dt inspector validate refused: DT_ATTEMPT_ROOT must name an allocated attempt root (tools/allocate_attempt.py)" >&2
  exit 2
fi
export DT_ATTEMPT_ROOT DT_RUN_MODE="$MODE" INSPECTOR_TEXTURE_DEVICE="${INSPECTOR_TEXTURE_DEVICE:-cuda}"
# The notebook asserts the device it was granted; refuse a grant without one rather than fall back to the host.
if ! "$PY/python" - <<'PYEOF'
import sys
sys.path.insert(0, "src")
from dtlib import allocation
alloc = allocation.detect()
print(f"dt inspector validate allocation source={alloc.source} seats={alloc.shards} budget_mib={alloc.budget_mib} cpus={alloc.cpus} devices={list(alloc.device_uuids)}", flush=True)
sys.exit(0 if alloc.in_allocation and alloc.shards > 0 and alloc.device_uuids else 3)
PYEOF
then
  echo "dt inspector validate refused: no GPU device in this allocation; submit with --gres=shard:user:N" >&2
  exit 2
fi
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
WORKSPACE="$DT_ATTEMPT_ROOT/outputs"
LOGDIR="$DT_ATTEMPT_ROOT/logs"
export DT_RUNS_ROOT="${DT_RUNS_ROOT:-$WORKSPACE/runs}"
mkdir -p "$LOGDIR"
cd "$PKG"

echo "dt inspector validate start $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} mode $MODE slices ${SLURM_SHARDS_ON_NODE:-0} stall_s $STALL_S attempt $DT_ATTEMPT_ROOT"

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
        echo "dt inspector validate stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "dt inspector validate heartbeat $(date -u +%FT%TZ) stage_log=$log bytes=$last_size stalled_s=$stalled_s"
  done
  wait "$pid"
}

# Preserve executed outputs while applying the canonical stylesheet and shared PDF converter.
export_proof() {
  local notebook="$1" directory stem inputs
  directory=$(dirname "$notebook")
  stem=$(basename "$notebook" .ipynb)
  inputs="$directory/pdf_inputs"
  "$PY/jupyter" nbconvert --to html --theme dark --embed-images --output-dir "$directory" "$notebook" || return $?
  "$PY/python" - "$directory/$stem.html" "$EXPORT_CSS" <<'PY' || return $?
import hashlib
import re
import sys
from pathlib import Path

html, stylesheet = map(Path, sys.argv[1:])
css = stylesheet.read_text(encoding="utf-8")
document = html.read_text(encoding="utf-8")
if len(re.findall(r"</head\s*>", document, flags=re.I)) != 1:
    raise ValueError(f"exported HTML has no unique head: {html}")
document = re.sub(r"</head\s*>", lambda match: f"<style id=\"project-shared-css\">\n{css}\n</style>\n{match.group()}", document, count=1, flags=re.I)
temporary = html.with_suffix(".partial.html")
temporary.write_text(document, encoding="utf-8")
temporary.replace(html)
print(f"Notebook HTML themed path={html} css={stylesheet} css_sha256={hashlib.sha256(stylesheet.read_bytes()).hexdigest()}", flush=True)
PY
  if [ "$EXPORT_PDF" != "1" ]; then
    return 0
  fi
  mkdir -p "$inputs/assets"
  "$PY/jupyter" nbconvert --to markdown --output "$stem" --output-dir "$inputs" \
    --NbConvertApp.output_files_dir=assets "$notebook" || return $?
  WEASYPRINT="$EXPORT_WEASYPRINT" timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/python" -B - \
    "$EXPORT_CONVERTER" "$inputs/$stem.md" "$directory/$stem.pdf" \
    "$EXPORT_CSS" "$EXPORT_MERMAID_CFG" "$EXPORT_TITLE" <<'PY'
import importlib.util
import sys
from pathlib import Path

converter_path, source, destination, css, mermaid = map(Path, sys.argv[1:6])
spec = importlib.util.spec_from_file_location("shared_pdf_converter", converter_path)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)
temporary = destination.with_suffix(".partial.pdf")
print(f"Notebook PDF start source={source} converter={converter_path} css={css} output={destination}", flush=True)
converter.convert_md(source, temporary, [source.parent], css=css, mermaid_cfg=mermaid, preprocess_mermaid=False, title=sys.argv[6], managed_h2_flow=True)
temporary.replace(destination)
print(f"Notebook PDF complete path={destination} bytes={destination.stat().st_size}", flush=True)
PY
}

LOG="$LOGDIR/dt_${STAGE}_${SLURM_JOB_ID:-local}.log"
T0=$(date +%s)
echo "dt inspector validate stage start $(date -u +%FT%TZ) notebook=$NB log=$LOG"
set -m
run_stage "$NB" "$LOG"
CODE=$?
set +m
RUN_DIR=$(grep -o 'root=[^ ]*' "$LOG" | tail -1 | cut -d= -f2)
GREEN=$(grep -o "\[$STAGE done\] status=[A-Z]* green=[A-Za-z]*" "$LOG" | tail -1 | sed 's/.*green=//')
echo "dt inspector validate script done exit=$CODE green=${GREEN:-unknown} elapsed_s=$(( $(date +%s) - T0 )) run_dir=${RUN_DIR:-none}"
tail -n 3 "$LOG"
if [ "$CODE" -ne 0 ] || [ "${GREEN:-false}" != "True" ]; then
  echo "dt inspector validate stop: exit=$CODE green=${GREEN:-unknown}; see $LOG" >&2
  exit 1
fi

# Green-only export: build and execute the notebook inside the attempt root, where the caches the script
# run just filled make re-execution cheap, so the clone never carries executed payloads.
if [ "$EXPORT_ON_GREEN" = "1" ]; then
  EXPORT_DIR="$WORKSPACE/notebook"
  EXPORT_LOG="$LOGDIR/dt_${STAGE}_export_${SLURM_JOB_ID:-local}.log"
  mkdir -p "$EXPORT_DIR"
  cp "$NB" "$EXPORT_DIR/"
  E0=$(date +%s)
  IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
  rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
  if JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 \
    && MPLBACKEND="$EXPORT_MPLBACKEND" DT_CACHE_REFRESH=false timeout "$EXPORT_TIMEOUT_S" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
         --ExecutePreprocessor.timeout="$EXPORT_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
    && export_proof "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
    echo "dt inspector validate export ok elapsed_s=$(( $(date +%s) - E0 )) ipynb=$IPYNB html=$EXPORT_DIR/${STAGE}.html pdf=$EXPORT_DIR/${STAGE}.pdf log=$EXPORT_LOG"
  else
    echo "dt inspector validate stop: export failed after a green run; see $EXPORT_LOG" >&2
    exit 1
  fi
fi
echo "dt inspector validate finished $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} run_dir=${RUN_DIR:-none}"
