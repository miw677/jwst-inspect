#!/bin/bash
#SBATCH -J dt-labels-zones-v2
#SBATCH -p cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -o /data/scratch2/%u/logs/dt_labels_and_zones_v2_%j.log

# G1-03 labels and zones v2: prepare the input manifest from the published release, then execute the audit notebook
# end to end and export it. Submit from the personal clone's digital_twin package after allocating the attempt:
#   ROOT=$(python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment labels_and_zones_v2 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_labels_and_zones_v2.sbatch
# CPU only: the audit reads USD geometry and existing mask arrays and opens no GPU context. The real-scene rerun of
# 2026-09-23 peaked at 623 MiB resident over a 30 s single-threaded run; 8 GiB and four CPUs hold the kernel, nbconvert
# and the headless browser behind the PDF export. An encounter trajectory adds its parallel record read (one worker per CPU)
# and one clearance row per recorded solver step: the v6 JWST survey's 2.9 million steps measured 23 us and about 0.75 KB
# each on the real box count, so submit that run with --cpus-per-task=16 --mem=32G. The stall window is 25 times that run's longest silent phase (23.9 s,
# the overlay figure). The executed notebook is the run of record (D-sbaral-001).
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
MODE="${DT_RUN_MODE:-full}"
RELEASE="${DT_V2_RELEASE:-/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1}"
COMPONENTS="${DT_V2_COMPONENTS:-$PKG/config/targets/jwst/scene_components.yaml}"
EXCEPTIONS="${DT_V2_EXCEPTIONS:-$PKG/config/targets/jwst/label_exceptions.yaml}"
# the swept clearance check: an encounter's interval records give the body-origin trajectory, the published inspector the swept body,
# and the declared policy clearance the margin; with no encounter the check stays BLOCKED
ENCOUNTER="${DT_V2_ENCOUNTER:-}"
ENCOUNTER_BRANCH="${DT_V2_ENCOUNTER_BRANCH:-}"
INSPECTOR="${DT_V2_INSPECTOR:-/data/shared/assets/digital_twin/inspector_microsat/versions/v3/inspector_microsat_v3.usda}"
INSPECTOR_BODY="${DT_V2_INSPECTOR_BODY:-/World}"
# a run record names the published version it read, never a legacy alias or the current pointer, or the bundle built from it cannot publish
RELEASE="$(readlink -f "$RELEASE")"
INSPECTOR="$(readlink -f "$INSPECTOR")"
CLEARANCE_SOURCE="${DT_V2_CLEARANCE_SOURCE:-$PKG/config/observatory/encounter_jwst.json#parameters.minimum_surface_clearance_m}"
STALL_S="${DT_V2_STALL_WINDOW_S:-600}"
POLL_S="${DT_STALL_POLL_S:-15}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"
STAGE=labels_and_zones_v2
NB="$PKG/notebooks/experiments/semantics_zones_anomalies/${STAGE}.py"

test -f "$ATTEMPT/attempt.json" || { echo "labels v2 refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
export DT_ATTEMPT_ROOT="$ATTEMPT" DT_RUN_MODE="$MODE" DT_PACKAGE_ROOT="$PKG"
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PKG"
LOGDIR="$ATTEMPT/logs"
OUT="$ATTEMPT/outputs"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_${STAGE}_${MODE}"
mkdir -p "$LOGDIR" "$OUT/reports" "$OUT/runs"
scontrol show job "$SLURM_JOB_ID" > "$OUT/reports/allocation_${SLURM_JOB_ID}.txt"
echo "labels v2 start $(date -u +%FT%TZ) job=$SLURM_JOB_ID mode=$MODE attempt=$ATTEMPT run=$RUN_ID release=$RELEASE exceptions=$EXCEPTIONS encounter=${ENCOUNTER:-none} inspector=$INSPECTOR clearance_source=$CLEARANCE_SOURCE stall_s=$STALL_S"

CLEARANCE_ARGS=()
if [ -n "$ENCOUNTER" ]; then
  TRAJECTORY="$ATTEMPT/inputs/encounter_trajectory.csv"
  mkdir -p "$ATTEMPT/inputs"
  "$PY/python" tools/encounter_trajectory_target_frame.py --encounter "$ENCOUNTER" ${ENCOUNTER_BRANCH:+--branch "$ENCOUNTER_BRANCH"} --release-scene "$(ls "$RELEASE"/jwst_inspect_scene*.usda | head -1)" \
    --inspector-scene "$INSPECTOR" --inspector-body-prim "$INSPECTOR_BODY" --out-csv "$TRAJECTORY" --out-manifest "${TRAJECTORY%.csv}.manifest.json" --workers "${SLURM_CPUS_PER_TASK:-4}" \
    > "$LOGDIR/${STAGE}_trajectory_${SLURM_JOB_ID}.log" 2>&1 || { tail -n 20 "$LOGDIR/${STAGE}_trajectory_${SLURM_JOB_ID}.log"; echo "labels v2 FAILED job=$SLURM_JOB_ID encounter trajectory" >&2; exit 1; }
  tail -n 5 "$LOGDIR/${STAGE}_trajectory_${SLURM_JOB_ID}.log"
  CLEARANCE_ARGS=(--inspector-scene "$INSPECTOR" --inspector-body-prim "$INSPECTOR_BODY" --trajectory "$TRAJECTORY" --clearance-source "$CLEARANCE_SOURCE")
fi
"$PY/python" tools/prepare_labels_and_zones_v2.py --attempt "$ATTEMPT" --release "$RELEASE" --components "$COMPONENTS" --exceptions "$EXCEPTIONS" "${CLEARANCE_ARGS[@]}" \
  > "$LOGDIR/${STAGE}_prepare_${SLURM_JOB_ID}.log" 2>&1 || { tail -n 20 "$LOGDIR/${STAGE}_prepare_${SLURM_JOB_ID}.log"; echo "labels v2 FAILED job=$SLURM_JOB_ID input preparation" >&2; exit 1; }
tail -n 3 "$LOGDIR/${STAGE}_prepare_${SLURM_JOB_ID}.log"
export DT_V2_INPUTS="$ATTEMPT/inputs/inputs.json" DT_V2_OUTPUT="$OUT/runs/$RUN_ID" DT_V2_SOURCE="$NB"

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
        echo "labels v2 stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        return 124
      fi
    fi
    echo "labels v2 heartbeat $(date -u +%FT%TZ) log=$command_log bytes=$last_size stalled_s=$stalled_s"
  done
  rm -f "$marker"
  wait "$pid"
}

EXPORT_DIR="$ATTEMPT/exports/$STAGE"
EXPORT_LOG="$LOGDIR/${STAGE}_export_${SLURM_JOB_ID}.log"
mkdir -p "$EXPORT_DIR"
cp "$NB" "$EXPORT_DIR/"
IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1 || { tail -n 20 "$EXPORT_LOG"; echo "labels v2 FAILED job=$SLURM_JOB_ID notebook build" >&2; exit 1; }
set -m
run_watched "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log" env MPLBACKEND="$EXPORT_MPLBACKEND" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
EXEC_CODE=$?
set +m
tail -n 8 "$LOGDIR/${STAGE}_execute_${SLURM_JOB_ID}.log"
if [ "$EXEC_CODE" -ne 0 ]; then
  echo "labels v2 FAILED job=$SLURM_JOB_ID notebook execution exit=$EXEC_CODE; the evidence so far is under $DT_V2_OUTPUT" >&2
  exit 1
fi
if "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
  && timeout "$EXPORT_PDF_TIMEOUT_S" "$PY/jupyter" nbconvert --to webpdf "$IPYNB" >> "$EXPORT_LOG" 2>&1; then
  echo "labels v2 export ok ipynb=$IPYNB html=${IPYNB%.ipynb}.html pdf=${IPYNB%.ipynb}.pdf"
else
  tail -n 20 "$EXPORT_LOG"
  echo "labels v2 FAILED job=$SLURM_JOB_ID export incomplete; see $EXPORT_LOG" >&2
  exit 1
fi
# an executed notebook is not a passed run: the acceptance record decides, and blocked gates stay listed as open items
ACCEPTANCE="$DT_V2_OUTPUT/reports/acceptance.json"
GREEN="$("$PY/python" -c 'import json,sys; a=json.load(open(sys.argv[1])); print(a["green"], a["verdict"], "blocked=" + ",".join(a["blocked"]))' "$ACCEPTANCE" 2>/dev/null || echo missing)"
if [ "${GREEN%% *}" = "True" ]; then
  echo "labels v2 PASSED job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$DT_V2_OUTPUT/reports"
else
  echo "labels v2 NOT GREEN job=$SLURM_JOB_ID $(date -u +%FT%TZ) acceptance=$GREEN reports=$DT_V2_OUTPUT/reports" >&2
  exit 1
fi
