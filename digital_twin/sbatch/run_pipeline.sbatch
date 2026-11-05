#!/bin/bash
#SBATCH -J dt-pipeline
#SBATCH -p batch
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=30:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_pipeline_%j.log

# Operator submit path for one target build: the ordered stage chain from config/common/pipeline_stages.yaml
# inside one allocation, one log and one ledger row per stage, stopping on the first stage that is not green.
# Submit from the personal clone's digital_twin package after allocating the attempt:
#   ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment target_build_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_pipeline.sbatch
#   DT_ATTEMPT_ROOT="$ROOT" DT_TARGET=roman sbatch sbatch/run_pipeline.sbatch
# The gres directive requests slices of the shared team card (one slice is GPU_SHARD_BUDGET_MIB in the site
# shard env); resize at submit with `sbatch --gres=shard:user:N`. The scheduler binds the device for a shard
# grant, so no CUDA pin is needed.
# The release gate runs one render owner unless DT_RELEASE_RENDER_WORKERS says otherwise, whatever the grant; a run
# whose plan declares more owners passes DT_RELEASE_RENDER_WORKERS and DT_RELEASE_RENDER_REQUIRED_MIB to match it
# (job 7234 declared four and ran one, D-apmc5-098).
# A stage is killed only when its log stops growing for the stall window, never for elapsed time alone;
# the 30 h directive above is the scheduler's own partition requirement, sized from the measured M2 chain
# (3,633 s clean per-stage sum, runs/ledger.csv in the M2 execution record) with wide headroom.
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
TARGET="${DT_TARGET:-jwst}"
MODE="${DT_RUN_MODE:-full}"
STALL_S="${DT_STAGE_STALL_S:-1800}"
POLL_S="${DT_STALL_POLL_S:-60}"
EXPORT_ON_GREEN="${DT_EXPORT_ON_GREEN:-1}"
# 1 runs each stage once, as its executed notebook, and takes green from that run's own summary; a stage whose
# renders are uncached by design (the release gate's arms) would otherwise render everything twice
EXPORT_ONLY="${DT_EXPORT_ONLY:-0}"
[ "$EXPORT_ONLY" = "1" ] && EXPORT_ON_GREEN=1
# -1 disables nbclient's per-cell deadline: the stall window below bounds the notebook execution, as it bounds a stage
EXPORT_CELL_TIMEOUT_S="${DT_EXPORT_CELL_TIMEOUT_S:--1}"
EXPORT_MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
EXPORT_PDF="${DT_EXPORT_PDF:-1}"
EXPORT_PDF_TIMEOUT_S="${DT_EXPORT_PDF_TIMEOUT_S:-1800}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/data/shared/env/playwright-browsers}"

if [ -z "${DT_ATTEMPT_ROOT:-}" ] || [ ! -f "${DT_ATTEMPT_ROOT}/attempt.json" ]; then
  echo "dt pipeline refused: DT_ATTEMPT_ROOT must name an allocated attempt root (tools/allocate_attempt.py)" >&2
  exit 2
fi
export DT_ATTEMPT_ROOT DT_TARGET="$TARGET" DT_RUN_MODE="$MODE"
# The submitted checkout's harness must win over the published root's editable install, on the host and inside
# the container (PYTHONPATH is a container passthrough); the clone's filesystem is added to the container mounts.
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
WORKSPACE="$DT_ATTEMPT_ROOT/outputs"
LOGDIR="$DT_ATTEMPT_ROOT/logs"
LEDGER="${DT_LEDGER:-$WORKSPACE/runs/ledger.csv}"
export DT_RUNS_ROOT="${DT_RUNS_ROOT:-$WORKSPACE/runs}"
mkdir -p "$LOGDIR" "$(dirname "$LEDGER")"
cd "$PKG"

# The stage list follows the declared DAG; DT_STAGES narrows it for a resume without reordering it.
STAGES="${DT_STAGES:-$("$PY/python" -c "import yaml; print(' '.join(s['experiment'] for s in yaml.safe_load(open('config/common/pipeline_stages.yaml'))['stages']))")}"

# The chain must fit the largest stage: the max over every *_REQUIRED_MIB knob in the layers the selected
# stages resolve, times the owners its paired *_WORKERS knob runs (the *_WORKERS_TEST knob in test mode, one when
# unpaired), honouring DT_<NAME> overrides, with DT_REQUIRED_MIB as a final manual override.
REQ_LINE=$("$PY/python" - "$TARGET" "$STAGES" "$MODE" <<'PYEOF'
import os, sys, yaml
target, stages, mode = sys.argv[1], sys.argv[2].split(), sys.argv[3]
best, source = 0, "none"
layers = ["config/common/pipeline.yaml", f"config/targets/{target}/target.yaml"] + [f"config/experiments/{stage}.yaml" for stage in stages]


def resolve(knobs, name):
    entry = knobs.get(name)
    value = entry.get("value") if isinstance(entry, dict) else entry
    return os.environ.get(f"DT_{name}", value)


for path in layers:
    if not os.path.exists(path):
        continue
    knobs = (yaml.safe_load(open(path)) or {}).get("knobs", {})
    for name in knobs:
        if not name.endswith("REQUIRED_MIB"):
            continue
        per_owner = int(resolve(knobs, name))
        prefix = name.removesuffix("REQUIRED_MIB")
        paired = next((k for k in ([f"{prefix}WORKERS_TEST"] if mode == "test" else []) + [f"{prefix}WORKERS"] if k in knobs or f"DT_{k}" in os.environ), None)
        owners = int(resolve(knobs, paired)) if paired else 1
        value = per_owner * owners
        if value > best:
            best, source = value, f"{path}:{name}" + (f" x {paired}={owners}" if paired else "")
override = os.environ.get("DT_REQUIRED_MIB")
if override and int(override) > best:
    best, source = int(override), "env:DT_REQUIRED_MIB"
print(f"{best} {source}")
PYEOF
)
REQUIRED_MIB="${REQ_LINE%% *}"
REQ_SOURCE="${REQ_LINE#* }"
echo "dt pipeline requirement required_mib=$REQUIRED_MIB source=$REQ_SOURCE target=$TARGET stages [$STAGES]"

# A slice is a site knob; what the directive bought is checked rather than assumed. The allocation reader
# reports the deficit with the resubmit size.
if ! REQUIRED_MIB="$REQUIRED_MIB" REQ_SOURCE="$REQ_SOURCE" "$PY/python" - <<'PYEOF'
import os, sys
sys.path.insert(0, "src")
from dtlib import allocation
required = int(os.environ["REQUIRED_MIB"])
alloc = allocation.detect()
print(f"dt pipeline budget check source={alloc.source} slices={alloc.shards} slice_mib={alloc.slice_mib} budget_mib={alloc.budget_mib} required_mib={required} ({os.environ['REQ_SOURCE']})", flush=True)
if alloc.budget_mib >= required:
    sys.exit(0)
want = -(-required // alloc.slice_mib) if alloc.slice_mib > 0 else 0
print(f"this job holds {alloc.shards} slice(s) of {alloc.slice_mib} MiB and the chain needs {want} for {required} MiB; resubmit with --gres=shard:user:{want} rather than running the stages smaller", file=sys.stderr)
sys.exit(2)
PYEOF
then
  exit 2
fi

# A full chain without a physical GPU produces BLOCKED render stages and no telescope imagery; refuse up front.
if [ "$MODE" != "test" ]; then
  if ! "$PY/python" - <<'PYEOF'
import sys
sys.path.insert(0, "src")
from dtlib import allocation
alloc = allocation.detect()
ok = alloc.in_allocation and alloc.shards > 0 and len(alloc.device_uuids) > 0
print(f"dt pipeline gpu check job={alloc.job_id or 'absent'} shards={alloc.shards} budget_mib={alloc.budget_mib} devices={len(alloc.device_uuids)} ok={ok}", flush=True)
sys.exit(0 if ok else 3)
PYEOF
  then
    echo "dt pipeline refused: a full chain needs a physical GPU in the allocation; submit under a GPU profile or set DT_RUN_MODE=test for a structural pass" >&2
    exit 2
  fi
fi

# The sizing record names every parameter that shapes the chain with its source before any stage runs, and the
# device is sampled once the chain is past setup; the verdict is written on every exit so a stopped chain still
# leaves its measurement. The expected elapsed comes from the last green chain's ledger for this target.
SIZING_DIR="$WORKSPACE/reports"
mkdir -p "$SIZING_DIR"
# the last green JWST chain (959e27, jobs 6626 to 6678, release gate re-run by job 7234), its own ledger inside the sealed record
PRIOR_LEDGER="${DT_PRIOR_LEDGER:-/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260924T031004Z__apmc5__959e27/attempt/outputs/runs/ledger.csv}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-300}"
PROBE_DELAY_S="${DT_PIPELINE_PROBE_DELAY_S:-600}"
PROBE_PID=""
if [ "$MODE" != "test" ]; then
  GPU_UUID="$("$PY/python" -c 'import sys; sys.path.insert(0, "src"); from dtlib import allocation; a = allocation.detect(); print(a.device_uuids[0] if a.device_uuids else "")')"
  eval "$(jwst-gpu-budget --export)" || true
  ENTRY_SHA="$(for S in $STAGES; do "$PY/python" -c "import yaml; m={s['experiment']: s['notebook'] for s in yaml.safe_load(open('config/common/pipeline_stages.yaml'))['stages']}; print(m['$S'])"; done | xargs cat src/dtlib/*.py | sha256sum | cut -d' ' -f1)"
  PRIOR_S="$(awk -F, -v stages=" $STAGES " 'NR>1 && $7=="True" && index(stages, " "$1" ") {s[$1]=$5} END {t=0; for (k in s) t+=s[k]; print t}' "$PRIOR_LEDGER" 2>/dev/null || echo 0)"
  # the sizing record names the grant this job holds, read from its own allocation
  GRES_LABEL="$(scontrol show job "$SLURM_JOB_ID" | grep -o -E 'TresPerNode=gres/(shard|gpu):[a-z0-9]+' | head -1 | cut -d/ -f2)"
  jwst-gpu-preflight record --workload render --out "$SIZING_DIR/sizing_${SLURM_JOB_ID}.json" --uuid "$GPU_UUID" --gres "${GRES_LABEL:?the job holds no shard or gpu grant to name in its sizing record}" \
    --identity "source_sha256=$ENTRY_SHA" --identity "target=$TARGET" --identity "stages=$(echo $STAGES | tr ' ' ',')" --identity "run_mode=$MODE" \
    --set "required_mib=$REQUIRED_MIB:derived:the largest REQUIRED_MIB knob over the selected stages ($REQ_SOURCE)" \
    --set "shards=${SLURM_SHARDS_ON_NODE:-${JWST_GPU_SHARDS:-0}}:protocol:slices granted to this job" \
    --set "memory_budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-0}:derived:jwst-gpu-budget inside this allocation" \
    --set "workers=stage_knobs:protocol:each stage reads its own capture worker knob and admits it against the granted budget before rendering" \
    --set "expected_elapsed_s=$PRIOR_S:prior_probe:$PRIOR_LEDGER:sum of the last green elapsed of each selected stage" \
    --set "frames_per_process=${DT_SIZING_FRAMES:-}:protocol:${DT_SIZING_SOURCE:-unset}" \
    --set "resolution=${DT_SIZING_RESOLUTION:-}:protocol:${DT_SIZING_SOURCE:-unset}" \
    --set "spp=${DT_SIZING_SPP:-}:protocol:${DT_SIZING_SOURCE:-unset}" \
    || { echo "dt pipeline refused: the sizing record was refused; set DT_SIZING_FRAMES, DT_SIZING_RESOLUTION, DT_SIZING_SPP and DT_SIZING_SOURCE to the heaviest capture of the selected stages" >&2; exit 2; }
  ( sleep "$PROBE_DELAY_S"; jwst-gpu-preflight probe --seconds "$PROBE_S" --uuid "$GPU_UUID" --out "$SIZING_DIR/probe_${SLURM_JOB_ID}.json" > "$LOGDIR/probe_${SLURM_JOB_ID}.log" 2>&1 ) &
  PROBE_PID=$!
  finish_probe() {
    [ -n "$PROBE_PID" ] && kill "$PROBE_PID" 2>/dev/null
    wait "$PROBE_PID" 2>/dev/null
    [ -s "$SIZING_DIR/probe_${SLURM_JOB_ID}.json" ] && jwst-gpu-preflight verdict --record "$SIZING_DIR/sizing_${SLURM_JOB_ID}.json" --probe "$SIZING_DIR/probe_${SLURM_JOB_ID}.json" > "$SIZING_DIR/verdict_${SLURM_JOB_ID}.txt" 2>&1
    [ -s "$SIZING_DIR/verdict_${SLURM_JOB_ID}.txt" ] && cat "$SIZING_DIR/verdict_${SLURM_JOB_ID}.txt"
  }
  trap finish_probe EXIT
  echo "dt pipeline sizing record=$SIZING_DIR/sizing_${SLURM_JOB_ID}.json gpu=$GPU_UUID expected_elapsed_s=$PRIOR_S probe_delay_s=$PROBE_DELAY_S probe_s=$PROBE_S"
fi

[ -s "$LEDGER" ] || echo "stage,started_utc,ended_utc,exit_code,elapsed_s,run_dir,green,log" > "$LEDGER"
echo "dt pipeline start $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} target $TARGET mode $MODE stages [$STAGES] slices ${SLURM_SHARDS_ON_NODE:-0} stall_s $STALL_S ledger $LEDGER attempt $DT_ATTEMPT_ROOT"

# Run one command under a stall window: it dies only after its log stops growing and nothing under the attempt's
# outputs is written for STALL_S, so an executing notebook that prints only to its own cells stays alive while it
# works; the liveness evidence (log bytes, mtime age, newest output, process state) is printed before any termination.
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
        echo "dt pipeline stall verdict pid=$pid state=$state log_bytes=$size log_age_s=$age outputs_written=none stalled_s=$stalled_s window_s=$STALL_S: no new output, terminating process group"
        kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
        rm -f "$stamp"
        return 124
      fi
    fi
    echo "dt pipeline heartbeat $(date -u +%FT%TZ) log=$log bytes=$last_size outputs_written=${wrote:+yes} stalled_s=$stalled_s"
  done
  rm -f "$stamp"
  wait "$pid"
}

run_stage() {
  : > "$2"
  watch_run "$2" "$PY/python" "$1"
}

for STAGE in $STAGES; do
  NB=$("$PY/python" -c "import yaml; m={s['experiment']: s['notebook'] for s in yaml.safe_load(open('config/common/pipeline_stages.yaml'))['stages']}; print(m['$STAGE'])")
  LOG="$LOGDIR/dt_${STAGE}_${SLURM_JOB_ID:-local}.log"
  STARTED=$(date -u +%FT%TZ); T0=$(date +%s)
  echo "dt pipeline stage start $(date -u +%FT%TZ) stage=$STAGE notebook=$NB log=$LOG export_only=$EXPORT_ONLY"
  if [ "$EXPORT_ONLY" = "1" ]; then
    # the executed notebook below is the only execution; its run summary decides green
    CODE=0; RUN_DIR=""; GREEN="True"
  else
    set -m
    run_stage "$NB" "$LOG"
    CODE=$?
    set +m
    RUN_DIR=$(grep -o 'root=[^ ]*' "$LOG" | tail -1 | cut -d= -f2)
    GREEN=$(grep -o "\[$STAGE done\] status=[A-Z]* green=[A-Za-z]*" "$LOG" | tail -1 | sed 's/.*green=//')
    echo "dt pipeline stage script done stage=$STAGE exit=$CODE green=${GREEN:-unknown} elapsed_s=$(( $(date +%s) - T0 )) run_dir=${RUN_DIR:-none}"
    tail -n 3 "$LOG"
  fi
  if [ "$CODE" -ne 0 ] || [ "${GREEN:-false}" != "True" ]; then
    ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$STAGE" "$STARTED" "$ENDED" "$CODE" "$ELAPSED" "${RUN_DIR:-none}" "${GREEN:-unknown}" "$LOG" >> "$LEDGER"
    echo "dt pipeline stop: stage $STAGE exit=$CODE green=${GREEN:-unknown}; the chain does not continue past a stage that is not green" >&2
    exit 1
  fi
  FINAL_RUN_DIR="$RUN_DIR"; FINAL_GREEN="$GREEN"; FINAL_LOG="$LOG"
  # Green-only export per the executed-notebook proof rule: rebuild the notebook from source inside the
  # attempt's exports tree and execute it end to end in this allocation, where the caches the script run
  # just filled make the re-execution cheap. The executed .ipynb is the run of record and is retained with
  # the HTML and PDF derived from it; nothing is exported from the .py.
  if [ "$EXPORT_ON_GREEN" = "1" ]; then
    EXPORT_LOG="$LOGDIR/dt_${STAGE}_export_${SLURM_JOB_ID:-local}.log"
    E0=$(date +%s)
    EXPORT_DIR="$DT_ATTEMPT_ROOT/exports/$STAGE"
    mkdir -p "$EXPORT_DIR"
    cp "$NB" "$EXPORT_DIR/"
    IPYNB="$EXPORT_DIR/${STAGE}.ipynb"
    rm -f "$IPYNB" "$EXPORT_DIR/${STAGE}.html" "$EXPORT_DIR/${STAGE}.pdf"
    PDF_STEP=true
    if [ "$EXPORT_PDF" = "1" ]; then
      PDF_STEP="timeout $EXPORT_PDF_TIMEOUT_S $PY/jupyter nbconvert --to webpdf $IPYNB"
    fi
    EXEC_CODE=1
    if JWST_NB_PYTHON="$PY/python" jwst-nb build "$EXPORT_DIR/${STAGE}.py" > "$EXPORT_LOG" 2>&1; then
      set -m
      watch_run "$EXPORT_LOG" env MPLBACKEND="$EXPORT_MPLBACKEND" DT_CACHE_REFRESH="${DT_EXPORT_CACHE_REFRESH:-false}" "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.extra_arguments=--IPKernelApp.capture_fd_output="${DT_KERNEL_CAPTURE_FD_OUTPUT:-False}" \
        --ExecutePreprocessor.timeout="$EXPORT_CELL_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt "$IPYNB"
      EXEC_CODE=$?
      set +m
      echo "dt pipeline export execute stage=$STAGE exit=$EXEC_CODE elapsed_s=$(( $(date +%s) - E0 ))"
    fi
    if [ "$EXEC_CODE" -eq 0 ] \
      && "$PY/jupyter" nbconvert --to html "$IPYNB" >> "$EXPORT_LOG" 2>&1 \
      && $PDF_STEP >> "$EXPORT_LOG" 2>&1; then
      FINAL_RECORD=$("$PY/python" - "$DT_RUNS_ROOT" "$STAGE" "$MODE" "${SLURM_JOB_ID:-}" <<'PYEOF'
import json
import sys
from pathlib import Path

runs_root, stage, mode, job_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
candidates = []
for summary in runs_root.glob(f"*_{stage}_{mode}/reports/run_summary.json"):
    payload = json.loads(summary.read_text(encoding="utf-8"))
    if payload.get("run_mode") == mode and payload.get("slurm_job_id") == job_id:
        candidates.append((summary.stat().st_mtime_ns, summary.parent.parent, payload.get("acceptance_green")))
if not candidates:
    raise SystemExit(f"no {stage} {mode} run summary records Slurm job {job_id}")
_, run_dir, green = max(candidates)
print(f"{run_dir}|{green}")
PYEOF
)
      IFS='|' read -r FINAL_RUN_DIR FINAL_GREEN <<< "$FINAL_RECORD"
      FINAL_LOG="$EXPORT_LOG"
      if [ ! -d "${FINAL_RUN_DIR:-}" ] || [ "${FINAL_GREEN:-false}" != "True" ]; then
        ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
        printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$STAGE" "$STARTED" "$ENDED" "1" "$ELAPSED" "${FINAL_RUN_DIR:-none}" "${FINAL_GREEN:-unknown}" "$EXPORT_LOG" >> "$LEDGER"
        echo "dt pipeline stop: stage $STAGE export returned without a green final run; see $EXPORT_LOG" >&2
        exit 1
      fi
      echo "dt pipeline export stage=$STAGE ok elapsed_s=$(( $(date +%s) - E0 )) ipynb=$IPYNB html=$EXPORT_DIR/${STAGE}.html pdf=$EXPORT_DIR/${STAGE}.pdf log=$EXPORT_LOG run_dir=$FINAL_RUN_DIR"
    else
      ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
      printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$STAGE" "$STARTED" "$ENDED" "1" "$ELAPSED" "${RUN_DIR:-none}" "false" "$EXPORT_LOG" >> "$LEDGER"
      echo "dt pipeline stop: stage $STAGE export failed after a green run; see $EXPORT_LOG" >&2
      exit 1
    fi
  fi
  ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
  printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$STAGE" "$STARTED" "$ENDED" "0" "$ELAPSED" "${FINAL_RUN_DIR:-none}" "${FINAL_GREEN:-unknown}" "$FINAL_LOG" >> "$LEDGER"
  echo "dt pipeline stage done stage=$STAGE exit=0 green=${FINAL_GREEN:-unknown} elapsed_s=$ELAPSED run_dir=${FINAL_RUN_DIR:-none}"
done
echo "dt pipeline finished $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} target $TARGET stages [$STAGES]"
