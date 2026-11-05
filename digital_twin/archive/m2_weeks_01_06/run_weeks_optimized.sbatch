#!/bin/bash
#SBATCH -J dt-weeks-optimized
#SBATCH -p batch
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=30:00:00
#SBATCH -o /data/scratch/%u/logs/dt_weeks_optimized_%j.log

# Execute each notebook once, preserving its outputs, then export HTML without repeating GPU work.
set -euo pipefail

PY="${DT_PYTHON_ROOT:-/data/shared/env/miniforge3/envs/jwst-dt/bin}"
TEAM="${DT_TEAM_ROOT:-/data/groups/digital_twin}"
WEEKS="${DT_WEEKS:-01 02 03 04 05 06}"
MODE="${DT_RUN_MODE:-full}"
EXECUTION_STALL_S="${DT_NOTEBOOK_EXECUTION_STALL_S:-14400}"
RESUME_COMPLETED_WEEKS="${DT_RESUME_COMPLETED_WEEKS:-true}"
LOGDIR="${DT_REMEDIATION_LOGDIR:-/data/scratch/$USER/logs}"
LEDGER="${DT_LEDGER:-$TEAM/runs/ledger.csv}"
export MPLBACKEND="${DT_EXPORT_MPLBACKEND:-module://matplotlib_inline.backend_inline}"
export DT_RUNS_ROOT="${DT_RUNS_ROOT:-$TEAM/runs}"
mkdir -p "$LOGDIR" "$(dirname "$LEDGER")"
cd "$TEAM"

[ -s "$LEDGER" ] || echo "week,started_utc,ended_utc,exit_code,elapsed_s,run_dir,green,log" > "$LEDGER"
echo "dt optimized start $(date -u +%FT%TZ) job=${SLURM_JOB_ID:-none} weeks=[$WEEKS] mode=$MODE shards=${SLURM_SHARDS_ON_NODE:-0} cpus=${SLURM_CPUS_ON_NODE:-0} release_workers=${DT_RELEASE_CAPTURE_WORKERS:-3} filmstrip_workers=${DT_FILMSTRIP_CAPTURE_WORKERS:-1}"

for W in $WEEKS; do
  SOURCE="notebooks/week_$W.py"
  NOTEBOOK="notebooks/week_$W.ipynb"
  HTML="notebooks/week_$W.html"
  LOG="$LOGDIR/dt_week${W}_optimized_${SLURM_JOB_ID:-local}.log"
  STARTED=$(date -u +%FT%TZ)
  T0=$(date +%s)
  if [ "$RESUME_COMPLETED_WEEKS" = "true" ]; then
    RESUME_RECORD=$("$PY/python" - "$LEDGER" "week_$W" "${SLURM_JOB_ID:-}" <<'PYEOF'
import csv
import json
import sys
from pathlib import Path

ledger, week, job_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
selected = ""
if ledger.is_file():
    for row in csv.DictReader(ledger.read_text(encoding="utf-8").splitlines()):
        run_dir = Path(row.get("run_dir") or "")
        summary = run_dir / "reports" / "run_summary.json"
        if row.get("week") != week or not str(row.get("log") or "").endswith(f"_{job_id}.log") or row.get("green") != "True" or not summary.is_file():
            continue
        payload = json.loads(summary.read_text(encoding="utf-8"))
        if payload.get("acceptance_green") is True and payload.get("slurm_job_id") == job_id:
            selected = str(run_dir)
print(selected)
PYEOF
)
    if [ -n "$RESUME_RECORD" ]; then
      echo "dt optimized resume week=$W status=SKIPPED reason=certified_green_run job=${SLURM_JOB_ID:-none} run_dir=$RESUME_RECORD"
      continue
    fi
  fi
  rm -f "$NOTEBOOK" "$HTML"
  echo "dt optimized heartbeat $(date -u +%FT%TZ) week=$W source=$SOURCE log=$LOG"
  if ! PATH="/data/shared/project/bin:$PATH" JWST_NB_PYTHON="$PY/python" jwst-nb build "$SOURCE" > "$LOG" 2>&1; then
    ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "week_$W" "$STARTED" "$ENDED" "1" "$ELAPSED" "none" "unknown" "$LOG" >> "$LEDGER"
    echo "dt optimized stop: week $W notebook build failed; see $LOG" >&2
    exit 1
  fi
  if ! timeout "$EXECUTION_STALL_S" "$PY/jupyter" nbconvert --to notebook --execute --inplace \
       --ExecutePreprocessor.timeout="$EXECUTION_STALL_S" --ExecutePreprocessor.kernel_name=jwst-dt \
       "$NOTEBOOK" >> "$LOG" 2>&1; then
    ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "week_$W" "$STARTED" "$ENDED" "1" "$ELAPSED" "none" "unknown" "$LOG" >> "$LEDGER"
    echo "dt optimized stop: week $W execution failed; see $LOG" >&2
    exit 1
  fi

  FINAL_RECORD=$("$PY/python" - "$DT_RUNS_ROOT" "week_$W" "$MODE" "${SLURM_JOB_ID:-}" <<'PYEOF'
import json
import sys
from pathlib import Path

runs_root, week, mode, job_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
candidates = []
for summary in runs_root.glob(f"*_{week}_{mode}/reports/run_summary.json"):
    payload = json.loads(summary.read_text(encoding="utf-8"))
    if payload.get("run_mode") == mode and payload.get("slurm_job_id") == job_id:
        candidates.append((summary.stat().st_mtime_ns, summary.parent.parent, payload.get("acceptance_green")))
if not candidates:
    raise SystemExit(f"no {week} {mode} run summary records Slurm job {job_id}")
_, run_dir, green = max(candidates)
print(f"{run_dir}|{green}")
PYEOF
)
  IFS='|' read -r RUN_DIR GREEN <<< "$FINAL_RECORD"
  if [ ! -d "$RUN_DIR" ] || [ "$GREEN" != "True" ]; then
    ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "week_$W" "$STARTED" "$ENDED" "1" "$ELAPSED" "${RUN_DIR:-none}" "${GREEN:-unknown}" "$LOG" >> "$LEDGER"
    echo "dt optimized stop: week $W produced green=${GREEN:-unknown} run_dir=${RUN_DIR:-none}" >&2
    exit 1
  fi
  if ! "$PY/jupyter" nbconvert --to html "$NOTEBOOK" >> "$LOG" 2>&1; then
    ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "week_$W" "$STARTED" "$ENDED" "1" "$ELAPSED" "$RUN_DIR" "false" "$LOG" >> "$LEDGER"
    echo "dt optimized stop: week $W HTML export failed; see $LOG" >&2
    exit 1
  fi
  ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
  printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "week_$W" "$STARTED" "$ENDED" "0" "$ELAPSED" "$RUN_DIR" "$GREEN" "$LOG" >> "$LEDGER"
  echo "dt optimized done week=$W elapsed_s=$ELAPSED run_dir=$RUN_DIR notebook=$NOTEBOOK html=$HTML"
done
echo "dt optimized finished $(date -u +%FT%TZ) job=${SLURM_JOB_ID:-none} weeks=[$WEEKS]"
