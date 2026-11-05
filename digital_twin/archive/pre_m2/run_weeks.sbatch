#!/bin/bash
#SBATCH -J dt-weeks
#SBATCH -p batch
#SBATCH --gres=shard:user:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=30:00:00
#SBATCH -o /data/scratch/%u/logs/dt_weeks_%j.log

# Operator submit path for the whole chain: weeks 1 to 6 in order inside one allocation, one log per week, one
# ledger row per week, stopping on the first week that does not finish green. Nothing here is fire-and-forget:
# the ledger and the per-week logs are the watch surface, and the run summary path is echoed after each week.
# The GPU requirement is the max of every *_REQUIRED_MIB knob the selected weeks declare, so the shard check
# follows the configs rather than a number typed here. A full-mode chain refuses to start without a physical
# GPU in the allocation, and HTML exports regenerate only after a week finishes green.
#   sbatch run_weeks.sbatch                 # weeks 01..06
#   DT_WEEKS="03 04" sbatch run_weeks.sbatch
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
TEAM="${DT_TEAM_ROOT:-/data/groups/digital_twin}"
WEEK_TIMEOUT_S="${DT_WEEK_TIMEOUT_S:-14400}"
EXPORT_TIMEOUT_S="${DT_EXPORT_TIMEOUT_S:-14400}"
WEEKS="${DT_WEEKS:-01 02 03 04 05 06}"
MODE="${DT_RUN_MODE:-full}"
EXPORT_ON_GREEN="${DT_EXPORT_ON_GREEN:-1}"
LOGDIR="/data/scratch/$USER/logs"
LEDGER="${DT_LEDGER:-$TEAM/runs/ledger.csv}"

export MPLBACKEND="${MPLBACKEND:-Agg}"
export DT_RUNS_ROOT="${DT_RUNS_ROOT:-$TEAM/runs}"
mkdir -p "$LOGDIR" "$(dirname "$LEDGER")"
cd "$TEAM"

# The chain must fit the largest stage of any selected week: take the max over every *_REQUIRED_MIB knob those
# weeks declare, honouring DT_<NAME> environment overrides, with DT_REQUIRED_MIB as a final manual override.
REQ_LINE=$("$PY/python" - "$WEEKS" <<'PYEOF'
import os, sys, yaml
best, source = 0, "none"
for week in sys.argv[1].split():
    path = f"config/week_{week}.yaml"
    if not os.path.exists(path):
        continue
    knobs = (yaml.safe_load(open(path)) or {}).get("knobs", {})
    for name, entry in knobs.items():
        if not name.endswith("REQUIRED_MIB"):
            continue
        value = entry.get("value") if isinstance(entry, dict) else entry
        value = int(os.environ.get(f"DT_{name}", value))
        if value > best:
            best, source = value, f"{path}:{name}"
override = os.environ.get("DT_REQUIRED_MIB")
if override and int(override) > best:
    best, source = int(override), "env:DT_REQUIRED_MIB"
print(f"{best} {source}")
PYEOF
)
REQUIRED_MIB="${REQ_LINE%% *}"
REQ_SOURCE="${REQ_LINE#* }"
echo "dt weeks requirement required_mib=$REQUIRED_MIB source=$REQ_SOURCE weeks [$WEEKS]"

# The directive above is a slice count and a slice is a site knob, so what it buys is checked rather than assumed.
SHARD_ENV="${DT_SHARD_ENV:-/data/shared/project/gpu-shard.env}"
if [ -r "$SHARD_ENV" ]; then
  SLICE_MIB=$(sed -n 's/^GPU_SHARD_BUDGET_MIB=//p' "$SHARD_ENV")
  WANT=$(( (REQUIRED_MIB + SLICE_MIB - 1) / SLICE_MIB ))
  HAVE="${SLURM_SHARDS_ON_NODE:-0}"
  if [ "$HAVE" -lt "$WANT" ]; then
    echo "this job holds ${HAVE} slice(s) of ${SLICE_MIB} MiB and the chain needs ${WANT} for ${REQUIRED_MIB} MiB (${REQ_SOURCE}); resubmit with --gres=shard:user:${WANT} rather than running the stages smaller" >&2
    exit 2
  fi
fi

# A full chain without a physical GPU in the allocation produces BLOCKED render stages and no telescope
# imagery; that is a submission error, not a result, so it is refused before any week starts.
if [ "$MODE" != "test" ]; then
  if ! "$PY/python" - <<'PYEOF'
import sys
sys.path.insert(0, "src")
from dtlib import allocation
alloc = allocation.detect()
ok = alloc.in_allocation and alloc.shards > 0 and len(alloc.device_uuids) > 0
print(f"dt weeks gpu check job={alloc.job_id or 'absent'} shards={alloc.shards} budget_mib={alloc.budget_mib} devices={len(alloc.device_uuids)} ok={ok}", flush=True)
sys.exit(0 if ok else 3)
PYEOF
  then
    echo "dt weeks refused: a full chain needs a physical GPU in the allocation; submit under a GPU profile or set DT_RUN_MODE=test for a structural pass" >&2
    exit 2
  fi
fi

[ -s "$LEDGER" ] || echo "week,started_utc,ended_utc,exit_code,elapsed_s,run_dir,green,log" > "$LEDGER"
echo "dt weeks start $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} mode $MODE weeks [$WEEKS] slices ${SLURM_SHARDS_ON_NODE:-0} timeout_s $WEEK_TIMEOUT_S ledger $LEDGER"

# Exports describe exactly one chain: remove the selected weeks' build artifacts up front so a chain that
# stops early leaves no stale export pretending to be current.
if [ "$EXPORT_ON_GREEN" = "1" ]; then
  for W in $WEEKS; do
    for STALE in "notebooks/week_$W.ipynb" "notebooks/week_$W.html"; do
      [ -f "$STALE" ] && rm -f "$STALE" && echo "dt weeks export removed stale $STALE"
    done
  done
fi

for W in $WEEKS; do
  LOG="$LOGDIR/dt_week${W}_${SLURM_JOB_ID:-local}.log"
  STARTED=$(date -u +%FT%TZ); T0=$(date +%s)
  echo "dt weeks heartbeat $(date -u +%FT%TZ) week=$W log=$LOG"
  timeout "$WEEK_TIMEOUT_S" "$PY/python" "notebooks/week_$W.py" > "$LOG" 2>&1
  CODE=$?
  ENDED=$(date -u +%FT%TZ); ELAPSED=$(( $(date +%s) - T0 ))
  RUN_DIR=$(grep -o 'root=[^ ]*' "$LOG" | tail -1 | cut -d= -f2)
  GREEN=$(grep -o "\[week_$W done\] status=[A-Z]* green=[A-Za-z]*" "$LOG" | tail -1 | sed 's/.*green=//')
  printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "week_$W" "$STARTED" "$ENDED" "$CODE" "$ELAPSED" "${RUN_DIR:-none}" "${GREEN:-unknown}" "$LOG" >> "$LEDGER"
  echo "dt weeks done week=$W exit=$CODE green=${GREEN:-unknown} elapsed_s=$ELAPSED run_dir=${RUN_DIR:-none}"
  tail -n 3 "$LOG"
  if [ "$CODE" -ne 0 ] || [ "${GREEN:-false}" != "True" ]; then
    echo "dt weeks stop: week $W exit=$CODE green=${GREEN:-unknown}; the chain does not continue past a week that is not green" >&2
    exit 1
  fi
  # Green-only export: rebuild the notebook from its source and execute it in this same allocation, where the
  # caches the script run just filled make the re-execution cheap and every render stage reports its evidence.
  if [ "$EXPORT_ON_GREEN" = "1" ]; then
    EXPORT_LOG="$LOGDIR/dt_week${W}_export_${SLURM_JOB_ID:-local}.log"
    E0=$(date +%s)
    if PATH="/data/shared/project/bin:$PATH" JWST_NB_PYTHON="$PY/python" jwst-nb build "notebooks/week_$W.py" > "$EXPORT_LOG" 2>&1 \
      && timeout "$EXPORT_TIMEOUT_S" "$PY/jupyter" nbconvert --to notebook --execute --inplace \
           --ExecutePreprocessor.timeout="$EXPORT_TIMEOUT_S" --ExecutePreprocessor.kernel_name=jwst-dt \
           "notebooks/week_$W.ipynb" >> "$EXPORT_LOG" 2>&1 \
      && "$PY/jupyter" nbconvert --to html "notebooks/week_$W.ipynb" >> "$EXPORT_LOG" 2>&1; then
      echo "dt weeks export week=$W ok elapsed_s=$(( $(date +%s) - E0 )) html=notebooks/week_$W.html log=$EXPORT_LOG"
    else
      echo "dt weeks stop: week $W export failed after a green run; see $EXPORT_LOG" >&2
      exit 1
    fi
  fi
done
echo "dt weeks finished $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} weeks [$WEEKS]"
