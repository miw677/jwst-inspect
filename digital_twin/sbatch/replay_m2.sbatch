#!/bin/bash
#SBATCH -J dt-m2-replay
#SBATCH -p batch
#SBATCH --gres=shard:user:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=30:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_m2_replay_%j.log

# Run the exact historical source against private output and publication roots.
set -euo pipefail

REPLAY_ROOT="${DT_M2_REPLAY_ROOT:?set DT_M2_REPLAY_ROOT to a prepared, unused replay root}"
PYTHON_ROOT="${DT_PYTHON_ROOT:-/data/shared/env/miniforge3/envs/jwst-dt/bin}"
PREPARER="${DT_M2_REPLAY_PREPARER:-${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/tools/closure/prepare_m2_replay.py}"
ENV_FILE="$REPLAY_ROOT/replay.env"
WORKSPACE="$REPLAY_ROOT/workspace"
AFTER="$REPLAY_ROOT/protected_after.csv"
STATUS="$REPLAY_ROOT/replay_status.json"

test -f "$ENV_FILE"
test -d "$WORKSPACE"
test -f "$REPLAY_ROOT/protected_before.csv"
test ! -e "$STATUS"

# shellcheck disable=SC1090
source "$ENV_FILE"
export DT_M2_REPLAY_ROOT="$REPLAY_ROOT"
mkdir -p "$REPLAY_ROOT/evidence" "$REPLAY_ROOT/logs"

# Completion is asserted only by the marker set after the last computation step, never by a zero exit alone.
COMPLETE_MARKER=0
SIGNAL_SEEN=""
on_signal() {
  SIGNAL_SEEN="$1"
  exit 143
}
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT
trap 'on_signal HUP' HUP

finalize() {
  local code=$?
  if [ "$COMPLETE_MARKER" != "1" ] && [ "$code" -eq 0 ]; then
    code=91
  fi
  "$PYTHON_ROOT/python" "$PREPARER" snapshot-protected --out "$AFTER"
  local protected=true
  if ! "$PYTHON_ROOT/python" "$PREPARER" compare --before "$REPLAY_ROOT/protected_before.csv" --after "$AFTER"; then
    protected=false
    code=90
  fi
  "$PYTHON_ROOT/python" - "$STATUS" "$code" "$protected" "$COMPLETE_MARKER" "$SIGNAL_SEEN" <<'PY'
import json
import os
import sys
from pathlib import Path

out, code, protected = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "true"
complete, signal_seen = sys.argv[4] == "1", sys.argv[5]
payload = {
    "schema": "digital-twin-m2-replay-status-v2",
    "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    "exit_code": code,
    "protected_unchanged": protected,
    "computation_complete_marker": complete,
    "signal_seen": signal_seen,
    "replay_root": os.environ["DT_M2_REPLAY_ROOT"],
    "status": "completed" if code == 0 and protected and complete else ("interrupted" if signal_seen or code == 91 else "failed"),
}
temporary = out.with_suffix(".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
temporary.replace(out)
PY
  exit "$code"
}
trap finalize EXIT

"$PYTHON_ROOT/python" - <<'PY'
import os
from pathlib import Path

protected = tuple(
    Path(path).resolve()
    for path in (
        "/data/groups/digital_twin",
        "/data/shared/assets",
    )
)
for name in (
    "DT_RUNS_ROOT",
    "DT_LEDGER",
    "DT_INTERFACE_DIR",
    "DT_INTERFACE_DIR_TEST",
    "DT_CACHE_ROOT",
    "DT_TEAM_DATA_DIR",
    "DT_ASSETS_ROOT",
    "DT_REMEDIATION_EVIDENCE",
    "DT_REMEDIATION_LOGDIR",
    "DT_ENROOT_DATA_PATH",
    "DT_OV_CACHE_ROOT",
    "DT_OMNIVERSE_HOME",
):
    value = Path(os.environ[name]).resolve()
    if any(value == root or root in value.parents for root in protected):
        raise SystemExit(f"replay refused: {name}={value} is protected")
print(f"m2 replay path preflight ok root={os.environ['DT_M2_REPLAY_ROOT']}", flush=True)
PY

cd "$WORKSPACE"
bash "$WORKSPACE/run_weeks_optimized.sbatch"
"$PYTHON_ROOT/python" "$WORKSPACE/src/programs/acceptance_matrix.py" \
  --team-root "$REPLAY_ROOT" \
  --job "${SLURM_JOB_ID}" \
  --out "$REPLAY_ROOT/evidence/acceptance_matrix.csv"
COMPLETE_MARKER=1
printf 'm2 replay computation complete job=%s root=%s\n' "${SLURM_JOB_ID}" "$REPLAY_ROOT"
