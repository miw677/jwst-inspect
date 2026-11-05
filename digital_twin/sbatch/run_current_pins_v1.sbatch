#!/bin/bash
#SBATCH -J dt-current-pins
#SBATCH -p cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --no-requeue
#SBATCH -o /data/scratch2/%u/logs/dt_current_pins_%j.log

# Currency guard on the package at this commit and, as its control, on canonical main at the merge base, both under
# the same rules. cpu partition: every step reads text files, CSV and YAML and walks the package tree; nothing renders
# or computes on images, meshes or tensors. Submit from the personal clone's digital_twin package after allocating:
#   ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment current_pins_v1 | tail -1)
#   DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_current_pins_v1.sbatch
set -uo pipefail

PY=/data/shared/env/miniforge3/envs/jwst-dt/bin/python
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ATTEMPT="${DT_ATTEMPT_ROOT:?Set an allocated private attempt root from tools/allocate_attempt.py}"
test -f "$ATTEMPT/attempt.json" || { echo "current pins refused: $ATTEMPT is not an allocated attempt" >&2; exit 2; }
cd "$PKG"
BASE="${DT_PINS_BASE_REF:-$(git merge-base HEAD canonical/main)}"
OUT="$ATTEMPT/outputs/reports"; LOGS="$ATTEMPT/logs"; WORK="$ATTEMPT/outputs/work"; mkdir -p "$OUT" "$LOGS" "$WORK/main"
scontrol show job "${SLURM_JOB_ID:-0}" > "$OUT/allocation_${SLURM_JOB_ID:-none}.txt" 2>&1
echo "current pins start $(date -u +%FT%TZ) job=${SLURM_JOB_ID:-none} commit=$(git rev-parse HEAD) dirty=$(git status --short -- . | wc -l) base=$BASE package=$PKG attempt=$ATTEMPT"
step() { local name=$1; shift; "$@" > "$LOGS/$name.log" 2>&1; local code=$?; echo "$name exit=$code $(date -u +%FT%TZ)"; echo "$name,$code" >> "$OUT/exit_codes.csv"; }
echo "step,exit" > "$OUT/exit_codes.csv"
TOP=$(git rev-parse --show-toplevel)
step archive_main bash -c "set -o pipefail; git -C '$TOP' archive '$BASE' digital_twin | tar -x -C '$WORK/main'"
step pins_branch env DT_CURRENCY_PACKAGE_ROOT="$PKG" DT_CURRENCY_RULES="$PKG/config/currency/currency_rules.yaml" $PY tools/check_current_pins.py --report "$OUT/pins_branch.json"
step pins_main env DT_CURRENCY_PACKAGE_ROOT="$WORK/main/digital_twin" DT_CURRENCY_RULES="$PKG/config/currency/currency_rules.yaml" $PY tools/check_current_pins.py --report "$OUT/pins_main.json"
step summary $PY tools/check_current_pins.py --summarize "$OUT/pins_branch.json" "$OUT/pins_main.json" --out "$OUT/summary.json"
rm -rf "$WORK"
# the main check is expected to refuse, so only the archive, the branch check and the summary decide the run
FAILED=$(awk -F, 'NR > 1 && $1 != "pins_main" && $2 != 0' "$OUT/exit_codes.csv" | wc -l)
echo "current pins done $(date -u +%FT%TZ) failed_steps=$FAILED"
exit "$FAILED"
