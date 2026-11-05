#!/bin/bash
# Execute the notebook on this host with every container child replayed from a donor run, and report the first
# cell that fails. No Slurm job, no container, no queue: this is the loop for the defects that never needed a
# GPU to find, which is most of them.
#
#   ./assets/dry_run.sh                 replay the newest run that recorded a launch journal
#   ./assets/dry_run.sh <donor-run-id>  replay that run
#
# It stops at the frontier by design. When a container step has no record in the donor's journal, the run fails
# there saying so, because there is nothing honest to return for a child nobody has ever run. Push the frontier
# with a real GPU run, then that run becomes the donor and the dry gate reaches one step further.
#
# The tree it writes is marked DRY_RUN.json and promote.sh refuses it. Nothing it produces is a measurement.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${DT_P1_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin}"
TIMEOUT_S="${DT_P1_DRY_TIMEOUT_S:-1800}"

DONOR="${1:-}"
if [ -z "$DONOR" ]; then
  DONOR=$(ls -1dt runs/*/outputs/logs/kit_launches.jsonl 2>/dev/null | head -1 | cut -d/ -f2)
  [ -n "$DONOR" ] || { echo "no run in runs/ has recorded a launch journal yet, so there is no donor to replay; run one real job first" >&2; exit 2; }
  echo "donor not given; replaying the newest run that recorded one"
fi
JOURNAL="runs/$DONOR/outputs/logs/kit_launches.jsonl"
[ -f "$JOURNAL" ] || { echo "donor $DONOR has no launch journal at $JOURNAL" >&2; exit 2; }

RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_dry"
OUT="/data/scratch/$USER/logs/p1_dry_${RUN_ID}.log"
mkdir -p "$(dirname "$OUT")"
echo "dry execution $RUN_ID replaying $(wc -l < "$JOURNAL") recorded child launch(es) from donor $DONOR"
echo "log $OUT, ceiling ${TIMEOUT_S}s, tree runs/$RUN_ID (marked unpromotable)"

# This runs outside Slurm, so nothing constrains which card it touches and the default would be CUDA index 0,
# the administrative card. The team card is resolved the way the site defines it rather than by index: the site
# env names the shared card by device node, /proc gives that minor's PCI location, and nvidia-smi turns the
# location into the UUID the CUDA runtime accepts. Index order is PCI order and matches neither.
TEAM_DEVICE="${DT_P1_TEAM_DEVICE:-$(sed -n 's/^GPU_SHARD_DEVICE=//p' /etc/jwst/gpu-shard.env 2>/dev/null)}"
TEAM_MINOR="${TEAM_DEVICE##*nvidia}"
TEAM_BUS=$(grep -l "Device Minor:[[:space:]]*${TEAM_MINOR:-0}\$" /proc/driver/nvidia/gpus/*/information 2>/dev/null | head -1 | cut -d/ -f6)
TEAM_UUID=$(nvidia-smi --query-gpu=pci.bus_id,uuid --format=csv,noheader 2>/dev/null | awk -F', ' -v bus="${TEAM_BUS^^}" 'toupper($1) ~ toupper(bus) {print $2}' | head -1)
if [ -n "$TEAM_UUID" ]; then
  export CUDA_VISIBLE_DEVICES="$TEAM_UUID"
  echo "pinned to the shared team card $TEAM_BUS ($TEAM_UUID); the administrative card is untouched"
else
  echo "could not resolve the team card from ${TEAM_DEVICE:-the site env}; running on the default device" >&2
fi

start=$(date +%s)
DT_P1_DRY_RUN=1 DT_P1_DONOR_RUN_ID="$DONOR" DT_P1_RUN_MODE=test DT_P1_RUN_ID="$RUN_ID" \
DT_P1_RESUME_RUN_ID= MPLBACKEND= \
timeout --signal=TERM --kill-after=60 "$TIMEOUT_S" \
  "$PY/jupyter" nbconvert --to notebook --execute phase1_weeks1_2.ipynb \
  --output "dry_${RUN_ID}.ipynb" --output-dir "/data/scratch/$USER/logs" \
  --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=jwst-dt > "$OUT" 2>&1
code=$?
elapsed=$(( $(date +%s) - start ))

if [ "$code" -eq 0 ]; then
  echo "dry execution passed every cell in ${elapsed}s"
else
  echo "dry execution failed after ${elapsed}s (exit $code); where it stopped:"
  sed 's/\x1b\[[0-9;]*m//g' "$OUT" | grep -n -E 'CellExecutionError|Traceback \(most recent call last\)|^[A-Za-z_.]*(Error|Exception):' | tail -5
  echo "--- tail ---"
  tail -40 "$OUT" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-220
fi
exit "$code"
