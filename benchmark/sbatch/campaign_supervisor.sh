#!/usr/bin/env bash
# Idempotent campaign supervisor.
#
# Two failure modes, not one. A shard can die, which Slurm shows by the job disappearing,
# and a shard can *wedge* while the job still reports RUNNING: the renderer exhausts RTX
# resource descriptors after a few hundred frames and stops producing without exiting.
# A watchdog that only checks for a missing job waits forever on the second case, so this
# also treats "no new frames and no log output for STALL_S" as a failure and restarts the
# shard. Resume makes that safe: completed frames are skipped, not redone.
#
# Run it from cron or a loop; every decision is derived from disk and Slurm, never from
# state held in memory between ticks.
set -uo pipefail

BASE=${CAMPAIGN_BASE:?set CAMPAIGN_BASE to the run bundle directory}
SBATCH_FILE=${CAMPAIGN_SBATCH:?set CAMPAIGN_SBATCH to the shard sbatch script}
CONFIG=${CAMPAIGN_CONFIG:?set CAMPAIGN_CONFIG to the shard config yaml}
RUN_ID=${CAMPAIGN_RUN_ID:?set CAMPAIGN_RUN_ID to the run directory name to resume}
TARGET=${TARGET:-1000}
STALL_S=${STALL_S:-420}
REPO=${CAMPAIGN_REPO:?set CAMPAIGN_REPO to the repo root holding benchmark/src}
PY=${CAMPAIGN_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}
CONTRACT=${CAMPAIGN_CONTRACT:-}

STAMP="$BASE/.progress"
JOBFILE="$BASE/.jobid"
LOGDIR="$BASE/logs"
mkdir -p "$LOGDIR"

DS=$(find "$BASE/out" -type d -name dataset 2>/dev/null | head -1)

# Completed frames, counted against the required-output contract rather than by globbing
# one image. Two reasons this is not `ls rgb_pt_*.png | wc -l`: the renderer leaves
# `rgb_pt_<id>_LdrColor.png` temporaries behind when it wedges, which inflate the count
# and can declare the campaign finished a frame early, and the PT image is written
# *before* the pair and frame metadata, so a frame with a PT image is not yet a frame.
count_complete() {
    [ -n "$DS" ] || { echo 0; return; }
    "$PY" - "$DS" "$REPO" <<'PY'
import json, re, sys
from pathlib import Path

dataset, repo = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / 'benchmark' / 'src'))
from validation.validate_pilot import REQUIRED

# Strictly four digits: this is what excludes the _LdrColor temporaries.
frame_re = re.compile(r'^rgb_rt_(\d{4})\.png$')
tags = sorted(m.group(1) for m in map(frame_re.match, (p.name for p in dataset.glob('rgb_rt_*.png'))) if m)

complete = 0
for tag in tags:
    paths = [dataset / pattern.format(id=tag) for pattern in REQUIRED]
    if not all(p.is_file() and p.stat().st_size > 0 for p in paths):
        continue
    # When the renderer writes checkpoints, honour them: mark_complete() only lands one
    # after every artifact is verified, so a malformed record means the frame is not done.
    # The hashes are deliberately not recomputed here -- that is the final validation's
    # job, and rehashing ~9.6 MB/frame on every tick would cost more than it is worth.
    checkpoint = dataset / f'checkpoint_{tag}.json'
    if checkpoint.is_file():
        try:
            record = json.loads(checkpoint.read_text())
            if record['version'] != 1 or record['frame_id'] != int(tag):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
    complete += 1
print(complete)
PY
}

# PENDING is not a stall. Querying squeue without a state filter, as this script used to,
# meant a job waiting in the queue longer than STALL_S produced no frames, looked wedged,
# and was cancelled and resubmitted to the back of the same queue -- a loop that never
# renders. sacct covers the window after a job leaves squeue.
job_state() {
    local state
    state=$(squeue -h -j "$1" -o '%T' 2>/dev/null | head -1)
    [ -z "$state" ] && state=$(sacct -n -X -j "$1" -o State%20 2>/dev/null | head -1 | awk '{print $1}')
    echo "${state:-GONE}"
}

n=$(count_complete)
now=$(date +%s)

prev_n=-1; prev_t=$now
if [ -f "$STAMP" ]; then read -r prev_n prev_t < "$STAMP" 2>/dev/null || true; fi
if [ "$n" -ne "$prev_n" ]; then echo "$n $now" > "$STAMP"; prev_t=$now; fi
stalled_for=$(( now - prev_t ))

jid=""
[ -f "$JOBFILE" ] && read -r jid < "$JOBFILE" 2>/dev/null || true
state=GONE
[ -n "$jid" ] && state=$(job_state "$jid")

echo "campaign: $n/$TARGET complete frames  (no progress for ${stalled_for}s)  job=${jid:-<none>} state=$state  dataset=${DS:-<none>}"

# Reaching the target is necessary but not sufficient: the dataset has to validate before
# anything is cancelled or declared done, or a truncated final frame passes as a campaign.
if [ "$n" -ge "$TARGET" ]; then
    echo "  target reached, validating before declaring complete"
    args=(--dataset "$DS" --expect-frames "$TARGET" --out "$BASE/validation.json")
    [ -n "$CONTRACT" ] && args+=(--contract "$CONTRACT")
    if PYTHONPATH="$REPO/benchmark/src" "$PY" "$REPO/benchmark/src/validation/validate_pilot.py" "${args[@]}"; then
        case "$state" in
            PENDING|CONFIGURING|RUNNING|COMPLETING|SUSPENDED)
                echo "  cancelling $jid"; scancel "$jid" ;;
        esac
        echo "  COMPLETE"; exit 0
    fi
    echo "  INCOMPLETE: target reached but validation failed; leaving the job alone"
    exit 1
fi

case "$state" in
    PENDING|CONFIGURING|SUSPENDED)
        echo "  queued, not stalled: $jid ($state)"; exit 0 ;;
    RUNNING|COMPLETING)
        # Frame count is the primary liveness signal, the job log is the second: a shard
        # that is slow because six neighbours are on the card still writes to its log,
        # while a descriptor-wedged renderer goes silent in both.
        log="$LOGDIR/shard_${jid}.out"
        log_quiet=$STALL_S
        if [ -f "$log" ]; then log_quiet=$(( now - $(stat -c %Y "$log") )); fi
        if [ "$stalled_for" -ge "$STALL_S" ] && [ "$log_quiet" -ge "$STALL_S" ]; then
            echo "  job $jid wedged (no frame for ${stalled_for}s, no log for ${log_quiet}s) - cancelling to force a resume"
            scancel "$jid"; sleep 10
        else
            echo "  job in flight: $jid (log quiet ${log_quiet}s)"; exit 0
        fi ;;
esac

# Resume into the same run directory, and pass the arguments the shard script requires --
# submitting it bare makes it exit 2 before rendering anything.
out=$(sbatch --parsable --output="$LOGDIR/shard_%j.out" "$SBATCH_FILE" "$CONFIG" "$RUN_ID" 2>&1)
rc=$?
jid=$(printf '%s' "$out" | tr -d '[:space:]')
if [ "$rc" -ne 0 ] || ! [[ "$jid" =~ ^[0-9]+$ ]]; then
    echo "  SUBMIT FAILED (rc=$rc): $out"; exit 1
fi
printf '%s\n' "$jid" > "$JOBFILE"
echo "  submitted: $jid"
echo "$n $(date +%s)" > "$STAMP"
