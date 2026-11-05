#!/bin/bash
# Render one run as N frame-range shards inside one allocation.
#
# Every shard is its own Isaac Sim process writing a disjoint global frame range into the
# same named run directory (FACTORY_RUN_ID); frame-indexed reseeding preserves sampled
# scene state, without promising byte-identical RGB. The refined-bbox pass is deferred: submit
# finalize_run.sbatch on the cpu partition once this job reports every shard complete.
#
# A wedged shard exits 75 and the job is requeued; the requeued attempt skips every frame
# whose checkpoint verifies, so nothing finished is rendered twice. A job that ends on
# its time limit is resubmitted by hand with the same arguments for the same reason.
#
# The plan gate wants a measured plan for N workers on this code path:
#   sbatch --gres=shard:S --comment="$(jwst-gpu-plan comment plan.json)" run_frame_shards.sbatch <config.yaml> <run_id> <workers>
#SBATCH --partition=batch
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=g2-frame-shards
#SBATCH --time=00:29:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo "Usage: sbatch $0 <config.yaml> <run_id> <workers>" >&2
    exit 2
fi
WORKERS="$3"
if ! [[ "$WORKERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "workers must be a positive integer, got '$WORKERS'" >&2
    exit 2
fi
CONFIG="$(readlink -f "$1")"
BUNDLE="$(dirname "$CONFIG")"
export FACTORY_RUN_ID="$2"
JOBS_PYTHON="${FACTORY_REVIEW_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
GEN="$BUNDLE/source/benchmark/src/generation"
export FACTORY_RESUME_SKIP_EXISTING=1
export FACTORY_DEFER_BBOX_REFINEMENT=1
export FACTORY_SKIP_QA_PREVIEWS="${FACTORY_SKIP_QA_PREVIEWS:-1}"
# Slices granted to this job (SLURM_GPUS_ON_NODE counts cards, not slices, and
# SLURM_JOB_GRES is unset inside a batch script, so read the job record).
SLICES="${FACTORY_SLICES:-$(scontrol show job -o "$SLURM_JOB_ID" | grep -o 'gres/shard[^ ,]*' | grep -o '[0-9]*$' | head -1)}"
if ! [[ "$SLICES" =~ ^[1-9][0-9]*$ ]] || [ "$SLICES" -lt "$WORKERS" ]; then
    echo "granted slices '$SLICES' cannot be split across $WORKERS workers (set FACTORY_SLICES to override the parse)" >&2
    exit 2
fi
CPUS="${SLURM_CPUS_PER_TASK:-8}"
MEM_G="$(( ${SLURM_MEM_PER_NODE:-65536} / 1024 ))"
if [ "$CPUS" -lt "$WORKERS" ] || [ "$MEM_G" -lt "$WORKERS" ]; then
    echo "allocation must provide at least one CPU and GiB per worker" >&2
    exit 2
fi
# Each shard is its own overlapping step with an equal share of the allocation; without
# --overlap the steps would run one after the other.
export FACTORY_SRUN_EXTRA="--overlap --ntasks=1 --gres=shard:$(( SLICES / WORKERS )) --cpus-per-task=$(( CPUS / WORKERS )) --mem=$(( MEM_G / WORKERS ))G"
RANGES="$("$JOBS_PYTHON" - "$CONFIG" "$WORKERS" <<'PY'
import sys, yaml
sys.path.insert(0, __import__("pathlib").Path(sys.argv[1]).resolve().parent.joinpath("source/benchmark/src/generation").as_posix())
from factory.shards import split_frames
frames = yaml.safe_load(open(sys.argv[1]))["dataset"]["frames"]
print(" ".join(f"{a}:{b}" for a, b in split_frames(frames, int(sys.argv[2]))))
PY
)"
echo "shards start $(date -Is) run_id=$FACTORY_RUN_ID workers=$WORKERS ranges=[$RANGES] restart=${SLURM_RESTART_COUNT:-0} srun_extra=[$FACTORY_SRUN_EXTRA]"
pids=()
for RANGE in $RANGES; do
    FACTORY_FRAME_START="${RANGE%%:*}" FACTORY_FRAME_STOP="${RANGE##*:}" \
        "$JOBS_PYTHON" "$GEN/run_shared_job.py" "$CONFIG" > "$BUNDLE/shard-${RANGE%%:*}-${RANGE##*:}-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}.log" 2>&1 &
    pids+=($!)
    sleep "${FACTORY_SHARD_START_DELAY_SECONDS:-5}"
done
rc=0
wedged=0
for p in "${pids[@]}"; do
    code=0
    wait "$p" || code=$?
    if [ "$code" -eq 75 ]; then wedged=1; fi
    if [ "$code" -ne 0 ] && [ "$rc" -eq 0 ]; then rc=$code; fi
done
echo "shards end $(date -Is) rc=$rc wedged=$wedged"
grep -h "Shard .* rendered\|wedged\|Error\|Traceback" "$BUNDLE"/shard-*-"${SLURM_JOB_ID}"-"${SLURM_RESTART_COUNT:-0}".log | head -20 || true
if [ "$wedged" -eq 1 ]; then
    if [ "${SLURM_RESTART_COUNT:-0}" -lt "${FACTORY_MAX_REQUEUES:-5}" ]; then
        echo "a shard wedged; requeueing job ${SLURM_JOB_ID} to resume every shard"
        scontrol requeue "$SLURM_JOB_ID"
    else
        echo "a shard wedged and the requeue budget is spent; resubmit with the same arguments to resume"
    fi
fi
exit "$rc"
