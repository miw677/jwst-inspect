#!/bin/bash
# A resumable campaign shard.
#
# Frames are flushed to disk as they are rendered, so an interrupted shard keeps
# everything it finished. Two things make a restart continue rather than begin again:
# FACTORY_RESUME_RUN_ID pins the run directory so the retry writes into the same dataset,
# and FACTORY_RESUME_SKIP_EXISTING skips frames whose required outputs are all present and
# non-empty. Skipping is only sound under frame-indexed reseeding, and the renderer
# refuses it otherwise rather than silently producing a different dataset.
#
# A wedged renderer (descriptor exhaustion) never exits on its own. The launcher kills it
# and exits 75; this script then requeues the job, and the requeued attempt picks the run
# id up from <bundle>/resume_run_id, which the launcher wrote on the way out. Slurm caps
# requeues at MaxBatchRequeue (5 here); FACTORY_MAX_REQUEUES lowers that further.
#
# Usage: sbatch run_pilot_shard.sbatch <config.yaml> [run-id]
#SBATCH --partition=batch
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=g2-shard
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -uo pipefail
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: sbatch $0 <config.yaml> [run-id]" >&2
    exit 2
fi
CONFIG="$1"
ATTEMPT_DIR="$(dirname "$(readlink -f "$CONFIG")")"
RUN_ID="${2:-}"
if [ -z "$RUN_ID" ] && [ -s "$ATTEMPT_DIR/resume_run_id" ]; then
    RUN_ID="$(tr -d '[:space:]' < "$ATTEMPT_DIR/resume_run_id")"
fi
if [ -n "$RUN_ID" ]; then
    export FACTORY_RESUME_RUN_ID="$RUN_ID"
fi
export FACTORY_RESUME_SKIP_EXISTING=1
# QA previews are not required outputs and are never read by training, so a production
# shard omits them. Worth ~3% of wall clock at no cost to the dataset.
export FACTORY_SKIP_QA_PREVIEWS=1
JOBS_PYTHON="${FACTORY_REVIEW_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
echo "shard attempt start $(date -Is) run_id=${RUN_ID:-<fresh>} restart=${SLURM_RESTART_COUNT:-0} on $(hostname)"
"$JOBS_PYTHON" "$ATTEMPT_DIR/source/benchmark/src/generation/run_shared_job.py" "$CONFIG"
rc=$?
echo "shard attempt end $(date -Is) rc=${rc}"
if [ "$rc" -eq 75 ]; then
    if [ "${SLURM_RESTART_COUNT:-0}" -lt "${FACTORY_MAX_REQUEUES:-5}" ]; then
        echo "renderer wedged; requeueing job ${SLURM_JOB_ID} to resume"
        scontrol requeue "$SLURM_JOB_ID"
    else
        echo "renderer wedged and the requeue budget is spent; resubmit manually to resume"
    fi
fi
exit "$rc"
