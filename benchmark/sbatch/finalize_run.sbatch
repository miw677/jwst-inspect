#!/bin/bash
# Finish a sharded run on the cpu partition: verify checkpoints, refine the deferred
# boxes in a process pool, run both validators, write launch_result.json.
#
# Stage and reason for the cpu lane (slurm policy, GPU-first rule): the refined-bbox pass
# is scipy.ndimage connected components over segmentation PNGs and the validators read
# PNG and JSON files; this pipeline has no device code path for either, so a GPU grant
# would idle for the whole job.
#
# Usage: sbatch finalize_run.sbatch <config.yaml> <run_dir>
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=g2-finalize
set -uo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: sbatch $0 <config.yaml> <run_dir>" >&2
    exit 2
fi
CONFIG="$(readlink -f "$1")"
GEN="$(dirname "$CONFIG")/source/benchmark/src/generation"
JOBS_PYTHON="${FACTORY_REVIEW_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}"
echo "finalize start $(date -Is) cpus=${SLURM_CPUS_PER_TASK:-?} on $(hostname)"
"$JOBS_PYTHON" "$GEN/finalize_run.py" "$CONFIG" "$2" --workers "${SLURM_CPUS_PER_TASK:-8}"
rc=$?
echo "finalize end $(date -Is) rc=$rc"
exit "$rc"
