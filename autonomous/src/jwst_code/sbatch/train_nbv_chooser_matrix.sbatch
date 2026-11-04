#!/usr/bin/env bash
#SBATCH --job-name=nbv-chooser-matrix
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=30
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/data/scratch2/%u/nbv_chooser_matrix_%j.log
# Train (or resume) several chooser run roots side by side in one CPU allocation, CPUs split evenly.
# MATRIX is a text file with one run per line: <run root> <train options...>. Resubmitting resumes every root.
#   sbatch sbatch/train_nbv_chooser_matrix.sbatch <matrix file>
set -uo pipefail
MATRIX="${1:?matrix file}"
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"
mapfile -t runs < <(grep -v '^\s*\(#\|$\)' "${MATRIX}")
threads=$(( ${SLURM_CPUS_PER_TASK:-8} / ${#runs[@]} ))
(( threads >= 1 )) || threads=1
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} head=$(git rev-parse --short HEAD 2>/dev/null) runs=${#runs[@]} threads=${threads}"
pids=()
for line in "${runs[@]}"; do
    read -r -a fields <<< "${line}"
    root="${fields[0]}"
    mkdir -p "${root}"
    echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} root=${root} args=[${fields[*]:1}]" >> "${root}/jobs.log"
    python -u -B -m launchers.run_nbv_chooser train --root "${root}" --threads "${threads}" "${fields[@]:1}" \
        > "${root}/train.out" 2>&1 &
    pids+=($!)
done
rc=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { rc=1; echo "run failed: ${runs[$i]}"; }
done
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} exit=${rc}"
exit ${rc}
