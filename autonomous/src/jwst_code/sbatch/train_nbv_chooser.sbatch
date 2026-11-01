#!/usr/bin/env bash
#SBATCH --job-name=nbv-chooser-train
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/data/scratch2/%u/nbv_chooser_train_%j.log
# Train (or resume) one PPO viewpoint chooser run root on the CPU lane; resubmitting the same root resumes it
# from checkpoints/latest.pt. Usage, from autonomous/src/jwst_code:
#   sbatch sbatch/train_nbv_chooser.sbatch <run root> [train options: --seed N --track oracle|estimated --start cloned|random ...]
set -euo pipefail
ROOT="${1:?run root}"
shift
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"
mkdir -p "${ROOT}"
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} head=$(git rev-parse --short HEAD 2>/dev/null) root=${ROOT} args=[$*]" \
    | tee -a "${ROOT}/jobs.log"
python -u -B -m launchers.run_nbv_chooser train --root "${ROOT}" --threads "${SLURM_CPUS_PER_TASK:-8}" "$@"
rc=$?
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} exit=${rc}" | tee -a "${ROOT}/jobs.log"
exit ${rc}
