#!/usr/bin/env bash
# Internal CPU coordinator / bounded GPU measurement entry; resources come from gpu.slurm_jobs.
set -euo pipefail
umask 077
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:?}}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"
if [[ "${1:-}" == "coordinate" ]]; then
    exec python -u -B -m launchers.run_gpu_task "$@"
fi
exec srun python -u -B -m launchers.run_gpu_task "$@"
