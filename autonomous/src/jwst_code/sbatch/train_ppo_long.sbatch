#!/usr/bin/env bash
#SBATCH --job-name=jwst-ppo-long
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
# Long PPO training as resumable segments (autonomous/ppo/campaign.py). Argument: the campaign root made by
#   python -m launchers.run_ppo_campaign init --root <root> ...
# Submit from autonomous/src/jwst_code with the slices the campaign was initialised with and a measured plan:
#   sbatch --gres=shard:N --comment="$(jwst-gpu-plan comment plan.json)" -o <root>/job_%j.log sbatch/train_ppo_long.sbatch <root>
# A requeue (preemption) or a resubmission of the same root continues from the newest durable checkpoint;
# updates already saved are not trained again. USR1 shortly before the time limit ends the current segment.
set -euo pipefail
ROOT="${1:?campaign root}"
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:?}}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}" ACCEPT_EULA="${ACCEPT_EULA:-Y}" PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"
echo "$(date '+%F %T') job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} root=${ROOT} start"
python -u -B -m launchers.run_ppo_campaign status --root "${ROOT}" || true
# Run in the background so the batch shell can receive USR1 and forward it to the campaign loop.
python -u -B -m launchers.run_ppo_campaign run --root "${ROOT}" &
CHILD=$!
trap 'kill -USR1 "${CHILD}" 2>/dev/null || true' USR1 TERM
set +e
wait "${CHILD}"; RC=$?
# A trapped signal interrupts the first wait; wait again for the loop's own exit.
if kill -0 "${CHILD}" 2>/dev/null; then wait "${CHILD}"; RC=$?; fi
set -e
echo "$(date '+%F %T') job=${SLURM_JOB_ID} root=${ROOT} exit=${RC}"
exit "${RC}"
