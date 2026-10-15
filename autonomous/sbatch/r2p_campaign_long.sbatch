#!/usr/bin/env bash
#SBATCH --job-name=g3-r2p-campaign
#SBATCH --partition=long
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=/data/scratch/%u/r2p_campaign_%j.log
# Full R2P evaluation (J.2): flies every unfinished cell of a campaign root, one harness attempt per cell, in this
# allocation. Argument: the root made by `python -m launchers.run_r2p_campaign init`. Submit with a measured plan:
#   sbatch --comment="$(jwst-gpu-plan comment plan.json)" autonomous/sbatch/r2p_campaign_long.sbatch <root>
# A requeue or resubmission continues: finished cells are skipped, an interrupted cell resumes from its accepted arms;
# a failing cell is retried in the same job while tries remain. No cell starts when less than one cell's budget
# remains before the job's end time (SLURM_JOB_END_TIME), so the job ends COMPLETED and its receipts can pass.
# USR1 ten minutes before the limit stops after the current cell. Run `finalize` on the CPU after the job ends.
set -uo pipefail
ROOT="${1:?campaign root}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -d "${HERE}/../src/jwst_code" && -n "${SLURM_JOB_ID:-}" ]]; then
  HERE="$(dirname "$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1)")"
fi
PY="${R2P_PYTHON:-/data/shared/env/IsaacLab/env_isaaclab/bin/python}"
cd "${HERE}/../src/jwst_code" || exit 2
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0} root=${ROOT} start"
"${PY}" -u -B -m launchers.run_r2p_campaign run --root "${ROOT}" &
CHILD=$!
trap 'kill -USR1 "${CHILD}" 2>/dev/null || true' USR1 TERM
wait "${CHILD}"; RC=$?
if kill -0 "${CHILD}" 2>/dev/null; then wait "${CHILD}"; RC=$?; fi
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} root=${ROOT} exit=${RC}"
exit "${RC}"
