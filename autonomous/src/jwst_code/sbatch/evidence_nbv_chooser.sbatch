#!/usr/bin/env bash
#SBATCH --job-name=nbv-chooser-evidence
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/data/scratch2/%u/nbv_chooser_evidence_%j.log
# Write <freeze folder>/evidence/: learning curves, chooser-vs-Scripted safety interventions, the compute ledger and
# the clean-interpreter export check. Re-run the freeze afterwards so MANIFEST.sha256 covers it. Usage, from
# autonomous/src/jwst_code:
#   sbatch sbatch/evidence_nbv_chooser.sbatch <freeze folder> [--reference <Scripted gate root>] [--no-export-check]
set -euo pipefail
FREEZE="${1:?freeze folder}"
shift
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
source "${ISAACLAB_ROOT}/env_isaaclab/bin/activate"
cd "${INSPECTION_ROOT}"
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} head=$(git rev-parse --short HEAD 2>/dev/null) freeze=${FREEZE} args=[$*]"
python -u -B -m autonomous.nbv_chooser.evidence --freeze "${FREEZE}" "$@"
rc=$?
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} exit=${rc}"
exit ${rc}
