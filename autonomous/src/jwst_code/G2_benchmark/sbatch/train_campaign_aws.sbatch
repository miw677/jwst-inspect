#!/usr/bin/env bash
#SBATCH --job-name=g3-seg-campaign
#SBATCH --partition=aws
#SBATCH --no-requeue
#
# One segmentation training campaign (G2_benchmark.training.campaign) in one allocation: every run of the campaign
# file trains as its own step on its share of the card to its next doubling, is scored there (eval.score, fp32, every
# renderer of the score set) and continues or stops by the campaign's rule; errors and failed gates stop it hard
# (exit 3). Size the allocation to the runs' shares (each run's slices, cpus and mem_gb, else the CAMPAIGN_RUN_*
# knobs): their sums plus one CPU for this script and CAMPAIGN_SCORE_MEM_GB plus 8 GB of memory; a scoring step reuses
# the CPUs its run's training step freed. Submit from the package root of a Git Temu checkout bound to the campaign's
# pull request; the plan written by
# G2_benchmark.training.run_inputs declares what travels to the AWS node and back:
#   python -m G2_benchmark.training.run_inputs <root>/campaign.json --out <root>/plan.json
#   sbatch -p aws --gres=shard:aws:12 -c 16 --mem=110G --time=3-00:00:00 -o <root>/logs/campaign_%j.log \
#       --comment="plan=<root>/plan.json" G2_benchmark/sbatch/train_campaign_aws.sbatch <root>/campaign.json
# The aws QoS refuses a job with no time limit. Inputs must sit where the node can create them as the job's owner (its
# /data/scratch2/<user>, home or a team run folder): mirror other accounts' data there (campaign cache_root, g2_root).
# Knobs: TRAIN_PYTHON (default the shared jwst-base interpreter) and the CAMPAIGN_* variables of training/campaign.py.
# A member stops one run with scancel <job>.<step> (squeue -s -j <job> lists the train:<run> steps), all of it with
# scancel <job>; every training step saves at an optimizer step first.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "A campaign needs a GPU Slurm allocation; submit with sbatch." >&2
    exit 64
fi
CAMPAIGN="${1:-}"
if [[ -z "${CAMPAIGN}" || ! -f "${CAMPAIGN}" ]]; then
    echo "Usage: train_campaign_aws.sbatch <campaign.json> (got '${CAMPAIGN}')." >&2
    exit 66
fi
export TRAIN_PYTHON="${TRAIN_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
if [[ ! -x "${TRAIN_PYTHON}" ]]; then
    echo "TRAIN_PYTHON=${TRAIN_PYTHON} is not an interpreter (expected jwst-base: torch, torchvision, PIL)." >&2
    exit 64
fi
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/training/campaign.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

echo "[g3-seg campaign] job=${SLURM_JOB_ID} host=$(hostname) partition=${SLURM_JOB_PARTITION:-?}" \
    "gres=${SLURM_JOB_GRES:-?} cpus=${SLURM_CPUS_ON_NODE:-?} mem=${SLURM_MEM_PER_NODE:-?}M" \
    "head=$(git rev-parse HEAD 2>/dev/null || echo unknown) dirty=$(git status --porcelain 2>/dev/null | wc -l)"
echo "[g3-seg campaign] campaign=${CAMPAIGN} python=${TRAIN_PYTHON}"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure \
    --format=csv || echo "[g3-seg campaign] nvidia-smi gave no reading"
"${TRAIN_PYTHON}" -c "import torch; print(f'[g3-seg campaign] torch {torch.__version__} cuda {torch.version.cuda}' \
    f' device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

status=0
"${TRAIN_PYTHON}" -u -B -m G2_benchmark.training.campaign "${CAMPAIGN}" || status=$?
echo "[g3-seg campaign] job=${SLURM_JOB_ID} exit=${status}"
nvidia-smi --query-gpu=uuid,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.pending \
    --format=csv || true
exit "${status}"
