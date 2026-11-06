#!/usr/bin/env bash
#SBATCH --job-name=g3-seg-ensembles
#SBATCH --partition=aws
#SBATCH --no-requeue
#
# Flip-averaged ensembles of finished checkpoints scored on one eval set (G2_benchmark.eval.ensembles score: each
# member alone and every combination, from one run of each member per frame, fp32, every renderer). Submit from the
# package root of a Git Temu checkout bound to a pull request, with the plan the module's "plan" command writes for the
# same arguments (it declares what travels to the AWS node and back):
#   python -m G2_benchmark.eval.ensembles plan --dataset <dir> --eval-set val --eval-root <out> --out <plan.json> \
#       NAME=CKPT ...
#   sbatch -p aws --gres=shard:aws:N -c C --mem=M --time=T -o <log> --comment="plan=<plan.json>" \
#       G2_benchmark/sbatch/score_ensembles_aws.sbatch --dataset <dir> --eval-set val --eval-root <out> NAME=CKPT ...
# Knobs: TRAIN_PYTHON (default the shared jwst-base interpreter); --workers defaults to the job's CPUs.

set -euo pipefail
umask 002
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Scoring needs a GPU Slurm allocation; submit with sbatch." >&2
    exit 64
fi
export TRAIN_PYTHON="${TRAIN_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
if [[ ! -x "${TRAIN_PYTHON}" ]]; then
    echo "TRAIN_PYTHON=${TRAIN_PYTHON} is not an interpreter (expected jwst-base: torch, PIL)." >&2
    exit 64
fi
INSPECTION_ROOT="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR}}"
cd -- "${INSPECTION_ROOT}"
if [[ ! -f G2_benchmark/eval/ensembles.py ]]; then
    echo "INSPECTION_ROOT=${INSPECTION_ROOT} is not the jwst_code package root." >&2
    exit 66
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

echo "[g3-seg ensembles] job=${SLURM_JOB_ID} host=$(hostname) partition=${SLURM_JOB_PARTITION:-?}" \
    "gres=${SLURM_JOB_GRES:-?} cpus=${SLURM_CPUS_ON_NODE:-?} mem=${SLURM_MEM_PER_NODE:-?}M" \
    "head=$(git rev-parse HEAD 2>/dev/null || echo unknown) dirty=$(git status --porcelain 2>/dev/null | wc -l)"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv || echo "[g3-seg ensembles] no nvidia-smi"
status=0
/usr/bin/time -v "${TRAIN_PYTHON}" -u -B -m G2_benchmark.eval.ensembles score \
    --workers "${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-8}}" "$@" || status=$?
echo "[g3-seg ensembles] job=${SLURM_JOB_ID} exit=${status}"
exit "${status}"
