#!/bin/bash
#SBATCH -J p1-full-run
#SBATCH -p batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o /data/scratch/%u/logs/p1_full_%j.log

# Thin wrapper around the same steps a member runs interactively: execute the notebook (single-GPU
# member-reproducible profile by default), then run the packaging script, which exports HTML and the
# review PDF, builds the final manifest, SHA256SUMS, and bundle, verifies by re-extraction, and closes
# the MLflow parent. The dual profile requires an explicit resubmission with --gres=gpu:2 plus
# DT_P1_GPU_PROFILE=dual and a recorded DT_P1_DUAL_GPU_GRANT. Sized so one inner render step
# (8 cpu, 64G, 1 gpu) fits beside the kernel.
set -euo pipefail
PY=/data/shared/env/miniforge3/envs/jwst-dt/bin
P1="${DT_P1_P1_ROOT:-/data/groups/digital_twin/phase_1_week_1_2}"
export DT_P1_RUN_MODE="${DT_P1_RUN_MODE:-full_scientific}"
export DT_P1_P1_ROOT="$P1"
export DT_P1_RUN_ID="${DT_P1_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${DT_P1_RUN_MODE}}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$HOME/.cache/numba}"
mkdir -p "$NUMBA_CACHE_DIR" "/data/scratch/$USER/logs"

# MLflow credentials come from the environment only: members export their own login before sbatch;
# the operator may point MLFLOW_CRED_FILE at a private env file (never stored inside this folder).
if [ -z "${MLFLOW_TRACKING_USERNAME:-}" ] && [ -r "${MLFLOW_CRED_FILE:-/etc/jwst/mlflow-admin.env}" ]; then
  set -a; . "${MLFLOW_CRED_FILE:-/etc/jwst/mlflow-admin.env}"; set +a
fi

cd "$P1"
echo "p1 run start $(date -u +%FT%TZ) job ${SLURM_JOB_ID} run ${DT_P1_RUN_ID} mode ${DT_P1_RUN_MODE} profile ${DT_P1_GPU_PROFILE:-single} gpus ${CUDA_VISIBLE_DEVICES:-unset} user ${USER}"
"$PY/python" - <<'EOF'
import nbformat
nb = nbformat.read("phase1_weeks1_2.ipynb", as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None
nbformat.write(nb, "phase1_weeks1_2.ipynb")
print("outputs cleared before execution")
EOF
echo "executing notebook in ${DT_P1_RUN_MODE} mode with the shared jwst-dt kernel into runs/${DT_P1_RUN_ID}"
"$PY/jupyter" nbconvert --to notebook --execute --inplace phase1_weeks1_2.ipynb --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=jwst-dt
echo "execution finished $(date -u +%FT%TZ); packaging in the required order (exports, manifest, SHA256SUMS, bundle, extract-verify, MLflow close)"
"$PY/python" "runs/${DT_P1_RUN_ID}/src/package_run.py" --run-id "${DT_P1_RUN_ID}"
echo "p1 run done $(date -u +%FT%TZ); promotion: runs/${DT_P1_RUN_ID}/promote.sh after review"
