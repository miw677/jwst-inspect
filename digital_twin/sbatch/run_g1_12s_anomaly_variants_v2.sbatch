#!/bin/bash
#SBATCH --job-name=g1-12s-variants-v2
#SBATCH --partition=batch
set -euo pipefail
# One target and band per task. Allocate one attempt per task first and list them, one per line as <target> <severity> <attempt root>, in DT_ATTEMPT_LIST;
# submit as an array over that list with the measured GPU plan:
#   sbatch --array=0-5 --gres=shard:user:4 --cpus-per-task=4 --mem=32G --comment="$(jwst-gpu-plan comment plan.json)" --export=ALL,DT_ATTEMPT_LIST=attempts.txt sbatch/run_g1_12s_anomaly_variants_v2.sbatch
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${SLURM_JOB_ID:?A scheduled GPU allocation is required}"
if [[ -n "${DT_ATTEMPT_LIST:-}" ]]; then
  : "${SLURM_ARRAY_TASK_ID:?DT_ATTEMPT_LIST needs an array task id}"
  read -r DT_TARGET G1_12S_SEVERITY DT_ATTEMPT_ROOT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$DT_ATTEMPT_LIST")
  export DT_TARGET G1_12S_SEVERITY DT_ATTEMPT_ROOT
fi
: "${DT_ATTEMPT_ROOT:?Allocate the attempt with tools/allocate_attempt.py}"
: "${DT_TARGET:?Name the target}"
: "${G1_12S_SEVERITY:?Name the severity band}"
[[ -f "$DT_ATTEMPT_ROOT/attempt.json" ]] || { echo "refused: $DT_ATTEMPT_ROOT carries no attempt.json" >&2; exit 2; }
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_RUN_MODE="${DT_RUN_MODE:-full}"
export DT_NOTEBOOK_STAGE=g1_12s_anomaly_variants_v2
echo "[g1-12s-v2] job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-none} target=$DT_TARGET severity=$G1_12S_SEVERITY attempt=$DT_ATTEMPT_ROOT gpu=${CUDA_VISIBLE_DEVICES:-none} host=$(hostname)"
cd "$PKG"
exec /data/shared/env/miniforge3/envs/jwst-dt/bin/python -u tools/execute_anomaly_notebook.py
