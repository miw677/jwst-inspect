#!/usr/bin/env bash
#SBATCH --job-name=g3-08-r2p-perception
#SBATCH --partition=interactive
#SBATCH --gres=shard:3
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/scratch/%u/r2p_perception_%j.log
# We score every capture step's rasterized and path-traced images of a collected R2P attempt with a frozen segmentation model inside one GPU grant (harness README section 9).
# The slices, CPUs and memory are those of G2_benchmark/sbatch/eval_segmentation.sbatch (three slices, ten CPUs for eight decode workers, 32G), which asks three hours; one hour is the interactive request that needs no plan. None of it is measured for this step yet: the GPU proof's sidecar records the peak and seconds per image that size the next request.
# Usage: srun -p interactive --gres=shard:3 -c 10 --mem=32G -t 01:00:00 bash autonomous/sbatch/r2p_perception.sbatch ATTEMPT_ROOT [cli perception arguments such as --model or --out-root]
set -uo pipefail

# We locate the harness package beside this script, or through the scheduler's record of the submitted script when sbatch runs its spool copy.
resolve_harness_src() {
  local self="${BASH_SOURCE[0]}" candidate="" command_path=""
  candidate="$(cd "$(dirname "${self}")/../src" 2>/dev/null && pwd)"
  if [[ -n "${candidate}" && -d "${candidate}/r2p_harness" ]]; then
    echo "${candidate}"
    return 0
  fi
  if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null 2>&1; then
    command_path="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1)"
    if [[ -n "${command_path}" && -f "${command_path}" ]]; then
      candidate="$(cd "$(dirname "${command_path}")/../src" 2>/dev/null && pwd)"
      if [[ -n "${candidate}" && -d "${candidate}/r2p_harness" ]]; then
        echo "${candidate}"
        return 0
      fi
    fi
  fi
  echo "r2p_perception: cannot locate the harness package beside this script: script=${self} scontrol_command=${command_path:-none}; run autonomous/sbatch/r2p_perception.sbatch from the clone that holds autonomous/src/r2p_harness" >&2
  return 1
}

# We print PATH made absolute against the caller's working directory, because the CLI runs from the harness source folder.
absolute_path() {
  local path="$1"
  if [[ -z "${path}" || "${path}" == /* ]]; then
    echo "${path}"
  else
    echo "${PWD}/${path}"
  fi
}

# We fill forwarded_arguments with the cli arguments, the value of --out-root made absolute.
forward_arguments() {
  local previous="" argument=""
  forwarded_arguments=()
  for argument in "$@"; do
    if [[ "${previous}" == "--out-root" ]]; then
      argument="$(absolute_path "${argument}")"
    elif [[ "${argument}" == --out-root=* ]]; then
      argument="--out-root=$(absolute_path "${argument#--out-root=}")"
    fi
    forwarded_arguments+=("${argument}")
    previous="${argument}"
  done
}

# We print the value that follows --out-root among the cli arguments, or the attempt root when none is given.
output_root() {
  local attempt_root="$1" previous=""
  shift
  local found="${attempt_root}" argument=""
  for argument in "$@"; do
    if [[ "${previous}" == "--out-root" ]]; then
      found="${argument}"
    elif [[ "${argument}" == --out-root=* ]]; then
      found="${argument#--out-root=}"
    fi
    previous="${argument}"
  done
  echo "${found}"
}

# We wait for a background pid and return its exit status even when a trapped signal interrupts wait.
wait_status() {
  local pid="$1" status=0
  while :; do
    wait "${pid}"
    status=$?
    kill -0 "${pid}" 2>/dev/null || break
  done
  return "${status}"
}

main() {
  local attempt_root
  attempt_root="$(absolute_path "${1:-}")"
  if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "r2p_perception refuses to run outside a Slurm allocation: SLURM_JOB_ID is unset; use srun -p interactive --gres=shard:N ... bash $0 ROOT"
    exit 64
  fi
  if [[ -z "${attempt_root}" || ! -f "${attempt_root}/plan.json" || ! -f "${attempt_root}/exports/frame_records.csv" ]]; then
    echo "r2p_perception expects a collected attempt root (plan.json and exports/frame_records.csv) as its first argument, detected '${1:-}' (absolute '${attempt_root}')"
    exit 64
  fi
  shift
  forward_arguments "$@"

  # knobs with their documented defaults (README section 3); the interpreter default is the one G2_benchmark scores with (eval_segmentation.sbatch TRAIN_PYTHON)
  R2P_PERCEPTION_PYTHON="${R2P_PERCEPTION_PYTHON:-/data/shared/env/miniforge3/envs/jwst-base/bin/python}"
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export R2P_PERCEPTION_PYTHON OMP_NUM_THREADS OPENBLAS_NUM_THREADS PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
  local py="${R2P_PERCEPTION_PYTHON}" harness_src out_root log_dir job_log="" tee_pid=""
  harness_src="$(resolve_harness_src)" || exit 64
  out_root="$(output_root "${attempt_root}" "${forwarded_arguments[@]}")"
  if [[ ! -x "${py}" ]]; then
    echo "r2p_perception: interpreter ${py} is not executable; set R2P_PERCEPTION_PYTHON to an interpreter with torch, torchvision, numpy, Pillow and tqdm"
    exit 64
  fi

  # every line below also lands beside the model folders when the harness accepts the output root as a run root and it is writable, so a reviewer given only the root finds the budget, the GPU identity and the exit code; the shell never creates a folder the CLI would refuse
  log_dir="${out_root}/perception"
  if (cd "${harness_src}" && "${py}" -B -c 'import sys
from r2p_harness import pairs
try:
    pairs.check_run_root(sys.argv[1])
except ValueError as exc:
    print(f"r2p_perception keeps its lines in the Slurm output file only: {exc}")
    sys.exit(3)' "${out_root}") && mkdir -p "${log_dir}" 2>/dev/null && [[ -w "${log_dir}" ]]; then
    job_log="${log_dir}/r2p_perception_${SLURM_JOB_ID}.log"
    # Slurm signals every process of the step at the limit or on preemption; tee ignores it, so the scoring process can still print its close
    exec > >(trap '' TERM INT; exec tee -a "${job_log}") 2>&1
    tee_pid=$!
  else
    echo "r2p_perception: ${log_dir} is not created or not writable, so this job's lines stay in the Slurm output file only; cli perception refuses an output root it may not write"
  fi

  echo "r2p_perception start job_id=${SLURM_JOB_ID} partition=${SLURM_JOB_PARTITION:-unknown} shards=${SLURM_SHARDS_ON_NODE:-unknown} cpus=${SLURM_CPUS_PER_TASK:-unknown} cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset} attempt=${attempt_root} out_root=${out_root} harness_src=${harness_src} python=${py} omp_threads=${OMP_NUM_THREADS} args=${forwarded_arguments[*]} log=${job_log:-slurm output only}"
  if command -v jwst-gpu-budget >/dev/null 2>&1; then
    jwst-gpu-budget
  else
    echo "r2p_perception: jwst-gpu-budget not on PATH; the VRAM budget is not printed"
  fi
  echo "r2p_perception gpu identity (uuid, name, memory.total, driver_version):"
  nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader

  local run_start
  run_start=$(date +%s)
  (cd "${harness_src}" && exec "${py}" -u -B -m r2p_harness.cli perception --attempt "${attempt_root}" "${forwarded_arguments[@]}") &
  local run_pid=$!
  # Slurm signals every process of the job at the limit or on preemption, so the interpreter already has its own TERM; this shell only notes it and keeps waiting, because a second signal could cut the interpreter's journal close short
  trap 'echo "r2p_perception received TERM at $(date -u +%Y-%m-%dT%H:%M:%SZ); the scoring process ${run_pid} journals every finished step and closes its run"' TERM
  wait_status "${run_pid}"
  local code=$?
  echo "r2p_perception done job_id=${SLURM_JOB_ID} attempt=${attempt_root} out_root=${out_root} exit=${code} (0 scored, 1 a failed run such as a stall or an ECC fault, 3 refused, 143 interrupted by TERM) elapsed_s=$(( $(date +%s) - run_start ))"
  if [[ -n "${tee_pid}" ]]; then
    exec >/dev/null 2>&1
    wait "${tee_pid}" 2>/dev/null
  fi
  exit "${code}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
