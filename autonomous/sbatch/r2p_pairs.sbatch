#!/usr/bin/env bash
#SBATCH --job-name=g3-08-r2p-pairs
#SBATCH --partition=batch
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@60
#SBATCH --output=/data/scratch/%u/r2p_pairs_%j.log
# We run every arm of a planned R2P attempt inside one allocation, then collect the exports (README section 9).
# B: makes Slurm signal only this batch shell before the limit, so the cli run interpreter and the Kit launcher keep running.
# The --output directive cannot name the attempt root (it is the first argument), so the body also tees every line into job/r2p_pairs.log under it.
# No -e: a failed arm must still reach collect and the receipt; the harness judges arms by their outputs, not by exit codes.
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
    command_path="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | parse_scontrol_command)"
    if [[ -n "${command_path}" && -f "${command_path}" ]]; then
      candidate="$(cd "$(dirname "${command_path}")/../src" 2>/dev/null && pwd)"
      if [[ -n "${candidate}" && -d "${candidate}/r2p_harness" ]]; then
        echo "${candidate}"
        return 0
      fi
    fi
  fi
  echo "r2p_pairs: cannot locate the harness package beside this script: script=${self} scontrol_command=${command_path:-none}; run autonomous/sbatch/r2p_pairs.sbatch from the clone that holds autonomous/src/r2p_harness" >&2
  return 1
}

# We read the script path out of scontrol show job output, the first token after Command=.
parse_scontrol_command() {
  sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1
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
  local attempt_root="${1:-}"
  if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "r2p_pairs refuses to run outside a Slurm allocation: SLURM_JOB_ID is unset; use srun -p interactive --gres=shard:N ... bash $0 ROOT or sbatch with a measured plan comment"
    exit 64
  fi
  if [[ -z "${attempt_root}" || ! -f "${attempt_root}/plan.json" ]]; then
    echo "r2p_pairs expects an attempt root with plan.json as its first argument, detected '${attempt_root}'"
    exit 64
  fi

  # knobs with their documented defaults (README section 3)
  R2P_ISAACLAB_ROOT="${R2P_ISAACLAB_ROOT:-/data/shared/env/IsaacLab}"
  R2P_BASE_ROOT="${R2P_BASE_ROOT:-${INSPECTION_ROOT:-${HOME}/jwst_inspect/autonomous/src/jwst_code}}"
  R2P_GPU_SAMPLE_S="${R2P_GPU_SAMPLE_S:-1}"
  R2P_PROBE_SECONDS="${R2P_PROBE_SECONDS:-300}"
  R2P_PROBE_WARMUP_S="${R2P_PROBE_WARMUP_S:-60}"
  R2P_POLL_S="${R2P_POLL_S:-10}"
  export R2P_ISAACLAB_ROOT R2P_BASE_ROOT R2P_GPU_SAMPLE_S R2P_PROBE_SECONDS R2P_PROBE_WARMUP_S R2P_POLL_S
  local py="${R2P_ISAACLAB_ROOT}/env_isaaclab/bin/python"
  local job_dir="${attempt_root}/job"
  local harness_src
  harness_src="$(resolve_harness_src)" || exit 64
  mkdir -p "${job_dir}"

  # every line below also lands under the attempt root, so a reviewer given only the root finds the budget, the GPU identity and the exit codes
  local job_log="${job_dir}/r2p_pairs.log"
  exec > >(tee -a "${job_log}") 2>&1
  local tee_pid=$!

  if [[ ! -x "${py}" ]]; then
    echo "r2p_pairs: interpreter ${py} is not executable; set R2P_ISAACLAB_ROOT"
    exit 64
  fi

  trap 'echo "r2p_pairs received USR1 at $(date -u +%Y-%m-%dT%H:%M:%SZ): the time limit is near; arms in flight continue until the scheduler ends the job"' USR1

  echo "r2p_pairs start job_id=${SLURM_JOB_ID} partition=${SLURM_JOB_PARTITION:-unknown} shards=${SLURM_SHARDS_ON_NODE:-unknown} cpus=${SLURM_CPUS_PER_TASK:-unknown} cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset} attempt=${attempt_root} base_root=${R2P_BASE_ROOT} harness_src=${harness_src} python=${py} log=${job_log}"
  if command -v jwst-gpu-budget >/dev/null 2>&1; then
    jwst-gpu-budget
    eval "$(jwst-gpu-budget --export)"
    echo "r2p_pairs budget shards=${JWST_GPU_SHARDS:-unknown} budget_mib=${JWST_GPU_MEM_BUDGET_MIB:-unknown} fraction=${JWST_GPU_MEM_FRACTION:-unknown}"
  else
    echo "r2p_pairs: jwst-gpu-budget not on PATH; the VRAM budget is not printed"
  fi
  echo "r2p_pairs gpu identity (uuid, name, memory.total, driver_version):"
  nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader
  local gpu_uuid gres
  gpu_uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
  gres="$(sinfo -h -o %G 2>/dev/null | head -1)"

  # per-process and device sampler in the probe-script format: "T <epoch>", then "<pid>, <MiB>" rows, then "<util> %, <MiB> MiB" (README section 4 names the file)
  local sampler_path="${job_dir}/gpu_samples.csv"
  if [[ -s "${sampler_path}" ]]; then
    local previous="${job_dir}/gpu_samples.before_${SLURM_JOB_ID}_$(date -u +%Y%m%dT%H%M%SZ).csv"
    mv "${sampler_path}" "${previous}"
    echo "r2p_pairs sampler moved an earlier file aside lines=$(wc -l < "${previous}") path=${previous} so this job's samples are summarized alone"
  fi
  (
    while true; do
      echo "T $(date +%s)"
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
      sleep "${R2P_GPU_SAMPLE_S}"
    done
  ) >> "${sampler_path}" 2>&1 &
  local sampler_pid=$!
  echo "r2p_pairs sampler pid=${sampler_pid} path=${sampler_path} cadence_s=${R2P_GPU_SAMPLE_S}"

  # sizing record for the preflight verdict: workers and the render settings of plan.json, every value with its source (standard section 21)
  local sizing_path="${job_dir}/sizing.json" frames_per_process="" resolution="" spp=""
  read -r frames_per_process resolution spp < <(cd "${harness_src}" && "${py}" - "${attempt_root}/plan.json" <<'EOF'
import json, sys
from r2p_harness import arms
plan = json.load(open(sys.argv[1], encoding="utf-8"))
s = plan["settings"]
episodes = min(int(s["episodes"]), int(s["keep_episodes"]))
frames = len(arms.archived_steps(int(s["max_steps"]), int(s["capture_every"]), int(s["save_mode"]))) * episodes
print(frames, f"{s['resolution_w']}x{s['resolution_h']}", s["pt_spp"])
EOF
  )
  echo "r2p_pairs sizing inputs frames_per_process=${frames_per_process} resolution=${resolution} spp=${spp} gpu_uuid=${gpu_uuid:-unknown} gres=${gres:-unknown}"
  if command -v jwst-gpu-preflight >/dev/null 2>&1 && [[ -n "${gpu_uuid}" && -n "${gres}" && "${frames_per_process}" =~ ^[0-9]+$ ]]; then
    jwst-gpu-preflight record --workload render --out "${sizing_path}" --uuid "${gpu_uuid}" --gres "${gres}" \
      --set "workers=${R2P_ARM_WORKERS:-1}:derived:cli.ARM_WORKERS_CONSTRAINT, arms.launcher_argv binds one stream port pair per process and no concurrent-arm ladder is measured" \
      --set "frames_per_process=${frames_per_process}:protocol:${attempt_root}/plan.json settings max_steps capture_every save_mode episodes keep_episodes" \
      --set "resolution=${resolution}:protocol:${attempt_root}/plan.json settings resolution_w resolution_h" \
      --set "spp=${spp}:protocol:${attempt_root}/plan.json settings pt_spp" \
      --identity "job_id=${SLURM_JOB_ID}" --identity "attempt_id=$(basename "${attempt_root}")" --identity "shards=${SLURM_SHARDS_ON_NODE:-unknown}"
    echo "r2p_pairs sizing record exit=$? path=${sizing_path}"
  else
    echo "r2p_pairs: no sizing record (jwst-gpu-preflight on PATH: $(command -v jwst-gpu-preflight >/dev/null 2>&1 && echo yes || echo no), gpu_uuid=${gpu_uuid:-none}, gres=${gres:-none})"
  fi

  local run_start
  run_start=$(date +%s)
  echo "r2p_pairs run start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (cd "${harness_src}" && exec "${py}" -m r2p_harness.cli run --attempt "${attempt_root}") &
  local run_pid=$!

  # the probe starts at the first frame this job captures, so its warm-up excludes Kit boot and extension loading instead of sampling them (standard section 21)
  local probe_pid=""
  if command -v jwst-gpu-preflight >/dev/null 2>&1; then
    (
      while kill -0 "${run_pid}" 2>/dev/null; do
        first_frame="$(find "${attempt_root}/pairs" -name frame.json -newermt "@${run_start}" -print -quit 2>/dev/null)"
        if [[ -n "${first_frame}" ]]; then
          echo "r2p_pairs probe trigger $(date -u +%Y-%m-%dT%H:%M:%SZ) first_frame=${first_frame} seconds=${R2P_PROBE_SECONDS} warmup_s=${R2P_PROBE_WARMUP_S} out=${job_dir}/probe.json log=${job_dir}/probe.log"
          jwst-gpu-preflight probe --seconds "${R2P_PROBE_SECONDS}" --warmup-s "${R2P_PROBE_WARMUP_S}" --uuid "${gpu_uuid}" --out "${job_dir}/probe.json" > "${job_dir}/probe.log" 2>&1
          echo "r2p_pairs probe exit=$? out=${job_dir}/probe.json present=$([[ -f "${job_dir}/probe.json" ]] && echo yes || echo no)"
          exit 0
        fi
        sleep "${R2P_POLL_S}"
      done
      echo "r2p_pairs probe skipped: run ended before any frame.json newer than epoch ${run_start} appeared under ${attempt_root}/pairs"
    ) &
    probe_pid=$!
    echo "r2p_pairs probe watcher pid=${probe_pid} poll_s=${R2P_POLL_S}"
  else
    echo "r2p_pairs: jwst-gpu-preflight not on PATH; no probe.json for this job"
  fi

  wait_status "${run_pid}"
  local run_exit=$?
  echo "r2p_pairs run exit=${run_exit} elapsed_s=$(( $(date +%s) - run_start ))"

  local collect_start
  collect_start=$(date +%s)
  echo "r2p_pairs collect start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (cd "${harness_src}" && exec "${py}" -m r2p_harness.cli collect --attempt "${attempt_root}") &
  wait_status $!
  local collect_exit=$?
  echo "r2p_pairs collect exit=${collect_exit} elapsed_s=$(( $(date +%s) - collect_start ))"

  kill "${sampler_pid}" 2>/dev/null
  wait "${sampler_pid}" 2>/dev/null
  echo "r2p_pairs sampler stopped lines=$(wc -l < "${sampler_path}")"
  if [[ -n "${probe_pid}" ]]; then
    echo "r2p_pairs waiting for the probe watcher (pid ${probe_pid}) and its ${R2P_PROBE_SECONDS} s window"
    wait_status "${probe_pid}"
  fi
  # the tool writes its samples beside --out as probe.samples.json; README section 4 names probe.json.samples.json
  if [[ -f "${job_dir}/probe.samples.json" ]]; then
    mv "${job_dir}/probe.samples.json" "${job_dir}/probe.json.samples.json"
    echo "r2p_pairs probe samples renamed to ${job_dir}/probe.json.samples.json"
  fi
  if [[ -f "${job_dir}/probe.json" && -f "${sizing_path}" ]]; then
    jwst-gpu-preflight verdict --record "${sizing_path}" --probe "${job_dir}/probe.json" > "${job_dir}/verdict.log" 2>&1
    local verdict_exit=$?
    echo "r2p_pairs verdict exit=${verdict_exit} (0 GO, 3 NO_GO) record=${sizing_path} log=${job_dir}/verdict.log; the verdict sizes the batch plan and does not gate this run"
    grep "preflight verdict" "${job_dir}/verdict.log" || true
  else
    echo "r2p_pairs: no verdict (probe.json present: $([[ -f "${job_dir}/probe.json" ]] && echo yes || echo no), sizing.json present: $([[ -f "${sizing_path}" ]] && echo yes || echo no))"
  fi

  local report="${attempt_root}/exports/validation_report.json" overall="absent"
  if [[ -f "${report}" ]]; then
    overall=$("${py}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["overall"])' "${report}")
  fi
  if [[ ! -f "${job_dir}/sacct.json" ]]; then
    echo "r2p_pairs validation is provisional: ${job_dir}/sacct.json does not exist inside the job, so clean_headless_export has not evaluated the accounting; run python -m r2p_harness.cli receipt --attempt ${attempt_root} after the job ends to re-evaluate every check"
  fi
  echo "r2p_pairs done job_id=${SLURM_JOB_ID} attempt=${attempt_root} run_exit=${run_exit} collect_exit=${collect_exit} validation_overall=${overall} total_s=$(( $(date +%s) - run_start ))"
  local code="${collect_exit}"
  if [[ "${run_exit}" -ne 0 ]]; then
    code="${run_exit}"
  fi
  exec >/dev/null 2>&1
  wait "${tee_pid}" 2>/dev/null
  exit "${code}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
