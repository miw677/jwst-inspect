#!/usr/bin/env bash
#SBATCH --job-name=g3-08-r2p-pairs
#SBATCH --partition=batch
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@60
#SBATCH --output=/data/scratch/%u/r2p_pairs_%j.log
# We run every arm of a planned R2P attempt inside one allocation, then collect the exports in it, or leave the collect to a cpu-partition job with R2P_COLLECT_IN_JOB=0 (README section 9).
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

# We read the allocated TRES list out of scontrol show job output, the value of AllocTRES=.
parse_scontrol_alloc_tres() {
  sed -n 's/^ *AllocTRES=\([^ ]*\).*/\1/p' | head -1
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

# We print one item per line of a Slurm GRES or TRES list, splitting on commas and newlines outside parentheses so a socket suffix such as (S:0,1) stays with its entry.
split_gres_list() {
  local text="$1" current="" ch="" depth=0 i=0
  for (( i = 0; i < ${#text}; i++ )); do
    ch="${text:i:1}"
    case "${ch}" in
      "(") depth=$(( depth + 1 )); current+="${ch}" ;;
      ")") depth=$(( depth - 1 )); current+="${ch}" ;;
      ","|$'\n')
        if (( depth > 0 )); then
          current+="${ch}"
        else
          [[ -n "${current}" ]] && printf '%s\n' "${current}"
          current=""
        fi
        ;;
      *) current+="${ch}" ;;
    esac
  done
  [[ -n "${current}" ]] && printf '%s\n' "${current}"
  return 0
}

# We print three lines: the node GRES entry whose shard type matches the job's own gres/shard:<type>=<n> allocation, the allocated count, and an empty reason; any part we cannot establish prints unknown and the reason says why.
select_gres_entry() {
  local node_gres="$1" alloc_tres="$2" item="" entry="" shard_type="" count=""
  # the reason quotes both lists with newlines joined by semicolons, so a multi-line sinfo or sacct read never moves the lines after it
  local node_gres_flat="${node_gres//$'\n'/;}" alloc_tres_flat="${alloc_tres//$'\n'/;}"
  local pattern='^gres/shard:([^=:]+)=([0-9]+)$'
  local typed=() matches=()
  while IFS= read -r item; do
    [[ "${item}" =~ ${pattern} ]] && typed+=("${item}")
  done < <(split_gres_list "${alloc_tres}")
  if (( ${#typed[@]} != 1 )); then
    printf '%s\n' unknown unknown "AllocTRES '${alloc_tres_flat}' holds ${#typed[@]} typed gres/shard:<type>=<n> items (${typed[*]:-none}), expected exactly 1"
    return 0
  fi
  [[ "${typed[0]}" =~ ${pattern} ]]
  shard_type="${BASH_REMATCH[1]}"
  count="${BASH_REMATCH[2]}"
  while IFS= read -r entry; do
    [[ "${entry}" == "shard:${shard_type}:"* ]] && matches+=("${entry}")
  done < <(split_gres_list "${node_gres}" | LC_ALL=C sort -u)
  if (( ${#matches[@]} != 1 )); then
    printf '%s\n' unknown "${count}" "node GRES list '${node_gres_flat}' holds ${#matches[@]} distinct shard:${shard_type}: entries (${matches[*]:-none}) for the allocation ${typed[0]}, expected exactly 1"
    return 0
  fi
  printf '%s\n' "${matches[0]}" "${count}" ""
  return 0
}

# We read a job's node GRES list and AllocTRES and print select_gres_entry's three lines, then the AllocTRES read on one line and the tool that supplied it, logging the reads on stderr.
allocation_gres() {
  local job_id="$1" node="$2" node_gres="" alloc_tres="" alloc_source="sacct" sinfo_exit=0 sacct_exit=0
  local sinfo_args=(-h -o %G)
  if [[ -n "${node}" ]]; then
    sinfo_args+=(-n "${node}")
  fi
  node_gres="$(sinfo "${sinfo_args[@]}" 2>/dev/null)"
  sinfo_exit=$?
  alloc_tres="$(sacct -j "${job_id}" -X -n -P -o AllocTRES 2>/dev/null)"
  sacct_exit=$?
  # accounting can lag a job's start (job 11207 read an empty row three times in its first second), so the controller's own AllocTRES stands in until the row lands
  if [[ -z "${alloc_tres//[[:space:]]/}" ]]; then
    alloc_source="scontrol"
    alloc_tres="$(scontrol show job "${job_id}" 2>/dev/null | parse_scontrol_alloc_tres)"
  fi
  # select_gres_entry splits the raw reads on newlines; the log line and the AllocTRES field we hand back carry them joined by semicolons so each stays one line
  local node_gres_flat="${node_gres//$'\n'/;}" alloc_tres_flat="${alloc_tres//$'\n'/;}"
  echo "r2p_pairs gres read job_id=${job_id} node=${node:-unset} sinfo_exit=${sinfo_exit} sacct_exit=${sacct_exit} alloc_source=${alloc_source} alloc_tres=${alloc_tres_flat:-empty} node_gres=${node_gres_flat:-empty}" >&2
  select_gres_entry "${node_gres}" "${alloc_tres}"
  printf '%s\n' "${alloc_tres_flat}" "${alloc_source}"
}

# We read the sizing inputs, the planned base root and the plan's sealed launch mode and worker count from plan.json with the harness itself and print them one per line: frames per process, resolution, samples per pixel, base root, base root source, launch mode, workers; the planned survey pin, condition flags, dimensions and every sealed knob go to stderr for the job log, and an environment that sets a sealed knob to another value is refused as cli run refuses it.
plan_inputs() {
  local py="$1" harness_src="$2" plan_path="$3"
  (cd "${harness_src}" && "${py}" -B - "${plan_path}" <<'EOF'
import contextlib, json, sys
from r2p_harness import arms, base, pairs
plan_path = sys.argv[1]
try:
    with open(plan_path, encoding="utf-8") as handle:
        plan = json.load(handle)
    settings = plan["settings"]
    block = arms.plan_base(plan, ("root", "root_source", "save_intervals", pairs.CONDITIONS_KEY, pairs.DIMENSIONS_KEY))
    # expected_frame_pairs prints its own evidence line, which belongs in the job log and not among the values read back
    with contextlib.redirect_stdout(sys.stderr):
        frames = arms.expected_frame_pairs(plan)
    conditions = block[pairs.CONDITIONS_KEY]
    survey = conditions[base.SURVEY_MODE_FIELD]
    # the planned survey pin and condition flags go to the job log beside the base root, so the log names the navigation and conditions every arm flies
    print(f"r2p_pairs planned {base.SURVEY_MODE_FIELD}={survey['value']} route={survey['route']} condition_argv={base.condition_argv(conditions)} non_neutral={conditions['non_neutral']} dimensions_non_neutral={block[pairs.DIMENSIONS_KEY]['non_neutral']}", file=sys.stderr, flush=True)
    # cli run takes the same sealed knobs from plan.json, so the job log and the sizing record name the mode and worker count the arms fly
    with contextlib.redirect_stdout(sys.stderr), arms.plan_knobs(plan) as sealed:
        mode, workers = arms.launch_mode(), arms.arm_workers()
    print(f"r2p_pairs planned knobs {({name: entry['planned'] for name, entry in sealed.items()})}", file=sys.stderr, flush=True)
    values = (frames, f"{settings['resolution_w']}x{settings['resolution_h']}", settings["pt_spp"], block["root"], block["root_source"], mode, workers)
except (OSError, ValueError, KeyError, TypeError) as exc:
    print(f"r2p_pairs plan inputs refused plan={plan_path}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    sys.exit(3)
print("\n".join(str(value) for value in values), flush=True)
EOF
  )
}

# We print the line a job with R2P_COLLECT_IN_JOB=0 writes instead of collecting, naming the exact collect and receipt commands for the cpu partition.
collect_deferred_line() {
  local job_id="$1" harness_src="$2" py="$3" attempt_root="$4"
  echo "r2p_pairs collect deferred R2P_COLLECT_IN_JOB=0: this job ends after the arms, the probe and the verdict, so no GPU slice waits on the host-only collect; after job ${job_id} has ended run on the cpu partition (no --gres): cd ${harness_src} && R2P_ATTEMPT_LOCK=1 ${py} -m r2p_harness.cli collect --attempt ${attempt_root}; R2P_ATTEMPT_LOCK=1 ${py} -m r2p_harness.cli receipt --attempt ${attempt_root} (for example inside sbatch -p cpu --dependency=afterany:${job_id} --wrap, with CPUs, memory and time sized for the attempt, README section 9); a submitter may already have queued that job (G01's step 7d records one per attempt in its jobs file), so check squeue first, and with R2P_ATTEMPT_LOCK=1 a second collect refuses while one holds the attempt"
}

# We print the validation verdict the done line reports: deferred when this job left the collect to a later job, whatever an earlier collect left under exports/, else the report's overall, or absent without a report.
report_overall() {
  local collect_exit="$1" report="$2" py="$3"
  if [[ "${collect_exit}" == deferred ]]; then
    echo deferred
  elif [[ -f "${report}" ]]; then
    "${py}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["overall"])' "${report}"
  else
    echo absent
  fi
}

# We print the job's exit code: the run's own when it failed or when the collect was deferred, never a collect that did not happen, otherwise the collect's.
job_exit_code() {
  local run_exit="$1" collect_exit="$2"
  if [[ "${collect_exit}" == deferred || "${run_exit}" -ne 0 ]]; then
    echo "${run_exit}"
  else
    echo "${collect_exit}"
  fi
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
  R2P_GPU_SAMPLE_S="${R2P_GPU_SAMPLE_S:-1}"
  R2P_PROBE_SECONDS="${R2P_PROBE_SECONDS:-300}"
  R2P_PROBE_WARMUP_S="${R2P_PROBE_WARMUP_S:-60}"
  R2P_POLL_S="${R2P_POLL_S:-10}"
  export R2P_ISAACLAB_ROOT R2P_GPU_SAMPLE_S R2P_PROBE_SECONDS R2P_PROBE_WARMUP_S R2P_POLL_S
  # 1 runs cli collect in this job after the arms; 0 ends the job after the arms and leaves collect and receipt to a cpu-partition job, because collect runs no GPU work and slices held 60 minutes without GPU work are reclaimed (job 27570); only this script reads it and it never exports it: sbatch's default --export=ALL passes a submitted value on to cli run and the Kit processes, none of which reads or records it, so neither plan.json nor any arm record names it
  R2P_COLLECT_IN_JOB="${R2P_COLLECT_IN_JOB:-1}"
  if [[ "${R2P_COLLECT_IN_JOB}" != 0 && "${R2P_COLLECT_IN_JOB}" != 1 ]]; then
    echo "r2p_pairs refuses R2P_COLLECT_IN_JOB='${R2P_COLLECT_IN_JOB}': expected 1 (collect in this job, the documented default) or 0 (defer collect and receipt to a cpu-partition job); nothing was written"
    exit 64
  fi
  # plan.json names the base root and cli run's base gate refuses any other, so we neither default nor export R2P_BASE_ROOT here
  local py="${R2P_ISAACLAB_ROOT}/env_isaaclab/bin/python"
  local job_dir="${attempt_root}/job"
  local harness_src
  harness_src="$(resolve_harness_src)" || exit 64
  mkdir -p "${job_dir}"

  # every line below also lands under the attempt root, so a reviewer given only the root finds the budget, the GPU identity and the exit codes
  local job_log="${job_dir}/r2p_pairs.log"
  # Slurm signals every process of the step at the limit or on preemption; tee ignores it, so the run's and collect's closing lines still reach the log
  exec > >(trap '' TERM INT; exec tee -a "${job_log}") 2>&1
  local tee_pid=$!

  if [[ ! -x "${py}" ]]; then
    echo "r2p_pairs: interpreter ${py} is not executable; set R2P_ISAACLAB_ROOT"
    exit 64
  fi

  trap 'echo "r2p_pairs received USR1 at $(date -u +%Y-%m-%dT%H:%M:%SZ): the time limit is near; arms in flight continue until the scheduler ends the job"' USR1

  echo "r2p_pairs start job_id=${SLURM_JOB_ID} partition=${SLURM_JOB_PARTITION:-unknown} shards=${SLURM_SHARDS_ON_NODE:-unknown} cpus=${SLURM_CPUS_PER_TASK:-unknown} cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset} attempt=${attempt_root} harness_src=${harness_src} python=${py} log=${job_log}"

  # the planned base root and the sizing inputs come from plan.json through the harness, so the job prints the base the plan was validated against
  local plan_text="" plan_exit=0 frames_per_process="" resolution="" spp="" planned_base_root="" planned_base_source="" planned_mode="" planned_workers=""
  local plan_fields=()
  plan_text="$(plan_inputs "${py}" "${harness_src}" "${attempt_root}/plan.json")"
  plan_exit=$?
  mapfile -t plan_fields <<< "${plan_text}"
  frames_per_process="${plan_fields[0]:-}"
  resolution="${plan_fields[1]:-}"
  spp="${plan_fields[2]:-}"
  planned_base_root="${plan_fields[3]:-}"
  planned_base_source="${plan_fields[4]:-}"
  planned_mode="${plan_fields[5]:-}"
  planned_workers="${plan_fields[6]:-}"
  echo "r2p_pairs planned base_root=${planned_base_root:-unknown} source=${planned_base_source:-unknown} launch_mode=${planned_mode:-unknown} workers=${planned_workers:-unknown} plan_inputs_exit=${plan_exit} job_env_R2P_BASE_ROOT=${R2P_BASE_ROOT:-unset} job_env_R2P_LAUNCH_MODE=${R2P_LAUNCH_MODE:-unset} job_env_R2P_ARM_WORKERS=${R2P_ARM_WORKERS:-unset}; cli run resolves the base root again, takes the launch mode, worker count and every other argv-shaping knob from plan.json, and refuses a root or a set knob that differs from the plan"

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

  # the sizing record names the node GRES entry of this job's own shard type and the allocated count, never the whole node list (change plan D10)
  local gres_text="" alloc_shards="" gres_reason="" alloc_tres="" alloc_source=""
  local gres_fields=()
  gres_text="$(allocation_gres "${SLURM_JOB_ID}" "${SLURMD_NODENAME:-}")"
  mapfile -t gres_fields <<< "${gres_text}"
  gres="${gres_fields[0]:-unknown}"
  alloc_shards="${gres_fields[1]:-unknown}"
  gres_reason="${gres_fields[2]:-}"
  alloc_tres="${gres_fields[3]:-}"
  alloc_source="${gres_fields[4]:-unknown}"
  echo "r2p_pairs gres entry=${gres} allocated_shards=${alloc_shards} alloc_tres=${alloc_tres:-empty} alloc_source=${alloc_source} slurm_shards_on_node=${SLURM_SHARDS_ON_NODE:-unset}"
  if [[ -n "${gres_reason}" ]]; then
    echo "r2p_pairs gres unknown in part: ${gres_reason}; the sizing record carries gres=${gres} shards=${alloc_shards}"
  fi

  # per-process and device sampler in the probe-script format: "T <epoch>", then "<pid>, <MiB>" rows, then "<util> %, <MiB> MiB", then "E <corrected>, <uncorrected>" volatile ECC counts as each heartbeat's memory record (README section 4 names the file)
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
      echo "E $(nvidia-smi --query-gpu=ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv,noheader)"
      sleep "${R2P_GPU_SAMPLE_S}"
    done
  ) >> "${sampler_path}" 2>&1 &
  local sampler_pid=$!
  echo "r2p_pairs sampler pid=${sampler_pid} path=${sampler_path} cadence_s=${R2P_GPU_SAMPLE_S}"

  # sizing record for the preflight verdict: workers and the render settings of plan.json, every value with its source (standard section 21)
  local sizing_path="${job_dir}/sizing.json"
  echo "r2p_pairs sizing inputs frames_per_process=${frames_per_process:-unknown} resolution=${resolution:-unknown} spp=${spp:-unknown} workers=${planned_workers:-unknown} launch_mode=${planned_mode:-unknown} gpu_uuid=${gpu_uuid:-unknown} gres=${gres} shards=${alloc_shards} plan_inputs_exit=${plan_exit}"
  # the worker count is the member's knob choice, not a protocol value: it is sourced from a measured worker ladder only when R2P_WORKERS_LADDER_RECORD names one, and otherwise recorded as unmeasured
  local workers_set=""
  if [[ -n "${R2P_WORKERS_LADDER_RECORD:-}" && -f "${R2P_WORKERS_LADDER_RECORD}" ]]; then
    workers_set="workers=${planned_workers}:prior_probe:${R2P_WORKERS_LADDER_RECORD}"
  else
    workers_set="workers=${planned_workers}:derived:${attempt_root}/plan.json knob_snapshot R2P_ARM_WORKERS consumed by cli.ARM_WORKERS_CODE_PATH in launch mode ${planned_mode}; unmeasured, no worker ladder exists (harness README sections 9 and 12) and Slurm job 26431 flew two viz_kit workers one at a time"
  fi
  echo "r2p_pairs sizing workers source: ${workers_set} R2P_WORKERS_LADDER_RECORD=${R2P_WORKERS_LADDER_RECORD:-unset}"
  if command -v jwst-gpu-preflight >/dev/null 2>&1 && [[ -n "${gpu_uuid}" && -n "${gres}" && "${frames_per_process}" =~ ^[0-9]+$ && "${planned_workers}" =~ ^[0-9]+$ ]]; then
    jwst-gpu-preflight record --workload render --out "${sizing_path}" --uuid "${gpu_uuid}" --gres "${gres}" \
      --set "${workers_set}" \
      --set "frames_per_process=${frames_per_process}:protocol:${attempt_root}/plan.json settings max_steps capture_every save_mode episodes and base save_intervals through arms.expected_frame_pairs" \
      --set "resolution=${resolution}:protocol:${attempt_root}/plan.json settings resolution_w resolution_h" \
      --set "spp=${spp}:protocol:${attempt_root}/plan.json settings pt_spp" \
      --identity "job_id=${SLURM_JOB_ID}" --identity "attempt_id=$(basename "${attempt_root}")" --identity "shards=${alloc_shards}"
    echo "r2p_pairs sizing record exit=$? path=${sizing_path}"
  else
    echo "r2p_pairs: no sizing record (jwst-gpu-preflight on PATH: $(command -v jwst-gpu-preflight >/dev/null 2>&1 && echo yes || echo no), gpu_uuid=${gpu_uuid:-none}, gres=${gres}, frames_per_process=${frames_per_process:-none}, workers=${planned_workers:-none}, plan_inputs_exit=${plan_exit})"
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

  local collect_start collect_exit="deferred"
  if [[ "${R2P_COLLECT_IN_JOB}" == 1 ]]; then
    collect_start=$(date +%s)
    echo "r2p_pairs collect start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    (cd "${harness_src}" && exec "${py}" -m r2p_harness.cli collect --attempt "${attempt_root}") &
    wait_status $!
    collect_exit=$?
    echo "r2p_pairs collect exit=${collect_exit} elapsed_s=$(( $(date +%s) - collect_start ))"
  else
    collect_deferred_line "${SLURM_JOB_ID}" "${harness_src}" "${py}" "${attempt_root}"
  fi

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

  local report="${attempt_root}/exports/validation_report.json" overall
  # a report already under exports/ belongs to an earlier collect, not to the arms this job flew, so a deferred collect reports deferred
  overall="$(report_overall "${collect_exit}" "${report}" "${py}")"
  if [[ "${collect_exit}" != deferred && ! -f "${job_dir}/sacct.json" ]]; then
    echo "r2p_pairs validation is provisional: ${job_dir}/sacct.json does not exist inside the job, so clean_headless_export has not evaluated the accounting; run python -m r2p_harness.cli receipt --attempt ${attempt_root} after the job ends to re-evaluate every check"
  fi
  echo "r2p_pairs done job_id=${SLURM_JOB_ID} attempt=${attempt_root} run_exit=${run_exit} collect_exit=${collect_exit} validation_overall=${overall} total_s=$(( $(date +%s) - run_start ))"
  local code
  code="$(job_exit_code "${run_exit}" "${collect_exit}")"
  exec >/dev/null 2>&1
  wait "${tee_pid}" 2>/dev/null
  exit "${code}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
