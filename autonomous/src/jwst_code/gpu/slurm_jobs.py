"""Submit and observe owned Slurm jobs; never import Dashboard, Isaac or learning algorithms."""
from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from autonomous.evaluation.artifact_io import atomic_json, read_json
from gpu.gpu_limits import account_limits, validate_resources

TERMINAL = {
    "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
}

def run_command(argv, *, execute=None, **kwargs):
    """Run a checked command with captured text and a timeout; allow a backend transport override."""
    transport = subprocess.run if execute is None else execute
    return transport(argv, check=True, capture_output=True, text=True, timeout=20, **kwargs)


def _slurm_seconds(value):
    """Read Slurm's D-HH:MM:SS or HH:MM:SS duration without treating unavailable values as zero."""
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})", value)
    if not match:
        raise ValueError("Unrecognized Slurm allocation duration: " + value)
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def current_user():
    """Resolve the OS account name used for API ownership and scheduler checks."""
    if sys.platform == "linux":
        import pwd

        return pwd.getpwuid(os.getuid()).pw_name
    return getpass.getuser()


def clean_job_environment():
    # A GPU submission from the CPU API must not inherit the CPU allocation,
    # its job ID, or a caller's SBATCH/SRUN resource overrides.
    """Drop inherited Slurm allocation/resource overrides and GPU visibility/budget values."""
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "SBATCH_", "SRUN_", "GPU_PLAN_"))
        and k
        not in {
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "JWST_GPU_MEM_BUDGET_GB",
            "JWST_GPU_MEM_FRACTION",
            "JWST_GPU_WORKERS",
        }
    }


class SlurmJobs:
    """Common scheduler transport, allocation checks and worker lifecycle."""

    def __init__(self, root, project, *, execute=subprocess.run):
        """Bind project/output roots and an injectable scheduler command transport."""
        self.root = Path(root).resolve()
        self.project = Path(project).resolve()
        self.execute = execute
        self.allocation = None


    def enable_existing_allocation(self):
        """Reuse only a running GPU allocation verified by Slurm, never a CPU API allocation or guessed GPU ID."""
        job_id = os.environ.get("SLURM_JOB_ID", "")
        if not job_id or os.environ.get("SLURM_JOB_PARTITION") == "cpu":
            return
        if not job_id.isdigit():
            raise ValueError("Invalid current Slurm job ID")
        text = self._execute_command(["scontrol", "show", "job", job_id, "--oneliner"]).stdout
        if "JobState=RUNNING" not in text:
            raise ValueError("Current Slurm allocation is not running")
        user = re.search(r"\bUserId=([^ (]+)", text)
        if user is None or user.group(1) != current_user():
            raise ValueError("Current allocation is not owned by this user")
        allocated = re.search(r"\bAllocTRES=(\S+)", text)
        shards = re.search(r"(?:^|,)gres/shard=(\d+)(?:,|$)", allocated.group(1)) if allocated else None
        if shards is None:
            raise ValueError("Current allocation has no verified GPU shard budget")
        limit = re.search(r"\bTimeLimit=(\S+)", text)
        elapsed = re.search(r"\bRunTime=(\S+)", text)
        remaining = None
        if limit and limit.group(1) not in ("UNLIMITED", "INFINITE") and elapsed:
            remaining = max(0, _slurm_seconds(limit.group(1)) - _slurm_seconds(elapsed.group(1)))
        self.allocation = {"job_id": job_id, "slices": int(shards.group(1)), "remaining_seconds": remaining}


    def validate_allocation(self, slices, minutes):
        """Reject an undersized existing allocation before creating a task or launching a worker."""
        if not self.allocation:
            return
        if slices > self.allocation["slices"]:
            raise ValueError(f"Requested {slices} slices but current allocation has {self.allocation['slices']}")
        remaining = self.allocation["remaining_seconds"]
        if remaining is not None and minutes * 60 > remaining:
            raise ValueError("Requested/estimated time exceeds the current allocation's remaining time")


    def submit_gpu(self, command, *, env, record, log_path, slices, minutes, persist=None, preparation=None):
        """Submit through automatic preparation when needed, or reuse a verified allocation."""
        partition = next((value.split('=', 1)[1] for value in command if value.startswith('--partition=')), 'batch')
        preparing = preparation is not None and partition == 'batch' and self.needs_plan() and not self.allocation
        self.validate_request(partition, slices, 1 if preparing else minutes)
        if not self.allocation:
            if preparing:
                directory = Path(log_path).parent / 'gpu'
                directory.mkdir(exist_ok=True)
                path = directory / 'request.json'
                request = {**preparation, 'root': str(self.root), 'project': str(self.project),
                           'slices': slices, 'minutes': minutes, 'manual_plan': os.environ.get('JWST_GPU_PLAN', '')}
                atomic_json(path, request)
                record.update(gpu_request=str(path), gpu_status=str(directory / 'status.json'))
                if persist:
                    persist()
                # The coordinator is CPU-only; its lane is `cpu` unless the operator names another with
                # JWST_BC_COORDINATOR_PARTITION (e.g. `interactive`, which the site offers for CPU-only jobs).
                coordinator_partition = os.environ.get('JWST_BC_COORDINATOR_PARTITION', 'cpu')
                maximum = self.limits()['partitions'].get(coordinator_partition, {}).get('max_wall_minutes')
                # A blanket extra day can prevent even a short task fitting before scheduled maintenance.
                # Bound queue/profiling allowance to one hour per requested stage; GPU time stays unchanged.
                stages = (json.loads(Path(preparation['request_path']).read_text()).get('stages', [])
                          if preparation.get('kind') == 'learning' else ['flight'])
                coordinator_minutes = minutes + 60 * max(1, len(stages))
                if maximum:
                    coordinator_minutes = min(coordinator_minutes, maximum)
                command = self.job_command('jwst-gpu-prepare', partition=coordinator_partition, slices=0,
                    minutes=coordinator_minutes, log_path=Path(log_path),
                    script=self.project / 'sbatch/run_gpu.sh', arguments=('coordinate', str(path)), cpus=1, memory_gib=2)
                env = {**env, 'INSPECTION_ROOT': str(self.project)}
            return run_command(command, execute=self.execute, env=env, cwd=str(self.project))
        allocation = self.allocation
        self.validate_allocation(slices, minutes)
        index = next(i for i, value in enumerate(command)
                     if not value.startswith("-") and value.endswith((".sbatch", ".sh")))
        worker = ["bash", *command[index:]]
        # Preserve awarded visibility and Slurm identity, without copying SBATCH/SRUN overrides.
        inherited = {key: value for key, value in os.environ.items()
                     if key.startswith("SLURM_") or key in (
                         "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                         "JWST_GPU_MEM_BUDGET_GB", "JWST_GPU_MEM_FRACTION")}
        record.update(job_id=allocation["job_id"], state="running", owns_allocation=False, allocation=dict(allocation))
        if persist:
            persist()
        print(f"Using GPU allocation {allocation['job_id']}: {allocation['slices']} awarded slices, {slices} requested. "
              f"Worker log: {log_path}", flush=True)
        try:
            self._run_allocated(worker, {**env, **inherited}, Path(log_path))
        except KeyboardInterrupt:
            record.update(state="interrupted", error="Foreground allocated worker was interrupted")
            if persist:
                persist()
            raise
        return SimpleNamespace(stdout=allocation["job_id"], stderr="", inline=True)


    def _run_allocated(self, command, env, log_path):
        """Keep the allocated CLI in the foreground, print durable progress and retain the complete worker log."""
        previous = None
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=str(self.project), env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=os.name != "nt")
            try:
                while process.poll() is None:
                    progress = {name: read_json(log_path.parent / name) for name in (
                        "progress.json", "metrics/status.json", "metrics/stream.json")}
                    value = json.dumps(progress, sort_keys=True)
                    if value != previous:
                        print(value, flush=True)
                        previous = value
                    time.sleep(3)
            except KeyboardInterrupt:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGINT)
                else:
                    process.send_signal(signal.SIGINT)
                process.wait()
                raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, stderr=f"See {log_path}")


    def capabilities(self):
        """Report scheduler availability without starting a worker."""
        return {"slurm": os.name != "nt" and shutil.which("sbatch") is not None}

    def limits(self):
        """Read this account's effective policy on each new request rather than cache stale grants."""
        return account_limits(current_user())

    def validate_request(self, partition, slices, minutes, pool=None):
        """Apply account and borrowed-allocation checks shared by every user-facing entry."""
        validate_resources(self.limits(), partition=partition, slices=slices, minutes=minutes, pool=pool)
        self.validate_allocation(slices, minutes)

    @staticmethod
    def needs_plan():
        """Detect the site's checker or an explicit measured-plan request without invoking a workload."""
        return bool(shutil.which('jwst-gpu-plan') or os.environ.get('JWST_GPU_PLAN'))

    def job_command(self, name, *, partition, slices, minutes, log_path, script, arguments=(),
                    comment=None, cpus=8, memory_gib=32, pool=None):
        """Build one validated argument vector for CPU preparation, measurements or production workers.

        `pool` (e.g. `admin`) requests slices of a reserved card through the account's published grant; the
        scheduler types a plain `shard:N` request onto the shared card.
        """
        limits = self.limits()
        validate_resources(limits, partition=partition, slices=slices, minutes=minutes, pool=pool)
        self.validate_allocation(slices, minutes)
        allowed = limits['partitions'].get(partition, {})
        if allowed.get('max_cpus_per_job'):
            cpus = min(cpus, allowed['max_cpus_per_job'])
        if allowed.get('max_memory_gib_per_job'):
            memory_gib = min(memory_gib, allowed['max_memory_gib_per_job'])
        command = ['sbatch', '--parsable', '--job-name=' + name, '--partition=' + partition,
                   '--cpus-per-task=' + str(cpus), '--mem=' + str(memory_gib) + 'G', '--time=' + str(minutes),
                   '--signal=B:USR1@60' if (partition == 'cpu' or not slices) and Path(script).name == 'run_gpu.sh'
                   else '--signal=USR1@60',
                   '--output=' + str(log_path)]
        if slices:
            command.append('--gres=shard:' + (pool + ':' if pool and pool != 'user' else '') + str(slices))
        if comment:
            command.append('--comment=' + comment)
        # JWST_JOB_NOTE (operator setting, 2026-11-03): free text stored in the job's Extra field for whoever reads the
        # job record before acting on it (`scontrol show job`); Slurm keeps it verbatim. Unset, nothing is added.
        note = os.environ.get('JWST_JOB_NOTE', '').strip()
        if note:
            command.append('--extra=' + note)
        # JWST_JOB_QOS (operator setting, 2026-11-04): the QOS every job is submitted under (`--qos`), e.g. `interactive`,
        # which the site weights above `normal`. The CLI strips SBATCH_* from the environment it hands the scheduler, so
        # the shell's own SBATCH_QOS cannot do this. Unset, the partition's default QOS applies as before. The
        # qualification tool reads the same setting (`qualify/slurm.py` `job_qos`).
        qos = os.environ.get('JWST_JOB_QOS', '').strip()
        if qos:
            command.append('--qos=' + qos)
        return [*command, str(script), *map(str, arguments)]

    def submit_recorded(self, command, env, path):
        """Persist intent before submission and retain ambiguous outcomes instead of silently retrying."""
        path = Path(path)
        if path.exists():
            raise RuntimeError(f'Job submission already recorded at {path}; inspect it before retrying')
        record = {'state': 'submitting', 'job_id': None, 'command': command, 'created_at': time.time()}
        atomic_json(path, record)
        try:
            result = self._execute_command(command, env=env, cwd=str(self.project))
            job_id = result.stdout.strip().split(';')[0]
            if not re.fullmatch(r'\d+', job_id):
                raise RuntimeError('Slurm returned no unambiguous job ID')
            record.update(state='queued', job_id=job_id)
        except subprocess.CalledProcessError as exc:
            record.update(state='rejected', error=(exc.stderr or str(exc)).strip())
            raise
        except BaseException as exc:
            record.update(state='submission_unknown', error=str(exc))
            raise
        finally:
            atomic_json(path, record)
        return job_id

    def cancel_job(self, job_id, *, signal_name=None):
        """Signal or cancel an owned child allocation after checking the scheduler's current owner."""
        if not re.fullmatch(r'\d+', str(job_id)):
            raise ValueError('Invalid Slurm job ID')
        record = self._execute_command(['scontrol', 'show', 'job', str(job_id), '--oneliner']).stdout
        owner = re.search(r'\bUserId=([^ (]+)', record)
        if owner is None or owner[1] != current_user():
            raise ValueError('Cannot cancel a GPU job whose current ownership is unverified')
        command = ['scancel']
        if signal_name:
            command += ['--signal=' + signal_name, '--full']
        self._execute_command([*command, str(job_id)])

    def request_preparation_stop(self, record):
        """Ask the coordinator to stop owned children; borrowed allocations never enter this path."""
        path = record.get('gpu_request')
        if not path:
            return False
        atomic_json(Path(path).parent / 'cancel.json', {'requested_at': time.time()})
        if record.get('job_id'):
            self.cancel_pending(record['job_id'])
        return True


    def partition_time_limit(self, partition):
        """Read MaxTime in minutes; zero is unlimited and None means the limit could not be checked."""
        try:
            result = self._execute_command(["scontrol", "show", "partition", partition, "--oneliner"],
                                           env=clean_job_environment(), cwd=str(self.project))
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        match = re.search(r"\bMaxTime=(\S+)", result.stdout)
        if not match:
            return None
        value = match[1]
        if value in ("UNLIMITED", "INFINITE"):
            return 0
        match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})", value)
        if not match:
            return None
        days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
        return days * 1440 + hours * 60 + minutes + (seconds > 0)


    def query_job(self, job_id):
        """Read a flight's accounting state, treating an absent record as still pending."""
        result = self._execute_command(["sacct", "-X", "-n", "-P", "-j", job_id, "--format=JobIDRaw,State"])
        states = [
            line.split("|")[1].split()[0].split("+")[0]
            for line in result.stdout.splitlines()
            if line.startswith(job_id + "|")
        ]
        return states[0] if states else "PENDING"


    def cancel_pending(self, job_id):
        """Cancel only a still-pending flight job; running workers receive file-based stop requests."""
        self._execute_command(["scancel", "--state=PENDING", job_id])


    def _execute_command(self, argv, **kwargs):
        """Apply the common timeout/check/output contract through this backend's transport."""
        return run_command(argv, execute=self.execute, **kwargs)

