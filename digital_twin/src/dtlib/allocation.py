"""Read the allocation this process was granted and assert a workload fits it. There is no submit path here by design."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

SHARD_ENV_PATH = Path(os.environ.get("DT_SHARD_ENV", "/data/shared/gpu-shard.env"))
DEVICE_QUERY_TIMEOUT_S = float(os.environ.get("DT_DEVICE_QUERY_TIMEOUT_S", "30"))
DEVICE_LISTING = re.compile(r"GPU (\d+):.*?\(UUID: (GPU-[0-9a-fA-F-]+)\)")


class AllocationError(RuntimeError):
    """Raised when the granted allocation cannot carry the configured workload."""


def read_shard_env(path: Path = SHARD_ENV_PATH) -> dict[str, str]:
    """Read the site's shard knobs, which are the authority for slice count and slice size."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip()
    return values


def resolve_device_uuids(visible: tuple[str, ...]) -> tuple[str, ...]:
    """Map granted devices to UUIDs, because the scheduler exports cgroup-local indices for a shard allocation."""
    if not visible or all(item.startswith("GPU-") for item in visible):
        return visible
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=DEVICE_QUERY_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return visible
    # ConstrainDevices puts only the granted cards in the job's cgroup, so this listing is already the grant.
    by_index = dict(DEVICE_LISTING.findall(listed.stdout))
    return tuple(by_index.get(item, item) for item in visible)


@dataclass(frozen=True)
class Allocation:
    """The slices, cores, memory and device this process actually holds."""

    job_id: str
    step_id: str
    shards: int
    slice_mib: int
    budget_mib: int
    cpus: int
    device_uuids: tuple[str, ...]
    in_allocation: bool
    source: str
    host_mib: int = 0

    @property
    def budget_gib(self) -> float:
        return self.budget_mib / 1024


def detect(environ: dict[str, str] | None = None, shard_env_path: Path = SHARD_ENV_PATH) -> Allocation:
    """Detect the granted allocation from the scheduler environment and the site shard knobs."""
    env = os.environ if environ is None else environ
    shard = read_shard_env(shard_env_path)
    slice_mib = int(shard.get("GPU_SHARD_BUDGET_MIB", "0") or 0)

    job_id = env.get("SLURM_JOB_ID", "")
    step_id = env.get("SLURM_STEP_ID", "")
    shards_raw = env.get("SLURM_SHARDS_ON_NODE", "")
    shards = int(shards_raw) if shards_raw.isdigit() else 0
    cpus_raw = env.get("SLURM_CPUS_ON_NODE", "")
    cpus = int(cpus_raw) if cpus_raw.isdigit() else os.cpu_count() or 0
    # Slurm reports the host memory grant in MiB, per node or per CPU
    per_node, per_cpu = env.get("SLURM_MEM_PER_NODE", ""), env.get("SLURM_MEM_PER_CPU", "")
    host_mib = int(per_node) if per_node.isdigit() else int(per_cpu) * cpus if per_cpu.isdigit() else 0
    source = "slurm" if job_id else "unscheduled"

    visible = env.get("CUDA_VISIBLE_DEVICES", "")
    uuids = tuple(part for part in (chunk.strip() for chunk in visible.split(",")) if part)
    if job_id:
        uuids = resolve_device_uuids(uuids)

    return Allocation(
        job_id=job_id,
        step_id=step_id,
        shards=shards,
        slice_mib=slice_mib,
        budget_mib=shards * slice_mib,
        cpus=cpus,
        device_uuids=uuids,
        in_allocation=bool(job_id),
        source=source,
        host_mib=host_mib,
    )


def budget_from_helper(helper: str = "/data/shared/bin/jwst-gpu-budget") -> str:
    """Return the site helper's own account of this job's budget, for cross-checking the detected value."""
    if not shutil.which(helper) and not Path(helper).exists():
        return "helper_absent"
    try:
        completed = subprocess.run([helper], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"helper_error:{type(exc).__name__}"
    return (completed.stdout or completed.stderr).strip().splitlines()[0] if (completed.stdout or completed.stderr).strip() else "helper_silent"


def profile_for(required_mib: int, slice_mib: int, shard_env: dict[str, str] | None = None) -> str:
    """Name the smallest JupyterHub profile whose guaranteed slices cover the requirement."""
    shard = read_shard_env() if shard_env is None else shard_env
    per_job_max = int(shard.get("GPU_SHARD_MAX_PER_JOB", "4") or 4)
    bigslice_max = int(shard.get("GPU_SHARD_BIGSLICE_MAX", "16") or 16)
    if slice_mib <= 0:
        return "unknown_slice_size"
    slices = -(-required_mib // slice_mib)
    if slices <= 2:
        return f"interactive_or_batch_{slices}_slices"
    if slices <= per_job_max:
        return f"batch_{slices}_slices"
    if slices <= bigslice_max:
        return f"bigslice_window_{slices}_slices_from_apmc5"
    return f"exceeds_bigslice_{slices}_slices"


def require(allocation: Allocation, required_mib: int, *, what: str) -> None:
    """Raise with the measured deficit when the granted budget cannot carry the workload."""
    if not allocation.in_allocation:
        raise AllocationError(
            f"{what} needs a GPU allocation and this process holds none: "
            f"required_mib={required_mib} job_id=absent. Start the notebook from a JupyterHub batch profile."
        )
    if allocation.budget_mib < required_mib:
        deficit = required_mib - allocation.budget_mib
        raise AllocationError(
            f"{what} does not fit the granted allocation: "
            f"required_mib={required_mib} granted_mib={allocation.budget_mib} deficit_mib={deficit} "
            f"shards={allocation.shards} slice_mib={allocation.slice_mib} "
            f"covered_by={profile_for(required_mib, allocation.slice_mib)}. "
            "Restart under a larger profile rather than reducing the workload."
        )


def require_host(allocation: Allocation, required_mib: int, *, what: str) -> None:
    """Raise with the measured deficit when the granted host memory cannot carry the workload."""
    if not allocation.in_allocation or allocation.host_mib <= 0:
        raise AllocationError(
            f"{what} needs a host memory grant this process cannot read: required_mib={required_mib} "
            f"job_id={allocation.job_id or 'absent'} host_mib={allocation.host_mib}. Submit with --mem."
        )
    if allocation.host_mib < required_mib:
        raise AllocationError(
            f"{what} does not fit the granted host memory: required_mib={required_mib} granted_mib={allocation.host_mib} "
            f"deficit_mib={required_mib - allocation.host_mib} cpus={allocation.cpus}. Restart with a larger --mem rather than reducing the workload."
        )
