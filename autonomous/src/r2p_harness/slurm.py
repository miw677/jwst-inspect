"""We read the scheduler allocation around us, pin and sample the granted GPU by UUID in the probe-script format, and fetch the accounting rows that prove what ran."""

from __future__ import annotations

import datetime
import getpass
import os
import re
import shutil
import signal
import socket
import subprocess
from pathlib import Path

import numpy as np  # median and percentile over the utilization samples

from r2p_harness import pairs
from r2p_harness.knobs import knob_float

# README section 6: the exact sacct field list, confirmed on job 10138 (agent2.md, question set 5, section 5).
SACCT_FIELDS = (
    "JobID", "JobName", "Partition", "QOS", "State", "ExitCode", "DerivedExitCode", "Submit", "Start", "End", "Elapsed",
    "ElapsedRaw", "Timelimit", "AllocTRES", "ReqTRES", "NCPUS", "ReqMem", "NodeList", "WorkDir", "SubmitLine", "MaxRSS",
    "TotalCPU", "TRESUsageInMax",
)
GPU_QUERY_FIELDS = ("uuid", "name", "memory.total", "driver_version")
# agent2.md (question set 5, scheduler) section 6: the compute-apps and device queries the probe sampler files were written with.
COMPUTE_APPS_QUERY = "pid,used_memory"
DEVICE_QUERY = "utilization.gpu,memory.used"
# standard section 17: the ECC state read inside the grant around every arm and at the start and end of cli run, the query verified in Slurm job 26427 on one shard, which printed "GPU-..., Enabled, 0, 0, 0, No, No"
ECC_QUERY_FIELDS = ("uuid", "ecc.mode.current", "ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total", "remapped_rows.uncorrectable", "remapped_rows.pending", "remapped_rows.failure")
ECC_KEYS = ("uuid", "mode", "corrected_volatile", "uncorrected_volatile", "remapped_uncorrectable", "remapped_pending", "remapped_failure")
ECC_COUNT_KEYS = ("corrected_volatile", "uncorrected_volatile", "remapped_uncorrectable")
# a rise of these two between snapshots means outputs written in that window may be corrupt; a corrected rise means ECC did its job and is recorded only
ECC_RISING_KEYS = ("uncorrected_volatile", "remapped_uncorrectable")
ECC_MODE_ENABLED = "Enabled"
# the remap flags nvidia-smi prints Yes for: a pending remap needs a GPU reset, an administrator action, and a failed remap leaves a bad row in use, so no arm may launch or be accepted on such a card
ECC_REMAP_FLAG_KEYS = ("remapped_pending", "remapped_failure")
ECC_FLAG_SET = "Yes"
# the volatile counts the sampler adds to every heartbeat row, after an E marker so older sampler files parse unchanged
ECC_HEARTBEAT_QUERY = "ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total"
BUDGET_EXPORT_KEYS = ("JWST_GPU_SHARDS", "JWST_GPU_MEM_BUDGET_MIB", "JWST_GPU_MEM_BUDGET_GB", "JWST_GPU_MEM_FRACTION")
# jwst-gpu-budget lines 34-43 derive the grant from these three variables and print zeros with exit 0 when none is set.
BUDGET_ENV = ("SLURM_SHARDS_ON_NODE", "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE")
# one grace window for every process group the harness ends, the launcher in arms and the sampler here; README section 3 does not list this knob yet, so its documented default lives in this one place.
KILL_GRACE_KNOB = "R2P_KILL_GRACE_S"
KILL_GRACE_DEFAULT_S = 60.0
# the driver's own table of every card with its UUID and minor number, readable without NVML and outside the cgroup device view.
DRIVER_GPUS_PROC = Path("/proc/driver/nvidia/gpus")
_UUID_PREFIX = "GPU-"
SLURM_ENV = {
    "job_id": "SLURM_JOB_ID",
    "partition": "SLURM_JOB_PARTITION",
    "shards_on_node": "SLURM_SHARDS_ON_NODE",
    "cpus_per_task": "SLURM_CPUS_PER_TASK",
    "mem_per_node": "SLURM_MEM_PER_NODE",
    "cuda_visible_devices": "CUDA_VISIBLE_DEVICES",
}
IDENTITY_KEYS = (
    "inside_job", "job_id", "partition", "shards_on_node", "cpus_per_task", "mem_per_node", "cuda_visible_devices",
    "gpu_uuid", "gpu_name", "gpu_memory_total_mib", "driver_version", "gpu_granted_via", "gpu_count_visible", "gpus",
    "budget_shards", "budget_mib", "budget_gb", "budget_fraction", "budget_source", "hostname", "user", "read_utc",
)
_STAMP_PATTERN = re.compile(r"^T\s+(\d+)\s*$")
_APP_PATTERN = re.compile(r"^(\d+),\s*(\d+)\s*MiB\s*$")
_DEVICE_PATTERN = re.compile(r"^(\d+)\s*%,\s*(\d+)\s*MiB\s*$")
_ECC_HEARTBEAT_PATTERN = re.compile(r"^E\s+(\d+),\s*(\d+)\s*$")
_EXPORT_PATTERN = re.compile(r"^export\s+([A-Z_]+)=(.*)$")
_MIB_PATTERN = re.compile(r"^(\d+)\s*MiB$")
_SACCT_ROW_START = re.compile(r"^\d+(?:_\d+)?(?:\.[A-Za-z0-9_+\-]+)?\|")
_PROC_FIELD = re.compile(r"^(Model|GPU UUID|Bus Location|Device Minor):\s*(.+?)\s*$")


def kill_grace_s() -> float:
    """We read the SIGTERM to SIGKILL grace window once for every process group the harness ends and refuse a negative value."""
    grace = knob_float(KILL_GRACE_KNOB, KILL_GRACE_DEFAULT_S)
    if grace < 0:
        raise ValueError(f"{KILL_GRACE_KNOB}={grace} must be non-negative; documented default {KILL_GRACE_DEFAULT_S}")
    return grace


def job_identity() -> dict:
    """We read the allocation, the granted GPU pinned by UUID and the VRAM budget inside a Slurm job, and report inside_job false with every other field None outside one."""
    identity = {key: None for key in IDENTITY_KEYS}
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        identity["inside_job"] = False
        print("job_identity inside_job=False: SLURM_JOB_ID is unset, so no GPU or budget is read", flush=True)
        return identity
    identity["inside_job"] = True
    identity["read_utc"] = _utc_now()
    for key, name in SLURM_ENV.items():
        identity[key] = os.environ.get(name)
    identity["hostname"] = socket.gethostname()
    identity["user"] = getpass.getuser()
    gpus = query_gpus()
    granted, via = granted_gpu(gpus, identity["cuda_visible_devices"])
    identity["gpus"] = gpus
    identity["gpu_count_visible"] = len(gpus)
    identity["gpu_uuid"] = granted["uuid"]
    identity["gpu_name"] = granted["name"]
    identity["gpu_memory_total_mib"] = granted["memory_total_mib"]
    identity["driver_version"] = granted["driver_version"]
    identity["gpu_granted_via"] = via
    budget = gpu_budget()
    identity["budget_shards"] = budget["JWST_GPU_SHARDS"]
    identity["budget_mib"] = budget["JWST_GPU_MEM_BUDGET_MIB"]
    identity["budget_gb"] = budget["JWST_GPU_MEM_BUDGET_GB"]
    identity["budget_fraction"] = budget["JWST_GPU_MEM_FRACTION"]
    identity["budget_source"] = budget.get("source")
    print(f"job_identity inside_job=True job_id={job_id} partition={identity['partition']} shards={identity['shards_on_node']} cpus={identity['cpus_per_task']} mem={identity['mem_per_node']} cuda_visible_devices={identity['cuda_visible_devices']} gpu_uuid={identity['gpu_uuid']} via={via} gpu_name={identity['gpu_name']!r} vram_mib={identity['gpu_memory_total_mib']} driver={identity['driver_version']} visible={len(gpus)} budget_mib={identity['budget_mib']} budget_fraction={identity['budget_fraction']} budget_source={identity['budget_source']}", flush=True)
    return identity


def query_gpus() -> list[dict]:
    """We ask nvidia-smi for the uuid, name, total memory and driver of every visible device and refuse an empty or failed answer."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        raise RuntimeError("nvidia-smi is not on PATH, so the GPU identity cannot be read")
    command = [tool, f"--query-gpu={','.join(GPU_QUERY_FIELDS)}", "--format=csv,noheader"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(GPU_QUERY_FIELDS):
            raise RuntimeError(f"nvidia-smi row {line!r} does not have {len(GPU_QUERY_FIELDS)} cells for {GPU_QUERY_FIELDS}")
        rows.append({"uuid": cells[0], "name": cells[1], "memory_total_mib": _parse_mib(cells[2], line), "driver_version": cells[3]})
    if result.returncode != 0 or not rows:
        raise RuntimeError(f"nvidia-smi gave no device rows: exit={result.returncode} stdout={result.stdout.strip()!r} stderr={result.stderr.strip()!r}; GPU access comes from the scheduler, so run inside a shard allocation")
    print(f"query_gpus visible={len(rows)} uuids={[row['uuid'] for row in rows]} names={[row['name'] for row in rows]} vram_mib={[row['memory_total_mib'] for row in rows]} driver={rows[0]['driver_version']}", flush=True)
    return rows


def parse_cuda_visible_devices(raw) -> list[str]:
    """We split CUDA_VISIBLE_DEVICES into its non-empty tokens, treating None and the empty string as no pin."""
    if raw is None:
        return []
    return [token.strip() for token in str(raw).split(",") if token.strip()]


def driver_gpus() -> dict[int, dict]:
    """We read the driver's procfs table of every card into minor number to uuid, bus id and model, returning {} with a printed reason when the table is unreadable."""
    table: dict[int, dict] = {}
    if not DRIVER_GPUS_PROC.is_dir():
        print(f"driver_gpus unavailable: {DRIVER_GPUS_PROC} is not a directory", flush=True)
        return table
    for info in sorted(DRIVER_GPUS_PROC.glob("*/information")):
        fields = {}
        for line in info.read_text(encoding="utf-8", errors="replace").splitlines():
            match = _PROC_FIELD.match(line)
            if match:
                fields[match.group(1)] = match.group(2)
        if "GPU UUID" not in fields or "Device Minor" not in fields:
            raise RuntimeError(f"{info} lacks GPU UUID or Device Minor; fields {sorted(fields)}")
        table[int(fields["Device Minor"])] = {"uuid": fields["GPU UUID"], "bus_id": fields.get("Bus Location", info.parent.name), "model": fields.get("Model")}
    print(f"driver_gpus table={ {minor: entry['uuid'] for minor, entry in sorted(table.items())} }", flush=True)
    return table


def granted_gpu(gpus: list[dict], cuda_visible_devices) -> tuple[dict, str]:
    """We resolve the one device Slurm granted from CUDA_VISIBLE_DEVICES and the visible rows, by UUID when it names one, by driver minor number for an ordinal among several cards, and refuse any ambiguity."""
    if not gpus:
        raise RuntimeError("granted_gpu: no visible device rows to resolve the grant against")
    tokens = parse_cuda_visible_devices(cuda_visible_devices)
    by_uuid = {row["uuid"]: row for row in gpus}
    if len(tokens) > 1:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices!r} names {len(tokens)} devices; a shard grant exposes one CUDA device, so the harness refuses to guess which card to pin")
    if not tokens:
        if len(gpus) == 1:
            print(f"granted_gpu CUDA_VISIBLE_DEVICES is unset and one device is visible, pinning uuid={gpus[0]['uuid']}", flush=True)
            return gpus[0], "single_visible_device_unpinned"
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES is unset and {len(gpus)} devices are visible {sorted(by_uuid)}; there is no grant to pin by UUID")
    token = tokens[0]
    if token.startswith(_UUID_PREFIX):
        if token not in by_uuid:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES names {token} but nvidia-smi lists {sorted(by_uuid)}")
        print(f"granted_gpu pinned by CUDA_VISIBLE_DEVICES uuid={token}", flush=True)
        return by_uuid[token], "cuda_visible_devices_uuid"
    if token.isdigit():
        if len(gpus) == 1:
            print(f"granted_gpu CUDA_VISIBLE_DEVICES={token} with one visible device, pinning uuid={gpus[0]['uuid']}", flush=True)
            return gpus[0], "single_visible_device"
        # several cards are visible, so the ordinal is the driver minor number Slurm wrote from gres.conf, never an nvidia-smi index
        minor = int(token)
        table = driver_gpus()
        entry = table.get(minor)
        if entry is None:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES={token} is an ordinal, {len(gpus)} devices are visible and {DRIVER_GPUS_PROC} has no minor {minor}; minors {sorted(table)}")
        if entry["uuid"] not in by_uuid:
            raise RuntimeError(f"driver minor {minor} is {entry['uuid']} ({entry['model']}) but nvidia-smi lists {sorted(by_uuid)}")
        print(f"granted_gpu CUDA_VISIBLE_DEVICES={token} resolved through driver minor {minor} to uuid={entry['uuid']} bus={entry['bus_id']}", flush=True)
        return by_uuid[entry["uuid"]], "driver_minor"
    raise RuntimeError(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices!r} is neither a {_UUID_PREFIX} uuid nor an ordinal; visible {sorted(by_uuid)}")


def gpu_budget() -> dict:
    """We parse the shell export lines of jwst-gpu-budget --export, keep every value None with a printed reason when the helper cannot answer, and refuse a zero budget because that is an absent grant rather than a measurement."""
    budget = {key: None for key in BUDGET_EXPORT_KEYS}
    tool = shutil.which("jwst-gpu-budget")
    if tool is None:
        print("gpu_budget unavailable: jwst-gpu-budget is not on PATH, budget fields stay None", flush=True)
        return budget
    result = subprocess.run([tool, "--export"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(f"gpu_budget unavailable: {tool} --export exit={result.returncode} stderr={result.stderr.strip()!r}, budget fields stay None", flush=True)
        return budget
    casts = {"JWST_GPU_SHARDS": int, "JWST_GPU_MEM_BUDGET_MIB": int, "JWST_GPU_MEM_BUDGET_GB": float, "JWST_GPU_MEM_FRACTION": float}
    for line in result.stdout.splitlines():
        match = _EXPORT_PATTERN.match(line.strip())
        if match and match.group(1) in budget:
            raw = match.group(2).strip().strip('"').strip("'")
            try:
                budget[match.group(1)] = casts[match.group(1)](raw)
            except ValueError as exc:
                raise ValueError(f"jwst-gpu-budget line {line!r} does not cast to {casts[match.group(1)].__name__}") from exc
    missing = [key for key, value in budget.items() if value is None]
    if missing:
        raise ValueError(f"jwst-gpu-budget --export omitted {missing}; stdout={result.stdout.strip()!r}")
    grant_env = {name: os.environ.get(name) for name in BUDGET_ENV}
    if budget["JWST_GPU_SHARDS"] == 0 and budget["JWST_GPU_MEM_BUDGET_MIB"] == 0:
        raise RuntimeError(f"jwst-gpu-budget --export reports no grant: shards={budget['JWST_GPU_SHARDS']} budget_mib={budget['JWST_GPU_MEM_BUDGET_MIB']} with {grant_env}; the helper prints zeros with exit 0 when the job holds no shard or GPU grant, and a zero budget is an absent grant, not a measurement")
    budget["source"] = "shards" if budget["JWST_GPU_SHARDS"] > 0 else "whole_gpu"
    print(f"gpu_budget shards={budget['JWST_GPU_SHARDS']} budget_mib={budget['JWST_GPU_MEM_BUDGET_MIB']} budget_gb={budget['JWST_GPU_MEM_BUDGET_GB']} fraction={budget['JWST_GPU_MEM_FRACTION']} source={budget['source']} grant_env={grant_env}", flush=True)
    return budget


def start_gpu_sampler(path: Path, cadence_s=None) -> subprocess.Popen:
    """We start the probe-script sampler loop pinned to the granted GPU by UUID, appending a T stamp, its compute-apps rows and its device row to PATH every cadence, inside a Slurm job and never under a forbidden tree."""
    target = pairs.refuse_forbidden_root(Path(path), "start_gpu_sampler")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("start_gpu_sampler refuses to run outside a Slurm job: SLURM_JOB_ID is unset and nvidia-smi has no device access from a login session")
    tool = shutil.which("nvidia-smi")
    if tool is None:
        raise RuntimeError("nvidia-smi is not on PATH, so no GPU sampler can run")
    cadence = knob_float("R2P_GPU_SAMPLE_S", 1.0) if cadence_s is None else float(cadence_s)
    if cadence <= 0:
        raise ValueError(f"sampler cadence must be positive, detected {cadence}")
    granted, via = granted_gpu(query_gpus(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    uuid = granted["uuid"]
    target.parent.mkdir(parents=True, exist_ok=True)
    # the loop body is the one the probe scripts ran (agent2.md, question set 5, section 6) with --id pinning every query to the granted card and an E row of volatile ECC counts per heartbeat, so summarize_samples reads old and new files alike
    script = f'while true; do echo "T $(date +%s)"; "$1" --id="$3" --query-compute-apps={COMPUTE_APPS_QUERY} --format=csv,noheader; "$1" --id="$3" --query-gpu={DEVICE_QUERY} --format=csv,noheader; echo "E $("$1" --id="$3" --query-gpu={ECC_HEARTBEAT_QUERY} --format=csv,noheader)"; sleep "$2"; done'
    with open(target, "ab") as handle:
        proc = subprocess.Popen(["bash", "-c", script, "r2p_gpu_sampler", tool, str(cadence), uuid], stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    proc.r2p_sample_path = str(target)
    proc.r2p_cadence_s = cadence
    proc.r2p_gpu_uuid = uuid
    print(f"start_gpu_sampler pid={proc.pid} path={target} cadence_s={cadence} tool={tool} gpu_uuid={uuid} via={via} job_id={os.environ.get('SLURM_JOB_ID')}", flush=True)
    return proc


def stop_sampler(proc: subprocess.Popen):
    """We stop the sampler's process group with SIGTERM, then SIGKILL after the grace knob, and return its exit status."""
    grace = kill_grace_s()
    signals = []
    if proc.poll() is None:
        _signal_group(proc, signal.SIGTERM)
        signals.append("SIGTERM")
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGKILL)
            signals.append("SIGKILL")
            proc.wait()
    path = getattr(proc, "r2p_sample_path", None)
    size = Path(path).stat().st_size if path and Path(path).exists() else None
    print(f"stop_sampler pid={proc.pid} exit_status={proc.returncode} signals={signals} grace_s={grace} path={path} bytes={size}", flush=True)
    return proc.returncode


def gpu_probe(uuid: str) -> dict:
    """We take one pinned nvidia-smi sample of the granted card, its compute-apps rows and its device row, recording any failure as text instead of raising because a probe informs a verdict and never aborts one."""
    probe = {"uuid": uuid, "compute_apps": None, "util_pct": None, "memory_used_mib": None, "error": None}
    tool = shutil.which("nvidia-smi")
    if tool is None:
        probe["error"] = "nvidia-smi not on PATH"
        return probe
    errors = []
    apps = subprocess.run([tool, f"--id={uuid}", f"--query-compute-apps={COMPUTE_APPS_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=False)
    if apps.returncode != 0:
        errors.append(f"compute-apps exit={apps.returncode} {(apps.stderr.strip() or apps.stdout.strip())!r}")
    else:
        rows = []
        for line in apps.stdout.splitlines():
            match = _APP_PATTERN.match(line.strip())
            if match:
                rows.append({"pid": int(match.group(1)), "used_mib": int(match.group(2))})
            elif line.strip():
                errors.append(f"compute-apps row {line.strip()!r} is not '<pid>, <MiB> MiB'")
        probe["compute_apps"] = rows
    device = subprocess.run([tool, f"--id={uuid}", f"--query-gpu={DEVICE_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=False)
    if device.returncode != 0:
        errors.append(f"device exit={device.returncode} {(device.stderr.strip() or device.stdout.strip())!r}")
    else:
        match = _DEVICE_PATTERN.match(device.stdout.strip())
        if match:
            probe["util_pct"] = int(match.group(1))
            probe["memory_used_mib"] = int(match.group(2))
        else:
            errors.append(f"device row {device.stdout.strip()!r} is not '<util> %, <MiB> MiB'")
    probe["error"] = "; ".join(errors) if errors else None
    return probe


def ecc_snapshot(uuid=None) -> dict:
    """We read the ECC mode, the volatile corrected and uncorrected counts and the row-remap state of the card UUID names, the one visible card when it names none, recording a failed read as text under error instead of raising."""
    snapshot = {key: None for key in ECC_KEYS}
    snapshot.update(read_utc=_utc_now(), requested_uuid=uuid, raw=None, error=None)
    tool = shutil.which("nvidia-smi")
    if tool is None:
        snapshot["error"] = "nvidia-smi is not on PATH"
        print(f"ecc_snapshot uuid={uuid} error={snapshot['error']!r}", flush=True)
        return snapshot
    command = [tool, *([f"--id={uuid}"] if uuid else []), f"--query-gpu={','.join(ECC_QUERY_FIELDS)}", "--format=csv,noheader"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    snapshot["raw"] = lines
    if result.returncode != 0 or len(lines) != 1:
        snapshot["error"] = f"exit={result.returncode} rows={len(lines)} expected 1 row of {len(ECC_QUERY_FIELDS)} cells {ECC_QUERY_FIELDS}; stdout={result.stdout.strip()!r} stderr={result.stderr.strip()!r}"
    else:
        snapshot.update(parse_ecc_row(lines[0]))
    print(f"ecc_snapshot uuid={snapshot['uuid'] or uuid} mode={snapshot['mode']} corrected={snapshot['corrected_volatile']} uncorrected={snapshot['uncorrected_volatile']} remapped_uncorrectable={snapshot['remapped_uncorrectable']} remapped_pending={snapshot['remapped_pending']} remapped_failure={snapshot['remapped_failure']} error={snapshot['error']!r}", flush=True)
    return snapshot


def parse_ecc_row(line: str) -> dict:
    """We read one csv,noheader row of the ECC query into its named fields, the counts as integers, and name a row of another width or a count that is not an integer under error."""
    cells = [cell.strip() for cell in str(line).split(",")]
    out = {key: None for key in ECC_KEYS}
    out["error"] = None
    if len(cells) != len(ECC_QUERY_FIELDS):
        out["error"] = f"row {line!r} has {len(cells)} cells, expected {len(ECC_QUERY_FIELDS)} for {ECC_QUERY_FIELDS}"
        return out
    for key, cell in zip(ECC_KEYS, cells):
        out[key] = (int(cell) if cell.isdigit() else None) if key in ECC_COUNT_KEYS else cell
    unreadable = [key for key in ECC_COUNT_KEYS if out[key] is None]
    if unreadable:
        out["error"] = f"counts {unreadable} are not integers in {line!r}"
    return out


def _ecc_readable(snapshot) -> bool:
    """We tell whether a snapshot was read with ECC enabled, the only kind whose counts mean anything."""
    return isinstance(snapshot, dict) and not snapshot.get("error") and snapshot.get("mode") == ECC_MODE_ENABLED


def _ecc_unreadable(snapshot, label: str, phase: str) -> list[str]:
    """We name a snapshot of LABEL at PHASE that is missing, unreadable or taken with ECC not enabled."""
    if not isinstance(snapshot, dict):
        return [f"{label}: no ECC snapshot at {phase} (detected {type(snapshot).__name__}), so the run cannot claim clean memory"]
    if snapshot.get("error"):
        return [f"{label}: the ECC snapshot at {phase} is unreadable: {snapshot['error']}"]
    if snapshot.get("mode") != ECC_MODE_ENABLED:
        return [f"{label}: ECC mode at {phase} detected {snapshot.get('mode')!r} expected {ECC_MODE_ENABLED!r}, so the counts prove nothing about memory"]
    return []


def _ecc_remap_flags(snapshot, label: str, phase: str) -> list[str]:
    """We name a pending or failed row remap a readable snapshot of LABEL at PHASE reports."""
    if not _ecc_readable(snapshot):
        return []
    return [f"{label}: ECC {key} at {phase} reads {snapshot.get(key)!r} on {snapshot.get('uuid')} (expected not {ECC_FLAG_SET!r}); a pending remap needs a GPU reset by the administrator and a failed remap leaves a bad row in use, so report the card, the counters and the job id to the administrator and do not run on this card" for key in ECC_REMAP_FLAG_KEYS if snapshot.get(key) == ECC_FLAG_SET]


def ecc_snapshot_problems(snapshot, label: str, phase: str = "start") -> list[str]:
    """We name why one ECC snapshot of LABEL rules its card out before a launch: missing, unreadable, ECC not enabled, or a pending or failed row remap."""
    return _ecc_unreadable(snapshot, label, phase) or _ecc_remap_flags(snapshot, label, phase)


def ecc_faults(start, end, label: str) -> list[str]:
    """We name the memory faults two snapshots of LABEL show, a pending or failed row remap in either and, between two readable snapshots, another card or a rise of the uncorrected count or of the uncorrectable remapped rows, leaving out snapshots that are merely missing."""
    problems = _ecc_remap_flags(start, label, "start") + _ecc_remap_flags(end, label, "end")
    if not (_ecc_readable(start) and _ecc_readable(end)):
        return problems
    if start.get("uuid") != end.get("uuid"):
        problems.append(f"{label}: the ECC snapshots name two cards, start {start.get('uuid')} end {end.get('uuid')}")
    for key in ECC_RISING_KEYS:
        if end[key] > start[key]:
            problems.append(f"{label}: ECC {key} rose from {start[key]} to {end[key]} on {end.get('uuid')}; outputs written in that window may be corrupt, so discard them and report the card, the counters and the job id to the administrator")
    return problems


def ecc_problems(start, end, label: str) -> list[str]:
    """We name why the memory between two ECC snapshots of LABEL cannot be called clean: a missing or unreadable snapshot, ECC not enabled, a pending or failed row remap, two different cards, or a rise of the uncorrected count or of the uncorrectable remapped rows."""
    return _ecc_unreadable(start, label, "start") + _ecc_unreadable(end, label, "end") + ecc_faults(start, end, label)


def ecc_counts(start, end) -> dict:
    """We condense two ECC snapshots into the counts a receipt carries: card, mode, each count at start and end, the remap state at end and whether the memory stayed clean."""
    start, end = start if isinstance(start, dict) else {}, end if isinstance(end, dict) else {}
    counts = {"uuid": end.get("uuid") or start.get("uuid"), "mode": end.get("mode") or start.get("mode")}
    for key in ECC_COUNT_KEYS:
        counts[f"{key}_start"], counts[f"{key}_end"] = start.get(key), end.get(key)
    counts.update(remapped_pending_end=end.get("remapped_pending"), remapped_failure_end=end.get("remapped_failure"), clean=not ecc_problems(start or None, end or None, "ecc_counts"))
    return counts


def scheduler_job_state(job_id) -> dict:
    """We ask squeue for the live state of JOB_ID and return it with the raw answer, state None with the reason when squeue cannot say."""
    result = {"job_id": None if job_id is None else str(job_id), "state": None, "detail": None}
    if job_id is None or not str(job_id).strip():
        result["detail"] = "no job id"
        return result
    tool = shutil.which("squeue")
    if tool is None:
        result["detail"] = "squeue not on PATH"
        return result
    run = subprocess.run([tool, "-h", "-j", str(job_id), "-o", "%T"], capture_output=True, text=True, check=False)
    text = run.stdout.strip()
    if run.returncode != 0 or not text:
        result["detail"] = f"exit={run.returncode} stdout={text!r} stderr={run.stderr.strip()!r}"
    else:
        result["state"] = text.splitlines()[0].strip()
    return result


def summarize_samples(path: Path) -> dict:
    """We parse a sampler file in the probe-script format and report per-process and device peaks, utilization median and p95, and the idle fraction, refusing a file whose stamps carry more than one device row."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"summarize_samples: no sampler file at {source}")
    stamps: list[int] = []
    per_process: dict[str, int] = {}
    device_mib: list[int] = []
    utils: list[int] = []
    ignored: list[tuple[int, str]] = []
    app_rows = 0
    ecc_rows: list[tuple[int, int]] = []
    rows_this_stamp = 0
    rows_per_stamp_max = 0
    with open(source, encoding="utf-8", errors="replace") as fh:
        for number, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            stamp = _STAMP_PATTERN.match(line)
            if stamp:
                stamps.append(int(stamp.group(1)))
                rows_this_stamp = 0
                continue
            device = _DEVICE_PATTERN.match(line)
            if device:
                rows_this_stamp += 1
                rows_per_stamp_max = max(rows_per_stamp_max, rows_this_stamp)
                if rows_this_stamp > 1:
                    raise ValueError(f"summarize_samples: line {number} of {source} is device row {rows_this_stamp} under one stamp, expected 1 per stamp; the sampler must pin one card with --id=<uuid> or the median and p95 would merge several devices")
                utils.append(int(device.group(1)))
                device_mib.append(int(device.group(2)))
                continue
            ecc = _ECC_HEARTBEAT_PATTERN.match(line)
            if ecc:
                ecc_rows.append((int(ecc.group(1)), int(ecc.group(2))))
                continue
            app = _APP_PATTERN.match(line)
            if app:
                app_rows += 1
                pid, mib = app.group(1), int(app.group(2))
                per_process[pid] = max(per_process.get(pid, mib), mib)
                continue
            ignored.append((number, line))
    if not utils:
        first = ignored[0] if ignored else None
        raise ValueError(f"summarize_samples: no device samples in {source}: stamps={len(stamps)} compute_app_rows={app_rows} ignored_lines={len(ignored)} first_ignored={first}")
    values = np.asarray(utils, dtype=float)
    summary = {
        "path": str(source),
        "sample_count": len(utils),
        "stamp_count": len(stamps),
        "device_rows_per_stamp_max": rows_per_stamp_max,
        "first_epoch": min(stamps) if stamps else None,
        "last_epoch": max(stamps) if stamps else None,
        "span_s": (max(stamps) - min(stamps)) if stamps else None,
        "compute_app_rows": app_rows,
        "process_count": len(per_process),
        "per_process_peak_mib": dict(sorted(per_process.items(), key=lambda item: int(item[0]))),
        "process_peak_mib": max(per_process.values()) if per_process else None,
        "device_peak_mib": max(device_mib),
        "util_median_pct": float(np.median(values)),
        "util_p95_pct": float(np.percentile(values, 95)),
        "util_max_pct": int(values.max()),
        "idle_fraction": float(np.mean(values == 0)),
        "ignored_lines": len(ignored),
        "ecc_heartbeat_rows": len(ecc_rows),
        "ecc_corrected_first": ecc_rows[0][0] if ecc_rows else None,
        "ecc_corrected_last": ecc_rows[-1][0] if ecc_rows else None,
        "ecc_uncorrected_first": ecc_rows[0][1] if ecc_rows else None,
        "ecc_uncorrected_max": max(row[1] for row in ecc_rows) if ecc_rows else None,
    }
    print(f"summarize_samples path={source} samples={summary['sample_count']} stamps={summary['stamp_count']} span_s={summary['span_s']} processes={summary['process_count']} process_peak_mib={summary['process_peak_mib']} device_peak_mib={summary['device_peak_mib']} util_median={summary['util_median_pct']:.1f} util_p95={summary['util_p95_pct']:.1f} idle_fraction={summary['idle_fraction']:.3f} ignored={summary['ignored_lines']} ecc_heartbeat_rows={summary['ecc_heartbeat_rows']} ecc_uncorrected_first={summary['ecc_uncorrected_first']} ecc_uncorrected_max={summary['ecc_uncorrected_max']}", flush=True)
    return summary


def sacct_rows(job_id) -> list[dict]:
    """We fetch one dict per accounting row of JOB_ID with the README field list, returning [] with a printed reason when sacct cannot answer."""
    if job_id is None or not str(job_id).strip():
        raise ValueError(f"sacct_rows expects a job id, detected {job_id!r}")
    tool = shutil.which("sacct")
    if tool is None:
        print(f"sacct_rows unavailable job_id={job_id}: sacct is not on PATH, returning no rows", flush=True)
        return []
    command = [tool, "-j", str(job_id), "-P", f"--format={','.join(SACCT_FIELDS)}"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(f"sacct_rows unavailable job_id={job_id}: exit={result.returncode} stderr={result.stderr.strip()!r}, returning no rows", flush=True)
        return []
    rows = parse_sacct_output(result.stdout)
    print(f"sacct_rows job_id={job_id} rows={len(rows)} ids={[row['JobID'] for row in rows]} states={[row['State'] for row in rows]}", flush=True)
    return rows


def parse_sacct_output(text: str) -> list[dict]:
    """We parse pipe-delimited sacct output whose SubmitLine cell may span several lines into one dict per row."""
    lines = text.splitlines()
    if not lines or not lines[0].strip():
        return []
    header = lines[0].split("|")
    if header != list(SACCT_FIELDS):
        raise ValueError(f"sacct header {header} differs from requested fields {list(SACCT_FIELDS)}")
    records: list[str] = []
    for line in lines[1:]:
        if _SACCT_ROW_START.match(line):
            records.append(line)
        elif records:
            records[-1] += "\n" + line
        elif line.strip():
            raise ValueError(f"sacct output line {line!r} precedes the first row")
    split_index = SACCT_FIELDS.index("SubmitLine")
    after = len(SACCT_FIELDS) - split_index - 1
    rows = []
    for record in records:
        head = record.split("|", split_index)
        if len(head) != split_index + 1:
            raise ValueError(f"sacct row {record[:80]!r} has fewer than {split_index + 1} cells before SubmitLine")
        tail = head[-1].rsplit("|", after)
        if len(tail) != after + 1:
            raise ValueError(f"sacct row {record[:80]!r} has fewer than {after} cells after SubmitLine")
        rows.append(dict(zip(SACCT_FIELDS, head[:-1] + tail)))
    return rows


def _parse_mib(cell: str, line: str) -> int:
    """We turn an nvidia-smi memory cell like '97887 MiB' into an integer and refuse any other shape."""
    match = _MIB_PATTERN.match(cell.strip())
    if match is None:
        raise RuntimeError(f"nvidia-smi memory cell {cell!r} in row {line!r} is not '<int> MiB'")
    return int(match.group(1))


def _signal_group(proc: subprocess.Popen, sig: signal.Signals) -> None:
    """We signal the sampler's whole session, tolerating a group that already exited."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _utc_now() -> str:
    """We stamp UTC in the same form the plan uses."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
