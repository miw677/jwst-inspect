#!/usr/bin/env python3
"""Launch one session-bound native observatory with a retained terminal and telemetry."""

import argparse
import csv
import fcntl
import getpass
import inspect
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dtlib import scratch
from observatory.atmosphere import TEXTURE_STREAMING_SETTING, texture_streaming
from observatory.common import atomic_json, knob, sha256
from observatory.displays import display_environment, display_for_gpu, display_records, login_display, pointer_bridge, prepare_cookie, window_manager
from observatory.launching import (
    LaunchJournal,
    SessionLease,
    duration_seconds,
    launch_mode,
    live_scene_record,
    mcp_result,
    prepare_inputs,
    prepare_launch_photometry,
    process_environment,
    profile_protocol,
    render_launch_policy,
    resolve_scene,
    runtime_workload,
    validate_launch_maneuvers,
)
from observatory.layout import SUBTREES, source_revision
from observatory.readiness import heartbeat_health, seed_compiled_kernels, snapshot_source

JOURNAL = None
SESSION_LEASE = None
RETAIN_TERMINAL = False


def output(args):
    return subprocess.check_output(args, text=True).strip()


def gpu_identities(root=Path("/proc/driver/nvidia/gpus")):
    """Card name, UUID and device minor for every GPU, read from /proc/driver/nvidia, which a session closed to the devices can still read."""
    rows = []
    for info in sorted(root.glob("*/information")):
        fields = dict(re.findall(r"^([A-Za-z ]+):\s+(.*)$", info.read_text(), re.M))
        rows.append({"name": fields["Model"].strip(), "uuid": fields["GPU UUID"].strip(), "minor": fields["Device Minor"].strip()})
    return rows


def gpu_memory():
    """nvidia-smi memory and display figures by UUID; member login sessions are closed to the GPU devices (55-jwst-gpu-deny.conf), so their inventory carries None here."""
    try:
        text = output(["nvidia-smi", "--query-gpu=uuid,memory.total,memory.used,display_active", "--format=csv,noheader,nounits"])
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}
    return {uuid.strip(): (float(total), float(used), display.strip()) for uuid, total, used, display in csv.reader(text.splitlines())}


def inventory(transport="native"):
    memory = gpu_memory()
    rows = [(card["name"], card["uuid"], *(memory.get(card["uuid"]) or (None, None, "unknown"))) for card in gpu_identities()]
    configuration = Path("/etc/slurm/gres.conf").read_text()
    node = output(["scontrol", "show", "node"])
    allocation = re.search(r"^\s*AllocTRES=([^\n]*)", node, re.M)
    if allocation is None:
        raise RuntimeError("scheduler node inventory has no AllocTRES field")
    allocated = allocation.group(1).strip()
    # Kit presents only through an X screen its own card drives (D-220, D-272), so each card is paired with the display measured on it or with none; a stream presents nowhere
    displays = display_records() if transport == "native" else []
    minors = {card["uuid"]: card["minor"] for card in gpu_identities()}
    result = []
    for name, gpu_uuid, total, used, display in rows:
        minor = minors[gpu_uuid]
        pattern = rf"^Name=shard Type=(\S+) Count=(\d+) File=/dev/nvidia{minor.strip()}$"
        match = re.search(pattern, configuration, re.M)
        if not match:
            continue
        resource, count = match.groups()
        taken = re.search(rf"gres/shard:{resource}=(\d+)", allocated)
        whole = re.search(rf"gres/gpu:{resource}=(\d+)", allocated)
        available = 0 if whole else int(count) - (int(taken.group(1)) if taken else 0)
        presenting = display_for_gpu(displays, gpu_uuid.strip())
        result.append(
            {
                "name": name.strip(),
                "uuid": gpu_uuid.strip(),
                "type": resource,
                "shards_total": int(count),
                "shards_available": available,
                "memory_total_mib": total,
                "memory_used_mib": used,
                "display_active": display.strip() == "Enabled",
                "native_display": presenting is not None,
                "display": presenting,
                "native_display_evidence": presenting["evidence"]
                if presenting
                else "no X display presents on this card; nvidia-smi display_active=" + display.strip(),
            }
        )
    return result


def display_summary(device):
    """One line naming the display a card presents on, for the placement menu and the launch record."""
    record = device.get("display")
    if not record:
        return "no display"
    geometry = record.get("geometry") or {}
    scaled = f", screen scaled from {geometry['scaled_from']}" if geometry.get("scaled_from") else ""
    if geometry.get("monitor_connected"):
        monitor = f"monitor {','.join(geometry.get('outputs', []))} {geometry.get('mode')} at {geometry.get('refresh_hz')} Hz{scaled}"
    elif geometry.get("idle_outputs"):
        monitor = f"monitor on {','.join(geometry['idle_outputs'])} connected but not driven (sudo systemctl start jwst-display-x1-reconfigure.service)"
    else:
        monitor = "virtual screen, no monitor"
    return f"display {record['display']} ({geometry.get('width')}x{geometry.get('height')}, {monitor})"


SESSION_VRAM_COLUMNS = ("utc", "job", "job_pids", "device_processes", "unreported", "used_mib", "error")


def accounting_start(started_utc):
    """The --starttime sacct reads in the host's local time; the UTC date runs a day ahead every Pacific evening and sacct refuses a start after its end."""
    return datetime.fromisoformat(started_utc).astimezone().strftime("%Y-%m-%dT%H:%M:%S")


def stream_endpoint(run=None):
    """A free signalling slot on the workstation's tailnet address, in the slot scheme jwst-stream uses, so streamed sessions of every launcher stay apart."""
    run = run or subprocess.run
    interface = str(knob("OBS_STREAM_INTERFACE", "tailscale0"))
    address = run(["ip", "-4", "-o", "addr", "show", interface], capture_output=True, text=True).stdout.split()
    if len(address) < 4:
        raise RuntimeError(f"{interface} has no IPv4 address; a streamed session needs the tailnet up (tell the administrator)")
    server = address[3].split("/")[0]
    listening = set()
    for line in run(["ss", "-tlnH"], capture_output=True, text=True).stdout.splitlines():
        local = line.split()[3] if len(line.split()) > 3 else ""
        port = local.rsplit(":", 1)[-1]
        if port.isdigit():
            listening.add(int(port))
    base_tcp, base_udp, slots = knob("OBS_STREAM_TCP_BASE", 49100), knob("OBS_STREAM_UDP_BASE", 47998), knob("OBS_STREAM_SLOTS", 10)
    reserved = {int(s) for s in str(knob("OBS_STREAM_RESERVED_SLOTS", "")).split(",") if s.strip()}
    start = os.getuid() % slots
    for offset in range(slots):
        slot = (start + offset) % slots
        if slot in reserved or base_tcp + slot in listening:
            continue
        return {"server": server, "signal_port": base_tcp + slot, "stream_port": base_udp + slot, "slot": slot}
    raise RuntimeError(f"all {slots} streaming slots from port {base_tcp} are in use")


def kit_cache_and_log_arguments():
    """Kit's cache root and log file when a launcher points them at shared storage: OBS_KIT_CACHE_ROOT becomes the portable root (shader, derived-data and texture caches), OBS_KIT_LOG_FILE the Kit log."""
    arguments = []
    cache_root = str(knob("OBS_KIT_CACHE_ROOT", ""))
    log_file = str(knob("OBS_KIT_LOG_FILE", ""))
    for name, value in (("OBS_KIT_CACHE_ROOT", cache_root), ("OBS_KIT_LOG_FILE", log_file)):
        if value and not value.startswith("/data/"):
            raise ValueError(f"{name}={value} must lie under /data, the only host tree the session container mounts")
    if cache_root:
        arguments += ["--portable-root", cache_root, f"--/rtx-transient/resourcemanager/localTextureCachePath={cache_root}/cache/texturecache"]
    if log_file:
        arguments.append(f"--/log/file={log_file}")
    return arguments


def gated_partitions(conf):
    """The partitions the scheduler's GPU plan gate enforces, read from its own configuration (GPU_PLAN_PARTITIONS)."""
    for line in Path(conf).read_text().splitlines():
        key, _, value = line.strip().partition("=")
        if key == "GPU_PLAN_PARTITIONS":
            return {name.strip() for name in value.split(",") if name.strip()}
    raise SystemExit(f"GPU plan gate configuration {conf} names no GPU_PLAN_PARTITIONS")


def partition_shard_cap(partition, gres_type, run=None):
    """The per-user slice limit the partition's QOS sets for this card's slice type, or None when it sets none."""
    run = run or subprocess.run
    record = run(["scontrol", "show", "partition", partition, "-o"], text=True, capture_output=True).stdout
    qos = re.search(r"\bQoS=(\S+)", record)
    if not qos or qos.group(1) in ("N/A", "(null)"):
        return None
    limits = run(["sacctmgr", "-n", "-P", "show", "qos", qos.group(1), "format=MaxTRESPerUser"], text=True, capture_output=True).stdout
    for pattern in (rf"gres/shard:{re.escape(gres_type)}=(\d+)", r"gres/shard=(\d+)"):
        found = re.search(pattern, limits)
        if found:
            return int(found.group(1))
    return None


def qos_shard_limit(qos, gres_type, run=None):
    """The per-user slice limit a QOS sets for this card's slice type (None when it sets none) and whether the QOS overrides the partition's QOS."""
    run = run or subprocess.run
    record = run(["sacctmgr", "-n", "-P", "show", "qos", qos, "format=MaxTRESPerUser,Flags"], text=True, capture_output=True).stdout.strip()
    limits, _, flags = record.partition("|")
    cap = None
    for pattern in (rf"gres/shard:{re.escape(gres_type)}=(\d+)", r"gres/shard=(\d+)"):
        found = re.search(pattern, limits)
        if found:
            cap = int(found.group(1))
            break
    return cap, "OverPartQOS" in flags.split(",")


def session_qos(run=None):
    """The QOS the session's job runs under: OBS_LAUNCH_QOS, or the invoking account's default QOS in its association; None when neither names one."""
    explicit = str(knob("OBS_LAUNCH_QOS", ""))
    if explicit:
        return explicit
    run = run or subprocess.run
    rows = run(["sacctmgr", "-n", "-P", "show", "assoc", f"user={getpass.getuser()}", "format=DefaultQOS"], text=True, capture_output=True).stdout.split()
    return next((row for row in rows if row), None)


def session_shard_cap(partition, gres_type, qos, run=None):
    """The largest slice count the scheduler grants this session on a card type, and which limit sets it: a QOS that overrides the partition QOS decides alone, otherwise the lower of the two."""
    partition_cap = partition_shard_cap(partition, gres_type, run=run)
    if qos is None:
        return partition_cap, f"the {partition} partition's per-user limit"
    qos_cap, overrides = qos_shard_limit(qos, gres_type, run=run)
    if overrides:
        return qos_cap, f"the {qos} QOS limit, which overrides the {partition} partition's"
    caps = [c for c in (partition_cap, qos_cap) if c is not None]
    if not caps:
        return None, f"no {partition} partition or {qos} QOS limit"
    return min(caps), (f"the {partition} partition's per-user limit" if partition_cap is not None and partition_cap == min(caps) else f"the {qos} QOS limit")


def current_publication(deliverable):
    """The version the deliverable's current pointer names, resolved, and the digest of its handoff manifest that a hydration records."""
    version = (Path(deliverable) / "current").resolve()
    manifest = version / "handoff/manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"the current publication {version} carries no handoff manifest {manifest}")
    return version, sha256(manifest)


def attempt_for_publication(version, digest, executions):
    """The newest private attempt already hydrated from exactly this publication, or None."""
    matches = []
    for hydration in sorted(Path(executions).glob("native_observatory_v1__*/hydration.json")):
        try:
            receipt = json.loads(hydration.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if Path(receipt.get("publication_root", "")).resolve() == version and receipt.get("publication_manifest_sha256") == digest and (hydration.parent / "attempt.json").is_file():
            matches.append(hydration.parent)
    return matches[-1] if matches else None


def enroot_data_path(conf=None):
    """Where Pyxis extracts the container for this account: OBS_CONTAINER_DATA_PATH, else ENROOT_DATA_PATH from the system enroot configuration."""
    configured = str(knob("OBS_CONTAINER_DATA_PATH", ""))
    if configured:
        return Path(configured)
    user = getpass.getuser()
    for line in Path(conf or knob("OBS_ENROOT_CONF", "/etc/enroot/enroot.conf")).read_text().splitlines():
        fields = line.split(None, 1)
        if len(fields) == 2 and fields[0] == "ENROOT_DATA_PATH":
            return Path(fields[1].strip().replace("$(id -un)", user).replace("${UID}", str(os.getuid())).replace("$UID", str(os.getuid())))
    raise RuntimeError("ENROOT_DATA_PATH is not set in the enroot configuration; set OBS_CONTAINER_DATA_PATH")


def shared_session_root():
    """The account's folder for current-publication sessions on the shared cache volume: never a home or private scratch folder."""
    root = Path(str(knob("OBS_LAUNCH_EXECUTIONS", f"/data/shared/ov-cache/observatory-sessions/{getpass.getuser()}")))
    resolved = root.resolve()
    for private in (Path.home().resolve(), *(folder.resolve() for folder in scratch.private_scratches())):
        if resolved == private or private in resolved.parents:
            raise ValueError(f"OBS_LAUNCH_EXECUTIONS={resolved} is inside a personal folder {private}; current-publication sessions run from the shared cache volume")
    root.parent.mkdir(mode=0o2775, parents=True, exist_ok=True)
    root.mkdir(mode=0o2750, exist_ok=True)
    return resolved


def partition_limits(partition, uid=None, account=None, conf=None):
    """The invoking account's limits on a partition, resolved as the scheduler's job-submit policy resolves them: the job's account or the table's USER default, then that account's rows for this uid, else its rows for every user (*); None where the table names none."""
    uid = str(os.getuid() if uid is None else uid)
    path = Path(conf or str(knob("OBS_LAUNCH_PRINCIPAL_POLICY", "/etc/slurm/jwst_principal_policy.conf")))
    if not path.is_file():
        return None
    defaults, parts = {}, {}
    for line in path.read_text().splitlines():
        cols = line.split("\t")
        if cols[0] == "USER" and len(cols) >= 4:
            defaults[cols[1]] = cols[3]
        elif cols[0] == "PART" and len(cols) >= 12:
            parts.setdefault((cols[1], cols[3]), {})[cols[4]] = {"max_cpus": int(cols[9]), "max_memory_gib": int(cols[10]), "max_wall_minutes": int(cols[11])}
    account = account or os.environ.get("SLURM_ACCOUNT") or defaults.get(uid)
    # like the policy script, an account with rows for this uid does not fall back to its * rows for a partition they omit
    key = (account, uid) if (account, uid) in parts else (account, "*")
    row = parts.get(key, {}).get(partition)
    return {**row, "source": f"{path} {key[0]}:{key[1]}"} if row else None


def memory_gib(value):
    """A Slurm memory request (plain megabytes or with a K, M, G or T suffix) in GiB."""
    text = str(value).strip().upper()
    scale = {"K": 1 / 1048576, "M": 1 / 1024, "G": 1.0, "T": 1024.0}
    return float(text[:-1]) * scale[text[-1]] if text[-1] in scale else float(text) / 1024


def within_policy(cpus, memory, time_limit, limits):
    """Requests capped to the account's partition policy so the scheduler admits them; each cap is printed against the request."""
    if not limits:
        return cpus, memory, time_limit, []
    notes = []
    if limits["max_cpus"] and cpus > limits["max_cpus"]:
        notes.append(f"cpus {cpus} capped to the policy's {limits['max_cpus']}")
        cpus = limits["max_cpus"]
    if limits["max_memory_gib"] and memory_gib(memory) > limits["max_memory_gib"]:
        notes.append(f"memory {memory} capped to the policy's {limits['max_memory_gib']} GiB")
        memory = f"{limits['max_memory_gib']}G"
    if limits["max_wall_minutes"] and duration_seconds(time_limit) > limits["max_wall_minutes"] * 60:
        notes.append(f"time {time_limit} capped to the policy's {limits['max_wall_minutes']} minutes")
        time_limit = f"{limits['max_wall_minutes'] // 60:02d}:{limits['max_wall_minutes'] % 60:02d}:00"
    return cpus, memory, time_limit, notes


def session_partition():
    """The partition a native session runs on: a human session defaults to the interactive partition, which carries no GPU plan; a gated one needs OBS_LAUNCH_GPU_PLAN."""
    partition = str(knob("OBS_LAUNCH_PARTITION", "interactive"))
    conf = str(knob("OBS_LAUNCH_GPU_PLAN_CONF", "/etc/slurm/jwst_gpu_plan.conf"))
    if partition in gated_partitions(conf) and not str(knob("OBS_LAUNCH_GPU_PLAN", "")):
        raise SystemExit(
            f"partition {partition} is under the GPU plan gate ({conf}); set OBS_LAUNCH_GPU_PLAN to a measured plan (jwst-gpu-plan template), or launch the interactive session on the interactive partition (OBS_LAUNCH_PARTITION=interactive)"
        )
    return partition


def job_pids(listing):
    """The PIDs an `scontrol listpids` report lists under its header."""
    return {int(line.split()[0]) for line in listing.splitlines()[1:] if line.split() and line.split()[0].isdigit()}


def session_vram(pids, report):
    """Job PIDs, their processes on the card (graphics included), those without a memory reading, and their summed MiB, from an `nvidia-smi -q -x` report."""
    processes = ElementTree.fromstring(report).iter("process_info") if report.strip() else ()
    own = [(p.findtext("used_memory") or "").split() for p in processes if int(p.findtext("pid")) in pids]
    known = [int(used[0]) for used in own if used and used[0].isdigit()]
    return len(pids), len(own), len(own) - len(known), sum(known)


def in_job(job):
    """The prefix that runs a command inside the session's own job step, where a member's processes may open the card their job holds."""
    return ["srun", "--overlap", f"--jobid={job}", "-n1", "--quiet"]


def session_vram_row(job, uuid, run=None, inside=False):
    """One session_vram.csv row; a report that cannot be read is recorded in the error column so the card-wide sampler keeps running."""
    run = run or subprocess.run
    utc = datetime.now(UTC).isoformat()
    try:
        listing = run(["scontrol", "listpids", str(job)], text=True, capture_output=True).stdout
        report = run([*(in_job(job) if inside else []), "nvidia-smi", "-i", uuid, "-q", "-x"], text=True, capture_output=True).stdout
        return (utc, job, *session_vram(job_pids(listing), report), "")
    except (ElementTree.ParseError, ValueError, OSError) as exc:
        return (utc, job, "", "", "", "", f"{type(exc).__name__}: {exc}")


def console_receipt(root, logdir, session, purpose):
    from control import call

    directory = logdir / "console_checks" / uuid.uuid4().hex
    cursor = None
    pages = []
    counts = {"warning": 0, "error": 0}
    file_id = None
    target_size = None
    receipt = {
        "schema": "observatory-launch-console-v1",
        "session": session,
        "purpose": purpose,
        "status": "reading",
        "pages": pages,
        "counts": counts,
        "errors_block_performance": True,
    }
    try:
        while True:
            page = mcp_result(call(root / "connection.json", "observatory.alerts", {"cursor": cursor}, session=session))
            if page.get("session") != session or page.get("schema") != "observatory-alerts-v1":
                raise RuntimeError("native console response does not match this session/schema")
            if not Path(page["log_path"]).is_absolute():
                raise RuntimeError("native console path is not absolute")
            if file_id is None:
                file_id = page["file_id"]
                target_size = page["file_size"]
            if page["file_id"] != file_id:
                raise RuntimeError("native console rotated while reading; retained pages remain available")
            next_cursor = page["next_cursor"]
            if page["has_more"] and next_cursor["offset"] <= (cursor or {"offset": 0})["offset"]:
                raise RuntimeError("native console pagination made no progress")
            path = directory / f"page_{len(pages):06d}.json"
            atomic_json(path, page)
            pages.append({"path": str(path), "sha256": sha256(path)})
            for row in page["entries"]:
                if row["severity"] not in counts:
                    raise RuntimeError("native console returned an unsupported severity")
                counts[row["severity"]] += 1
            cursor = next_cursor
            receipt.update(
                log_path=page["log_path"], file_id=file_id, initial_file_size=target_size, next_cursor=cursor, startup_state=page.get("startup_state")
            )
            if not page["has_more"] or cursor["offset"] >= target_size:
                break
        complete = cursor["offset"] >= target_size
        receipt.update(status="errors" if counts["error"] else "clean" if complete else "incomplete", complete=complete)
    except Exception as exc:
        receipt.update(status="unavailable", complete=False, error=f"{type(exc).__name__}: {exc}")
    path = directory / "result.json"
    atomic_json(path, receipt)
    print(f"Native console check session={session} status={receipt['status']} counts={counts} evidence={path}", flush=True)
    return receipt, path


def diagnostic_session(root, logdir, session, stage, journal, stopped, wait_for_endpoint=False):
    from control import call

    while not stopped.is_set():
        try:
            bootstrap = mcp_result(call(root / "connection.json", "observatory.bootstrap_status", session=session))
            break
        except OSError as exc:
            if not wait_for_endpoint:
                raise
            journal.update(status="diagnostic_connecting", preparation_note=f"Waiting for the native diagnostics endpoint: {exc}")
            stopped.wait(knob("OBS_RUNTIME_HEARTBEAT_SAMPLE_S", 5.0))
    else:
        return False
    connection = json.loads((root / "connection.json").read_text())
    record = json.loads((logdir / "launch.json").read_text())
    environment = process_environment(bootstrap["pid"])
    if (
        bootstrap.get("session") != session
        or connection.get("session") != session
        or record.get("session") != session
        or environment.get("OBS_SESSION_ID") != session
    ):
        raise RuntimeError("diagnostic process/connection/launch session identity mismatch")
    if any(value != str(stage) for value in (connection.get("stage"), record.get("stage"), environment.get("OBS_STAGE"))):
        raise RuntimeError("diagnostic process/connection/launch stage identity mismatch")
    if environment.get("OBS_SOURCE_SHA256") != record["environment_knobs"]["OBS_SOURCE_SHA256"]:
        raise RuntimeError("diagnostic process source identity differs from its launch record")
    alerts, path = console_receipt(root, logdir, session, "diagnostic launch or reuse")
    if alerts["status"] == "unavailable":
        raise RuntimeError(f"native diagnostic console unavailable; retained receipt={path}")
    journal.update(
        status="diagnostic_connected",
        application_started=True,
        native_pid=bootstrap["pid"],
        scheduler_job_id=environment.get("SLURM_JOB_ID"),
        performance_acceptance="not requested; diagnostics only",
        science_acceptance="pending",
        console_receipt=str(path),
        console_status=alerts["status"],
        startup_failure=bootstrap.get("failure"),
        initializing=bootstrap.get("initializing"),
        error=None,
    )
    print(
        f"Native diagnostic session connected session={session} pid={bootstrap['pid']}; console={path}; automatic profiling and affinity changes are disabled; startup_complete={not bootstrap.get('initializing', True)}.",
        flush=True,
    )
    return True


def prepare_session(
    root, logdir, session, stage, identity, inputs, settings, dimensions, shards, cpus, memory, mode, initial_time, requested_time, stopped, journal
):
    from control import call

    preparation_lock = (logdir / "preparation.lock").open("a")
    try:
        fcntl.flock(preparation_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        preparation_lock.close()
        journal.update(last_preparation_request="already in progress")
        print(f"Native preparation already in progress session={session}; existing measurement continues.", flush=True)
        return False
    active = {}
    try:
        if mode == "diagnostic":
            return diagnostic_session(root, logdir, session, stage, journal, stopped, wait_for_endpoint=True)
        if mode == "authoring":
            diagnostic_session(root, logdir, session, stage, journal, stopped, wait_for_endpoint=True)
        while not stopped.is_set():
            path = root / "session.json"
            active = json.loads(path.read_text()) if path.is_file() else {}
            if active.get("session") == session and active.get("first_frame"):
                break
            error_path = root / "startup_error.json"
            failure = json.loads(error_path.read_text()) if error_path.is_file() else {}
            if failure.get("session") == session:
                raise RuntimeError(f"native initialization failed: {failure.get('traceback')}")
            stopped.wait(knob("OBS_RUNTIME_HEARTBEAT_SAMPLE_S", 5.0))
        if stopped.is_set():
            return False
        if active["stage"] != str(stage) or active["source_sha256"] != identity["sha256"]:
            raise RuntimeError("native readiness identity differs from the prepared stage/source")
        journal.update(application_started=True, native_pid=active["pid"], scheduler_job_id=active["scheduler_job_id"], first_frame=active["first_frame"])
        if (knob("OBS_WINDOW_MAXIMIZED", 0) or knob("OBS_WINDOW_FULLSCREEN", 0)) and "DISPLAY" in settings:
            # Kit's own window flags are advisory under this window manager; the film policy (D-243) needs the real state
            from observatory.native_window import maximize_native_window

            window_environment = display_environment({"display": settings["DISPLAY"], "xauthority": settings["XAUTHORITY"]})
            sizing = maximize_native_window(active["pid"], environment=window_environment, fullscreen=bool(knob("OBS_WINDOW_FULLSCREEN", 0)))
            geometry = [sizing["after"][key] for key in ("x", "y", "width", "height")]
            atomic_json(logdir / "window_maximized.json", {"utc": datetime.now(UTC).isoformat(), "session": session, **sizing})
            journal.update(window_maximized=sizing["after"]["maximized"], window_fullscreen=sizing["after"]["fullscreen"], window_geometry=geometry)
            print(f"Native window {sizing['mode']} session={session} geometry={geometry} evidence={logdir / 'window_maximized.json'}", flush=True)
        response = mcp_result(call(root / "connection.json", "observatory.identity", session=session))
        record = live_scene_record(root, json.loads((root / "connection.json").read_text()), response, stage)
        if (
            response.get("session") != session
            or response.get("pid") != active["pid"]
            or response.get("source_sha256") != identity["sha256"]
            or record["stage_sha256"] != inputs["scene_sha256"]
        ):
            raise RuntimeError("MCP readiness identity differs from the prepared native process/scene/source")
        active = response
        alerts, alerts_path = console_receipt(root, logdir, session, "authoring readiness" if mode == "authoring" else "before performance preparation")
        if mode == "authoring":
            ready = alerts["status"] == "clean"
            journal.update(
                status="authoring_ready" if ready else "authoring_needs_repair",
                performance_acceptance="not requested; interactive authoring",
                science_acceptance="pending",
                error=None,
                console_receipt=str(alerts_path),
                console_status=alerts["status"],
                scheduler_time_limit=initial_time,
            )
            print(
                f"Authoring session={session} first_frame={active['first_frame']} console={alerts['status']} counts={alerts['counts']}; performance and scientific acceptance remain pending; no automatic profiling or affinity changes.",
                flush=True,
            )
            return ready
        if alerts["status"] != "clean":
            journal.update(
                status="development_ready",
                performance_acceptance="deferred",
                error=None,
                preparation_note="Native console errors or incomplete diagnostics must be investigated before performance preparation",
                console_receipt=str(alerts_path),
                console_status=alerts["status"],
                scheduler_time_limit=initial_time,
            )
            print(
                f"Performance preparation deferred for native console status={alerts['status']}; application remains open; evidence={alerts_path}", flush=True
            )
            return False
        from observatory.performance import validate_profile
        from observatory.profiling import ProfileDeferred, apply_selected_affinity, profile_view_identity, run_profile

        quality_path = logdir / "render_quality.json"
        code = (
            inspect.getsource(profile_view_identity)
            + "\nimport carb\nfrom observatory.runtime import Runtime\nfrom observatory.common import atomic_json\nr=Runtime.active_instance\ns=carb.settings.get_settings()\natomic_json("
            + repr(str(quality_path))
            + ', {"renderer":s.get("/rtx/rendermode"),"resolution":list(r.view.resolution),"view_identity":profile_view_identity(r),"quality":{k:s.get(k) for k in ("/rtx/pathtracing","/rtx/post","/rtx/realtime","/rtx/dlss","/rtx/sceneDb","/app/runLoops/present","/app/runLoops/main/syncToPresent","/app/runLoops/rendering_0/syncToPresent")},"radiometry":r.first_frame.get("radiometry",{})})'
        )
        response = mcp_result(call(root / "connection.json", "simulation.execute_script", {"code": code}, session=session))
        quality = json.loads(quality_path.read_text())
        state = mcp_result(call(root / "connection.json", "observatory.state", session=session))
        if state.get("playing") or state.get("busy") or state.get("tour") or state.get("flyover"):
            raise ProfileDeferred(
                "Performance measurement needs a paused, settled view. Navigation remains available; retry --prepare-live when ready to measure."
            )
        protocol = profile_protocol()
        atomic_json(logdir / "profile_protocol.json", protocol)
        workload = runtime_workload(inputs, settings, active, list(map(int, dimensions)), shards, cpus, memory, quality, protocol)
        atomic_json(logdir / "workload.json", workload)
        journal.update(
            status="ready",
            application_started=True,
            native_pid=active["pid"],
            scheduler_job_id=active["scheduler_job_id"],
            first_frame=active["first_frame"],
            science_acceptance="pending",
            error=None,
        )
        print(f"Native ready session={session} pid={active['pid']} job={active['scheduler_job_id']} first_frame={active['first_frame']}", flush=True)
        if mode == "probe":
            journal.update(status="development_ready", performance_acceptance="not requested", scheduler_time_limit=initial_time)
            return True
        verdict_path = root / "outputs/performance_verdict.json"
        verdict = None
        if verdict_path.is_file():
            try:
                candidate = json.loads(verdict_path.read_text())
                selected = validate_profile(candidate, workload)
                apply_selected_affinity(active, selected["affinity"])
                verdict = candidate
                print(f"Performance profile cache hit path={verdict_path} workload={workload['sha256']}", flush=True)
            except (ValueError, KeyError, OSError) as exc:
                atomic_json(logdir / "profile_cache_miss.json", {"reason": str(exc), "previous": str(verdict_path)})
                print(f"Performance profile requires measurement: {exc}", flush=True)
        if verdict is None:
            if mode == "validated":
                raise RuntimeError("requested validated profile does not match this native workload")
            journal.update(status="profiling")
            profile_directory = logdir / "profiles" / uuid.uuid4().hex
            verdict = run_profile(root / "connection.json", workload, profile_directory, protocol)
            atomic_json(logdir / "profile_latest.json", {"directory": str(profile_directory), "verdict": verdict["verdict"]})
            atomic_json(logdir / "performance_verdict.json", verdict)
        if verdict["verdict"] != "GO":
            journal.update(
                status="development_ready",
                performance_acceptance="NO_GO",
                performance_report=str(profile_directory / "result.json"),
                scheduler_time_limit=initial_time,
            )
            print(
                f"Native session remains available within {initial_time}; measured performance did not admit extended use. Results: {profile_directory / 'result.json'}",
                flush=True,
            )
            return False
        validate_profile(verdict, workload)
        atomic_json(verdict_path, verdict)
        if duration_seconds(requested_time) > duration_seconds(initial_time):
            command = ["scontrol", "update", f"JobId={active['scheduler_job_id']}", f"TimeLimit={requested_time}"]
            outcome = subprocess.run(command, text=True, capture_output=True)
            atomic_json(
                logdir / "promotion.json",
                {
                    "command": command,
                    "returncode": outcome.returncode,
                    "stdout": outcome.stdout,
                    "stderr": outcome.stderr,
                    "performance_verdict": str(verdict_path),
                },
            )
            if outcome.returncode:
                raise RuntimeError(f"scheduler refused measured session continuation: {outcome.stderr.strip()}")
        scheduler = output(["scontrol", "show", "job", str(active["scheduler_job_id"]), "-o"])
        limit = re.search(r"\bTimeLimit=(\S+)", scheduler)
        if limit is None or duration_seconds(limit[1]) != duration_seconds(requested_time):
            raise RuntimeError(f"scheduler time limit does not match measured continuation: {scheduler}")
        atomic_json(logdir / "scheduler_continuation.json", {"job_id": active["scheduler_job_id"], "time_limit": limit[1], "scheduler_record": scheduler})
        journal.update(status="validated_ready", performance_acceptance="GO", performance_report=str(verdict_path), scheduler_time_limit=limit[1])
        print(
            f"Native session validated for continuation without restart; job={active['scheduler_job_id']} limit={requested_time}; scientific acceptance remains pending.",
            flush=True,
        )
        return True
    except Exception as exc:
        from observatory.profiling import ProfileDeferred

        if isinstance(exc, ProfileDeferred):
            journal.update(
                status="development_ready", performance_acceptance="deferred", error=None, preparation_note=str(exc), scheduler_time_limit=initial_time
            )
            atomic_json(logdir / "preparation_deferred.json", {"session": session, "reason": str(exc), "scheduler_time_limit": initial_time})
            print(f"Performance measurement deferred; native session remains available within {initial_time}. {exc}", flush=True)
            return False
        try:
            retained = not stopped.is_set() and process_environment(active["pid"]).get("OBS_SESSION_ID") == session
        except (OSError, KeyError):
            retained = False
        failure = {"session": session, "type": type(exc).__name__, "message": str(exc), "application_retained": retained}
        atomic_json(logdir / "failures" / f"{uuid.uuid4().hex}.json", failure)
        atomic_json(logdir / "preflight_failure.json", failure)
        status = ("authoring_needs_repair" if mode == "authoring" else "development_ready") if retained else "failed"
        journal.update(
            status=status,
            performance_acceptance="not requested; interactive authoring" if mode == "authoring" else "error",
            error=str(exc),
            application_retained=retained,
            scheduler_time_limit=initial_time,
        )
        print(
            f"Native preparation error: {type(exc).__name__}: {exc}; identified application retained={retained}; evidence={logdir / 'preflight_failure.json'}",
            flush=True,
        )
        return False
    finally:
        preparation_lock.close()


def install_desktop_entry(root, film_env=False, desktop_id="jwst-solar-system-observatory", desktop_name="Solar System Observatory"):
    if not desktop_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in desktop_id):
        raise ValueError("desktop id must contain only lowercase letters, digits, hyphens and underscores")
    if not desktop_name or any(c in desktop_name for c in "\n\r"):
        raise ValueError("desktop name must be one nonempty line")
    """The Solar System Observatory desktop entry for the invoking account: a retained terminal running this launcher with the GPU placement menu against the given attempt; written to the Desktop and the applications menu, never tracked in git."""
    launcher = Path(__file__).resolve()
    # the system interpreter the guide documents, so the entry does not depend on whichever environment installed it
    interpreter = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    command = [interpreter, str(launcher), *(["--current"] if root is None else ["--attempt", str(root)]), "--choose"] + (["--film-env"] if film_env else [])
    entry = "\n".join(
        [
            "[Desktop Entry]",
            "Type=Application",
            f"Name={desktop_name}",
            "Comment=Native physical observatory with GPU selection and retained logs; " + ("the current shared publication, resolved at each launch" if root is None else f"attempt {root.name}"),
            "Exec=" + " ".join(command),
            "Terminal=true",
            "Icon=applications-science",
            "Categories=Science;Education;",
            "",
        ]
    )
    written = []
    for directory in (Path.home() / "Desktop", Path.home() / ".local/share/applications"):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (desktop_id + ".desktop")
        path.write_text(entry)
        path.chmod(0o755)
        written.append(path)
    return written


LAUNCH_ENVIRONMENTS = {
    "director": ("director_launch_env.json", "observatory-director-launch-env-v1", "OBS_DIRECTOR_ENV_APPLIED"),
    "film": ("film_launch_env.json", "observatory-film-launch-env-v1", "OBS_FILM_ENV_APPLIED"),
}


def apply_launch_environment(kind):
    """Re-execute the launcher under one declared launch environment once, so every knob it pins is in place before the first knob() read; the marker keeps the re-execution from looping."""
    from observatory.layout import config_dir

    filename, schema, marker = LAUNCH_ENVIRONMENTS[kind]
    path = config_dir() / filename
    spec = json.loads(path.read_text())
    if spec.get("schema") != schema:
        raise SystemExit(f"unexpected {kind} launch environment schema in {path}")
    if os.environ.get(marker) == sha256(path):
        return
    environment = os.environ.copy()
    # a value already present in the process environment stays: the operator's explicit knob outranks the declared default
    applied = {key: value for key, value in spec["environment"].items() if key not in os.environ or kind == "film"}
    environment.update(applied)
    environment[marker] = sha256(path)
    print(f"{kind.capitalize()} launch environment {path}: " + " ".join(f"{k}={v}" for k, v in applied.items()), flush=True)
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)


def apply_film_environment():
    apply_launch_environment("film")


def main():
    global JOURNAL, SESSION_LEASE, RETAIN_TERMINAL
    p = argparse.ArgumentParser()
    p.add_argument("--attempt", type=Path, help="a private attempt root; omit with --current")
    p.add_argument(
        "--current",
        action="store_true",
        help="launch the version the shared deliverable's current pointer names (OBS_LAUNCH_DELIVERABLE): reuse the newest private attempt hydrated from exactly that publication, or allocate and hydrate one",
    )
    p.add_argument("--scene", type=Path, help="verified successor scene, or explicit original default; reuse requires the same open scene")
    p.add_argument("--scene-validation", type=Path, help="passed native target-composition receipt for an explicit --scene; does not persist selection")
    p.add_argument("--gpu", help="GPU UUID of the card that renders and presents the window through the X display measured on it, never a CUDA ordinal")
    p.add_argument("--shards", type=int)
    p.add_argument("--choose", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="connect native console diagnostics without automatic performance measurement or affinity changes; new allocations remain bounded probes",
    )
    p.add_argument("--prepare-live", action="store_true", help="resume preparation against the identified running session without reopening Isaac")
    p.add_argument(
        "--no-director-env",
        action="store_true",
        help="skip config/observatory/director_launch_env.json (the permanent right-dock Director, Console beneath the viewport, six-column grid); a diagnostic launch only",
    )
    p.add_argument(
        "--film-env",
        action="store_true",
        help="launch under config/observatory/film_launch_env.json (fullscreen window, vsync, the Director sized to show every control); the environment is applied before any knob is read",
    )
    p.add_argument(
        "--install-desktop-entry",
        action="store_true",
        help="write the Solar System Observatory desktop entry for this account (Desktop and the applications menu) pointing at this launcher and --attempt with --choose, then exit",
    )
    p.add_argument(
        "--mode",
        choices=("authoring", "auto", "validated", "probe"),
        default="authoring",
        help="authoring starts sustained interactive work; auto explicitly measures performance; validated requires a matching profile",
    )
    p.add_argument(
        "--from-publication",
        type=Path,
        help="hydrate the allocated --attempt root from a published Solar System Observatory package (payload copied, raw inputs linked, paths relocated, hash cache seeded) before launching; refused once the attempt carries outputs",
    )
    p.add_argument(
        "--release-rebuild",
        action="store_true",
        help="with --from-publication: hydrate a release attempt whose checkout deliberately changes source files the published scene depends on; the changes are recorded in hydration.json and the scene must be rebuilt before launch",
    )
    p.add_argument(
        "--transport",
        choices=("native", "webrtc"),
        default="native",
        help="native opens the window on the X display its card drives; webrtc streams the application to the Isaac Sim WebRTC Streaming Client, which works from any account, member login sessions closed to the GPU devices included",
    )
    p.add_argument("--prepare-only", action="store_true", help="with --current: allocate and hydrate this account's session for the current publication, then exit without a GPU job")
    p.add_argument("--desktop-id", default="jwst-solar-system-observatory")
    p.add_argument("--desktop-name", default="Solar System Observatory")
    a = p.parse_args()
    if a.from_publication is not None and (a.prepare_live or a.scene is not None or a.scene_validation is not None):
        p.error("--from-publication hydrates a fresh attempt; it cannot combine with --prepare-live, --scene or --scene-validation")
    if a.release_rebuild and a.from_publication is None:
        p.error("--release-rebuild only qualifies --from-publication")
    if (a.attempt is None) == (not a.current):
        p.error("give exactly one of --attempt or --current")
    if a.current and (a.prepare_live or a.from_publication is not None or a.scene is not None or a.scene_validation is not None):
        p.error("--current resolves its own attempt and publication; it cannot combine with --prepare-live, --from-publication, --scene or --scene-validation")
    if a.install_desktop_entry:
        for path in install_desktop_entry(None if a.current else a.attempt.resolve(), film_env=a.film_env, desktop_id=a.desktop_id, desktop_name=a.desktop_name):
            print(f"Desktop entry written {path}", flush=True)
        return
    # the Director sizing environment is the default for every session; the film environment layers its window and capture policy on top
    if not a.no_director_env:
        apply_launch_environment("director")
    if a.film_env:
        apply_film_environment()
    # the current publication resolves after the re-execution too, so one launch allocates at most one attempt
    if a.current:
        deliverable = Path(str(knob("OBS_LAUNCH_DELIVERABLE", "/data/shared/assets/digital_twin/solar_system_observatory")))
        executions = shared_session_root()
        # host-side tools (pip for the validation environment) cache beside the sessions, not in the home folder
        os.environ["XDG_CACHE_HOME"] = str(executions / "cache")
        os.environ["PIP_CACHE_DIR"] = str(executions / "cache/pip")
        version, digest = current_publication(deliverable)
        reused = attempt_for_publication(version, digest, executions)
        print(f"Current publication {version} manifest_sha256={digest[:16]} attempt={'reused ' + str(reused) if reused else 'none hydrated yet; allocating'}", flush=True)
        if reused is not None:
            a.attempt = reused
        else:
            allocated = subprocess.run([sys.executable, str(PACKAGE / "tools/allocate_attempt.py"), "--study", "reuse_reproduction", "--experiment", "native_observatory_v1", "--executions-root", str(executions), "--input", str(version / "handoff/manifest.json")], text=True, capture_output=True, check=True)
            a.attempt = Path(allocated.stdout.strip().splitlines()[-1])
            a.from_publication = version
            print(f"Allocated attempt {a.attempt} for {version}", flush=True)
    # hydration follows the re-execution into the launch environment: the re-executed launcher carries the same arguments and would otherwise hydrate a second time into the populated attempt
    if a.from_publication is not None:
        from observatory.publication import hydrate

        # a current-publication session reads unrewritten outputs in place from the publication and hydrates only under the shared session root
        receipt = hydrate(
            a.from_publication, a.attempt.resolve(), PACKAGE, release_rebuild=a.release_rebuild, parent=executions if a.current else None, link_payload=a.current
        )
        print(
            f"Hydrated attempt={receipt['attempt_root']} from publication={receipt['publication_root']} rewritten={len(receipt['rewritten'])} default_stage={receipt['default_stage']['path']}",
            flush=True,
        )
    if a.prepare_only:
        if not a.current:
            p.error("--prepare-only qualifies --current")
        print(f"Prepared attempt={a.attempt.resolve()} for the current publication; no GPU job started", flush=True)
        return
    if a.diagnostic and (a.probe or a.mode not in ("auto", "authoring")):
        p.error("--diagnostic cannot be combined with --probe or another --mode")
    if a.scene_validation is not None and (a.scene is None or a.prepare_live):
        p.error("--scene-validation requires --scene and cannot change an already running session")
    root = a.attempt.resolve()
    if a.prepare_live:
        if a.dry_run or a.choose or a.probe or a.mode not in ("auto", "authoring") or a.gpu is not None or a.shards is not None:
            p.error("--prepare-live reuses the existing allocation; do not combine it with --dry-run, --choose, --probe, another --mode, --gpu or --shards")
        from control import call

        connection = json.loads((root / "connection.json").read_text())
        if a.diagnostic:
            logdir = Path(connection["log_directory"]).resolve()
            JOURNAL = LaunchJournal(logdir, connection["session"])
            stage = Path(connection["stage"])
            if a.scene is not None and a.scene.resolve() != stage.resolve():
                p.error("--scene differs from the existing diagnostic session")
            accepted = diagnostic_session(root, logdir, connection["session"], stage, JOURNAL, threading.Event())
            raise SystemExit(0 if accepted else 1)
        live = mcp_result(call(root / "connection.json", "observatory.identity", session=connection["session"]))
        record = live_scene_record(root, connection, live, a.scene)
        logdir = Path(connection["log_directory"]).resolve()
        identity = json.loads((logdir / "source_identity.json").read_text())
        inputs = json.loads((logdir / "workload_inputs.json").read_text())
        settings = {**record["environment_knobs"], "NVIDIA_VISIBLE_DEVICES": record["gpu"]["uuid"]}
        memory = next(arg.split("=", 1)[1] for arg in record["command"] if arg.startswith("--mem="))
        JOURNAL = LaunchJournal(logdir, connection["session"])
        atomic_json(
            logdir / "live_preparation.json",
            {
                "session": connection["session"],
                "launcher_sha256": sha256(__file__),
                "source_revision": source_revision(PACKAGE),
            },
        )
        mode = a.mode
        accepted = prepare_session(
            root,
            logdir,
            connection["session"],
            Path(record["stage"]),
            identity,
            inputs,
            settings,
            record["resolution"]["value"],
            record["shards"],
            record["cpus"]["value"],
            memory,
            mode,
            record["initial_time"],
            record["requested_time"],
            threading.Event(),
            JOURNAL,
        )
        raise SystemExit(0 if accepted else 1)
    session = uuid.uuid4().hex
    logdir = root / "logs" / session
    JOURNAL = LaunchJournal(logdir, session)
    requested_time = knob("OBS_JOB_TIME", "00:30:00" if a.diagnostic or a.probe or a.mode == "probe" else "08:00:00")
    if a.mode == "authoring" and not (a.probe or a.diagnostic):
        duration_seconds(requested_time)
        mode, initial_time = "authoring", requested_time
    else:
        mode, initial_time = launch_mode("auto" if a.mode == "authoring" else a.mode, a.probe or a.diagnostic, requested_time)
    if a.diagnostic:
        mode = "diagnostic"
    JOURNAL.update(mode=mode, requested_time=requested_time, initial_time=initial_time)
    # refuse a gated partition without a plan before any freezing, hashing or preflight
    print(f"Native session partition={session_partition()} gpu_plan={knob('OBS_LAUNCH_GPU_PLAN', '') or 'none'}", flush=True)
    devices = inventory(a.transport)
    for i, d in enumerate(devices):
        print(
            f"{i + 1}: {d['name']} | {d['uuid']} | available {d['shards_available']}/{d['shards_total']} allocations | {display_summary(d)}",
            flush=True,
        )
    if a.transport == "native":
        eligible = [d for d in devices if d["native_display"]]
        if not eligible:
            raise RuntimeError(
                "no detected GPU drives an X display; a native window needs the card that presents it (systemctl status jwst-display-x1.service for the Workstation card)"
            )
        login = login_display()
        preferred = next((d for d in eligible if d["display"]["display"] == login["display"]), eligible[0])
    else:
        # a stream presents nowhere, so the default card is the shared team card
        team = str(knob("OBS_STREAM_GRES_TYPE", "user"))
        preferred = next((d for d in devices if d["type"] == team), None)
        if preferred is None:
            raise RuntimeError(f"no card publishes shard type {team} for a streamed session (OBS_STREAM_GRES_TYPE)")
        login = None
    device = next((d for d in devices if d["uuid"] == a.gpu), preferred)
    if a.gpu and device["uuid"] != a.gpu:
        raise ValueError("selected GPU UUID was not detected")
    partition = session_partition()

    qos = session_qos()
    print(f"Native session qos={qos or 'scheduler default'}", flush=True)

    def slice_ceiling(card):
        """The largest slice count this session may ask for on a card: the card, or the scheduler limit the session's partition and QOS set when lower."""
        cap, reason = session_shard_cap(partition, card["type"], qos)
        return (min(card["shards_total"], cap), reason) if cap is not None and cap < card["shards_total"] else (card["shards_total"], "the full card")

    ceiling, ceiling_reason = slice_ceiling(device)
    shards = a.shards or ceiling
    if a.choose:
        selected = input(f"GPU number [{devices.index(device) + 1}]: ").strip()
        if selected:
            index = int(selected)
            if not 1 <= index <= len(devices):
                raise ValueError("GPU number is outside the displayed inventory")
            device = devices[index - 1]
            ceiling, ceiling_reason = slice_ceiling(device)
        selected = input(f"Allocation count 1–{ceiling} [{ceiling}, {ceiling_reason}; {device['shards_available']} currently free]: ").strip()
        shards = int(selected) if selected else ceiling
    if shards > ceiling:
        raise ValueError(f"{shards} slices exceed {ceiling_reason} ({ceiling}) on {device['name']}; choose at most {ceiling}, or launch under a QOS or partition that grants more (OBS_LAUNCH_QOS, OBS_LAUNCH_PARTITION with OBS_LAUNCH_GPU_PLAN)")
    if ceiling < 1:
        raise ValueError(f"{ceiling_reason} grants no slices of {device['name']} ({device['type']}); this account cannot place a session on it")
    if a.transport == "native" and not device["native_display"]:
        raise RuntimeError(
            f"{device['name']} drives no X display ({device['native_display_evidence']}); Kit cannot render on one card and present through another, so choose a card listed with a display"
        )
    if not 1 <= shards <= device["shards_total"]:
        raise ValueError("allocation is outside the detected GPU capacity")
    presenting = device["display"]
    stream = None
    if a.transport == "native":
        manager = window_manager(presenting)
        if manager is None:
            raise RuntimeError(
                f"no window manager answers on {presenting['display']}; Kit's window could not be maximized or found by the recorder (systemctl status jwst-display-x1-wm.service)"
            )
        JOURNAL.update(render_gpu=device["uuid"], present_gpu=device["uuid"], display=presenting["display"], window_manager=manager)
        print(f"Selected {device['name']} {device['uuid']} presenting on {display_summary(device)} under {manager}; evidence: {presenting['evidence']}", flush=True)
    else:
        manager = None
        stream = stream_endpoint()
        JOURNAL.update(render_gpu=device["uuid"], transport="webrtc", stream=stream)
        print(f"Selected {device['name']} {device['uuid']} streaming from {stream['server']} signal {stream['signal_port']} stream {stream['stream_port']}", flush=True)
    visible_devices = [device["uuid"]]
    active_gpu_index = 0
    runtime_root = root / "runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)
    SESSION_LEASE = SessionLease(runtime_root / "session.lock", session)
    try:
        SESSION_LEASE.acquire()
    except BlockingIOError:
        from control import call

        connection = root / "connection.json"
        existing = json.loads(connection.read_text())
        if a.diagnostic:
            if a.scene is not None and a.scene.resolve() != Path(existing["stage"]).resolve():
                raise RuntimeError("requested scene differs from the existing diagnostic session")
            diagnostic_session(root, Path(existing["log_directory"]), existing["session"], Path(existing["stage"]), JOURNAL, threading.Event())
            print(f"Existing native diagnostic session reused session={existing['session']}; no new window opened", flush=True)
            if sys.stdin.isatty():
                subprocess.run(["tail", "--follow=name", "--retry", str(Path(existing["log_directory"]) / "isaac.log")])
            return
        result = mcp_result(call(connection, "observatory.identity", session=existing["session"]))
        live_scene_record(root, existing, result, a.scene)
        if a.scene_validation is not None:
            resolve_scene(root, a.scene, a.scene_validation)
        JOURNAL.update(status="existing_session", connected_session=existing["session"], connection=str(connection))
        print(f"Existing native session reused session={existing['session']} logs={existing['log_directory']}; no new window opened", flush=True)
        if sys.stdin.isatty():
            subprocess.run(["tail", "--follow=name", "--retry", str(Path(existing["log_directory"]) / "isaac.log")])
        return
    render_policy = render_launch_policy()
    selected_scene = resolve_scene(root, a.scene, a.scene_validation)
    stage = Path(selected_scene["stage"])
    atomic_json(logdir / "scene_selection.json", selected_scene)
    from observatory.paths import validate_selected_reference_paths

    configuration = json.loads((root / "outputs/config.json").read_text())
    reference_paths = validate_selected_reference_paths(root, configuration["year"], config=configuration)
    atomic_json(logdir / "reference_paths.json", reference_paths)
    design_index = root / "outputs/mission_design/latest.json"
    if not design_index.is_file():
        raise RuntimeError(f"prepare the source-dated mission-design annotations before GPU launch: {design_index}")
    sky_index = root / "outputs/sky/radiometry/latest.json"
    if not sky_index.is_file():
        raise RuntimeError(f"prepare the complete stellar radiometry before GPU launch: {sky_index}")
    sky_manifest = Path(json.loads(sky_index.read_text())["directory"]) / "manifest.json"
    if not sky_manifest.is_file():
        raise FileNotFoundError(sky_manifest)
    atomic_json(logdir / "inventory.json", devices)
    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    port = port_socket.getsockname()[1]
    port_socket.close()
    if a.transport == "native":
        display = presenting["display"]
        xauthority = prepare_cookie(root, presenting)
        if not xauthority.is_file():
            raise FileNotFoundError(xauthority)
        env = display_environment({"display": display, "xauthority": xauthority})
        subprocess.run(["xset", "q"], env=env, check=True, stdout=subprocess.DEVNULL)
        dimensions = re.search(r"dimensions:\s+(\d+)x(\d+)", subprocess.check_output(["xdpyinfo"], env=env, text=True)).groups()
        maximized = knob("OBS_WINDOW_MAXIMIZED", 0)
    else:
        display, xauthority = None, None
        env = {key: value for key, value in os.environ.items() if key not in ("DISPLAY", "XAUTHORITY")}
        # the streamed application window is the frame the client receives
        dimensions = (str(knob("OBS_STREAM_WIDTH", 1920)), str(knob("OBS_STREAM_HEIGHT", 1080)))
        maximized = 0
    # an explicit render resolution is honoured; otherwise the render matches the display (native) or the stream frame
    render_resolution = (knob("OBS_RENDER_WIDTH", int(dimensions[0])), knob("OBS_RENDER_HEIGHT", int(dimensions[1])))
    if maximized not in (0, 1):
        raise ValueError("OBS_WINDOW_MAXIMIZED must be 0 or 1")
    fullscreen = knob("OBS_WINDOW_FULLSCREEN", 0) if a.transport == "native" else 0
    if fullscreen not in (0, 1):
        raise ValueError("OBS_WINDOW_FULLSCREEN must be 0 or 1")
    if fullscreen:
        # a fullscreen window covers the display without the desktop bars; it is sized like a maximized one
        maximized = 1
    vsync = knob("OBS_VSYNC", 0)
    if vsync not in (0, 1):
        raise ValueError("OBS_VSYNC must be 0 or 1")
    # fp16 render targets clamp emissive radiance near 2e7 cd/m2 per channel (photosphere probes on session 260199c3, D-294); fp32 targets carry the Sun disc at a measured cost near a tenth of the frame rate
    fp32_targets = knob("OBS_FP32_RENDER_TARGETS", 1)
    if fp32_targets not in (0, 1):
        raise ValueError("OBS_FP32_RENDER_TARGETS must be 0 or 1")
    # the frame budget knobs a film session turns down: PhysX stepping owns no orbital motion, and the geometry streamer's per-frame budget wait was the 60 ms render-thread stall in the Kit trace
    play_simulations = knob("OBS_PLAY_SIMULATIONS", 0)
    geometry_streaming = knob("OBS_GEOMETRY_STREAMING", 1)
    if play_simulations not in (0, 1) or geometry_streaming not in (0, 1):
        raise ValueError("OBS_PLAY_SIMULATIONS and OBS_GEOMETRY_STREAMING must be 0 or 1")
    streams_textures = texture_streaming()
    window_fraction = knob("OBS_WINDOW_DISPLAY_FRACTION", 1.0 if maximized else 0.75)
    # a streamed window is the stream frame, so the display fraction only governs a native window
    if a.transport == "native" and maximized:
        if not 0 < window_fraction <= 1:
            raise ValueError("window display fraction must be between zero and one inclusive when the window is maximized")
    elif a.transport == "native" and not 0 < window_fraction < 1:
        raise ValueError("window display fraction must be between zero and one")
    window_dimensions = [
        min(knob(name, int(int(display_size) * window_fraction) if maximized else default), int(int(display_size) * window_fraction))
        for name, default, display_size in zip(("OBS_WINDOW_WIDTH", "OBS_WINDOW_HEIGHT"), (1440, 900), dimensions, strict=False)
    ] if a.transport == "native" else [int(dimensions[0]), int(dimensions[1])]
    if min(window_dimensions) <= 0:
        raise ValueError("native window dimensions must be positive")
    image = Path("/data/shared/containers/isaac-sim-6.1.0.sqsh")
    if not image.is_file():
        raise FileNotFoundError(image)
    container_root = enroot_data_path()
    container_root.mkdir(parents=True, exist_ok=True)
    # Kit's logs, data and caches (warp, generated OmniGraph nodes) follow HOME, which stays inside the attempt: the account's home folder is not mounted
    mount_home = knob("OBS_CONTAINER_MOUNT_HOME", 0)
    if mount_home not in (0, 1):
        raise ValueError("OBS_CONTAINER_MOUNT_HOME must be 0 or 1")
    container_home = Path(str(knob("OBS_CONTAINER_HOME", str(root / "container_home"))))
    container_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    required = int(image.stat().st_size * knob("OBS_CONTAINER_FREE_IMAGE_FACTOR", 3.0))
    available = shutil.disk_usage(container_root).free
    if available < required:
        raise RuntimeError(f"container extraction storage: available={available} bytes required={required} bytes at {container_root}")
    cache = Path("/data/shared/ov-cache/kit-6.0") / os.environ["USER"]
    source = PACKAGE
    if mode == "validated" and not (root / "outputs/performance_verdict.json").is_file():
        raise RuntimeError("validated mode requires a measured profile; the desktop default auto mode prepares it")
    inputs = prepare_inputs(root, PACKAGE, image, stage, logdir)
    if (
        inputs["scene_sha256"] != selected_scene["stage_sha256"]
        or inputs["dependencies"].get(str(root / "outputs/config.json")) != selected_scene["configuration_sha256"]
    ):
        raise RuntimeError("selected scene/configuration changed during dependency preparation")
    # unnamed, Pyxis extracts the 20 GB rootfs for every session (27 s measured) and removes it after; a named container is extracted once per account and image digest, and keeps the bytecode Kit compiles (the image ships none)
    reuse_container = knob("OBS_CONTAINER_REUSE", 0)
    if reuse_container not in (0, 1):
        raise ValueError("OBS_CONTAINER_REUSE must be 0 or 1")
    # named for the image alone, so every Isaac session of the account (the demo launcher's stage scenes included) shares one extraction
    container_name = f"{image.stem}-{inputs['runtime_image_sha256'][:12]}" if reuse_container else None
    container_reused = bool(container_name) and (container_root / f"pyxis_{container_name}").is_dir()
    if container_name:
        print(f"Container {container_name} {'reused' if container_reused else 'extracted once now and kept'} under {container_root}", flush=True)
    runtime_source, identity = snapshot_source(PACKAGE, runtime_root / "source" / session)
    seeded = seed_compiled_kernels(runtime_root / "source", runtime_source)
    atomic_json(logdir / "compiled_kernels.json", {"seeded": seeded})
    print(f"Compiled kernel caches seeded={seeded}", flush=True)
    runtime_extension = runtime_source / SUBTREES["extension"]
    extroot = runtime_extension.parent
    atomic_json(logdir / "source_identity.json", identity)
    maneuver_preflight = validate_launch_maneuvers(root, runtime_source, logdir)
    # the ocean material reads the prepared solar photometry, which a current-publication attempt does not carry
    solar_photometry = prepare_launch_photometry(root, runtime_source, logdir)
    settings = {
        "OBS_ATTEMPT": str(root),
        "OBS_PACKAGE_ROOT": str(runtime_source),
        "OBS_SESSION_ID": session,
        "OBS_SOURCE_REVISION": source_revision(PACKAGE),
        "OBS_RENDER_WIDTH": str(render_resolution[0]),
        "OBS_RENDER_HEIGHT": str(render_resolution[1]),
        "ISAAC_MCP_HOST": "127.0.0.1",
        "ISAAC_MCP_PORT": str(port),
        "NVIDIA_VISIBLE_DEVICES": ",".join(visible_devices),
        "CUDA_VISIBLE_DEVICES": ",".join(visible_devices),
        "ACCEPT_EULA": "Y",
        "PRIVACY_CONSENT": "Y",
        "OMNI_SERVER": "/data/shared/raw/isaac_assets/6.0.1/Assets/Isaac/6.0",
        "OMNICLIENT_HUB_MODE": "disabled",
    }
    if a.transport == "native":
        settings["DISPLAY"], settings["XAUTHORITY"] = display, str(xauthority)
    else:
        settings["ISAACSIM_HOST"], settings["ISAACSIM_SIGNAL_PORT"], settings["ISAACSIM_STREAM_PORT"] = stream["server"], str(stream["signal_port"]), str(stream["stream_port"])
    if not mount_home:
        settings["HOME"] = str(container_home)
    settings = {**{key: value for key, value in env.items() if key.startswith("OBS_")}, **settings}
    settings.update(
        OBS_STAGE=str(stage),
        OBS_STAGE_SHA256=selected_scene["stage_sha256"],
        OBS_CONFIGURATION_SHA256=selected_scene["configuration_sha256"],
        OBS_CAPTURE_RENDER_POLICY=render_policy["policy"],
    )
    env.update(settings)
    settings["OBS_SOURCE_SHA256"] = identity["sha256"]
    env["OBS_SOURCE_SHA256"] = identity["sha256"]
    mounts = [
        "/data:/data",
        f"{source}:{source}",
        f"{cache}:/isaac-sim/kit/cache",
        "/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin",
    ]
    if a.transport == "native":
        mounts += ["/tmp/.X11-unix:/tmp/.X11-unix", f"{xauthority}:{xauthority}"]
    # Kit runs about 270 threads with a spinning TBB pool; on 12 CPUs the main thread lost the CPU in 78 ms stalls during every camera transition (13-28 frames over 50 ms per transition, fresh sessions 102d1f45 and ef6063d5), on 32 it held 0-4 (da2990f6, 185ea3de)
    cpus = knob("OBS_LAUNCH_CPUS", 32)
    memory = knob("OBS_LAUNCH_MEM", "96G")
    # a member's interactive limits (64 GiB, 32 CPUs, 480 minutes in the principal policy) refused the 96G request at submission; measured session peak RSS was 19.4 GiB (job 8919)
    limits = partition_limits(session_partition())
    cpus, memory, initial_time, capped = within_policy(cpus, memory, initial_time, limits)
    # a continuation past the policy's wall limit would be refused by scontrol, so the measured extension stops at it too
    _, _, requested_time, extended = within_policy(cpus, memory, requested_time, limits)
    for note in capped + [f"continuation {note}" for note in extended if note.startswith("time")]:
        print(f"Partition policy {limits['source']}: {note}", flush=True)
    if capped or extended:
        JOURNAL.update(requested_time=requested_time, initial_time=initial_time, partition_policy=limits)
    gres = f"--gres=shard:{device['type']}:{shards}"
    # the scheduler refuses a GPU session on a gated partition without a measured plan in its comment (slurm_policy.md section 23)
    plan_path = str(knob("OBS_LAUNCH_GPU_PLAN", ""))
    plan_comment = None
    if plan_path:
        plan = json.loads(Path(plan_path).read_text())
        if int(plan["gres_shards"]) != int(shards):
            raise SystemExit(f"GPU plan {plan_path} sizes {plan['gres_shards']} slices; this session requests {shards}")
        checked = subprocess.run(["jwst-gpu-plan", "comment", plan_path], capture_output=True, text=True)
        if checked.returncode != 0:
            raise SystemExit(f"GPU plan {plan_path} refused: {checked.stderr.strip()}")
        plan_comment = checked.stdout.strip()
    kit = [
        "/isaac-sim/isaac-sim.sh" if a.transport == "native" else "/isaac-sim/runheadless.sh",
        "--ext-folder",
        str(extroot),
        "--enable",
        "dt.solar.observatory",
        f"--/app/window/width={window_dimensions[0]}",
        f"--/app/window/height={window_dimensions[1]}",
        f"--/app/window/fullscreen={'true' if fullscreen else 'false'}",
        f"--/app/window/maximized={'true' if maximized and not fullscreen else 'false'}",
        "--/app/window/alwaysOnTop=false",
        f"--/app/vsync={'true' if vsync else 'false'}",
        f"--/app/player/playSimulations={'true' if play_simulations else 'false'}",
        f"--/rtx-transient/hydra/geometrystreaming/active={'true' if geometry_streaming else 'false'}",
        f"--/rtx/hydra/geometrySyncLoads={'false' if geometry_streaming else 'true'}",
        f"--{TEXTURE_STREAMING_SETTING}={'true' if streams_textures else 'false'}",
        "--/renderer/multiGpu/enabled=false",
        "--/rtx/multiGpu/enabled=false",
        f"--/renderer/activeGpu={active_gpu_index}",
        f"--/rtx/rtpt/fp32Target={'true' if fp32_targets else 'false'}",
        f"--/rtx/raytracing/fp32Target={'true' if fp32_targets else 'false'}",
        f"--/exts/isaac.sim.mcp/server.port={port}",
        "--/exts/isaac.sim.mcp/server.host=127.0.0.1",
        "--/app/renderer/skipWhileMinimized=false",
        "--/app/viewport/defaults/hud/renderFPS/visible=true",
        "--/app/viewport/defaults/hud/renderResolution/visible=true",
        "--/app/viewport/defaults/hud/deviceMemory/visible=true",
        # the observatory composes every target collider disabled (build.apply_target_assets), yet supportui cooked all 1647 of them at stage load for a minute or two under a Physics Tasks bar (session 6b6a7d3b)
        f"--/persistent/physics/supportUiAsyncCookingAtStageLoad={'true' if knob('OBS_PHYSX_STAGE_LOAD_COOKING', 0) else 'false'}",
    ]
    kit.extend(render_policy["arguments"])
    kit.extend(kit_cache_and_log_arguments())
    kit.extend(["--ext-folder", str(runtime_extension / "compatibility"), "--enable", "dt.solar.observatory.bootstrap"])
    command = (
        "export CUDA_VISIBLE_DEVICES="
        + shlex.quote(",".join(visible_devices))
        + "; unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV; exec "
        + shlex.join(kit)
    )
    args = [
        "srun",
        "-p",
        session_partition(),
        "--job-name=obs-" + session[:8],
        *([f"--qos={qos}"] if qos else []),
        "--time=" + initial_time,
        "--ntasks=1",
        gres,
        *([f"--comment={plan_comment}"] if plan_comment else []),
        f"--cpus-per-task={cpus}",
        "--mem=" + memory,
        "--container-image=" + str(image),
        *([f"--container-name={container_name}"] if container_name else []),
        "--no-container-entrypoint",
        "--container-mount-home" if mount_home else "--no-container-mount-home",
        "--container-writable",
        "--container-mounts=" + ",".join(mounts),
        "--container-env=" + ",".join(settings),
        "bash",
        "-lc",
        command,
    ]
    record = {
        "kind": "native interactive render " + mode,
        "session": session,
        "gpu": device,
        "display": {**presenting, "xauthority": str(xauthority), "window_manager": manager} if a.transport == "native" else None,
        "transport": a.transport,
        "stream": stream,
        "shards": shards,
        "gpu_plan": {"path": plan_path, "sha256": sha256(Path(plan_path)), "comment": plan_comment} if plan_path else None,
        "cpus": {"value": cpus, "source": "protocol", "evidence": "native jwst-gui DIRECT_CPUS baseline; live affinity ladder measures admission"},
        "resolution": {"value": list(map(int, dimensions)), "source": "measured" if a.transport == "native" else "configured", "evidence": "xdpyinfo native display" if a.transport == "native" else "OBS_STREAM_WIDTH x OBS_STREAM_HEIGHT stream frame"},
        "render_resolution": {"value": list(render_resolution), "source": "configured" if os.environ.get("OBS_RENDER_WIDTH") else "derived", "evidence": "OBS_RENDER_WIDTH x OBS_RENDER_HEIGHT" if os.environ.get("OBS_RENDER_WIDTH") else "the window frame"},
        "workers": {"value": 1, "source": "protocol", "evidence": "one native viewport and persistent renderer"},
        "command": args,
        "environment_knobs": {key: value for key, value in settings.items() if key.startswith("OBS_")},
        "image": str(image),
        "stage": str(stage),
        "stage_sha256": sha256(stage),
        "started_utc": datetime.now(UTC).isoformat(),
        "acceptance": "pending",
        "initial_time": initial_time,
        "requested_time": requested_time,
    }
    record["native_window"] = {
        "dimensions": window_dimensions,
        "display_dimensions": list(map(int, dimensions)),
        "fullscreen": bool(fullscreen),
        "maximized": bool(maximized and not fullscreen),
        "vsync": bool(vsync),
        "fp32_render_targets": bool(fp32_targets),
        "play_simulations": bool(play_simulations),
        "geometry_streaming": bool(geometry_streaming),
        "texture_streaming": streams_textures,
        "always_on_top": False,
        "automatic_raise": False,
        "render_resolution_independent": True,
    }
    record["render_policy"] = render_policy
    record["solar_photometry"] = {key: solar_photometry.get(key) for key in ("status", "path", "sha256")}
    record["maneuver_preflight"] = {
        "path": str(logdir / "maneuver_preflight.json"),
        "sha256": sha256(logdir / "maneuver_preflight.json"),
        "status": maneuver_preflight["status"],
    }
    atomic_json(logdir / "launch.json", record)
    atomic_json(
        logdir / "container_storage.json",
        {
            "data_path": str(container_root),
            "home_mounted": bool(mount_home),
            "container_home": None if mount_home else str(container_home),
            "free_bytes": available,
            "required_free_bytes": required,
            "image_bytes": image.stat().st_size,
            "image_sha256": inputs["runtime_image_sha256"],
            "container_name": container_name,
            "container_reused": container_reused,
            "lifecycle": f"named Pyxis container kept for later sessions of this account and image ({'reused' if container_reused else 'extracted by this session'})" if container_name else "unnamed Pyxis container, automatically removed at task completion",
            "space_rule": "configurable extraction headroom above the retained compressed image; observed extracted runtime fits below this bound",
        },
    )
    print(
        f"Native observatory {session}: {stage}\nLive logs: {logdir}\nAllocations reserve access and memory; they do not guarantee rendering throughput.",
        flush=True,
    )
    print(f"Startup render policy={render_policy['policy']} settings={render_policy['settings']}; effective native capture validation pending", flush=True)
    if a.dry_run:
        JOURNAL.update(status="dry_run", command=args)
        print(shlex.join(args))
        return
    preparation_note = (
        "console diagnostics only; no automatic profile or affinity changes"
        if mode in ("diagnostic", "authoring")
        else "performance preparation runs in this same window after the native console gate"
    )
    acceptance_note = (
        "interactive authoring; performance acceptance remains pending" if mode == "authoring" else "longer allocation still requires a measured GO"
    )
    print(f"First-launch mode={mode}; native startup uses {initial_time}; {preparation_note}; {acceptance_note}.", flush=True)
    atomic_json(
        root / "connection.json",
        {
            "session": session,
            "host": "127.0.0.1",
            "port": port,
            "stage": str(stage),
            "stage_sha256": selected_scene["stage_sha256"],
            "log_directory": str(logdir),
            "transport": a.transport,
            "stream": stream,
        },
    )
    if stream is not None:
        print(f"WebRTC stream: Server = {stream['server']}   Signal port = {stream['signal_port']}   Stream port = {stream['stream_port']}", flush=True)
    SESSION_LEASE.launched = True
    proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    SESSION_LEASE.child = proc
    RETAIN_TERMINAL = True
    JOURNAL.update(status="starting", launcher_child_pid=proc.pid, application_started=False)
    if a.transport == "native" and display != login["display"]:
        # the window opens on another monitor; the desktop pointer reaches it through x2x so the Director stays clickable
        bridge = pointer_bridge(root, login, presenting)
        JOURNAL.update(pointer_bridge=bridge)
        print(f"Pointer bridge {bridge['status']} from {login['display']} to {display}: {json.dumps(bridge)}", flush=True)
    stopped = threading.Event()
    preparation = threading.Thread(
        target=prepare_session,
        args=(root, logdir, session, stage, identity, inputs, settings, dimensions, shards, cpus, memory, mode, initial_time, requested_time, stopped, JOURNAL),
        daemon=True,
    )
    preparation.start()

    def telemetry():
        fields = "timestamp,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu"
        with (logdir / "gpu.csv").open("w") as f, (logdir / "session_vram.csv").open("w", newline="") as g:
            rows = csv.writer(g)
            rows.writerow(SESSION_VRAM_COLUMNS)
            inside = False
            while not stopped.is_set():
                job = JOURNAL.state.get("scheduler_job_id")
                query = ["nvidia-smi", "-i", device["uuid"], "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
                result = subprocess.run([*(in_job(job) if inside else []), *query], text=True, capture_output=True)
                if result.returncode != 0 and job and not inside:
                    # a member login session cannot open the card; sample from inside the session's own job instead
                    inside = True
                    continue
                f.write(result.stdout)
                f.flush()
                if job:
                    rows.writerow(session_vram_row(job, device["uuid"], inside=inside))
                    g.flush()
                stopped.wait(knob("OBS_GPU_SAMPLE_S", 1.0))

    sampler = threading.Thread(target=telemetry, daemon=True)
    sampler.start()

    def watch_runtime():
        previous = None
        while not stopped.is_set():
            path = root / "heartbeats/runtime.json"
            try:
                payload = json.loads(path.read_text()) if path.is_file() else None
                health = heartbeat_health(payload, session, knob("OBS_RUNTIME_HEARTBEAT_STALL_S", 30.0))
                health.update(session=session, utc=datetime.now(UTC).isoformat())
            except Exception as exc:
                health = {"session": session, "healthy": False, "reason": f"heartbeat inspection failed: {exc}", "utc": datetime.now(UTC).isoformat()}
            atomic_json(logdir / "runtime_health.json", health)
            status = (health["healthy"], health.get("reason"))
            if status != previous:
                print(f"Runtime health: {json.dumps(health)}", flush=True)
                with (logdir / "runtime_health.jsonl").open("a") as f:
                    f.write(json.dumps(health) + "\n")
                previous = status
            stopped.wait(knob("OBS_RUNTIME_HEARTBEAT_SAMPLE_S", 5.0))

    watcher = threading.Thread(target=watch_runtime, daemon=True)
    watcher.start()
    with (logdir / "isaac.log").open("w") as f:
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()
    code = proc.wait()
    stopped.set()
    sampler.join()
    watcher.join()
    session_path = root / "session.json"
    session_record = json.loads(session_path.read_text()) if session_path.exists() else {}
    job_id = session_record.get("scheduler_job_id") if session_record.get("session") == session else None
    if not job_id:
        candidates = output(
            ["sacct", "--name=obs-" + session[:8], "--starttime=" + accounting_start(record["started_utc"]), "--noheader", "--parsable2", "--format=JobIDRaw,JobName", "-X"]
        )
        matches = [row.split("|")[0] for row in candidates.splitlines() if row.split("|")[1] == "obs-" + session[:8]]
        if len(matches) == 1:
            job_id = matches[0]
    accounting = []
    if job_id:
        for attempt in range(knob("OBS_ACCOUNTING_READ_ATTEMPTS", 3)):
            rows = output(["sacct", "-j", str(job_id), "--noheader", "--parsable2", "--format=JobIDRaw,State,ExitCode,Elapsed"])
            accounting = [dict(zip(("job_id", "state", "exit_code", "elapsed"), row.split("|"), strict=False)) for row in rows.splitlines() if row.strip()]
            parent = next((row for row in accounting if row["job_id"] == str(job_id)), {})
            if parent.get("state") not in (None, "RUNNING", "COMPLETING", "PENDING"):
                break
            time.sleep(knob("OBS_ACCOUNTING_READ_INTERVAL_S", 1.0))
    parent = next((row for row in accounting if row["job_id"] == str(job_id)), {})
    clean = code == 0 and parent.get("state") == "COMPLETED" and parent.get("exit_code") == "0:0"
    atomic_json(
        logdir / "exit.json",
        {
            "session": session,
            "returncode": code,
            "scheduler_job_id": job_id,
            "accounting": accounting,
            "clean_completion": clean,
            "ended_utc": datetime.now(UTC).isoformat(),
        },
    )
    JOURNAL.update(status="completed" if clean else "failed", returncode=code, scheduler_state=parent.get("state", "unavailable"), clean_completion=clean)
    print(
        f"Isaac Sim process status={code} scheduler_state={parent.get('state', 'unavailable')} clean_completion={clean}; logs retained in {logdir}", flush=True
    )
    if code or not clean:
        raise SystemExit(code or 1)


def release_session():
    """Keep live children monitored, then release before the terminal close prompt."""
    if SESSION_LEASE is None or SESSION_LEASE.stream is None:
        return
    recovery = None
    last_report = None
    while not SESSION_LEASE.release():
        if recovery is None and SESSION_LEASE.child is not None and SESSION_LEASE.child.stdout is not None:

            def drain():
                try:
                    with (JOURNAL.directory / "isaac_recovery.log").open("a") as stream:
                        for line in SESSION_LEASE.child.stdout:
                            stream.write(line)
                            stream.flush()
                except Exception as exc:
                    atomic_json(JOURNAL.directory / "recovery_log_failure.json", {"type": type(exc).__name__, "message": str(exc)})

            recovery = threading.Thread(target=drain, daemon=True)
            recovery.start()
        now = time.monotonic()
        if last_report is None or now - last_report >= SESSION_LEASE.report_s:
            if JOURNAL:
                atomic_json(JOURNAL.directory / "session_lock.json", SESSION_LEASE.last_probe)
            print(
                f"Launcher retains session lock until application exit is verified; close an active application normally when finished. Ownership: {SESSION_LEASE.last_probe['blockers']}",
                file=sys.stderr,
                flush=True,
            )
            last_report = now
        time.sleep(SESSION_LEASE.poll_s)
    if JOURNAL:
        atomic_json(JOURNAL.directory / "session_lock.json", SESSION_LEASE.last_probe)


def cli():
    global RETAIN_TERMINAL
    try:
        main()
    except Exception as exc:
        RETAIN_TERMINAL = True
        if JOURNAL:
            JOURNAL.fail(exc)
        print(f"Launcher error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
    finally:
        release_session()
        if RETAIN_TERMINAL and sys.stdin.isatty():
            input("Press Enter to close this terminal. ")


if __name__ == "__main__":
    cli()
