"""We build, supervise, close and verify one renderer arm of a pair as an external launcher process, judging it by its outputs and never by its exit code."""

from __future__ import annotations

import collections
import contextlib
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

from PIL import Image  # decode and size check of every archived PNG
from tqdm import tqdm  # progress over the archived step folders

from r2p_harness import base, export, knobs, pairs, perception_gate, slurm, streams
from r2p_harness.knobs import knob_bool, knob_float, knob_int, knob_str

# the launch modes are the heads the base adapter knows how to build
LAUNCH_MODES = tuple(base.LAUNCH_MODE_FLAGS)
ARGV_NAME = "launcher.argv.json"
LOG_NAME = "launcher.log"
RECEIPT_NAME = "arm_receipt.json"
SESSION_CLOSE_LOG_NAME = "session_close.log"
RUN_DIR = "run"
METRICS_DIR = "metrics"
# both bases' storage guards accept this folder name (F/compat_evidence/storage_guard.out); a launch takes the plan's storage_dir_name, this default only names where a prior arm's images sit
STORAGE_DIR = base.STORAGE_DIR_CANDIDATES[0]
# the frame.json of every archived step names the two images verify_arm decodes, through the paired renderer keys of base.RENDERERS
FRAME_FILE = base.FRAME_FILE
COMPLETED_STATE = base.FLIGHT_COMPLETED_STATE
RECEIPT_REQUIRED = ("pair_id", "arm", "run_id", "wall_s", "exit_status", "started_utc", "ended_utc", "accepted", "reasons", "paths")
SETTINGS_KEYS = (
    "scene_source", "group1_scene_mode", "controller", "checkpoint", "episodes", "max_steps", "abort_every",
    "abort_trigger_step", "display_speed", "capture_every", "resolution_w", "resolution_h", "pt_spp", "save_mode",
    "keep_episodes", "device",
)
# the optional scenario key holding R2P_CONFIG_SET edits (plan W04), present only when non-empty
CONFIG_SET_KEY = "config_set"
# the keys of the plan's base block that launching, closing and counting frames read; the plan's dry validation is not among them because plan builds the argvs before it validates them
PLAN_BASE_KEYS = ("root", "interpreter", "storage_dir_name", "optional_pins", "save_intervals", "session_close_supported", pairs.CONDITIONS_KEY)
# a run launches only argvs the base validated at plan time and holds every arm to the planned run-config dimensions, so run_arm also requires both
RUN_BASE_KEYS = (*PLAN_BASE_KEYS, pairs.DIMENSIONS_KEY, pairs.DRY_VALIDATION_KEY)
# concurrent arm processes inside one allocation, each owning the arms at plan positions p with p % workers equal to its index
ARM_WORKERS_KNOB = "R2P_ARM_WORKERS"
# the port distance between two livestream workers, so worker w binds the configured signal and UDP ports plus w times this stride
STREAM_PORT_STRIDE_KNOB = "R2P_STREAM_PORT_STRIDE"
# the highest TCP or UDP port number
_PORT_MAX = 65535
# the knobs besides the scenario settings that shape a launcher argv, sealed by plan.json: run takes each from the plan's knob snapshot and refuses an environment that sets another value; the worker count places each livestream arm on its worker's ports
ARGV_KNOBS = ("R2P_LAUNCH_MODE", "R2P_FACTORY_ROOT", "R2P_STREAM_PUBLIC_IP", "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT", "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", ARM_WORKERS_KNOB, STREAM_PORT_STRIDE_KNOB)
# the launch modes whose head carries the livestream kit arguments and so binds fixed ports
PORT_MODES = tuple(mode for mode, head in base.LAUNCH_MODE_FLAGS.items() if any(value == "harness.kit_args" for value, _flag in head))
# the knobs only a port mode reads, which a portless plan leaves unread
STREAM_KNOBS = ("R2P_STREAM_PUBLIC_IP", "R2P_STREAM_SIGNAL_PORT", "R2P_STREAM_UDP_PORT", "R2P_STREAM_WIDTH", "R2P_STREAM_HEIGHT", STREAM_PORT_STRIDE_KNOB)
# schema r2p-records-v2 enum lifecycle: who ended the launcher process
LIFECYCLE_EXITED = "exited_after_flight"
LIFECYCLE_CLOSED = "session_closed_by_harness"
LIFECYCLE_TERMINATED = "terminated_by_harness"
# close outcomes of base.close_session that mean the base accepted our close request
CLOSE_ACCEPTED_OUTCOMES = ("requested", "unconfirmed")
# close outcomes that leave open whether the base received the request, settled only by read-only session evidence
CLOSE_UNSETTLED_OUTCOMES = ("unknown", "error")
# the outcome we record when the launcher had exited before the close decision, so no close was sent
CLOSE_NOT_SENT = "not_sent"
# what a malformed session_link.json, session.json or status.json raises inside the base readers; supervision reports it and carries on
_SESSION_READ_ERRORS = (ValueError, TypeError, AttributeError, OSError)
_HARNESS_PREFIX = "harness."
_LIVESTREAM_PREFIX = "--/exts/omni.kit.livestream.app/primaryStream/"
_TAILSCALE_INTERFACE = "tailscale0"
_INET_PATTERN = re.compile(r"\binet\s+(\d{1,3}(?:\.\d{1,3}){3})/\d+")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_PROBED_INTERVALS: dict[str, dict] = {}
# job 26431 (attempt _probe_v13/r2p_20261026T062254Z_7f775cd9): the first of two viz_kit workers flew 1 x 600 steps in wall_s 141.512 (its arm_receipt.json) while the second waited without a log line until it exited
ARM_WALL_S_PER_STEP_KNOB = "R2P_ARM_WALL_S_PER_STEP"
# the per-arm process peak a worker count is held to against the grant: job 26431 run_receipt.json gpu_peak_process_mib 9184 and 9492, job 26422 9162 to 9440
ARM_PEAK_MIB_KNOB = "R2P_ARM_PEAK_MIB"


class ArmInterrupted(BaseException):
    """We raise this inside a worker's supervision when cli run was interrupted, so run_arm ends the launcher and writes a rejecting receipt before the worker stops."""


def launch_mode() -> str:
    """We read the launch mode knob, viz_kit by default because it binds no stream port, and refuse a value outside the modes the base adapter builds."""
    mode = knob_str("R2P_LAUNCH_MODE", "viz_kit")
    if mode not in LAUNCH_MODES:
        raise ValueError(f"R2P_LAUNCH_MODE={mode!r} is not one of {LAUNCH_MODES}")
    return mode


def stream_public_ip() -> str:
    """We take the livestream public IP from R2P_STREAM_PUBLIC_IP or read it from the tailscale0 interface, failing loudly when neither yields one."""
    configured = knob_str("R2P_STREAM_PUBLIC_IP", "")
    if configured:
        return configured
    tool = shutil.which("ip")
    if tool is None:
        raise RuntimeError(f"R2P_STREAM_PUBLIC_IP is unset and no ip tool is on PATH, so the {_TAILSCALE_INTERFACE} address cannot be read")
    command = [tool, "-4", "-o", "addr", "show", _TAILSCALE_INTERFACE]
    print(f"stream_public_ip detecting address with {' '.join(command)}", flush=True)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    match = _INET_PATTERN.search(result.stdout)
    if result.returncode != 0 or match is None:
        raise RuntimeError(f"no IPv4 address on {_TAILSCALE_INTERFACE}: exit={result.returncode} stdout={result.stdout.strip()!r} stderr={result.stderr.strip()!r}; set R2P_STREAM_PUBLIC_IP")
    print(f"stream_public_ip detected {match.group(1)} on {_TAILSCALE_INTERFACE}", flush=True)
    return match.group(1)


def arm_workers() -> int:
    """We read the arm worker count and refuse a count below one, naming the configured value."""
    workers = knob_int(ARM_WORKERS_KNOB, 1)
    if workers < 1:
        raise ValueError(f"{ARM_WORKERS_KNOB}={workers}: configured {workers} workers, at least 1 required")
    return workers


def stream_ports(worker: int, workers: int) -> dict:
    """We give livestream worker WORKER of WORKERS its signal and UDP ports, the configured base ports plus the worker index times R2P_STREAM_PORT_STRIDE, refusing a table whose ports leave the port range or repeat across workers."""
    signal_base = knob_int("R2P_STREAM_SIGNAL_PORT", 49100)
    udp_base = knob_int("R2P_STREAM_UDP_PORT", 47998)
    stride = knob_int(STREAM_PORT_STRIDE_KNOB, 10)
    if not 0 <= worker < workers:
        raise ValueError(f"worker index {worker} lies outside 0..{workers - 1} for {ARM_WORKERS_KNOB}={workers}")
    table = [{"worker": index, "signal_port": signal_base + index * stride, "udp_port": udp_base + index * stride} for index in range(workers)]
    used = [port for row in table for port in (row["signal_port"], row["udp_port"])]
    outside = sorted(port for port in used if not 1 <= port <= _PORT_MAX)
    repeated = sorted({port for port in used if used.count(port) > 1})
    if outside or repeated:
        raise ValueError(f"livestream port table for {ARM_WORKERS_KNOB}={workers} with R2P_STREAM_SIGNAL_PORT={signal_base} R2P_STREAM_UDP_PORT={udp_base} {STREAM_PORT_STRIDE_KNOB}={stride} gives ports outside 1..{_PORT_MAX} {outside} or repeated ports {repeated}; every worker needs its own signal and UDP port, so choose a stride that keeps the {workers} workers apart")
    return table[worker]


def arm_worker_index(plan: dict, run_id: str, workers: int) -> int:
    """We place the arm RUN_ID on a worker by its position in plan order, so the assignment, and with it a livestream arm's ports, is fixed at plan time and disjoint across workers."""
    order = [arm["run_id"] for pair in plan["pairs"] for arm in pair["arms"]]
    if run_id not in order:
        raise ValueError(f"run id {run_id!r} is not an arm of plan {plan.get('attempt_id')!r}; planned {order}")
    return order.index(run_id) % workers


def worker_assignment(plan: dict, workers: int) -> dict[int, list[str]]:
    """We list the run ids each worker owns, in plan order."""
    table: dict[int, list[str]] = {index: [] for index in range(workers)}
    for pair in plan["pairs"]:
        for arm in pair["arms"]:
            table[arm_worker_index(plan, arm["run_id"], workers)].append(arm["run_id"])
    return table


@contextlib.contextmanager
def plan_knobs(plan: dict):
    """We take every argv-shaping knob from the plan's knob snapshot for the duration of the block, refusing an environment that explicitly sets another value with both named, and restore the environment afterwards."""
    snapshot = plan.get("knob_snapshot") if isinstance(plan.get("knob_snapshot"), dict) else {}
    saved = {name: os.environ.get(name) for name in ARGV_KNOBS}
    planned_mode = snapshot.get("R2P_LAUNCH_MODE")
    adopted, conflicts = {}, []
    for name in ARGV_KNOBS:
        planned = snapshot.get(name)
        raw = saved[name]
        if planned is None:
            # the plan never read this knob, so it shaped no planned argv and the environment keeps it
            adopted[name] = {"planned": None, "environment": raw, "taken_from": "environment, not read at plan time"}
            continue
        if name in STREAM_KNOBS and planned_mode not in PORT_MODES:
            # knobs.snapshot records the raw environment text of a knob no reader asked for, so a portless plan carries stream values that shaped no argv
            adopted[name] = {"planned": None, "environment": raw, "taken_from": f"environment, a {planned_mode} plan builds no stream argument"}
            continue
        if raw not in (None, "") and knobs.cast_value(name, raw, type(planned)) != planned:
            conflicts.append(f"{name}: the environment sets {raw!r} but plan.json sealed {planned!r}")
            continue
        adopted[name] = {"planned": planned, "environment": raw, "taken_from": "plan.json knob_snapshot"}
    if conflicts:
        raise ValueError(f"plan_knobs refuses attempt {plan.get('attempt_id')!r}: {'; '.join(conflicts)}; the base validated the argvs those planned values build, so unset the variable, set it to the planned value or plan again")
    try:
        for name, entry in adopted.items():
            if entry["planned"] is not None:
                os.environ[name] = str(entry["planned"])
        print(f"plan_knobs attempt_id={plan.get('attempt_id')} adopted={ {name: entry['planned'] for name, entry in adopted.items() if entry['planned'] is not None} } left_to_environment={[name for name, entry in adopted.items() if entry['planned'] is None]}", flush=True)
        yield adopted
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def kit_args(worker: int = 0, workers: int = 1) -> str:
    """We build the livestream kit arguments of the run-verified template (agent4.md, question set 1, section 10) from the stream knobs, on the ports of livestream worker WORKER of WORKERS."""
    address = stream_public_ip()
    ports = stream_ports(worker, workers)
    signal_port, udp_port = ports["signal_port"], ports["udp_port"]
    width = knob_int("R2P_STREAM_WIDTH", 1920)
    height = knob_int("R2P_STREAM_HEIGHT", 1080)
    if min(width, height) < 1:
        raise ValueError(f"stream knobs must be positive, detected signal_port={signal_port} udp_port={udp_port} width={width} height={height}")
    parts = [
        f"{_LIVESTREAM_PREFIX}publicIp={address}",
        f"{_LIVESTREAM_PREFIX}signalPort={signal_port}",
        f"{_LIVESTREAM_PREFIX}streamPort={udp_port}",
        f"{_LIVESTREAM_PREFIX}allowDynamicResize=false",
        f"--/app/window/width={width}",
        f"--/app/window/height={height}",
        f"--/app/renderer/resolution/width={width}",
        f"--/app/renderer/resolution/height={height}",
    ]
    return " ".join(parts)


def arm_paths(arm_root: Path, run_id: str, storage_dir_name: str = STORAGE_DIR) -> dict:
    """We derive the arm paths of README section 4 from its root, run id and the storage folder name the plan chose."""
    if storage_dir_name not in base.STORAGE_DIR_CANDIDATES:
        raise ValueError(f"storage folder name {storage_dir_name!r} is not one of the base candidates {base.STORAGE_DIR_CANDIDATES}")
    root = Path(arm_root)
    run_dir = root / RUN_DIR / run_id
    return {
        "arm_root": root,
        "argv_json": root / ARGV_NAME,
        "launcher_log": root / LOG_NAME,
        "receipt": root / RECEIPT_NAME,
        "session_close_log": root / SESSION_CLOSE_LOG_NAME,
        "retention_root": root / RUN_DIR,
        "run_dir": run_dir,
        "out_dir": run_dir / METRICS_DIR,
        "status_json": run_dir / METRICS_DIR / base.STATUS_FILE,
        "storage_root": run_dir / storage_dir_name,
    }


def arm_run_id(arm_root: Path) -> str:
    """We read the run id back from an arm root, which README section 4 fixes as pairs/<pair_id>/<arm>."""
    root = Path(arm_root)
    arm = root.name
    pair_id = root.parent.name
    if arm not in pairs.ARMS or not _HEX16.match(pair_id):
        raise ValueError(f"arm root {root} is not pairs/<pair_id>/<arm>: detected pair_id={pair_id!r} arm={arm!r}, arms {pairs.ARMS}")
    return f"{pair_id}_{arm}"


def plan_base(plan: dict, keys=PLAN_BASE_KEYS) -> dict:
    """We return the plan's base block, refusing a plan without one or one that lacks any of KEYS."""
    block = plan.get("base")
    if not isinstance(block, dict):
        raise ValueError(f"plan {plan.get('attempt_id')!r} has no base block (schema_version {plan.get('schema_version')!r}, derivation_version {plan.get('derivation_version')!r}); this harness launches only plans that recorded the base they were validated against, so plan again")
    missing = [key for key in keys if key not in block]
    if missing:
        raise ValueError(f"plan {plan.get('attempt_id')!r} base block lacks {missing}; detected keys {sorted(block)}, required {list(keys)}")
    return block


def save_intervals_from(raw) -> dict:
    """We turn recorded save intervals, whose JSON keys are strings, into integer save modes mapped to an interval or None, refusing an empty or malformed table."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"save intervals must be a non-empty mapping of save mode to archive interval, detected {raw!r}")
    try:
        intervals = {int(mode): (None if interval is None else int(interval)) for mode, interval in raw.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"save intervals {raw!r} do not cast to integer modes and intervals") from exc
    bad = {mode: interval for mode, interval in intervals.items() if interval is not None and interval < 1}
    if bad:
        raise ValueError(f"save intervals {bad} are below 1; expected None for a mode that archives nothing or a positive step interval")
    return intervals


def recorded_base_root(arm_root: Path):
    """We return the base root an arm was launched against, read from its launcher.argv.json, and None when the arm has no argv record."""
    path = Path(arm_root) / ARGV_NAME
    if not path.is_file():
        return None
    doc = _read_json(path)
    if not isinstance(doc, dict):
        raise ValueError(f"{path} is not a readable JSON object, detected {type(doc).__name__}; expected the argv record write_argv leaves before a launch")
    if doc.get("base_root"):
        recorded, source = doc["base_root"], doc.get("base_root_source") or base.SOURCE_KNOB
    elif doc.get("cwd"):
        # the v1 harness recorded no base_root but launched from the base root, so its cwd names the base
        recorded, source = doc["cwd"], base.SOURCE_KNOB
    else:
        raise ValueError(f"{path} records neither base_root nor cwd; detected keys {sorted(doc)}")
    try:
        root = base.base_root_from(recorded, source)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"the arm's argv record {path} names base root {recorded} (source {source}), which is no longer usable: {exc}; pass the save intervals from the attempt's plan.json to verify this arm without that base") from exc
    print(f"recorded_base_root arm_root={arm_root} base_root={root.path} source={root.source} record={path}", flush=True)
    return root


def probed_save_intervals(base_root=None) -> dict:
    """We ask a base, the configured one when BASE_ROOT is None, for its storage save intervals through the profile probe, once per base root, for callers that hold no plan."""
    root = base.resolve_base_root() if base_root is None else (base_root if isinstance(base_root, base.BaseRoot) else base.base_root_from(base_root, base.SOURCE_KNOB))
    key = root.path.as_posix()
    if key in _PROBED_INTERVALS:
        print(f"probed_save_intervals hit base_root={key} intervals={_PROBED_INTERVALS[key]}", flush=True)
        return dict(_PROBED_INTERVALS[key])
    print(f"probed_save_intervals miss base_root={key} source={root.source}: running the profile probe because the caller passed no plan save intervals", flush=True)
    intervals = base.save_intervals(base.run_probe(root, "profile"))
    _PROBED_INTERVALS[key] = intervals
    print(f"probed_save_intervals stored base_root={key} intervals={intervals}", flush=True)
    return dict(intervals)


def archived_steps(max_steps: int, capture_every: int, save_mode: int, save_intervals) -> list[int]:
    """We list the control steps whose frame pair the base archives under one episode, from the settings and the base's save intervals."""
    intervals = save_intervals_from(save_intervals)
    if save_mode not in intervals:
        raise ValueError(f"save_mode={save_mode!r} is not one of the base save modes {sorted(intervals)}")
    if max_steps < 1 or capture_every < 1:
        raise ValueError(f"max_steps={max_steps} and capture_every={capture_every} must both be at least 1")
    return base.archived_steps(max_steps, capture_every, intervals[save_mode])


def expected_frame_pairs(plan: dict) -> int:
    """We count the frame pairs one arm of PLAN archives at most, from its settings and the save intervals the plan recorded from the base: the planned maximum, which an arm stopped at its coverage target undercuts and verify_arm counts from its flown steps."""
    settings = plan["settings"]
    block = plan_base(plan, ("save_intervals",))
    steps = archived_steps(int(settings["max_steps"]), int(settings["capture_every"]), int(settings["save_mode"]), block["save_intervals"])
    count = int(settings["episodes"]) * len(steps)
    print(f"expected_frame_pairs attempt_id={plan.get('attempt_id')} episodes={settings['episodes']} archived_steps_per_episode={len(steps)} frame_pairs={count} save_mode={settings['save_mode']} capture_every={settings['capture_every']}", flush=True)
    return count


def config_set_edits(settings: dict) -> list[str]:
    """We turn the scenario's config_set into FIELD=JSON_VALUE edits in recorded order, accepting a mapping, a list of field and value pairs or a list of edit strings, and refusing any other shape."""
    raw = settings.get(CONFIG_SET_KEY)
    if raw is None or raw == "" or raw == [] or raw == {}:
        return []
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list) and all(isinstance(item, (list, tuple)) and len(item) == 2 for item in raw):
        items = [tuple(item) for item in raw]
    elif isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        items = []
        for item in raw:
            field, sep, text = item.partition("=")
            if not sep:
                raise ValueError(f"config_set edit {item!r} has no '='; expected FIELD=JSON_VALUE")
            try:
                items.append((field, json.loads(text)))
            except ValueError as exc:
                raise ValueError(f"config_set edit {item!r}: value {text!r} is not JSON") from exc
    else:
        raise ValueError(f"settings {CONFIG_SET_KEY} detected {raw!r}; expected a mapping of field to JSON value, a list of [field, value] pairs or a list of FIELD=JSON_VALUE strings")
    edits = []
    for field, value in items:
        if not isinstance(field, str) or not field.strip() or "=" in field or field != field.strip():
            raise ValueError(f"config_set field {field!r} must be a non-empty dotted name without '=' or surrounding spaces")
        edits.append(f"{field}={json.dumps(value, separators=(',', ':'))}")
    return edits


def launcher_argv(plan: dict, pair: dict, arm, settings: dict) -> dict:
    """We build the exact argv, cwd and environment that launch one arm in the configured mode from the base adapter's flag table and the plan's base block."""
    _check_settings(settings)
    _check_pair_in_plan(plan, pair, settings)
    block = plan_base(plan)
    entry = _arm_entry(pair, arm)
    label = entry["arm"]
    run_id = entry["run_id"]
    expected_run_id = f"{pair['pair_id']}_{label}"
    if run_id != expected_run_id:
        raise ValueError(f"arm run_id {run_id!r} differs from {expected_run_id!r} required by README section 4")
    seed = int(pair["seeds"]["initial_conditions"])
    if int(pair.get("launcher_seed", seed)) != seed:
        raise ValueError(f"pair {pair['pair_id']} launcher_seed {pair.get('launcher_seed')} differs from its initial_conditions seed {seed}")
    # the base refuses a seed above its range before Kit, but reseeds later episodes unchecked, so the last episode seed is checked here
    streams.episode_seeds(seed, int(settings["episodes"]), int(plan["seed_max"]))
    storage_dir_name = block["storage_dir_name"]
    paths = arm_paths(Path(entry["arm_root"]), run_id, storage_dir_name)
    root = base.resolve_base_root(planned=block["root"])
    python = base.interpreter()
    if str(python) != str(block["interpreter"]):
        raise ValueError(f"Isaac Lab interpreter detected {python} differs from the planned {block['interpreter']}; the plan probed and validated the base with the planned one, so set R2P_ISAACLAB_ROOT back or plan again")
    optional = [str(pin) for pin in block["optional_pins"]]
    unknown_pins = [pin for pin in optional if pin not in base.OPTIONAL_PINS]
    if unknown_pins:
        raise ValueError(f"plan base block optional_pins {optional} name {unknown_pins} outside the base adapter's {base.OPTIONAL_PINS}")
    mode = launch_mode()
    workers = arm_workers()
    worker = arm_worker_index(plan, run_id, workers)
    factory_root = knob_str("R2P_FACTORY_ROOT", "")
    device = str(settings["device"])
    harness = {
        "observation_source": base.OBSERVATION_SOURCE,
        "seed": str(seed),
        "run_id": run_id,
        "out_dir": str(paths["out_dir"]),
        "factory_root": factory_root,
        "storage_root": str(paths["storage_root"]),
        "retention_root": str(paths["retention_root"]),
        "device": device,
    }
    # the stream address and the worker's ports are looked up only for a mode whose head carries kit arguments
    ports = None
    if mode in PORT_MODES:
        ports = stream_ports(worker, workers)
        harness["kit_args"] = kit_args(worker, workers)
    argv = [str(python), *base.PYTHON_FLAGS, "-m", base.LAUNCHER_MODULE]
    for value, flag in base.LAUNCH_MODE_FLAGS[mode]:
        argv += _flag_items(flag, value, settings, harness, literal=True)
    for source, flag in base.LAUNCH_FLAGS:
        argv += _flag_items(flag, source, settings, harness, literal=False)
    conditions = block[pairs.CONDITIONS_KEY]
    condition_items = base.condition_argv(conditions)
    survey = conditions[base.SURVEY_MODE_FIELD]
    survey_items = [base.SET_FLAG, survey["edit"]] if survey["route"] == base.SURVEY_ROUTE_SET else []
    argv += condition_items
    edits = config_set_edits(settings)
    argv += [item for pin in base.HARNESS_SET_PINS for item in (base.SET_FLAG, pin)]
    argv += optional
    argv += survey_items
    argv += [item for edit in edits for item in (base.SET_FLAG, edit)]
    # a gated plan's arm names the attempt's gate spec and its stream after the edits; an ungated plan's argv is unchanged
    gate_items = perception_gate.launcher_items(plan, label)
    argv += gate_items
    env, env_subset = base.child_env(root)
    # a concurrent worker flies with the Kit cache slot cli run reserved for it, so its Kit never waits on another worker's cache
    worker_env = dict(WORKER_ENV.get(worker, {})) if workers > 1 else {}
    env.update(worker_env)
    env_subset["worker_env"] = worker_env
    omitted = [flag for flag in base.OMIT_WHEN_EMPTY if flag not in argv]
    digest = argv_sha256(argv)
    planned_digest = None
    if pairs.DRY_VALIDATION_KEY in block:
        planned_digest = _planned_argv_sha256(plan, block[pairs.DRY_VALIDATION_KEY], run_id)
        if digest != planned_digest:
            snapshot = plan.get("knob_snapshot") or {}
            planned_knobs = {name: snapshot.get(name) for name in ARGV_KNOBS}
            raise ValueError(f"launcher_argv refuses {run_id}: argv_sha256 detected {digest} differs from the planned {planned_digest} the base validated at plan time (base.{pairs.DRY_VALIDATION_KEY}.arms); launch mode now {mode!r} against the plan's R2P_LAUNCH_MODE={planned_knobs['R2P_LAUNCH_MODE']!r}, factory root now {factory_root!r} against the plan's R2P_FACTORY_ROOT={planned_knobs['R2P_FACTORY_ROOT']!r}, workers now {workers} against the plan's {ARM_WORKERS_KNOB}={planned_knobs[ARM_WORKERS_KNOB]!r}, kit_args now {harness.get('kit_args')!r}; plan knob snapshot {planned_knobs}; restore the planned knobs or plan again")
    print(f"launcher_argv pair_id={pair['pair_id']} arm={label} run_id={run_id} mode={mode} worker={worker}/{workers} stream_ports={ports} seed={seed} argv_len={len(argv)} argv_sha256={digest[:16]} planned_argv_sha256={'draft plan, not validated yet' if planned_digest is None else planned_digest[:16]} cwd={root.path} base_root_source={root.source} optional_pins={optional} survey_mode={survey['value']} survey_route={survey['route']} condition_argv={condition_items} config_set={edits} gate_argv={gate_items} omitted_flags={omitted} scrubbed_env={env_subset['scrubbed']} out_dir={paths['out_dir']} storage_root={paths['storage_root']}", flush=True)
    return {
        "pair_id": pair["pair_id"],
        "arm": label,
        "run_id": run_id,
        "launch_mode": mode,
        "worker_index": worker,
        "workers": workers,
        "stream_ports": ports,
        "seed": seed,
        "argv": argv,
        "cwd": str(root.path),
        "env": env,
        "env_subset": env_subset,
        "interpreter": str(python),
        "base_root": str(root.path),
        "base_root_source": root.source,
        "storage_dir_name": storage_dir_name,
        "optional_pins": optional,
        "survey_mode": survey["value"],
        "survey_route": survey["route"],
        "condition_argv": condition_items,
        "config_set": edits,
        "factory_root_requested": factory_root,
        "device": device,
        "omitted_flags": omitted,
        "argv_sha256": digest,
        "argv_sha256_planned": planned_digest,
        "paths": {key: str(value) for key, value in paths.items()},
    }


def argv_sha256(argv) -> str:
    """We digest the launcher's own arguments of ARGV exactly as the validate probe does (base_probe validate), so a run can prove it launches the argv the base judged."""
    return hashlib.sha256(json.dumps(base.launcher_args(argv)).encode("utf-8")).hexdigest()


def write_argv(arm_root: Path, spec: dict) -> Path:
    """We record the exact argv, cwd, base root and environment subset of a launch, including the scrubbed names, before it starts."""
    keys = ("pair_id", "arm", "run_id", "launch_mode", "worker_index", "workers", "stream_ports", "seed", "argv", "argv_sha256", "argv_sha256_planned", "cwd", "env_subset", "interpreter", "base_root", "base_root_source", "storage_dir_name", "optional_pins", "survey_mode", "survey_route", "condition_argv", "config_set", "factory_root_requested", "device", "omitted_flags", "paths")
    doc = {key: spec[key] for key in keys}
    doc["written_utc"] = _utc_now()
    path = _atomic_write_json(Path(arm_root) / ARGV_NAME, doc)
    print(f"write_argv path={path} bytes={path.stat().st_size} run_id={spec['run_id']} mode={spec['launch_mode']} scrubbed_env={spec['env_subset']['scrubbed']}", flush=True)
    return path


def supervision_knobs() -> dict:
    """We resolve the supervision knobs in one place so plans record them and runs use the same documented defaults."""
    values = {
        "skip_completed": knob_bool("R2P_SKIP_COMPLETED", True),
        "poll_s": base.poll_interval_s(),
        "progress_print_s": base.progress_print_interval_s(),
        "stall_window_s": knob_float("R2P_STALL_WINDOW_S", 900.0),
        "kill_grace_s": slurm.kill_grace_s(),
    }
    if values["stall_window_s"] <= 0:
        raise ValueError(f"R2P_STALL_WINDOW_S={values['stall_window_s']} must be positive")
    return values


def check_worker_wait(settings: dict, workers: int, stall_window_s: float) -> dict:
    """We refuse a worker count whose arms, flown one at a time as the two viz_kit workers of job 26431 flew, would leave a waiting arm silent past the stall window, while Kit cache isolation is off, naming both values."""
    per_step = knob_float("R2P_ARM_WALL_S_PER_STEP", 0.236)
    if per_step <= 0:
        raise ValueError(f"{ARM_WALL_S_PER_STEP_KNOB}={per_step}: configured {per_step} s per step, a positive measured arm wall per step required")
    steps = int(settings["episodes"]) * int(settings["max_steps"])
    wait_s = (workers - 1) * steps * per_step
    isolated = kit_cache_isolation()
    print(f"check_worker_wait workers={workers} steps_per_arm={steps} {ARM_WALL_S_PER_STEP_KNOB}={per_step} serialized_wait_s={wait_s:.0f} stall_window_s={stall_window_s} kit_cache_isolation={isolated}", flush=True)
    # with Kit cache isolation on the guard is off by decision (D-jwei-025, D-jwei-028): the slot runs 26460 and 26469 captured at once, but so did three shared-cache runs, so slots are not shown to prevent the wait and a recurrence ends the waiting arm as stalled
    if workers > 1 and wait_s >= stall_window_s and not isolated:
        raise ValueError(f"{ARM_WORKERS_KNOB}={workers} refused: in job 26431 a second viz_kit arm wrote nothing until the first launcher exited, so with {steps} steps per arm at {per_step} s per step ({ARM_WALL_S_PER_STEP_KNOB}) a waiting arm would sit silent for detected {wait_s:.0f} s against the configured stall window R2P_STALL_WINDOW_S={stall_window_s} and be ended as stalled; run with {ARM_WORKERS_KNOB}=1 until the wait is explained, and never widen the stall window to fit it")
    return {"workers": workers, "steps_per_arm": steps, "wall_s_per_step": per_step, "serialized_wait_s": wait_s, "stall_window_s": stall_window_s, "kit_cache_isolation": isolated}


def kit_cache_isolation() -> bool:
    """We read whether concurrent workers each fly with their own Kit cache slot (base.kit_cache_slot)."""
    return knob_bool("R2P_KIT_CACHE_ISOLATION", True)


def check_kit_cache_slots(workers: int) -> dict:
    """We refuse concurrent isolated workers that R2P_KIT_CACHE_SLOTS cannot all seat, and a relative R2P_KIT_CACHE_ROOT, naming detected against configured."""
    isolated = kit_cache_isolation()
    if workers <= 1 or not isolated:
        return {"workers": workers, "kit_cache_isolation": isolated, "slots": None, "root": None}
    slots, root = base.kit_cache_slots(), base.kit_cache_root()
    print(f"check_kit_cache_slots workers={workers} R2P_KIT_CACHE_SLOTS={slots} R2P_KIT_CACHE_ROOT={root}", flush=True)
    if slots < workers:
        raise ValueError(f"{ARM_WORKERS_KNOB}={workers} refused: each concurrent worker holds its own Kit cache slot, detected {workers} workers against the configured R2P_KIT_CACHE_SLOTS={slots}; raise the slot count or lower the worker count")
    return {"workers": workers, "kit_cache_isolation": isolated, "slots": slots, "root": str(root)}


def arm_peak_mib() -> int:
    """We read the per-arm GPU memory peak a worker count is held to against the grant, refusing a value below one; the documented default was measured on ungated arms, with no segmentation model in the flight process."""
    peak = knob_int("R2P_ARM_PEAK_MIB", 9492)
    if peak < 1:
        raise ValueError(f"{ARM_PEAK_MIB_KNOB}={peak}: configured {peak} MiB, a positive measured per-arm peak required")
    return peak


def check_gated_worker_peak(plan: dict, workers: int) -> None:
    """We refuse concurrent workers for a gated plan unless R2P_ARM_PEAK_MIB is set to a measured gated peak: the documented default was measured without the model in the flight process, so it would admit workers whose real peak is unmeasured."""
    if plan.get(pairs.GATE_KEY) is None or workers <= 1:
        return
    # a plan records this deferred knob at its default when it is unset, and run adopts that value, so only a value other than the default counts as measured
    peak = arm_peak_mib()
    default = knobs.default_of(ARM_PEAK_MIB_KNOB)
    print(f"check_gated_worker_peak workers={workers} {ARM_PEAK_MIB_KNOB}={peak} documented_default={default}", flush=True)
    if peak == default:
        raise ValueError(f"{ARM_WORKERS_KNOB}={workers} refused for gated plan {plan.get('attempt_id')!r}: {ARM_PEAK_MIB_KNOB} detected {peak} against the documented ungated default {default}, which was measured without the segmentation model in the flight process; fly one worker, read run_receipt.json per_process_peak_mib, and set {ARM_PEAK_MIB_KNOB} to that measured gated peak before planning more workers")


def check_worker_budget(workers: int, budget_mib) -> dict:
    """We refuse a worker count whose concurrent arms at the measured per-arm peak exceed the grant's memory budget, printing detected against configured."""
    peak = arm_peak_mib()
    need = workers * peak
    print(f"check_worker_budget workers={workers} {ARM_PEAK_MIB_KNOB}={peak} need_mib={need} budget_mib={budget_mib}", flush=True)
    if not isinstance(budget_mib, (int, float)) or budget_mib <= 0:
        raise ValueError(f"check_worker_budget: the grant's budget_mib detected {budget_mib!r}, a positive jwst-gpu-budget value required before {workers} workers launch")
    if need > budget_mib:
        raise ValueError(f"{ARM_WORKERS_KNOB}={workers} refused: {workers} arms at {peak} MiB each ({ARM_PEAK_MIB_KNOB}) need detected {need} MiB against the grant's configured budget_mib {budget_mib}; request more slices or fewer workers")
    return {"workers": workers, "arm_peak_mib": peak, "need_mib": need, "budget_mib": budget_mib}


# worker index -> environment cli run reserved for that worker's launches (its Kit cache slot)
WORKER_ENV: dict[int, dict] = {}


def arm_accepted(outputs_accepted: bool, termination, exit_status, ecc_problems: list[str]) -> bool:
    """We accept an arm only when its outputs pass, the harness did not end it, the launcher exited 0 and its ECC window is clean (standard section 17: outputs written across a memory fault are not kept; the arm flies again once its run directory is moved aside)."""
    return bool(outputs_accepted) and termination is None and exit_status == 0 and not ecc_problems


def run_arm(plan: dict, pair: dict, arm, settings: dict, stop: threading.Event | None = None) -> dict:
    """We launch one arm, watch its liveness on a stall window, close its session once the flight is done, verify its outputs and write the receipt; elapsed time alone never ends a run, and a set STOP ends it as interrupted."""
    block = plan_base(plan, RUN_BASE_KEYS)
    spec = launcher_argv(plan, pair, arm, settings)
    paths = {key: Path(value) for key, value in spec["paths"].items()}
    arm_root = pairs.refuse_forbidden_root(paths["arm_root"], "run_arm")
    label, run_id, pair_id = spec["arm"], spec["run_id"], spec["pair_id"]
    supervision = supervision_knobs()
    skip_completed = supervision["skip_completed"]
    previous = load_receipt(arm_root)
    if previous is not None and previous.get("accepted") is True and skip_completed:
        print(f"arm skip pair_id={pair_id} arm={label} run_id={run_id}: receipt {paths['receipt']} says accepted and R2P_SKIP_COMPLETED={skip_completed}", flush=True)
        return previous
    if paths["run_dir"].exists():
        previous_accepted = None if previous is None else previous.get("accepted")
        raise FileExistsError(f"run_arm refuses to launch into existing {paths['run_dir']}: the launcher opens its telemetry files exclusively (agent4.md, question set 1, section 4); move the stale run directory aside first, previous receipt accepted={previous_accepted}")
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError(f"run_arm refuses to launch pair_id={pair_id} arm={label} outside a Slurm job: SLURM_JOB_ID is unset and GPU access comes from the scheduler")
    poll_s, stall_window_s, kill_grace_s = supervision["poll_s"], supervision["stall_window_s"], supervision["kill_grace_s"]
    # the granted card is pinned by UUID before launch so the liveness probe samples that card and never an ordinal
    gpus = slurm.query_gpus()
    granted, granted_via = slurm.granted_gpu(gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
    gpu_uuid = granted["uuid"]
    if spec["device"]:
        _check_device_index(spec["device"], len(gpus))
    print(f"arm device pair_id={pair_id} arm={label} gpu_uuid={gpu_uuid} via={granted_via} name={granted['name']!r} vram_mib={granted['memory_total_mib']} driver={granted['driver_version']} visible={len(gpus)} configured_device={spec['device'] or 'base default'}", flush=True)
    session = {
        "supported": block["session_close_supported"] is True,
        "base_root": base.base_root_from(spec["base_root"], spec["base_root_source"]),
        "env": spec["env"],
    }
    # standard section 17: the card's ECC state before the launch and after the launcher ended bounds the window this arm's outputs were written in, and a card that already fails it gets no launch
    ecc_before = slurm.ecc_snapshot(gpu_uuid)
    ecc_refusal = slurm.ecc_snapshot_problems(ecc_before, f"arm {run_id} before launch")
    if ecc_refusal:
        raise RuntimeError(f"run_arm refuses to launch pair_id={pair_id} arm={label} on card {gpu_uuid} in job {job_id}: {'; '.join(ecc_refusal)}")
    arm_root.mkdir(parents=True, exist_ok=True)
    paths["retention_root"].mkdir(parents=True, exist_ok=True)
    write_argv(arm_root, spec)
    started = time.time()
    started_utc = _utc_now()
    print(f"arm start pair_id={pair_id} arm={label} run_id={run_id} mode={spec['launch_mode']} worker={spec['worker_index']}/{spec['workers']} stream_ports={spec['stream_ports']} seed={spec['seed']} slurm_job_id={job_id} gpu_uuid={gpu_uuid} cwd={spec['cwd']} log={paths['launcher_log']} poll_s={poll_s} progress_print_s={supervision['progress_print_s']} stall_window_s={stall_window_s} kill_grace_s={kill_grace_s} session_close_supported={session['supported']} argv_sha256={spec['argv_sha256'][:16]}", flush=True)
    progress: dict = {}
    if stop is not None and stop.is_set():
        # the run was interrupted while this arm was being prepared; no launcher started and the launcher's run directory does not exist, so a resume flies the arm
        print(f"arm not launched pair_id={pair_id} arm={label} run_id={run_id}: cli run was interrupted before the launch, run_dir {paths['run_dir']} exists={paths['run_dir'].exists()}", flush=True)
        raise ArmInterrupted(f"cli run was interrupted before pair_id={pair_id} arm={label} launched")
    with open(paths["launcher_log"], "ab") as log:
        proc = subprocess.Popen(spec["argv"], cwd=spec["cwd"], env=spec["env"], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"arm launched pair_id={pair_id} arm={label} pid={proc.pid} argv_json={paths['argv_json']}", flush=True)
        try:
            outcome = _supervise(proc, paths, started, poll_s, stall_window_s, kill_grace_s, pair_id, label, gpu_uuid, job_id, session, progress, stop, print_s=supervision["progress_print_s"])
        except BaseException as exc:
            # the launcher runs in its own session, so a supervisor that stops here must end it before the caller moves on to the next arm
            _abandon_arm(proc, paths, spec, started, started_utc, job_id, gpu_uuid, granted_via, supervision, progress.get("session_close"), exc, ecc_before)
            raise
    ecc_after = slurm.ecc_snapshot(gpu_uuid)
    ecc_problems = slurm.ecc_problems(ecc_before, ecc_after, f"arm {run_id}")
    ended = time.time()
    ended_utc = _utc_now()
    exit_status = proc.returncode
    termination, session_close = outcome["termination"], outcome["session_close"]
    flight_at_exit = flight_state_at_exit(paths["status_json"])
    session_at_exit = None
    if session_close is not None and session_close.get("outcome") in CLOSE_UNSETTLED_OUTCOMES:
        session_at_exit = _session_read(paths["out_dir"])
    resolved_by = close_resolution(session_close, session_at_exit)
    lifecycle = lifecycle_of(termination, session_close, flight_at_exit, session_at_exit)
    verdict = verify_arm(arm_root, settings, block["save_intervals"], block[pairs.CONDITIONS_KEY], block[pairs.DIMENSIONS_KEY], gate=plan.get(pairs.GATE_KEY))
    reasons = list(verdict["reasons"]) + ecc_problems
    if termination is not None:
        reasons.append(f"harness terminated the launcher after {termination['stall_s']:.0f} s without a log, status or image change (stall window {stall_window_s} s)")
        if session_close is not None:
            reasons.append(_close_cause(session_close))
    tail = None
    if exit_status != 0:
        tail = log_tail(paths["launcher_log"])
        reasons.append(f"launcher exit status {exit_status} is not 0; acceptance is judged by outputs and exit 0 would not have counted alone (README section 2); last {len(tail)} lines of {paths['launcher_log']}: {' | '.join(tail)}")
    if lifecycle is None:
        print(f"arm lifecycle pair_id={pair_id} arm={label} none: the launcher exited on its own before its flight reached a terminal state ({flight_at_exit['reason']})", flush=True)
    accepted = arm_accepted(verdict["accepted"], termination, exit_status, ecc_problems)
    if session_close is not None and session_close.get("outcome") in CLOSE_UNSETTLED_OUTCOMES:
        basis = "the harness termination" if termination is not None else "the flight state at exit alone"
        resolution = f"close outcome {session_close.get('outcome')!r} settled by {resolved_by}" if resolved_by is not None else f"close outcome {session_close.get('outcome')!r} stayed unsettled: neither the close record's session_after nor the session read at launcher exit shows close_requested ({session_at_exit}), so lifecycle {lifecycle} rests on {basis}"
        session_close = {**session_close, "resolved_by": resolved_by, "resolution": resolution}
        print(f"arm close resolution pair_id={pair_id} arm={label} {resolution}", flush=True)
        # receipt reasons feed pair_manifest acceptance_reasons, so an accepted arm carries the unsettled note in session_close alone, and a terminated one already names the close outcome
        if resolved_by is None and not accepted and termination is None:
            reasons.append(resolution)
    receipt = {
        "pair_id": pair_id,
        "arm": label,
        "run_id": run_id,
        "launch_mode": spec["launch_mode"],
        "worker_index": spec["worker_index"],
        "workers": spec["workers"],
        "stream_ports": spec["stream_ports"],
        "seed": spec["seed"],
        "wall_s": round(ended - started, 3),
        "exit_status": exit_status,
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "accepted": accepted,
        "reasons": reasons,
        "paths": {**spec["paths"], **verdict["paths"]},
        "counts": verdict["counts"],
        "conditions": verdict["conditions"],
        "control_ownership": verdict["control_ownership"],
        "ecc": {"before": ecc_before, "after": ecc_after, "problems": ecc_problems, "counts": slurm.ecc_counts(ecc_before, ecc_after)},
        "lifecycle": lifecycle,
        "flight_at_exit": flight_at_exit,
        "session_close": session_close,
        "session_at_exit": session_at_exit,
        "launcher_log_tail": tail,
        "terminated": termination is not None,
        "termination": termination,
        "pid": proc.pid,
        "slurm_job_id": job_id,
        "gpu_uuid": gpu_uuid,
        "gpu_granted_via": granted_via,
        "base_root": spec["base_root"],
        "base_root_source": spec["base_root_source"],
        "storage_dir_name": spec["storage_dir_name"],
        "argv_sha256": spec["argv_sha256"],
        "poll_s": poll_s,
        "stall_window_s": stall_window_s,
        "kill_grace_s": kill_grace_s,
    }
    if verdict.get("perception_gate") is not None:
        # the receipt records each gate ledger's digest and row count, so the evidence a validation reads is pinned when the arm is accepted
        receipt["perception_gate"] = verdict["perception_gate"]
    write_receipt(arm_root, receipt)
    print(f"arm finish pair_id={pair_id} arm={label} run_id={run_id} elapsed={receipt['wall_s']:.1f}s exit_status={exit_status} lifecycle={lifecycle} close_outcome={None if session_close is None else session_close.get('outcome')} accepted={accepted} reasons={len(reasons)} control_ownership={verdict['control_ownership']['status']} saved_rows={verdict['counts']['saved_rows']} frame_pairs={verdict['counts']['frame_pairs']} ecc_clean={not ecc_problems} receipt={paths['receipt']}", flush=True)
    return receipt


def verify_arm(arm_root: Path, settings: dict, save_intervals=None, planned=None, dimensions=None, gate=None) -> dict:
    """We apply the acceptance list of README section 2 to one arm's outputs, located through the run's own manifest, holding the survey mode and condition fields the manifest records to the PLANNED conditions, its resolved config to the planned DIMENSIONS of the plan base block when given and a gated arm's gate record and ledgers to the plan's GATE block, counting rows and frame pairs from each episode's flown steps when the DIMENSIONS pin stop_on_coverage_target on, and return the verdict with every reason, path, count and condition."""
    _check_settings(settings)
    root = Path(arm_root)
    run_id = arm_run_id(root)
    paths = arm_paths(root, run_id)
    if save_intervals is None:
        # the base that produced the arm sets its archive cadence, so we probe the base its argv record names and the configured one only for an arm with no record
        recorded = recorded_base_root(root)
        print(f"verify_arm save_intervals from {'the recorded base ' + recorded.path.as_posix() + ' (' + paths['argv_json'].name + ')' if recorded is not None else 'the configured base, because ' + paths['argv_json'].as_posix() + ' is absent'}", flush=True)
        intervals = probed_save_intervals(recorded)
    else:
        intervals = save_intervals_from(save_intervals)
    episodes = int(settings["episodes"])
    max_steps = int(settings["max_steps"])
    capture_every = int(settings["capture_every"])
    save_mode = int(settings["save_mode"])
    width, height = int(settings["resolution_w"]), int(settings["resolution_h"])
    planned_device = str(settings["device"])
    archived = archived_steps(max_steps, capture_every, save_mode, intervals)
    expected_rows = episodes * max_steps
    expected_pairs = episodes * len(archived)
    reasons: list[str] = []
    counts = {
        "expected_rows": expected_rows,
        "expected_episodes": episodes,
        "expected_frame_pairs": expected_pairs,
        "expected_resolution": [width, height],
        "status_state": None,
        "status_run_id": None,
        "saved_rows": None,
        "episode_rows": None,
        "telemetry_rows": None,
        "frame_pairs": None,
        "png_checked": None,
    }
    conditions = {
        "config_schema": None, "stream": None, "capture_enabled": None, "capture_runtime_present": None, "survey_mode": None,
        "planned_device": planned_device or None, "simulation_device": None, "policy_device": None, "sensor_noise_std": None,
        "manual_controls_attached": None, "episode_termination": None,
        "survey_mode_planned": None if planned is None else planned[base.SURVEY_MODE_FIELD]["value"], "planned_checks": None, "dimension_checks": None,
    }
    print(f"verify_arm start arm_root={root} run_id={run_id} expected_rows={expected_rows} expected_episodes={episodes} expected_frame_pairs={expected_pairs} resolution={width}x{height} save_intervals={intervals} planned_device={planned_device or 'base default'}", flush=True)
    if expected_pairs < 1:
        reasons.append(f"configuration archives no frames: save_mode={save_mode} capture_every={capture_every} max_steps={max_steps} give {expected_pairs} expected pairs and the harness needs at least 1")
    if not paths["run_dir"].is_dir():
        reasons.append(f"run directory missing: {paths['run_dir']}")
    outputs = base.output_map(paths["out_dir"])
    status = _read_json(outputs["status"]) if outputs["status"] is not None else None
    manifest = _read_json(outputs["manifest"]) if outputs["manifest"] is not None else None
    episode_header, episode_rows = (None, None) if outputs["episodes"] is None else _read_table(outputs["episodes"])
    if episode_rows is not None:
        counts["episode_rows"] = len(episode_rows)
        conditions["episode_termination"] = _episode_termination(episode_header, episode_rows, reasons)
    # a plan that stops at the coverage target expects each episode's own flown steps; with the stop off the counts stay the planned budget and no stop column is read
    flown = None
    if base.stop_on_target(dimensions):
        flown = _stop_flown_steps(episode_header, episode_rows, max_steps, reasons)
        episode_ids = range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes)
        expected_rows = sum(flown.get(episode, max_steps) for episode in episode_ids)
        expected_pairs = sum(len(archived_steps(flown.get(episode, max_steps), capture_every, save_mode, intervals)) for episode in episode_ids)
        counts.update({"expected_rows": expected_rows, "expected_frame_pairs": expected_pairs, "flown_steps": {str(episode): steps for episode, steps in sorted(flown.items())}})
        print(f"verify_arm stop_on_coverage_target run_id={run_id} flown_steps={counts['flown_steps']} expected_rows={expected_rows} expected_frame_pairs={expected_pairs} planned_max_steps={max_steps}", flush=True)
    if status is None:
        reasons.append(f"status.json missing or unreadable under {paths['out_dir']} (found {outputs['found'].get('status')})")
    else:
        counts["status_state"] = base.status_field(status, "state")
        counts["status_run_id"] = base.status_field(status, "run_id")
        counts["saved_rows"] = base.status_field(status, "saved_rows")
        if counts["status_state"] != COMPLETED_STATE:
            reasons.append(f"status state detected {counts['status_state']!r} expected {COMPLETED_STATE!r} (error={base.status_field(status, 'error')!r})")
        if counts["saved_rows"] != expected_rows:
            ended = conditions["episode_termination"]
            basis = f"episodes {episodes} x max_steps {max_steps}" if flown is None else f"the flown steps {counts['flown_steps']} of {episodes} episodes under {base.STOP_DIMENSION_KEY}, each at most max_steps {max_steps}"
            reasons.append(f"saved_rows detected {counts['saved_rows']} expected {expected_rows} ({basis}); episode termination detected {ended if ended is not None else 'unreadable'}")
    if outputs["episodes"] is None:
        reasons.append(f"episodes table missing under {paths['out_dir']} (found {outputs['found'].get('episodes')})")
    elif episode_rows is None:
        reasons.append(f"episodes table has no header row: {outputs['episodes']}")
    elif len(episode_rows) != episodes:
        reasons.append(f"episodes table rows detected {len(episode_rows)} expected {episodes}: {outputs['episodes']}")
    if manifest is None:
        reasons.append(f"manifest.json missing or unreadable under {paths['out_dir']} (found {outputs['found'].get('manifest')})")
    else:
        _manifest_conditions(manifest, planned_device, conditions, reasons)
        if planned is not None:
            conditions["planned_checks"] = _planned_checks(manifest, planned, reasons)
        if dimensions is not None:
            conditions["dimension_checks"] = _dimension_checks(manifest, dimensions, reasons)
    telemetry_header, telemetry_rows = None, None
    if outputs["telemetry"] is None:
        reasons.append(f"telemetry table missing under {paths['out_dir']} (found {outputs['found'].get('telemetry')})")
    else:
        keep = (*base.CONTROL_OWNERSHIP, *(alias for role in base.TELEMETRY_KEY_ROLES for alias in base.TELEMETRY_ROLES[role]))
        telemetry_header, telemetry_rows = _read_table(outputs["telemetry"], keep)
        counts["telemetry_rows"] = None if telemetry_rows is None else len(telemetry_rows)
        if telemetry_header is None:
            reasons.append(f"telemetry table has no header row: {outputs['telemetry']}")
        elif flown is not None:
            _check_flown_telemetry(telemetry_header, telemetry_rows, flown, episodes, max_steps, reasons)
    control = _control_ownership(manifest, telemetry_header, telemetry_rows, reasons)
    gate_record = None
    if gate is not None:
        gate_record = perception_gate.verify_arm_gate(manifest, outputs, gate, root.name, settings, reasons, flown=flown)
    image_root = outputs["image_root"]
    step_dirs: list[Path] = []
    if image_root is None:
        reasons.append(f"capture image root missing under {paths['run_dir']} (found {outputs['found'].get('image_root')}; notes {outputs['notes']})")
    else:
        step_dirs = base.archived_step_dirs(image_root)
        counts["frame_pairs"] = len(step_dirs)
        if len(step_dirs) != expected_pairs:
            basis = f"episodes {episodes} x archived steps {len(archived)}" if flown is None else f"the archived steps below each episode's flown steps {counts['flown_steps']} under {base.STOP_DIMENSION_KEY}"
            reasons.append(f"frame pairs detected {len(step_dirs)} expected {expected_pairs} ({basis} at capture_every {capture_every} save_mode {save_mode})")
        checked = 0
        for step_dir in tqdm(step_dirs, desc=f"verify {run_id} frames", unit="pair"):
            label = f"{step_dir.parent.name}/{step_dir.name}"
            frame = _read_json(step_dir / FRAME_FILE)
            if not isinstance(frame, dict):
                reasons.append(f"{label} lacks a readable {FRAME_FILE}")
                continue
            # the base names each archived image in frame.json under the paired renderer keys, so the file names come from the run's own record
            for key in base.RENDERER_IMAGE_KEYS:
                if not frame.get(key):
                    reasons.append(f"{label}/{FRAME_FILE} names no image under {key!r}; detected keys {sorted(frame)}")
                    continue
                target = step_dir / Path(str(frame[key])).name
                if not target.is_file():
                    reasons.append(f"{label} lacks {target.name}, the {key} image its {FRAME_FILE} names")
                    continue
                problem = _check_png(target, width, height)
                if problem is None:
                    checked += 1
                else:
                    reasons.append(problem)
        counts["png_checked"] = checked
    accepted = not reasons
    found_paths = {
        "status_json": outputs["status"] or paths["status_json"],
        "manifest_json": outputs["manifest"],
        "telemetry_csv": outputs["telemetry"],
        "episodes_csv": outputs["episodes"],
        "capture_stream": outputs["capture_stream"],
        "image_root": image_root,
    }
    # the launch's storage_root stays the one the plan chose; verification reports the image root the run itself recorded
    out_paths = {key: (None if value is None else str(value)) for key, value in {**paths, **found_paths}.items() if key != "storage_root"}
    out_paths["step_dirs"] = [str(path) for path in step_dirs]
    print(f"verify_arm finish run_id={run_id} accepted={accepted} reasons={len(reasons)} status_state={counts['status_state']} saved_rows={counts['saved_rows']} episode_rows={counts['episode_rows']} telemetry_rows={counts['telemetry_rows']} frame_pairs={counts['frame_pairs']} png_checked={counts['png_checked']} control_ownership={control['status']} capture_enabled={conditions['capture_enabled']} simulation_device={conditions['simulation_device']}", flush=True)
    for reason in reasons:
        print(f"verify_arm reason run_id={run_id} {reason}", flush=True)
    verdict = {"accepted": accepted, "reasons": reasons, "paths": out_paths, "counts": counts, "conditions": conditions, "control_ownership": control, "outputs_found": outputs["found"], "output_notes": outputs["notes"], "run_id": run_id}
    if gate is not None:
        verdict["perception_gate"] = gate_record
    return verdict


def write_receipt(arm_root: Path, receipt: dict) -> Path:
    """We write the arm receipt atomically beside the launcher log after checking it carries every contract key."""
    missing = [key for key in RECEIPT_REQUIRED if key not in receipt]
    if missing:
        raise ValueError(f"receipt lacks required keys {missing}; required {list(RECEIPT_REQUIRED)}")
    path = _atomic_write_json(Path(arm_root) / RECEIPT_NAME, receipt)
    print(f"write_receipt path={path} bytes={path.stat().st_size} run_id={receipt['run_id']} accepted={receipt['accepted']} reasons={len(receipt['reasons'])}", flush=True)
    return path


def load_receipt(arm_root: Path):
    """We read the arm receipt when one exists and return None with a printed note otherwise."""
    path = Path(arm_root) / RECEIPT_NAME
    if not path.is_file():
        print(f"load_receipt none at {path}", flush=True)
        return None
    with open(path, encoding="utf-8") as fh:
        receipt = json.load(fh)
    print(f"load_receipt path={path} run_id={receipt.get('run_id')} accepted={receipt.get('accepted')} ended_utc={receipt.get('ended_utc')}", flush=True)
    return receipt


def close_due(metrics_dir: Path) -> tuple[bool, str]:
    """We decide whether the harness should close an arm's session now: the base linked one, nobody requested a close yet, and the flight is done with the session idle."""
    try:
        session = base.session_state(metrics_dir)
    except _SESSION_READ_ERRORS as exc:
        return False, f"session link refused: {type(exc).__name__}: {exc}"
    if not session["linked"]:
        return False, f"no {base.SESSION_LINK_FILE} under {metrics_dir}: the base exits after its flight on its own"
    if session["close_requested"]:
        return False, f"close already requested in {session['directory']} (session state {session['state']!r})"
    try:
        return base.flight_done(metrics_dir)
    except _SESSION_READ_ERRORS as exc:
        return False, f"flight_done refused: {type(exc).__name__}: {exc}"


def flight_state_at_exit(status_json: Path) -> dict:
    """We read whether status.json had reached a terminal flight state when the launcher process ended."""
    status = _read_json(Path(status_json))
    readable = isinstance(status, dict)
    state = base.status_field(status, "state") if readable else None
    terminal = state in base.FLIGHT_TERMINAL_STATES
    reason = f"status state {state!r} {'is' if terminal else 'is not'} terminal {base.FLIGHT_TERMINAL_STATES}" if readable else f"status.json missing, unreadable or not an object at {status_json} (detected {type(status).__name__})"
    return {"terminal": terminal, "state": state, "reason": reason}


def close_resolution(session_close, session_at_exit=None):
    """We settle an unknown or errored close request from read-only evidence, the close latch in the close record's own after-snapshot or in the session read at launcher exit, and return which one settled it or None."""
    if session_close is None or session_close.get("outcome") not in CLOSE_UNSETTLED_OUTCOMES:
        return None
    after = session_close.get("session_after") or {}
    if after.get("close_requested") is True:
        return f"session_after.close_requested true in the close record (session {after.get('directory')})"
    at_exit = session_at_exit or {}
    if at_exit.get("close_requested") is True:
        return f"close_requested true in the session read at launcher exit (session {at_exit.get('directory')})"
    return None


def lifecycle_of(termination, session_close, flight_at_exit: dict, session_at_exit=None):
    """We name who ended the launcher: the harness on its stall window, the base after our accepted or latch-confirmed close request, or the launcher itself after its flight, and None for a launcher that exited before its flight ended."""
    if termination is not None:
        return LIFECYCLE_TERMINATED
    if session_close is not None and session_close.get("outcome") in CLOSE_ACCEPTED_OUTCOMES:
        return LIFECYCLE_CLOSED
    if close_resolution(session_close, session_at_exit) is not None:
        return LIFECYCLE_CLOSED
    if flight_at_exit.get("terminal") is True:
        return LIFECYCLE_EXITED
    return None


def log_tail(path: Path) -> list[str]:
    """We return the last R2P_LOG_TAIL_LINES lines of a launcher log with tabs replaced, or a single note when the log is absent."""
    lines = knob_int("R2P_LOG_TAIL_LINES", 20)
    if lines < 1:
        raise ValueError(f"R2P_LOG_TAIL_LINES={lines} must be at least 1")
    target = Path(path)
    if not target.is_file():
        return [f"no launcher log at {target}"]
    with open(target, encoding="utf-8", errors="replace") as fh:
        tail = collections.deque((line.rstrip("\n").replace("\t", " ") for line in fh), maxlen=lines)
    return list(tail)


def _supervise(proc: subprocess.Popen, paths: dict, started: float, poll_s: float, stall_window_s: float, kill_grace_s: float, pair_id: str, label: str, gpu_uuid=None, job_id=None, session=None, progress=None, stop=None, print_s=None) -> dict:
    """We poll the launcher, close its session once through the base when the flight is done, raise ArmInterrupted once STOP is set, and after the stall window passes with no log, status or image change we probe liveness and terminate only a process the probe still finds alive."""
    session = session or {"supported": False}
    # PROGRESS keeps the close record where run_arm can still read it if supervision raises
    progress = {} if progress is None else progress
    print_s = base.progress_print_interval_s() if print_s is None else print_s
    printed = None
    session_close = None
    while True:
        try:
            proc.wait(timeout=poll_s)
            exited = True
        except subprocess.TimeoutExpired:
            exited = False
        now = time.time()
        # session.json beats once per second while the base idles, so it is shown here but never counts as progress
        newest, newest_path = _newest_change(paths)
        last_change = max(started, newest) if newest is not None else started
        idle_s = max(0.0, now - last_change)
        status = _read_json(paths["status_json"])
        saved_rows = base.status_field(status, "saved_rows")
        state = base.status_field(status, "state")
        step_dirs = base.archived_step_dirs(paths["storage_root"])
        heartbeat = _session_heartbeat(paths["out_dir"], now)
        close_outcome = None if session_close is None else session_close.get("outcome")
        # the poll decides, the print cadence only paces the progress line; an exit, a stop or a stall always prints it
        if exited or printed is None or now - printed >= print_s or idle_s > stall_window_s or (stop is not None and stop.is_set()):
            print(f"arm progress pair_id={pair_id} arm={label} pid={proc.pid} elapsed={now - started:.0f}s state={state} saved_rows={saved_rows} step_dirs={len(step_dirs)} idle_s={idle_s:.0f} newest={newest_path} session_state={heartbeat['state']} session_age_s={heartbeat['age_s']} close_outcome={close_outcome}", flush=True)
            printed = now
        if exited:
            print(f"arm exited pair_id={pair_id} arm={label} pid={proc.pid} exit_status={proc.returncode} elapsed={now - started:.0f}s close_outcome={close_outcome}", flush=True)
            return {"termination": None, "session_close": session_close}
        if stop is not None and stop.is_set():
            raise ArmInterrupted(f"cli run was interrupted while pair_id={pair_id} arm={label} pid={proc.pid} flew for {now - started:.0f} s")
        if session["supported"] and session_close is None:
            due, why = close_due(paths["out_dir"])
            if due:
                session_close = _request_close(proc, paths, now, pair_id, label, gpu_uuid, job_id, session, why)
                progress["session_close"] = session_close
                continue
        if idle_s > stall_window_s:
            probe = _liveness_probe(proc, paths, now, gpu_uuid, job_id)
            gpu = probe["gpu"] or {}
            scheduler = probe["scheduler"] or {}
            verdict = "stalled" if probe["alive"] else "exited"
            print(f"arm liveness pair_id={pair_id} arm={label} pid={proc.pid} idle_s={idle_s:.0f} stall_window_s={stall_window_s} alive={probe['alive']} process_state={probe['process_state']} tree_pids={[entry['pid'] for entry in probe['process_tree']]} tree_states={[entry['state'] for entry in probe['process_tree']]} tree_cpu_s={probe['tree_cpu_s']} tree_gpu_mib={probe['tree_gpu_mib']} device_util_pct={gpu.get('util_pct')} device_memory_used_mib={gpu.get('memory_used_mib')} gpu_error={gpu.get('error')} scheduler_state={scheduler.get('state')} scheduler_detail={scheduler.get('detail')} log_bytes={probe['log_bytes']} status_age_s={probe['status_age_s']} newest_image_age_s={probe['newest_image_age_s']} session_state={heartbeat['state']} close_outcome={close_outcome} verdict={verdict}", flush=True)
            if not probe["alive"]:
                proc.wait()
                print(f"arm exited pair_id={pair_id} arm={label} pid={proc.pid} exit_status={proc.returncode} elapsed={now - started:.0f}s found gone by the liveness probe after idle_s={idle_s:.0f}", flush=True)
                return {"termination": None, "session_close": session_close}
            signals = _terminate(proc, kill_grace_s, pair_id, label)
            termination = {"stall_s": idle_s, "probe": probe, "signals": signals, "exit_status": proc.returncode, "after_close_request": session_close is not None}
            return {"termination": termination, "session_close": session_close}


def _request_close(proc: subprocess.Popen, paths: dict, now: float, pair_id: str, label: str, gpu_uuid, job_id, session: dict, why: str) -> dict:
    """We print a liveness line, ask the base once to close the arm's session and record the request, never retrying a failed one and sending none to a launcher the probe finds already gone."""
    probe = _liveness_probe(proc, paths, now, gpu_uuid, job_id)
    gpu = probe["gpu"] or {}
    status_age = probe["status_age_s"]
    liveness = {key: probe[key] for key in ("alive", "process_state", "tree_cpu_s", "tree_gpu_mib", "status_age_s", "log_bytes", "probed_utc")}
    if not probe["alive"]:
        # the launcher ended between the poll and the decision, so the session has no owner left to close
        reason = f"launcher pid {proc.pid} already exited with status {proc.returncode} before the close decision"
        print(f"arm flight done pair_id={pair_id} arm={label} pid={proc.pid} alive=False exit_status={proc.returncode} reason={why!r}; {reason}, so no close_session is sent", flush=True)
        return {"command": base.SESSION_CLOSE_COMMAND, "control_dir": str(paths["out_dir"]), "outcome": CLOSE_NOT_SENT, "reason": reason, "argv": None, "exit_status": None, "output_tail": [], "log": None, "flight_done_reason": why, "requested_utc": None, "decided_utc": _utc_now(), "delay_after_flight_s": None, "liveness_before_close": liveness, "retried": False}
    print(f"arm flight done pair_id={pair_id} arm={label} pid={proc.pid} alive={probe['alive']} process_state={probe['process_state']} tree_cpu_s={probe['tree_cpu_s']} tree_gpu_mib={probe['tree_gpu_mib']} device_util_pct={gpu.get('util_pct')} status_age_s={status_age} reason={why!r}; requesting the base close_session", flush=True)
    requested_at = time.time()
    try:
        record = base.close_session(session["base_root"], paths["out_dir"], session["env"], paths["session_close_log"])
    except Exception as exc:
        record = {"command": base.SESSION_CLOSE_COMMAND, "control_dir": str(paths["out_dir"]), "outcome": "error", "error": f"{type(exc).__name__}: {exc}", "argv": None, "exit_status": None, "output_tail": [], "log": str(paths["session_close_log"])}
    record = {**record, "flight_done_reason": why, "requested_utc": _utc_now(), "delay_after_flight_s": None if status_age is None else round(status_age + (requested_at - now), 3), "liveness_before_close": liveness, "retried": False}
    print(f"arm close requested pair_id={pair_id} arm={label} outcome={record.get('outcome')} exit_status={record.get('exit_status')} delay_after_flight_s={record['delay_after_flight_s']} argv={record.get('argv')} output_tail={record.get('output_tail')} log={record.get('log')}; supervision continues on the unchanged stall window and a failed close is not retried", flush=True)
    return record


def _session_heartbeat(metrics_dir: Path, now: float) -> dict:
    """We read the linked session's state and the age of its last update for the progress line, without ever raising."""
    try:
        session = base.session_state(metrics_dir)
    except _SESSION_READ_ERRORS as exc:
        return {"state": f"refused: {type(exc).__name__}: {exc}", "age_s": None}
    if not session["linked"]:
        return {"state": None, "age_s": None}
    updated = session.get("updated_at")
    age = round(now - float(updated), 1) if isinstance(updated, (int, float)) else None
    return {"state": session["state"], "age_s": age}


def _session_read(metrics_dir: Path) -> dict:
    """We take a read-only snapshot of the linked session at launcher exit, keeping a malformed link as an error entry instead of raising."""
    try:
        snapshot = base.session_state(metrics_dir)
    except _SESSION_READ_ERRORS as exc:
        snapshot = {"linked": None, "state": None, "close_requested": None, "error": f"{type(exc).__name__}: {exc}"}
    snapshot["read_utc"] = _utc_now()
    print(f"arm session at exit metrics={metrics_dir} linked={snapshot.get('linked')} state={snapshot.get('state')} close_requested={snapshot.get('close_requested')} error={snapshot.get('error')}", flush=True)
    return snapshot


def _close_cause(session_close: dict) -> str:
    """We name why a launcher outlived the harness close request: the failed request with its exit status, last output line and log, or a request the base accepted while the launcher still stayed up."""
    outcome = session_close.get("outcome")
    tail = session_close.get("output_tail") or []
    last = tail[-1] if tail else "no output"
    detail = f"close outcome {outcome!r} exit_status {session_close.get('exit_status')} last output line {last!r} log {session_close.get('log')}"
    if session_close.get("error"):
        detail += f" error {session_close['error']!r}"
    if outcome in CLOSE_ACCEPTED_OUTCOMES:
        return f"the base accepted the harness close request ({detail}) but the launcher stayed up until the stall window ended it"
    return f"the harness close request failed and was not retried ({detail}), so the idle session kept the launcher up until the stall window ended it"


def _planned_argv_sha256(plan: dict, dry_validation, run_id: str) -> str:
    """We read the argv digest the base's validator recorded for RUN_ID at plan time, refusing a dry validation that does not carry one."""
    verdicts = dry_validation.get("arms") if isinstance(dry_validation, dict) else None
    verdict = verdicts.get(run_id) if isinstance(verdicts, dict) else None
    digest = verdict.get("argv_sha256") if isinstance(verdict, dict) else None
    if not isinstance(digest, str) or not digest:
        raise ValueError(f"plan {plan.get('attempt_id')!r} base.{pairs.DRY_VALIDATION_KEY}.arms has no argv_sha256 for {run_id}: detected run ids {sorted(verdicts) if isinstance(verdicts, dict) else None}, verdict {verdict!r}; plan again so the base validates this arm's argv")
    return digest


def _abandon_arm(proc: subprocess.Popen, paths: dict, spec: dict, started: float, started_utc: str, job_id, gpu_uuid, granted_via, supervision: dict, session_close, exc: BaseException, ecc_before=None) -> dict:
    """We end a launcher whose supervision raised, after a printed liveness probe, and write a rejecting receipt that names the exception, before the caller re-raises it."""
    pair_id, label = spec["pair_id"], spec["arm"]
    error = f"{type(exc).__name__}: {exc}"
    print(f"arm supervision raised pair_id={pair_id} arm={label} pid={proc.pid} error={error!r} alive={proc.poll() is None}; ending the launcher before the error propagates", flush=True)
    termination = None
    if proc.poll() is None:
        try:
            probe = _liveness_probe(proc, paths, time.time(), gpu_uuid, job_id)
        except Exception as probe_exc:
            probe = {"pid": proc.pid, "alive": proc.poll() is None, "error": f"{type(probe_exc).__name__}: {probe_exc}", "probed_utc": _utc_now()}
        gpu = probe.get("gpu") or {}
        print(f"arm liveness pair_id={pair_id} arm={label} pid={proc.pid} alive={probe.get('alive')} process_state={probe.get('process_state')} tree_pids={[entry['pid'] for entry in probe.get('process_tree') or []]} tree_cpu_s={probe.get('tree_cpu_s')} tree_gpu_mib={probe.get('tree_gpu_mib')} device_util_pct={gpu.get('util_pct')} log_bytes={probe.get('log_bytes')} status_age_s={probe.get('status_age_s')} probe_error={probe.get('error')} verdict=supervision_raised", flush=True)
        signals = _terminate(proc, supervision["kill_grace_s"], pair_id, label)
        termination = {"stall_s": None, "cause": error, "probe": probe, "signals": signals, "exit_status": proc.returncode, "after_close_request": session_close is not None}
    ended = time.time()
    # the after-snapshot still bounds the window the abandoned launcher wrote in, read only from the card the arm was pinned to; ecc_snapshot records a failed read instead of raising
    ecc_after = slurm.ecc_snapshot(gpu_uuid) if gpu_uuid else None
    flight_at_exit = flight_state_at_exit(paths["status_json"])
    lifecycle = LIFECYCLE_TERMINATED if termination is not None else lifecycle_of(None, session_close, flight_at_exit)
    ended_by = "the harness ended the launcher" if termination is not None else f"the launcher had already exited with status {proc.returncode}"
    reasons = [f"harness supervision raised {error} after {ended - started:.0f} s; {ended_by} and its outputs were not verified, so the arm is not accepted"]
    receipt = {
        "pair_id": pair_id, "arm": label, "run_id": spec["run_id"], "launch_mode": spec["launch_mode"], "worker_index": spec["worker_index"], "workers": spec["workers"], "stream_ports": spec["stream_ports"], "seed": spec["seed"],
        "wall_s": round(ended - started, 3), "exit_status": proc.returncode, "started_utc": started_utc, "ended_utc": _utc_now(),
        "accepted": False, "reasons": reasons, "paths": {key: str(value) for key, value in paths.items()}, "counts": None, "conditions": None,
        "control_ownership": None, "ecc": {"before": ecc_before, "after": ecc_after, "problems": slurm.ecc_problems(ecc_before, ecc_after, f"arm {spec['run_id']}"), "counts": slurm.ecc_counts(ecc_before, ecc_after)}, "lifecycle": lifecycle, "flight_at_exit": flight_at_exit, "session_close": session_close, "session_at_exit": None,
        "launcher_log_tail": None, "terminated": termination is not None, "termination": termination,
        "supervision_error": error, "pid": proc.pid, "slurm_job_id": job_id, "gpu_uuid": gpu_uuid, "gpu_granted_via": granted_via,
        "base_root": spec["base_root"], "base_root_source": spec["base_root_source"], "storage_dir_name": spec["storage_dir_name"],
        "argv_sha256": spec["argv_sha256"], "poll_s": supervision["poll_s"], "stall_window_s": supervision["stall_window_s"], "kill_grace_s": supervision["kill_grace_s"],
    }
    # a failure while recording must not replace the supervision error the caller re-raises
    try:
        receipt["launcher_log_tail"] = log_tail(paths["launcher_log"])
        write_receipt(paths["arm_root"], receipt)
    except Exception as write_exc:
        print(f"arm receipt not written pair_id={pair_id} arm={label} path={paths['receipt']} error={type(write_exc).__name__}: {write_exc}; the supervision error {error!r} still propagates", flush=True)
    print(f"arm abandoned pair_id={pair_id} arm={label} pid={proc.pid} exit_status={proc.returncode} lifecycle={lifecycle} terminated={termination is not None} elapsed={ended - started:.1f}s receipt={paths['receipt']}", flush=True)
    return receipt


def _liveness_probe(proc: subprocess.Popen, paths: dict, now: float, gpu_uuid=None, job_id=None) -> dict:
    """We gather the launcher's process tree with states and CPU seconds, the pinned card's compute-apps and device rows, the scheduler job state, the log size, the status.json age and the newest image age before any termination."""
    tree = _process_tree(proc.pid)
    tree_pids = {entry["pid"] for entry in tree}
    gpu = slurm.gpu_probe(gpu_uuid) if gpu_uuid else None
    tree_gpu_mib = None
    if gpu is not None and gpu["compute_apps"] is not None:
        tree_gpu_mib = sum(row["used_mib"] for row in gpu["compute_apps"] if row["pid"] in tree_pids)
    scheduler = slurm.scheduler_job_state(job_id) if job_id else None
    log_bytes = paths["launcher_log"].stat().st_size if paths["launcher_log"].exists() else None
    status_age = round(now - paths["status_json"].stat().st_mtime, 1) if paths["status_json"].exists() else None
    newest_image = None
    if paths["storage_root"].is_dir():
        for dirpath, _dirnames, filenames in os.walk(paths["storage_root"]):
            for name in filenames:
                if name.endswith(".png"):
                    mtime = os.path.getmtime(os.path.join(dirpath, name))
                    newest_image = mtime if newest_image is None or mtime > newest_image else newest_image
    root_entry = tree[0] if tree and tree[0]["pid"] == proc.pid else None
    return {
        "pid": proc.pid,
        "alive": proc.poll() is None,
        "process_state": None if root_entry is None else root_entry["state"],
        "process_tree": tree,
        "tree_cpu_s": round(sum(entry["cpu_s"] for entry in tree), 2) if tree else None,
        "gpu": gpu,
        "tree_gpu_mib": tree_gpu_mib,
        "scheduler": scheduler,
        "log_bytes": log_bytes,
        "status_age_s": status_age,
        "newest_image_age_s": None if newest_image is None else round(now - newest_image, 1),
        "probed_utc": _utc_now(),
    }


def _process_tree(root_pid: int) -> list[dict]:
    """We list the root process and every descendant from /proc with pid, parent, state and CPU seconds, root first."""
    clock = os.sysconf("SC_CLK_TCK")
    entries: dict[int, dict] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # the command name sits in parentheses and may hold spaces, so the fixed fields start after the last closing parenthesis
        head, _sep, tail = text.rpartition(")")
        fields = tail.split()
        if not head or len(fields) < 13:
            continue
        pid = int(head.split(" ", 1)[0])
        entries[pid] = {"pid": pid, "ppid": int(fields[1]), "state": fields[0], "cpu_s": round((int(fields[11]) + int(fields[12])) / clock, 2)}
    found = []
    pending = [root_pid]
    while pending:
        pid = pending.pop(0)
        entry = entries.get(pid)
        if entry is None:
            continue
        found.append(entry)
        pending.extend(sorted(child for child, candidate in entries.items() if candidate["ppid"] == pid))
    return found


def _terminate(proc: subprocess.Popen, kill_grace_s: float, pair_id: str, label: str) -> list[str]:
    """We send SIGTERM to the launcher's process group, wait the grace knob, then SIGKILL whatever remains."""
    sent = []
    if proc.poll() is None:
        _signal_group(proc, signal.SIGTERM)
        sent.append("SIGTERM")
        print(f"arm terminate pair_id={pair_id} arm={label} pid={proc.pid} signal=SIGTERM grace_s={kill_grace_s}", flush=True)
        try:
            proc.wait(timeout=kill_grace_s)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGKILL)
            sent.append("SIGKILL")
            print(f"arm terminate pair_id={pair_id} arm={label} pid={proc.pid} signal=SIGKILL after grace_s={kill_grace_s}", flush=True)
            try:
                proc.wait(timeout=kill_grace_s)
            except subprocess.TimeoutExpired:
                # a launcher that outlives SIGKILL and a second grace window sits in uninterruptible sleep, so we record its liveness and leave the outcome unknown instead of waiting without a bound
                tree = _process_tree(proc.pid)
                sent.append("unreaped")
                print(f"arm terminate pair_id={pair_id} arm={label} pid={proc.pid} still present after SIGKILL and grace_s={kill_grace_s}: tree_states={[entry['state'] for entry in tree]} tree_cpu_s={[entry['cpu_s'] for entry in tree]}; outcome unknown, not waited on further", flush=True)
    print(f"arm terminated pair_id={pair_id} arm={label} pid={proc.pid} exit_status={proc.returncode} signals={sent}", flush=True)
    return sent


def _signal_group(proc: subprocess.Popen, sig: signal.Signals) -> None:
    """We signal the whole session the launcher started, tolerating a group that already exited."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _newest_change(paths: dict):
    """We return the newest mtime and its path among the launcher log, status.json and every file under the storage root, the only files that count as flight progress."""
    newest, newest_path = None, None
    candidates = [paths["launcher_log"], paths["status_json"]]
    if paths["storage_root"].is_dir():
        for dirpath, _dirnames, filenames in os.walk(paths["storage_root"]):
            candidates.extend(Path(dirpath) / name for name in filenames)
    for candidate in candidates:
        try:
            mtime = candidate.stat().st_mtime
        except FileNotFoundError:
            continue
        if newest is None or mtime > newest:
            newest, newest_path = mtime, str(candidate)
    return newest, newest_path


def _manifest_conditions(manifest: dict, planned_device: str, conditions: dict, reasons: list) -> None:
    """We read the run conditions the base recorded in its manifest and add a named reason for capture the base disabled, a device other than the planned one and positive sensor noise."""
    stream = base.manifest_field(manifest, "stream")
    capture_enabled = base.manifest_field(manifest, "capture_enabled")
    capture_runtime = base.manifest_field(manifest, "capture_runtime")
    conditions.update({
        "config_schema": base.manifest_field(manifest, "config_schema"),
        "stream": stream,
        "capture_enabled": capture_enabled,
        "capture_runtime_present": capture_runtime is not None,
        "survey_mode": base.manifest_field(manifest, "survey_mode"),
        "simulation_device": base.manifest_field(manifest, "simulation_device"),
        "policy_device": base.manifest_field(manifest, "policy_device"),
        "manual_controls_attached": base.manifest_field(manifest, "manual_controls") is not None,
    })
    # an older base wrote no config block at all, so only an explicit false or a missing capture record means the base ran without capture
    if capture_enabled is False or capture_runtime is None:
        reasons.append(f"capture disabled by the base: config.stream detected {stream!r}, config.capture.enabled detected {capture_enabled!r}, runtime.group2_capture detected {'null' if capture_runtime is None else 'present'}; expected capture enabled with a capture record, which the base grants only to a visualized launch (README section 2)")
    detected_device = conditions["simulation_device"]
    if planned_device and detected_device is not None and str(detected_device) != planned_device:
        reasons.append(f"simulation device detected {detected_device!r} (manifest runtime.simulation_device) differs from the planned {planned_device!r}")
    noise = base.manifest_field(manifest, "sensor_noise_std")
    if noise is not None:
        try:
            value = float(noise)
        except (TypeError, ValueError):
            reasons.append(f"mission.sensor_noise_std detected {noise!r} is not a number; expected 0 for a closed_loop_null pair")
            value = None
        conditions["sensor_noise_std"] = value
        # the sensing_noise stream is recorded as not consumed (streams.seed_records), which holds only while the base adds no noise
        if value is not None and value > 0:
            reasons.append(f"mission.sensor_noise_std detected {value} is positive; the sensing_noise seed stream is recorded as not consumed, so a noisy flight would break that claim")


def _planned_checks(manifest: dict, planned: dict, reasons: list) -> dict:
    """We hold the survey mode and condition fields one arm's manifest records to the planned conditions, adding a named reason for every recorded value that differs and leaving a field the base does not write as not recorded."""
    checks = base.condition_checks(manifest, planned)
    for key, check in checks.items():
        if check["status"] == base.CONDITION_DIFFERS:
            reasons.append(f"planned condition {key}: manifest {check['field']} detected {check['detected']!r} expected the planned {check['planned']!r} (rule {check['rule']}); the base flew another {key} than the plan pins")
        elif check["status"] == base.CONDITION_MISSING:
            reasons.append(f"planned condition {key}: manifest {check['field']} is absent although the arm passed {key}={check['planned']!r}; a base that took the flag or edit records what it flew, so the flight cannot be shown to match the plan")
    statuses = {key: check["status"] for key, check in checks.items()}
    print(f"verify_arm planned conditions {statuses}", flush=True)
    return checks


def _dimension_checks(manifest: dict, dimensions: dict, reasons: list) -> dict:
    """We hold the run-config dimensions one arm's manifest records to the planned values, adding a named reason for every recorded value that differs and for an offered field the manifest lacks."""
    checks = base.dimension_checks(manifest, dimensions)
    for key, check in checks.items():
        if check["status"] == base.CONDITION_DIFFERS and check["rule"] == base.DIMENSION_RULE_INHERENT:
            reasons.append(f"planned dimension {key}: manifest {check['field']} is absent and the base does not offer it, so it flew the inherent {check['inherent']!r}, expected the planned {check['planned']!r}")
        elif check["status"] == base.CONDITION_DIFFERS:
            reasons.append(f"planned dimension {key}: manifest {check['field']} detected {check['detected']!r} expected the planned {check['planned']!r}; the base flew another {key} than the plan pins")
        elif check["status"] == base.CONDITION_MISSING:
            reasons.append(f"planned dimension {key}: manifest {check['field']} is absent although the base offers it and the plan pins {check['planned']!r}, so the flight cannot be shown to match the plan")
    print(f"verify_arm planned dimensions {({key: check['status'] for key, check in checks.items()})}", flush=True)
    return checks


def _control_ownership(manifest, header, rows, reasons: list) -> dict:
    """We judge operator control through the base adapter when a telemetry header was read, add a named reason for absent ownership columns or the first manual step, and report not_recorded when no telemetry evidence exists."""
    if header is None:
        # an unreadable table is already a reason and proves neither automatic nor manual flight
        attached = base.manifest_field(manifest or {}, "manual_controls") is not None
        return {"status": base.CONTROL_NOT_RECORDED, "details": {"reason": "telemetry table missing or without a header, so no ownership column was read", "manual_controls_attached": attached, "rows": 0}}
    control = base.control_ownership(manifest or {}, header, rows or [])
    if control["status"] != base.CONTROL_VIOLATED:
        return control
    details = control["details"]
    if details.get("missing_columns"):
        reasons.append(f"operator control unverifiable: the base attached manual controls (manifest {'.'.join(base.MANIFEST_FIELDS['manual_controls'])}) but the telemetry lacks the ownership columns {details['missing_columns']}; expected columns {details['expected_columns']}")
    else:
        first = details.get("first_violation") or {}
        reasons.append(f"operator control: the base attached manual controls and telemetry rows leave automatic flight (violating rows per column {details['violating_rows']} of {details['rows']}); first manual step episode_id={first.get('episode_id')} step={first.get('step')} column {first.get('column')} detected {first.get('detected')!r} expected {first.get('expected')}; expected every row {dict(base.CONTROL_OWNERSHIP)}")
    return control


def _episode_termination(header, rows, reasons: list):
    """We list each episode's id, status and termination reason through the base's episode roles, adding a reason when the roles do not resolve."""
    try:
        roles = base.resolve_roles(header, base.EPISODE_ROLES)
    except ValueError as exc:
        reasons.append(f"episodes table roles unresolved: {exc}")
        return None
    return [{role: row.get(column) for role, column in roles.items()} for row in rows]


def _stop_flown_steps(header, rows, max_steps: int, reasons: list) -> dict[int, int]:
    """We read each episode's flown steps under stop_on_coverage_target from the episodes table's stop columns through base.flown_steps, adding a named reason for every problem and an empty map, so every episode is held to max_steps, when the table or its columns are unreadable."""
    if header is None or rows is None:
        # the missing or headerless table is already a reason
        return {}
    try:
        roles = base.resolve_roles(header, base.STOP_EPISODE_ROLES)
    except ValueError as exc:
        reasons.append(f"episodes table stop columns unresolved under {base.STOP_DIMENSION_KEY}: {exc}")
        return {}
    flown, problems = base.flown_steps([{role: row.get(column) for role, column in roles.items()} for row in rows], max_steps, True)
    reasons.extend(f"{base.STOP_DIMENSION_KEY}: {problem}" for problem in problems)
    return flown


def _check_flown_telemetry(header, rows, flown: dict, episodes: int, max_steps: int, reasons: list) -> None:
    """We hold the telemetry of a plan that stops at the coverage target to one row per flown step of each episode, the last at the episode's flown step, adding a named reason for each episode that departs."""
    try:
        keys = base.resolve_roles(header, {role: base.TELEMETRY_ROLES[role] for role in ("episode_id", "step")})
    except ValueError as exc:
        reasons.append(f"telemetry key columns unresolved under {base.STOP_DIMENSION_KEY}: {exc}")
        return
    by_episode: dict[int, list[int]] = {}
    for row in rows or []:
        try:
            by_episode.setdefault(int(row[keys["episode_id"]]), []).append(int(row[keys["step"]]))
        except (TypeError, ValueError):
            reasons.append(f"telemetry row episode_id {row.get(keys['episode_id'])!r} step {row.get(keys['step'])!r} is not an integer pair under {base.STOP_DIMENSION_KEY}")
            return
    expected = range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes)
    for episode in expected:
        steps = by_episode.get(episode, [])
        target = flown.get(episode, max_steps)
        if len(steps) != target or not steps or steps[-1] != target:
            reasons.append(f"telemetry episode {episode} rows detected {len(steps)} ending at step {steps[-1] if steps else None}, expected {target} rows ending at step {target}, its flown steps under {base.STOP_DIMENSION_KEY}")
    extra = sorted(set(by_episode) - set(expected))
    if extra:
        reasons.append(f"telemetry rows name episodes {extra} outside the planned {list(expected)}")


def _read_table(path: Path, keep=None):
    """We read a CSV header and its rows as dicts, keeping only the KEEP columns when given, and return None rows for a file with no header."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return None, None
        wanted = [(index, column) for index, column in enumerate(header) if keep is None or column in keep]
        rows = [{column: cells[index] if index < len(cells) else None for index, column in wanted} for cells in reader]
    return header, rows


def _check_png(path: Path, width: int, height: int):
    """We decode one PNG fully with PIL and return None when it opens at the configured resolution, else the reason."""
    label = f"{path.parent.parent.name}/{path.parent.name}/{path.name}"
    try:
        with Image.open(path) as image:
            size = image.size
            image.load()
    except Exception as exc:
        return f"{label} does not decode: {type(exc).__name__}: {exc}"
    if size != (width, height):
        return f"{label} size detected {size[0]}x{size[1]} expected {width}x{height}"
    return None


def _read_json(path: Path):
    """We read a JSON file, returning None when it is absent or not yet complete on disk."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _flag_items(flag: str, source, settings: dict, harness: dict, literal: bool) -> list[str]:
    """We turn one flag table entry into argv items: a bare switch, a harness value, settings values or a literal, omitting a flag the base defaults when its value is empty."""
    if source is None:
        return [flag]
    values = []
    for key in str(source).split():
        if key.startswith(_HARNESS_PREFIX):
            name = key[len(_HARNESS_PREFIX):]
            if name not in harness:
                raise ValueError(f"flag {flag} carries {key} but the harness has no value {name!r}; known {sorted(harness)}")
            values.append(str(harness[name]))
        elif literal:
            values.append(key)
        elif key in settings:
            values.append(str(settings[key]))
        else:
            raise ValueError(f"flag {flag} carries settings key {key!r} but the settings lack it; detected keys {sorted(settings)}")
    if flag in base.OMIT_WHEN_EMPTY and all(value == "" for value in values):
        return []
    return [flag, *values]


def _check_pair_in_plan(plan: dict, pair: dict, settings: dict) -> None:
    """We refuse a pair the plan does not list verbatim, settings that differ from the plan's, and a pair whose id, seeds, launcher seed, run ids or arm roots no longer derive from the plan, because an altered pair would run under a label it does not derive from."""
    known = {entry["pair_id"]: entry for entry in plan["pairs"]}
    if pair["pair_id"] not in known:
        raise ValueError(f"pair {pair['pair_id']} is not in plan {plan.get('attempt_id')!r}; plan pairs {sorted(known)}")
    planned = plan["settings"]
    differing = sorted(key for key in set(settings) | set(planned) if settings.get(key) != planned.get(key))
    if differing:
        detected = {key: settings.get(key) for key in differing}
        configured = {key: planned.get(key) for key in differing}
        raise ValueError(f"settings differ from the plan on {differing}: detected {detected} plan {configured}; the pair ids derive from the plan settings so the run would be mislabeled")
    entry = known[pair["pair_id"]]
    altered = sorted(key for key in set(pair) | set(entry) if pair.get(key) != entry.get(key))
    if altered:
        detected = {key: pair.get(key) for key in altered}
        configured = {key: entry.get(key) for key in altered}
        raise ValueError(f"pair {pair['pair_id']} differs from the plan entry on {altered}: detected {detected} plan {configured}; run the pair as planned or plan again")
    if plan.get("derivation_version") != streams.DERIVATION_VERSION or plan.get("seed_max") is None:
        raise ValueError(f"plan {plan.get('attempt_id')!r} records derivation_version {plan.get('derivation_version')!r} and seed_max {plan.get('seed_max')!r}; this harness derives {streams.DERIVATION_VERSION!r} under a recorded seed_max, so plan again")
    digest = streams.scenario_digest(planned)
    if plan["scenario_digest"] != digest:
        raise ValueError(f"plan {plan.get('attempt_id')!r} records scenario_digest {plan['scenario_digest']} but its settings digest to {digest}")
    expected_pid = streams.pair_id(digest, pairs.base_controller(plan["policy"]["policy_id"]), pair["pair_index"])
    if expected_pid != pair["pair_id"]:
        raise ValueError(f"pair_index {pair['pair_index']} of policy {plan['policy']['policy_id']!r} (base controller {pairs.base_controller(plan['policy']['policy_id'])!r}) derives pair_id {expected_pid}, detected {pair['pair_id']}")
    seed_min = pairs.plan_seed_min(plan, f"plan {plan.get('attempt_id')!r}")
    modulus = streams.seed_modulus(plan["seed_max"], int(planned["episodes"]), seed_min)
    seeds = streams.substream_seeds(plan["project_seed"], pair["pair_id"], modulus, seed_min)
    if pair["seeds"] != seeds:
        raise ValueError(f"pair {pair['pair_id']} records seeds {pair['seeds']} but project_seed {plan['project_seed']} with {'' if seed_min == pairs.SEED_MIN_DEFAULT else f'seed_min {seed_min} and '}seed_max {plan['seed_max']} derives {seeds}")
    if pair["launcher_seed"] != seeds["initial_conditions"]:
        raise ValueError(f"pair {pair['pair_id']} records launcher_seed {pair['launcher_seed']} but its initial_conditions seed derives {seeds['initial_conditions']}")
    for arm_entry in pair["arms"]:
        expected_run_id = f"{pair['pair_id']}_{arm_entry['arm']}"
        expected_root = pairs.arm_root_for(Path(plan["attempt_root"]), pair["pair_id"], arm_entry["arm"])
        if arm_entry["run_id"] != expected_run_id or arm_entry["arm_root"] != expected_root:
            raise ValueError(f"arm {arm_entry['arm']} of pair {pair['pair_id']} records run_id {arm_entry['run_id']!r} arm_root {arm_entry['arm_root']!r} but the plan derives {expected_run_id!r} {expected_root!r}")


def _arm_entry(pair: dict, arm) -> dict:
    """We resolve ARM, given as a label or as a plan arm entry, to the pair's arm entry."""
    label = arm["arm"] if isinstance(arm, dict) else arm
    for entry in pair["arms"]:
        if entry["arm"] == label:
            return entry
    raise ValueError(f"pair {pair['pair_id']} has no arm {label!r}; arms {[entry['arm'] for entry in pair['arms']]}")


def _check_settings(settings: dict) -> dict:
    """We refuse a settings dict that lacks any scenario key of README section 3 or keeps fewer episodes than it flies."""
    if not isinstance(settings, dict):
        raise ValueError(f"settings must be a dict, detected {type(settings).__name__}")
    missing = [key for key in SETTINGS_KEYS if key not in settings]
    if missing:
        raise ValueError(f"settings lack {missing}; required {list(SETTINGS_KEYS)}")
    episodes, keep = int(settings["episodes"]), int(settings["keep_episodes"])
    # O interface/group2/group2_storage.py:244,278 / N :247,281 evict archives down to keep_episodes when each new episode begins, so a run with more episodes than it keeps destroys its first episodes' frame pairs before verification
    if episodes > keep:
        raise ValueError(f"settings episodes={episodes} exceed keep_episodes={keep}: the base retention keeps only the newest keep_episodes episode archives per arm run (O interface/group2/group2_storage.py:278, N :281), so the launcher would delete the first {episodes - keep} episode(s) of frame pairs before verify_arm could count the {episodes} x archived steps it requires; raise R2P_KEEP_EPISODES or plan more pairs with fewer episodes each")
    return settings


def _check_device_index(device: str, visible: int) -> None:
    """We refuse a cuda:N device whose ordinal is outside the devices the allocation exposes, so a wrong knob fails before Kit starts."""
    if not device.startswith("cuda:"):
        return
    ordinal_text = device.split(":", 1)[1]
    if not ordinal_text.isdigit():
        raise ValueError(f"R2P_DEVICE={device!r} is not cuda:<ordinal>")
    if int(ordinal_text) >= visible:
        raise ValueError(f"R2P_DEVICE={device!r} names ordinal {ordinal_text} but the allocation exposes {visible} device(s), ordinals 0..{visible - 1}")


def _atomic_write_json(path: Path, obj) -> Path:
    """We write JSON through a temporary file and os.replace under the umask, never under a forbidden tree."""
    target = pairs.refuse_forbidden_root(Path(path), "arms write")
    # export creates the file under the umask so teammates can read receipts in the team run folder
    return export.atomic_write_text(target, json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n")


def _utc_now() -> str:
    """We stamp UTC in the same form the plan uses."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
