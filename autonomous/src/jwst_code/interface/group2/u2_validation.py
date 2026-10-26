"""Standard-library provisional U2 contracts, validation and temporal consumption.

Adapted from David Trott, MR !1, dc3cf8bedb74a7bca983472346ad0c4e06ac4391.
Synthetic fixture validation is not a Group 2 acceptance receipt.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath

# CONTRACT CONSTANTS (provisional)
# ========================================================================================================
CONTRACT_VERSION = "u2-fixture-contract-v0.2-provisional"
PACKAGE_VERSION = "v0.2-provisional"
PACKAGE_SCHEMA = "group3-u2-handoff-package-v0.2-provisional"
LEGACY_CONTRACT_VERSION = "u2-fixture-contract-v0.1-provisional"
LEGACY_PACKAGE_SCHEMA = "group3-u2-handoff-package-v0.1-provisional"
NATIVE_SCHEMA = "group3-u2-native-package-v2"
LEGACY_NATIVE_SCHEMA = "group3-u2-native-package-v1"
NATIVE_PACKAGE_SCHEMAS = (NATIVE_SCHEMA, LEGACY_NATIVE_SCHEMA)
VALIDATOR_RELATIVE = "tools/u2_validation.py"
FIXTURE_KIND = "synthetic_standin_integrator"

# Vocabulary this contract reuses from the task core; generation checks the live values against these.
EXPECTED_OBSERVATION_VERSION = "jwst-inspection-state-v1"
EXPECTED_TELEMETRY_SCHEMA = "jwst-telemetry-v12"
EXPECTED_CAPTURE_SCHEMA = "group3-live-capture-v2"
EXPECTED_STORAGE_SCHEMA = "group3-image-storage-v1"
COORDINATE_FRAME = "target"           # task origin, world-aligned axes (see TargetRelativeState)
UNITS = "m-rad-s"
QUATERNION_ORDER = "xyzw"

OBS_FIELD_NAMES = (
    "obs_position_x_norm", "obs_position_y_norm", "obs_position_z_norm",
    "obs_quaternion_x", "obs_quaternion_y", "obs_quaternion_z", "obs_quaternion_w",
    "obs_linear_velocity_x_norm", "obs_linear_velocity_y_norm", "obs_linear_velocity_z_norm",
    "obs_angular_velocity_x_norm", "obs_angular_velocity_y_norm", "obs_angular_velocity_z_norm",
    "obs_standoff_error_norm", "obs_coverage_fraction", "obs_speed_norm", "obs_range_norm",
    "obs_abort_requested",
)

TRUTH_KINEMATIC_COLUMNS = (
    "position_x_m", "position_y_m", "position_z_m",
    "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w",
    "linear_velocity_x_mps", "linear_velocity_y_mps", "linear_velocity_z_mps",
    "angular_velocity_x_radps", "angular_velocity_y_radps", "angular_velocity_z_radps",
)
TRUTH_COLUMNS = ("episode_id", "seed", "step", "t_sim_s", "label_stream", *TRUTH_KINEMATIC_COLUMNS, "phase")

OBS_META_COLUMNS = (
    "episode_id", "seed", "step", "acquisition_time_s", "receipt_time_s", "obs_valid",
    "controller_input_step", "stale_age_s", "obs_source", "observation_version",
)
OBS_COLUMNS = (*OBS_META_COLUMNS, *OBS_FIELD_NAMES)

COMMANDED_COLUMNS = (
    "commanded_force_x_normalized", "commanded_force_y_normalized", "commanded_force_z_normalized",
    "commanded_torque_x_normalized", "commanded_torque_y_normalized", "commanded_torque_z_normalized",
)
APPLIED_COLUMNS = (
    "applied_force_x_normalized", "applied_force_y_normalized", "applied_force_z_normalized",
    "applied_torque_x_normalized", "applied_torque_y_normalized", "applied_torque_z_normalized",
)
WRENCH_COLUMNS = (
    "applied_force_x_n", "applied_force_y_n", "applied_force_z_n",
    "applied_torque_x_nm", "applied_torque_y_nm", "applied_torque_z_nm",
)
COMMAND_COLUMNS = (
    "episode_id", "seed", "step", "command_time_s", "controller_input_step",
    *COMMANDED_COLUMNS, "applied_from_command_step", *APPLIED_COLUMNS, *WRENCH_COLUMNS,
    "applies_from_s", "applies_until_s", "next_state_step", "actuation_latency_steps",
)

EVENT_COLUMNS = ("episode_id", "seed", "event_id", "step", "event_time_s", "event_type", "detail")
EVENT_TYPES = (
    "episode_start", "episode_end", "phase_change", "nbv_goal_reached",
    "keepout_violation", "corridor_violation", "velocity_violation", "angular_velocity_violation",
    "outside_range", "abort_trigger", "abort_completed", "return_trigger", "return_completed",
    "fault_onset", "fault_cleared",
)
FAULT_EVENT_TYPES = ("fault_onset", "fault_cleared")

FIXTURE_FILES = ("episode.json", "truth_state.csv", "observations.csv", "commands.csv", "events.csv")
NOMINAL_DIR = "nominal"
FAULT_DIR = "fault_observation_dropout"
TOOL_RELATIVE = "tools/u2_handoff.py"
CONTRACT_RELATIVE = "contract/u2_fixture_contract.json"

DEFAULT_SEED = 20260904          # launcher default seed (launchers/run_autonomous.py)
DEFAULT_MAX_STEPS = 400          # 40 s at dt 0.1 s; seed 20260904 reaches hold at 266 and inspect at 315
DEFAULT_FAULT_ONSET_STEP = 340   # inside the inspect phase for the default seed
DEFAULT_FAULT_DURATION_STEPS = 20

TIME_TOLERANCE_S = 1e-9
OBS_CONSISTENCY_TOLERANCE = 1e-6
QUATERNION_TOLERANCE = 1e-4


# ========================================================================================================
# SMALL SHARED HELPERS (standard library only)
# ========================================================================================================
def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fmt(value: float) -> str:
    """Format numbers for CSV with enough digits for the validator's tolerances."""
    return format(float(value), ".10g")


def _fmt_time(value: float) -> str:
    return format(float(value), ".6f")


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """Write rows with an exact header; unknown keys are an error so columns never drift silently."""
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        header, rows = list(reader.fieldnames or []), list(reader)
    if len(set(header)) != len(header) or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Malformed CSV columns or row width: {path.name}")
    return header, rows


def write_json(path: Path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=False) + "\n", encoding="utf-8")


def build_contract() -> dict:
    """Describe every fixture file, column, unit, frame and timing rule in machine-readable form."""
    scale = {
        "obs_position_*_norm": "position_m / max_range_m",
        "obs_quaternion_*": "body-to-world quaternion, xyzw, unit norm",
        "obs_linear_velocity_*_norm": "linear_velocity_mps / velocity_limit_mps",
        "obs_angular_velocity_*_norm": "angular_velocity_radps / angular_velocity_limit_radps",
        "obs_standoff_error_norm": "(|position_m| - standoff_m) / standoff_m",
        "obs_coverage_fraction": "fraction of coverage patches seen in the current cycle, 0..1",
        "obs_speed_norm": "|linear_velocity_mps| / velocity_limit_mps",
        "obs_range_norm": "|position_m| / max_range_m",
        "obs_abort_requested": "1.0 when an abort is active, else 0.0",
    }
    return {
        "contract_version": CONTRACT_VERSION,
        "status": "PROVISIONAL: Group 3 synthetic format/timing contract; receiving-side U2 agreement "
                  "and acceptance remain unverified. This is not the rendered-frame schema or Group 2 acceptance.",
        "vocabulary_reused_from": {
            "observation_version": EXPECTED_OBSERVATION_VERSION,
            "telemetry_schema": EXPECTED_TELEMETRY_SCHEMA,
            "capture_record_schema": EXPECTED_CAPTURE_SCHEMA,
            "image_storage_schema": EXPECTED_STORAGE_SCHEMA,
        },
        "frames_and_units": {
            "coordinate_frame": COORDINATE_FRAME,
            "frame_definition": "task origin at the target centre, world-aligned axes; positions relative to it",
            "units": UNITS,
            "quaternion_order": QUATERNION_ORDER,
            "quaternion_meaning": "body-to-world rotation of the Inspector; camera boresight is body -X",
            "angular_velocity_axes": "world axes (same as linear velocity)",
            "action_frame": "world-frame force XYZ then torque XYZ, normalized to [-1, 1] of per-axis limits",
            "scope": "Synthetic Simple configuration from episode.json; no current Inspector/PhysX claim. "
                     "Rendered-frame schema and this continuous-state fixture are distinct contracts.",
        },
        "timing": {
            "dt_s": "constant control step; t_sim_s = step * dt_s",
            "state_index": "truth_state row k is the state s_k at t_k; row 0 is the reset state",
            "observation_index": "observations row k is what the controller received before acting at t_k; "
                                 "acquisition_time_s = t_k (snapshot of s_k); receipt_time_s >= acquisition_time_s",
            "observation_latency": "no sensor latency is modelled: receipt_time_s == acquisition_time_s when valid",
            "command_index": "commands row k: commanded_* is the controller output at t_k from the observation it "
                             "actually used (controller_input_step); applied_* is the wrench in force during "
                             "[applies_from_s, applies_until_s) = [t_k, t_k+dt); next_state_step = k + 1",
            "actuation_latency": "actuation_latency_steps = 1: applied_* at step k equals commanded_* at step k-1; "
                                 "applied_* at step 0 is zero",
            "causality": "controller_input_step <= step; no row references a future timestamp",
        },
        "files": {
            "episode.json": "identity, resolved configuration, fixture kind, fault reference",
            "truth_state.csv": {"stream": "restricted_truth", "columns": list(TRUTH_COLUMNS),
                                "note": "answer-key state; never an input to a learned model"},
            "observations.csv": {"stream": "permitted", "columns": list(OBS_COLUMNS), "scaling": scale,
                                 "invalid_rows": "obs_valid=0: receipt_time_s and all obs_* fields are blank; "
                                                 "controller_input_step points at the last valid row (zero-order hold)"},
            "commands.csv": {"columns": list(COMMAND_COLUMNS)},
            "events.csv": {"stream": "restricted_scoring", "columns": list(EVENT_COLUMNS), "event_types": list(EVENT_TYPES),
                           "event_time": "event_time_s = step * dt_s where step is the evaluated state index"},
            "fault.json": "present only in a fault fixture; onset, duration, channel, injection, expected response",
        },
        "forbidden": [
            "observations.csv must not contain any truth_state kinematic column",
            "blank measurements in a fault window must not be filled from truth or interpolated",
            "events.csv and fault.json are scoring labels, never policy/anomaly-detector input features",
        ],
        "controller_input_scope": "observations.csv contains the 18-dimensional state observation only. "
                                  "Scripted navigation/phase guidance is not completely recorded; this fixture "
                                  "cannot replay the full controller or supply BC's derived feature frame "
                                  "(61 values for frame-v3 models, 53 for frame-v2).",
    }



# VALIDATION (standard library only)
# ========================================================================================================
class Report:
    """Collect (check_id, status, message) triples; status is PASS, FAIL or SKIP."""

    def __init__(self):
        self.entries: list[tuple[str, str, str]] = []

    def add(self, check: str, ok: bool, message: str = "") -> None:
        self.entries.append((check, "PASS" if ok else "FAIL", message))

    def skip(self, check: str, message: str) -> None:
        self.entries.append((check, "SKIP", message))

    @property
    def failed(self) -> list[tuple[str, str, str]]:
        return [entry for entry in self.entries if entry[1] == "FAIL"]

    def text(self) -> str:
        width = max(len(check) for check, _, _ in self.entries) if self.entries else 10
        lines = [f"{status:<4} {check:<{width}}  {message}" for check, status, message in self.entries]
        counts = {status: sum(1 for _, s, _ in self.entries if s == status) for status in ("PASS", "FAIL", "SKIP")}
        lines.append(f"PASS={counts['PASS']} FAIL={counts['FAIL']} SKIP={counts['SKIP']}")
        return "\n".join(lines)


def _is_int(text: str) -> bool:
    try:
        int(text)
    except (TypeError, ValueError):
        return False
    return True


def _is_finite_float(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except (TypeError, ValueError):
        return False


def _check_columns(report: Report, name: str, header: list[str], expected: tuple[str, ...]) -> bool:
    ok = header == list(expected)
    report.add(f"{name}.header", ok, "exact column order" if ok else f"got {header}")
    return ok


def safe_package_path(root: Path, relative: str) -> Path:
    """Keep declared files below the package, including after symlink resolution."""
    if (not isinstance(relative, str) or not relative or "\\" in relative
            or PurePosixPath(relative).is_absolute() or PureWindowsPath(relative).drive
            or ".." in PurePosixPath(relative).parts or relative == "."
            or PurePosixPath(relative).as_posix() != relative):
        raise ValueError("Package path must be a canonical relative path")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Package path escapes its root")
    return path


def read_json_object(path: Path) -> dict:
    """Reject non-object metadata and non-finite JSON numbers before semantic checks."""
    def reject(value):
        raise ValueError(f"Non-finite JSON value {value}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key}")
            result[key] = value
        return result

    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def validate_fixture(folder: Path, report: Report, *, prefix: str, package_dt: float | None = None,
                     expected_contract: str | None = None) -> None:
    """Validate one synthetic fixture; malformed input becomes a failed report rather than a traceback."""
    try:
        _validate_fixture(Path(folder), report, prefix, package_dt, expected_contract)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, OverflowError, csv.Error) as exc:
        report.add(f"{prefix}.readable_structure", False, f"{type(exc).__name__}: {exc}")


def _validate_fixture(folder: Path, report: Report, prefix: str, package_dt: float | None,
                      expected_contract: str | None) -> None:
    """Check synthetic streams in dependency order, stopping only at unsafe prerequisites."""
    paths = {name: safe_package_path(folder, name) for name in FIXTURE_FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    report.add(f"{prefix}.files_present", not missing, f"missing {missing}" if missing else "")
    if missing:
        return
    streams = _validate_fixture_metadata_truth(paths, report, prefix, package_dt, expected_contract)
    if streams is None:
        return
    episode, truth, obs, cmds, events = streams
    observation_context = _validate_fixture_observations(episode, truth, obs, cmds, report, prefix)
    if observation_context is None:
        return
    invalid_rows, cfg, config_ok = observation_context
    if not _validate_fixture_commands(cmds, obs, cfg, config_ok, episode["dt_s"], report, prefix):
        return
    _validate_fixture_events(folder, episode, truth, events, invalid_rows, report, prefix)


def _same_time(value, expected: float) -> bool:
    """Compare a recorded timestamp with its expected value using the contract tolerance in seconds."""
    return _is_finite_float(value) and abs(float(value) - expected) <= TIME_TOLERANCE_S


def _validate_fixture_metadata_truth(paths: dict[str, Path], report: Report, prefix: str,
                                     package_dt: float | None, expected_contract: str | None
                                     ) -> tuple[dict, list[dict], list[dict], list[dict], list[dict]] | None:
    """Read exact-column streams and check identity, truth states and timing before dependent checks."""
    episode = read_json_object(paths["episode.json"])
    version = episode.get("contract_version")
    report.add(f"{prefix}.episode.contract_version", version in (CONTRACT_VERSION, LEGACY_CONTRACT_VERSION)
               and (expected_contract is None or version == expected_contract))
    for key, expected in (("coordinate_frame", COORDINATE_FRAME), ("units", UNITS),
                          ("quaternion_order", QUATERNION_ORDER), ("observation_version", EXPECTED_OBSERVATION_VERSION)):
        report.add(f"{prefix}.episode.{key}", episode.get(key) == expected)
    report.add(f"{prefix}.episode.synthetic_declared", episode.get("is_measured_simulator_output") is False
               and episode.get("fixture_kind") == FIXTURE_KIND)
    if version == CONTRACT_VERSION:
        report.add(f"{prefix}.episode.scoring_labels_restricted",
                   episode.get("label_streams", {}).get("events.csv") == "restricted_scoring")
    dt = episode.get("dt_s")
    dt_ok = type(dt) in (int, float) and math.isfinite(dt) and dt > 0
    report.add(f"{prefix}.episode.dt", dt_ok)
    if not dt_ok:
        return
    if package_dt is not None:
        report.add(f"{prefix}.episode.dt_matches_manifest", dt == package_dt)
    episode_id, seed = episode.get("episode_id"), episode.get("seed")
    report.add(f"{prefix}.episode.identity", type(episode_id) is int and type(seed) is int)
    streams = [read_csv(paths[name]) for name in ("truth_state.csv", "observations.csv", "commands.csv", "events.csv")]
    report.add(f"{prefix}.observations.no_truth_columns", not set(streams[1][0]) & set(TRUTH_KINEMATIC_COLUMNS))
    headers_ok = [_check_columns(report, f"{prefix}.{name}", stream[0], columns) for name, stream, columns in zip(
        ("truth_state", "observations", "commands", "events"), streams,
        (TRUTH_COLUMNS, OBS_COLUMNS, COMMAND_COLUMNS, EVENT_COLUMNS), strict=True)]
    if not all(headers_ok):
        return
    truth, obs, cmds, events = (item[1] for item in streams)
    identity_ok = all(_is_int(row["episode_id"]) and _is_int(row["seed"])
                      and int(row["episode_id"]) == episode_id and int(row["seed"]) == seed
                      for rows in (truth, obs, cmds, events) for row in rows)
    report.add(f"{prefix}.cross_file.identity", identity_ok)
    n = len(truth) - 1
    truth_steps = n >= 1 and all(_is_int(row["step"]) for row in truth)
    truth_steps = truth_steps and [int(row["step"]) for row in truth] == list(range(n + 1))
    report.add(f"{prefix}.truth_state.contiguous_steps", truth_steps)
    finite_truth = all(all(_is_finite_float(row[column]) for column in TRUTH_KINEMATIC_COLUMNS) for row in truth)
    report.add(f"{prefix}.truth_state.finite_kinematics", finite_truth)
    if not truth_steps or not finite_truth:
        return
    report.add(f"{prefix}.episode.row_count_and_final_phase", episode.get("steps") == n
               and episode.get("final_phase") == truth[-1]["phase"])
    report.add(f"{prefix}.truth_state.restricted_label", all(row["label_stream"] == "restricted" for row in truth))
    report.add(f"{prefix}.truth_state.time_is_step_times_dt",
               all(_same_time(row["t_sim_s"], k * dt) for k, row in enumerate(truth)))
    report.add(f"{prefix}.truth_state.unit_quaternion_xyzw", all(
        abs(math.sqrt(sum(float(row[c]) ** 2 for c in TRUTH_KINEMATIC_COLUMNS[3:7])) - 1) <= QUATERNION_TOLERANCE
        for row in truth))
    return episode, truth, obs, cmds, events


def _validate_fixture_observations(episode: dict, truth: list[dict], obs: list[dict], cmds: list[dict],
                                   report: Report, prefix: str) -> tuple[list[dict], dict, bool] | None:
    """Check masks, causal input indices and scaling; return dropout rows and resolved scaling validity."""
    dt, n = episode["dt_s"], len(truth) - 1
    for label, rows in (("observations", obs), ("commands", cmds)):
        ok = all(_is_int(row["step"]) for row in rows) and [int(row["step"]) for row in rows] == list(range(n))
        report.add(f"{prefix}.{label}.contiguous_steps", ok)
        if not ok:
            return
    valid_flags = all(row["obs_valid"] in ("0", "1") for row in obs)
    report.add(f"{prefix}.observations.valid_flag", valid_flags)
    if not valid_flags:
        return
    valid_rows = [row for row in obs if row["obs_valid"] == "1"]
    invalid_rows = [row for row in obs if row["obs_valid"] == "0"]
    fields_ok = all(all(_is_finite_float(row[c]) for c in OBS_FIELD_NAMES) for row in valid_rows)
    report.add(f"{prefix}.observations.valid_rows_complete", fields_ok)
    report.add(f"{prefix}.observations.invalid_rows_blank", all(
        row["receipt_time_s"] == "" and all(row[c] == "" for c in OBS_FIELD_NAMES) for row in invalid_rows))
    report.add(f"{prefix}.observations.version", all(row["observation_version"] == EXPECTED_OBSERVATION_VERSION for row in obs))
    report.add(f"{prefix}.observations.source", all(row["obs_source"] == "truth_state_observation" for row in obs))
    report.add(f"{prefix}.observations.acquisition_time",
               all(_same_time(row["acquisition_time_s"], k * dt) for k, row in enumerate(obs)))
    report.add(f"{prefix}.observations.receipt_after_acquisition", all(
        _same_time(row["receipt_time_s"], int(row["step"]) * dt) for row in valid_rows),
        "Synthetic fixture has zero sensor latency; receipt equals acquisition")
    last_valid, causal, stale = None, True, True
    for k, row in enumerate(obs):
        if row["obs_valid"] == "1":
            last_valid = k
        matches = _is_int(row["controller_input_step"]) and last_valid is not None
        matches = matches and int(row["controller_input_step"]) == last_valid
        causal &= matches
        stale &= matches and _same_time(row["stale_age_s"], (k - last_valid) * dt)
    report.add(f"{prefix}.observations.controller_input_causal", causal)
    report.add(f"{prefix}.observations.stale_age", stale)
    if fields_ok:
        report.add(f"{prefix}.observations.semantic_ranges", all(
            0 <= float(row["obs_coverage_fraction"]) <= 1 and float(row["obs_abort_requested"]) in (0, 1)
            for row in valid_rows))
    cfg = episode.get("resolved_config", {}).get("mission", {})
    required = ("max_range_m", "velocity_limit_mps", "angular_velocity_limit_radps", "standoff_m",
                "max_thrust_n", "max_torque_nm")
    config_ok = all(type(cfg.get(key)) in (int, float) and math.isfinite(cfg[key]) and cfg[key] > 0 for key in required)
    report.add(f"{prefix}.episode.resolved_scaling", config_ok)
    if config_ok and fields_ok:
        worst = 0.0
        for row in valid_rows:
            state = truth[int(row["step"])]
            p, q, v, w = ([float(state[c]) for c in TRUTH_KINEMATIC_COLUMNS[s]]
                          for s in (slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 13)))
            distance = math.sqrt(sum(x * x for x in p))
            expected = [x / cfg["max_range_m"] for x in p] + q + [x / cfg["velocity_limit_mps"] for x in v]
            expected += [x / cfg["angular_velocity_limit_radps"] for x in w]
            expected += [(distance - cfg["standoff_m"]) / cfg["standoff_m"]]
            differences = [abs(a - float(row[b])) for a, b in zip(expected, OBS_FIELD_NAMES[:14], strict=True)]
            differences += [abs(float(row["obs_range_norm"]) - distance / cfg["max_range_m"]),
                            abs(float(row["obs_speed_norm"]) - math.sqrt(sum(x*x for x in v)) / cfg["velocity_limit_mps"])]
            worst = max(worst, *differences)
        report.add(f"{prefix}.observations.scaling_matches_truth", worst <= OBS_CONSISTENCY_TOLERANCE)
    return invalid_rows, cfg, config_ok


def _validate_fixture_commands(cmds: list[dict], obs: list[dict], cfg: dict, config_ok: bool, dt: float,
                               report: Report, prefix: str) -> bool:
    """Check command causality, actuation delay and wrench scaling; stop if actions are not numeric."""
    numeric_actions = all(all(_is_finite_float(row[c]) for c in (*COMMANDED_COLUMNS, *APPLIED_COLUMNS, *WRENCH_COLUMNS))
                          for row in cmds)
    report.add(f"{prefix}.commands.finite_actions", numeric_actions)
    if not numeric_actions:
        return False
    report.add(f"{prefix}.commands.normalized_range", all(
        -1 <= float(row[c]) <= 1 for row in cmds for c in (*COMMANDED_COLUMNS, *APPLIED_COLUMNS)))
    report.add(f"{prefix}.commands.next_state_index", all(
        _is_int(row["next_state_step"]) and int(row["next_state_step"]) == k+1 for k, row in enumerate(cmds)))
    report.add(f"{prefix}.commands.applied_interval", all(
        _same_time(row["command_time_s"], k*dt) and _same_time(row["applies_from_s"], k*dt)
        and _same_time(row["applies_until_s"], (k+1)*dt) for k, row in enumerate(cmds)))
    input_ok = True
    for k, row in enumerate(cmds):
        source = row["controller_input_step"]
        if not _is_int(source) or not 0 <= int(source) <= k or source != obs[k]["controller_input_step"]:
            input_ok = False
            continue
        received = obs[int(source)]
        input_ok &= (received["obs_valid"] == "1" and _is_finite_float(received["receipt_time_s"])
                     and float(received["receipt_time_s"]) <= k*dt + TIME_TOLERANCE_S)
    report.add(f"{prefix}.commands.input_causal", input_ok)
    lat = cfg.get("latency_steps")
    latency_ok = type(lat) is int and lat >= 0 and all(
        _is_int(row["actuation_latency_steps"]) and int(row["actuation_latency_steps"]) == lat for row in cmds)
    report.add(f"{prefix}.commands.latency_declared", latency_ok)
    if latency_ok:
        delayed = True
        for k, row in enumerate(cmds):
            if k < lat:
                delayed &= row["applied_from_command_step"] == "" and all(float(row[c]) == 0 for c in APPLIED_COLUMNS)
            else:
                delayed &= (_is_int(row["applied_from_command_step"]) and int(row["applied_from_command_step"]) == k-lat
                            and all(abs(float(row[a])-float(cmds[k-lat][c])) <= 1e-9
                                    for a, c in zip(APPLIED_COLUMNS, COMMANDED_COLUMNS, strict=True)))
        report.add(f"{prefix}.commands.applied_equals_delayed_command", delayed)
    if config_ok:
        report.add(f"{prefix}.commands.wrench_matches_limits", all(
            abs(float(row[w])-float(row[a])*cfg["max_thrust_n" if i < 3 else "max_torque_nm"]) <= 1e-6
            for row in cmds for i, (w, a) in enumerate(zip(WRENCH_COLUMNS, APPLIED_COLUMNS, strict=True))))
    return True


def _validate_fixture_events(folder: Path, episode: dict, truth: list[dict], events: list[dict],
                             invalid_rows: list[dict], report: Report, prefix: str) -> None:
    """Match ordered phase/fault events to truth and the declared observation-dropout window."""
    dt, n = episode["dt_s"], len(truth) - 1
    events_numeric = all(_is_int(row["step"]) and _is_int(row["event_id"]) and 0 <= int(row["step"]) <= n for row in events)
    report.add(f"{prefix}.events.steps_in_range", events_numeric)
    if not events_numeric:
        return
    report.add(f"{prefix}.events.known_types", all(row["event_type"] in EVENT_TYPES for row in events))
    report.add(f"{prefix}.events.time_is_step_times_dt", all(_same_time(row["event_time_s"], int(row["step"])*dt) for row in events))
    report.add(f"{prefix}.events.ordered_ids", [int(row["event_id"]) for row in events] == list(range(1, len(events)+1))
               and [int(row["step"]) for row in events] == sorted(int(row["step"]) for row in events))
    report.add(f"{prefix}.events.start_and_end", bool(events) and events[0]["event_type"] == "episode_start"
               and int(events[0]["step"]) == 0 and events[-1]["event_type"] == "episode_end" and int(events[-1]["step"]) == n
               and sum(row["event_type"] == "episode_start" for row in events) == 1
               and sum(row["event_type"] == "episode_end" for row in events) == 1)
    expected_phases = [(k, truth[k-1]["phase"] + "->" + truth[k]["phase"])
                       for k in range(1, n+1) if truth[k]["phase"] != truth[k-1]["phase"]]
    actual_phases = [(int(row["step"]), row["detail"]) for row in events if row["event_type"] == "phase_change"]
    report.add(f"{prefix}.events.phase_changes_match_truth", actual_phases == expected_phases)
    fault_path = safe_package_path(folder, "fault.json")
    fault_events = [row for row in events if row["event_type"] in FAULT_EVENT_TYPES]
    if episode.get("fault") is None:
        report.add(f"{prefix}.fault.nominal_has_no_fault", not fault_path.exists() and not fault_events and not invalid_rows)
        return
    report.add(f"{prefix}.fault.file_present", fault_path.is_file())
    if not fault_path.is_file():
        return
    fault = read_json_object(fault_path)
    report.add(f"{prefix}.fault.kind", fault.get("fault_type") == "observation_dropout"
               and fault.get("affected_channel") == "policy_observation")
    onset, duration, cleared = (fault[key] for key in ("onset_step", "duration_steps", "cleared_step"))
    window_ok = all(type(value) is int for value in (onset, duration, cleared))
    window_ok = window_ok and duration > 0 and cleared == onset+duration and 1 <= onset < cleared <= n
    report.add(f"{prefix}.fault.window_arithmetic", window_ok
               and _same_time(fault.get("onset_time_s"), onset*dt) and _same_time(fault.get("duration_s"), duration*dt)
               and _same_time(fault.get("cleared_time_s"), cleared*dt))
    if not window_ok:
        return
    report.add(f"{prefix}.fault.invalid_rows_equal_window", {int(row["step"]) for row in invalid_rows} == set(range(onset, cleared)))
    report.add(f"{prefix}.fault.zero_order_hold", all(row["controller_input_step"] == str(onset-1) for row in invalid_rows))
    report.add(f"{prefix}.fault.events_match", [(row["event_type"], int(row["step"])) for row in fault_events]
               == [("fault_onset", onset), ("fault_cleared", cleared)])
    report.add(f"{prefix}.fault.episode_reference", episode["fault"] == fault.get("fault_id"))
    report.add(f"{prefix}.fault.synthetic_declared", fault.get("synthetic") is True)


def validate_package(package_dir: Path) -> Report:
    """Dispatch native packages or verify complete synthetic manifests and both fixture streams."""
    report, package_dir = Report(), Path(package_dir)
    try:
        manifest_path = safe_package_path(package_dir, "manifest.json")
        report.add("package.manifest_present", manifest_path.is_file())
        if not manifest_path.is_file():
            return report
        manifest = read_json_object(manifest_path)
        schema = manifest.get("package_schema", manifest.get("schema"))
        if schema == "group3-u2-collection-v1":
            return _validate_collection(package_dir, manifest)
        if schema in NATIVE_PACKAGE_SCHEMAS:
            if __package__:
                from .u2_native_validation import validate_native_package
            else:
                from u2_native_validation import validate_native_package
            return validate_native_package(package_dir)
        legacy = schema == LEGACY_PACKAGE_SCHEMA
        report.add("package.schema", schema in (PACKAGE_SCHEMA, LEGACY_PACKAGE_SCHEMA))
        expected_contract = LEGACY_CONTRACT_VERSION if legacy else CONTRACT_VERSION
        report.add("package.contract_version", manifest.get("contract", {}).get("version") == expected_contract)
        tools = [("contract", CONTRACT_RELATIVE, "contract"), ("tool", TOOL_RELATIVE, "generator_tool")]
        if not legacy:
            tools.append(("validator", VALIDATOR_RELATIVE, "validator_tool"))
        for name, relative, key in tools:
            path = safe_package_path(package_dir, relative)
            report.add(f"package.{name}_present", path.is_file())
            if path.is_file():
                report.add(f"package.{name}_hash", sha256_file(path) == manifest.get(key, {}).get("sha256"))
        contract = read_json_object(safe_package_path(package_dir, CONTRACT_RELATIVE))
        report.add("package.contract_content_version", contract.get("contract_version") == expected_contract)
        if not legacy:
            report.add("package.contract_scoring_labels_restricted",
                       contract.get("files", {}).get("events.csv", {}).get("stream") == "restricted_scoring")
        report.add("package.contract_columns", all(contract.get("files", {}).get(name, {}).get("columns") == list(columns)
                   for name, columns in (("truth_state.csv", TRUTH_COLUMNS), ("observations.csv", OBS_COLUMNS),
                                         ("commands.csv", COMMAND_COLUMNS), ("events.csv", EVENT_COLUMNS))))
        expected_files = {f"{folder}/{name}" for folder in (NOMINAL_DIR, FAULT_DIR) for name in FIXTURE_FILES}
        expected_files.add(f"{FAULT_DIR}/fault.json")
        hashes = manifest.get("file_sha256", {})
        if not isinstance(hashes, dict):
            raise ValueError("file_sha256 must be an object")
        complete = set(hashes) == expected_files
        report.add("package.complete_fixture_hashes", complete, "all eleven fixture files must be listed exactly once")
        # Validate every supplied key before reading it, including unknown extras.
        paths = {relative: safe_package_path(package_dir, relative) for relative in hashes}
        integrity = all(path.is_file() and isinstance(hashes[relative], str)
                        and sha256_file(path) == hashes[relative] for relative, path in paths.items())
        report.add("package.fixture_hashes", complete and integrity, "exact required file set and byte hashes")
        report.add("package.synthetic_declared", manifest.get("generation", {}).get("measured_simulator_output") is False
                   and manifest.get("generation", {}).get("fixture_kind") == FIXTURE_KIND)
        report.add("package.acceptance_not_claimed", manifest.get("acceptance", {}).get("acceptance_receipt") == "not issued"
                   and manifest.get("acceptance", {}).get("group2_receiving_test") == "not run")
        report.skip("package.external_contract_compliance", "Provisional format; Group 2 receiving acceptance not verified")
        for folder in (NOMINAL_DIR, FAULT_DIR):
            validate_fixture(safe_package_path(package_dir, folder), report, prefix=folder,
                             package_dt=manifest.get("generation", {}).get("dt_s"), expected_contract=expected_contract)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, OverflowError, ImportError, csv.Error) as exc:
        report.add("package.readable_structure", False, f"{type(exc).__name__}: {exc}")
    return report


def _validate_collection(package_dir: Path, manifest: dict) -> Report:
    """Validate finalized parallel-worker results without following nested collections."""
    report = Report()
    members, missing, failed = (manifest.get(key) for key in ("members", "missing", "failed"))
    lists_ok = all(isinstance(items, list) and all(isinstance(name, str) for name in items)
                   for items in (members, missing, failed))
    report.add("collection.member_lists", lists_ok)
    if not lists_ok:
        return report
    report.add("collection.finalized", manifest.get("finalized") is True)
    report.add("collection.status", manifest.get("status") in ("completed", "stopped")
               and not manifest.get("error"))
    report.add("collection.no_missing_workers", not missing)
    report.add("collection.no_failed_workers", not failed)
    report.add("collection.nonempty", bool(members))
    report.add("collection.unique_members", len(members) == len(set(members)))
    for name in (*missing, *failed):
        if PurePosixPath(name).name != name or name in (".", ".."):
            raise ValueError("Collection worker names must be direct child directories")
        safe_package_path(package_dir, name)
    for index, name in enumerate(members):
        if PurePosixPath(name).name != name or name in (".", ".."):
            raise ValueError("Collection members must be direct child directories")
        child = safe_package_path(package_dir, name)
        if child.parent != package_dir.resolve():
            raise ValueError("Collection member must resolve to a direct child directory")
        member = read_json_object(safe_package_path(child, "manifest.json"))
        native = member.get("package_schema", member.get("schema")) in NATIVE_PACKAGE_SCHEMAS
        report.add(f"collection.member_{index}.native_schema", native)
        if native:
            child_report = validate_package(child)
            report.entries.extend((f"{name}.{check}", status, message)
                                  for check, status, message in child_report.entries)
    return report


def consume(fixture_dir: Path, *, window: int = 10) -> dict:
    """Count causal masked windows only after validation; scoring labels never enter input windows."""
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    fixture_dir = Path(fixture_dir)
    episode = read_json_object(safe_package_path(fixture_dir, "episode.json"))
    if episode.get("package_schema") in NATIVE_PACKAGE_SCHEMAS:
        if __package__:
            from .u2_native_validation import consume_native
        else:
            from u2_native_validation import consume_native
        return consume_native(fixture_dir, window=window)
    report = Report()
    validate_fixture(fixture_dir, report, prefix=fixture_dir.name)
    if report.failed:
        raise ValueError("Cannot consume invalid U2 fixture: " + "; ".join(check for check, _, _ in report.failed))
    dt = episode["dt_s"]
    _, obs = read_csv(safe_package_path(fixture_dir, "observations.csv"))
    _, cmds = read_csv(safe_package_path(fixture_dir, "commands.csv"))
    windows, masked = 0, 0
    for end, final in enumerate(obs):
        rows = obs[max(0, end-window+1):end+1]
        deadline = int(final["step"])*dt
        if any(row["obs_valid"] == "1" and float(row["receipt_time_s"]) > deadline+TIME_TOLERANCE_S for row in rows):
            raise ValueError("Future observation in a consumer input window")
        windows += 1
        masked += sum(row["obs_valid"] == "0" for row in rows)
    valid = [row["obs_valid"] == "1" for row in obs]
    gaps, start = [], None
    for i, flag in enumerate(valid + [True]):
        if not flag and start is None:
            start = i
        if flag and start is not None:
            gaps.append((start, i))
            start = None
    # This is an offline score after all input windows have been checked; it is not a model feature.
    _, events = read_csv(safe_package_path(fixture_dir, "events.csv"))
    onset = [int(row["step"]) for row in events if row["event_type"] == "fault_onset"]
    cleared = [int(row["step"]) for row in events if row["event_type"] == "fault_cleared"]
    labelled = list(zip(onset, cleared, strict=True))
    return {"fixture_id": episode["fixture_id"], "steps": len(obs), "valid_observations": sum(valid),
            "windows": windows, "window_length": window, "masked_entries": masked,
            "future_timestamp_leaks": 0, "gaps_detected_from_validity": gaps,
            "fault_windows_labelled": labelled, "gaps_match_labels": gaps == labelled,
            "commands_read": len(cmds), "truth_state_opened": True,
            "truth_used_by_preflight_validator": True, "truth_used_for_input_windows": False,
            "events_usage": "offline_scoring_only"}
