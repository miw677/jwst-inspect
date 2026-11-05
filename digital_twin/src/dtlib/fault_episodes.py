"""G1-24 reference fault episodes: replay a retained encounter from a survey checkpoint healthy and with one temporal fault applied, and sample the inspector's observable channels from the G1-23 noise models."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

STEP_FIELDS = ("et", "relative_m", "velocity_m_s", "rotation", "omega_body", "battery_j", "load_power_w", "solar_power_w", "propellant_kg", "force_body_n", "srp_inertial_m_s2", "mass_kg", "thrust_on")


def sha256_file(path: Path) -> str:
    """Streamed digest of one retained input."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_gravity_inputs(source_root: Path, attempt_root: Path, checkpoint: Path) -> dict[str, dict[str, str]]:
    """Stage hash-pinned EGM96 files, normalizing only their original attempt-root metadata path."""
    source_root = Path(source_root).resolve()
    attempt_root = Path(attempt_root).resolve()
    record = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    field = record.get("core", {}).get("environment", {}).get("earth_harmonics")
    if not isinstance(field, dict):
        raise ValueError(f"checkpoint {checkpoint} has no pinned Earth harmonics model")
    metadata_source = source_root / "egm96.json"
    coefficients_source = source_root / "egm96_coefficients.npy"
    if not metadata_source.is_file() or not coefficients_source.is_file():
        raise FileNotFoundError(f"gravity source {source_root} must contain egm96.json and egm96_coefficients.npy")
    metadata = json.loads(metadata_source.read_text(encoding="utf-8"))
    try:
        metadata["source"]["path"] = str(Path(field["attempt_root"]) / "inputs/gravity/egm96.zip")
        expected_metadata = field["metadata_sha256"]
        expected_coefficients = field["coefficients_sha256"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"checkpoint {checkpoint} has incomplete Earth harmonics pins") from exc
    metadata_bytes = (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
    metadata_digest = hashlib.sha256(metadata_bytes).hexdigest()
    if metadata_digest != expected_metadata:
        raise ValueError(f"gravity metadata does not match checkpoint pin: expected {expected_metadata}, received {metadata_digest}")
    coefficients_digest = sha256_file(coefficients_source)
    if coefficients_digest != expected_coefficients:
        raise ValueError(f"gravity coefficients do not match checkpoint pin: expected {expected_coefficients}, received {coefficients_digest}")

    destination_root = attempt_root / "inputs" / "gravity"
    destination_root.mkdir(parents=True, exist_ok=True)
    staged = {
        "egm96.json": (metadata_bytes, metadata_digest),
        "egm96_coefficients.npy": (coefficients_source.read_bytes(), coefficients_digest),
    }
    for name, (payload, digest) in staged.items():
        destination = destination_root / name
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or sha256_file(destination) != digest:
                raise FileExistsError(f"refusing to overwrite conflicting gravity input {destination}")
            continue
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_bytes(payload)
        temporary.replace(destination)
    return {name: {"path": f"inputs/gravity/{name}", "sha256": digest}
            for name, (_, digest) in staged.items()}


def _rebase_gravity_root(environment: Any) -> None:
    gravity_root = os.environ.get("DT_FAULT_GRAVITY_ROOT")
    earth_harmonics = environment.get("earth_harmonics") if isinstance(environment, dict) else None
    if gravity_root and isinstance(earth_harmonics, dict):
        earth_harmonics["attempt_root"] = str(Path(gravity_root).resolve())


def command_event(command: dict[str, Any] | None, episode_start_et: float) -> dict[str, Any] | None:
    """Represent one applied fault command as explicit event-level supervision truth."""
    if command is None:
        return None
    if command.get("schema") != "fault_command_v1":
        raise ValueError(f"unsupported fault command schema {command.get('schema')!r}")
    try:
        start_et = float(episode_start_et)
        onset = float(command["onset_s"])
        duration = float(command["duration_s"])
        horizon = float(command["horizon_s"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("fault command event is missing numeric timing fields") from exc
    if not all(math.isfinite(value) for value in (start_et, onset, duration, horizon)) or horizon <= 0 or onset < 0 or duration <= 0 or onset + duration > horizon:
        raise ValueError("fault command event has an invalid time window")
    reserved = {"schema", "registry", "registry_sha256", "family", "kind", "channel", "severity", "seed", "horizon_s", "onset_s", "duration_s", "truth_access"}
    return {"schema": "g1_24_fault_event_v1", "event_id": f"fault-command-{command['family']}-{command['severity']}-{int(command['seed'])}",
            "event_type": "fault_injection", "fault_present": True, "truth_source": "fault_command",
            "family": command["family"], "kind": command["kind"], "severity": command["severity"],
            "channel": command["channel"], "seed": int(command["seed"]),
            "onset_s": onset, "duration_s": duration, "start_et": start_et + onset, "end_et": start_et + onset + duration,
            "parameters": {key: value for key, value in command.items() if key not in reserved},
            "truth_access": command["truth_access"], "registry_sha256": command["registry_sha256"]}


def measurement_fault_truth_record(control: dict[str, Any], command: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any]:
    """Record a sensor-only fault while retaining healthy physical events."""
    control_unit = control.get("unit")
    control_events = control.get("events", [])
    if (
        not isinstance(control_unit, dict)
        or control_unit.get("kind") != "healthy"
        or not isinstance(control_events, list)
        or any(
            not isinstance(event, dict)
            or event.get("event_type") == "fault_injection"
            or event.get("fault_present") is True
            or event.get("truth_source") == "fault_command"
            for event in control_events
        )
    ):
        raise ValueError("measurement-only fault truth requires a healthy control without injected faults")
    if command.get("family") != "attitude_estimate_bias" or unit.get("family") != command.get("family"):
        raise ValueError("measurement-only truth supports only attitude_estimate_bias commands")
    if unit.get("kind") != "faulted" or unit.get("severity") != command.get("severity"):
        raise ValueError("measurement-only fault unit does not match its command")
    if any(control_unit.get(key) != unit.get(key) for key in ("target", "episode", "start_index")):
        raise ValueError("measurement-only fault and healthy control must share target, episode, and start index")
    event = command_event(command, float(control["start_et"]))
    if event is None:
        raise ValueError("measurement-only fault command did not produce event truth")
    record = copy.deepcopy(control)
    record["unit"] = {**record["unit"], **unit}
    record["events"] = [*record.get("events", []), event]
    record["window"] = {}
    record["faulted_nozzle_duty_in_window"] = None
    return record


def encounter_chain(directory: Path) -> list[dict[str, Any]]:
    """Every retained checkpoint of one encounter in epoch order with the receipt that produced it, resolved inside the same directory."""
    directory = Path(directory)
    rows = []
    for path in directory.glob("*.checkpoint.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        receipt = directory / Path(record["receipt"]).name
        if not receipt.is_file():
            raise FileNotFoundError(f"checkpoint {path.name} names receipt {receipt.name}, absent from {directory}")
        core = record["core"]
        rows.append({"et": float(core["et"]), "phase": core["phase"], "status": core["status"], "checkpoint": path, "receipt": receipt, "receipt_sha256": record.get("receipt_sha256")})
    rows.sort(key=lambda row: row["et"])
    if not rows:
        raise FileNotFoundError(f"no retained checkpoints in {directory}")
    return rows


def restore(checkpoint: Path):
    """Restore a retained checkpoint under this source; the identity is re-stamped because only file hashes differ, the physics it pins does not."""
    from observatory.encounter import Encounter

    core = copy.deepcopy(json.loads(Path(checkpoint).read_text(encoding="utf-8"))["core"])
    _rebase_gravity_root(core.get("environment"))
    core["identity"] = Encounter(core["engineering"], core["config"], core["environment"]).identity
    return Encounter.restore(core)


def survey_starts(chain: list[dict[str, Any]], horizon_s: float, count: int, seed_base: int, seed: int, target: str) -> list[int]:
    """Seeded distinct start indices whose retained intervals reach one horizon ahead inside one running survey; retained intervals need not be uniform."""
    times = np.array([row["et"] for row in chain])
    running = np.array([row["phase"] == "survey" and row["status"] == "running" for row in chain])
    ends = np.searchsorted(times, times + horizon_s - 1e-6)
    broken = np.concatenate(([0], np.cumsum(~running)))
    eligible = [i for i in range(len(chain)) if ends[i] < len(chain) and broken[ends[i] + 1] == broken[i]]
    if len(eligible) < count:
        raise RuntimeError(f"{target} encounter holds {len(eligible)} survey starts with {horizon_s} s of retained intervals, fewer than {count}")
    salt = int(hashlib.sha256(f"{target}:episode_starts".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([int(seed_base), int(seed), salt])
    return [int(eligible[i]) for i in rng.choice(len(eligible), size=count, replace=False)]


def fault_window(command: dict[str, Any] | None, core, start_et: float) -> dict[str, Any] | None:
    """The encounter fault window a temporal command defines from the episode start; measurement-only faults leave the dynamics untouched."""
    if command is None or command["family"] == "attitude_estimate_bias":
        return None
    window = {"start_et": start_et + float(command["onset_s"]), "end_et": start_et + float(command["onset_s"]) + float(command["duration_s"])}
    names = [row["name"] for row in core.engineering["propulsion"]["thrusters"]]
    if command["family"] == "thrust_underperformance":
        if command["thruster"] not in names:
            raise ValueError(f"commanded thruster {command['thruster']} is not one of the vehicle's {len(names)} nozzles")
        scales = np.ones(len(names))
        scales[names.index(command["thruster"])] = float(command["thrust_scale"])
        window["thrust_scale"] = scales
    elif command["family"] == "power_deviation":
        window["extra_power_w"] = float(core.p["avionics_power_w"]) * (float(command["power_scale"]) - 1.0)
    else:
        raise ValueError(f"no encounter mapping for temporal family {command['family']}")
    return window


def numeric_leaves(node: Any, prefix: str = ""):
    """Every numeric array in a nested state, keyed by its path."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from numeric_leaves(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(node, list | tuple):
        array = np.asarray(node, dtype=object)
        if array.size and all(isinstance(v, int | float) and not isinstance(v, bool) for v in array.ravel()):
            yield prefix, np.asarray(node, dtype=float)
        else:
            for index, value in enumerate(node):
                yield from numeric_leaves(value, f"{prefix}[{index}]")
    elif isinstance(node, int | float) and not isinstance(node, bool):
        yield prefix, np.asarray(float(node))


def replay(chain: list[dict[str, Any]], start: int, horizon_s: float, fault: dict[str, Any] | None = None, compare_retained: bool = False) -> dict[str, Any]:
    """Advance a restored survey checkpoint through its retained interval environments for one horizon, returning step-rate truth arrays, events and, when asked, the largest difference from the retained states."""
    core = restore(chain[start]["checkpoint"])
    core.fault = fault
    start_et = float(core.et)
    steps = {name: [] for name in STEP_FIELDS}
    largest, intervals, kernels = 0.0, 0, set()
    for item in chain[start + 1:]:
        # the last interval may cross the horizon, so a non-uniform retained cadence still covers it
        if core.et >= start_et + horizon_s - 1e-6:
            break
        receipt = json.loads(item["receipt"].read_text(encoding="utf-8"))
        environment_end = copy.deepcopy(receipt["environment"])
        _rebase_gravity_root(environment_end)
        core.advance(environment_end)
        from observatory.encounter import LAST_INTEGRATION

        kernels.add(f"{LAST_INTEGRATION.get('kernel')}:{LAST_INTEGRATION.get('fallback_step')}")
        intervals += 1
        for row in core.interval_records:
            state = row["relative_com_state"]
            actuators = row["actuators"]
            steps["et"].append(row["et"])
            steps["relative_m"].append(state[:3])
            steps["velocity_m_s"].append(state[3:])
            steps["rotation"].append(row["body_to_inertial"])
            steps["omega_body"].append(row["angular_velocity_body_rad_s"])
            steps["battery_j"].append(row["resources"]["battery_energy_j"])
            steps["load_power_w"].append(actuators["load_power_w"])
            steps["solar_power_w"].append(actuators["solar_power_w"])
            steps["propellant_kg"].append(row["resources"]["propellant_kg"])
            steps["force_body_n"].append(actuators["actual_force_body_n"])
            steps["srp_inertial_m_s2"].append(actuators["srp_acceleration_m_s2"])
            steps["mass_kg"].append(row["resources"]["mass_kg"])
            steps["thrust_on"].append(actuators["thruster_fraction"])
        if compare_retained:
            replayed, kept = dict(numeric_leaves(core.state())), dict(numeric_leaves(receipt["state"]))
            for key in set(replayed) & set(kept):
                if replayed[key].shape == kept[key].shape and replayed[key].size:
                    largest = max(largest, float(np.max(np.abs(replayed[key] - kept[key]))))
        if core.status != "running":
            break
    arrays = {name: np.asarray(values, dtype=float) for name, values in steps.items()}
    return {"start_et": start_et, "end_et": float(core.et), "intervals": intervals, "steps": int(len(arrays["et"])), "status": core.status, "phase": core.phase,
            "reason": core.reason, "events": copy.deepcopy(core.event_log), "kernels": sorted(kernels), "largest_retained_difference": largest if compare_retained else None,
            "arrays": arrays, "camera_axis_body": list(core.engineering["camera"]["mounts"][0]["optical_axis_body"])}


def _rate_indices(times: np.ndarray, start_et: float, rate_hz: float) -> np.ndarray:
    """Step indices nearest each sample time of a sensor at its declared rate, from the episode start."""
    period = 1.0 / rate_hz
    samples = start_et + period * np.arange(1, int(math.floor((times[-1] - start_et) / period + 1e-9)) + 1)
    return np.clip(np.searchsorted(times, samples - 1e-9), 0, len(times) - 1)


def _noise_basis(axis: np.ndarray) -> np.ndarray:
    """An orthonormal body basis whose third column is the camera boresight."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    first = np.cross(axis, helper)
    first /= np.linalg.norm(first)
    return np.stack((first, np.cross(axis, first), axis), axis=1)


def load_tables(inertial_path: Path, state_path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """One unit's inertial-rate and state-rate truth tables, with multi-column fields reassembled."""
    import pyarrow.parquet as pq

    tables = []
    for path in (inertial_path, state_path):
        table = pq.read_table(Path(path)).to_pydict()
        grouped: dict[str, list] = {}
        for name in table:
            base, _, suffix = name.rpartition("_")
            if base and suffix.isdigit():
                grouped.setdefault(base, []).append((int(suffix), name))
            else:
                grouped.setdefault(name, []).append((-1, name))
        tables.append({base: np.asarray(table[parts[0][1]]) if parts[0][0] < 0 else np.stack([np.asarray(table[name]) for _, name in sorted(parts)], axis=1) for base, parts in grouped.items()})
    return tables[0], tables[1]


def sample_channels(inertial: dict[str, np.ndarray], state: dict[str, np.ndarray], spec: dict[str, Any], noise_seed: int, command: dict[str, Any] | None, camera_axis_body: list[float]) -> dict[str, dict[str, np.ndarray]]:
    """The observable inertial and attitude-estimate streams and the battery housekeeping stream from a unit's truth tables, with the G1-23 noise drawn from one seeded generator and a measurement fault applied inside its window."""
    rng = np.random.default_rng(int(noise_seed))
    sensor = spec["sensors"]["inertial"]
    model, rate = sensor["noise_model"], float(sensor["sample_rate_hz"]["value"])
    gyro_sigma = float(model["gyro_angle_random_walk"]["value"]) / 60.0 * math.sqrt(rate)
    accel_sigma = float(model["accel_velocity_random_walk"]["value"]) / 60.0 * math.sqrt(rate)
    gyro_truth, force_truth = inertial["omega_body_rad_s"].astype(float), inertial["specific_force_body_m_s2"].astype(float)
    gyro_bias = rng.normal(0.0, float(model["gyro_bias_instability"]["value"]), 3)
    accel_bias = rng.normal(0.0, float(model["accel_bias_instability"]["value"]), 3)
    channels = {"inertial": {"t_s": inertial["t_s"].astype(float), "gyro_rad_s": gyro_truth + gyro_bias + rng.normal(0.0, gyro_sigma, gyro_truth.shape),
                             "accel_m_s2": force_truth + accel_bias + rng.normal(0.0, accel_sigma, force_truth.shape), "valid": np.ones(len(gyro_truth), dtype=bool)}}
    attitude = spec["sensors"]["attitude_estimate"]
    basis = _noise_basis(np.asarray(camera_axis_body))
    sigma = np.array([float(attitude["noise_model"]["sigma_cross_boresight_rad"]["value"])] * 2 + [float(attitude["noise_model"]["sigma_about_boresight_rad"]["value"])])
    sample_t = state["t_s"].astype(float)
    true_rotation = Rotation.from_quat(state["quaternion_xyzw"].astype(float))
    estimate = true_rotation * Rotation.from_rotvec(rng.normal(0.0, 1.0, (len(sample_t), 3)) * sigma @ basis.T)
    valid = np.ones(len(sample_t), dtype=bool)
    if command is not None and command["family"] == "attitude_estimate_bias":
        inside = (sample_t >= float(command["onset_s"])) & (sample_t < float(command["onset_s"]) + float(command["duration_s"]))
        if command["mode"] == "dropout":
            valid &= ~inside
        elif inside.any():
            quaternions = estimate.as_quat()
            quaternions[inside] = (estimate[inside] * Rotation.from_rotvec(np.asarray(command["axis"], dtype=float) * float(command["bias_rad"]))).as_quat()
            estimate = Rotation.from_quat(quaternions)
    quaternion = estimate.as_quat()
    quaternion[~valid] = np.nan
    channels["attitude_estimate"] = {"t_s": sample_t, "quaternion_xyzw": quaternion, "valid": valid}
    channels["battery_state"] = {"t_s": sample_t, "energy_j": state["battery_j"].astype(float), "load_power_w": state["load_power_w"].astype(float), "valid": np.ones(len(sample_t), dtype=bool)}
    return channels


def channel_statistic(channel: str, faulted: dict[str, np.ndarray], healthy: dict[str, np.ndarray], window: tuple[float, float], spec: dict[str, Any]) -> dict[str, Any]:
    """A per-sample mean squared difference between a stream and its healthy pair inside the fault window, in units of the summed noise variance; dropout counts as invalid samples."""
    t = faulted["t_s"]
    inside = (t >= window[0]) & (t < window[1])
    if not inside.any():
        return {"samples": 0, "statistic": None, "invalid_samples": 0}
    invalid = int(np.count_nonzero(~faulted["valid"][inside]))
    if channel == "inertial":
        model, rate = spec["sensors"]["inertial"]["noise_model"], float(spec["sensors"]["inertial"]["sample_rate_hz"]["value"])
        sigma = np.r_[[float(model["gyro_angle_random_walk"]["value"]) / 60.0 * math.sqrt(rate)] * 3, [float(model["accel_velocity_random_walk"]["value"]) / 60.0 * math.sqrt(rate)] * 3]
        delta = (np.c_[faulted["gyro_rad_s"], faulted["accel_m_s2"]] - np.c_[healthy["gyro_rad_s"], healthy["accel_m_s2"]]) / sigma
        both = faulted["valid"] & healthy["valid"]
        before = both & (t < window[0])
        # the two streams carry independent per-episode biases, so the pre-onset mean difference is removed before the window is scored
        offset = delta[before].mean(axis=0) if before.any() else np.zeros(delta.shape[1])
        scored = delta[inside & both] - offset
        value = float(np.mean(scored**2) / 2.0) if len(scored) else None
    elif channel == "attitude_estimate":
        model = spec["sensors"]["attitude_estimate"]["noise_model"]
        sigma = math.sqrt(2 * float(model["sigma_cross_boresight_rad"]["value"]) ** 2 + float(model["sigma_about_boresight_rad"]["value"]) ** 2)
        both = faulted["valid"][inside] & healthy["valid"][inside]
        if both.any():
            delta = Rotation.from_quat(faulted["quaternion_xyzw"][inside][both]).inv() * Rotation.from_quat(healthy["quaternion_xyzw"][inside][both])
            value = float(np.mean(np.linalg.norm(delta.as_rotvec(), axis=1) ** 2) / (2.0 * sigma**2))
        else:
            value = None
    elif channel == "battery_state":
        value = float(max(np.max(np.abs(faulted["energy_j"][inside] - healthy["energy_j"][inside])), np.max(np.abs(faulted["load_power_w"][inside] - healthy["load_power_w"][inside]))))
    else:
        raise ValueError(f"no statistic for channel {channel}")
    return {"samples": int(np.count_nonzero(inside)), "statistic": value, "invalid_samples": invalid}


def write_json_atomic(path: Path, payload: Any) -> str:
    """Write one JSON record through a temporary file and return its digest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return sha256_file(path)


def write_parquet_atomic(path: Path, columns: dict[str, np.ndarray]) -> str:
    """Write one channel table as parquet through a temporary file and return its digest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = {}
    for name, values in columns.items():
        values = np.asarray(values)
        if values.ndim == 1:
            table[name] = pa.array(values)
        else:
            for column in range(values.shape[1]):
                table[f"{name}_{column}"] = pa.array(values[:, column])
    temporary = path.with_name(path.name + ".tmp")
    # byte-stream split only takes effect without dictionary encoding; both are lossless and cut a 1800 s inertial table about fivefold
    pq.write_table(pa.table(table), temporary, compression=os.environ.get("DT_FAULT_PARQUET_COMPRESSION", "zstd"), compression_level=int(os.environ.get("DT_FAULT_PARQUET_LEVEL", "19")),
                   use_byte_stream_split=os.environ.get("DT_FAULT_PARQUET_SPLIT", "1") == "1", use_dictionary=os.environ.get("DT_FAULT_PARQUET_SPLIT", "1") != "1")
    temporary.replace(path)
    return sha256_file(path)


def noise_seed(seed: int, target: str, episode: int, stream: str) -> int:
    """A reproducible noise seed for one target, episode and draw, independent across draws."""
    salt = int(hashlib.sha256(f"{target}:{episode}:{stream}".encode()).hexdigest()[:8], 16)
    return int(np.random.SeedSequence([int(seed), salt]).generate_state(1)[0])


def score_episode(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Every channel statistic of one episode's faulted units against an independent healthy draw, beside the null statistic of two healthy draws over the same window."""
    import yaml

    spec = yaml.safe_load(Path(task["spec_path"]).read_text(encoding="utf-8"))
    healthy_tables = load_tables(*task["healthy_tables"])
    axis = task["camera_axis_body"]
    reference = sample_channels(*healthy_tables, spec, task["noise_seed_b"], None, axis)
    null_draw = sample_channels(*healthy_tables, spec, task["noise_seed_a"], None, axis)
    rows = []
    for unit in task["faulted"]:
        command = json.loads(Path(unit["command_path"]).read_text(encoding="utf-8"))
        tables = load_tables(*unit["tables"]) if unit["tables"] else healthy_tables
        draw = sample_channels(*tables, spec, task["noise_seed_a"], command, axis)
        window = (float(command["onset_s"]), float(command["onset_s"]) + float(command["duration_s"]))
        for channel in task["channels"]:
            faulted = channel_statistic(channel, draw[channel], reference[channel], window, spec)
            null = channel_statistic(channel, null_draw[channel], reference[channel], window, spec)
            rows.append({"target": task["target"], "episode": int(task["episode"]), "unit_id": unit["unit_id"], "family": command["family"], "severity": command["severity"],
                         "channel": channel, "statistic": faulted["statistic"], "null_statistic": null["statistic"], "samples": faulted["samples"],
                         "invalid_samples": faulted["invalid_samples"], "onset_s": window[0], "duration_s": window[1] - window[0], "mode": command.get("mode")})
    return rows
