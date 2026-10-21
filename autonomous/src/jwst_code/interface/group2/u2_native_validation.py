"""Standard-library validation and causal reading of actual-flight U2 packages.

Unlike the synthetic fixture validator, this checks recorded transitions without claiming that measured
actuation equals a delayed command or that an actual policy observation equals freshly normalized truth.
It can run beside u2_validation.py in a copied package, without Torch, Isaac or the project installed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    from .u2_validation import (
        APPLIED_COLUMNS, COMMAND_COLUMNS, COMMANDED_COLUMNS, EVENT_COLUMNS, EVENT_TYPES,
        OBS_COLUMNS, OBS_FIELD_NAMES, TRUTH_COLUMNS, TRUTH_KINEMATIC_COLUMNS, WRENCH_COLUMNS,
        NATIVE_SCHEMA, LEGACY_NATIVE_SCHEMA, NATIVE_PACKAGE_SCHEMAS, Report, read_csv, sha256_file,
        safe_package_path as _safe_path, read_json_object as _json_object,
    )
except ImportError:
    from u2_validation import (
        APPLIED_COLUMNS, COMMAND_COLUMNS, COMMANDED_COLUMNS, EVENT_COLUMNS, EVENT_TYPES,
        OBS_COLUMNS, OBS_FIELD_NAMES, TRUTH_COLUMNS, TRUTH_KINEMATIC_COLUMNS, WRENCH_COLUMNS,
        NATIVE_SCHEMA, LEGACY_NATIVE_SCHEMA, NATIVE_PACKAGE_SCHEMAS, Report, read_csv, sha256_file,
        safe_package_path as _safe_path, read_json_object as _json_object,
    )


NATIVE_OBS_COLUMNS = (*OBS_COLUMNS, "timing_source", "available_at_sim_time_s", "control_mode",
                      "policy_observation_consumed")
NATIVE_COMMAND_COLUMNS = (*COMMAND_COLUMNS, "control_mode", "manual_assisted", "actuation_model",
                          "requested_action_json")
NATIVE_EVENT_TYPES = tuple(name for name in EVENT_TYPES if not name.startswith("fault_")) + (
    "abort_failed", "return_failed", "hover_completed", "hover_failed", "hover_inspect_completed",
    "hover_inspect_failed", "collision_detected", "recovery",
)
NATIVE_FILES = ("episode.json", "truth_state.csv", "observations.csv", "commands.csv", "events.csv",
                "controller_inputs.jsonl")
CONTROL_MODES = {"automatic", "manual", "recovery"}
# Frame width of every served BC feature schema. bc_model.FRAME_LAYOUTS owns the layouts; this bundled tool
# runs without Torch or the repository, so it keeps the sizes (tests/interface/group2 checks they agree).
BC_FRAME_SIZES = {"jwst-bc-state-error-v2": 53, "jwst-bc-state-error-v3": 61}


def validate_native_package(package_dir):
    """Return a complete diagnostic report, including malformed/missing files, without modifying the package."""
    report = Report()
    root = Path(package_dir).resolve()
    try:
        manifest = _json_object(root / "manifest.json")
        schema = manifest.get("package_schema")
        report.add("native.schema", schema in NATIVE_PACKAGE_SCHEMAS, "actual-flight package; v1 legacy or v2")
        if schema == NATIVE_SCHEMA:
            report.add("native.sensor_latency_modelled", manifest.get("sensor_latency_modelled") is False,
                       "receipt and acquisition share the synchronous simulation clock")
        report.add("native.finalized", manifest.get("finalized") is True, "a running file set is not a final handoff")
        report.add("native.no_synthetic_fault", manifest.get("synthetic_fault_injected") is False,
                   "observed flight only")
        hashes = manifest["file_sha256"]
        episodes = manifest["episodes"]
        if not isinstance(hashes, dict) or not isinstance(episodes, list):
            raise ValueError("file_sha256 must be an object and episodes a list")
        required = {"contract.json", "tools/u2_validation.py", "tools/u2_native_validation.py"}
        directories = set()
        for index, item in enumerate(episodes):
            if not isinstance(item, dict):
                raise ValueError("episode entry must be an object")
            name = item["directory"]
            directory = _safe_path(root, name)
            if directory.parent != root or name in directories:
                raise ValueError("episode directories must be unique direct children")
            directories.add(name)
            required.update(f"{name}/{filename}" for filename in NATIVE_FILES)
            for filename in NATIVE_FILES:
                _safe_path(root, f"{name}/{filename}")
            if item.get("teacher_labels") is not None:
                if item["teacher_labels"] != "teacher_labels.jsonl":
                    raise ValueError("Unknown native teacher label file")
                required.add(f"{name}/teacher_labels.jsonl")
                _safe_path(root, f"{name}/teacher_labels.jsonl")
            _validate_episode(directory, report, prefix=f"native.episode[{index}]", manifest=manifest, summary=item)
        artifacts = manifest.get("flight_records", [])
        if not isinstance(artifacts, list):
            raise ValueError("flight_records must be a list")
        for item in artifacts:
            path = _safe_path(root, item["path"])
            if path.parent != root / "flight_records" or item["path"] in required:
                raise ValueError("Original record copies must be unique children of flight_records")
            required.add(item["path"])
            report.add(f"native.original.{path.name}", item["sha256"] == hashes.get(item["path"])
                       and item["bytes"] == path.stat().st_size, "original flight record copy")
        if manifest.get("photos_index") is not None:
            if manifest["photos_index"] != "photos_index.json":
                raise ValueError("Unknown native photo index")
            required.add("photos_index.json")
            photos = _json_object(_safe_path(root, "photos_index.json"))
            report.add("native.external_photo_index", photos.get("images_embedded") is False
                       and photos.get("requires_external_files") is True
                       and isinstance(photos.get("captures"), list) and isinstance(photos.get("roots"), list),
                       "references only; package does not contain images")
            report.skip("native.external_photo_availability",
                        "existence is an export-time snapshot; files are external")
        report.add("native.hash_inventory", set(hashes) == required, "all contract, receiver tools and episode streams")
        for relative, expected in hashes.items():
            try:
                path = _safe_path(root, relative)
                actual = sha256_file(path)
                report.add(f"native.hash.{relative}", actual == expected, "SHA-256")
            except (OSError, ValueError, TypeError) as exc:
                report.add(f"native.hash.{relative}", False, str(exc))
        contract = _json_object(_safe_path(root, "contract.json"))
        report.add("native.contract.schema", contract.get("package_schema") == schema, "matches package schema")
        if schema == NATIVE_SCHEMA:
            report.add("native.contract.sensor_latency_modelled", contract.get("sensor_latency_modelled") is False,
                       "no simulated sensor delay")
        expected_columns = {"truth_state.csv": list(TRUTH_COLUMNS), "observations.csv": list(NATIVE_OBS_COLUMNS),
                            "commands.csv": list(NATIVE_COMMAND_COLUMNS), "events.csv": list(EVENT_COLUMNS)}
        report.add("native.contract.columns", contract.get("files") == expected_columns, "exact native column contract")
        report.skip("native.group2_acceptance", "local format validation is not a Group 2 receiving-test receipt")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        report.add("native.package_readable", False, f"{type(exc).__name__}: {exc}")
    return report


def _validate_episode(directory, report, *, prefix, manifest, summary):
    """Check cross-stream identity, state/action alignment, genuine timing labels and complete lifecycle."""
    try:
        episode = _json_object(directory / "episode.json")
        dt = float(episode["dt_s"])
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("invalid dt_s")
        steps = episode["steps"]
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        checks = {
            "schema": episode.get("package_schema") == manifest.get("package_schema"),
            "identity": episode.get("run_id") == manifest.get("run_id") and all(
                episode.get(key) == summary.get(key) for key in ("episode_id", "seed", "steps", "status", "completed")),
            "frame": (episode.get("coordinate_frame"), episode.get("units"), episode.get("quaternion_order"))
                     == ("target", "m-rad-s", "xyzw"),
            "observation_version": episode.get("observation_version") == "jwst-inspection-state-v1",
            "no_synthetic_fault": episode.get("synthetic_fault_injected") is False,
            "ended": episode.get("status") in ("completed", "stopped"),
        }
        if manifest.get("package_schema") == NATIVE_SCHEMA:
            checks["sensor_latency_modelled"] = episode.get("sensor_latency_modelled") is False
        for name, ok in checks.items():
            report.add(f"{prefix}.{name}", ok, "")
        tables = {}
        for filename, columns in (("truth_state.csv", TRUTH_COLUMNS), ("observations.csv", NATIVE_OBS_COLUMNS),
                                  ("commands.csv", NATIVE_COMMAND_COLUMNS), ("events.csv", EVENT_COLUMNS)):
            header, rows = read_csv(directory / filename)
            report.add(f"{prefix}.{filename}.columns", header == list(columns), "exact columns")
            if header != list(columns):
                return
            tables[filename] = rows
        truth, observations, commands, events = (tables[name] for name in (
            "truth_state.csv", "observations.csv", "commands.csv", "events.csv"))
        context_lines = (directory / "controller_inputs.jsonl").read_text(encoding="utf-8").splitlines()
        contexts = [json.loads(line) for line in context_lines]
        streams = [truth, observations, commands, events, contexts]
        identity = all(int(row["episode_id"]) == episode["episode_id"] and int(row["seed"]) == episode["seed"]
                       for rows in streams for row in rows)
        report.add(f"{prefix}.cross_file_identity", identity, "episode and seed in every stream")
        contiguous = ([int(row["step"]) for row in truth] == list(range(steps + 1))
                      and all([int(row["step"]) for row in rows] == list(range(steps))
                              for rows in (observations, commands, contexts)))
        report.add(f"{prefix}.complete_transitions", contiguous, "s0..sN and action/input 0..N-1")
        if not contiguous:
            return
        truth_ok = all(_finite_fields(row, TRUTH_KINEMATIC_COLUMNS) and row["label_stream"] == "restricted"
                       and _close(row["t_sim_s"], int(row["step"]) * dt)
                       and _close(sum(float(row[key]) ** 2 for key in TRUTH_KINEMATIC_COLUMNS[3:7]), 1, tolerance=2e-4)
                       for row in truth)
        report.add(f"{prefix}.truth_state", truth_ok, "finite kinematics, unit XYZW quaternion and exact sim time")
        legacy_timing = manifest.get("package_schema") == LEGACY_NATIVE_SCHEMA
        observation_ok = all(
            _finite_fields(row, OBS_FIELD_NAMES) and row["obs_valid"] == "1"
            and row["obs_source"] == "truth_state_observation"
            and row["observation_version"] == "jwst-inspection-state-v1"
            and (row["receipt_time_s"] == "" if legacy_timing else _close(row["receipt_time_s"], k * dt))
            and row["timing_source"] == "synchronous_simulation"
            and _close(row["acquisition_time_s"], k * dt) and _close(row["available_at_sim_time_s"], k * dt)
            and int(row["controller_input_step"]) == k and _close(row["stale_age_s"], 0)
            and row["control_mode"] in CONTROL_MODES
            and row["policy_observation_consumed"] == str(int(row["control_mode"] != "manual"))
            and 0 <= float(row["obs_coverage_fraction"]) <= 1
            and float(row["obs_abort_requested"]) in (0, 1)
            for k, row in enumerate(observations))
        report.add(f"{prefix}.actual_observations", observation_ok,
                   "actual inputs; legacy v1 blank receipt" if legacy_timing else
                   "actual inputs; finite receipt = acquisition = sim boundary; no sensor latency model")
        mission = episode["resolved_config"]["mission"]
        physical = bool(mission.get("thruster_model"))
        latency = int(mission.get("latency_steps", 0))
        expected_model = "physical_mean_world_wrench" if physical else "simple_delayed_world_wrench"
        command_ok = all(
            _finite_fields(row, (*COMMANDED_COLUMNS, *APPLIED_COLUMNS, *WRENCH_COLUMNS))
            and all(abs(float(row[key])) <= 1 + 1e-6 for key in (*COMMANDED_COLUMNS, *APPLIED_COLUMNS))
            and _close(row["command_time_s"], k * dt) and _close(row["applies_from_s"], k * dt)
            and _close(row["applies_until_s"], (k + 1) * dt) and int(row["next_state_step"]) == k + 1
            and int(row["controller_input_step"]) == k and row["control_mode"] == observations[k]["control_mode"]
            and row["manual_assisted"] in ("0", "1")
            and (row["control_mode"] != "manual" or row["manual_assisted"] == "1")
            and row["actuation_model"] == expected_model and int(row["actuation_latency_steps"]) == latency
            and row["applied_from_command_step"] == (str(k - latency) if not physical and k >= latency else "")
            for k, row in enumerate(commands))
        report.add(f"{prefix}.actual_commands", command_ok,
                   "recorded command/applied values; no synthetic delay equality")
        limits = [float(mission["max_thrust_n"])] * 3 + [float(mission["max_torque_nm"])] * 3
        wrench_ok = all(_close(row[name], float(row[action]) * limit, tolerance=1e-6)
                        for row in commands for name, action, limit in zip(WRENCH_COLUMNS, APPLIED_COLUMNS, limits))
        report.add(f"{prefix}.wrench_units", wrench_ok, "mean recorded normalized action times its physical unit limit")
        contexts_ok = all(
            _finite_tree(row["controller_context"]) and isinstance(row["controller_context"], dict)
            and _finite_vector(row["requested_action"], 6)
            and row["requested_action"] == json.loads(commands[k]["requested_action_json"])
            and _close(row["sim_time_s"], k * dt) and row["control_mode"] == commands[k]["control_mode"]
            and row["policy_observation_consumed"] is (row["control_mode"] != "manual")
            and (row["actual_pre_state"] is None or _finite_fields(row["actual_pre_state"], TRUTH_KINEMATIC_COLUMNS))
            and _valid_bc_context(
                row["controller_context"].get("bc_inference"),
                required=manifest.get("source_metadata", {}).get("controller") == "bc"
                         and row["control_mode"] == "automatic",
            )
            for k, row in enumerate(contexts))
        report.add(f"{prefix}.controller_context", contexts_ok, "finite copied extra inputs and requested action")
        event_ok = bool(events) and [int(row["event_id"]) for row in events] == list(range(1, len(events) + 1))
        event_ok = event_ok and [int(row["step"]) for row in events] == sorted(int(row["step"]) for row in events)
        event_ok = event_ok and all(row["event_type"] in NATIVE_EVENT_TYPES and 0 <= int(row["step"]) <= steps
                                   and _close(row["event_time_s"], int(row["step"]) * dt) for row in events)
        event_ok = event_ok and [(row["event_type"], int(row["step"])) for row in events
                                if row["event_type"] in ("episode_start", "episode_end")] == [
                                    ("episode_start", 0), ("episode_end", steps)]
        expected_changes = [(k, f"{truth[k - 1]['phase']}->{truth[k]['phase']}") for k in range(1, len(truth))
                            if truth[k - 1]["phase"] != truth[k]["phase"]]
        actual_changes = [(int(row["step"]), row["detail"]) for row in events if row["event_type"] == "phase_change"]
        report.add(f"{prefix}.events", event_ok and expected_changes == actual_changes,
                   "bounded simulation events, exact start/end and phase changes")
        incomplete = episode.get("incomplete_actions", [])
        report.add(f"{prefix}.incomplete_actions", isinstance(incomplete, list)
                   and (not incomplete or episode.get("completed") is False) and all(
            item.get("step") == steps and bool(item.get("reason")) for item in incomplete),
                   "an unfinished attempt is metadata, never a fabricated transition")
        label_file = episode.get("teacher_labels")
        labels = []
        if label_file is not None:
            if label_file != "teacher_labels.jsonl" or label_file != summary.get("teacher_labels"):
                raise ValueError("Teacher label stream identity differs from the manifest")
            labels = [json.loads(line) for line in (directory / label_file).read_text(encoding="utf-8").splitlines()]
        label_steps = [item["step"] for item in labels]
        labels_ok = label_steps == sorted(set(label_steps)) and all(
            isinstance(item["step"], int) and 0 <= item["step"] < steps
            and item["episode_id"] == episode["episode_id"] and item["seed"] == episode["seed"]
            and _close(item["sim_time_s"], item["step"] * dt) and item["label_stream"] == "restricted"
            and item["action_source"] == "queried_scripted_teacher" and _finite_vector(item["teacher_action"], 6)
            and all(abs(value) <= 1.00001 for value in item["teacher_action"]) for item in labels)
        if manifest.get("source_metadata", {}).get("purpose") == "dagger_sampling":
            labels_ok = labels_ok and label_steps == list(range(steps))
        report.add(f"{prefix}.restricted_teacher_labels", labels_ok,
                   "only actual teacher queries, separate from permitted controller inputs and BC actions")
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        report.add(f"{prefix}.readable", False, f"{type(exc).__name__}: {exc}")


def consume_native(fixture_dir, *, window=10):
    """Validate all streams offline, then build windows from available observations without truth labels."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    folder = Path(fixture_dir).resolve()
    report = validate_native_package(folder.parent)
    if report.failed:
        raise ValueError(report.text())
    episode = _json_object(folder / "episode.json")
    manifest = _json_object(folder.parent / "manifest.json")
    if folder.name not in {item["directory"] for item in manifest["episodes"]}:
        raise ValueError("Fixture is not a declared package episode")
    _, observations = read_csv(folder / "observations.csv")
    dt = float(episode["dt_s"])
    # V1 left receipt blank for every valid observation; that historical blank is not a dropped packet.
    legacy_timing = episode["package_schema"] == LEGACY_NATIVE_SCHEMA
    availability_field = "available_at_sim_time_s" if legacy_timing else "receipt_time_s"
    largest_window = 0
    for k, row in enumerate(observations):
        past = [sample for sample in observations[max(0, k - window + 1):k + 1]
                if int(sample["step"]) <= k and float(sample[availability_field]) <= k * dt + 1e-9]
        largest_window = max(largest_window, len(past))
    return {"fixture_id": folder.name, "steps": len(observations), "valid_observations": len(observations),
            "window": window, "largest_window": largest_window, "future_timestamp_leaks": 0,
            "gaps_match_labels": True, "timing_source": "synchronous_simulation",
            "sensor_latency_measured": False, "sensor_latency_modelled": False, "synthetic_fault_injected": False,
            "package_schema": episode["package_schema"], "availability_field": availability_field,
            "truth_used_by_preflight_validator": True, "truth_used_for_input_windows": False,
            "events_usage": "offline_validation_only",
            "manual_rows": sum(row["control_mode"] == "manual" for row in observations)}


def _close(value, expected, *, tolerance=1e-8):
    try:
        numeric = float(value)
        return math.isfinite(numeric) and abs(numeric - expected) <= tolerance
    except (ValueError, TypeError):
        return False


def _finite_fields(row, fields):
    return all(math.isfinite(float(row[key])) for key in fields)


def _finite_vector(value, length):
    return isinstance(value, list) and len(value) == length and all(
        not isinstance(item, bool) and isinstance(item, (int, float)) and math.isfinite(item) for item in value)


def _finite_tree(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_tree(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite_tree(item) for item in value)
    return value is None or isinstance(value, (str, int, bool))


def _valid_bc_context(value, *, required=False):
    """Validate recorded BC input shape without re-deriving features or running model inference."""
    if value is None:
        return not required
    if not isinstance(value, dict):
        return False
    size, encoded = BC_FRAME_SIZES.get(value.get("feature_schema")), value.get("encoded_features")
    return (size is not None and value.get("frame_size") == size and isinstance(encoded, list) and len(encoded) == 1
            and _finite_vector(encoded[0], size))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    result = validate_native_package(args.package)
    print(result.text())
    raise SystemExit(1 if result.failed else 0)
