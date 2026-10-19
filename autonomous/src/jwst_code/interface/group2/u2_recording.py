"""Observe actual flight boundaries and publish a separate, continuous U2 handoff package.

This recorder never computes an observation, advances physics or changes a controller input. A transition is
committed only after its real post-step telemetry arrives. It records simulation-clock boundaries, not measured
sensor delivery times. The package remains provisional until the receiving team accepts its contract.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.environment.definitions import PHASE_NAMES
from interface.group2.component_gt import capture_file_fields
from interface.group2.delivery_export import portable_paths
from interface.group2.u2_native_validation import (
    NATIVE_SCHEMA, NATIVE_COMMAND_COLUMNS, NATIVE_OBS_COLUMNS, NATIVE_EVENT_TYPES,
)
from interface.group2.u2_validation import (
    APPLIED_COLUMNS, COMMANDED_COLUMNS, EVENT_COLUMNS, OBS_FIELD_NAMES, TRUTH_COLUMNS,
    TRUTH_KINEMATIC_COLUMNS, WRENCH_COLUMNS, sha256_file,
)


STATE_FIELDS = (("position_m", 3), ("quaternion_xyzw", 4), ("linear_velocity_mps", 3),
                ("angular_velocity_radps", 3))
EVENT_FLAGS = {
    "nbv_goal_reached_event": "nbv_goal_reached", "keepout_violation": "keepout_violation",
    "corridor_violation": "corridor_violation", "velocity_violation": "velocity_violation",
    "angular_velocity_violation": "angular_velocity_violation", "outside_range": "outside_range",
    "abort_trigger_event": "abort_trigger", "abort_completed_event": "abort_completed",
    "abort_failed_event": "abort_failed", "return_trigger_event": "return_trigger",
    "return_completed_event": "return_completed", "return_failed_event": "return_failed",
    "hover_completed_event": "hover_completed", "hover_failed_event": "hover_failed",
    "hover_inspect_completed_event": "hover_inspect_completed", "hover_inspect_failed_event": "hover_inspect_failed",
    "collision_detected": "collision_detected",
}


class U2FlightRecorder:
    """Record one run, with a new child directory for every episode, including interrupted episodes."""

    def __init__(self, root, *, run_id, mission, source_metadata=None):
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"U2 output already contains files: {self.root}")
        self.mission = portable_paths(_plain(asdict(mission) if is_dataclass(mission) else mission))
        self.dt_s = float(self.mission["dt_s"])
        if not math.isfinite(self.dt_s) or self.dt_s <= 0:
            raise ValueError("U2 requires a positive finite control step")
        self.run_id = str(run_id)
        self.source_metadata = portable_paths(_plain(source_metadata or {}))
        self.artifacts = []
        self.photos_index = None
        self.root.mkdir(parents=True, exist_ok=True)
        self.episodes = []
        self.current = None
        self.pending = None
        self.closed = False
        self._streams = {}
        self._writers = {}
        self._last_flush = time.monotonic()
        self._steps_since_flush = 0
        self._write_contract()
        self._write_manifest("running")

    def begin_episode(self, episode, seed, state, phase):
        """Save the actual reset state before the first action; never regenerate a seeded initial state."""
        if self.closed:
            raise RuntimeError("U2 recorder is closed")
        if self.current is not None:
            raise RuntimeError("Finish the current U2 episode before beginning another")
        values = _state_values(state)
        name = f"episode_{len(self.episodes) + 1:04d}"
        directory = self.root / name
        directory.mkdir()
        self.current = {
            "directory": name, "episode_id": int(episode), "seed": int(seed), "steps": 0,
            "phase": str(phase), "status": "running", "completed": False, "incomplete_actions": [],
            "manual_assisted": False,
            "teacher_labels": None,
        }
        for filename, columns in (("truth_state.csv", TRUTH_COLUMNS), ("observations.csv", NATIVE_OBS_COLUMNS),
                                  ("commands.csv", NATIVE_COMMAND_COLUMNS), ("events.csv", EVENT_COLUMNS)):
            stream = (directory / filename).open("x", encoding="utf-8", newline="")
            self._streams[filename] = stream
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise", lineterminator="\n")
            writer.writeheader()
            self._writers[filename] = writer
        self._streams["controller_inputs.jsonl"] = (directory / "controller_inputs.jsonl").open("x", encoding="utf-8")
        self._event_count = 0
        self._writers["truth_state.csv"].writerow(self._truth_row(0, values, phase))
        self._event(0, "episode_start", "actual reset state; simulation clock")
        self._episode_metadata()
        self._flush(force=True)

    def record_action(self, episode, seed, step, inputs, action, *, true_state=None, phase=None,
                      control_mode="automatic", teacher_action=None):
        """Copy the actual pre-step inputs; defer all writes until the corresponding real next state exists."""
        self._require_episode(episode, seed)
        if self.pending is not None:
            raise RuntimeError("Previous U2 action has no completed transition")
        if int(step) != self.current["steps"]:
            raise ValueError("U2 pre-action step must follow the previous completed state")
        if control_mode not in ("automatic", "manual", "recovery"):
            raise ValueError("Unknown U2 control mode")
        observed = _vector(inputs["observation"], 18)
        requested = _vector(action, 6)
        teacher = None if teacher_action is None else _vector(teacher_action, 6)
        if teacher is not None and any(abs(value) > 1.00001 for value in teacher):
            raise ValueError("U2 teacher labels must be normalized six-axis actions")
        if self.source_metadata.get("purpose") == "dagger_sampling" and teacher is None:
            raise ValueError("DAgger handoff requires the actual queried teacher label")
        context = portable_paths(_plain({key: value for key, value in inputs.items() if key != "observation"}))
        # Serialization now freezes nested tensors/arrays before the engine can change their storage.
        json.dumps(context, allow_nan=False)
        if phase is None and "flight_phase" in context:
            phase_value = context["flight_phase"]
            if isinstance(phase_value, list):
                phase_value = phase_value[0]
            phase = PHASE_NAMES[int(phase_value)]
        self.pending = {
            "step": int(step), "observation": observed, "requested_action": requested,
            "context": context, "control_mode": control_mode,
            "pre_state": _state_values(true_state) if true_state is not None else None,
            "phase": str(phase) if phase is not None else self.current["phase"],
            "teacher_action": teacher,
        }

    def after_step(self, step, action, row):
        """Append the actual post-state, action, input and events as one complete logical transition."""
        if self.current is None or self.pending is None:
            raise RuntimeError("U2 post-step has no matching pre-action input")
        pending = self.pending
        k = pending["step"]
        if int(step) != k + 1 or int(row["step"]) != k + 1:
            raise ValueError("U2 next state must be pre-action step + 1")
        self._require_episode(row["episode_id"], row["seed"])
        if "dt_s" in row and not math.isclose(float(row["dt_s"]), self.dt_s, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("U2 telemetry control step changed")
        if _vector(action, 6) != pending["requested_action"]:
            raise ValueError("U2 action differs between pre- and post-step callbacks")
        values = _vector([row[name] for name in TRUTH_KINEMATIC_COLUMNS], 13)
        commanded = _vector([row[name] for name in COMMANDED_COLUMNS], 6)
        applied = _vector([row[name] for name in APPLIED_COLUMNS], 6)
        phase = str(row["phase"])
        identity = {"episode_id": self.current["episode_id"], "seed": self.current["seed"]}
        mode = pending["control_mode"]
        observation = {
            **identity, "step": k, "acquisition_time_s": k * self.dt_s, "receipt_time_s": k * self.dt_s,
            "obs_valid": 1, "controller_input_step": k, "stale_age_s": 0,
            "obs_source": "truth_state_observation", "observation_version": "jwst-inspection-state-v1",
            "timing_source": "synchronous_simulation", "available_at_sim_time_s": k * self.dt_s,
            "control_mode": mode, "policy_observation_consumed": int(mode != "manual"),
            **dict(zip(OBS_FIELD_NAMES, pending["observation"], strict=True)),
        }
        physical = bool(self.mission.get("thruster_model"))
        latency = int(self.mission.get("latency_steps", 0))
        command = {
            **identity, "step": k, "command_time_s": k * self.dt_s, "controller_input_step": k,
            **dict(zip(COMMANDED_COLUMNS, commanded, strict=True)),
            **dict(zip(APPLIED_COLUMNS, applied, strict=True)),
            "applied_from_command_step": k - latency if not physical and k >= latency else "",
            "applies_from_s": k * self.dt_s, "applies_until_s": (k + 1) * self.dt_s,
            "next_state_step": k + 1, "actuation_latency_steps": latency,
            "control_mode": mode, "manual_assisted": int(bool(row.get("manual_assisted", False)) or mode == "manual"),
            "actuation_model": "physical_mean_world_wrench" if physical else "simple_delayed_world_wrench",
            "requested_action_json": json.dumps(pending["requested_action"], separators=(",", ":")),
        }
        limits = [float(self.mission["max_thrust_n"])] * 3 + [float(self.mission["max_torque_nm"])] * 3
        command.update(dict(zip(WRENCH_COLUMNS, (value * limit for value, limit in zip(applied, limits)), strict=True)))
        context = {
            **identity, "step": k, "sim_time_s": k * self.dt_s, "phase": pending["phase"],
            "control_mode": mode, "policy_observation_consumed": mode != "manual",
            "controller_context": pending["context"], "requested_action": pending["requested_action"],
            "actual_pre_state": dict(zip(TRUTH_KINEMATIC_COLUMNS, pending["pre_state"], strict=True))
            if pending["pre_state"] is not None else None,
        }
        self._writers["observations.csv"].writerow(observation)
        self._writers["commands.csv"].writerow(command)
        self._streams["controller_inputs.jsonl"].write(json.dumps(context, allow_nan=False) + "\n")
        if pending["teacher_action"] is not None:
            if self.current["teacher_labels"] is None:
                self.current["teacher_labels"] = "teacher_labels.jsonl"
                path = self.root / self.current["directory"] / "teacher_labels.jsonl"
                self._streams["teacher_labels.jsonl"] = path.open("x", encoding="utf-8")
            label = {**identity, "step": k, "sim_time_s": k * self.dt_s, "label_stream": "restricted",
                     "action_source": "queried_scripted_teacher", "teacher_action": pending["teacher_action"]}
            self._streams["teacher_labels.jsonl"].write(json.dumps(label, allow_nan=False) + "\n")
        self._writers["truth_state.csv"].writerow(self._truth_row(k + 1, values, phase))
        if phase != self.current["phase"]:
            self._event(k + 1, "phase_change", f"{self.current['phase']}->{phase}")
        for flag, name in EVENT_FLAGS.items():
            if row.get(flag):
                self._event(k + 1, name, "recorded telemetry flag")
        if row.get("recovery_event"):
            self._event(k + 1, "recovery", str(row["recovery_event"]))
        self.current.update(steps=k + 1, phase=phase, termination_reason=row.get("termination_reason", ""))
        self.current["manual_assisted"] |= bool(command["manual_assisted"])
        self.pending = None
        self._steps_since_flush += 1
        self._flush()

    def end_episode(self, completed):
        """Retain completed transitions on stop/failure; an attempted action without a next state is not a row."""
        if self.current is None:
            return
        self._discard_pending("episode ended before a post-step state was recorded")
        completed = bool(completed) and not self.current["incomplete_actions"]
        self.current.update(completed=completed, status="completed" if completed else "stopped")
        reason = self.current.get("termination_reason") or self.current["status"]
        self._event(self.current["steps"], "episode_end", reason)
        self._flush(force=True)
        for stream in self._streams.values():
            stream.close()
        self._episode_metadata()
        self.episodes.append(dict(self.current))
        self.current = None
        self._streams.clear()
        self._writers.clear()
        self._write_manifest("running")

    def close(self, status="completed", error=""):
        """Close remaining output and hash the final portable package; repeated close is harmless."""
        if self.closed:
            return
        if self.current is not None:
            if error:
                self.current["recording_error"] = str(error)
            self._discard_pending(str(error) or "run closed before a post-step state was recorded")
            self.end_episode(False)
        self._write_manifest(str(status), error=str(error), final=True)
        self.closed = True

    def attach_artifacts(self, source_dir, capture_roots=()):
        """Copy completed original records with JSON host paths reduced to basenames, and index external photos
        relative to their roots without moving records or embedding images."""
        if self.closed or self.artifacts or self.photos_index is not None:
            raise RuntimeError("Attach flight artifacts once, before closing the handoff")
        source = Path(source_dir).resolve(strict=True)
        destination = self.root / "flight_records"
        destination.mkdir()
        for path in sorted(source.iterdir()):
            if not path.is_file() or path.suffix.lower() not in (".csv", ".json", ".jsonl", ".sqlite", ".npz"):
                continue
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(source):
                raise ValueError("Flight artifact link escapes the source directory")
            target = destination / path.name
            portable = _portable_copy(resolved, target)
            self.artifacts.append({"path": target.relative_to(self.root).as_posix(), "source": path.name,
                                   "source_sha256": sha256_file(resolved), "sha256": sha256_file(target),
                                   "bytes": target.stat().st_size, "portable": portable})
        roots = capture_roots.items() if isinstance(capture_roots, dict) else (
            (Path(path).name, path) for path in capture_roots)
        index = {"schema": "group3-external-photo-index-v1", "images_embedded": False, "capture_available": False,
                 "requires_external_files": True, "roots": [], "captures": []}
        for kind, value in roots:
            if not value:
                continue
            root = Path(value).resolve()
            index["roots"].append({"kind": str(kind), "path": root.name, "exists": root.is_dir()})
            if not root.is_dir():
                continue
            paths = sorted(set(root.rglob("frame.json")) | set(root.rglob("metadata.json")))
            for path in paths:
                transient = {"live", "staging", "tmp", "mode_0", "incoming", "pending", "episode_pending",
                             "archive_pending"}
                if any(part.startswith(".") or part in transient for part in path.relative_to(root).parts[:-1]):
                    continue
                if not path.resolve().is_relative_to(root):
                    continue
                item = {"kind": str(kind), "metadata_path": path.relative_to(root).as_posix(), "exists": path.is_file()}
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(record, dict):
                        raise ValueError("Photo metadata must be an object")
                    item.update({key: record[key] for key in ("frame_id", "capture_id", "episode_id", "seed",
                                                             "control_step", "sim_time_s") if key in record})
                    item["metadata_sha256"] = sha256_file(path)
                    item["images"] = []
                    for field, filename in capture_file_fields(record).items():
                        reference = str(record.get(field, ""))
                        candidate = Path(reference) if reference else path.parent / filename
                        if not candidate.is_absolute():
                            candidate = path.parent / candidate
                        candidate = candidate.resolve()
                        # Retained archives may carry former capture paths; their paired local file is authoritative.
                        if not candidate.is_relative_to(root) or not candidate.is_file():
                            candidate = path.parent / filename
                        exists = candidate.is_file() and candidate.resolve().is_relative_to(root)
                        item["images"].append({"renderer": field, "path": candidate.relative_to(root).as_posix(),
                                               "recorded_reference": portable_paths(reference), "exists": exists,
                                               "bytes": candidate.stat().st_size if exists else None,
                                               "sha256": sha256_file(candidate) if exists else None})
                except (OSError, ValueError, TypeError) as exc:
                    item["index_error"] = f"{type(exc).__name__}: {exc}"
                index["captures"].append(item)
        index["capture_available"] = any(all(image["exists"] for image in item.get("images", []))
                                         and len(item.get("images", [])) >= 2 for item in index["captures"])
        atomic_json(self.root / "photos_index.json", index, nonfinite="error")
        self.photos_index = "photos_index.json"

    def _require_episode(self, episode, seed):
        """Reject accidental cross-episode joins before writing any rows."""
        if self.current is None or (int(episode), int(seed)) != (self.current["episode_id"], self.current["seed"]):
            raise ValueError("U2 callback does not match the active episode/seed")

    def _truth_row(self, step, values, phase):
        return {"episode_id": self.current["episode_id"], "seed": self.current["seed"], "step": step,
                "t_sim_s": step * self.dt_s, "label_stream": "restricted", "phase": str(phase),
                **dict(zip(TRUTH_KINEMATIC_COLUMNS, values, strict=True))}

    def _event(self, step, event_type, detail):
        if event_type not in NATIVE_EVENT_TYPES:
            raise ValueError("Unknown U2 native event")
        self._event_count += 1
        self._writers["events.csv"].writerow({
            "episode_id": self.current["episode_id"], "seed": self.current["seed"], "event_id": self._event_count,
            "step": step, "event_time_s": step * self.dt_s, "event_type": event_type, "detail": detail,
        })

    def _discard_pending(self, reason):
        if self.pending is not None:
            self.current["incomplete_actions"].append({"step": self.pending["step"], "reason": reason})
            self.pending = None

    def _flush(self, *, force=False):
        now = time.monotonic()
        if force or self._steps_since_flush >= 10 or now - self._last_flush >= 1:
            for stream in self._streams.values():
                stream.flush()
            self._last_flush, self._steps_since_flush = now, 0

    def _episode_metadata(self):
        atomic_json(self.root / self.current["directory"] / "episode.json", {
            **self.current, "run_id": self.run_id, "package_schema": NATIVE_SCHEMA, "dt_s": self.dt_s,
            "coordinate_frame": "target", "units": "m-rad-s", "quaternion_order": "xyzw",
            "observation_version": "jwst-inspection-state-v1", "resolved_config": {"mission": self.mission},
            "observation_timing": "receipt_time_s = acquisition_time_s = synchronous simulation boundary",
            "sensor_latency_modelled": False,
            "fixture_kind": "actual_flight_recording", "synthetic_fault_injected": False,
        }, nonfinite="error")

    def _write_contract(self):
        atomic_json(self.root / "contract.json", {
            "package_schema": NATIVE_SCHEMA, "status": "provisional; not a Group 2 acceptance receipt",
            "files": {"truth_state.csv": list(TRUTH_COLUMNS), "observations.csv": list(NATIVE_OBS_COLUMNS),
                      "commands.csv": list(NATIVE_COMMAND_COLUMNS), "events.csv": list(EVENT_COLUMNS)},
            "timing": "truth s0..sN; actual pre-step observations/actions 0..N-1; events use evaluated state index",
            "receipt_time_s": "valid: equals acquisition_time_s at the synchronous simulation boundary; not wall time",
            "sensor_latency_modelled": False,
            "available_at_sim_time_s": "the synchronous simulation boundary where this actual input was available",
            "actuation": "recorded mean applied world wrench; physical actuation need not equal delayed command",
            "wrench_scope": "actuator force/torque only; external dynamics remain separate original records",
            "controller_inputs.jsonl": "actual extra controller context; manual rows are not teacher demonstrations",
            "state_source": "truth; no perception model or temporal fault injection",
        })
        tools_dir = self.root / "tools"
        tools_dir.mkdir()
        for name in ("u2_validation.py", "u2_native_validation.py"):
            shutil.copyfile(Path(__file__).with_name(name), tools_dir / name)

    def _write_manifest(self, status, *, error="", final=False):
        hashes = {}
        if final:
            hashes = {path.relative_to(self.root).as_posix(): sha256_file(path)
                      for path in sorted(self.root.rglob("*"))
                      if path.is_file() and path != self.root / "manifest.json"}
        atomic_json(self.root / "manifest.json", {
            "package_schema": NATIVE_SCHEMA, "run_id": self.run_id, "status": status, "error": error,
            "finalized": final, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_metadata": self.source_metadata, "episodes": self.episodes,
            "flight_records": self.artifacts, "photos_index": self.photos_index,
            "file_sha256": hashes, "state_source": "truth", "synthetic_fault_injected": False,
            "sensor_latency_modelled": False,
            "acceptance": "provisional native recording; Group 2 receiving test not performed",
        }, nonfinite="error")


def _plain(value):
    """Copy serializable values without keeping aliases into Torch or NumPy controller storage."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _portable_copy(source, target):
    """Copy one record; JSON/JSONL host paths become basenames. Return whether the copy differs from the original.

    A record that does not parse is copied byte for byte (the shipped validator then names it), so a stray file
    never turns a complete handoff into a failed one.
    """
    suffix = source.suffix.lower()
    if suffix in (".json", ".jsonl"):
        try:
            text = source.read_text(encoding="utf-8")
            values = [json.loads(text)] if suffix == ".json" else [
                json.loads(line) for line in text.split("\n") if line.strip()]
        except ValueError:
            values = portable = None
        else:
            portable = portable_paths(values)
        if values is not None and portable != values:
            body = json.dumps(portable[0], indent=2) if suffix == ".json" else "\n".join(map(json.dumps, portable))
            target.write_text(body + "\n", encoding="utf-8")
            return True
    shutil.copyfile(source, target)
    return False


def _vector(value, length):
    """Read one environment's finite vector; a multi-environment batch requires separate episode records."""
    values = _plain(value)
    if isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"U2 expected a {length}-value vector for one environment")
    values = [float(item) for item in values]
    if not all(math.isfinite(item) for item in values):
        raise ValueError("U2 vectors must contain finite values")
    return values


def _state_values(state):
    """Copy the supplied actual state; never derive it from normalized policy observations."""
    values = []
    for name, length in STATE_FIELDS:
        values.extend(_vector(state[name] if isinstance(state, dict) else getattr(state, name), length))
    return values
