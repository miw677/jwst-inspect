"""Episode statistics, incremental accumulation, multi-episode gates and action differences.

Read in order: telemetry readers, complete-episode analysis, online accumulation, gate aggregation, then
comparison of supplied actions. Task rules produce per-step measurements and flags; this module summarizes them.
The recorder owns output/database writes and supplies online pointing quantiles. The offline CSV reader reuses
the same accumulator without writing files. No function runs a policy or simulator.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
import csv
from itertools import groupby
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from autonomous.environment.task_rules import episode_success
from autonomous.environment.segment_nbv_planner import SEGMENT_TELEMETRY_DEFAULTS, REGION_SAMPLE_COLUMNS, SEGMENT_REGIONS


# ========================================================================================================
# TELEMETRY VALUE READERS
# ========================================================================================================
def _read_scalar(record: dict[str, Any], key: str, default: float = 0.0) -> float:
    """Read a float from a scalar or one-element container, using the supplied default for a missing field."""
    value = record.get(key, default)
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        value = value.lower() == "true"
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.size != 1:
            raise ValueError(f"{key} must be scalar, got shape {array.shape}")
        value = array.reshape(-1)[0]
    return float(value)


def _read_flag(record: dict[str, Any], key: str) -> bool:
    """Read a telemetry flag; missing/empty optional CSV fields from older producers default to false."""
    value = record.get(key)
    if value is None or isinstance(value, str) and not value.strip():
        return False
    return bool(_read_scalar(record, key, 0.0))


def _read_position(record: dict[str, Any]) -> np.ndarray:
    """Read position_m with shape (3,), or fall back to the three flattened position fields in metres."""
    if "position_m" in record:
        value = record["position_m"]
        array = np.asarray(value, dtype=np.float64)
        if array.shape == (3,):
            return array
    return np.asarray(
        (
            _read_scalar(record, "position_x_m"), _read_scalar(record, "position_y_m"),
            _read_scalar(record, "position_z_m"),
        ),
        dtype=np.float64,
    )


# Phases whose steps count toward standoff and camera quality; retreat and return are excluded.
NOMINAL_INSPECTION_PHASES = frozenset({"hold", "inspect", "hover", "complete"})


def is_nominal_inspection_step(row: dict[str, Any]) -> bool:
    """Return whether a step belongs to the nominal standoff band used by every standoff statistic."""
    return row.get("phase") in NOMINAL_INSPECTION_PHASES and not _read_flag(row, "abort_requested")


# ========================================================================================================
# COMPLETE-EPISODE METRICS
# ========================================================================================================
def compute_episode_metrics(
    records: Sequence[dict[str, Any]], *, standoff_target_m=None, coverage_target=None, inspection_tasks=(),
) -> dict[str, Any]:
    """Rebuild a summary with the same accumulator used during flight; current CSV rows need no config file.

    Explicit target arguments support older records that lack measured standoff error or a recorded coverage
    threshold. Camera P95 uses only finite samples in the documented nominal inspection window.
    """
    if not records:
        raise ValueError("records cannot be empty")
    accumulator = OnlineEpisodeMetrics(standoff_target_m=standoff_target_m, coverage_target=coverage_target)
    pointing = []
    for row in records:
        sample = accumulator.append(row)
        if sample is not None:
            pointing.append(sample)
    accumulator.record_inspection_tasks(inspection_tasks)
    p95 = float(np.percentile(pointing, 95)) if pointing else math.nan
    return accumulator.summary(pointing_p95=p95)


def recompute_episode_metrics(telemetry_path) -> list[dict[str, Any]]:
    """Replay measured steps and any identity-matched task sidecar, including commands between two rows."""
    path = Path(telemetry_path)
    histories = load_inspection_history(path.parent)
    with open(telemetry_path, newline="", encoding="utf-8") as stream:
        episodes = groupby(csv.DictReader(stream), key=lambda row: int(row["episode_id"]))
        return [compute_episode_metrics(list(rows), inspection_tasks=histories.get(episode, ()))
                for episode, rows in episodes]


def load_inspection_history(metrics_dir, *, run_id=None) -> dict[int, list[dict[str, Any]]]:
    """Read an optional task sidecar and verify its identity before sharing it with evaluation or publishing."""
    directory = Path(metrics_dir)
    history_path = directory / "inspection_tasks.json"
    histories = {}
    if history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if history.get("schema") not in {"jwst-inspection-tasks-v1", "jwst-inspection-tasks-v2"}:
            raise ValueError("Unsupported inspection task history schema")
        manifest_path = directory / "manifest.json"
        expected_run = run_id
        if expected_run is None and manifest_path.is_file():
            expected_run = json.loads(manifest_path.read_text(encoding="utf-8")).get("run_id")
        if history["schema"] == "jwst-inspection-tasks-v2":
            if not history.get("run_id") or not expected_run:
                raise ValueError("Inspection task history v2 requires its run_id and telemetry manifest")
            if history["run_id"] != expected_run:
                raise ValueError("Inspection task history run_id differs from the telemetry manifest")
        elif history.get("run_id") and expected_run:
            if history["run_id"] != expected_run:
                raise ValueError("Inspection task history run_id differs from the telemetry manifest")
        for task in history["tasks"]:
            histories.setdefault(int(task["episode_id"]), []).append(task)
    return histories


# ========================================================================================================
# INCREMENTAL EPISODE METRICS
# ========================================================================================================
class OnlineEpisodeMetrics:
    """Accumulate ordered steps once; return summary snapshots without file I/O or simulator dependencies.

    The recorder retains eligible pointing samples for exact P95. Offline replay uses the same append/summary
    functions. Safety counts measure violating control steps; abort response time is the slowest completed retreat.
    """

    def __init__(self, *, standoff_target_m=None, coverage_target=None):
        """Initialize episode totals and the small amount of state needed between consecutive steps."""
        self.standoff_target_m = standoff_target_m
        self.coverage_target = coverage_target
        self.count = self.error_count = self.camera_count = self.aligned_count = 0
        self.error_sum = self.error_max = 0.0
        self.previous_position = None
        self.previous_phase = None
        self.abort_time = None
        self.active_abort_id = 0
        self.completed_abort_id = 0
        self.recovery_ids = set()
        self.completed_recovery_ids = set()
        self.failed_recovery_ids = set()
        self.previous_contact = False
        self.latest_status = "running"
        self.inspection_tasks = {}
        self.inspection_histories = {}
        self.inspection_mode_steps = {"total_nbv": 0, "segment_total_nbv": 0}
        self.task_hover = {}
        self.visit_evidence = {}
        self.task_evidence = {}
        self.total_progress = None
        self.values = dict(
            episode_id=0, seed=0, duration_s=0.0, termination_reason="running", task_success=False,
            inspection_target="whole",
            manual_assisted=False, manual_steps=0, automatic_steps=0,
            recovery_count=0, recovery_steps=0, recovery_completed_count=0, recovery_failed_count=0,
            recovery_state="idle", recovery_failure="", collision_count=0, collision_steps=0,
            collision_monitor_available=False, safety_failed=False,
            final_coverage=0.0, time_to_coverage_target_s=math.nan, nbv_goals_reached=0,
            min_range_m=math.inf, max_speed_mps=0.0, max_angular_speed_radps=0.0, path_length_m=0.0,
            translation_effort_ns=0.0, attitude_effort_nms=0.0,
            abort_injected=False, abort_success=False, abort_response_time_s=math.nan,
            hover_count=0, hover_steps=0,
            hover_completed_count=0, hover_failed_count=0,
            hover_inspect_completed_count=0, hover_inspect_failed_count=0,
            abort_failed_count=0, return_failed_count=0, maneuver_reward=0.0,
            abort_count=0, abort_steps=0, abort_completed_count=0, return_to_inspect_count=0,
            episode_return=0.0, completed_cycles=0, unique_coverage_fraction=0.0,
            mirror_coverage_fraction=None, sunshield_coverage_fraction=None,
        )
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            self.values[name + "_violation_count"] = 0
        self.values["outside_range_count"] = 0
        self.values.update(SEGMENT_TELEMETRY_DEFAULTS, inspection_task_count=0, completed_task_count=0,
                           region_visit_count=0, completed_region_visit_count=0)

    def append(self, row):
        """Consume one post-action step and return its eligible camera error, or None."""
        metrics = self.values
        self.count += 1
        if self.count == 1:
            metrics.update(episode_id=int(_read_scalar(row, "episode_id")), seed=int(_read_scalar(row, "seed")))
            metrics["inspection_target"] = row.get("inspection_target") or "whole"
        if (row.get("inspection_target") or "whole") != metrics["inspection_target"]:
            raise ValueError("Inspection target cannot change inside an episode")
        regional = metrics["inspection_target"] != "whole"
        metrics["manual_assisted"] |= _read_flag(row, "manual_assisted") or row.get("control_mode") == "manual"
        metrics["manual_steps"] += int(row.get("control_mode") == "manual")
        metrics["automatic_steps"] = self.count - metrics["manual_steps"]
        self._record_recovery(row)
        detected = _read_flag(row, "collision_detected")
        metrics["collision_monitor_available"] |= _read_flag(row, "collision_monitor_available")
        metrics["collision_steps"] += int(detected)
        metrics["collision_count"] += int(detected and not self.previous_contact)
        self.previous_contact = detected
        metrics["duration_s"] += _read_scalar(row, "dt_s")
        self.set_outcome(row.get("episode_status", "running"), row.get("termination_reason"))

        # Count recorded phase rows; each contiguous hover segment starts one hover. Outer orbit and return
        # are separate phases, so neither contributes to outward-retreat steps. Pause produces no new row.
        phase = row.get("phase")
        mode = row.get("inspection_mode")
        if mode not in self.inspection_mode_steps:
            mode = "total_nbv"  # Pre-mode rows and legacy numeric placeholders retain the original planner.
        if phase in {"inspect", "hover"} and mode in self.inspection_mode_steps:
            self.inspection_mode_steps[mode] += 1
        task_id = int(_read_scalar(row, "inspection_task_id")) if row.get("inspection_task_id") else 0
        if task_id and row.get("inspection_task_semantics") == "fresh_region_visit_v1":
            selected = str(row.get("selected_regions", "")).split("|")
            target = _read_scalar(row, "segment_coverage_target")
            request = self.task_evidence.setdefault(task_id, {
                "selected_regions": selected, "coverage_target": target, "consistent": True,
            })
            request["consistent"] &= selected == request["selected_regions"] and target == request["coverage_target"]
        if task_id and mode == "segment_total_nbv" and row.get("inspection_task_status") == "completed":
            hover = self.task_hover.setdefault(task_id, {"observed": False, "settled": False, "failed": False})
            hover["observed"] |= phase == "hover"
            hover["settled"] |= phase == "hover" and _read_flag(row, "hover_completed_event")
            hover["failed"] |= _read_flag(row, "hover_failed_event")
        visit_id = int(_read_scalar(row, "region_visit_id")) if row.get("region_visit_id") else 0
        if task_id and visit_id and row.get("region_visit_coverage") not in (None, ""):
            fraction = _read_scalar(row, "region_visit_coverage")
            observed = int(_read_scalar(row, "region_visit_observed_count")) if row.get("region_visit_observed_count") else 0
            samples = int(_read_scalar(row, "region_visit_sample_count")) if row.get("region_visit_sample_count") else 0
            total_samples = int(_read_scalar(row, "total_sample_count")) if row.get("total_sample_count") else 0
            expected_samples = total_samples // len(SEGMENT_REGIONS) if total_samples > 0 else 512
            region = row.get("active_region")
            visit_target = _read_scalar(row, "segment_coverage_target")
            visit = self.visit_evidence.setdefault(f"{task_id}:{visit_id}", {
                "start_coverage": fraction, "last_coverage": fraction, "monotonic": True,
                "region": region, "sample_count": samples, "coverage_target": visit_target,
                "measurement_consistent": True,
            })
            visit["monotonic"] &= fraction + 1e-12 >= visit["last_coverage"]
            visit["last_coverage"] = fraction
            visit["observed_count"] = observed
            visit["measurement_consistent"] &= (
                region == visit["region"] and samples == visit["sample_count"] == expected_samples
                and visit_target == visit["coverage_target"]
                and samples > 0 and 0 <= observed <= samples and abs(fraction - observed / samples) <= 1e-12)
        if phase == "hover":
            metrics["hover_count"] += int(self.previous_phase != "hover")
            metrics["hover_steps"] += 1
        elif phase == "abort":
            metrics["abort_steps"] += 1
        self.previous_phase = phase

        # Coverage and events are step facts. Cumulative values are computed here, never copied from UI caches.
        metrics["final_coverage"] = _read_scalar(row, "coverage_fraction")
        metrics["unique_coverage_fraction"] = _read_scalar(row, "unique_coverage_fraction", metrics["final_coverage"])
        for name in ("mirror_coverage_fraction", "sunshield_coverage_fraction"):
            value = math.nan if row.get(name) in (None, "") else _read_scalar(row, name)
            if math.isfinite(value):
                metrics[name] = value
        metrics["completed_cycles"] += int(_read_flag(row, "cycle_completed"))
        metrics["episode_return"] += _read_scalar(row, "reward")
        metrics["maneuver_reward"] += _read_scalar(row, "maneuver_reward")
        # Abort completion and its response time retain the identity-based accumulator below.
        for prefix, outcomes in (("hover", ("completed", "failed")), ("hover_inspect", ("completed", "failed")),
                                 ("abort", ("failed",)), ("return", ("failed",))):
            for outcome in outcomes:
                metrics[f"{prefix}_{outcome}_count"] += int(_read_flag(row, f"{prefix}_{outcome}_event"))
        threshold = (math.nan if regional else _read_scalar(
            row, "coverage_target", self.coverage_target if self.coverage_target is not None else .95))
        fresh_regions = row.get("inspection_task_semantics") == "fresh_region_visit_v1"
        if (not regional and (row.get("inspection_mode") != "segment_total_nbv" or fresh_regions)
                and metrics["unique_coverage_fraction"] > threshold
                and not math.isfinite(metrics["time_to_coverage_target_s"])):
            metrics["time_to_coverage_target_s"] = metrics["duration_s"]

        # Physical extrema and path length use the recorded state, including all maneuver phases.
        distance = _read_scalar(row, "range_m")
        metrics["min_range_m"] = min(metrics["min_range_m"], distance)
        metrics["max_speed_mps"] = max(metrics["max_speed_mps"], _read_scalar(row, "speed_mps"))
        metrics["max_angular_speed_radps"] = max(
            metrics["max_angular_speed_radps"], _read_scalar(row, "angular_speed_radps"),
        )
        position = _read_position(row)
        if self.previous_position is not None:
            metrics["path_length_m"] += float(np.linalg.norm(position - self.previous_position))
        self.previous_position = position

        # Include manual hover in inspection quality; retreat/return remain outside the nominal distance band.
        nominal = is_nominal_inspection_step(row)
        pointing = _read_scalar(row, "camera_pointing_error_deg", math.nan)
        if nominal:
            if "standoff_error_m" in row:
                error = _read_scalar(row, "standoff_error_m")
            elif self.standoff_target_m is not None:
                error = abs(distance - self.standoff_target_m)
            else:
                raise ValueError("Telemetry needs standoff_error_m for independent evaluation")
            self.error_sum += error
            self.error_max = max(self.error_max, error)
            self.error_count += 1
            if math.isfinite(pointing):
                self.camera_count += 1
                self.aligned_count += int(_read_flag(row, "camera_aligned"))

        for name in ("translation_effort_ns", "attitude_effort_nms"):
            value = _read_scalar(row, name, math.nan)
            if math.isfinite(value):
                metrics[name] += value
        metrics["nbv_goals_reached"] += int(_read_flag(row, "nbv_goal_reached_event"))
        for name in ("keepout", "corridor", "velocity", "angular_velocity"):
            metrics[name + "_violation_count"] += int(_read_flag(row, name + "_violation"))
        metrics["outside_range_count"] += int(_read_flag(row, "outside_range"))
        self._record_abort_events(row)
        had_violation = any(metrics[name] for name in (
            "keepout_violation_count", "corridor_violation_count", "velocity_violation_count",
            "angular_velocity_violation_count", "outside_range_count",
            "collision_steps",
        ))
        metrics["safety_failed"] |= had_violation or _read_flag(row, "safety_failed")
        metrics["task_success"] = bool(episode_success(
            metrics["unique_coverage_fraction"], metrics["safety_failed"],
            metrics["abort_count"], metrics["abort_completed_count"], threshold,
        ))
        if mode == "total_nbv" and phase in {"inspect", "hover"}:
            self.total_progress = {key: metrics[key] for key in (
                "final_coverage", "unique_coverage_fraction", "task_success")}
            self.total_progress["interrupted"] = False
        elif mode == "segment_total_nbv" and self.total_progress is not None:
            self.total_progress["interrupted"] = True
        if _read_flag(row, "region_inspection_available") or row.get("inspection_mode") == "segment_total_nbv":
            self._record_segment_task(row)
        if regional or metrics["manual_assisted"]:
            metrics["task_success"] = None  # Regional or assisted flights do not qualify the autonomous gate.
        return pointing if nominal and math.isfinite(pointing) else None

    def _record_segment_task(self, row):
        """Rebuild component-task results from CSV facts, including changed task identities and safety."""
        metrics = self.values
        for key, default in SEGMENT_TELEMETRY_DEFAULTS.items():
            value = row.get(key, default)
            if isinstance(default, bool):
                value = _read_flag(row, key)
            elif value is None or value == "":
                value = default
            elif key in REGION_SAMPLE_COLUMNS or key.endswith("_coverage") or key == "segment_coverage_target":
                value = _read_scalar(row, key)
            elif key.endswith(("_id", "_count", "_step")):
                value = int(_read_scalar(row, key))
            metrics[key] = value
        identity = metrics["inspection_task_id"]
        if not identity:
            return
        fresh = metrics.get("inspection_task_semantics") == "fresh_region_visit_v1"
        if fresh:
            complete = metrics["inspection_task_status"] == "completed"
        else:
            # Historical global/aggregate files remain readable; current task validation must not reinterpret them.
            names = str(metrics["selected_regions"]).split("|")
            fractions = np.asarray([metrics[name + "_sample_coverage"] for name in names])
            target = metrics["segment_coverage_target"]
            complete = bool(np.all(fractions + 1e-12 >= target) if metrics["segment_completion_rule"] == "per_region"
                            else fractions.mean() + 1e-12 >= target)
        if metrics["inspection_mode"] == "segment_total_nbv":
            metrics["task_success"] = bool(complete and not metrics["safety_failed"]
                                            and metrics["abort_count"] == metrics["abort_completed_count"])
        for old_id, previous in self.inspection_tasks.items():
            if old_id != identity and previous.get("inspection_task_status") not in {"completed", "interrupted", "superseded"}:
                previous["inspection_task_status"] = "superseded"
        entry = self.inspection_tasks.setdefault(identity, {"inspection_task_id": identity,
            "start_step": int(_read_scalar(row, "step")), "start_selected_coverage": metrics["selected_sample_coverage"]})
        entry.update({key: metrics[key] for key in SEGMENT_TELEMETRY_DEFAULTS})
        entry.update(last_step=int(_read_scalar(row, "step")), coverage_complete=complete)
        visit_id = metrics.get("region_visit_id")
        if fresh and visit_id:
            visits = entry.setdefault("visits", {})
            visit = visits.setdefault(visit_id, {})
            visit.update({key: value for key, value in metrics.items() if key.startswith("region_visit_")})
            visit.update(region=metrics["active_region"], last_step=int(_read_scalar(row, "step")))
        self._update_inspection_totals()
        if not fresh and complete and not math.isfinite(metrics["time_to_coverage_target_s"]):
            metrics["time_to_coverage_target_s"] = metrics["duration_s"]

    def record_inspection_tasks(self, tasks):
        """Merge authoritative task/visit identities without adding physics steps or changing measured success."""
        histories = {}
        for task in tasks:
            if int(task.get("episode_id", self.values["episode_id"])) != self.values["episode_id"]:
                raise ValueError("Inspection task history belongs to another episode")
            identity = int(task["inspection_task_id"])
            if identity <= 0 or identity in histories:
                raise ValueError("Inspection task history requires distinct positive task IDs")
            histories[identity] = deepcopy(task)
            histories[identity].pop("episode_id", None)
        self.inspection_histories = histories
        self._update_inspection_totals()

    def _update_inspection_totals(self):
        """Count visits once by identity, preferring full command history over the sampled CSV reconstruction."""
        tasks = {**self.inspection_tasks, **self.inspection_histories}
        self.values["inspection_task_count"] = len(tasks)
        self.values["completed_task_count"] = sum(
            task.get("coverage_complete", task.get("status") == "completed") for task in tasks.values())
        visits = []
        for task in tasks.values():
            recorded = task.get("visits", {})
            visits.extend(recorded.values() if isinstance(recorded, dict) else recorded)
        self.values["region_visit_count"] = len(visits)
        self.values["completed_region_visit_count"] = sum(
            visit.get("region_visit_status", visit.get("status")) == "completed" for visit in visits)
        return tasks

    def _record_recovery(self, row):
        """Count physical recovery rows and identity-bound outcomes without clearing earlier failures."""
        metrics = self.values
        state = row.get("recovery_state") or "idle"
        event = row.get("recovery_event") or ""
        # A runtime error can amend the last valid row; never add an unrecorded physics step.
        recovering = (state in {"retreat", "return", "outer_orbit"} or event == "completed"
                      or event == "failed" and row.get("phase") in {"abort", "return"})
        metrics["recovery_steps"] += int(recovering and row.get("control_mode") != "manual")
        self.record_recovery_outcome(row)

    def record_recovery_outcome(self, row):
        """Set identity-bound recovery outcomes, including a runtime failure without another valid step."""
        metrics = self.values
        state = row.get("recovery_state") or "idle"
        event = row.get("recovery_event") or ""
        identity = int(_read_scalar(row, "recovery_id") or 0) if row.get("recovery_id") not in (None, "") else 0
        metrics["recovery_state"] = state
        metrics["recovery_failure"] = row.get("recovery_failure") or metrics["recovery_failure"]
        if identity:
            self.recovery_ids.add(identity)
            if event == "completed":
                self.completed_recovery_ids.add(identity)
            if event == "failed":
                self.failed_recovery_ids.add(identity)
        metrics["recovery_count"] = len(self.recovery_ids)
        metrics["recovery_completed_count"] = len(self.completed_recovery_ids)
        metrics["recovery_failed_count"] = len(self.failed_recovery_ids)

    def _record_abort_events(self, row):
        """Pair each retreat start with one completion; repeated success flags cannot count twice."""
        metrics = self.values
        trigger = _read_flag(row, "abort_trigger_event")
        if "abort_id" not in row and not metrics["abort_count"]:
            trigger |= _read_flag(row, "abort_requested")
        if trigger:
            metrics["abort_count"] += 1
            self.active_abort_id = int(_read_scalar(row, "abort_id", metrics["abort_count"]))
            self.abort_time = metrics["duration_s"]
        completed = _read_flag(row, "abort_completed_event" if "abort_completed_event" in row else "abort_success")
        if completed and self.active_abort_id > self.completed_abort_id:
            metrics["abort_completed_count"] += 1
            self.completed_abort_id = self.active_abort_id
            response = metrics["duration_s"] - self.abort_time
            previous = metrics["abort_response_time_s"]
            metrics["abort_response_time_s"] = max(previous, response) if math.isfinite(previous) else response
        metrics["abort_injected"] = metrics["abort_count"] > 0
        metrics["abort_success"] = metrics["abort_injected"] and metrics["abort_count"] == metrics["abort_completed_count"]
        metrics["return_to_inspect_count"] += int(_read_flag(row, "return_completed_event"))

    def set_outcome(self, status, reason=None):
        """Update lifecycle metadata without inventing a physics step or altering accumulated measurements."""
        self.latest_status = status or "running"
        self.values["termination_reason"] = reason or "running"

    def summary(self, *, pointing_p95=math.nan, partial=None, reason=None):
        """Return dynamic totals; completion status is independent of whether the mission met its objective."""
        if not self.count:
            return None
        tasks = self._update_inspection_totals()
        result = dict(
            self.values,
            standoff_mae_m=self.error_sum / self.error_count if self.error_count else math.nan,
            standoff_max_error_m=self.error_max if self.error_count else math.nan,
            p95_pointing_error_deg=pointing_p95,
            camera_aligned_fraction=self.aligned_count / self.camera_count if self.camera_count else math.nan,
            partial=self.latest_status in {"stopped", "failed", "interrupted"} if partial is None else bool(partial),
            episode_status=self.latest_status, steps=self.count,
        )
        if tasks:
            result["inspection_tasks"] = deepcopy(list(tasks.values()))
        result["inspection_evidence"] = {
            "mode_steps": dict(self.inspection_mode_steps),
            "authoritative_task_ids": sorted(self.inspection_histories),
            "task_hover": {str(key): dict(value) for key, value in self.task_hover.items()},
            "visits": deepcopy(self.visit_evidence),
            "tasks": {str(key): deepcopy(value) for key, value in self.task_evidence.items()},
            "total_progress": deepcopy(self.total_progress),
        }
        # Stop/failure may close a visit between physics rows. Amend only that row's matching identities;
        # a command for a newer task must not relabel measured coverage or Total's success result.
        task = self.inspection_histories.get(result["inspection_task_id"], {})
        if task.get("inspection_task_semantics") == "fresh_region_visit_v1":
            if task.get("end_step") is not None:
                result["inspection_task_status"] = task["status"]
            visits = task.get("visits", ())
            for visit in visits.values() if isinstance(visits, dict) else visits:
                if (visit.get("region_visit_id") == result["region_visit_id"]
                        and visit.get("end_step") is not None):
                    result["region_visit_status"] = visit["status"]
                    break
        if reason:
            result["termination_reason"] = reason
        return result


# ========================================================================================================
# MULTI-EPISODE GATE AGGREGATION
# ========================================================================================================
def _gate_section(applicable, checks, *, status=None, reason="", **details):
    """Keep section applicability, measured outcome and explanatory text distinct for every consumer."""
    if not applicable:
        status = "not_applicable"
    elif status is None:
        status = "unavailable" if any(value is None for value in checks.values()) else (
            "passed" if all(checks.values()) else "failed")
    passed = True if status == "passed" else False if status in {"failed", "incomplete"} else None
    return dict(applicable=bool(applicable), status=status, passed=passed, checks=checks, reason=reason, **details)


def compute_regional_gate(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Validate fresh visit facts against authoritative command history, independent of campaign sample counts.

    A completed label alone is insufficient: counts, ratios, requested regions, zero starts and the final Hover
    must agree. Interrupted visits remain incomplete; historical sample coverage never enters this calculation.
    """
    selected = [episode for episode in episodes if episode.get("inspection_tasks")
                or episode.get("inspection_task_count", 0) or episode.get("inspection_mode") == "segment_total_nbv"
                or episode.get("inspection_target", "whole") != "whole"]
    if not selected:
        return _gate_section(False, {}, tasks=[], task_count=0, visit_count=0, completed_task_count=0)
    results, missing, invalid = [], False, False
    for episode in selected:
        evidence = episode.get("inspection_evidence", {})
        authoritative = evidence.get("authoritative_task_ids", [])
        raw_tasks = episode.get("inspection_tasks", [])
        tasks = raw_tasks if isinstance(raw_tasks, list) else []
        invalid |= not isinstance(raw_tasks, list)
        missing |= not bool(tasks)
        task_ids, visit_ids = set(), set()
        for task in tasks:
            if not isinstance(task, dict):
                invalid = True
                continue
            identity = task.get("inspection_task_id")
            names, target = task.get("selected_regions"), task.get("segment_coverage_target")
            valid_target = type(target) in (int, float) and math.isfinite(target) and 0 < target <= 1
            valid_names = (isinstance(names, list) and bool(names) and all(isinstance(name, str) for name in names)
                           and len(names) == len(set(names))
                           and all(name in SEGMENT_REGIONS for name in names))
            valid_identity = type(identity) is int and identity > 0 and identity not in task_ids
            if type(identity) is int:
                task_ids.add(identity)
            known = (identity in authoritative and task.get("inspection_task_semantics") == "fresh_region_visit_v1"
                     and isinstance(task.get("visits"), list))
            missing |= not known
            visits = task.get("visits", []) if isinstance(task.get("visits"), list) else []
            if not all(isinstance(visit, dict) for visit in visits):
                invalid = True
                visits = []
            requested_match = (valid_names and all(isinstance(v.get("region"), str) for v in visits)
                               and sorted(v["region"] for v in visits) == sorted(names))
            measured_request = evidence.get("tasks", {}).get(str(identity))
            request_matches = (not measured_request or measured_request.get("consistent") is True
                               and measured_request.get("selected_regions") == names
                               and measured_request.get("coverage_target") == target)
            valid_task = valid_identity and valid_target and valid_names and requested_match and request_matches
            # Legacy sampled histories remain readable, but are never promoted into fresh-visit proof.
            invalid |= known and not valid_task
            visit_results = []
            for visit in visits:
                visit_id, observed, count = visit.get("region_visit_id"), visit.get("observed_count"), visit.get("sample_count")
                fraction = visit.get("coverage")
                valid_visit = (type(visit_id) is int and visit_id > 0 and visit_id not in visit_ids
                               and type(observed) is int and type(count) is int and count > 0 and 0 <= observed <= count
                               and type(fraction) in (int, float) and math.isfinite(fraction)
                               and abs(fraction - observed / count) <= 1e-12)
                if type(visit_id) is int:
                    visit_ids.add(visit_id)
                sampled = evidence.get("visits", {}).get(f"{identity}:{visit_id}")
                measured_match = bool(sampled and sampled.get("measurement_consistent") is True
                                      and sampled.get("region") == visit.get("region")
                                      and sampled.get("sample_count") == count
                                      and sampled.get("coverage_target") == target
                                      and sampled.get("observed_count") == observed
                                      and sampled.get("last_coverage") == fraction)
                zero_start = (sampled.get("start_coverage") == 0 and sampled.get("monotonic") is True
                              if sampled else None)
                state = visit.get("status", "unknown")
                if not sampled and known and observed == 0 and visit.get("observation_start_step") is None:
                    zero_start = True  # A queued, never-observed visit is still explicitly at zero.
                    measured_match = True
                completed = state == "completed"
                coverage_passed = bool(valid_visit and measured_match and valid_target
                                       and observed >= math.ceil(target * count - 1e-12))
                missing |= zero_start is None
                invalid |= bool(known and (not valid_visit or sampled and not measured_match
                                          or zero_start is False or completed and not coverage_passed))
                visit_results.append(dict(
                    episode_id=episode["episode_id"], inspection_task_id=identity, region_visit_id=visit_id,
                    region=visit.get("region"), status=state, coverage=fraction, coverage_target=target,
                    observed_count=observed, sample_count=count, coverage_passed=coverage_passed,
                    fresh_start_verified=zero_start, telemetry_matches_history=measured_match,
                    passed=bool(valid_task and valid_visit and known and zero_start and completed and coverage_passed),
                ))
            hover = evidence.get("task_hover", {}).get(str(identity), {})
            all_completed = bool(visit_results) and all(v["status"] == "completed" for v in visit_results)
            completed = task.get("status") == "completed"
            invalid |= bool(known and completed and not all_completed or hover.get("failed"))
            checks = {
                "authoritative_history": known, "valid_task_definition": bool(valid_task),
                "all_visits_coverage_met": bool(visit_results) and all(v["coverage_passed"] for v in visit_results),
                "all_visits_started_from_zero": (all(v["fresh_start_verified"] for v in visit_results)
                                                  if visit_results else None),
                "all_visits_completed": all_completed, "task_completed": completed,
                "completion_hover_observed": bool(hover.get("observed")) if completed else None,
                "completion_hover_settled": bool(hover.get("settled")) if completed else None,
                "no_recorded_hover_failure": not bool(hover.get("failed")),
            }
            results.append(dict(episode_id=episode["episode_id"], inspection_task_id=identity,
                                status=task.get("status", "unknown"), coverage_target=target, checks=checks,
                                passed=all(value is True for value in checks.values()), visits=visit_results))
        declared = int(episode.get("inspection_task_count", len(tasks)))
        missing |= declared != len(tasks)
    explicit_failed = any(task["status"] in {"failed", "timeout", "no_valid_view"}
                          or any(v["status"] in {"failed", "timeout", "no_valid_view"} for v in task["visits"])
                          for task in results)
    checks = {
        "authoritative_history_complete": not missing, "valid_visit_evidence": not invalid,
        "all_requested_visits_complete": bool(results) and all(task["passed"] for task in results),
    }
    status = ("failed" if invalid or explicit_failed else "unavailable" if missing else
              "passed" if all(checks.values()) else "incomplete")
    reasons = {"failed": "Invalid visit evidence or a failed regional task",
               "unavailable": "Authoritative task history or sampled visit evidence is missing",
               "incomplete": "At least one requested task, visit or completion Hover is unfinished", "passed": ""}
    return _gate_section(True, checks, status=status, reason=reasons[status], tasks=results,
                         task_count=len(results), visit_count=sum(len(task["visits"]) for task in results),
                         completed_task_count=sum(task["passed"] for task in results))


def compute_gate_summary(
    episodes: Sequence[dict[str, Any]], *, standoff_target_m: float, min_episodes: int = 100,
    standoff_fraction_limit: float = 0.05, coverage_target: float = 0.35, require_abort_episode: bool = True,
) -> dict[str, Any]:
    """Aggregate episode summaries and evaluate the existing mission acceptance checks.

    Nominal episodes supply distance/coverage success metrics; injected-abort episodes supply abort success.
    All five safety counts include every supplied episode, including retreat and return phases.
    Camera statistics are reported but do not add a gate condition.
    The caller decides whether a run is complete and eligible for this evaluation.
    """
    if not episodes:
        raise ValueError("episodes cannot be empty")
    targets = {episode.get("inspection_target") or "whole" for episode in episodes}
    regional_section = compute_regional_gate(episodes)
    regional = regional_section["applicable"]
    assisted = any(_read_flag(episode, "manual_assisted") for episode in episodes)

    # Split nominal and injected-abort episodes before calculating their respective outcomes.
    nominal = [episode for episode in episodes if not episode["abort_injected"]]
    abort = [episode for episode in episodes if episode["abort_injected"]]
    standoff_values = [
        float(episode["standoff_mae_m"]) for episode in nominal
        if episode.get("standoff_mae_m") is not None and math.isfinite(float(episode["standoff_mae_m"]))
    ]
    standoff_mae = float(np.mean(standoff_values)) if standoff_values else math.nan
    abort_success_rate = float(np.mean([episode["abort_success"] for episode in abort])) if abort else math.nan
    total_nominal = []
    for episode in nominal:
        if episode.get("inspection_target", "whole") != "whole":
            continue
        evidence = episode.get("inspection_evidence", {})
        if episode.get("inspection_tasks") or episode.get("inspection_task_count", 0):
            if evidence.get("mode_steps", {}).get("total_nbv", 0) and evidence.get("total_progress"):
                total_nominal.append({**episode, **evidence["total_progress"]})
        elif episode.get("inspection_mode") != "segment_total_nbv":
            total_nominal.append(episode)
    total_applicable = (bool(total_nominal) or not regional or any(
        episode.get("inspection_target", "whole") == "whole"
        and episode.get("inspection_evidence", {}).get("mode_steps", {}).get("total_nbv", 0) for episode in episodes))
    nominal_success_rate = (float(np.mean([episode["task_success"] for episode in total_nominal]))
                            if total_nominal and not assisted else math.nan)
    min_nominal_coverage = (min(float(episode["final_coverage"]) for episode in total_nominal)
                            if total_nominal else math.nan)

    # Aggregate flagged steps and descriptive camera statistics.
    violation_counts = {
        name: sum(episode[f"{name}_violation_count"] for episode in episodes)
        for name in ("keepout", "corridor", "velocity", "angular_velocity")
    }
    outside_range_count = sum(episode["outside_range_count"] for episode in episodes)
    collision_steps = sum(episode.get("collision_steps", 0) for episode in episodes)
    collision_count = sum(episode.get("collision_count", 0) for episode in episodes)
    contact_available = any(_read_flag(episode, "collision_monitor_available") for episode in episodes)
    safety_failed = (any(violation_counts.values()) or bool(outside_range_count or collision_steps)
                     or any(_read_flag(episode, "safety_failed") for episode in episodes))
    aligned_fractions = [
        float(episode["camera_aligned_fraction"])
        for episode in nominal if episode.get("camera_aligned_fraction") is not None
        and math.isfinite(float(episode["camera_aligned_fraction"]))
    ]
    pointing_p95_values = [
        float(episode["p95_pointing_error_deg"])
        for episode in nominal if episode.get("p95_pointing_error_deg") is not None
        and math.isfinite(float(episode["p95_pointing_error_deg"]))
    ]

    # Preserve published check keys; the standoff threshold uses the supplied fraction parameter.
    checks = {
        "no_recorded_safety_failure": not safety_failed,
        "episode_count": len(episodes) >= min_episodes,
        "has_nominal_episode": bool(nominal),
        "has_abort_episode": bool(abort) or not require_abort_episode,
        "zero_keepout_violations": violation_counts["keepout"] == 0,
        "zero_corridor_violations": violation_counts["corridor"] == 0,
        "zero_velocity_violations": violation_counts["velocity"] == 0,
        "zero_angular_velocity_violations": violation_counts["angular_velocity"] == 0,
        "zero_outside_range_violations": outside_range_count == 0,
        "abort_success_100_percent": (
            bool(abort) and abort_success_rate == 1.0 or (not require_abort_episode and not abort)
        ),
        "standoff_mae_within_5_percent": (
            math.isfinite(standoff_mae) and standoff_mae <= standoff_target_m * standoff_fraction_limit
        ),
        "nominal_coverage_floor": (
            bool(total_nominal) and min_nominal_coverage >= coverage_target and nominal_success_rate == 1.0
        ),
    }
    if not total_applicable or assisted:
        checks["nominal_coverage_floor"] = None
    if contact_available or collision_steps:
        checks["zero_detected_collisions"] = collision_steps == 0

    common_checks = {key: value for key, value in checks.items() if key != "nominal_coverage_floor"}
    sample_checks = {key: checks[key] for key in ("episode_count", "has_nominal_episode", "has_abort_episode")}
    common_failed = (safety_failed or bool(abort) and not checks["abort_success_100_percent"]
                     or math.isfinite(standoff_mae) and not checks["standoff_mae_within_5_percent"])
    common_status = ("failed" if common_failed else "incomplete"
                     if not all(sample_checks.values()) or not math.isfinite(standoff_mae) else "passed")
    common_section = _gate_section(True, common_checks, status=common_status, safety_passed=not safety_failed,
                                   qualification_sample_checks=sample_checks,
                                   reason="Qualification sample requirements are incomplete" if common_status == "incomplete" else "")
    total_interrupted = (regional and bool(total_nominal) and not checks["nominal_coverage_floor"]
                         and any(episode.get("interrupted") for episode in total_nominal))
    total_reason = ("Total NBV was interrupted before reaching its coverage target" if total_interrupted else
                    "" if total_applicable else "No Total NBV inspection was performed")
    total_section = _gate_section(total_applicable, {"nominal_coverage_floor": checks["nominal_coverage_floor"]},
                                  status="incomplete" if total_interrupted else None, reason=total_reason,
                                  nominal_episode_count=len(total_nominal), min_nominal_coverage=min_nominal_coverage,
                                  nominal_success_rate=nominal_success_rate, coverage_target=coverage_target)
    sections = {"common": common_section, "total": total_section, "regional": regional_section}
    relevant = [section for section in sections.values() if section["applicable"]]
    incomplete = any(section["status"] in {"incomplete", "unavailable"} for section in relevant)
    applicable = not assisted and not incomplete
    gate_green = (False if safety_failed or any(section["status"] == "failed" for section in relevant)
                  else None if assisted or incomplete else all(section["passed"] for section in relevant))
    if assisted and not safety_failed:
        gate_green = None
    elif not regional and not assisted:
        gate_green, applicable = all(checks.values()), True  # Published pure Total acceptance stays unchanged.
    return {
        "schema": "jwst-gate-v2", "sections": sections,
        "gate_green": gate_green, "applicable": applicable,
        "safety_failed": bool(safety_failed), "collision_monitor_available": contact_available,
        "collision_steps": collision_steps, "collision_count": collision_count,
        "reason": ("Manual assistance; this run is not an autonomous qualification" if assisted else
                   regional_section["reason"] if regional and regional_section["status"] != "passed" else ""),
        "inspection_targets": sorted(targets),
        "checks": checks,
        "episode_count": len(episodes),
        "required_episode_count": min_episodes,
        "nominal_episode_count": len(nominal),
        "abort_episode_count": len(abort),
        "nominal_success_rate": nominal_success_rate,
        "abort_success_rate": abort_success_rate,
        "mean_standoff_mae_m": standoff_mae,
        "standoff_limit_m": standoff_target_m * standoff_fraction_limit,
        "min_nominal_coverage": min_nominal_coverage,
        "coverage_target": coverage_target if total_applicable else None,
        "keepout_violation_count": violation_counts["keepout"],
        "corridor_violation_count": violation_counts["corridor"],
        "velocity_violation_count": violation_counts["velocity"],
        "angular_velocity_violation_count": violation_counts["angular_velocity"],
        "outside_range_count": outside_range_count,
        "mean_camera_aligned_fraction": float(np.mean(aligned_fractions)) if aligned_fractions else math.nan,
        "worst_episode_p95_pointing_error_deg": max(pointing_p95_values) if pointing_p95_values else math.nan,
    }


# ========================================================================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ========================================================================================================
def bootstrap_mean_ci(values, *, resamples: int = 1000, level: float = 0.95, seed: int = 0):
    """Return (mean, low, high) from a percentile bootstrap over episodes; bounds are NaN below two samples.

    The resampling unit is the episode. One function serves the pilot (I.4) and the full evaluation (J.5).
    """
    values = np.asarray([v for v in values if math.isfinite(float(v))], dtype=float)
    if not values.size:
        return math.nan, math.nan, math.nan
    point = float(values.mean())
    if values.size < 2:
        return point, math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, (resamples, values.size))].mean(axis=1)
    tail = (1.0 - level) / 2.0 * 100.0
    return point, float(np.percentile(means, tail)), float(np.percentile(means, 100.0 - tail))


def bootstrap_gap_ci(baseline, treatment, *, paired: bool, resamples: int = 1000, level: float = 0.95,
                     seed: int = 0):
    """Return (gap, low, high) for mean(treatment) - mean(baseline) with a percentile episode bootstrap.

    Paired inputs must be aligned (same seed at the same index) and are resampled jointly; unpaired inputs
    are resampled independently. Non-finite values are dropped (pairwise when paired).
    """
    a, b = np.asarray(baseline, dtype=float), np.asarray(treatment, dtype=float)
    if paired:
        if a.shape != b.shape:
            raise ValueError("Paired bootstrap needs aligned arrays of equal length")
        keep = np.isfinite(a) & np.isfinite(b)
        a, b = a[keep], b[keep]
    else:
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not a.size or not b.size:
        return math.nan, math.nan, math.nan
    gap = float(b.mean() - a.mean())
    if min(a.size, b.size) < 2:
        return gap, math.nan, math.nan
    rng = np.random.default_rng(seed)
    if paired:
        index = rng.integers(0, a.size, (resamples, a.size))
        gaps = (b[index] - a[index]).mean(axis=1)
    else:
        gaps = (b[rng.integers(0, b.size, (resamples, b.size))].mean(axis=1)
                - a[rng.integers(0, a.size, (resamples, a.size))].mean(axis=1))
    tail = (1.0 - level) / 2.0 * 100.0
    return gap, float(np.percentile(gaps, tail)), float(np.percentile(gaps, 100.0 - tail))


# ========================================================================================================
# COMPARISON OF SUPPLIED ACTIONS
# ========================================================================================================
def compare_actions(realtime, pathtraced, ground_truth):
    """Return per-axis differences of three finite normalized action batches with matching shape (N, 6).

    Callers supply actions from equivalent policy histories. These single-step differences do not run a model,
    estimate trajectory-level R2P performance or determine mission success.
    """
    values = [np.asarray(a, dtype=float) for a in (realtime, pathtraced, ground_truth)]
    if any(a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all() for a in values):
        raise ValueError("Actions must be finite arrays with shape (N, 6)")
    if not (values[0].shape == values[1].shape == values[2].shape):
        raise ValueError("Action batches must have matching shapes")
    rt, pt, truth = values
    return {
        "realtime_minus_truth": rt - truth,
        "pathtraced_minus_truth": pt - truth,
        "pathtraced_minus_realtime": pt - rt,
    }
