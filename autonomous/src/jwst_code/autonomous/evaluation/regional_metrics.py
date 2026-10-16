"""Optional regional measurement history and fresh-visit qualification.

This module owns labelled coverage fields, accepted task/visit evidence, and the regional gate section.
It consumes recorded measurements and the common accumulator's current totals; it does not construct
geometry, instantiate a planner, run flight control, or alter the original Total/common gate formulas.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from autonomous.environment.segment_nbv_planner import (
    GOAL_REACHED_DISTANCE_M, REGION_SAMPLE_COLUMNS, SEGMENT_REGIONS, SEGMENT_TELEMETRY_DEFAULTS,
)
from autonomous.evaluation.artifact_io import (
    gate_section as _gate_section, read_flag as _read_flag, read_scalar as _read_scalar,
)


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


class RegionalEpisodeMetrics:
    """Maintain optional measurements alongside an episode's common scalar totals."""

    def __init__(self, values):
        """Allocate metadata only; absent observations keep existing regional CSV columns empty."""
        self.values = values
        self.inspection_tasks = {}
        self.inspection_histories = {}
        self.inspection_mode_steps = {"total_nbv": 0, "segment_total_nbv": 0}
        self.task_hover = {}
        self._hover_task_id = 0
        self._hover_segment_settled = False
        self.visit_evidence = {}
        self.task_evidence = {}
        self.total_progress = None
        self.values.update(SEGMENT_TELEMETRY_DEFAULTS, inspection_task_count=0, completed_task_count=0,
                           region_visit_count=0, completed_region_visit_count=0)

    def append(self, row):
        """Consume region evidence after common physics, safety and original Total success are accumulated."""
        metrics = self.values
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
        hovering_task = task_id if mode == "segment_total_nbv" and phase == "hover" else 0
        if not hovering_task or hovering_task != self._hover_task_id:
            self._hover_segment_settled = False
        self._hover_task_id = hovering_task
        if hovering_task:
            self._hover_segment_settled |= _read_flag(row, "hover_completed_event")
            if _read_flag(row, "hover_failed_event"):
                self._hover_segment_settled = False
        if task_id and mode == "segment_total_nbv" and row.get("inspection_task_status") == "completed":
            hover = self.task_hover.setdefault(task_id, {"observed": False, "settled": False, "failed": False})
            hover["observed"] |= phase == "hover"
            hover["settled"] |= phase == "hover" and _read_flag(row, "hover_completed_event")
            hover["failed"] |= _read_flag(row, "hover_failed_event")
            if hovering_task and self._hover_segment_settled:
                # A manual Hover may settle before coverage completes, without producing another event.
                hover["settled_before_completion"] = True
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
        if mode == "total_nbv" and phase in {"inspect", "hover"}:
            self.total_progress = {key: metrics[key] for key in (
                "final_coverage", "unique_coverage_fraction", "task_success")}
            self.total_progress["interrupted"] = False
        elif mode == "segment_total_nbv" and self.total_progress is not None:
            self.total_progress["interrupted"] = True
        if _read_flag(row, "region_inspection_available") or row.get("inspection_mode") == "segment_total_nbv":
            self._record_segment_task(row)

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

    def update_summary(self, result):
        """Attach identity-bound histories and evidence without relabelling measured coverage or Total success."""
        tasks = self._update_inspection_totals()
        for key in ("inspection_task_count", "completed_task_count", "region_visit_count", "completed_region_visit_count"):
            result[key] = self.values[key]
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


def _completion_view_verified(task, visit):
    """Check declared arrival evidence; older histories keep their original completion contract."""
    rule = task.get("completion_view_rule")
    if rule is None:
        return None
    view = visit.get("completion_view")
    if rule != "reached_visible_target_v1" or not isinstance(view, dict):
        return False
    distance, step = view.get("distance_m"), view.get("step")
    candidate, sample = view.get("candidate_index"), view.get("target_sample_index")
    start = visit.get("start_step")
    count = visit.get("sample_count")
    return bool(
        type(distance) in (int, float) and math.isfinite(distance) and 0 <= distance <= GOAL_REACHED_DISTANCE_M
        and type(step) is int and type(start) is int and step > start and step == visit.get("end_step")
        and type(candidate) is int and candidate >= 0 and type(sample) is int
        and type(count) is int and 0 <= sample < count * len(SEGMENT_REGIONS)
        and view.get("target_visible") is True
    )


def compute_regional_gate(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Validate fresh visit facts against authoritative command history, independent of campaign sample counts.

    A completed label alone is insufficient: counts, ratios, requested regions, zero starts and the final Hover
    must agree. Interrupted visits remain incomplete; historical sample coverage never enters this calculation.
    """
    selected = [episode for episode in episodes if episode.get("inspection_tasks")
                or episode.get("inspection_task_count", 0) or episode.get("inspection_task_id", 0)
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
                completion_view = _completion_view_verified(task, visit)
                coverage_passed = bool(valid_visit and measured_match and valid_target
                                       and observed >= math.ceil(target * count - 1e-12))
                missing |= zero_start is None
                invalid |= bool(known and (not valid_visit or sampled and not measured_match
                                          or zero_start is False or completed and not coverage_passed
                                          or completed and completion_view is False))
                visit_results.append(dict(
                    episode_id=episode["episode_id"], inspection_task_id=identity, region_visit_id=visit_id,
                    region=visit.get("region"), status=state, reason=visit.get("reason", ""),
                    coverage=fraction, coverage_target=target,
                    observed_count=observed, sample_count=count, coverage_passed=coverage_passed,
                    fresh_start_verified=zero_start, telemetry_matches_history=measured_match,
                    completion_view_verified=completion_view,
                    passed=bool(valid_task and valid_visit and known and zero_start and completed and coverage_passed
                                and completion_view is not False),
                ))
            hover = evidence.get("task_hover", {}).get(str(identity), {})
            all_completed = bool(visit_results) and all(v["status"] == "completed" for v in visit_results)
            completed = task.get("status") == "completed"
            invalid |= bool(known and completed and not all_completed or hover.get("failed"))
            hover_settled = bool(hover.get("settled") or (
                task.get("completion_view_rule") == "reached_visible_target_v1"
                and hover.get("settled_before_completion")))
            checks = {
                "authoritative_history": known, "valid_task_definition": bool(valid_task),
                "all_visits_coverage_met": bool(visit_results) and all(v["coverage_passed"] for v in visit_results),
                "all_visits_started_from_zero": (all(v["fresh_start_verified"] for v in visit_results)
                                                  if visit_results else None),
                "all_visits_completed": all_completed, "task_completed": completed,
                "completion_hover_observed": bool(hover.get("observed")) if completed else None,
                "completion_hover_settled": hover_settled if completed else None,
                "no_recorded_hover_failure": not bool(hover.get("failed")),
            }
            if task.get("completion_view_rule") is not None:
                checks["all_completion_views_verified"] = bool(visit_results) and all(
                    visit["completion_view_verified"] is True for visit in visit_results)
            results.append(dict(episode_id=episode["episode_id"], inspection_task_id=identity,
                                status=task.get("status", "unknown"), reason=task.get("reason", ""),
                                end_reason=task.get("end_reason", ""),
                                candidate_visibility=deepcopy(task.get("candidate_visibility", {})),
                                coverage_target=target, checks=checks,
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


