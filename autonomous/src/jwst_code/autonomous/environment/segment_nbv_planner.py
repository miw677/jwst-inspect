"""Fresh component visits and next-best views, separate from cumulative episode observations.

The planner proposes safe-shell poses. Only SurfaceSurvey.observe can mark a sample observed;
predicted visibility, task changes and visits to a waypoint never add coverage.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import numpy as np

from autonomous.environment.definitions import MissionPhase


SEGMENT_CLASSES = {
    "mirror": ("primary_mirror_segment", "secondary_mirror"),
    "structure": ("secondary_support_strut", "unclassified_structure", "mirror_backplane_support",
                  "deployment_tower", "stray_light_baffle"),
    "sunshield": ("sunshield_membrane", "sunshield_boom"),
    "bus": ("spacecraft_bus", "isim_enclosure", "propulsion_component"),
    "solar_array": ("solar_array_panel",),
    "antenna": ("antenna_dish",),
    "sensor": ("star_tracker",),
    "mli": ("thermal_blanket",),
}
SEGMENT_REGIONS = tuple(SEGMENT_CLASSES)
TAXONOMY_VERSION = "jwst-component-families-v1"
TASK_SEMANTICS = "fresh_region_visit_v1"
SAMPLES_PER_REGION = 512
VIEWS_PER_REGION = 64
GOAL_REACHED_DISTANCE_M = 1.0
GOAL_TIMEOUT_S = 120
REGION_SAMPLE_COLUMNS = tuple(f"{name}_sample_coverage" for name in SEGMENT_REGIONS)
SEGMENT_TELEMETRY_DEFAULTS = {
    "inspection_mode": "total_nbv", "inspection_task_id": 0, "segment_planning_mode": "",
    "selected_regions": "", "active_region": "", "segment_completion_rule": "",
    "segment_coverage_target": None, "inspection_task_status": "", "inspection_task_completed_event": False,
    "region_switch_event": False, "selected_sample_coverage": None, "whole_sample_coverage": None,
    "observed_sample_count": None, "total_sample_count": None, "coverage_as_of_step": None,
    **dict.fromkeys(REGION_SAMPLE_COLUMNS),
    "inspection_task_semantics": "", "region_visit_id": 0, "region_visit_status": "",
    "region_visit_start_step": None, "region_visit_observed_count": None, "region_visit_sample_count": None,
    "region_visit_coverage": None, "region_visit_completed_event": False,
    "region_inspection_available": False,
}


@dataclass(frozen=True)
class SegmentTask:
    """Validated intent shared by initial config and a control-boundary task replacement."""

    regions: tuple[str, ...] = SEGMENT_REGIONS
    planning_mode: str = "sequential"
    completion_rule: str = "per_region"
    coverage_target: float = .95

    def __post_init__(self):
        if (not isinstance(self.regions, (tuple, list)) or not self.regions
                or any(name not in SEGMENT_REGIONS for name in self.regions)
                or len(set(self.regions)) != len(self.regions)):
            raise ValueError("Select one or more distinct component regions")
        object.__setattr__(self, "regions", tuple(name for name in SEGMENT_REGIONS if name in self.regions))
        if self.planning_mode != "sequential" or self.completion_rule != "per_region":
            raise ValueError("Regional reinspection requires sequential/per_region; global/aggregate are retired")
        if (isinstance(self.coverage_target, bool) or not isinstance(self.coverage_target, (int, float))
                or not math.isfinite(self.coverage_target) or not 0 < self.coverage_target <= 1):
            raise ValueError("Segment coverage target must be in (0, 1]")

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.segment_regions, cfg.segment_planning_mode, cfg.segment_completion_rule,
                   cfg.segment_coverage_target)

    def coverage_complete(self, selected_fractions):
        """Apply the same inclusive threshold to live tasks, replacements and recorded summaries."""
        values = np.asarray(selected_fractions)
        return bool(len(values) and np.all(values + 1e-12 >= self.coverage_target))


def normalize_inspection_command(parameters):
    """Validate the shared runtime command without admitting retired component-global task semantics."""
    if not isinstance(parameters, dict):
        raise ValueError("Inspection command parameters must be an object")
    mode = parameters.get("mode", "segment_total_nbv")
    if mode == "total_nbv":
        if set(parameters) != {"mode"}:
            raise ValueError("Restoring Total NBV accepts only mode")
        return {"mode": mode}
    if mode != "segment_total_nbv":
        raise ValueError("Inspection mode must be total_nbv or segment_total_nbv")
    values = {key: value for key, value in parameters.items() if key != "mode"}
    if set(values) - {"regions", "planning_mode", "completion_rule", "coverage_target"}:
        raise ValueError("Unknown regional inspection task parameter")
    return {"mode": mode, **asdict(SegmentTask(**values))}


class SegmentNBVPlanner:
    """Lock a useful camera pose, measure it, and replan from the actual current vehicle position.

Candidate count is independent of sample count. Prediction uses a deterministic optical roll;
actual camera roll and occlusion are measured independently by the shared survey ledger.
"""

    def __init__(self, geometry, cfg, num_envs):
        """Prepare geometry once; only the configured initial inspection mode owns flight guidance."""
        if tuple(geometry.region_names) != SEGMENT_REGIONS:
            raise ValueError("Segment Total NBV requires all eight labelled component families")
        self.geometry, self.cfg = geometry, cfg
        self.masks = np.array([geometry.region == i for i in range(len(SEGMENT_REGIONS))])
        self.counts = self.masks.sum(axis=1)
        if np.any(self.counts == 0):
            raise ValueError("Every component family needs sampled surface geometry")
        self.tasks = [SegmentTask.from_config(cfg) for _ in range(num_envs)]
        self.task_id = np.zeros(num_envs, dtype=int)
        self.active = np.zeros(num_envs, dtype=bool)
        self.goal = np.full(num_envs, -1, dtype=int)
        self.active_region = np.full(num_envs, -1, dtype=int)
        self.goal_age_s = np.zeros(num_envs)
        self.reached_hold_s = np.zeros(num_envs)
        self.completed = np.zeros(num_envs, dtype=bool)
        self.completed_event = np.zeros(num_envs, dtype=bool)
        self.switch_event = np.zeros(num_envs, dtype=bool)
        self.status = np.full(num_envs, "inactive", dtype=object)
        self.visit_covered = np.zeros((num_envs, len(geometry.points)), dtype=bool)
        self.visit_id = np.zeros((num_envs, len(SEGMENT_REGIONS)), dtype=int)
        self.visit_status = np.full(self.visit_id.shape, "unselected", dtype=object)
        self.visit_start_step = np.full(self.visit_id.shape, -1, dtype=int)
        self.visit_observation_start_step = np.full(self.visit_id.shape, -1, dtype=int)
        self.visit_end_step = np.full(self.visit_id.shape, -1, dtype=int)
        self.visit_completed_event = np.zeros(num_envs, dtype=bool)
        self._visit_serial = np.zeros(num_envs, dtype=int)
        self._task_start_step = np.zeros(num_envs, dtype=int)
        self._task_end_step = np.full(num_envs, -1, dtype=int)
        self._task_reason = np.full(num_envs, "", dtype=object)
        self._last_steps = np.zeros(num_envs, dtype=int)
        self._history = [[] for _ in range(num_envs)]
        self._build_candidates()
        self.attempted = np.zeros((num_envs, len(self.viewpoints)), dtype=bool)
        self.visibility_cache = {}
        self.reset(range(num_envs))

    def _build_candidates(self):
        """Intersect outward and double-sided surface normals with the existing inspection shell."""
        g = self.geometry
        points, aim, regions, samples = [], [], [], []
        for region in range(len(SEGMENT_REGIONS)):
            ids = np.flatnonzero(self.masks[region])
            ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), VIEWS_PER_REGION), dtype=int)]
            for sample in ids:
                for sign in ((1, -1) if g.double_sided[sample] else (1,)):
                    normal = g.normals[sample] * sign
                    projection = g.points[sample] @ normal
                    discriminant = projection ** 2 + self.cfg.standoff_m ** 2 - g.points[sample] @ g.points[sample]
                    if discriminant <= 0:
                        continue
                    distance = -projection + np.sqrt(discriminant)
                    if distance <= 0:
                        continue
                    point = g.points[sample] + distance * normal
                    if not g.visibility.clear(point, g.points[sample])[0]:
                        continue
                    points.append(point)
                    aim.append(g.points[sample])
                    regions.append(region)
                    samples.append(sample)
        self.viewpoints = np.asarray(points).reshape(-1, 3)
        self.aim_points = np.asarray(aim).reshape(-1, 3)
        self.candidate_regions = np.asarray(regions, dtype=int)
        self.candidate_samples = np.asarray(samples, dtype=int)

    def reset(self, indices):
        """Clear selected episode histories; Total starts dormant and Segment starts its first fresh task."""
        for i in indices:
            self.tasks[i] = SegmentTask.from_config(self.cfg)
            self.task_id[i] = self._visit_serial[i] = self._last_steps[i] = 0
            self.active[i] = False
            self._history[i].clear()
            self._clear_task(i)
            if self.cfg.inspection_mode == "segment_total_nbv":
                self.replace_task(i, self.tasks[i])

    def replace_task(self, index, task, *, step=0):
        """Begin fresh visits, archiving the previous task without touching the episode coverage ledger."""
        if not isinstance(task, SegmentTask):
            raise ValueError("Expected a validated SegmentTask")
        if self.task_id[index]:
            self.deactivate(index, step=step, reason="superseded")
            self._history[index].append(self._task_snapshot(index))
        self.tasks[index] = task
        self.task_id[index] += 1
        self._clear_task(index)
        self.active[index] = True
        self.status[index] = "pending"
        self._task_start_step[index] = self._last_steps[index] = int(step)
        for name in task.regions:
            region = SEGMENT_REGIONS.index(name)
            self._visit_serial[index] += 1
            self.visit_id[index, region] = self._visit_serial[index]
            self.visit_status[index, region] = "pending"
            self.visit_start_step[index, region] = int(step)

    def deactivate(self, index, *, step=0, reason="interrupted"):
        """Release guidance and retain results, using interrupted/superseded/timeout/stopped as end reasons.

        Episode finalization uses the same boundary: completed tasks and visits keep their completion facts.
        The last visit remains reportable after release; only ``active`` conveys current flight ownership.
        """
        if not self.active[index]:
            return
        self.active[index] = False
        self.goal[index] = -1
        self.completed_event[index] = self.visit_completed_event[index] = self.switch_event[index] = False
        if not self.completed[index]:
            self.status[index] = self._task_reason[index] = reason
            self._task_end_step[index] = int(step)
            unfinished = (self.visit_id[index] > 0) & (self.visit_status[index] != "completed")
            self.visit_status[index, unfinished] = reason
            self.visit_end_step[index, unfinished] = int(step)

    def history(self, index):
        """Return independent serializable task/visit records, even for commands between telemetry rows."""
        records = self._history[index] + ([self._task_snapshot(index)] if self.task_id[index] else [])
        return deepcopy(records)

    def _clear_task(self, index):
        """Clear only the current task's goals and fresh visit observations."""
        self.goal[index] = self.active_region[index] = -1
        self.goal_age_s[index] = self.reached_hold_s[index] = 0
        self.completed[index] = self.completed_event[index] = self.switch_event[index] = False
        self.visit_completed_event[index] = False
        self.attempted[index] = False
        self.status[index] = "inactive"
        self.visit_covered[index] = False
        self.visit_id[index] = 0
        self.visit_status[index] = "unselected"
        self.visit_start_step[index] = self.visit_observation_start_step[index] = self.visit_end_step[index] = -1
        self._task_start_step[index] = 0
        self._task_end_step[index] = -1
        self._task_reason[index] = ""

    def _task_snapshot(self, index):
        """Describe every selected visit using fixed sample counts, without retaining mutable array aliases."""
        task, visits = self.tasks[index], []
        for name in task.regions:
            region = SEGMENT_REGIONS.index(name)
            observed = int(self.visit_covered[index, self.masks[region]].sum())
            visits.append({
                "region": name, "region_visit_id": int(self.visit_id[index, region]),
                "status": str(self.visit_status[index, region]),
                "start_step": int(self.visit_start_step[index, region]),
                "end_step": (int(self.visit_end_step[index, region])
                             if self.visit_end_step[index, region] >= 0 else None),
                "observation_start_step": (int(self.visit_observation_start_step[index, region])
                                           if self.visit_observation_start_step[index, region] >= 0 else None),
                "observed_count": observed, "sample_count": int(self.counts[region]),
                "coverage": float(observed / self.counts[region]),
            })
        return {"inspection_task_id": int(self.task_id[index]), "inspection_task_semantics": TASK_SEMANTICS,
                "selected_regions": list(task.regions), "segment_planning_mode": task.planning_mode,
                "segment_completion_rule": task.completion_rule, "segment_coverage_target": task.coverage_target,
                "status": str(self.status[index]), "reason": str(self._task_reason[index]),
                "start_step": int(self._task_start_step[index]),
                "end_step": int(self._task_end_step[index]) if self._task_end_step[index] >= 0 else None,
                "visits": visits}

    def requested_samples(self):
        """Request repeat visibility only for the unfinished current visit, never for pending components."""
        requested = np.zeros_like(self.visit_covered)
        for i, region in enumerate(self.active_region):
            if (self.active[i] and not self.completed[i] and region >= 0 and self.goal[i] >= 0
                    and self.visit_status[i, region] != "completed"):
                requested[i] = self.masks[region] & ~self.visit_covered[i]
        return requested

    def fractions(self, covered):
        """Count distinct stable samples, with each component retaining its full denominator."""
        return np.asarray(covered, dtype=float) @ self.masks.T / self.counts

    def _predicted_visibility(self, candidate):
        """Cache view geometry only; prediction never contributes an observed sample."""
        if candidate not in self.visibility_cache:
            forward = self.aim_points[candidate] - self.viewpoints[candidate]
            forward /= np.linalg.norm(forward)
            up = np.array([0., 0., 1.]) if abs(forward[2]) < .9 else np.array([0., 1., 0.])
            right = np.cross(forward, up)
            right /= np.linalg.norm(right)
            optical_rotation = np.column_stack((right, np.cross(right, forward), -forward))
            body_rotation = optical_rotation @ self.geometry.camera_rotation.T
            self.visibility_cache[candidate] = self.geometry.visible_samples(self.viewpoints[candidate], body_rotation)
        return self.visibility_cache[candidate]

    def _best_goal(self, index, position, uncovered, region):
        """Maximize the current visit's missing samples minus shell travel, independent of episode history."""
        objective = self.masks[region]
        candidates = np.flatnonzero(~self.attempted[index] & (self.candidate_regions == region))
        best, best_score = -1, -np.inf
        direction = position / max(np.linalg.norm(position), 1e-9)
        weights = 1 / self.counts[self.geometry.region]
        for candidate in candidates:
            new_samples = self._predicted_visibility(candidate) & uncovered & objective
            if not np.any(new_samples):  # zero-gain poses cannot win through short travel
                continue
            gain = np.sum(weights * new_samples)
            travel = 1 - np.clip(self.viewpoints[candidate] @ direction / self.cfg.standoff_m, -1, 1)
            score = gain - self.cfg.nbv_travel_weight * travel
            if score > best_score:
                best, best_score = candidate, score
        return best, best_score

    def update(self, positions, phases, covered, observed=None, *, steps=None):
        """Measure fresh visits at reached views; only explicitly visited components can finish a task.

        The selection step never consumes its input observation: that image belonged to the previous goal.
        A completed visit is published for one update before selecting the next region.
        """
        positions, phases = np.asarray(positions), np.asarray(phases)
        observed = np.zeros_like(self.visit_covered) if observed is None else np.asarray(observed, dtype=bool)
        if observed.shape != self.visit_covered.shape or np.shape(covered) != self.visit_covered.shape:
            raise ValueError("Observed and cumulative masks must match the planner sample geometry")
        self._last_steps = (self._last_steps + 1 if steps is None else
                            np.broadcast_to(np.asarray(steps, dtype=int), self._last_steps.shape).copy())
        self.completed_event[:] = self.visit_completed_event[:] = self.switch_event[:] = False
        for i, position in enumerate(positions):
            if not self.active[i] or self.completed[i] or phases[i] not in (MissionPhase.INSPECT, MissionPhase.HOVER):
                continue
            region = self.active_region[i]
            if region < 0 or self.visit_status[i, region] == "completed":
                if phases[i] == MissionPhase.INSPECT:
                    self._select_region(i, position)
                continue
            goal = self.goal[i]
            if goal < 0:
                continue
            reached = np.linalg.norm(position - self.viewpoints[goal]) <= GOAL_REACHED_DISTANCE_M
            visible = observed[i] & self.masks[region]
            if reached and visible.any():
                if self.visit_observation_start_step[i, region] < 0:
                    self.visit_observation_start_step[i, region] = self._last_steps[i]
                self.visit_covered[i] |= visible
                self.visit_status[i, region] = self.status[i] = "inspecting"
                fraction = self.visit_covered[i, self.masks[region]].sum() / self.counts[region]
                if fraction + 1e-12 >= self.tasks[i].coverage_target:
                    self._complete_visit(i, region)
                    continue
            if phases[i] == MissionPhase.INSPECT:
                self.goal_age_s[i] += self.cfg.dt_s
                self.reached_hold_s[i] = self.reached_hold_s[i] + self.cfg.dt_s if reached else 0
                if self.reached_hold_s[i] < 2 and self.goal_age_s[i] < GOAL_TIMEOUT_S:
                    continue
                self.attempted[i, goal] = True
                next_goal, _ = self._best_goal(i, position, ~self.visit_covered[i], region)
                self._set_goal(i, region, next_goal)

    def _select_region(self, index, position):
        """Choose the next required visit by useful visibility and travel, without historical skipping."""
        pending = [SEGMENT_REGIONS.index(name) for name in self.tasks[index].regions
                   if self.visit_status[index, SEGMENT_REGIONS.index(name)] != "completed"]
        choices = [(region, *self._best_goal(index, position, ~self.visit_covered[index], region))
                   for region in pending]
        region, goal, _ = max(choices, key=lambda item: item[2])
        self.switch_event[index] = self.active_region[index] != region
        self._set_goal(index, region, goal)

    def _set_goal(self, index, region, goal):
        """Lock one safe candidate and make failure explicit without completing or skipping its region."""
        self.active_region[index], self.goal[index] = region, goal
        self.goal_age_s[index] = self.reached_hold_s[index] = 0
        status = "travelling" if goal >= 0 else "no_valid_view"
        self.visit_status[index, region] = self.status[index] = status

    def _complete_visit(self, index, region):
        """Freeze one completed visit and finish the task only when every selected visit completed."""
        self.visit_status[index, region] = "completed"
        self.visit_end_step[index, region] = self._last_steps[index]
        self.visit_completed_event[index] = True
        selected = [SEGMENT_REGIONS.index(name) for name in self.tasks[index].regions]
        if np.all(self.visit_status[index, selected] == "completed"):
            self.completed[index] = self.completed_event[index] = True
            self.status[index], self._task_reason[index] = "completed", "coverage_target_reached"
            self._task_end_step[index] = self._last_steps[index]
        else:
            self.status[index] = "region_completed"

    def guidance(self, phases, *, pointing=False):
        """Keep the last component aim during Hover; inactive rows never borrow a different episode's goal."""
        directions = np.zeros((len(self.goal), 3))
        points = np.zeros_like(directions)
        phases = np.asarray(phases)
        active = self.active & (self.goal >= 0) & ((phases == MissionPhase.INSPECT)
                                                 | (pointing & (phases == MissionPhase.HOVER)))
        if len(self.viewpoints):
            ids = np.maximum(self.goal, 0)
            directions[:] = self.viewpoints[ids] / self.cfg.standoff_m
            points[:] = self.aim_points[ids]
        return active, directions, points

    def telemetry(self, covered, steps):
        """Publish historical sample coverage and fresh visit progress as separately named measurements."""
        fractions = self.fractions(covered)
        result = {key: [] for key in SEGMENT_TELEMETRY_DEFAULTS}
        for i, task in enumerate(self.tasks):
            selected = [SEGMENT_REGIONS.index(name) for name in task.regions]
            region = self.active_region[i]  # Preserve the last visit for history after returning to Total NBV.
            observed = int(self.visit_covered[i, self.masks[region]].sum()) if region >= 0 else None
            values = {
                "inspection_mode": "segment_total_nbv" if self.active[i] else "total_nbv",
                "inspection_task_id": int(self.task_id[i]),
                "segment_planning_mode": task.planning_mode if self.task_id[i] else "",
                "selected_regions": "|".join(task.regions) if self.task_id[i] else "",
                "active_region": SEGMENT_REGIONS[region] if region >= 0 else "",
                "segment_completion_rule": task.completion_rule, "segment_coverage_target": task.coverage_target,
                "inspection_task_status": str(self.status[i]),
                "inspection_task_completed_event": bool(self.completed_event[i]),
                "region_switch_event": bool(self.switch_event[i]),
                "selected_sample_coverage": float(fractions[i, selected].mean()),
                "whole_sample_coverage": float(fractions[i].mean()), "observed_sample_count": int(covered[i].sum()),
                "total_sample_count": len(self.geometry.points), "coverage_as_of_step": int(steps[i]),
                **dict(zip(REGION_SAMPLE_COLUMNS, map(float, fractions[i]))),
                "inspection_task_semantics": TASK_SEMANTICS,
                "region_visit_id": int(self.visit_id[i, region]) if region >= 0 else 0,
                "region_visit_status": str(self.visit_status[i, region]) if region >= 0 else "",
                "region_visit_start_step": int(self.visit_start_step[i, region]) if region >= 0 else None,
                "region_visit_observed_count": observed,
                "region_visit_sample_count": int(self.counts[region]) if region >= 0 else None,
                "region_visit_coverage": float(observed / self.counts[region]) if region >= 0 else None,
                "region_visit_completed_event": bool(self.visit_completed_event[i]),
                "region_inspection_available": True,
            }
            for key, value in values.items():
                result[key].append(value)
        return result
