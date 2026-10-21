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
from autonomous.environment.flight_math import rotate_vectors_xyzw
from autonomous.environment.surface_survey import aim_camera_rotation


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
GOAL_DWELL_S = 2   # seconds within GOAL_REACHED_DISTANCE_M, in INSPECT, before a seen aim sample completes a view
MAX_ADAPTIVE_PASSES = 3
MAX_ADAPTIVE_VIEWS_PER_PASS = 24
MAX_RETRY_VIEWS = 4
MAX_NEARBY_SEARCHES = 32
MAX_NEARBY_AIMS = 24
MAX_NEARBY_VIEWS = 12
NEARBY_SHELL_ANGLE_DEG = 25
SHELL_SEARCH_DIRECTIONS = 256
MAX_INITIAL_SHELL_VIEWS = 96
MAX_SHELL_CHOICES_PER_SAMPLE = 4
FAILED_VIEW_POSITION_TOLERANCE_M = .25
FAILED_VIEW_AIM_TOLERANCE_DEG = 2.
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

Candidate count is independent of sample count. Verified clear witnesses seed the view set;
regional attitude guidance executes the same calibrated roll used by prediction. Only actual images
contribute to the shared survey ledger.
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
        initial_task = SegmentTask.from_config(cfg) if cfg.inspection_mode == "segment_total_nbv" else SegmentTask()
        self.tasks = [initial_task for _ in range(num_envs)]
        self.task_id = np.zeros(num_envs, dtype=int)
        self.active = np.zeros(num_envs, dtype=bool)
        self.goal = np.full(num_envs, -1, dtype=int)
        self.active_region = np.full(num_envs, -1, dtype=int)
        self.goal_age_s = np.zeros(num_envs)
        self.reached_hold_s = np.zeros(num_envs)
        self.goal_observed = np.zeros(num_envs, dtype=bool)
        self.goal_measured = np.zeros(num_envs, dtype=bool)
        self.goal_gained = np.zeros(num_envs, dtype=bool)
        self.goal_measurement_position = np.zeros((num_envs, 3))
        self.failed_views = [[] for _ in range(num_envs)]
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
        self._task_end_reason = np.full(num_envs, "", dtype=object)
        self._visit_reason = np.full(self.visit_id.shape, "", dtype=object)
        self._last_steps = np.zeros(num_envs, dtype=int)
        self.region_selection_step = np.full(num_envs, -1, dtype=int)
        self.repair_pass = np.zeros(self.visit_id.shape, dtype=int)
        self.retries_used = np.zeros(self.visit_id.shape, dtype=int)
        self.nearby_searches = np.zeros(self.visit_id.shape, dtype=int)
        self._completion_views = [[None for _ in SEGMENT_REGIONS] for _ in range(num_envs)]
        self._history = [[] for _ in range(num_envs)]
        self.visibility_cache = {}
        self.rotation_cache = {}
        self.shell_positions = tuple(self._distributed_shell_positions(i) for i in range(MAX_ADAPTIVE_PASSES + 1))
        self._build_candidates()
        self.candidate_visibility = {}
        self.candidate_revision = 1
        self.attempted = np.zeros((num_envs, len(self.viewpoints)), dtype=bool)
        self.retried = np.zeros_like(self.attempted)
        self.reset(range(num_envs))

    def _build_candidates(self):
        """Use verified outer-surface witnesses, or normal seeds for geometry without a witness contract."""
        g = self.geometry
        if "inspection_witnesses" in g.provenance:
            self._build_witness_candidates(g.provenance["inspection_witnesses"])
            return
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
                    points.append(point)
                    aim.append(g.points[sample])
                    regions.append(region)
                    samples.append(sample)
        points, aim = np.asarray(points).reshape(-1, 3), np.asarray(aim).reshape(-1, 3)
        clear = g.visibility.clear(points, aim) if len(points) else np.zeros(0, dtype=bool)
        self.viewpoints, self.aim_points = points[clear], aim[clear]
        self.candidate_regions = np.asarray(regions, dtype=int)[clear]
        self.candidate_samples = np.asarray(samples, dtype=int)[clear]

    def _build_witness_candidates(self, witnesses):
        """Keep every sample's verified camera available, without the normal-seed view limit.

        A shared camera can serve more than one family. Each family receives its own candidate so task
        scoring and reached-visible completion retain their regional ownership. Witnesses predict only;
        no entry in either coverage ledger is changed here.
        """
        positions = np.asarray(witnesses.get("positions_m"), dtype=float)
        aims = np.asarray(witnesses.get("aim_points_m"), dtype=float)
        rotations = np.asarray(witnesses.get("body_rotations"), dtype=float)
        mapping = np.asarray(witnesses.get("sample_view_ids"))
        count = len(positions) if positions.ndim == 2 else 0
        if (not count or positions.shape != (count, 3) or aims.shape != positions.shape
                or rotations.shape != (count, 3, 3) or mapping.shape != (len(self.geometry.points),)
                or mapping.dtype.kind not in "iu" or np.any(mapping < 0) or np.any(mapping >= count)
                or not all(np.isfinite(a).all() for a in (positions, aims, rotations))
                or not np.allclose(np.linalg.norm(positions, axis=1), self.cfg.standoff_m, atol=1e-6)
                or not np.isclose(witnesses.get("standoff_m", np.nan), self.cfg.standoff_m)
                or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-6)
                or not np.allclose(np.linalg.det(rotations), 1, atol=1e-6)):
            raise ValueError("Regional inspection witnesses must match every sample and the safe inspection shell")
        for view in np.unique(mapping):
            optical_up = (rotations[view] @ self.geometry.camera_rotation)[:, 1]
            executable = aim_camera_rotation(self.geometry, positions[view], aims[view], up=optical_up)
            if not np.allclose(executable, rotations[view], atol=1e-6, rtol=0):
                raise ValueError("Regional camera witness rotation must match its calibrated optical aim")
        points, targets, regions, samples = [], [], [], []
        for region in range(len(SEGMENT_REGIONS)):
            region_ids = np.flatnonzero(self.masks[region])
            for view in np.unique(mapping[region_ids]):
                assigned = region_ids[mapping[region_ids] == view]
                visible = self.geometry.visible_samples(positions[view], rotations[view], region_ids)
                if not visible[assigned].all():
                    raise ValueError("Regional camera witness does not clearly observe its assigned surface samples")
                # The completion target must be one of this view's actually visible regional samples.
                target = assigned[np.argmin(np.linalg.norm(self.geometry.points[assigned] - aims[view], axis=1))]
                candidate = len(points)
                points.append(positions[view])
                targets.append(aims[view])
                regions.append(region)
                samples.append(target)
                self.rotation_cache[candidate] = rotations[view].copy()
                self.visibility_cache[candidate] = visible
        self.viewpoints, self.aim_points = np.asarray(points), np.asarray(targets)
        self.candidate_regions, self.candidate_samples = np.asarray(regions), np.asarray(samples)

    def _augment_candidates(self, regions):
        """Supplement normal seeds with distributed shell cameras aimed at unrepresented samples."""
        for name in regions:
            if name in self.candidate_visibility:
                continue
            region = SEGMENT_REGIONS.index(name)
            union = np.zeros(len(self.geometry.points), dtype=bool)
            for candidate in np.flatnonzero(self.candidate_regions == region):
                union |= self._predicted_visibility(candidate)
            before = len(self.viewpoints)
            self._search_shell_candidates(region, self.masks[region] & ~union, 0, MAX_INITIAL_SHELL_VIEWS)
            self._refresh_candidates(region, before)

    def _distributed_shell_positions(self, pass_index):
        """Freeze equal-area shell sites once, with different azimuths for finite repair passes."""
        index = np.arange(SHELL_SEARCH_DIRECTIONS)
        z = 1 - 2 * (index + .5) / SHELL_SEARCH_DIRECTIONS
        azimuth = index * math.pi * (3 - math.sqrt(5)) + pass_index * math.pi / math.sqrt(2)
        radius = np.sqrt(1 - z * z)
        directions = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
        # Alternating hemispheres avoids spending the per-target view budget on one polar cap.
        order = np.column_stack((index[:len(index) // 2], index[:len(index) // 2] + len(index) // 2)).ravel()
        directions = directions[order]
        if pass_index == 0:
            directions = np.vstack((np.eye(3), -np.eye(3), directions))
        return directions * self.cfg.standoff_m

    def _search_shell_candidates(self, region, objective, pass_index, max_views, position=None, index=None):
        """Find actual clear, optically valid poses over the whole shell for remaining samples.

        Each bounded pass targets every still-needed sample until its new-view budget is exhausted.
        Full-region visibility is evaluated for at most four valid choices per target. All acceptance
        uses SurveyGeometry.visible_samples; predictions never modify either observation ledger.
        """
        g = self.geometry
        positions = self.shell_positions[pass_index]
        region_ids = np.flatnonzero(self.masks[region])
        union = np.zeros(len(g.points), dtype=bool)
        before = len(self.viewpoints)
        for sample in np.flatnonzero(self.masks[region] & objective):
            if len(self.viewpoints) - before >= max_views:
                break
            if union[sample]:
                continue
            rotations = np.array([self._view_rotation(point, g.points[sample]) for point in positions])
            origins = positions + rotations @ g.camera_offset_m
            clear = g.visibility.clear(origins, np.broadcast_to(g.points[sample], origins.shape))
            choices = np.flatnonzero(clear)
            if position is not None:
                choices = choices[np.argsort(np.linalg.norm(positions[choices] - position, axis=1), kind="stable")]
            best, best_measured, best_gain, valid_count = -1, None, -1, 0
            for choice in choices:
                same_target = self.candidate_samples == sample
                if np.any(np.linalg.norm(self.viewpoints[same_target] - positions[choice], axis=1) < 1e-6):
                    continue
                if not g.visible_samples(positions[choice], rotations[choice], np.array([sample]))[sample]:
                    continue
                measured = g.visible_samples(positions[choice], rotations[choice], region_ids)
                if index is not None and self._failed_view(
                        index, region, positions[choice], g.points[sample], measured, objective):
                    continue
                gain = int(np.count_nonzero(measured & objective & ~union))
                if gain > best_gain:
                    best, best_measured, best_gain = int(choice), measured, gain
                valid_count += 1
                if valid_count >= MAX_SHELL_CHOICES_PER_SAMPLE:
                    break
            if best < 0:
                continue
            candidate = len(self.viewpoints)
            self.viewpoints = np.vstack((self.viewpoints, positions[best]))
            self.aim_points = np.vstack((self.aim_points, g.points[sample]))
            self.candidate_regions = np.append(self.candidate_regions, region)
            self.candidate_samples = np.append(self.candidate_samples, sample)
            self.visibility_cache[candidate] = best_measured
            union |= best_measured

    def _refresh_candidates(self, region, before):
        """Preserve candidate IDs and every episode's attempts while refreshing the prediction diagnostic."""
        added = len(self.viewpoints) - before
        if added:
            self.attempted = np.pad(self.attempted, ((0, 0), (0, added)), constant_values=False)
            self.retried = np.pad(self.retried, ((0, 0), (0, added)), constant_values=False)
        union = np.zeros(len(self.geometry.points), dtype=bool)
        candidates = np.flatnonzero(self.candidate_regions == region)
        for candidate in candidates:
            union |= self._predicted_visibility(candidate)
        self.candidate_visibility[SEGMENT_REGIONS[region]] = {
            "candidate_count": int(len(candidates)),
            "predicted_reachable_count": int(np.count_nonzero(union & self.masks[region])),
            "sample_count": int(self.counts[region]),
        }
        self.candidate_revision += 1

    @staticmethod
    def _oblique_directions(normal, double_sided, *, angles=(30, 55, 70), azimuth_count=12,
                            phase=0., include_normal=True):
        """Sample deterministic cones about a surface normal or the vehicle's shell radial direction."""
        axis = np.array([0., 0., 1.]) if abs(normal[2]) < .9 else np.array([0., 1., 0.])
        tangent = np.cross(normal, axis)
        tangent /= np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        directions = [normal] if include_normal else []
        for angle in angles:
            cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            for azimuth in phase + np.arange(azimuth_count) * (2 * math.pi / azimuth_count):
                directions.append(cosine * normal + sine * (math.cos(azimuth) * tangent
                                                           + math.sin(azimuth) * bitangent))
        directions = np.array(directions)
        return np.concatenate((directions, -directions)) if double_sided else directions

    def _repair_candidates(self, index, position, region, objective):
        """Append a finite new shell grid for the actual remaining objective, without resetting sample IDs."""
        self.repair_pass[index, region] += 1
        before = len(self.viewpoints)
        self._search_shell_candidates(region, objective, int(self.repair_pass[index, region]),
                                      MAX_ADAPTIVE_VIEWS_PER_PASS, position, index)
        if len(self.viewpoints) > before:
            self._refresh_candidates(region, before)

    def _recover_goal(self, index, position, region, *, finishing=False):
        """Try finite new whole-shell poses and useful retries before reporting search exhaustion."""
        objective = self.masks[region] if finishing else ~self.visit_covered[index]
        while self.repair_pass[index, region] < MAX_ADAPTIVE_PASSES:
            self._repair_candidates(index, position, region, objective)
            goal, score = self._best_goal(index, position, objective, region, require_target=finishing)
            if goal >= 0:
                return goal, score
        if self.retries_used[index, region] < MAX_RETRY_VIEWS:
            eligible = self.attempted[index] & ~self.retried[index] & (self.candidate_regions == region)
            goal, score = self._best_goal(index, position, objective, region, require_target=finishing,
                                         eligible=eligible)
            if goal >= 0:
                self.retried[index, goal] = True
                self.retries_used[index, region] += 1
                self.attempted[index, goal] = False
                return goal, score
        return -1, -np.inf

    def _nearby_candidates(self, index, position, region, objective):
        """Aim from the current shell direction and nearby arcs, independently of surface normals.

        The configured surface visibility profile owns optical validity, not a mandated flight direction.
        Search is bounded per visit and per call. Candidates only predict visibility; observations,
        the safe shell, the sample population and the completion threshold remain unchanged.
        """
        if self.nearby_searches[index, region] >= MAX_NEARBY_SEARCHES:
            return
        radius = np.linalg.norm(position)
        if not np.isfinite(radius) or radius < 1e-9:
            return
        self.nearby_searches[index, region] += 1
        ids = np.flatnonzero(self.masks[region] & objective)
        if not len(ids):
            return
        # Mix distributed surface targets with nearby targets; never truncate to one mesh's first rows.
        if len(ids) > MAX_NEARBY_AIMS:
            count = MAX_NEARBY_AIMS // 2
            distributed = ids[np.linspace(0, len(ids) - 1, count, dtype=int)]
            nearest = ids[np.argsort(np.linalg.norm(self.geometry.points[ids] - position, axis=1),
                                     kind="stable")[:count]]
            ids = np.unique(np.concatenate((distributed, nearest)))
        directions = self._oblique_directions(position / radius, False,
                                              angles=(10, NEARBY_SHELL_ANGLE_DEG), azimuth_count=6)
        before = len(self.viewpoints)
        region_ids = np.flatnonzero(self.masks[region])
        for site, point in enumerate(directions * self.cfg.standoff_m):
            measured_here = np.zeros(len(self.geometry.points), dtype=bool)
            views_here = 0
            rotations = np.array([self._view_rotation(point, self.geometry.points[sample]) for sample in ids])
            origins = point + rotations @ self.geometry.camera_offset_m
            # Batch the cheap aim-ray rejection before evaluating full calibrated camera views.
            clear = self.geometry.visibility.clear(origins, self.geometry.points[ids])
            for target in np.flatnonzero(clear):
                sample = ids[target]
                if measured_here[sample]:
                    continue
                same_target = np.flatnonzero(self.candidate_samples == sample)
                matches = same_target[np.linalg.norm(self.viewpoints[same_target] - point, axis=1) < 1e-6]
                if len(matches):
                    candidate = int(matches[0])
                    if self.attempted[index, candidate]:
                        continue
                    measured = self._predicted_visibility(candidate)
                else:
                    rotation = rotations[target]
                    if not self.geometry.visible_samples(point, rotation, np.array([sample]))[sample]:
                        continue
                    measured = self.geometry.visible_samples(point, rotation, region_ids)
                    candidate = len(self.viewpoints)
                if not np.any(measured & objective & self.masks[region]):
                    continue
                if self._failed_view(index, region, point, self.geometry.points[sample], measured, objective):
                    continue
                if candidate == len(self.viewpoints):
                    self.viewpoints = np.vstack((self.viewpoints, point))
                    self.aim_points = np.vstack((self.aim_points, self.geometry.points[sample]))
                    self.candidate_regions = np.append(self.candidate_regions, region)
                    self.candidate_samples = np.append(self.candidate_samples, sample)
                    self.visibility_cache[candidate] = measured
                measured_here |= measured
                views_here += 1
                if views_here >= 2 or len(self.viewpoints) - before >= MAX_NEARBY_VIEWS:
                    break
            # A useful current-position view needs pointing, not a flight to a remote normal seed.
            if (site == 0 and views_here) or len(self.viewpoints) - before >= MAX_NEARBY_VIEWS:
                break
        added = len(self.viewpoints) - before
        if added:
            self._refresh_candidates(region, before)

    def _choose_goal(self, index, position, region, *, finishing=False):
        """Consider nearby valid views on every replan, then use the existing wider search if needed."""
        objective = self.masks[region] if finishing else ~self.visit_covered[index]
        self._nearby_candidates(index, position, region, objective)
        goal, score = self._best_goal(index, position, objective, region, require_target=finishing)
        if goal < 0:
            goal, score = self._recover_goal(index, position, region, finishing=finishing)
        return goal, score

    def reset(self, indices):
        """Clear selected episode histories; Total starts dormant and Segment starts its first fresh task."""
        for i in indices:
            self.tasks[i] = (SegmentTask.from_config(self.cfg) if self.cfg.inspection_mode == "segment_total_nbv"
                             else SegmentTask())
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
        self._augment_candidates(task.regions)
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
            self.status[index] = self._task_end_reason[index] = reason
            if not self._task_reason[index]:
                self._task_reason[index] = reason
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
        self.goal_observed[index] = False
        self.goal_measured[index] = self.goal_gained[index] = False
        self.goal_measurement_position[index] = 0
        self.failed_views[index].clear()
        self.completed[index] = self.completed_event[index] = self.switch_event[index] = False
        self.visit_completed_event[index] = False
        self.attempted[index] = False
        self.retried[index] = False
        self.repair_pass[index] = self.retries_used[index] = 0
        self.nearby_searches[index] = 0
        self.region_selection_step[index] = -1
        self._completion_views[index] = [None for _ in SEGMENT_REGIONS]
        self.status[index] = "inactive"
        self.visit_covered[index] = False
        self.visit_id[index] = 0
        self.visit_status[index] = "unselected"
        self.visit_start_step[index] = self.visit_observation_start_step[index] = self.visit_end_step[index] = -1
        self._task_start_step[index] = 0
        self._task_end_step[index] = -1
        self._task_reason[index] = ""
        self._task_end_reason[index] = ""
        self._visit_reason[index] = ""

    def _task_snapshot(self, index):
        """Describe every selected visit using fixed sample counts, without retaining mutable array aliases."""
        task, visits = self.tasks[index], []
        for name in task.regions:
            region = SEGMENT_REGIONS.index(name)
            observed = int(self.visit_covered[index, self.masks[region]].sum())
            visits.append({
                "region": name, "region_visit_id": int(self.visit_id[index, region]),
                "status": str(self.visit_status[index, region]),
                "reason": str(self._visit_reason[index, region]),
                "start_step": int(self.visit_start_step[index, region]),
                "end_step": (int(self.visit_end_step[index, region])
                             if self.visit_end_step[index, region] >= 0 else None),
                "observation_start_step": (int(self.visit_observation_start_step[index, region])
                                           if self.visit_observation_start_step[index, region] >= 0 else None),
                "observed_count": observed, "sample_count": int(self.counts[region]),
                "coverage": float(observed / self.counts[region]),
                "completion_view": self._completion_views[index][region],
                "adaptive_passes": int(self.repair_pass[index, region]),
                "retried_views": int(self.retries_used[index, region]),
                "nearby_searches": int(self.nearby_searches[index, region]),
                "failed_views": sum(view["region"] == region for view in self.failed_views[index]),
            })
        return {"inspection_task_id": int(self.task_id[index]), "inspection_task_semantics": TASK_SEMANTICS,
                "completion_view_rule": "reached_visible_target_v1",
                "selected_regions": list(task.regions), "segment_planning_mode": task.planning_mode,
                "segment_completion_rule": task.completion_rule, "segment_coverage_target": task.coverage_target,
                "status": str(self.status[index]), "reason": str(self._task_reason[index]),
                "end_reason": str(self._task_end_reason[index]),
                "candidate_visibility": {name: self.candidate_visibility[name] for name in task.regions},
                "start_step": int(self._task_start_step[index]),
                "end_step": int(self._task_end_step[index]) if self._task_end_step[index] >= 0 else None,
                "visits": visits}

    def requested_samples(self):
        """Reobserve missing visit samples and the current aim point, including already covered targets."""
        requested = np.zeros_like(self.visit_covered)
        for i, region in enumerate(self.active_region):
            if self.active[i] and region >= 0 and self.goal[i] >= 0:
                if not self.completed[i] and self.visit_status[i, region] != "completed":
                    requested[i] = self.masks[region] & ~self.visit_covered[i]
                # Completed tasks keep their aim visible when returning from an interruption or Abort.
                requested[i, self.candidate_samples[self.goal[i]]] = True
        return requested

    def fractions(self, covered):
        """Count distinct stable samples, with each component retaining its full denominator."""
        return np.asarray(covered, dtype=float) @ self.masks.T / self.counts

    def _predicted_visibility(self, candidate):
        """Cache view geometry only; prediction never contributes an observed sample."""
        if candidate not in self.visibility_cache:
            body_rotation = self._candidate_rotation(candidate)
            ids = np.flatnonzero(self.masks[self.candidate_regions[candidate]])
            self.visibility_cache[candidate] = self.geometry.visible_samples(self.viewpoints[candidate],
                                                                             body_rotation, ids)
        return self.visibility_cache[candidate]

    def _candidate_rotation(self, candidate):
        """Keep each selected view's optical roll fixed for prediction and regional attitude guidance."""
        if candidate not in self.rotation_cache:
            self.rotation_cache[candidate] = self._view_rotation(self.viewpoints[candidate], self.aim_points[candidate])
        return self.rotation_cache[candidate]

    def _view_rotation(self, position, aim):
        """Use the same calibrated optical-centre aiming as outer-surface witnesses and execution."""
        return aim_camera_rotation(self.geometry, position, aim)

    def _best_goal(self, index, position, uncovered, region, *, require_target=False, eligible=None):
        """Score coverage still needed for this visit against transfer and pointing change."""
        objective = self.masks[region]
        required = math.ceil(self.tasks[index].coverage_target * self.counts[region])
        remaining = max(1, required - np.count_nonzero(self.visit_covered[index] & objective))
        eligible = ~self.attempted[index] if eligible is None else eligible
        candidates = np.flatnonzero(eligible & (self.candidate_regions == region))
        best, best_score = -1, -np.inf
        direction = position / max(np.linalg.norm(position), 1e-9)
        current_aim = self.aim_points[self.goal[index]] if self.goal[index] >= 0 else np.zeros(3)
        pointing = current_aim - position
        pointing /= max(np.linalg.norm(pointing), 1e-9)
        for candidate in candidates:
            predicted = self._predicted_visibility(candidate)
            if require_target and not predicted[self.candidate_samples[candidate]]:
                continue
            if self._failed_view(index, region, self.viewpoints[candidate], self.aim_points[candidate],
                                 predicted, uncovered):
                continue
            new_samples = predicted & uncovered & objective
            if not np.any(new_samples):  # zero-gain poses cannot win through short travel
                continue
            # Once only one sample is missing, a distant four-point view has no extra completion benefit.
            # The cap affects ranking only; actual observations still record every distinct visible sample.
            gain = min(np.count_nonzero(new_samples), remaining) / self.counts[region]
            cosine = np.clip(self.viewpoints[candidate] @ direction / self.cfg.standoff_m, -1, 1)
            travel_m = self.cfg.standoff_m * math.acos(cosine)
            desired_pointing = self.aim_points[candidate] - self.viewpoints[candidate]
            desired_pointing /= max(np.linalg.norm(desired_pointing), 1e-9)
            turn = math.acos(np.clip(pointing @ desired_pointing, -1, 1))
            # Equivalent transfer cost makes a nearby one-point view compete with a useful distant view.
            # Turning is a smaller cost than moving around the shell; zero-gain views remain ineligible.
            cost = travel_m + .25 * self.cfg.standoff_m * turn
            score = gain / (1 + self.cfg.nbv_travel_weight * cost)
            if score > best_score:
                best, best_score = candidate, score
        return best, best_score

    def _failed_view(self, index, region, position, aim, predicted, objective):
        """Reject a measured zero-progress pose only when it repeats the same unfulfilled prediction.

        The rejection belongs to this visit. A different position, a materially different aim, or any
        newly predicted sample outside the failed prediction remains eligible for an actual observation.
        """
        useful = predicted & objective & self.masks[region]
        if not useful.any():
            return False
        direction = aim - position
        direction /= max(np.linalg.norm(direction), 1e-9)
        cosine_limit = math.cos(math.radians(FAILED_VIEW_AIM_TOLERANCE_DEG))
        for failed in self.failed_views[index]:
            if failed["region"] != region:
                continue
            if np.linalg.norm(position - failed["position"]) > FAILED_VIEW_POSITION_TOLERANCE_M:
                continue
            if direction @ failed["direction"] < cosine_limit:
                continue
            if not np.any(useful & ~failed["predicted"]):
                return True
        return False

    def update(self, positions, phases, covered, observed=None, *, steps=None, completion_allowed=None, measured=None):
        """Count valid current-region views in transit, then finish at a reached, visibly aimed part view.

        The selection step never consumes its input observation: that image belonged to the previous goal.
        Coverage alone cannot stop the vehicle away from the part. A completed visit is published for one
        update before selecting the next region; pending regions never borrow incidental observations.
        """
        positions, phases = np.asarray(positions), np.asarray(phases)
        completion_allowed = (np.ones(len(positions), dtype=bool) if completion_allowed is None else
                              np.broadcast_to(np.asarray(completion_allowed, dtype=bool), (len(positions),)))
        observed = np.zeros_like(self.visit_covered) if observed is None else np.asarray(observed, dtype=bool)
        if observed.shape != self.visit_covered.shape or np.shape(covered) != self.visit_covered.shape:
            raise ValueError("Observed and cumulative masks must match the planner sample geometry")
        measured = (observed.any(axis=1) if measured is None else
                    np.broadcast_to(np.asarray(measured, dtype=bool), (len(positions),)))
        previous_steps = self._last_steps.copy()
        self._last_steps = (self._last_steps + 1 if steps is None else
                            np.broadcast_to(np.asarray(steps, dtype=int), self._last_steps.shape).copy())
        measured = measured & (self._last_steps > previous_steps)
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
            if self._last_steps[i] <= max(self._task_start_step[i], self.region_selection_step[i]):
                continue
            reached = np.linalg.norm(position - self.viewpoints[goal]) <= GOAL_REACHED_DISTANCE_M
            visible = observed[i] & self.masks[region]
            gained = np.any(visible & ~self.visit_covered[i])
            if reached and measured[i]:
                self.goal_measured[i] = True
                self.goal_gained[i] |= gained
                self.goal_measurement_position[i] = position
            self.goal_observed[i] |= reached and observed[i, self.candidate_samples[goal]]
            if visible.any():
                if self.visit_observation_start_step[i, region] < 0:
                    self.visit_observation_start_step[i, region] = self._last_steps[i]
                self.visit_covered[i] |= visible
                self.visit_status[i, region] = self.status[i] = "inspecting"
            fraction = self.visit_covered[i, self.masks[region]].sum() / self.counts[region]
            finishing = fraction + 1e-12 >= self.tasks[i].coverage_target
            if finishing:
                self.visit_status[i, region] = self.status[i] = "finishing"
                if completion_allowed[i] and reached and observed[i, self.candidate_samples[goal]]:
                    self._complete_visit(i, region, position)
                    continue
            if phases[i] == MissionPhase.INSPECT:
                self.goal_age_s[i] += self.cfg.dt_s
                self.reached_hold_s[i] = self.reached_hold_s[i] + self.cfg.dt_s if reached else 0
                exhausted = (not finishing and gained and not np.any(
                    self._predicted_visibility(goal) & self.masks[region] & ~self.visit_covered[i]))
                photographed = self.reached_hold_s[i] >= GOAL_DWELL_S and self.goal_observed[i]
                if not exhausted and not photographed and self.goal_age_s[i] < GOAL_TIMEOUT_S:
                    continue
                if (self.goal_age_s[i] >= GOAL_TIMEOUT_S and reached and self.goal_measured[i]
                        and not self.goal_gained[i]):
                    # A failed prediction is not a failed sample. Avoid the same physical view competing
                    # again through a new candidate ID, tiny position drift, or a neighbouring aim point.
                    failed_position = self.goal_measurement_position[i].copy()
                    direction = self.aim_points[goal] - failed_position
                    direction /= max(np.linalg.norm(direction), 1e-9)
                    self.failed_views[i].append({"region": int(region), "position": failed_position,
                                                 "direction": direction,
                                                 "predicted": self._predicted_visibility(goal).copy()})
                self.attempted[i, goal] = True
                next_goal, _ = self._choose_goal(i, position, region, finishing=finishing)
                self._set_goal(i, region, next_goal)

    def _select_region(self, index, position):
        """Choose the next required visit by useful visibility and travel, without historical skipping."""
        pending = [SEGMENT_REGIONS.index(name) for name in self.tasks[index].regions
                   if self.visit_status[index, SEGMENT_REGIONS.index(name)] != "completed"]
        choices = []
        for region in pending:
            objective = ~self.visit_covered[index]
            self._nearby_candidates(index, position, region, objective)
            choices.append((region, *self._best_goal(index, position, objective, region)))
        region, goal, _ = max(choices, key=lambda item: item[2])
        if goal < 0:
            # Do not spend repair budgets on inaccessible pending parts while another part has a view.
            choices = [(region, *self._recover_goal(index, position, region)) for region in pending]
            region, goal, _ = max(choices, key=lambda item: item[2])
        self.switch_event[index] = self.active_region[index] != region
        self.region_selection_step[index] = self._last_steps[index]
        self._set_goal(index, region, goal)

    def _set_goal(self, index, region, goal):
        """Lock one safe candidate and make failure explicit without completing or skipping its region."""
        self.active_region[index], self.goal[index] = region, goal
        self.goal_age_s[index] = self.reached_hold_s[index] = 0
        self.goal_observed[index] = False
        self.goal_measured[index] = self.goal_gained[index] = False
        self.goal_measurement_position[index] = 0
        status = "travelling" if goal >= 0 else "no_valid_view"
        fraction = self.visit_covered[index, self.masks[region]].sum() / self.counts[region]
        if goal >= 0 and fraction + 1e-12 >= self.tasks[index].coverage_target:
            status = "finishing"
        self.visit_status[index, region] = self.status[index] = status
        if goal < 0:
            self._task_reason[index] = self._visit_reason[index, region] = "no_valid_view"

    def _complete_visit(self, index, region, position):
        """Freeze measured coverage and its reached visible view before publishing completion."""
        goal = int(self.goal[index])
        self._completion_views[index][region] = {
            "step": int(self._last_steps[index]), "candidate_index": goal,
            "target_sample_index": int(self.candidate_samples[goal]),
            "distance_m": float(np.linalg.norm(position - self.viewpoints[goal])), "target_visible": True,
        }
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

    def attitude_guidance(self, positions, phases, current_quaternions=None):
        """Keep calibrated candidate roll, using actual camera up only near its pointing singularity.

        A fixed world up parallel to the sightline makes the mounting-offset solver ill-conditioned.
        Inside that small pole cap, a smooth bounded roll correction starts from the real camera's up.
        Normal views retain the original solver input, including the exact verified candidate endpoint.
        There is no extra attitude history; only actual observations contribute coverage.
        """
        active, _, aims = self.guidance(phases, pointing=True)
        positions = np.asarray(positions, dtype=float)
        rotations = np.repeat(np.eye(3)[None], len(active), axis=0)
        for index in np.flatnonzero(active):
            goal = int(self.goal[index])
            goal_rotation = self._candidate_rotation(goal)
            optical_up = (goal_rotation @ self.geometry.camera_rotation)[:, 1]
            forward = aims[index] - positions[index]
            distance = np.linalg.norm(forward)
            if not np.isfinite(distance) or distance < 1e-9:
                raise ValueError("Camera target must differ from a finite body position")
            forward /= distance
            parallel = float(optical_up @ forward)
            projected = optical_up - parallel * forward
            sine = np.linalg.norm(projected)
            if sine < .1:
                if current_quaternions is None:
                    raise ValueError("Regional pole guidance requires the current body attitude")
                quaternions = np.asarray(current_quaternions, dtype=float)
                if quaternions.shape != (len(active), 4):
                    raise ValueError("Regional pole guidance requires one body quaternion per environment")
                quaternion = quaternions[index]
                if (not np.isfinite(quaternion).all()
                        or not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-6)):
                    raise ValueError("Regional pole guidance requires a finite unit body quaternion")
                actual_up = rotate_vectors_xyzw(quaternion[None], self.geometry.camera_rotation[:, 1][None])[0]
                actual_up -= forward * (actual_up @ forward)
                if np.linalg.norm(actual_up) < 1e-6:
                    actual_right = rotate_vectors_xyzw(
                        quaternion[None], self.geometry.camera_rotation[:, 0][None])[0]
                    actual_up = np.cross(actual_right, forward)
                actual_up /= np.linalg.norm(actual_up)
                # The correction vanishes at the pole and recovers the original up at the cap edge.
                blend = min(sine / .1, 1.)
                blend = blend * blend * (3 - 2 * blend)
                roll = 0. if sine < 1e-12 else math.atan2(
                    forward @ np.cross(actual_up, projected), actual_up @ projected)
                roll *= blend
                plane_up = actual_up * math.cos(roll) + np.cross(forward, actual_up) * math.sin(roll)
                parallel *= blend
                optical_up = plane_up * math.sqrt(max(0., 1 - parallel * parallel)) + parallel * forward
            rotations[index] = aim_camera_rotation(self.geometry, positions[index], aims[index], up=optical_up)
        return active, rotations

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
