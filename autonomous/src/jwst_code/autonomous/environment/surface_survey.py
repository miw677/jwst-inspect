"""Geometric regional coverage and safe-shell survey goals, independent of USD and the renderer.

Coverage estimates the area seen in a deterministic surface sample. It is not image recognition or proof
of illumination. All labelled surface area stays in the denominator, including hidden internal surfaces.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from autonomous.environment.definitions import MissionPhase


REGIONS = ("mirror", "sunshield")
REGION_COLUMNS = tuple(f"{name}_coverage_fraction" for name in REGIONS)
# Optical validity and goal timing have one owner for scalar and tensor execution.
INCIDENCE_MAX_DEG = 75
MAXIMUM_SURFACE_M_PER_PIXEL = .02
MEASUREMENT_PERIOD_S = 1.0
MINIMUM_CAMERA_DEPTH_M = .01
GOAL_REACHED_DISTANCE_M = 1.0
GOAL_MINIMUM_HOLD_S = 1.0
GOAL_TIMEOUT_S = 120
GOAL_TRAVEL_WEIGHT = .1


class TriangleVisibility:
    """Static triangle BVH; rays stop just before the sampled surface to avoid counting self-intersections."""

    def __init__(self, triangles):
        self.triangles = np.asarray(triangles, dtype=np.float64)
        if self.triangles.ndim != 3 or self.triangles.shape[1:] != (3, 3):
            raise ValueError("Triangles must have shape (T, 3, 3)")
        if not len(self.triangles) or not np.isfinite(self.triangles).all():
            raise ValueError("Surface geometry must be finite and nonempty")
        self.nodes = []
        centers = self.triangles.mean(axis=1)

        def build(ids):
            points = self.triangles[ids]
            low, high = points.min(axis=(0, 1)), points.max(axis=(0, 1))
            node = len(self.nodes)
            self.nodes.append(None)
            if len(ids) <= 24:
                self.nodes[node] = (low, high, ids, None)
            else:
                axis = np.argmax(np.ptp(centers[ids], axis=0))
                order = np.argpartition(centers[ids, axis], len(ids) // 2)
                left, right = np.split(ids[order], [len(ids) // 2])
                self.nodes[node] = (low, high, build(left), build(right))
            return node

        build(np.arange(len(self.triangles)))

    def clear(self, origins, targets):
        """Return one unobstructed-segment flag per origin/target pair, using two-sided occluders."""
        targets = np.atleast_2d(targets)
        origins = np.broadcast_to(origins, targets.shape)
        result = np.ones(len(targets), dtype=bool)
        delta = targets - origins
        lengths = np.linalg.norm(delta, axis=1)
        result &= lengths > 1e-5
        directions = delta / np.maximum(lengths[:, None], 1e-9)
        parallel = np.abs(directions) <= 1e-14
        inverse = np.divide(1, directions, out=np.zeros_like(directions), where=~parallel)
        stack = [(0, np.flatnonzero(result))]
        while stack:
            node, ids = stack.pop()
            ids = ids[result[ids]]
            if not len(ids):
                continue
            low, high, left, right = self.nodes[node]
            origin, inv, par = origins[ids], inverse[ids], parallel[ids]
            a, b = (low - origin) * inv, (high - origin) * inv
            near = np.where(par, -np.inf, np.minimum(a, b)).max(axis=1)
            far = np.where(par, np.inf, np.maximum(a, b)).min(axis=1)
            outside = np.any(par & ((origin < low) | (origin > high)), axis=1)
            ids = ids[~outside & (np.maximum(0, near) <= np.minimum(lengths[ids] - 1e-5, far))]
            if not len(ids):
                continue
            if right is not None:
                stack.extend(((left, ids), (right, ids)))
                continue
            tri = self.triangles[left]
            edge1, edge2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            cross = np.cross(directions[ids, None, :], edge2[None])
            determinant = np.einsum("tj,rtj->rt", edge1, cross)
            valid = np.abs(determinant) > 1e-12
            inverse_det = np.divide(1, determinant, out=np.zeros_like(determinant), where=valid)
            offset = origins[ids, None, :] - tri[None, :, 0, :]
            u = np.einsum("rtj,rtj->rt", offset, cross) * inverse_det
            q = np.cross(offset, edge1[None])
            v = np.einsum("rtj,rj->rt", q, directions[ids]) * inverse_det
            distance = np.einsum("tj,rtj->rt", edge2, q) * inverse_det
            hits = (valid & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
                    & (distance > 1e-5) & (distance < lengths[ids, None] - 1e-5))
            result[ids[np.any(hits, axis=1)]] = False
        return result


@dataclass
class SurveyGeometry:
    """Target-local metres, optical camera-to-body rotation and fixed sample/occlusion evidence."""

    points: np.ndarray
    normals: np.ndarray
    region: np.ndarray
    weights_m2: np.ndarray
    double_sided: np.ndarray
    visibility: TriangleVisibility
    camera_rotation: np.ndarray
    camera_offset_m: np.ndarray
    tan_half_fov: np.ndarray
    focal_pixels: np.ndarray
    provenance: dict

    @classmethod
    def from_triangles(cls, triangles, regions, double_sided, *, camera_rotation, camera_offset_m,
                       tan_half_fov, focal_pixels, provenance, samples_per_region=512):
        """Area-stratify current labelled triangles; sample both regions independently and reproducibly."""
        triangles = np.asarray(triangles, dtype=np.float64)
        regions = np.asarray(regions)
        rotation, offset = np.asarray(camera_rotation), np.asarray(camera_offset_m)
        fov, focal = np.asarray(tan_half_fov), np.asarray(focal_pixels)
        if (rotation.shape != (3, 3) or offset.shape != (3,) or fov.shape != (2,) or focal.shape != (2,)
                or not all(np.isfinite(a).all() for a in (rotation, offset, fov, focal))
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1) or np.any(fov <= 0) or np.any(focal <= 0)):
            raise ValueError("Invalid optical camera calibration")
        if type(samples_per_region) is not int or samples_per_region < 1 or not np.isin(regions, [-1, 0, 1]).all():
            raise ValueError("Invalid regional surface sampling configuration")
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        areas = np.linalg.norm(cross, axis=1) / 2
        if regions.shape != areas.shape or np.asarray(double_sided).shape != areas.shape:
            raise ValueError("Every triangle needs one region and sidedness entry")
        points, normals, labels, weights, sides, totals = [], [], [], [], [], {}
        rng = np.random.default_rng(23017)
        for region, name in enumerate(REGIONS):
            ids = np.flatnonzero((regions == region) & (areas > 1e-12))
            if not len(ids):
                raise ValueError(f"No usable labelled {name} surface triangles")
            cumulative = np.cumsum(areas[ids])
            totals[name] = float(cumulative[-1])
            selected = ids[np.searchsorted(cumulative, (np.arange(samples_per_region) + .5)
                                           * cumulative[-1] / samples_per_region)]
            uv = rng.random((samples_per_region, 2))
            root = np.sqrt(uv[:, 0])
            barycentric = np.column_stack((1 - root, root * (1 - uv[:, 1]), root * uv[:, 1]))
            points.append(np.einsum("ij,ijk->ik", barycentric, triangles[selected]))
            normals.append(cross[selected] / (2 * areas[selected, None]))
            labels.extend([region] * samples_per_region)
            weights.extend([cumulative[-1] / samples_per_region] * samples_per_region)
            sides.extend(np.asarray(double_sided)[selected])
        metadata = {**provenance, "schema": "jwst-surface-survey-v1", "samples_per_region": samples_per_region,
                    "sample_seed": 23017, "area_m2": totals, "denominator": "all labelled mesh surface area",
                    "incidence_max_deg": INCIDENCE_MAX_DEG,
                    "maximum_surface_m_per_pixel": MAXIMUM_SURFACE_M_PER_PIXEL,
                    "measurement_period_s": MEASUREMENT_PERIOD_S, "occlusion": "all target render triangles, two-sided",
                    "interpretation": "sampled geometric visibility; not photometric or perception validation"}
        return cls(np.concatenate(points), np.concatenate(normals), np.asarray(labels), np.asarray(weights),
                   np.asarray(sides), TriangleVisibility(triangles), np.asarray(camera_rotation),
                   np.asarray(camera_offset_m), np.asarray(tan_half_fov), np.asarray(focal_pixels), metadata)


class SurfaceSurvey:
    """Keep cumulative regional observations and locked safe-shell goals separately for each episode."""

    def __init__(self, geometry: SurveyGeometry, cfg, num_envs):
        self.geometry, self.cfg = geometry, cfg
        count = len(geometry.points)
        self.covered = np.zeros((num_envs, count), dtype=bool)
        self.attempted = np.zeros_like(self.covered)
        self.goal = np.full(num_envs, -1, dtype=int)
        self.goal_age_s = np.zeros(num_envs)
        self.next_measurement_s = np.zeros(num_envs)
        # A goal lies on the existing safety shell; region zones never relax keep-out or standoff rules.
        normals = geometry.normals.copy()
        outward = np.sum(normals * geometry.points, axis=1)
        normals[geometry.double_sided & (outward < 0)] *= -1
        projection = np.sum(geometry.points * normals, axis=1)
        discriminant = projection ** 2 + cfg.standoff_m ** 2 - np.sum(geometry.points ** 2, axis=1)
        distance = -projection + np.sqrt(np.maximum(0, discriminant))
        self.viewpoints = geometry.points + distance[:, None] * normals
        self.reachable = (discriminant > 0) & (distance > 0)
        ids = np.flatnonzero(self.reachable)
        self.reachable[ids] &= geometry.visibility.clear(self.viewpoints[ids], geometry.points[ids])
        self.selected = np.ones(len(geometry.points), dtype=bool)
        if cfg.inspection_target != "whole":
            self.selected = geometry.region == REGIONS.index(cfg.inspection_target)
            if not np.any(self.reachable & self.selected):
                raise ValueError(f"No reachable {cfg.inspection_target} viewpoints on the safe inspection shell")

    def reset(self, indices):
        """Clear only selected episodes; scene sampling and the static visibility tree are shared."""
        self.covered[indices] = False
        self.attempted[indices] = False
        self.goal[indices] = -1
        self.goal_age_s[indices] = self.next_measurement_s[indices] = 0

    def fractions(self):
        """Return cumulative area estimates (N, 2); hidden surfaces are not removed from the denominator."""
        g = self.geometry
        return np.column_stack([self.covered[:, g.region == region] @ g.weights_m2[g.region == region]
                                / g.weights_m2[g.region == region].sum() for region in range(len(REGIONS))])

    def observe(self, positions, rotations, phases, times_s):
        """Count inspection/hover views inside the optical frustum at at most 2 cm per physical sensor pixel."""
        g = self.geometry
        for i in range(len(positions)):
            if phases[i] not in (MissionPhase.INSPECT, MissionPhase.HOVER) or times_s[i] < self.next_measurement_s[i]:
                continue
            self.next_measurement_s[i] = times_s[i] + MEASUREMENT_PERIOD_S
            rotation = rotations[i] @ g.camera_rotation
            origin = positions[i] + rotations[i] @ g.camera_offset_m
            ids = np.flatnonzero(~self.covered[i])
            delta = g.points[ids] - origin
            camera = delta @ rotation
            depth = -camera[:, 2]
            distances = np.linalg.norm(delta, axis=1)
            incidence = np.sum(g.normals[ids] * -delta, axis=1) / np.maximum(distances, 1e-9)
            incidence = np.where(g.double_sided[ids], np.abs(incidence), incidence)
            ground_sample_distance = distances / (g.focal_pixels.min() * np.maximum(incidence, 1e-9))
            mask = ((depth > MINIMUM_CAMERA_DEPTH_M) & (incidence >= math.cos(math.radians(INCIDENCE_MAX_DEG)))
                    & (ground_sample_distance <= MAXIMUM_SURFACE_M_PER_PIXEL)
                    & (np.abs(camera[:, 0]) <= depth * g.tan_half_fov[0])
                    & (np.abs(camera[:, 1]) <= depth * g.tan_half_fov[1]))
            ids = ids[mask]
            self.covered[i, ids] |= g.visibility.clear(origin, g.points[ids])

    def plan(self, positions, phases, whole_coverage):
        """Visit selected surfaces; whole-target flights first satisfy their directional coverage floor.

        Regional flights revisit their own surfaces when unseen goals run out. Attempt resets never change
        measured coverage, and an obstructed goal cannot hold navigation indefinitely.
        """
        for i, position in enumerate(positions):
            regional = self.cfg.inspection_target != "whole"
            if phases[i] != MissionPhase.INSPECT or (not regional and whole_coverage[i] <= self.cfg.coverage_target):
                continue
            goal = self.goal[i]
            if goal >= 0:
                self.goal_age_s[i] += self.cfg.dt_s
                reached = np.linalg.norm(position - self.viewpoints[goal]) <= GOAL_REACHED_DISTANCE_M
                finished = self.covered[i, goal] and (
                    not regional or (reached and self.goal_age_s[i] >= GOAL_MINIMUM_HOLD_S))
                if not finished and self.goal_age_s[i] < GOAL_TIMEOUT_S:
                    continue
                self.attempted[i, goal] = True
            eligible = self.reachable & self.selected
            candidates = np.flatnonzero(eligible & ~self.covered[i] & ~self.attempted[i])
            if regional and not len(candidates):
                if not np.any(eligible & ~self.attempted[i]):
                    self.attempted[i] = False
                candidates = np.flatnonzero(eligible & ~self.attempted[i])
            self.goal[i] = -1
            if not len(candidates):
                continue
            # Prioritize the less-covered region, then the shortest shell travel. Lock until seen or timed out.
            fractions = self.fractions()[i]
            score = fractions[self.geometry.region[candidates]] + GOAL_TRAVEL_WEIGHT * (
                1 - self.viewpoints[candidates] @ position / max(1e-9, self.cfg.standoff_m * np.linalg.norm(position)))
            self.goal[i] = candidates[np.argmin(score)]
            self.goal_age_s[i] = 0

    def guidance(self, phases, *, pointing=False):
        """Return shell directions and aim points; regional Hover retains the selected surface aim."""
        phases = np.asarray(phases)
        allowed = phases == MissionPhase.INSPECT
        if pointing and self.cfg.inspection_target != "whole":
            allowed |= phases == MissionPhase.HOVER
        active = (self.goal >= 0) & allowed
        ids = np.maximum(0, self.goal)
        return active, self.viewpoints[ids] / self.cfg.standoff_m, self.geometry.points[ids]


class TensorSurfaceSurvey(SurfaceSurvey):
    """Explicit tensor backend for batched search; CPU survey remains the default everywhere else.

    Static safe-shell geometry is prepared once by the same initializer. Optical tests, cumulative area,
    regional goal selection and finite-ray occlusion then stay on the selected device in float64.
    """

    def __init__(self, geometry, cfg, num_envs, device):
        import torch
        from autonomous.environment.surface_visibility_gpu import TensorTriangleVisibility

        super().__init__(geometry, cfg, num_envs)
        self.visibility = TensorTriangleVisibility(geometry.visibility, device)
        for name in ("covered", "attempted", "goal", "goal_age_s", "next_measurement_s",
                     "viewpoints", "reachable", "selected"):
            setattr(self, name, torch.as_tensor(getattr(self, name), device=device))
        for name in ("points", "normals", "region", "double_sided", "camera_rotation", "camera_offset_m",
                     "tan_half_fov", "focal_pixels"):
            setattr(self, name, torch.as_tensor(getattr(geometry, name), device=device))
        weights = torch.as_tensor(geometry.weights_m2, device=device)
        region_mask = self.region[:, None] == torch.arange(len(REGIONS), device=device)[None, :]
        self.area_weights = weights[:, None] * region_mask
        self.area_weights /= self.area_weights.sum(dim=0)

    def fractions(self):
        """Use the same full-area denominator for every environment and region."""
        return self.covered.double() @ self.area_weights

    def observe(self, positions, rotations, phases, times_s):
        """Evaluate the same optical thresholds and BVH endpoints for the complete active batch."""
        import torch

        due = ((phases == MissionPhase.INSPECT) | (phases == MissionPhase.HOVER))
        due &= times_s >= self.next_measurement_s
        self.next_measurement_s = torch.where(due, times_s + MEASUREMENT_PERIOD_S, self.next_measurement_s)
        rotation = rotations.double() @ self.camera_rotation
        origin = positions.double() + (rotations.double() @ self.camera_offset_m[:, None]).squeeze(2)
        delta = self.points[None, :, :] - origin[:, None, :]
        camera = delta @ rotation
        depth = -camera[:, :, 2]
        distances = torch.linalg.vector_norm(delta, dim=2)
        incidence = (self.normals[None] * -delta).sum(dim=2) / distances.clamp_min(1e-9)
        incidence = torch.where(self.double_sided, incidence.abs(), incidence)
        gsd = distances / (self.focal_pixels.min() * incidence.clamp_min(1e-9))
        eligible = (due[:, None] & ~self.covered & (depth > MINIMUM_CAMERA_DEPTH_M)
                    & (incidence >= math.cos(math.radians(INCIDENCE_MAX_DEG))) & (gsd <= MAXIMUM_SURFACE_M_PER_PIXEL)
                    & (camera[:, :, 0].abs() <= depth * self.tan_half_fov[0])
                    & (camera[:, :, 1].abs() <= depth * self.tan_half_fov[1]))
        self.covered |= self.visibility.clear(origin, self.points, eligible)

    def plan(self, positions, phases, whole_coverage):
        """Update independent locked goals with the original reach, revisit and timeout rules."""
        import torch

        regional = self.cfg.inspection_target != "whole"
        active = (phases == MissionPhase.INSPECT) & (regional | (whole_coverage > self.cfg.coverage_target))
        rows = torch.arange(len(positions), device=positions.device)
        ids = self.goal.clamp_min(0)
        has_goal = self.goal >= 0
        self.goal_age_s += (active & has_goal) * self.cfg.dt_s
        reached = torch.linalg.vector_norm(positions.double() - self.viewpoints[ids], dim=1) <= GOAL_REACHED_DISTANCE_M
        finished = self.covered[rows, ids] & (
            (reached & (self.goal_age_s >= GOAL_MINIMUM_HOLD_S)) if regional else True)
        replan = active & (~has_goal | finished | (self.goal_age_s >= GOAL_TIMEOUT_S))
        self.attempted[rows, ids] |= replan & has_goal
        eligible = self.reachable & self.selected
        candidates = eligible & ~self.covered & ~self.attempted
        if regional:
            revisit = replan & ~candidates.any(dim=1)
            restart = revisit & ~(eligible & ~self.attempted).any(dim=1)
            self.attempted &= ~restart[:, None]
            candidates = torch.where(revisit[:, None], eligible & ~self.attempted, candidates)
        denominator = (self.cfg.standoff_m * torch.linalg.vector_norm(positions.double(), dim=1)).clamp_min(1e-9)
        score = self.fractions()[:, self.region] + GOAL_TRAVEL_WEIGHT * (
            1 - positions.double() @ self.viewpoints.T / denominator[:, None])
        score = score.masked_fill(~candidates, float("inf"))
        selected = torch.where(candidates.any(dim=1), score.argmin(dim=1), -1)
        self.goal = torch.where(replan, selected, self.goal)
        self.goal_age_s = torch.where(replan & (selected >= 0), 0., self.goal_age_s)

    def guidance(self, phases, *, pointing=False):
        """Keep guidance and sample selection on the same device as the flight state."""
        allowed = phases == MissionPhase.INSPECT
        if pointing and self.cfg.inspection_target != "whole":
            allowed |= phases == MissionPhase.HOVER
        ids = self.goal.clamp_min(0)
        return (self.goal >= 0) & allowed, self.viewpoints[ids] / self.cfg.standoff_m, self.points[ids]
