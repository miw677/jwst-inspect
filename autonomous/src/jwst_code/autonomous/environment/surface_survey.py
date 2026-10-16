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
# Camera-aware whole-target coverage (autonomous.evaluation.coverage_reach.camera_fractions), measured, not a bar: seen
# area over all labelled area, seen area over the area any shell viewpoint can see, and that reachable share (the
# ceiling). telemetry.jsonl and camera_coverage.csv carry them; telemetry.csv and episodes.csv keep their columns.
CAMERA_COVERAGE_FIELDS = ("camera_coverage_fraction", "camera_reachable_coverage_fraction", "camera_coverage_ceiling_fraction")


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
                    "incidence_max_deg": 75, "maximum_surface_m_per_pixel": .02,
                    "measurement_period_s": 1.0, "occlusion": "all target render triangles, two-sided",
                    "interpretation": "sampled geometric visibility; not photometric or perception validation"}
        return cls(np.concatenate(points), np.concatenate(normals), np.asarray(labels), np.asarray(weights),
                   np.asarray(sides), TriangleVisibility(triangles), np.asarray(camera_rotation),
                   np.asarray(camera_offset_m), np.asarray(tan_half_fov), np.asarray(focal_pixels), metadata)


class SurfaceSurvey:
    """Keep cumulative regional observations and locked safe-shell goals separately for each episode."""

    def __init__(self, geometry: SurveyGeometry, cfg, num_envs):
        self.geometry, self.cfg = geometry, cfg
        from autonomous.evaluation.coverage_reach import load_reach_mask

        self.reach_mask = load_reach_mask(geometry)   # None when no reach file matches this geometry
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

    def camera_fractions(self):
        """Return (N, 3) camera-aware whole-target coverage: of all labelled area, of the reachable area, and the ceiling."""
        from autonomous.evaluation.coverage_reach import camera_fractions

        return camera_fractions(self.geometry, self.covered, self.reach_mask)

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
            self.next_measurement_s[i] = times_s[i] + 1.0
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
            mask = ((depth > .01) & (incidence >= math.cos(math.radians(75))) & (ground_sample_distance <= .02)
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
                reached = np.linalg.norm(position - self.viewpoints[goal]) <= 1.0
                finished = self.covered[i, goal] and (not regional or (reached and self.goal_age_s[i] >= 1.0))
                if not finished and self.goal_age_s[i] < 120:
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
            score = fractions[self.geometry.region[candidates]] + .1 * (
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
