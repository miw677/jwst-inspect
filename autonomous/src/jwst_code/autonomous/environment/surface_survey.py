"""Geometric regional coverage and optical visibility, independent of USD and the renderer.

Coverage measures a deterministic surface sample, not image recognition or proof of illumination.
Raw sampling includes all labelled faces. Optional component inspection selects externally visible
surfaces with calibrated clear-view witnesses; provenance defines that separate measurement scope.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from autonomous.environment.definitions import MissionPhase


REGIONS = ("mirror", "sunshield")
REGION_COLUMNS = tuple(f"{name}_coverage_fraction" for name in REGIONS)
# Optical validity has one owner for scalar and tensor execution.
INCIDENCE_MAX_DEG = 75
MAXIMUM_SURFACE_M_PER_PIXEL = .02
MEASUREMENT_PERIOD_S = 1.0
MINIMUM_CAMERA_DEPTH_M = .01
DETAIL_VISIBILITY_PROFILE = "surface_detail_v1"
COMPONENT_VISIBILITY_PROFILE = "component_clear_v2"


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


def aim_camera_rotation(geometry, position, target, up=None):
    """Aim the calibrated optical centre at a surface point, keeping one explicit optical up direction.

    Returns a body-to-target rotation, including camera mount rotation and the rotated mounting offset.
    The same solver defines sample witnesses, regional candidates and regional attitude targets.
    """
    position, target = np.asarray(position, dtype=float), np.asarray(target, dtype=float)
    forward = target - position
    distance = np.linalg.norm(forward)
    if not np.isfinite(distance) or distance < 1e-9:
        raise ValueError("Camera target must differ from a finite body position")
    forward /= distance
    if up is None:
        up = np.array([0., 0., 1.]) if abs(forward[2]) < .9 else np.array([0., 1., 0.])
    up = np.asarray(up, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-9:
        raise ValueError("Camera up must be a finite nonzero vector")
    origin = position.copy()
    for _ in range(16):
        forward = target - origin
        norm = np.linalg.norm(forward)
        if norm < 1e-9:
            raise ValueError("Camera optical centre coincides with its target")
        forward /= norm
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-9:
            fallback = np.eye(3)[np.argmin(np.abs(forward))]
            right = np.cross(forward, fallback)
        right /= np.linalg.norm(right)
        optical = np.column_stack((right, np.cross(right, forward), -forward))
        body = optical @ geometry.camera_rotation.T
        next_origin = position + body @ geometry.camera_offset_m
        if np.linalg.norm(next_origin - origin) < 1e-11:
            return body
        origin = next_origin
    raise ValueError("Calibrated camera aim did not converge at this pose")


def _row_norm(vector):
    """Torch row norms as the square root of summed squares, like NumPy's vector norm."""
    import torch

    return torch.sqrt((vector * vector).sum(dim=-1))


def aim_camera_rotation_batch(camera_rotation, camera_offset_m, position, target, up=None, *, iterations=16):
    """Torch float64 twin of aim_camera_rotation for (N, 3) body positions and target points.

    Every row runs the same default up, right-axis fallback and fixed-point iteration, and keeps the body rotation
    of the iteration where the scalar solver returns. Rows the scalar solver would reject (degenerate target,
    invalid up, optical centre on the target, no convergence) report False instead of raising, so a batch never
    synchronises per row. Returns body-to-target rotations (N, 3, 3) and converged flags (N,).
    """
    import torch

    position = torch.as_tensor(position, dtype=torch.float64)
    device = position.device
    target = torch.as_tensor(target, dtype=torch.float64, device=device).expand_as(position)
    mount = torch.as_tensor(camera_rotation, dtype=torch.float64, device=device)
    offset = torch.as_tensor(camera_offset_m, dtype=torch.float64, device=device)
    axes = torch.eye(3, dtype=torch.float64, device=device)
    forward = target - position
    distance = _row_norm(forward)
    valid = torch.isfinite(distance) & (distance >= 1e-9)
    forward = forward / torch.where(valid, distance, 1.)[:, None]
    if up is None:
        up = torch.where((forward[:, 2].abs() < .9)[:, None], axes[2], axes[1])
    else:
        up = torch.as_tensor(up, dtype=torch.float64, device=device).expand_as(position)
        valid &= torch.isfinite(up).all(dim=1) & (_row_norm(up) >= 1e-9)
    origin, done = position, torch.zeros_like(valid)
    body = torch.zeros(len(position), 3, 3, dtype=torch.float64, device=device)
    for _ in range(iterations):
        forward = target - origin
        norm = _row_norm(forward)
        valid &= done | (norm >= 1e-9)
        forward = forward / torch.where(norm >= 1e-9, norm, 1.)[:, None]
        right = torch.linalg.cross(forward, up, dim=1)
        fallback = torch.linalg.cross(forward, axes[forward.abs().argmin(dim=1)], dim=1)
        right = torch.where((_row_norm(right) < 1e-9)[:, None], fallback, right)
        right = right / _row_norm(right)[:, None]
        optical = torch.stack((right, torch.linalg.cross(right, forward, dim=1), -forward), dim=2)
        candidate = optical @ mount.T
        next_origin = position + candidate @ offset
        arrived = ~done & (_row_norm(next_origin - origin) < 1e-11)
        body = torch.where(arrived[:, None, None], candidate, body)
        done = done | arrived
        origin = next_origin
    return body, valid & done


def pole_guided_optical_up(camera_rotation, candidate_up, position, aim, current_quaternion):
    """Torch float64 twin of SegmentNBVPlanner.attitude_guidance's optical up choice for (N,) rows.

    Outside the pole cap (candidate up farther than sine 0.1 from the body-to-aim sightline) the candidate up is
    returned unchanged. Inside it, the up starts from the current camera up and blends smoothly back to the
    candidate up at the cap edge. Rows with a degenerate sightline, or a non-unit attitude inside the cap, return NaN
    so the solver reports them unconverged. Returns optical up (N, 3) and in-cap flags (N,).
    """
    import torch

    from autonomous.environment.flight_math import rotate_vectors_xyzw

    position = torch.as_tensor(position, dtype=torch.float64)
    device = position.device
    mount = torch.as_tensor(camera_rotation, dtype=torch.float64, device=device)
    up = torch.as_tensor(candidate_up, dtype=torch.float64, device=device).expand_as(position)
    quaternion = torch.as_tensor(current_quaternion, dtype=torch.float64, device=device)
    forward = torch.as_tensor(aim, dtype=torch.float64, device=device) - position
    distance = _row_norm(forward)
    sightline = torch.isfinite(distance) & (distance >= 1e-9)
    forward = forward / torch.where(sightline, distance, 1.)[:, None]
    parallel = (up * forward).sum(dim=1)
    projected = up - parallel[:, None] * forward
    sine = _row_norm(projected)
    in_cap = sightline & (sine < .1)
    unit = torch.isfinite(quaternion).all(dim=1) & ((_row_norm(quaternion) - 1).abs() <= 1e-6 + 1e-5)  # np.isclose

    # The actual camera up, projected off the sightline; its right axis covers an up along the sightline.
    actual_up = rotate_vectors_xyzw(quaternion, mount[:, 1].expand_as(position))
    actual_up = actual_up - forward * (actual_up * forward).sum(dim=1, keepdim=True)
    actual_right = rotate_vectors_xyzw(quaternion, mount[:, 0].expand_as(position))
    actual_up = torch.where((_row_norm(actual_up) < 1e-6)[:, None],
                            torch.linalg.cross(actual_right, forward, dim=1), actual_up)
    actual_up = actual_up / _row_norm(actual_up)[:, None]
    # The correction vanishes at the pole and recovers the candidate up at the cap edge.
    blend = (sine / .1).clamp(max=1.)
    blend = blend * blend * (3 - 2 * blend)
    roll = torch.atan2((forward * torch.linalg.cross(actual_up, projected, dim=1)).sum(dim=1),
                       (actual_up * projected).sum(dim=1))
    roll = torch.where(sine < 1e-12, 0., roll) * blend
    plane_up = (actual_up * torch.cos(roll)[:, None]
                + torch.linalg.cross(forward, actual_up, dim=1) * torch.sin(roll)[:, None])
    parallel = parallel * blend
    capped = plane_up * torch.sqrt((1 - parallel * parallel).clamp_min(0.))[:, None] + parallel[:, None] * forward
    optical_up = torch.where(in_cap[:, None], capped, up)
    usable = sightline & (~in_cap | unit)
    return torch.where(usable[:, None], optical_up, torch.full_like(optical_up, float("nan"))), in_cap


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
    region_names: tuple[str, ...] = REGIONS
    triangle_ids: np.ndarray | None = None
    barycentric: np.ndarray | None = None
    visibility_profile: str = DETAIL_VISIBILITY_PROFILE

    def __post_init__(self):
        """Keep legacy detail measurements unchanged; explicitly identify optional visible-surface coverage."""
        if self.visibility_profile not in (DETAIL_VISIBILITY_PROFILE, COMPONENT_VISIBILITY_PROFILE):
            raise ValueError("Unsupported surface visibility profile")
        if self.visibility_profile == COMPONENT_VISIBILITY_PROFILE:
            self.provenance = {**self.provenance, "visibility_profile": self.visibility_profile,
                "incidence_max_deg": INCIDENCE_MAX_DEG,
                "maximum_surface_m_per_pixel": MAXIMUM_SURFACE_M_PER_PIXEL,
                "visibility_requirements": {
                    "face": "front of single-sided surfaces; either face of authored double-sided surfaces",
                    "incidence_max_deg": INCIDENCE_MAX_DEG,
                    "maximum_surface_m_per_pixel": MAXIMUM_SURFACE_M_PER_PIXEL,
                    "pixel_scale_basis": "camera range / (minimum focal length in pixels * incidence cosine)",
                    "occlusion": "all original target triangles; same finite ray rule as actual measurement",
                    "interpretation": "optically qualified exterior-surface coverage; not recognition accuracy"}}

    @classmethod
    def from_triangles(cls, triangles, regions, double_sided, *, camera_rotation, camera_offset_m,
                       tan_half_fov, focal_pixels, provenance, samples_per_region=512, region_names=REGIONS,
                       sample_order=None, visibility_profile=DETAIL_VISIBILITY_PROFILE):
        """Area-stratify labelled triangles, optionally retaining an older sequence of random draws."""
        triangles = np.asarray(triangles, dtype=np.float64)
        regions = np.asarray(regions)
        rotation, offset = np.asarray(camera_rotation), np.asarray(camera_offset_m)
        fov, focal = np.asarray(tan_half_fov), np.asarray(focal_pixels)
        if (rotation.shape != (3, 3) or offset.shape != (3,) or fov.shape != (2,) or focal.shape != (2,)
                or not all(np.isfinite(a).all() for a in (rotation, offset, fov, focal))
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1) or np.any(fov <= 0) or np.any(focal <= 0)):
            raise ValueError("Invalid optical camera calibration")
        region_names = tuple(region_names)
        sample_order = region_names if sample_order is None else tuple(sample_order)
        if (not region_names or len(set(region_names)) != len(region_names)
                or type(samples_per_region) is not int or samples_per_region < 1
                or len(sample_order) != len(region_names) or set(sample_order) != set(region_names)
                or not np.isin(regions, range(-1, len(region_names))).all()):
            raise ValueError("Invalid regional surface sampling configuration")
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        areas = np.linalg.norm(cross, axis=1) / 2
        if regions.shape != areas.shape or np.asarray(double_sided).shape != areas.shape:
            raise ValueError("Every triangle needs one region and sidedness entry")
        points, normals, labels, weights, sides, totals = [], [], [], [], [], {}
        triangle_ids, barycentrics = [], []
        rng = np.random.default_rng(23017)
        for name in sample_order:
            region = region_names.index(name)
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
            triangle_ids.append(selected)
            barycentrics.append(barycentric)
            normals.append(cross[selected] / (2 * areas[selected, None]))
            labels.extend([region] * samples_per_region)
            weights.extend([cumulative[-1] / samples_per_region] * samples_per_region)
            sides.extend(np.asarray(double_sided)[selected])
        metadata = {**provenance, "schema": "jwst-surface-survey-v2", "samples_per_region": samples_per_region,
                    "region_names": list(region_names), "sample_order": list(sample_order),
                    "sample_id": "stable zero-based row in this geometry",
                    "sample_seed": 23017, "area_m2": totals, "denominator": "all labelled mesh surface area",
                    "incidence_max_deg": INCIDENCE_MAX_DEG,
                    "maximum_surface_m_per_pixel": MAXIMUM_SURFACE_M_PER_PIXEL,
                    "measurement_period_s": MEASUREMENT_PERIOD_S, "occlusion": "all target render triangles, two-sided",
                    "interpretation": "sampled geometric visibility; not photometric or perception validation"}
        return cls(np.concatenate(points), np.concatenate(normals), np.asarray(labels), np.asarray(weights),
                   np.asarray(sides), TriangleVisibility(triangles), np.asarray(camera_rotation),
                   np.asarray(camera_offset_m), np.asarray(tan_half_fov), np.asarray(focal_pixels), metadata,
                   region_names, np.concatenate(triangle_ids), np.concatenate(barycentrics), visibility_profile)

    def visible_samples(self, position, body_rotation, ids=None):
        """Evaluate actual or proposed camera poses with the same optical and occlusion rules."""
        if ids is None:
            ids = np.arange(len(self.points))
        rotation = body_rotation @ self.camera_rotation
        origin = position + body_rotation @ self.camera_offset_m
        delta = self.points[ids] - origin
        camera = delta @ rotation
        depth = -camera[:, 2]
        distances = np.linalg.norm(delta, axis=1)
        incidence = np.sum(self.normals[ids] * -delta, axis=1) / np.maximum(distances, 1e-9)
        incidence = np.where(self.double_sided[ids], np.abs(incidence), incidence)
        valid = self._optical_validity(camera, depth, distances, incidence)
        result = np.zeros(len(self.points), dtype=bool)
        selected = ids[valid]
        result[selected] = self.visibility.clear(origin, self.points[selected])
        return result


    def visible_sample_pairs(self, positions, body_rotations, ids):
        """Test paired sample/pose rows with the same clarity and full-mesh rays as actual observation."""
        ids = np.asarray(ids, dtype=int)
        if ids.ndim != 1:
            raise ValueError("Paired sample IDs must be one-dimensional")
        if not len(ids):
            return np.zeros(0, dtype=bool)
        positions = np.broadcast_to(np.asarray(positions, dtype=float), (len(ids), 3))
        body_rotations = np.broadcast_to(np.asarray(body_rotations, dtype=float), (len(ids), 3, 3))
        rotation = body_rotations @ self.camera_rotation
        origins = positions + body_rotations @ self.camera_offset_m
        delta = self.points[ids] - origins
        camera = np.einsum("ni,nij->nj", delta, rotation)
        depth = -camera[:, 2]
        distances = np.linalg.norm(delta, axis=1)
        incidence = np.sum(self.normals[ids] * -delta, axis=1) / np.maximum(distances, 1e-9)
        incidence = np.where(self.double_sided[ids], np.abs(incidence), incidence)
        result = self._optical_validity(camera, depth, distances, incidence)
        selected = np.flatnonzero(result)
        result[selected] = self.visibility.clear(origins[selected], self.points[ids[selected]])
        return result

    def _optical_validity(self, camera, depth, distances, incidence):
        """One scalar/paired optical rule: allowed face angle, resolved surface scale and camera frame."""
        face_valid = incidence >= math.cos(math.radians(INCIDENCE_MAX_DEG))
        gsd = distances / (self.focal_pixels.min() * np.maximum(incidence, 1e-9))
        return ((depth > MINIMUM_CAMERA_DEPTH_M) & face_valid
                & (gsd <= MAXIMUM_SURFACE_M_PER_PIXEL)
                & (np.abs(camera[:, 0]) <= depth * self.tan_half_fov[0])
                & (np.abs(camera[:, 1]) <= depth * self.tan_half_fov[1]))


class SurfaceSurvey:
    """Measure cumulative labelled surface observations separately for each episode."""

    def __init__(self, geometry: SurveyGeometry, cfg, num_envs):
        self.geometry, self.cfg = geometry, cfg
        count = len(geometry.points)
        self.covered = np.zeros((num_envs, count), dtype=bool)
        self.next_measurement_s = np.zeros(num_envs)
        self.last_measured = np.zeros(num_envs, dtype=bool)

    def reset(self, indices):
        """Clear only selected episodes; scene sampling and the static visibility tree are shared."""
        self.covered[indices] = False
        self.next_measurement_s[indices] = 0
        self.last_measured[indices] = False

    def fractions(self):
        """Return cumulative area estimates (N, region count); hidden surfaces are not removed from the denominator."""
        g = self.geometry
        return np.column_stack([self.covered[:, g.region == region] @ g.weights_m2[g.region == region]
                                / g.weights_m2[g.region == region].sum() for region in range(len(g.region_names))])

    def observe(self, positions, rotations, phases, times_s, requested=None, *, track_history=True):
        """Return newly measured visibility, optionally rechecking samples needed by a fresh region visit.

        The default only tests historically unseen samples, preserving the original Total NBV workload.
        A requested mask adds repeat observations; cadence and optical validity still apply to both ledgers.
        With history disabled, measure only requested samples and leave the cumulative ledger unchanged.
        last_measured distinguishes a measured empty view from an ineligible or non-cadence step.
        """
        g = self.geometry
        requested = np.zeros_like(self.covered) if requested is None else np.asarray(requested, dtype=bool)
        if requested.shape != self.covered.shape:
            raise ValueError("Requested observation mask must match the survey coverage shape")
        observed = np.zeros_like(self.covered)
        self.last_measured[:] = False
        for i in range(len(positions)):
            if phases[i] not in (MissionPhase.INSPECT, MissionPhase.HOVER) or times_s[i] < self.next_measurement_s[i]:
                continue
            self.next_measurement_s[i] = times_s[i] + MEASUREMENT_PERIOD_S
            self.last_measured[i] = True
            ids = np.flatnonzero((~self.covered[i] | requested[i]) if track_history else requested[i])
            observed[i] = g.visible_samples(positions[i], rotations[i], ids)
            if track_history:
                self.covered[i] |= observed[i]
        return observed


class TensorSurfaceSurvey(SurfaceSurvey):
    """Explicit tensor backend for batched search; CPU survey remains the default everywhere else.

    Optical tests, cumulative area and finite-ray occlusion stay on the selected device in float64.
    Navigation belongs to the mission planner, not this measurement ledger.
    """

    def __init__(self, geometry, cfg, num_envs, device):
        import torch
        from autonomous.environment.surface_visibility_gpu import TensorTriangleVisibility

        super().__init__(geometry, cfg, num_envs)
        self.visibility = TensorTriangleVisibility(geometry.visibility, device)
        for name in ("covered", "next_measurement_s", "last_measured"):
            setattr(self, name, torch.as_tensor(getattr(self, name), device=device))
        for name in ("points", "normals", "region", "double_sided", "camera_rotation", "camera_offset_m",
                     "tan_half_fov", "focal_pixels"):
            setattr(self, name, torch.as_tensor(getattr(geometry, name), device=device))
        weights = torch.as_tensor(geometry.weights_m2, device=device)
        region_mask = self.region[:, None] == torch.arange(len(geometry.region_names), device=device)[None, :]
        self.area_weights = weights[:, None] * region_mask
        self.area_weights /= self.area_weights.sum(dim=0)

    def fractions(self):
        """Use the same full-area denominator for every environment and region."""
        return self.covered.double() @ self.area_weights

    def observe(self, positions, rotations, phases, times_s, requested=None, *, track_history=True):
        """Return fresh visibility on the tensor device, using the same optional repeat-observation mask."""
        import torch

        requested = (torch.zeros_like(self.covered) if requested is None else
                     torch.as_tensor(requested, dtype=torch.bool, device=self.covered.device))
        if requested.shape != self.covered.shape:
            raise ValueError("Requested observation mask must match the survey coverage shape")
        due = ((phases == MissionPhase.INSPECT) | (phases == MissionPhase.HOVER))
        due &= times_s >= self.next_measurement_s
        self.last_measured = due.clone()
        self.next_measurement_s = torch.where(due, times_s + MEASUREMENT_PERIOD_S, self.next_measurement_s)
        rotation = rotations.double() @ self.camera_rotation
        origin = positions.double() + (rotations.double() @ self.camera_offset_m[:, None]).squeeze(2)
        delta = self.points[None, :, :] - origin[:, None, :]
        camera = delta @ rotation
        depth = -camera[:, :, 2]
        distances = torch.linalg.vector_norm(delta, dim=2)
        incidence = (self.normals[None] * -delta).sum(dim=2) / distances.clamp_min(1e-9)
        incidence = torch.where(self.double_sided, incidence.abs(), incidence)
        face_valid = incidence >= math.cos(math.radians(INCIDENCE_MAX_DEG))
        gsd = distances / (self.focal_pixels.min() * incidence.clamp_min(1e-9))
        candidates = (~self.covered | requested) if track_history else requested
        eligible = (due[:, None] & candidates & (depth > MINIMUM_CAMERA_DEPTH_M)
                    & face_valid & (gsd <= MAXIMUM_SURFACE_M_PER_PIXEL)
                    & (camera[:, :, 0].abs() <= depth * self.tan_half_fov[0])
                    & (camera[:, :, 1].abs() <= depth * self.tan_half_fov[1]))
        observed = self.visibility.clear(origin, self.points, eligible)
        if track_history:
            self.covered |= observed
        return observed
