"""Mission-frame calibration: body axes from labeled geometry, measured mass properties, and the shield-shading occlusion sweep.

Every input is the published scene itself: meshes carrying `physics:mass` and `physics:componentClass` from the cited mass
budget. Axes derive from plane and axis fits to named component classes, the center of mass and inertia tensor from the
per-mesh masses under a thin-shell approximation, and the shield gate from parallel-ray occlusion of the finite sun disk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np  # geometry, fits, and the occlusion sweep
from pxr import Usd, UsdGeom  # composed-scene traversal

from dtlib import flightstate


@dataclass
class ComponentMesh:
    """One massed mesh in scene coordinates: identity, class, mass, and its triangle soup."""

    path: str
    component_class: str
    mass_group: str
    mass_kg: float
    vertices: np.ndarray
    triangles: np.ndarray

    @property
    def triangle_vertices(self) -> np.ndarray:
        return self.vertices[self.triangles]


def _triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Fan-triangulate polygonal faces into an Nx3 index array."""
    triangles = []
    cursor = 0
    for count in counts:
        face = indices[cursor:cursor + count]
        for corner in range(1, count - 1):
            triangles.append((face[0], face[corner], face[corner + 1]))
        cursor += count
    return np.asarray(triangles, dtype=np.int64)


def gather_component_meshes(stage_path) -> list[ComponentMesh]:
    """Collect every mesh carrying a physics mass from the composed scene, with world-space vertices."""
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"scene did not open: {stage_path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAttribute("physics:mass"):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if points.size == 0 or counts.size == 0:
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = points @ matrix[:3, :3] + matrix[3, :3]
        class_attr = prim.GetAttribute("physics:componentClass")
        group_attr = prim.GetAttribute("physics:massGroup")
        meshes.append(ComponentMesh(
            path=str(prim.GetPath()),
            component_class=str(class_attr.Get()) if class_attr and class_attr.Get() else "unclassified",
            mass_group=str(group_attr.Get()) if group_attr and group_attr.Get() else "unclassified",
            mass_kg=float(prim.GetAttribute("physics:mass").Get()),
            vertices=world,
            triangles=_triangulate(counts, indices),
        ))
    if not meshes:
        raise RuntimeError(f"no massed meshes composed from {stage_path}; the physics layer did not resolve")
    return meshes


def surface_samples(mesh: ComponentMesh) -> tuple[np.ndarray, np.ndarray]:
    """Return triangle centroids and areas of one mesh."""
    tri = mesh.triangle_vertices
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    centroids = tri.mean(axis=1)
    return centroids, areas


def class_centroid(meshes: list[ComponentMesh], classes: tuple[str, ...]) -> np.ndarray:
    """Area-weighted surface centroid over every mesh of the named classes."""
    total_area, weighted = 0.0, np.zeros(3)
    for mesh in meshes:
        if mesh.component_class not in classes:
            continue
        centroids, areas = surface_samples(mesh)
        weighted += (centroids * areas[:, None]).sum(axis=0)
        total_area += float(areas.sum())
    if total_area <= 0.0:
        raise ValueError(f"no surface area found for classes {classes}")
    return weighted / total_area


def _weighted_vertices(meshes: list[ComponentMesh], classes: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Vertices of the named classes with one third of each adjacent triangle's area as the vertex weight."""
    points, weights = [], []
    for mesh in meshes:
        if mesh.component_class not in classes:
            continue
        tri = mesh.triangle_vertices
        areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        weight = np.zeros(len(mesh.vertices))
        for corner in range(3):
            np.add.at(weight, mesh.triangles[:, corner], areas / 3.0)
        keep = weight > 0
        points.append(mesh.vertices[keep])
        weights.append(weight[keep])
    if not points:
        raise ValueError(f"no meshes carry classes {classes}")
    return np.concatenate(points), np.concatenate(weights)


def _weighted_covariance(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and covariance of a point set."""
    mean = (points * weights[:, None]).sum(axis=0) / weights.sum()
    centered = points - mean
    return mean, (centered * weights[:, None]).T @ centered / weights.sum()


def plane_normal(meshes: list[ComponentMesh], classes: tuple[str, ...]) -> np.ndarray:
    """Unit normal of the best-fit plane through the area-weighted vertices of the named classes."""
    points, weights = _weighted_vertices(meshes, classes)
    _, covariance = _weighted_covariance(points, weights)
    values, vectors = np.linalg.eigh(covariance)
    return flightstate.unit(vectors[:, int(np.argmin(values))])


def axis_direction(meshes: list[ComponentMesh], classes: tuple[str, ...]) -> np.ndarray:
    """Symmetry axis of a barrel-like class set: the covariance eigenvector most distinct from the near-equal radial pair."""
    points, weights = _weighted_vertices(meshes, classes)
    _, covariance = _weighted_covariance(points, weights)
    values, vectors = np.linalg.eigh(covariance)
    # For a cylindrical shell two eigenvalues are near-equal radial variances; the distinct one marks the axis.
    gaps = np.array([abs(values[0] - values[1]) + abs(values[0] - values[2]), abs(values[1] - values[0]) + abs(values[1] - values[2]), abs(values[2] - values[0]) + abs(values[2] - values[1])])
    return flightstate.unit(vectors[:, int(np.argmax(gaps))])


def orthonormal_frame(sunward_raw: np.ndarray, boresight: np.ndarray) -> tuple[np.ndarray, float]:
    """Build R_BA rows (body x sunward, y, z boresight in asset coordinates) and report the raw sunward-boresight angle."""
    z = flightstate.unit(boresight)
    raw_angle = float(np.degrees(np.arccos(np.clip(np.dot(flightstate.unit(sunward_raw), z), -1.0, 1.0))))
    x = flightstate.unit(sunward_raw - np.dot(sunward_raw, z) * z)
    y = np.cross(z, x)
    return np.vstack((x, y, z)), raw_angle


def mass_properties(meshes: list[ComponentMesh]) -> dict:
    """Mass, center of mass, and inertia tensor from per-mesh masses spread over triangle areas as a thin shell."""
    total = 0.0
    weighted = np.zeros(3)
    rows = []
    for mesh in meshes:
        centroids, areas = surface_samples(mesh)
        area = float(areas.sum())
        if area <= 0.0:
            continue
        masses = mesh.mass_kg * areas / area
        rows.append((centroids, masses))
        weighted += (centroids * masses[:, None]).sum(axis=0)
        total += mesh.mass_kg
    com = weighted / total
    inertia = np.zeros((3, 3))
    for centroids, masses in rows:
        r = centroids - com
        r2 = (r * r).sum(axis=1)
        inertia += np.einsum("i,ijk->jk", masses, r2[:, None, None] * np.eye(3)[None] - r[:, :, None] * r[:, None, :])
    return {"mass_kg": total, "com_m": com, "inertia_kg_m2": inertia}


def _shadow_fraction(points: np.ndarray, occluder_tris: np.ndarray, direction: np.ndarray, grid: int, depth_epsilon_m: float = 1e-4) -> np.ndarray:
    """For parallel rays along direction, return whether each point is occluded, by projected point-in-triangle tests with exact interpolated depth."""
    d = flightstate.unit(direction)
    # Basis of the plane perpendicular to the ray direction.
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = flightstate.unit(np.cross(d, helper))
    v = np.cross(d, u)
    tri2 = np.stack((occluder_tris @ u, occluder_tris @ v), axis=2)
    tri_depth = occluder_tris @ d
    p2 = np.stack((points @ u, points @ v), axis=1)
    p_depth = points @ d
    lo = tri2.min(axis=1)
    hi = tri2.max(axis=1)
    bounds_lo = np.minimum(lo.min(axis=0), p2.min(axis=0))
    bounds_hi = np.maximum(hi.max(axis=0), p2.max(axis=0)) + 1e-9
    span = np.maximum(bounds_hi - bounds_lo, 1e-9)
    cell_lo = np.clip(((lo - bounds_lo) / span * grid).astype(np.int64), 0, grid - 1)
    cell_hi = np.clip(((hi - bounds_lo) / span * grid).astype(np.int64), 0, grid - 1)
    point_cell = np.clip(((p2 - bounds_lo) / span * grid).astype(np.int64), 0, grid - 1)

    # Vectorized bucketing: single-cell triangles assign directly; the few spanning ones replicate per covered cell.
    single = (cell_lo == cell_hi).all(axis=1)
    pair_tri = [np.nonzero(single)[0]]
    pair_cell = [cell_lo[single, 0] * grid + cell_lo[single, 1]]
    for index in np.nonzero(~single)[0]:
        xs = np.arange(cell_lo[index, 0], cell_hi[index, 0] + 1)
        ys = np.arange(cell_lo[index, 1], cell_hi[index, 1] + 1)
        cells = (xs[:, None] * grid + ys[None, :]).ravel()
        pair_tri.append(np.full(len(cells), index, dtype=np.int64))
        pair_cell.append(cells)
    tri_ids = np.concatenate(pair_tri)
    cell_ids = np.concatenate(pair_cell)
    order = np.argsort(cell_ids, kind="stable")
    tri_ids, cell_ids = tri_ids[order], cell_ids[order]
    unique_cells, starts = np.unique(cell_ids, return_index=True)
    ends = np.append(starts[1:], len(cell_ids))

    occluded = np.zeros(len(points), dtype=bool)
    lookup = np.searchsorted(unique_cells, point_cell[:, 0] * grid + point_cell[:, 1])
    for point_index in range(len(points)):
        slot = lookup[point_index]
        if slot >= len(unique_cells) or unique_cells[slot] != point_cell[point_index, 0] * grid + point_cell[point_index, 1]:
            continue
        candidates = tri_ids[starts[slot]:ends[slot]]
        tris = tri2[candidates]
        depths = tri_depth[candidates]
        p = p2[point_index]
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        v0, v1, v2 = c - a, b - a, p - a
        dot00 = (v0 * v0).sum(axis=1)
        dot01 = (v0 * v1).sum(axis=1)
        dot02 = (v0 * v2).sum(axis=1)
        dot11 = (v1 * v1).sum(axis=1)
        dot12 = (v1 * v2).sum(axis=1)
        denom = dot00 * dot11 - dot01 * dot01
        valid = np.abs(denom) > 1e-18
        bary_u = np.where(valid, (dot11 * dot02 - dot01 * dot12) / np.where(valid, denom, 1.0), -1.0)
        bary_v = np.where(valid, (dot00 * dot12 - dot01 * dot02) / np.where(valid, denom, 1.0), -1.0)
        inside = (bary_u >= -1e-9) & (bary_v >= -1e-9) & (bary_u + bary_v <= 1.0 + 1e-9)
        if not inside.any():
            continue
        # Exact planar depth at the hit: barycentric interpolation of the vertex depths along the ray direction.
        hit_depth = depths[:, 0] + bary_u * (depths[:, 2] - depths[:, 0]) + bary_v * (depths[:, 1] - depths[:, 0])
        if bool((hit_depth[inside] > p_depth[point_index] + depth_epsilon_m).any()):
            occluded[point_index] = True
    return occluded


def signed_toward(normal: np.ndarray, from_point: np.ndarray, to_point: np.ndarray) -> np.ndarray:
    """Return the normal signed so it points from the first reference toward the second."""
    n = flightstate.unit(normal)
    return n if float(np.dot(n, np.asarray(to_point) - np.asarray(from_point))) >= 0.0 else -n


def sample_class_points(meshes: list[ComponentMesh], classes: tuple[str, ...], count: int, seed: int) -> np.ndarray:
    """Seeded area-weighted point samples on the surfaces of the named classes."""
    rng = np.random.default_rng(seed)
    tris, areas = [], []
    for mesh in meshes:
        if mesh.component_class not in classes:
            continue
        tri = mesh.triangle_vertices
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        tris.append(tri)
        areas.append(0.5 * np.linalg.norm(cross, axis=1))
    if not tris:
        raise ValueError(f"no meshes carry classes {classes}")
    tri = np.concatenate(tris)
    area = np.concatenate(areas)
    picks = rng.choice(len(tri), size=count, p=area / area.sum())
    r1, r2 = rng.random(count), rng.random(count)
    sqrt_r1 = np.sqrt(r1)
    bary = np.stack((1 - sqrt_r1, sqrt_r1 * (1 - r2), sqrt_r1 * r2), axis=1)
    return np.einsum("nij,ni->nj", tri[picks], bary)


def occlusion_sweep(
    *,
    meshes: list[ComponentMesh],
    r_ba: np.ndarray,
    cold_classes: tuple[str, ...],
    elongations_deg: np.ndarray,
    sun_angular_radius_deg: float,
    limb_samples: int,
    cold_sample_count: int,
    seed: int,
    grid: int,
    progress=None,
) -> list[dict]:
    """Sweep the elongation window and report, per elongation, the fraction of cold-side samples the structure fails to shade from the finite sun disk."""
    cold_points = sample_class_points(meshes, cold_classes, cold_sample_count, seed)
    occluder_tris = np.concatenate([mesh.triangle_vertices for mesh in meshes])
    results = []
    limb = np.radians(sun_angular_radius_deg)
    for elongation in elongations_deg:
        # In the body frame the sun sits in the x-z plane at the elongation angle from the boresight; asset coordinates follow through R_BA.
        s_body = np.array([np.sin(np.radians(elongation)), 0.0, np.cos(np.radians(elongation))])
        s_asset = r_ba.T @ s_body
        helper = np.array([0.0, 0.0, 1.0]) if abs(s_asset[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = flightstate.unit(np.cross(s_asset, helper))
        t2 = np.cross(s_asset, t1)
        directions = [s_asset] + [flightstate.unit(s_asset * np.cos(limb) + (t1 * np.cos(phi) + t2 * np.sin(phi)) * np.sin(limb)) for phi in np.linspace(0.0, 2.0 * np.pi, limb_samples, endpoint=False)]
        unshaded = np.zeros(len(cold_points), dtype=bool)
        for direction in directions:
            unshaded |= ~_shadow_fraction(cold_points, occluder_tris, direction, grid)
        fraction = float(unshaded.mean())
        results.append({"elongation_deg": float(elongation), "unshaded_fraction": fraction, "unshaded_points": int(unshaded.sum()), "sample_points": len(cold_points), "disk_directions": len(directions)})
        if progress is not None:
            progress(elongation_deg=float(elongation), unshaded_fraction=fraction)
    return results
