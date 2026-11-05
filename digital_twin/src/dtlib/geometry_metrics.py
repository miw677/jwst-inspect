"""NVIDIA Warp geometry metrics: sampled point-to-surface distance, Chamfer distance and F-score between two stages' world-space surfaces."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull, QhullError

from dtlib import scene


class DeviceError(RuntimeError):
    """Raised when no CUDA device backs the metrics, because a silent CPU fallback would misreport a GPU result."""


@dataclass(frozen=True)
class Surface:
    """World-space triangle soup gathered from one composed stage."""

    points: np.ndarray
    triangles: np.ndarray
    meshes: int
    source: str

    @property
    def triangle_count(self) -> int:
        return int(len(self.triangles))


def require_cuda() -> wp.Device:
    """The first granted CUDA device, refusing to continue on CPU."""
    wp.init()
    detected = [d.alias for d in wp.get_devices()]
    if wp.get_cuda_device_count() < 1:
        raise DeviceError(f"geometry metrics need a CUDA device and warp {wp.config.version} detected none: expected>=1 cuda devices, detected={detected}. Run inside a GPU allocation instead of falling back to CPU.")
    device = wp.get_device("cuda:0")
    print(f"[geometry_metrics device] warp={wp.config.version} device={device.alias} name={device.name} total_gib={device.total_memory / 2**30:.1f}", flush=True)
    return device


def fan_triangles(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Fan-triangulate a polygon soup into an (n, 3) triangle index array."""
    if len(counts) and counts.min() < 3:
        raise ValueError(f"a face with fewer than 3 vertices cannot be triangulated, minimum count {counts.min()}")
    if len(counts) == 0 or (counts == 3).all():
        return indices.reshape(-1, 3).astype(np.int64)
    triangles: list[list[int]] = []
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        for corner in range(1, count - 1):
            triangles.append([int(face[0]), int(face[corner]), int(face[corner + 1])])
        cursor += count
    return np.array(triangles, dtype=np.int64)


def gather_surface(stage_path: Path | str, *, exclude: tuple[str, ...] = scene.NON_GEOMETRY_SCOPES, exclude_prefixes: tuple[str, ...] = ()) -> Surface:
    """World-space triangles of every renderable mesh on the stage, skipping the non-geometry scopes, excluded path prefixes and non-render purposes."""
    started = time.perf_counter()
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise FileNotFoundError(f"stage did not open: {stage_path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    blocks: list[np.ndarray] = []
    triangle_blocks: list[np.ndarray] = []
    offset = 0
    meshes = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path_string = prim.GetPath().pathString
        if any(path_string == prefix or path_string.startswith(f"{prefix}/") for prefix in exclude_prefixes):
            continue
        if any(part in exclude for part in path_string.split("/")):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible or imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        mesh = UsdGeom.Mesh(prim)
        points_value = mesh.GetPointsAttr().Get()
        counts_value = mesh.GetFaceVertexCountsAttr().Get()
        indices_value = mesh.GetFaceVertexIndicesAttr().Get()
        if not points_value or not counts_value or not indices_value:
            continue
        matrix = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = np.asarray(points_value, dtype=np.float64) @ matrix[:3, :3] + matrix[3, :3]
        triangles = fan_triangles(np.asarray(counts_value, dtype=np.int64), np.asarray(indices_value, dtype=np.int64))
        blocks.append(world)
        triangle_blocks.append(triangles + offset)
        offset += len(world)
        meshes += 1
    if not blocks:
        raise ValueError(f"no renderable mesh with geometry found on {stage_path}; the surface cannot be measured")
    surface = Surface(points=np.concatenate(blocks).astype(np.float32), triangles=np.concatenate(triangle_blocks).astype(np.int32), meshes=meshes, source=str(stage_path))
    print(f"[geometry_metrics gather] source={Path(surface.source).name} meshes={meshes} points={len(surface.points):,} triangles={surface.triangle_count:,} elapsed_s={time.perf_counter() - started:.2f}", flush=True)
    return surface


def _edge_midpoint(a: int, b: int, vertices: list[np.ndarray], midpoint: dict[tuple[int, int], int]) -> int:
    """Index of an edge's normalised midpoint, appending it to vertices on first use."""
    key = (min(a, b), max(a, b))
    if key not in midpoint:
        mid = (vertices[a] + vertices[b]) / 2.0
        vertices.append(mid / np.linalg.norm(mid))
        midpoint[key] = len(vertices) - 1
    return midpoint[key]


def icosphere(centre: np.ndarray, radius: float, subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Subdivided icosahedron tessellating a sphere; the proxy PhysX cooks for a boundingSphere collider."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    base = np.array([[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0], [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi], [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]], dtype=np.float64)
    points = base / np.linalg.norm(base, axis=1, keepdims=True)
    faces = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], dtype=np.int64)
    for _ in range(subdivisions):
        midpoint: dict[tuple[int, int], int] = {}
        vertices = list(points)
        next_faces = []
        for a, b, c in faces:
            ab = _edge_midpoint(a, b, vertices, midpoint)
            bc = _edge_midpoint(b, c, vertices, midpoint)
            ca = _edge_midpoint(c, a, vertices, midpoint)
            next_faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        points = np.array(vertices)
        faces = np.array(next_faces, dtype=np.int64)
    return points * float(radius) + np.asarray(centre, dtype=np.float64), faces


def collider_proxy(points: np.ndarray, counts: np.ndarray, indices: np.ndarray, approximation: str, *, qhull_options: str, sphere_subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """World-space proxy triangles for one collider, matching the volume definitions physics_overlay measured."""
    # meshSimplification cooks a simplified triangle mesh tracking the source surface, so the source triangles are its host-side proxy, the same reference surface physics_overlay judged the class against
    if approximation in ("none", "meshSimplification"):
        return points, fan_triangles(counts, indices)
    if approximation == "convexHull":
        hull = ConvexHull(points, qhull_options=qhull_options)
        return points, hull.simplices.astype(np.int64)
    low, high = points.min(axis=0), points.max(axis=0)
    if approximation == "boundingCube":
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        return corners, np.array([tri for a, b, c, d in quads for tri in ([a, b, c], [a, c, d])], dtype=np.int64)
    if approximation == "boundingSphere":
        centre = (low + high) / 2.0
        radius = float(np.sqrt(((points - centre) ** 2).sum(axis=1).max()))
        return icosphere(centre, radius, sphere_subdivisions)
    raise ValueError(f"approximation {approximation!r} has no host-reproducible proxy; supported are none, meshSimplification, convexHull, boundingCube, boundingSphere")


def gather_collider_surface(stage_path: Path | str, *, exclude: tuple[str, ...] = scene.NON_GEOMETRY_SCOPES, qhull_options: str = "QJ", sphere_subdivisions: int = 3) -> Surface:
    """The collision surface PhysX cooks from the stage: every enabled mesh collider replaced by its authored approximation proxy."""
    started = time.perf_counter()
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise FileNotFoundError(f"stage did not open: {stage_path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    blocks: list[np.ndarray] = []
    triangle_blocks: list[np.ndarray] = []
    offset = 0
    meshes = 0
    kinds: dict[str, int] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if any(part in exclude for part in prim.GetPath().pathString.split("/")):
            continue
        enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        if enabled is False:
            continue
        mesh = UsdGeom.Mesh(prim)
        points_value = mesh.GetPointsAttr().Get()
        counts_value = mesh.GetFaceVertexCountsAttr().Get()
        indices_value = mesh.GetFaceVertexIndicesAttr().Get()
        if not points_value or not counts_value or not indices_value:
            continue
        approximation_value = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None
        approximation = str(approximation_value) if approximation_value else "none"
        matrix = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = np.asarray(points_value, dtype=np.float64) @ matrix[:3, :3] + matrix[3, :3]
        try:
            proxy_points, proxy_triangles = collider_proxy(world, np.asarray(counts_value, dtype=np.int64), np.asarray(indices_value, dtype=np.int64), approximation, qhull_options=qhull_options, sphere_subdivisions=sphere_subdivisions)
        except QhullError as exc:
            raise ValueError(f"convex hull failed for collider {prim.GetPath()} ({len(world)} points): {str(exc).splitlines()[0]}") from exc
        blocks.append(proxy_points)
        triangle_blocks.append(proxy_triangles + offset)
        offset += len(proxy_points)
        meshes += 1
        kinds[approximation] = kinds.get(approximation, 0) + 1
    if not blocks:
        raise ValueError(f"no enabled mesh collider found on {stage_path}; the physics overlay is not composed")
    surface = Surface(points=np.concatenate(blocks).astype(np.float32), triangles=np.concatenate(triangle_blocks).astype(np.int32), meshes=meshes, source=str(stage_path))
    print(f"[geometry_metrics collider] source={Path(surface.source).name} colliders={meshes} kinds={kinds} points={len(surface.points):,} triangles={surface.triangle_count:,} elapsed_s={time.perf_counter() - started:.2f}", flush=True)
    return surface


def triangle_areas(surface: Surface) -> np.ndarray:
    """Per-triangle area of the surface."""
    corners = surface.points[surface.triangles].astype(np.float64)
    return 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)


def sample_points(surface: Surface, count: int, seed: int) -> np.ndarray:
    """Area-weighted surface samples via barycentric coordinates, deterministic under the given seed."""
    if count < 1:
        raise ValueError(f"sample count must be positive, got {count}")
    areas = triangle_areas(surface)
    total = float(areas.sum())
    if total <= 0.0:
        raise ValueError(f"surface {surface.source} has zero total area; nothing to sample")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(areas), size=count, p=areas / total)
    corners = surface.points[surface.triangles[chosen]].astype(np.float64)
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    samples = (1.0 - u)[:, None] * corners[:, 0] + (u * (1.0 - v))[:, None] * corners[:, 1] + (u * v)[:, None] * corners[:, 2]
    return samples.astype(np.float32)


@wp.kernel
def _closest_distance(mesh: wp.uint64, queries: wp.array(dtype=wp.vec3), max_distance: float, distances: wp.array(dtype=float)):
    tid = wp.tid()
    query = wp.mesh_query_point_no_sign(mesh, queries[tid], max_distance)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        distances[tid] = wp.length(queries[tid] - closest)
    else:
        distances[tid] = -1.0


def build_mesh(surface: Surface, device: wp.Device) -> wp.Mesh:
    """The surface as a device-resident warp mesh with its BVH."""
    return wp.Mesh(points=wp.array(surface.points, dtype=wp.vec3, device=device), indices=wp.array(surface.triangles.reshape(-1), dtype=wp.int32, device=device))


def directed_distances(queries: np.ndarray, mesh: wp.Mesh, *, device: wp.Device, max_distance: float) -> np.ndarray:
    """Closest-point distance from every query to the mesh; a query with no hit inside max_distance is an error, not a fallback."""
    query_array = wp.array(np.asarray(queries, dtype=np.float32), dtype=wp.vec3, device=device)
    out = wp.zeros(len(queries), dtype=float, device=device)
    wp.launch(_closest_distance, dim=len(queries), inputs=[mesh.id, query_array, float(max_distance), out], device=device)
    wp.synchronize_device(device)
    distances = out.numpy()
    misses = int((distances < 0.0).sum())
    if misses:
        raise ValueError(f"{misses}/{len(queries)} queries found no surface within max_distance={max_distance}; widen the query radius knob instead of dropping points")
    return distances


def _direction_stats(distances: np.ndarray) -> dict[str, float]:
    """Mean, median, p95 and max of one direction's distances."""
    return {"mean_m": float(distances.mean()), "median_m": float(np.median(distances)), "p95_m": float(np.percentile(distances, 95)), "max_m": float(distances.max())}


def compare(candidate: Surface, reference: Surface, *, samples: int, tolerances_m: list[float], seed: int, device: wp.Device, max_distance: float) -> dict[str, object]:
    """Sampled two-way surface comparison: directional stats, Chamfer as the sum of directional means, and F-score per tolerance."""
    started = time.perf_counter()
    candidate_mesh = build_mesh(candidate, device)
    reference_mesh = build_mesh(reference, device)
    to_reference = directed_distances(sample_points(candidate, samples, seed), reference_mesh, device=device, max_distance=max_distance)
    to_candidate = directed_distances(sample_points(reference, samples, seed), candidate_mesh, device=device, max_distance=max_distance)
    scores = []
    for tolerance in tolerances_m:
        precision = float((to_reference <= tolerance).mean())
        recall = float((to_candidate <= tolerance).mean())
        fscore = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        scores.append({"tolerance_m": float(tolerance), "precision": precision, "recall": recall, "fscore": fscore})
    result = {
        "candidate": candidate.source, "reference": reference.source, "samples": int(samples), "seed": int(seed), "device": device.alias, "warp": wp.config.version,
        "candidate_triangles": candidate.triangle_count, "reference_triangles": reference.triangle_count,
        "to_reference": _direction_stats(to_reference), "to_candidate": _direction_stats(to_candidate),
        "chamfer_m": float(to_reference.mean() + to_candidate.mean()), "hausdorff_sampled_m": float(max(to_reference.max(), to_candidate.max())),
        "fscores": scores, "elapsed_s": round(time.perf_counter() - started, 3),
    }
    print(f"[geometry_metrics compare] candidate={Path(candidate.source).name} reference={Path(reference.source).name} samples={samples:,} device={device.alias} chamfer_m={result['chamfer_m']:.6f} hausdorff_sampled_m={result['hausdorff_sampled_m']:.6f} elapsed_s={result['elapsed_s']:.2f}", flush=True)
    return result
