"""Inspection viewpoints for labelled target sections: every triangle of the composed target with its class, and the candidate direction from which a camera at a declared range sees the largest share of a section, by ray casting on the device with NVIDIA Warp."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

from programs import semantics


def labelled_triangles(stage: Usd.Stage, root: str, skip: tuple[str, ...], ignore_classes: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """World-space triangles under a root with the class index of the labelled subtree each belongs to, fan-triangulated from the meshes' faces, leaving out invisible and guide geometry and the ignored classes."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    tris, owners, classes = [], [], []
    iterator = iter(Usd.PrimRange(stage.GetPrimAtPath(root)))
    current: list[tuple[str, int]] = []
    for prim in iterator:
        path = str(prim.GetPath())
        if any(path.startswith(s) for s in skip):
            iterator.PruneChildren()
            continue
        while current and not path.startswith(current[-1][0] + "/"):
            current.pop()
        label = semantics.read_label(prim)
        if label in ignore_classes:
            iterator.PruneChildren()
            continue
        if label:
            if label not in classes:
                classes.append(label)
            current.append((path, classes.index(label)))
        if not prim.IsA(UsdGeom.Mesh) or not current:
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible or imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        mesh = UsdGeom.Mesh(prim)
        points, counts, indices = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts:
            continue
        m = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        p = np.asarray(points, dtype=np.float64) @ m[:3, :3] + m[3, :3]
        counts, indices = np.asarray(counts), np.asarray(indices)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        fans = np.clip(counts - 2, 0, None)
        face = np.repeat(np.arange(len(counts)), fans)
        offset = np.arange(fans.sum()) - np.repeat(np.cumsum(fans) - fans, fans)
        tri = np.stack([indices[starts[face]], indices[starts[face] + offset + 1], indices[starts[face] + offset + 2]], axis=1)
        tris.append(p[tri].astype(np.float32))
        owners.append(np.full(len(tri), current[-1][1], dtype=np.int32))
    return np.concatenate(tris), np.concatenate(owners), classes


@wp.kernel
def _first_hit(mesh: wp.uint64, eyes: wp.array(dtype=wp.vec3), points: wp.array(dtype=wp.vec3), face: wp.array(dtype=wp.int32), distance: wp.array(dtype=wp.float32)):
    i = wp.tid()
    d = points[i] - eyes[i]
    length = wp.length(d)
    q = wp.mesh_query_ray(mesh, eyes[i], d / length, length * 1.01)
    if q.result:
        face[i] = q.face
        distance[i] = q.t
    else:
        face[i] = -1
        distance[i] = -1.0


def candidate_directions() -> np.ndarray:
    """The six axis directions and eight diagonals a section may be viewed from."""
    axes = np.vstack([np.eye(3), -np.eye(3)])
    diag = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float) / np.sqrt(3.0)
    return np.vstack([axes, diag])


def best_view(mesh: wp.Mesh, tris: np.ndarray, owners: np.ndarray, section: int, range_m: float, samples: int, tolerance_m: float, seed: int, device: str) -> dict[str, Any]:
    """The candidate direction from which a camera at the range sees the largest projected share of the section: area-weighted sample points, each counted when unoccluded and weighted by how squarely the ray meets its face, so edge-on views score low."""
    rng = np.random.default_rng(seed)
    own = np.flatnonzero(owners == section)
    cross = np.cross(tris[own, 1] - tris[own, 0], tris[own, 2] - tris[own, 0]).astype(np.float64)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    keep = area > 0
    own, cross, area = own[keep], cross[keep], area[keep]
    choice = rng.choice(len(own), size=min(samples, len(own)), replace=True, p=area / area.sum())
    pick, normals = own[choice], cross[choice] / (2.0 * area[choice, None])
    points = tris[pick].mean(axis=1).astype(np.float64)
    centre = 0.5 * (tris[own].reshape(-1, 3).min(axis=0) + tris[own].reshape(-1, 3).max(axis=0)).astype(np.float64)
    shares, seen_sets = [], []
    for direction in candidate_directions():
        eye = centre + range_m * direction
        n = len(points)
        face = wp.zeros(n, dtype=wp.int32, device=device)
        distance = wp.zeros(n, dtype=wp.float32, device=device)
        wp.launch(_first_hit, dim=n, inputs=[mesh.id, wp.array(np.repeat(eye[None], n, axis=0).astype(np.float32), dtype=wp.vec3, device=device), wp.array(points.astype(np.float32), dtype=wp.vec3, device=device), face, distance], device=device)
        f, t = face.numpy(), distance.numpy()
        expected = np.linalg.norm(points - eye, axis=1)
        seen = (f >= 0) & (owners[np.clip(f, 0, None)] == section) & (np.abs(t - expected) <= tolerance_m)
        facing = np.abs(np.einsum("ij,ij->i", normals, (eye - points) / expected[:, None]))
        shares.append(float((seen * facing).mean()))
        seen_sets.append(seen)
    best = int(np.argmax(shares))
    direction = candidate_directions()[best]
    # the camera aims at the seen point nearest the line of sight through the bound centre, so the zoom field lands on the section
    seen = points[seen_sets[best]]
    offset = seen - centre
    perpendicular = np.linalg.norm(offset - np.outer(offset @ direction, direction), axis=1)
    aim = seen[int(np.argmin(perpendicular))] if len(seen) else centre
    return {"centre": centre.tolist(), "aim": aim.tolist(), "direction": direction.tolist(), "projected_share": shares[best], "shares": shares, "samples": int(len(points)), "seen_samples": int(len(seen)), "triangles": int(len(own)), "area_m2": float(area.sum())}
