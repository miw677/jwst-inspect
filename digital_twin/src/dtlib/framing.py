"""Robust framing bounds for renders: the box that holds the subject's surface with a set share of its area left out at each end of every axis, so a thin boom or a stray part does not set the camera distance."""

from __future__ import annotations

import os

import numpy as np
from pxr import Usd, UsdGeom


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def triangles(stage: Usd.Stage, roots: list[str], time: Usd.TimeCode = Usd.TimeCode.Default()) -> np.ndarray:
    """World-space vertices of every visible render triangle under the roots, shape (T, 3, 3); polygons are fan-triangulated."""
    chunks = []
    for root in roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            image = UsdGeom.Imageable(prim)
            if image.ComputeVisibility() == UsdGeom.Tokens.invisible or image.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            mesh = UsdGeom.Mesh(prim)
            points, counts, indices = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
            if not points or not counts:
                continue
            points, counts, indices = np.asarray(points, dtype=float), np.asarray(counts, dtype=np.int64), np.asarray(indices, dtype=np.int64)
            matrix = np.array(image.ComputeLocalToWorldTransform(time), dtype=float)
            world = points @ matrix[:3, :3] + matrix[3, :3]
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            fans = np.clip(counts - 2, 0, None)
            face = np.repeat(np.arange(len(counts)), fans)
            step = np.arange(len(face)) - np.repeat(np.cumsum(fans) - fans, fans)
            tri = np.stack([indices[starts[face]], indices[starts[face] + step + 1], indices[starts[face] + step + 2]], axis=1)
            chunks.append(world[tri])
    if not chunks:
        raise ValueError(f"no visible render triangles under {roots}")
    return np.concatenate(chunks)


def surface_bounds(tris: np.ndarray, percentile: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis area-weighted percentiles of the triangle centroids, widened by each triangle's half extent at the ends, of world-space triangles N x 3 x 3."""
    p = knob("BRIEF_FRAME_PERCENTILE", 0.5) if percentile is None else percentile
    if len(tris) == 0:
        raise ValueError("no triangles to frame")
    centroids = tris.mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    weight = area / area.sum() if area.sum() > 0 else np.full(len(tris), 1.0 / len(tris))
    lo, hi = np.empty(3), np.empty(3)
    for axis in range(3):
        order = np.argsort(centroids[:, axis])
        cumulative = np.cumsum(weight[order])
        low_i = order[min(np.searchsorted(cumulative, p / 100.0), len(order) - 1)]
        high_i = order[min(np.searchsorted(cumulative, 1.0 - p / 100.0), len(order) - 1)]
        lo[axis] = tris[low_i, :, axis].min()
        hi[axis] = tris[high_i, :, axis].max()
    return lo, hi
