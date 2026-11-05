"""A re-meshed patch with no damage carries the host's face-varying normals and UVs unchanged, across hard normal edges and UV seams."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from dtlib import damage_layer as dl


def _device_visible() -> bool:
    """Whether this session sees a CUDA device; a login shell or a CPU job sees none."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        return False


pytestmark = pytest.mark.skipif(not _device_visible(), reason="the surface carry runs on the GPU and this session sees no CUDA device")


def _host():
    """Two host triangles over a unit square with a hard normal edge and a UV seam along their shared diagonal."""
    tri_xy = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], dtype=np.float64)
    tri_corner = np.array([[0, 1, 2], [3, 4, 5]])
    normals = np.array([[0, 0, 1]] * 3 + [[0, 0.6, 0.8]] * 3, dtype=np.float64)
    st = np.array([[0, 0], [1, 0], [1, 1], [2, 0], [3, 1], [2, 1]], dtype=np.float64)
    return tri_xy, tri_corner, normals, st


def _subdivide(tri_xy):
    """Split each host triangle into four, sharing vertices along the diagonal as a welded micro-mesh does."""
    points, faces, index = [], [], {}

    def vid(p):
        key = tuple(np.round(p, 12))
        if key not in index:
            index[key] = len(points)
            points.append(np.asarray(p, dtype=np.float64))
        return index[key]

    for a, b, c in tri_xy:
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        for f in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
            faces.append([vid(p) for p in f])
    return np.array(points), np.array(faces)


def _expected(points, faces, tri_xy, tri_corner, values):
    """Each micro corner's value from the host triangle its face lies in, by exact barycentric interpolation."""
    out = np.zeros((len(faces), 3, values.shape[1]))
    for f, face in enumerate(faces):
        centroid = points[face].mean(axis=0)
        t = 0 if centroid[0] >= centroid[1] else 1
        a, b, c = tri_xy[t]
        m = np.array([b - a, c - a]).T
        for k, v in enumerate(face):
            w1, w2 = np.linalg.solve(m, points[v] - a)
            out[f, k] = (1 - w1 - w2) * values[tri_corner[t, 0]] + w1 * values[tri_corner[t, 1]] + w2 * values[tri_corner[t, 2]]
    return out


def test_carried_normals_and_uvs_match_the_host_exactly() -> None:
    tri_xy, tri_corner, normals, st = _host()
    points, faces = _subdivide(tri_xy)
    corners, weights = dl.face_host_corners(points, faces, tri_xy, tri_corner)
    np.testing.assert_allclose(dl.carry_face_varying(normals, corners, weights), _expected(points, faces, tri_xy, tri_corner, normals), atol=1e-12)
    np.testing.assert_allclose(dl.carry_face_varying(st, corners, weights), _expected(points, faces, tri_xy, tri_corner, st), atol=1e-12)


def test_per_vertex_blending_breaks_the_hard_edge_and_the_seam() -> None:
    tri_xy, tri_corner, normals, st = _host()
    points, faces = _subdivide(tri_xy)
    from programs.anomaly_surface import _locate

    which, w = _locate(points, tri_xy)
    blended_st = np.einsum("pk,pkd->pd", w, st[tri_corner[which]])[faces]
    exact = _expected(points, faces, tri_xy, tri_corner, st)
    assert np.abs(blended_st - exact).max() > 0.5
