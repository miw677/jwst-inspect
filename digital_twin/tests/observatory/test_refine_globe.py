import unittest

import numpy as np

from observatory.build import refine_globe


def icosahedron():
    t = (1 + 5**0.5) / 2
    points = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    faces = np.array(
        [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    )
    uv = np.stack([(np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi)) % 1, 0.5 + np.arcsin(points[:, 2]) / np.pi], 1)
    return points, uv, faces


def outward(points, triangles):
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c)


def test_refinement_quadruples_faces_and_keeps_the_globe_closed_and_outward():
    points, uv, faces = icosahedron()
    assert (outward(points, faces) > 0).all()
    refined, refined_uv, triangles = refine_globe(points, uv, faces, 2)
    assert len(triangles) == len(faces) * 16
    # a closed shared-vertex mesh: V - E + F = 2, every edge used by exactly two faces
    edges, counts = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    assert (counts == 2).all()
    assert len(refined) - len(edges) + len(triangles) == 2
    np.testing.assert_allclose(np.linalg.norm(refined, axis=1), 1.0, atol=1e-12)
    assert (outward(refined, triangles) > 0).all()
    assert len(refined_uv) == len(refined)


def test_midpoints_take_the_mean_radius_and_the_linear_texture_coordinate():
    points = np.array([[1.0, 0, 0], [0, 1.02, 0], [0, 0, 1.0]])
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    refined, refined_uv, triangles = refine_globe(points, uv, [[0, 1, 2]], 1)
    assert len(triangles) == 4
    middle = next(k for k in range(3, 6) if np.allclose(refined_uv[k], [0.5, 0.0]))
    assert np.isclose(np.linalg.norm(refined[middle]), 1.01)
    assert np.isclose(refined[middle][0], refined[middle][1] / 1.02 * 1.0, rtol=0.02)


def test_zero_levels_returns_the_source_globe():
    points, uv, faces = icosahedron()
    refined, refined_uv, triangles = refine_globe(points, uv, faces.ravel(), 0)
    np.testing.assert_array_equal(triangles, faces)
    np.testing.assert_array_equal(refined, points)
    np.testing.assert_array_equal(refined_uv, uv)


def load_tests(loader, tests, pattern):
    """Collect the module's test functions for the unittest runner the component suite lanes use."""
    return unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn))
