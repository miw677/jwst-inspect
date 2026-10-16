"""Closed-component measurement normals preserve sampled positions and authored open surfaces."""
import numpy as np
import pytest

from autonomous.environment.surface_survey import SurveyGeometry
from interface.group1.group1_survey import closed_mesh_normal_signs, orient_closed_surface_normals


def tetrahedron(offset=0):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]) + offset
    return points[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]


def test_closed_components_are_oriented_independently_and_audited():
    outward = tetrahedron()
    inward = tetrahedron(3)[:, [0, 2, 1]]
    triangles = np.concatenate((outward, inward))
    before = triangles.copy()
    signs, audit = closed_mesh_normal_signs(triangles)
    np.testing.assert_array_equal(signs, [1] * 4 + [-1] * 4)
    np.testing.assert_array_equal(triangles, before)
    assert [item['normal_flipped'] for item in audit] == [False, True]
    assert all(item['closed'] and item['consistent_winding'] for item in audit)
    assert all(len(item['triangle_indices_sha256']) == 64 for item in audit)
    translated, _ = closed_mesh_normal_signs(triangles + 100000)
    np.testing.assert_array_equal(translated, signs)


@pytest.mark.parametrize('kind', ['open', 'inconsistent', 'nonmanifold'])
def test_ambiguous_components_keep_authored_orientation(kind):
    triangles = tetrahedron()[:, [0, 2, 1]]
    if kind == 'open':
        triangles = triangles[:-1]
    elif kind == 'inconsistent':
        triangles[0] = triangles[0, [0, 2, 1]]
    else:
        triangles = np.concatenate((triangles, triangles[:1]))
    signs, audit = closed_mesh_normal_signs(triangles)
    assert np.all(signs == 1) and not any(item['normal_flipped'] for item in audit)


def test_normal_correction_preserves_every_sample_and_legacy_default():
    triangles = np.concatenate((tetrahedron()[:, [0, 2, 1]], tetrahedron(3)))
    args = dict(triangles=triangles, regions=[0] * 4 + [1] * 4, double_sided=[False] * 8,
                camera_rotation=np.eye(3), camera_offset_m=np.zeros(3), tan_half_fov=[1, 1],
                focal_pixels=[5000, 5000], samples_per_region=512,
                provenance={'triangle_spans': [{'mesh_path': 'two_solids', 'start': 0, 'count': 8}]})
    old = SurveyGeometry.from_triangles(**args)
    corrected = SurveyGeometry.from_triangles(**args)
    orient_closed_surface_normals(corrected)
    for field in ('points', 'weights_m2', 'region', 'double_sided', 'triangle_ids', 'barycentric'):
        np.testing.assert_array_equal(getattr(corrected, field), getattr(old, field))
    np.testing.assert_array_equal(corrected.visibility.triangles, old.visibility.triangles)
    np.testing.assert_array_equal(corrected.normals[:512], -old.normals[:512])
    np.testing.assert_array_equal(corrected.normals[512:], old.normals[512:])
    np.testing.assert_array_equal(SurveyGeometry.from_triangles(**args).normals, old.normals)
    assert corrected.provenance['normal_orientation_audit'][0]['flipped_sample_count'] == 512
    before = corrected.normals.copy()
    orient_closed_surface_normals(corrected)
    np.testing.assert_array_equal(corrected.normals, before)
