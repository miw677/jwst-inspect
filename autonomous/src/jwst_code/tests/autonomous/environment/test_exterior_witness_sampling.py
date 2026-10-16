"""Exterior samples require genuine calibrated rays, even when old enclosure tests cannot help."""
from copy import deepcopy

import numpy as np
import pytest

from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
from autonomous.environment.surface_exposure import SurfaceExposure, sample_inspectable_exterior, surface_sample_hash
from autonomous.environment.surface_survey import COMPONENT_VISIBILITY_PROFILE, SurveyGeometry
from tests.autonomous.environment.test_surface_exposure import box, mesh_scene


def exterior_scene(inner_z=0.):
    """Eight separated solids plus an internal Sunshield face with its own truthful fine label."""
    meshes = [(name, box((2 * index - 8., -1., -1.), (2 * index - 6.5, 1., 1.)))
              for index, name in enumerate(SEGMENT_REGIONS)]
    hidden = np.array([[[-3.9, -.8, inner_z], [-2.6, -.8, inner_z], [-3.9, .8, inner_z]]])
    meshes.append(('sunshield_inner_layer', hidden))
    triangles, spans, ids = mesh_scene(*meshes)
    labels = np.empty(len(triangles), dtype=int)
    for region, name in enumerate(SEGMENT_REGIONS):
        labels[ids[name]] = region
    labels[ids['sunshield_inner_layer']] = SEGMENT_REGIONS.index('sunshield')
    for span in spans:
        span['semantic_class'] = span['mesh_path']
    sides = np.zeros(len(triangles), dtype=bool)
    geometry = SurveyGeometry.from_triangles(
        triangles, labels, sides, camera_rotation=np.eye(3), camera_offset_m=np.array([.2, .1, -.15]),
        tan_half_fov=[.8, .8], focal_pixels=[5000., 5000.], region_names=SEGMENT_REGIONS,
        provenance={'triangle_spans': spans}, visibility_profile=COMPONENT_VISIBILITY_PROFILE)
    return geometry, labels, sides, ids


def apply(geometry, labels, sides, **overrides):
    parameters = dict(version='synthetic-clear-exterior-v3', contract_sha256='d' * 64,
                      standoff_m=25., shell_directions=24, max_proposals_per_region=8192)
    parameters.update(overrides)
    exposure = SurfaceExposure(geometry.visibility.triangles, geometry.provenance['triangle_spans'])
    return sample_inspectable_exterior(geometry, labels, sides, exposure=exposure, **parameters)


@pytest.mark.parametrize('inner_z', [0., 1. - 1e-6])
def test_hidden_layer_moves_to_truthful_exterior_with_512_unique_points_and_real_witnesses(inner_z):
    geometry, labels, sides, ids = exterior_scene(inner_z)
    triangles = geometry.visibility.triangles.copy()
    original_points = geometry.points.copy()
    original_ids = geometry.triangle_ids.copy()
    old_weights = geometry.weights_m2.copy()
    spans = deepcopy(geometry.provenance['triangle_spans'])
    hidden = np.isin(geometry.triangle_ids, ids['sunshield_inner_layer'])
    assert hidden.any()
    if inner_z > .99:
        point = geometry.points[np.flatnonzero(hidden)[0]]
        # The normal measurement ray deliberately ignores a 10-um endpoint interval; eligibility
        # must still reject this independently proven 1-um-deep internal face.
        assert geometry.visibility.clear(point + [0., 0., 25.], point[None])[0]
    scope = apply(geometry, labels, sides)
    assert not np.isin(geometry.triangle_ids, ids['sunshield_inner_layer']).any()
    assert np.all(geometry.region[hidden] == SEGMENT_REGIONS.index('sunshield'))
    np.testing.assert_array_equal(labels[geometry.triangle_ids], geometry.region)
    np.testing.assert_array_equal(sides[geometry.triangle_ids], geometry.double_sided)
    np.testing.assert_array_equal(geometry.weights_m2, old_weights)
    np.testing.assert_array_equal(geometry.visibility.triangles, triangles)
    assert geometry.provenance['triangle_spans'] == spans
    assert np.bincount(geometry.region).tolist() == [512] * 8
    assert len(np.unique(geometry.points, axis=0)) == 4096
    expected = np.einsum('ij,ijk->ik', geometry.barycentric, triangles[geometry.triangle_ids])
    np.testing.assert_allclose(geometry.points, expected, atol=1e-14)
    replacements = {row['sample_id'] for row in scope['replacements']}
    assert set(np.flatnonzero(hidden)).issubset(replacements)
    retained = np.array([index not in replacements for index in range(4096)])
    np.testing.assert_array_equal(geometry.points[retained], original_points[retained])
    np.testing.assert_array_equal(geometry.triangle_ids[retained], original_ids[retained])
    evidence = geometry.provenance['inspection_witnesses']
    positions, rotations = np.asarray(evidence['positions_m']), np.asarray(evidence['body_rotations'])
    mapping = np.asarray(evidence['sample_view_ids'])
    np.testing.assert_allclose(np.linalg.norm(positions, axis=1), 25., atol=1e-12)
    assert len(positions) < 4096 and (mapping >= 0).all()
    for view in np.unique(mapping):
        rows = np.flatnonzero(mapping == view)
        assert geometry.visible_samples(positions[view], rotations[view], rows)[rows].all()
    assert all(row['witnessed_sample_count'] == 512 for row in scope['regions'].values())
    assert scope['eligible_area_m2'] is None


def test_same_inputs_are_deterministic_and_applied_scope_rejects_different_radius_or_corrupt_witness():
    first = exterior_scene()
    second = exterior_scene()
    apply(*first[:3])
    apply(*second[:3])
    assert surface_sample_hash(first[0]) == surface_sample_hash(second[0])
    assert first[0].provenance['inspection_witnesses'] == second[0].provenance['inspection_witnesses']
    before = deepcopy(first[0].provenance)
    assert apply(*first[:3]) == before['inspection_scope']
    with pytest.raises(ValueError, match='Cannot change or layer'):
        apply(*first[:3], standoff_m=26.)
    first[0].provenance['inspection_witnesses']['positions_m'][0][0] += .1
    with pytest.raises(ValueError, match='Cannot change or layer'):
        apply(*first[:3])


def test_no_clear_surface_fails_atomically_and_never_fakes_a_witness(monkeypatch):
    geometry, labels, sides, _ = exterior_scene()
    before = geometry.points.copy(), geometry.triangle_ids.copy(), deepcopy(geometry.provenance)
    monkeypatch.setattr(geometry.visibility, 'clear', lambda origins, targets: np.zeros(len(targets), bool))
    with pytest.raises(ValueError, match='insufficient clear surface'):
        apply(geometry, labels, sides, max_proposals_per_region=512, shell_directions=6)
    np.testing.assert_array_equal(geometry.points, before[0])
    np.testing.assert_array_equal(geometry.triangle_ids, before[1])
    assert geometry.provenance == before[2]
