"""Independent analytic fixtures distinguish buried/contact samples from difficult exposed surfaces."""
from copy import deepcopy
import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS, SegmentNBVPlanner, SegmentTask
from autonomous.environment.surface_exposure import SurfaceExposure, replace_internal_samples, surface_sample_hash
from autonomous.environment.surface_survey import SurveyGeometry, SurfaceSurvey, TensorSurfaceSurvey


SAMPLE_FIELDS = ('points', 'normals', 'region', 'weights_m2', 'double_sided', 'triangle_ids', 'barycentric')
SOURCE = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])


def box(low=(-1., -1., -1.), high=(1., 1., 1.)):
    """Triangulate a box with exact shared vertices and outward, consistently directed edges."""
    low, high = np.array(low), np.array(high)
    vertices = np.array([[x, y, z] for x in (low[0], high[0])
                         for y in (low[1], high[1]) for z in (low[2], high[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([vertices[list(face)] for a, b, c, d in quads for face in ((a, b, c), (a, c, d))])


def centered_triangle(point, normal=(0., 0., 1.), size=.03):
    """Place a small triangle's centroid at a known analytic test point with the requested normal."""
    normal = np.array(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    first = np.cross(axis, normal)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    return np.array(point) + size * np.array([-first - second, first - second, 2 * second])


def mesh_scene(*meshes):
    """Return real global IDs and mesh spans for arbitrary small synthetic disconnected components."""
    triangles, spans, ids, start = [], [], {}, 0
    for name, faces in meshes:
        faces = np.asarray(faces).reshape(-1, 3, 3)
        triangles.extend(faces)
        spans.append({'mesh_path': name, 'start': start, 'count': len(faces)})
        ids[name] = np.arange(start, start + len(faces))
        start += len(faces)
    return np.array(triangles), spans, ids


def concave_u():
    """Boundary of five exactly joined cubes, leaving a genuinely open U-shaped inspection recess."""
    cells = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (2, 1, 0)]
    faces = {}
    for cell in cells:
        triangles = box(cell, np.array(cell) + 1)
        for index in range(0, len(triangles), 2):
            quad = triangles[index:index + 2]
            key = tuple(sorted(set(map(tuple, quad.reshape(-1, 3)))))
            if key in faces:
                del faces[key]
            else:
                faces[key] = quad
    return np.concatenate(list(faces.values()))


def snapshot(geometry):
    """Freeze every numerical sample field for byte-preservation assertions."""
    return {name: getattr(geometry, name).copy() for name in SAMPLE_FIELDS}


def geometry_from_triangles(triangles, labels, sidedness, spans):
    """Construct the real eight-family sampler with a small synthetic optical calibration."""
    return SurveyGeometry.from_triangles(
        triangles, labels, sidedness, camera_rotation=np.eye(3), camera_offset_m=np.zeros(3),
        tan_half_fov=[1., 1.], focal_pixels=[5000., 5000.], region_names=SEGMENT_REGIONS,
        provenance={'triangle_spans': spans})


def regional_scene(*, include_exposed=True):
    """Only Bus has an embedded triangle; its equally sized exposed destination has a different normal."""
    region = SEGMENT_REGIONS.index('bus')
    meshes = [(f'family_{name}', (SOURCE if index == region else SOURCE + [10. + 3 * index, 0., 0.])[None])
              for index, name in enumerate(SEGMENT_REGIONS)]
    if include_exposed:
        meshes.append(('bus_exterior', np.array([[[4., 0., 0.], [4., 2., 0.], [4., 0., 2.]]])))
    meshes.append(('opaque_enclosure', box((-.1, -.1, -.1), (2.1, 2.1, .1))))
    triangles, spans, ids = mesh_scene(*meshes)
    labels, sidedness = np.full(len(triangles), -1), np.zeros(len(triangles), bool)
    for index, name in enumerate(SEGMENT_REGIONS):
        labels[ids[f'family_{name}']] = index
    if include_exposed:
        labels[ids['bus_exterior']] = region
        sidedness[ids['bus_exterior']] = True
    geometry = geometry_from_triangles(triangles, labels, sidedness, spans)
    return geometry, labels, sidedness, ids


def test_closed_cube_excludes_inside_and_retains_exterior_points():
    points = np.array([[0., 0., 0.], [3., 0., 0.]])
    triangles, spans, ids = mesh_scene(('sources', [centered_triangle(point) for point in points]),
                                      ('solid', box()))
    exposure = SurfaceExposure(triangles, spans)
    result = exposure.classify(points, ids['sources'], [False, False])
    assert result.excluded.tolist() == [True, False]
    assert result.uncertain.tolist() == [False, False]
    assert result.records[0]['status'] == 'closed_chain_enclosure'
    assert result.records[0]['witnesses'][0]['distance_m'] == pytest.approx(1.)
    assert abs(result.records[0]['witnesses'][0]['winding']) == pytest.approx(1.)


@pytest.mark.parametrize('reverse', [False, True])
def test_inward_winding_and_thin_closed_volume_still_identify_enclosure(reverse):
    faces = box((-1., -1., -.0001), (1., 1., .0001))
    if reverse:
        faces = faces[:, [0, 2, 1]]
    triangles, spans, ids = mesh_scene(('source', [centered_triangle([0., 0., 0.])]), ('thin', faces))
    exposure = SurfaceExposure(triangles, spans)
    result = exposure.classify([[0., 0., 0.]], ids['source'], [True])
    assert result.excluded.tolist() == [True]
    np.testing.assert_array_equal(exposure.triangle_normal_signs[ids['thin']], -1. if reverse else 1.)


def test_source_component_ignored_but_nested_other_component_in_same_mesh_is_tested():
    outer, inner = box(), box((-.2, -.2, -.2), (.2, .2, .2))
    triangles, spans, ids = mesh_scene(('one_mesh', np.concatenate((outer, inner))))
    exposure = SurfaceExposure(triangles, spans)
    triangle_ids = np.array([0, 12])
    result = exposure.classify(triangles[triangle_ids].mean(axis=1), triangle_ids, [False, False])
    assert result.excluded.tolist() == [False, True]
    assert not result.uncertain[0], 'An ordinary source surface is not its own enclosing component'
    assert result.records[1]['source_component_id'] != result.records[1]['witnesses'][0]['other_component_id']
    assert result.records[1]['witnesses'][0]['other_mesh'] == 'one_mesh'


def test_concave_recess_inside_bbox_is_preserved_by_zero_winding():
    point = np.array([1.5, 1.5, .5])
    triangles, spans, ids = mesh_scene(('source', [centered_triangle(point)]), ('concave', concave_u()))
    exposure = SurfaceExposure(triangles, spans)
    component = next(c for c in exposure.components if c['mesh_path'] == 'concave')
    assert component['closed_chain']
    assert np.all(point > component['low']) and np.all(point < component['high'])
    result = exposure.classify(point[None], ids['source'], [False])
    assert not result.excluded.any() and not result.uncertain.any()


@pytest.mark.parametrize('fault', ['open', 'inconsistent', 'nonmanifold', 'crack'])
def test_unproven_component_never_excludes_bbox_overlap(fault):
    faces = box()
    if fault == 'open':
        faces = faces[:-2]
    elif fault == 'inconsistent':
        faces[0] = faces[0, [0, 2, 1]]
    elif fault == 'nonmanifold':
        faces = np.concatenate((faces, faces[:1]))
    else:
        faces[0, 0, 0] += 1e-9  # Exact topology must not weld this real crack closed.
    triangles, spans, ids = mesh_scene(('source', [centered_triangle([0., 0., 0.])]), ('uncertain', faces))
    exposure = SurfaceExposure(triangles, spans)
    result = exposure.classify([[0., 0., 0.]], ids['source'], [False])
    assert not result.excluded.any()
    assert not any(c['closed_chain'] for c in exposure.components if c['mesh_path'] == 'uncertain')


def test_oblique_boundary_normal_entering_solid_does_not_make_a_contact():
    point, normal = np.array([0., 0., 1.]), np.array([1., 0., -.1])
    triangles, spans, ids = mesh_scene(('source', [centered_triangle(point, normal)]), ('solid', box()))
    exposure = SurfaceExposure(triangles, spans, contact_pairs=[('source', 'solid')])
    probe = point + normal / np.linalg.norm(normal) * 1e-4
    assert np.all(np.abs(probe) < 1), 'A single outward-normal probe really enters this solid'
    result = exposure.classify(point[None], ids['source'], [False])
    assert result.excluded.tolist() == [False] and result.uncertain.tolist() == [True]


@pytest.mark.parametrize('gap,reviewed,excluded,uncertain', [
    (0., False, True, False), (5e-6, False, False, True), (5e-6, True, True, False),
    (2e-5, True, False, False), (.0005, False, False, False),
])
def test_contact_requires_numerical_touch_or_reviewed_small_positive_gap(gap, reviewed, excluded, uncertain):
    triangles, spans, ids = mesh_scene(('source', [SOURCE]), ('mate', box((-1., -1., gap), (3., 3., 1.))))
    exposure = SurfaceExposure(triangles, spans, contact_pairs=[('source', 'mate')] if reviewed else ())
    result = exposure.classify([[.2, .2, 0.]], ids['source'], [False])
    assert result.excluded.tolist() == [excluded]
    assert result.uncertain.tolist() == [uncertain]
    if excluded:
        assert result.records[0]['status'] == 'opposed_contact'


@pytest.mark.parametrize('sided,both,excluded', [(False, False, True), (True, False, False), (True, True, True)])
def test_double_sided_contact_requires_both_inspectable_sides(sided, both, excluded):
    meshes = [('source', [SOURCE]), ('front', box((-1., -1., 5e-6), (3., 3., 1.)))]
    pairs = [('source', 'front')]
    if both:
        meshes.append(('back', box((-1., -1., -1.), (3., 3., -5e-6))))
        pairs.append(('source', 'back'))
    triangles, spans, ids = mesh_scene(*meshes)
    exposure = SurfaceExposure(triangles, spans, contact_pairs=pairs)
    result = exposure.classify([[.2, .2, 0.]], ids['source'], [sided])
    assert result.excluded.tolist() == [excluded]
    if both:
        assert {w['other_mesh'] for w in result.records[0]['witnesses']} == {'front', 'back'}


def test_thin_solid_behind_an_exposed_face_cannot_count_its_far_face_as_contact():
    triangles, spans, ids = mesh_scene(('source', [SOURCE]),
                                      ('behind', box((-1., -1., -1e-6), (3., 3., -.5e-6))))
    exposure = SurfaceExposure(triangles, spans, contact_pairs=[('source', 'behind')])
    result = exposure.classify([[.2, .2, 0.]], ids['source'], [False])
    assert not result.excluded.any()


def test_reviewed_open_plate_is_retained_without_assuming_occupied_solid_side():
    triangles, spans, ids = mesh_scene(('source', [SOURCE]), ('open_mate', [SOURCE[[0, 2, 1]] + [0., 0., 5e-6]]))
    exposure = SurfaceExposure(triangles, spans, contact_pairs=[('source', 'open_mate')])
    result = exposure.classify([[.2, .2, 0.]], ids['source'], [False])
    assert not result.excluded.any()
    assert all(not c['closed_chain'] for c in exposure.components)


def open_box_proxy(faces, closure):
    """Declare one exact missing triangle independently from the retained visibility geometry."""
    return {'proxy_id': 'reviewed_box_gap', 'mesh_path': 'open_mate', 'triangle_count': len(faces),
            'triangles_sha256': hashlib.sha256(faces.tobytes()).hexdigest(),
            'closure_triangle_m': closure.tolist(), 'maximum_patch_area_m2': 3.,
            'maximum_opening_width_m': 2.}


def test_declared_proxy_only_changes_classification_not_render_geometry_or_normals():
    closed = box()
    open_faces, closure = closed[:-1], closed[-1]
    triangles, spans, ids = mesh_scene(('source', [centered_triangle([0., 0., 0.])]),
                                      ('open_mate', open_faces), ('unreviewed', box()[:-1] + [5., 0., 0.]))
    before = triangles.copy()
    plain = SurfaceExposure(triangles, spans)
    proxy = SurfaceExposure(triangles, spans, classification_proxies=[open_box_proxy(open_faces, closure)])
    result = proxy.classify([[0., 0., 0.]], ids['source'], [False])
    assert result.excluded.tolist() == [True]
    assert result.records[0]['status'] == 'declared_proxy_enclosure'
    assert result.records[0]['witnesses'][0]['classification_proxy_id'] == 'reviewed_box_gap'
    assert not plain.classify([[0., 0., 0.]], ids['source'], [False]).excluded.any()
    np.testing.assert_array_equal(triangles, before)
    np.testing.assert_array_equal(proxy.triangle_normals, plain.triangle_normals)
    np.testing.assert_array_equal(proxy.triangle_normal_signs, plain.triangle_normal_signs)
    assert len(proxy.triangles) == len(before) and len(proxy.classification_proxies) == 1
    own = ids['open_mate'][0]
    assert not proxy.classify([triangles[own].mean(axis=0)], [own], [False]).excluded.any()


@pytest.mark.parametrize('fault', ['fingerprint', 'new_vertex', 'reversed', 'area_bound', 'width_bound'])
def test_unreviewed_or_invalid_proxy_cannot_change_sample_eligibility(fault):
    closed = box()
    triangles, spans, _ = mesh_scene(('open_mate', closed[:-1]))
    declaration = open_box_proxy(closed[:-1], closed[-1])
    if fault == 'fingerprint':
        declaration['triangles_sha256'] = '0' * 64
    elif fault == 'new_vertex':
        declaration['closure_triangle_m'][0][0] += 1e-9
    elif fault == 'reversed':
        declaration['closure_triangle_m'].reverse()
    elif fault == 'area_bound':
        declaration['maximum_patch_area_m2'] = 1.
    else:
        declaration['maximum_opening_width_m'] = .001
    before = triangles.copy()
    with pytest.raises(ValueError, match='Classification proxy'):
        SurfaceExposure(triangles, spans, classification_proxies=[declaration])
    np.testing.assert_array_equal(triangles, before)


def test_reviewed_pair_gap_does_not_expand_another_pair_or_reverse_direction():
    points = np.array([[.2, .2, 0.], [5.2, .2, 0.]])
    meshes = [('source', [SOURCE]), ('mate', box((-1., -1., .0008), (3., 3., 1.))),
              ('other_source', [SOURCE + [5., 0., 0.]]),
              ('other_mate', box((4., -1., .0008), (8., 3., 1.)))]
    triangles, spans, ids = mesh_scene(*meshes)
    pairs = [{'source_mesh': 'source', 'other_mesh': 'mate', 'gap_m': .001},
             {'source_mesh': 'other_source', 'other_mesh': 'other_mate'}]
    exposure = SurfaceExposure(triangles, spans, contact_pairs=pairs)
    result = exposure.classify(points, [ids['source'][0], ids['other_source'][0]], [False, False])
    assert result.excluded.tolist() == [True, False]
    assert result.records[0]['witnesses'][0]['contact_gap_limit_m'] == .001
    reverse = SurfaceExposure(triangles, spans, contact_pairs=[
        {'source_mesh': 'mate', 'other_mesh': 'source', 'gap_m': .001}])
    assert not reverse.classify(points[:1], ids['source'], [False]).excluded.any()


def test_reviewed_pair_still_rejects_gap_beyond_its_specific_limit():
    triangles, spans, ids = mesh_scene(('source', [SOURCE]), ('mate', box((-1., -1., .0011), (3., 3., 1.))))
    exposure = SurfaceExposure(triangles, spans, contact_pairs=[
        {'source_mesh': 'source', 'other_mesh': 'mate', 'gap_m': .001}])
    assert not exposure.classify([[.2, .2, 0.]], ids['source'], [False]).excluded.any()


def apply(data, **overrides):
    """Apply a separately versioned all-family scope to a complete synthetic geometry."""
    geometry, labels, sidedness, _ = data
    parameters = dict(version='synthetic-all-components-v1', contract_sha256='c' * 64, seed=23018)
    parameters.update(overrides)
    return replace_internal_samples(geometry, labels, sidedness, **parameters)


def test_replacements_keep_family_identity_original_slots_weights_and_all_occluders():
    data = regional_scene()
    geometry, labels, sidedness, ids = data
    before, triangles = snapshot(geometry), geometry.visibility.triangles.tobytes()
    original_areas = deepcopy(geometry.provenance['area_m2'])
    expected = np.flatnonzero(np.isin(geometry.triangle_ids, ids['family_bus']))
    assert len(expected) == 256
    scope = apply(data)
    assert [entry['sample_id'] for entry in scope['replacements']] == expected.tolist()
    assert scope['regions']['bus']['replaced_sample_count'] == 256
    assert all(scope['regions'][name]['sample_count'] == 512 for name in SEGMENT_REGIONS)
    assert np.isin(geometry.triangle_ids[expected], ids['bus_exterior']).all()
    np.testing.assert_array_equal(geometry.normals[expected], np.tile([1., 0., 0.], (256, 1)))
    assert geometry.double_sided[expected].all()
    expected_points = np.einsum('ij,ijk->ik', geometry.barycentric,
                               geometry.visibility.triangles[geometry.triangle_ids])
    np.testing.assert_allclose(geometry.points, expected_points, atol=1e-14)
    np.testing.assert_array_equal(labels[geometry.triangle_ids], geometry.region)
    np.testing.assert_array_equal(sidedness[geometry.triangle_ids], geometry.double_sided)
    retained = ~np.isin(np.arange(4096), expected)
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field)[retained].tobytes() == before[field][retained].tobytes(), field
    assert geometry.weights_m2.tobytes() == before['weights_m2'].tobytes()
    assert geometry.region.tobytes() == before['region'].tobytes()
    assert geometry.visibility.triangles.tobytes() == triangles
    assert geometry.provenance['area_m2'] == geometry.provenance['labelled_area_m2'] == original_areas
    assert scope['eligible_area_m2'] is None and geometry.provenance['eligible_area_m2'] is None
    assert geometry.provenance['weight_basis'] == 'original_labelled_area_per_sample_normalization_only'
    assert geometry.provenance['eligible_area_method'] == 'not_integrated_point_rejection'
    assert all(record['eligible_area_m2'] is None for record in scope['regions'].values())
    assert not SurfaceExposure(geometry.visibility.triangles, geometry.provenance['triangle_spans']).classify(
        geometry.points[expected], geometry.triangle_ids[expected], geometry.double_sided[expected]).excluded.any()


def test_finite_visibility_failures_never_select_sampling_scope(monkeypatch):
    data = regional_scene()
    def forbidden(*args, **kwargs):
        raise AssertionError('A finite camera or planner visibility result cannot define surface eligibility')
    monkeypatch.setattr(data[0].visibility, 'clear', forbidden)
    scope = apply(data)
    assert scope['replaced_sample_count'] == 256


def test_equal_reference_weights_preserve_fresh_history_and_95_percent_threshold():
    data = regional_scene()
    apply(data)
    geometry = data[0]
    cfg = FreeFlyerConfig()
    observer, planner = SurfaceSurvey(geometry, cfg, 1), SegmentNBVPlanner(geometry, cfg, 1)
    for region, name in enumerate(SEGMENT_REGIONS):
        selected = np.flatnonzero(geometry.region == region)
        assert len(np.unique(geometry.weights_m2[selected])) == 1
        for count in (0, 257, 486, 487, 512):
            observer.covered[:] = False
            observer.covered[0, selected[:count]] = True
            history = observer.fractions()[0, region]
            fresh = planner.fractions(observer.covered)[0, region]
            assert history == pytest.approx(count / 512) and fresh == pytest.approx(history)
            assert SegmentTask(regions=(name,)).coverage_complete([fresh]) == (count >= 487)


@pytest.mark.parametrize('change', [{'version': 'different-v2'}, {'contract_sha256': 'd' * 64}, {'seed': 23019}])
def test_same_contract_is_idempotent_but_changed_policy_is_rejected_without_mutation(change):
    data = regional_scene()
    apply(data)
    geometry, before = data[0], snapshot(data[0])
    metadata = deepcopy(geometry.provenance)
    apply(data)
    with pytest.raises(ValueError, match='Cannot change or layer'):
        apply(data, **change)
    assert geometry.provenance == metadata
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field).tobytes() == before[field].tobytes()


def test_repeated_construction_has_stable_hash_independent_of_navigation_candidates():
    first, second = regional_scene(), regional_scene()
    apply(first)
    apply(second)
    assert first[0].provenance == second[0].provenance
    for field in SAMPLE_FIELDS:
        assert getattr(first[0], field).tobytes() == getattr(second[0], field).tobytes()
    digest = first[0].provenance['sample_set_sha256']
    first[0].provenance['candidate_count'] = 900
    first[0].viewpoints = np.ones((900, 3))
    assert len(digest) == 64 and surface_sample_hash(first[0]) == digest


def test_exhaustion_is_bounded_and_atomic():
    data = regional_scene(include_exposed=False)
    geometry, before = data[0], snapshot(data[0])
    metadata = deepcopy(geometry.provenance)
    with pytest.raises(ValueError, match='exhausted 3 attempts for bus'):
        apply(data, max_attempts_per_sample=3)
    assert geometry.provenance == metadata
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field).tobytes() == before[field].tobytes()


def test_duplicate_replacement_proposals_are_rejected_atomically(monkeypatch):
    data = regional_scene()
    geometry, before = data[0], snapshot(data[0])
    metadata = deepcopy(geometry.provenance)
    class RepeatedProposal:
        def random(self, size=None):
            return .75 if size is None else np.array([.25, .5])
    monkeypatch.setattr(np.random, 'default_rng', lambda *args: RepeatedProposal())
    with pytest.raises(ValueError, match='exhausted 2 attempts for bus'):
        apply(data, max_attempts_per_sample=2)
    assert geometry.provenance == metadata
    for field in SAMPLE_FIELDS:
        np.testing.assert_array_equal(getattr(geometry, field), before[field])


def test_later_family_exhaustion_keeps_earlier_staged_replacements_uncommitted():
    original, labels, sidedness, ids = regional_scene(include_exposed=False)
    triangles = original.visibility.triangles.copy()
    triangles[ids['family_mirror']] = SOURCE
    mirror_destination = np.array([[[4., 0., 0.], [4., 2., 0.], [4., 0., 2.]]])
    spans = deepcopy(original.provenance['triangle_spans'])
    spans.append({'mesh_path': 'mirror_exterior', 'start': len(triangles), 'count': 1})
    triangles = np.concatenate((triangles, mirror_destination))
    labels = np.append(labels, SEGMENT_REGIONS.index('mirror'))
    sidedness = np.append(sidedness, True)
    geometry = geometry_from_triangles(triangles, labels, sidedness, spans)
    data, before, metadata = (geometry, labels, sidedness, ids), snapshot(geometry), deepcopy(geometry.provenance)
    assert np.count_nonzero(np.isin(geometry.triangle_ids, ids['family_mirror'])) == 256
    # Mirror is processed first and has eligible replacements. Bus has no eligible surface at all.
    with pytest.raises(ValueError, match='exhausted 64 attempts for bus'):
        apply(data, max_attempts_per_sample=64)
    assert geometry.provenance == metadata
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field).tobytes() == before[field].tobytes()


def test_uncertain_original_contact_gap_samples_are_retained_and_audited():
    original, labels, sidedness, ids = regional_scene()
    triangles = original.visibility.triangles.copy()
    triangles[ids['opaque_enclosure']] = box((-.1, -.1, 5e-6), (2.1, 2.1, 1.))
    geometry = geometry_from_triangles(triangles, labels, sidedness, original.provenance['triangle_spans'])
    before = snapshot(geometry)
    scope = apply((geometry, labels, sidedness, ids))
    assert scope['replaced_sample_count'] == 0
    assert scope['regions']['bus']['uncertain_retained_count'] == 256
    assert len(scope['uncertain_retained']) == 256
    assert all(row['status'] == 'uncertain' for row in scope['uncertain_retained'])
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field).tobytes() == before[field].tobytes()


def test_hash_guard_rejects_mutated_scoped_samples_even_when_contract_matches():
    data = regional_scene()
    apply(data)
    data[0].points[0, 0] += 1e-6
    before, metadata = snapshot(data[0]), deepcopy(data[0].provenance)
    with pytest.raises(ValueError, match='Cannot change or layer'):
        apply(data)
    assert data[0].provenance == metadata
    for field in SAMPLE_FIELDS:
        assert getattr(data[0], field).tobytes() == before[field].tobytes()


def test_other_family_replacements_do_not_shift_bus_random_sequence():
    reference, changed = regional_scene(), regional_scene()
    original, labels, sidedness, ids = changed
    triangles = original.visibility.triangles.copy()
    triangles[ids['family_mirror']] = SOURCE
    spans = deepcopy(original.provenance['triangle_spans'])
    spans.append({'mesh_path': 'mirror_exterior', 'start': len(triangles), 'count': 1})
    triangles = np.concatenate((triangles, [SOURCE + [6., 0., 0.]]))
    labels, sidedness = np.append(labels, SEGMENT_REGIONS.index('mirror')), np.append(sidedness, False)
    geometry = geometry_from_triangles(triangles, labels, sidedness, spans)
    apply(reference)
    scope = apply((geometry, labels, sidedness, ids))
    assert scope['regions']['mirror']['replaced_sample_count'] == 256
    bus = geometry.region == SEGMENT_REGIONS.index('bus')
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field)[bus].tobytes() == getattr(reference[0], field)[bus].tobytes(), field


def test_tensor_and_numpy_history_preserve_the_same_count_fraction_after_rejection(monkeypatch):
    """Exercise real tensor normalization; the unused optional native ray backend is isolated here."""
    torch = pytest.importorskip('torch')
    monkeypatch.setitem(sys.modules, 'autonomous.environment.surface_visibility_gpu',
                        SimpleNamespace(TensorTriangleVisibility=lambda *args: None))
    data = regional_scene()
    apply(data)
    geometry, cfg = data[0], FreeFlyerConfig()
    cpu, tensor = SurfaceSurvey(geometry, cfg, 1), TensorSurfaceSurvey(geometry, cfg, 1, 'cpu')
    counts = (0, 1, 128, 257, 486, 487, 511, 512)
    for region, count in enumerate(counts):
        cpu.covered[0, np.flatnonzero(geometry.region == region)[:count]] = True
    tensor.covered[:] = torch.as_tensor(cpu.covered)
    np.testing.assert_allclose(cpu.fractions()[0], np.array(counts) / 512, atol=1e-14)
    np.testing.assert_allclose(tensor.fractions().cpu().numpy(), cpu.fractions(), atol=1e-14)
