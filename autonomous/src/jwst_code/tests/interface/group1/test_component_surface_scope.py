"""Fingerprint-gated component sampling preserves legacy targets and auditable sample identity."""
from copy import deepcopy
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.environment import surface_exposure
from autonomous.environment.segment_nbv_planner import SEGMENT_CLASSES, SEGMENT_REGIONS
from autonomous.environment.surface_survey import COMPONENT_VISIBILITY_PROFILE, SurveyGeometry, TriangleVisibility
from interface.group1 import group1_survey as adapter
from tests.autonomous.environment.test_surface_exposure import (
    SAMPLE_FIELDS, SOURCE, box, geometry_from_triangles, mesh_scene, open_box_proxy, regional_scene, snapshot,
)
from tests.interface.group1.test_survey_orientation import tetrahedron
from tests.autonomous.environment.test_exterior_witness_sampling import exterior_scene


REGISTRY_HASH = 'f' * 64
VERSION = 'jwst-component-external-surfaces-v1'
BUS = SEGMENT_REGIONS.index('bus')


def test_v3_adapter_applies_configured_shell_and_preserves_actual_source_labels(tmp_path, monkeypatch):
    geometry, labels, sides, ids = exterior_scene()
    geometry.provenance['registry_sha256'] = REGISTRY_HASH
    path, contract = write_contract(monkeypatch, tmp_path, geometry)
    contract.update(schema='jwst-component-surface-scope-v3', version='synthetic-exterior-v3',
                    witness_sampling={'shell_directions': 25, 'max_proposals_per_region': 8192})
    path.write_text(json.dumps(contract), encoding='utf-8')
    adapter.apply_component_surface_scope(geometry, labels, sides, standoff_m=27.4)
    evidence = geometry.provenance['inspection_witnesses']
    assert evidence['standoff_m'] == 27.4
    np.testing.assert_allclose(np.linalg.norm(evidence['positions_m'], axis=1), 27.4)
    assert geometry.provenance['inspection_scope_status']['applied']
    assert not np.isin(geometry.triangle_ids, ids['sunshield_inner_layer']).any()
    assert np.array_equal(labels[geometry.triangle_ids], geometry.region)


def geometry_fixture():
    geometry, labels, sides, ids = regional_scene()
    geometry.provenance['registry_sha256'] = REGISTRY_HASH
    for span in geometry.provenance['triangle_spans']:
        region = labels[span['start']]
        span['semantic_class'] = SEGMENT_CLASSES[SEGMENT_REGIONS[region]][0] if region >= 0 else 'unlabelled'
    return geometry, labels, sides, ids


def write_contract(monkeypatch, tmp_path, geometry, pairs=()):
    """Use exact synthetic mesh fingerprints without modifying the pinned production contract."""
    fingerprints = {}
    for span in geometry.provenance['triangle_spans']:
        start, stop = span['start'], span['start'] + span['count']
        faces = geometry.visibility.triangles[start:stop]
        fingerprints[span['mesh_path']] = {
            'triangle_count': len(faces), 'triangles_sha256': hashlib.sha256(faces.tobytes()).hexdigest()}
    contract = {'schema': 'jwst-component-surface-scope-v1', 'version': VERSION,
                'samples_per_region': 512, 'gap_m': 1e-5, 'opposition_deg': .1,
                'boundary_tolerance_m': 1e-10, 'replacement_seed': 23018,
                'asset_registry_sha256': REGISTRY_HASH, 'mesh_fingerprints': fingerprints,
                'target_triangles_sha256': hashlib.sha256(geometry.visibility.triangles.tobytes()).hexdigest(),
                'target_mesh_spans_sha256': hashlib.sha256(json.dumps(geometry.provenance['triangle_spans'],
                    sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
                'pairs': list(pairs)}
    path = tmp_path / 'component_surface_scope.json'
    path.write_text(json.dumps(contract, sort_keys=True), encoding='utf-8')
    monkeypatch.setattr(adapter, '__file__', str(tmp_path / 'group1_survey.py'))
    return path, contract


@pytest.mark.parametrize('mismatch', ['registry', 'coordinate_hash', 'triangle_count', 'missing_mesh', 'extra_mesh', 'semantic_span'])
def test_fingerprint_mismatch_preserves_raw_samples_and_records_status(tmp_path, monkeypatch, mismatch):
    geometry, labels, sides, _ = geometry_fixture()
    path, contract = write_contract(monkeypatch, tmp_path, geometry)
    if mismatch == 'registry':
        geometry.provenance['registry_sha256'] = '0' * 64
        expected = 'semantic_registry'
    elif mismatch == 'missing_mesh':
        geometry.provenance['triangle_spans'][-1]['mesh_path'] = 'custom_enclosure'
        expected = 'opaque_enclosure'
    elif mismatch == 'semantic_span':
        geometry.provenance['triangle_spans'][0]['semantic_class'] = 'unreviewed_class'
        expected = 'target_mesh_spans'
    elif mismatch == 'extra_mesh':
        count = len(geometry.visibility.triangles)
        geometry.visibility = TriangleVisibility(np.concatenate((geometry.visibility.triangles,
                                                                  (SOURCE + [100., 0., 0.])[None])))
        geometry.provenance['triangle_spans'].append({'mesh_path': 'custom_extra', 'start': count,
                                                     'count': 1, 'semantic_class': 'unlabelled'})
        labels, sides = np.append(labels, -1), np.append(sides, False)
        expected = 'target_geometry'
    else:
        field = 'triangles_sha256' if mismatch == 'coordinate_hash' else 'triangle_count'
        contract['mesh_fingerprints']['family_bus'][field] = '0' * 64 if mismatch == 'coordinate_hash' else 2
        path.write_text(json.dumps(contract), encoding='utf-8')
        expected = 'family_bus'
    before, provenance = snapshot(geometry), deepcopy(geometry.provenance)
    occluders = geometry.visibility.triangles.tobytes()
    def forbidden(*args, **kwargs):
        raise AssertionError('Mismatched assets must not enter the sample replacement core')
    monkeypatch.setattr(surface_exposure, 'replace_internal_samples', forbidden)
    adapter.apply_component_surface_scope(geometry, labels, sides)
    status = geometry.provenance.pop('inspection_scope_status')
    assert status['applied'] is False and expected in status['mismatches']
    assert status['reason'] == 'asset_does_not_match_declared_surface_scope'
    assert status['requested_version'] == VERSION
    assert geometry.provenance == provenance and geometry.visibility.triangles.tobytes() == occluders
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field).tobytes() == before[field].tobytes(), field


@pytest.mark.parametrize('field,value', [('schema', 'unknown'), ('samples_per_region', 511)])
def test_unsupported_scope_contract_fails_before_geometry_changes(tmp_path, monkeypatch, field, value):
    geometry, labels, sides, _ = geometry_fixture()
    path, contract = write_contract(monkeypatch, tmp_path, geometry)
    contract[field] = value
    path.write_text(json.dumps(contract), encoding='utf-8')
    before, provenance = snapshot(geometry), deepcopy(geometry.provenance)
    with pytest.raises(ValueError, match='Unsupported component'):
        adapter.apply_component_surface_scope(geometry, labels, sides)
    assert geometry.provenance == provenance
    for name in SAMPLE_FIELDS:
        np.testing.assert_array_equal(getattr(geometry, name), before[name])


def test_matching_scope_reuses_one_index_and_records_hash_and_all_eight_families(tmp_path, monkeypatch):
    geometry, labels, sides, ids = geometry_fixture()
    path, _ = write_contract(monkeypatch, tmp_path, geometry)
    before = snapshot(geometry)
    indexes, replacements = [], []
    original_index, original_replace = surface_exposure.SurfaceExposure, surface_exposure.replace_internal_samples
    def build(*args, **kwargs):
        result = original_index(*args, **kwargs)
        indexes.append(result)
        return result
    def replace(*args, **kwargs):
        replacements.append(kwargs['exposure'])
        return original_replace(*args, **kwargs)
    monkeypatch.setattr(surface_exposure, 'SurfaceExposure', build)
    monkeypatch.setattr(surface_exposure, 'replace_internal_samples', replace)
    adapter.apply_component_surface_scope(geometry, labels, sides)
    assert len(indexes) == 1 and replacements == indexes
    assert geometry.provenance['inspection_scope_status'] == {'applied': True, 'version': VERSION}
    scope = geometry.provenance['inspection_scope']
    assert scope['contract_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert scope['replaced_sample_count'] == 256 and set(scope['regions']) == set(SEGMENT_REGIONS)
    assert all(row['sample_count'] == 512 for row in scope['regions'].values())
    assert scope['eligible_area_m2'] is None
    assert geometry.provenance['sample_set_sha256'] == surface_exposure.surface_sample_hash(geometry)
    changed = np.isin(before['triangle_ids'], ids['family_bus'])
    assert np.isin(geometry.triangle_ids[changed], ids['bus_exterior']).all()
    for field in SAMPLE_FIELDS:
        np.testing.assert_array_equal(getattr(geometry, field)[~changed], before[field][~changed])
    np.testing.assert_array_equal(geometry.weights_m2, before['weights_m2'])
    np.testing.assert_array_equal(labels[geometry.triangle_ids], geometry.region)


def test_repeated_scope_is_idempotent_but_changed_contract_cannot_layer(tmp_path, monkeypatch):
    geometry, labels, sides, _ = geometry_fixture()
    path, contract = write_contract(monkeypatch, tmp_path, geometry)
    adapter.apply_component_surface_scope(geometry, labels, sides)
    before, provenance = snapshot(geometry), deepcopy(geometry.provenance)
    adapter.apply_component_surface_scope(geometry, labels, sides)
    assert geometry.provenance == provenance
    contract['replacement_seed'] += 1
    path.write_text(json.dumps(contract), encoding='utf-8')
    with pytest.raises(ValueError, match='Cannot change or layer'):
        adapter.apply_component_surface_scope(geometry, labels, sides)
    assert geometry.provenance == provenance
    for field in SAMPLE_FIELDS:
        assert getattr(geometry, field).tobytes() == before[field].tobytes()


def test_v2_adapter_passes_only_reviewed_proxy_and_keeps_original_triangle_indices(tmp_path, monkeypatch):
    original, labels, sides, _ = geometry_fixture()
    spans = deepcopy(original.provenance['triangle_spans'])
    spans[-1]['count'] -= 1
    triangles = original.visibility.triangles[:-1].copy()
    closure = original.visibility.triangles[-1].copy()
    geometry = geometry_from_triangles(triangles, labels[:-1], sides[:-1], spans)
    geometry.provenance['registry_sha256'] = REGISTRY_HASH
    path, contract = write_contract(monkeypatch, tmp_path, geometry)
    span = spans[-1]
    proxy = open_box_proxy(triangles[span['start']:], closure)
    proxy['mesh_path'] = span['mesh_path']
    contract.update(schema='jwst-component-surface-scope-v2', version='synthetic-proxy-v2',
                    classification_proxies=[proxy])
    path.write_text(json.dumps(contract), encoding='utf-8')
    before = geometry.visibility.triangles.tobytes()
    adapter.apply_component_surface_scope(geometry, labels[:-1], sides[:-1])
    scope = geometry.provenance['inspection_scope']
    assert scope['version'] == 'synthetic-proxy-v2'
    assert scope['regions']['bus']['proxy_enclosed_sample_count'] == 256
    assert scope['regions']['bus']['enclosed_sample_count'] == 0
    assert all(row['reason'] == 'declared_proxy_enclosure' for row in scope['replacements'])
    assert len(scope['parameters']['classification_proxies']) == 1
    assert geometry.visibility.triangles.tobytes() == before
    assert geometry.triangle_ids.max() < len(triangles)
    assert len(np.unique(geometry.points,axis=0)) == 4096


def install_camera_stage(monkeypatch, geometry, labels, sides):
    """Stub only USD I/O; execute real G1 sampling, orientation and component-scope code."""
    class Matrix:
        def GetInverse(self):
            return self
        def __mul__(self, other):
            return self
        def __array__(self, dtype=None, copy=None):
            return np.eye(4, dtype=dtype)
    camera = SimpleNamespace(
        GetFocalLengthAttr=lambda: SimpleNamespace(Get=lambda: 1.),
        GetHorizontalApertureAttr=lambda: SimpleNamespace(Get=lambda: 2.),
        GetVerticalApertureAttr=lambda: SimpleNamespace(Get=lambda: 2.))
    usd = SimpleNamespace(Camera=lambda prim: camera,
                          XformCache=lambda: SimpleNamespace(GetLocalToWorldTransform=lambda prim: Matrix()))
    monkeypatch.setitem(sys.modules, 'pxr', SimpleNamespace(UsdGeom=usd))
    stage = SimpleNamespace(GetPrimAtPath=lambda path: path,
                            GetUsedLayers=lambda: [SimpleNamespace(realPath='synthetic.usda')])
    metadata = {'asset': 'synthetic.usda', 'target': 'jwst', 'registry_sha256': REGISTRY_HASH}
    monkeypatch.setattr(adapter, '_read_region_contract', lambda *args: (adapter.REGION_CLASSES, metadata.copy()))
    meshes = []
    for span in geometry.provenance['triangle_spans']:
        first, stop = span['start'], span['start'] + span['count']
        region = labels[first]
        semantic = SEGMENT_CLASSES[SEGMENT_REGIONS[region]][0] if region >= 0 else 'unlabelled'
        meshes.append((span['mesh_path'], semantic, geometry.visibility.triangles[first:stop], bool(sides[first])))
    monkeypatch.setattr(adapter, 'read_target_meshes', lambda *args: iter(meshes))
    return stage


@pytest.mark.parametrize('mode,enabled,expected', [('total_nbv', False, False),
                                                  ('total_nbv', True, True),
                                                  ('segment_total_nbv', False, True)])
def test_real_read_path_changes_only_optional_eight_region_geometry(tmp_path, monkeypatch, mode, enabled, expected):
    geometry, labels, sides, _ = geometry_fixture()
    write_contract(monkeypatch, tmp_path, geometry)
    stage = install_camera_stage(monkeypatch, geometry, labels, sides)
    calls = []
    original = surface_exposure.replace_internal_samples
    def replace(*args, **kwargs):
        calls.append(tuple(args[0].region_names))
        return original(*args, **kwargs)
    monkeypatch.setattr(surface_exposure, 'replace_internal_samples', replace)
    loaded = adapter.read_surface_survey(stage, '/Target', np.zeros(3), inspection_mode=mode,
                                         enable_region_inspection=enabled)
    assert calls == ([SEGMENT_REGIONS] if expected else [])
    assert len(loaded.points) == (4096 if expected else 1024)
    if expected:
        assert loaded.visibility_profile == COMPONENT_VISIBILITY_PROFILE
        assert loaded.provenance['inspection_scope_status']['applied']
        assert loaded.provenance['inspection_scope']['replaced_sample_count'] == 256
    else:
        assert loaded.visibility_profile == 'surface_detail_v1'
        assert loaded.region_names == ('mirror', 'sunshield')
        assert 'inspection_scope_status' not in loaded.provenance
        assert 'normal_orientation_policy' not in loaded.provenance
    assert loaded.visibility.triangles.tobytes() == geometry.visibility.triangles.tobytes()


def test_roman_default_bypasses_scope_and_optional_region_request_stays_unavailable(tmp_path, monkeypatch):
    geometry, labels, sides, _ = geometry_fixture()
    stage = install_camera_stage(monkeypatch, geometry, labels, sides)
    # USD I/O is stubbed; legacy two-region selection remains the production branch being checked.
    def forbidden(*args, **kwargs):
        raise AssertionError('Roman must not initialize optional JWST scope')
    monkeypatch.setattr(adapter, 'apply_component_surface_scope', forbidden)
    monkeypatch.setattr(adapter, 'orient_closed_surface_normals', forbidden)
    loaded = adapter.read_surface_survey(stage, '/Target', np.zeros(3), scene_mode='roman')
    assert loaded.region_names == ('mirror', 'sunshield') and len(loaded.points) == 1024
    with pytest.raises(ValueError, match='JWST eight-family'):
        adapter.read_surface_survey(stage, '/Target', np.zeros(3), scene_mode='roman', enable_region_inspection=True)


def inward_destination_scene():
    """Valid original sample rows omit an inward destination, which replacement must later audit."""
    meshes = [(f'family_{name}', (SOURCE if index == BUS else SOURCE + [10. + 3 * index, 0., 0.])[None])
              for index, name in enumerate(SEGMENT_REGIONS)]
    meshes += [('inward_destination', tetrahedron(4)[:, [0, 2, 1]]),
               ('opaque_enclosure', box((-.1, -.1, -.1), (2.1, 2.1, .1)))]
    triangles, spans, ids = mesh_scene(*meshes)
    labels, sides = np.full(len(triangles), -1), np.zeros(len(triangles), bool)
    for region, name in enumerate(SEGMENT_REGIONS):
        labels[ids[f'family_{name}']] = region
    labels[ids['inward_destination']] = BUS
    geometry = geometry_from_triangles(triangles, labels, sides, spans)
    geometry.provenance['registry_sha256'] = REGISTRY_HASH
    for span in geometry.provenance['triangle_spans']:
        region = labels[span['start']]
        span['semantic_class'] = SEGMENT_CLASSES[SEGMENT_REGIONS[region]][0] if region >= 0 else 'unlabelled'
    bus = geometry.region == BUS
    # A valid independently provided initial sample set; all Bus rows are on the enclosed face.
    geometry.triangle_ids[bus] = ids['family_bus'][0]
    geometry.barycentric[bus] = [1 / 3, 1 / 3, 1 / 3]
    geometry.points[bus] = SOURCE.mean(axis=0)
    geometry.normals[bus] = [0., 0., 1.]
    return geometry, labels, sides, ids


def test_final_normal_audit_includes_newly_sampled_inward_mesh(tmp_path, monkeypatch):
    geometry, labels, sides, ids = inward_destination_scene()
    write_contract(monkeypatch, tmp_path, geometry)
    assert not np.isin(geometry.triangle_ids, ids['inward_destination']).any()
    adapter.orient_closed_surface_normals(geometry)
    assert not any(row['mesh_path'] == 'inward_destination'
                   for row in geometry.provenance['normal_orientation_audit'])
    adapter.apply_component_surface_scope(geometry, labels, sides)
    bus = geometry.region == BUS
    assert np.isin(geometry.triangle_ids[bus], ids['inward_destination']).all()
    records = {record['mesh_path']: record for record in geometry.provenance['normal_orientation_audit']}
    assert records['inward_destination']['flipped_sample_count'] == 512
    assert records['inward_destination']['flipped_triangle_count'] == 4
    triangles = geometry.visibility.triangles[geometry.triangle_ids[bus]]
    raw = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    raw /= np.linalg.norm(raw, axis=1)[:, None]
    np.testing.assert_allclose(geometry.normals[bus], -raw, atol=1e-15)
    assert geometry.provenance['sample_set_sha256'] == surface_exposure.surface_sample_hash(geometry)
    before = snapshot(geometry)
    adapter.orient_closed_surface_normals(geometry)
    for field in SAMPLE_FIELDS:
        np.testing.assert_array_equal(getattr(geometry, field), before[field])


def test_read_path_mismatch_still_orients_closed_normals_without_resampling(tmp_path, monkeypatch):
    geometry, labels, sides, _ = inward_destination_scene()
    path, contract = write_contract(monkeypatch, tmp_path, geometry)
    contract['asset_registry_sha256'] = '0' * 64
    path.write_text(json.dumps(contract), encoding='utf-8')
    stage = install_camera_stage(monkeypatch, geometry, labels, sides)
    loaded = adapter.read_surface_survey(stage, '/Target', np.zeros(3), enable_region_inspection=True)
    raw_geometry = SurveyGeometry.from_triangles(
        geometry.visibility.triangles, labels, sides, camera_rotation=np.eye(3), camera_offset_m=np.zeros(3),
        tan_half_fov=[1., 1.], focal_pixels=[5000., 5000.], region_names=SEGMENT_REGIONS,
        sample_order=loaded.provenance['sample_order'], provenance={})
    assert loaded.provenance['inspection_scope_status']['applied'] is False
    assert loaded.provenance['normal_orientation_policy'] == 'closed-components-outward-v1'
    for field in SAMPLE_FIELDS:
        if field != 'normals':
            np.testing.assert_array_equal(getattr(loaded, field), getattr(raw_geometry, field))
    records = {record['mesh_path']: record for record in loaded.provenance['normal_orientation_audit']}
    assert records['inward_destination']['flipped_sample_count'] > 0


def test_direct_adapter_rejects_changed_per_family_denominator(tmp_path, monkeypatch):
    geometry, labels, sides, _ = geometry_fixture()
    write_contract(monkeypatch, tmp_path, geometry)
    for field in SAMPLE_FIELDS:
        setattr(geometry, field, getattr(geometry, field)[1:].copy())
    before, provenance = snapshot(geometry), deepcopy(geometry.provenance)
    with pytest.raises(ValueError, match='exactly 512 samples'):
        adapter.apply_component_surface_scope(geometry, labels, sides)
    assert geometry.provenance == provenance
    for field in SAMPLE_FIELDS:
        np.testing.assert_array_equal(getattr(geometry, field), before[field])


@pytest.mark.parametrize('field', ['asset_registry_sha256', 'target_triangles_sha256'])
def test_applied_scope_cannot_be_relabelled_unapplied_by_new_mismatching_contract(tmp_path, monkeypatch, field):
    geometry, labels, sides, _ = geometry_fixture()
    path, contract = write_contract(monkeypatch, tmp_path, geometry)
    adapter.apply_component_surface_scope(geometry, labels, sides)
    before, provenance = snapshot(geometry), deepcopy(geometry.provenance)
    contract[field] = '0' * 64
    path.write_text(json.dumps(contract), encoding='utf-8')
    with pytest.raises(ValueError, match='Cannot change'):
        adapter.apply_component_surface_scope(geometry, labels, sides)
    assert geometry.provenance == provenance
    for name in SAMPLE_FIELDS:
        np.testing.assert_array_equal(getattr(geometry, name), before[name])
