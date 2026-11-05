import ast
import itertools
import json
import tempfile
import time
import unittest
from pathlib import Path

import jsonschema
import numpy as np
import pandas as pd
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from dtlib import encounter_trajectory

PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = PACKAGE / 'notebooks/experiments/semantics_zones_anomalies/labels_and_zones_v2.py'
SCHEMA = SOURCE.with_name('labels_and_zones_v2.inputs.schema.json')
EXCEPTIONS_SPEC = PACKAGE / 'config/targets/jwst/label_exceptions.yaml'
TREE = ast.parse(SOURCE.read_text())
FUNCTIONS = ast.Module(body=[node for node in TREE.body if isinstance(node, ast.FunctionDef)], type_ignores=[])
NAMESPACE = {'np': np, 'Gf': Gf, 'itertools': itertools}
exec(compile(FUNCTIONS, str(SOURCE), 'exec'), NAMESPACE)


def cell(first_line):
    """Return the code cell whose first comment line starts with the given text."""
    cells = SOURCE.read_text().split('# %%\n')
    return next(item.split('# %% [markdown]')[0] for item in cells if item.startswith(first_line))


def run_mask_audit(output, semantic, instance, metadata, classes, meshes, exceptions=(), optional=None):
    """Execute the notebook's mask audit cell on fixture arrays and return its gates by name."""
    np.save(output / 'semantic.npy', np.array(semantic, dtype=np.int32))
    np.save(output / 'instance.npy', np.array(instance, dtype=np.int32))
    (output / 'mapping.json').write_text(json.dumps(metadata))
    gates = []
    ns = dict(NAMESPACE, json=json,
              SPEC={'masks': [{'view': 'fixture', 'semantic': 'semantic.npy', 'instance': 'instance.npy', 'mapping': 'mapping.json'}], 'instance_exceptions': list(exceptions)},
              MESHES=meshes, CLASSES=classes, optional=optional or {},
              SCENE_PATH=output / 'fixture.usda', resolve_input=lambda p: output / p,
              digest=lambda p: 'fixture', tqdm=lambda x, **kwargs: x, sample=lambda phase: None,
              gate=lambda name, result, detail: gates.append((name, result, detail)),
              save_table=lambda name, rows: __import__('pandas').DataFrame(rows), display=lambda x: None)
    exec(compile(cell('# Validate every pixel'), str(SOURCE), 'exec'), ns)
    return {name: (result, detail) for name, result, detail in gates}


ANTENNA = {'antenna_dish': {'id': 8}, 'spacecraft_bus': {'id': 3}}
ANTENNA_MESHES = [{'path': '/Target/Antenna', 'class': 'antenna_dish', 'component_id': '/Target'}]


def unresolved(semantic_ids, instance_ids):
    """Mapping in which renderer instance 1619 carries the empty prim path the published labels record."""
    return {'scene_sha256': 'fixture', 'semantic_ids': semantic_ids, 'instance_ids': instance_ids, 'semantic_background_ids': [0], 'instance_background_ids': [0]}


class GeometryChecks(unittest.TestCase):
    def test_boundaries_and_translation(self):
        classify = NAMESPACE['classify_sphere']
        centre = np.array([4.0, -3.0, 2.0])
        points = centre + np.array([[1.9, 0, 0], [2, 0, 0], [2.1, 0, 0]])
        self.assertEqual(classify(points, centre, 2, 1e-8).tolist(), ['inside', 'boundary', 'outside'])

    def test_continuous_thin_obstacle(self):
        hit = NAMESPACE['segment_hits_boxes']
        lo, hi = np.array([[-0.001, -1, -1]]), np.array([[0.001, 1, 1]])
        self.assertTrue(hit(np.array([-5., 0, 0]), np.array([5., 0, 0]), lo, hi, 0).item())
        self.assertFalse(hit(np.array([-5., 2, 0]), np.array([5., 2, 0]), lo, hi, 0).item())
        self.assertTrue(hit(np.array([-5., 2, 0]), np.array([5., 2, 0]), lo, hi, 1).item())

    def test_stationary_and_boundary_contact(self):
        hit = NAMESPACE['segment_hits_boxes']
        lo, hi = np.array([[-1., -1, -1]]), np.array([[1., 1, 1]])
        self.assertTrue(hit(np.array([1., 0, 0]), np.array([1., 0, 0]), lo, hi, 0).item())
        self.assertFalse(hit(np.array([2., 0, 0]), np.array([2., 0, 0]), lo, hi, 0).item())

    def test_usd_transform_roundtrip(self):
        transform = NAMESPACE['transform_points']
        matrix = Gf.Matrix4d(1)
        matrix.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 73))
        matrix.SetTranslateOnly(Gf.Vec3d(13, -7, 2))
        points = np.array([[2., 3, 4], [-1., 0, 2]])
        np.testing.assert_allclose(transform(transform(points, matrix), matrix.GetInverse()), points, atol=1e-12)

    def test_mask_correspondence_and_unknown_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            metadata = {'scene_sha256': 'fixture', 'semantic_ids': {'5': 'panel'}, 'instance_ids': {'7': {'class': 'panel', 'mesh_path': '/Target/Panel', 'component_id': '/Target/Panel'}}, 'semantic_background_ids': [0], 'instance_background_ids': [0]}
            meshes = [{'path': '/Target/Panel', 'class': 'panel', 'component_id': '/Target/Panel'}]
            run = lambda: run_mask_audit(output, [[0, 5], [5, 5]], [[0, 7], [7, 7]], metadata, {'panel': {'id': 1}}, meshes)
            self.assertTrue(all(result for result, _ in run().values()))
            metadata['instance_ids']['7']['component_id'] = '/Target/Wrong'
            self.assertFalse(run()['mask:fixture'][0])
            metadata['semantic_ids']['5'] = 'unknown_class'
            self.assertFalse(run()['mask:fixture'][0])

    def test_unmapped_instance_fails_the_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            gates = run_mask_audit(Path(tmp), [[0, 8], [8, 8]], [[0, 1619], [1619, 1619]], unresolved({'8': 'antenna_dish'}, {}), ANTENNA, ANTENNA_MESHES)
            self.assertFalse(gates['mask:fixture'][0])
            self.assertIn('Unknown instance id/path: 1619', gates['mask:fixture'][1])

    def test_empty_path_instance_fails_without_a_declaration(self):
        with tempfile.TemporaryDirectory() as tmp:
            instances = {'1619': {'class': '', 'mesh_path': '', 'component_id': ''}}
            gates = run_mask_audit(Path(tmp), [[0, 3], [3, 3]], [[0, 1619], [1619, 1619]], unresolved({'3': 'spacecraft_bus'}, instances), ANTENNA, ANTENNA_MESHES)
            self.assertFalse(gates['mask:fixture'][0])

    def test_declared_exception_passes_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            instances = {'1619': {'class': '', 'mesh_path': '', 'component_id': ''}}
            declared = [{'renderer_id': 1619, 'class': 'spacecraft_bus', 'reason': 'fixture'}]
            gates = run_mask_audit(Path(tmp), [[0, 3], [3, 3]], [[0, 1619], [1619, 1619]], unresolved({'3': 'spacecraft_bus'}, instances), ANTENNA, ANTENNA_MESHES, declared)
            self.assertTrue(gates['mask:fixture'][0])
            self.assertEqual(json.loads(gates['mask:fixture'][1])['declared_exceptions'], [1619])
            self.assertTrue(gates['instance_exceptions'][0])
            self.assertEqual(json.loads(gates['instance_exceptions'][1])['1619'], {'class': 'spacecraft_bus', 'views': 1, 'pixels': 3})

    def test_declared_exception_covering_two_classes_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            instances = {'1619': {'class': '', 'mesh_path': '', 'component_id': ''}}
            declared = [{'renderer_id': 1619, 'class': 'spacecraft_bus', 'reason': 'fixture'}]
            gates = run_mask_audit(Path(tmp), [[0, 3], [8, 3]], [[0, 1619], [1619, 1619]], unresolved({'3': 'spacecraft_bus', '8': 'antenna_dish'}, instances), ANTENNA, ANTENNA_MESHES, declared)
            self.assertFalse(gates['mask:fixture'][0])
            self.assertFalse(gates['instance_exceptions'][0])

    def test_declaration_no_view_needs_fails_its_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            metadata = unresolved({'8': 'antenna_dish'}, {'7': {'class': 'antenna_dish', 'mesh_path': '/Target/Antenna', 'component_id': '/Target'}})
            declared = [{'renderer_id': 1619, 'class': 'spacecraft_bus', 'reason': 'fixture'}]
            gates = run_mask_audit(Path(tmp), [[0, 8], [8, 8]], [[0, 7], [7, 7]], metadata, ANTENNA, ANTENNA_MESHES, declared)
            self.assertTrue(gates['mask:fixture'][0])
            self.assertFalse(gates['instance_exceptions'][0])

    def test_actual_zone_cells_nonmetre_scene(self):
        author = cell('# Author translated zones')
        check = cell('# Verify the saved candidate')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            stage = Usd.Stage.CreateNew(str(output / 'fixture.usda'))
            UsdGeom.SetStageMetersPerUnit(stage, 0.01)
            target = UsdGeom.Xform.Define(stage, '/Target')
            target.AddTranslateOp().Set(Gf.Vec3d(100, 200, 300))
            target.AddRotateZOp().Set(37)
            stage.SetDefaultPrim(target.GetPrim())
            stage.GetRootLayer().Save()
            gates = []
            ns = dict(NAMESPACE, Usd=Usd, UsdGeom=UsdGeom, Sdf=Sdf, OUTPUT=output, stage=stage,
                      SCENE_PATH=output / 'fixture.usda', TARGET=target.GetPrim(), UNIT_M=0.01,
                      CENTRE=np.array([-4., 0, 5]), RADIUS_M=17., BOUNDARY_OFFSET_M=0.001,
                      TOL_M=1e-6, SEED=50, ARTIFACTS=[], tqdm=lambda x, **kwargs: x,
                      TARGET_WORLD=UsdGeom.XformCache().GetLocalToWorldTransform(target.GetPrim()),
                      SPEC={'zones': {'Inner': {'envelope_ratio': 1.1, 'assumption': 'test fixture', 'role': 'exclusion'},
                                      'Outer': {'envelope_ratio': 1.6, 'assumption': 'test fixture', 'role': 'standoff', 'contains': ['Inner']}}},
                      save_table=lambda name, rows: None, sample=lambda phase: None,
                      gate=lambda name, result, detail: gates.append((name, result)))
            exec(compile(author, str(SOURCE), 'exec'), ns)
            exec(compile(check, str(SOURCE), 'exec'), ns)
            self.assertTrue(gates)
            self.assertTrue(all(result for _, result in gates), gates)
            self.assertTrue((output / 'scene_zones_v2_candidate.usda').is_file())


# the current contract version; version 1 cites an inspector path whose bytes changed after its run of record
CONTRACT = PACKAGE / 'interface/v2/label_zone_contract_v2.yaml'
INSPECTOR = yaml.safe_load(CONTRACT.read_text())['clearance']['inspector']


class TrajectoryReached(Exception):
    """Raised when the clearance cell asks for the trajectory, after its inspector audit is done."""


@unittest.skipUnless(Path(INSPECTOR['scene']).is_file(), 'the published inspector is not readable from this account')
class PublishedInspector(unittest.TestCase):
    """The notebook's own inspector audit on the published inspector gives the geometry and radius the contract records."""

    def test_the_audit_counts_every_mesh_shape_and_emitter_and_gives_the_contract_radius(self):
        def resolve_input(value):
            if value == 'trajectory':
                raise TrajectoryReached
            return Path(value)
        ns = dict(NAMESPACE, Usd=Usd, UsdGeom=UsdGeom, UsdLux=UsdLux, pd=pd, time=time, TOL_M=1e-6, HEARTBEAT_S=60.0, encounter_trajectory=encounter_trajectory,
                  SPEC={'inspector': {'scene': INSPECTOR['scene'], 'body_prim': INSPECTOR['body_prim']}, 'trajectory': 'trajectory', 'clearance_m': 5.0},
                  resolve_input=resolve_input, tqdm=lambda items, **_kwargs: items, sample=lambda _phase: None,
                  gate=lambda _name, _result, _detail: None)
        with self.assertRaises(TrajectoryReached):
            exec(compile(cell('# Require actual inspector geometry'), str(SOURCE), 'exec'), ns)
        geometry = INSPECTOR['geometry']
        self.assertEqual((ns['inspector_meshes'], ns['inspector_shapes'], ns['inspector_emitters']), (geometry['meshes'], geometry['shapes'], geometry['emitters']))
        self.assertAlmostEqual(ns['inspector_radius'], INSPECTOR['radius_about_body_origin_m'], places=12)


class DeclaredExceptions(unittest.TestCase):
    def test_exceptions_file_declares_reasons_the_schema_accepts(self):
        declared = yaml.safe_load(EXCEPTIONS_SPEC.read_text())
        self.assertEqual(declared['schema'], 'dt-label-exceptions-v1')
        schema = json.loads(SCHEMA.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema['properties']['instance_exceptions'])
        validator.validate(declared['instance_exceptions'])
        self.assertTrue(all(isinstance(name, str) and name for name in declared['optional_classes']))


if __name__ == '__main__':
    unittest.main()
