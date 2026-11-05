"""Run locally for report logic; run with jwst-dt for the USD binding fixture."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/validation'))
from audit_group1_materials import classify, expectations, inspect, write_reports


class MaterialAuditTests(unittest.TestCase):
    def test_unknown_unbound_unspecified_and_conflicting(self):
        self.assertEqual(classify('x', {'a'}, {'/M'}, '/M'), 'missing_or_unknown_class')
        self.assertEqual(classify('a', {'a'}, {'/M'}, ''), 'unbound')
        self.assertEqual(classify('a', {'a'}, set(), '/M'), 'not_specified')
        self.assertEqual(classify('a', {'a'}, {'/M', '/N'}, '/M'), 'ambiguous_expectation')
        self.assertEqual(classify('a', {'a'}, {'/M'}, '/N'), 'mismatch')
        self.assertEqual(classify('a', {'a'}, {'/M'}, '/M'), 'match')
        with self.assertRaises(ValueError):
            expectations({'materials': [{'path': '/M', 'applies_to_class': 'typo'}]}, {'a'})

    def test_reports_escape_paths_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'audit'
            row = {'class': '<unknown>', 'purpose': 'full', 'expected': '/A',
                   'actual': '/B', 'status': 'mismatch'}
            report = {'rows': [row], 'status': 'needs_review', 'mesh_count': 1,
                      'counts': {'mismatch': 1}, 'notices': ['Review <binding>'],
                      'limits': 'Fixture only'}
            write_reports(report, out)
            self.assertIn('&lt;unknown&gt;', (out / 'reconciliation.html').read_text())
            self.assertEqual(json.loads((out / 'reconciliation.json').read_text()), report)
            with self.assertRaises(FileExistsError):
                write_reports(report, out)

    @unittest.skipUnless(importlib.util.find_spec('pxr'), 'USD fixture requires workstation jwst-dt')
    def test_inherited_and_subset_bindings_are_read_only(self):
        from pxr import Usd, UsdGeom, UsdShade, Sdf
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / 'scene.usda'
            stage = Usd.Stage.CreateNew(str(scene))
            parent = UsdGeom.Xform.Define(stage, '/World').GetPrim()
            mesh = UsdGeom.Mesh.Define(stage, '/World/Mesh')
            mesh.GetPrim().CreateAttribute('semantic:class', Sdf.ValueTypeNames.String).Set('a')
            for name in ('Expected', 'Other'):
                material = UsdShade.Material.Define(stage, '/World/' + name)
                shader = UsdShade.Shader.Define(stage, '/World/' + name + '/Shader')
                shader.CreateIdAttr('UsdPreviewSurface')
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            UsdShade.MaterialBindingAPI.Apply(parent).Bind(UsdShade.Material.Get(stage, '/World/Expected'))
            api = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            subset = api.CreateMaterialBindSubset('part', [0])
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(UsdShade.Material.Get(stage, '/World/Other'))
            stage.GetRootLayer().Save()
            before = scene.read_bytes()
            labels = root / 'labels.json'
            materials = root / 'materials.json'
            labels.write_text(json.dumps({'run_id': 'same', 'label_attribute': 'semantic:class', 'classes': {'a': {}}}))
            materials.write_text(json.dumps({'run_id': 'same', 'materials': [{'applies_to_class': 'a', 'path': '/World/Expected'}]}))
            report = inspect(scene, labels, materials)
            self.assertEqual(report['mesh_count'], 1)
            self.assertEqual(report['counts'], {'match': 3, 'mismatch': 3})
            self.assertTrue(all(r['binding_relationship'].startswith('/World.material:') for r in report['rows'] if r['kind'] == 'mesh'))
            self.assertEqual(scene.read_bytes(), before)
            output = root / 'report'
            write_reports(report, output)
            self.assertTrue((output / 'reconciliation.html').is_file())
            with self.assertRaises(FileExistsError):
                write_reports(report, output)


if __name__ == '__main__':
    unittest.main()
