import copy
import importlib.util
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/generation'))
from factory.ingestion_check import compare, snapshot


class CompareTests(unittest.TestCase):
    def test_drift_and_missing_mesh_fail(self):
        before = {'/World/M': {'class': 'part', 'renderer_labels': [],
                  'bindings': {'/World/M|full': '/Looks/M'},
                  'subset_indices': {}, 'subset_family_type': ''}}
        after = copy.deepcopy(before)
        after['/World/M']['renderer_labels'] = ['part']
        self.assertEqual(compare(before, after, {'part': {}}), [])
        for field, value in [('class', 'other'), ('renderer_labels', ['part', 'other']),
                             ('bindings', {'/World/M|full': '/Looks/Wrong'}),
                             ('subset_indices', {'subset': [3]}), ('subset_family_type', 'partition')]:
            changed = copy.deepcopy(after)
            changed['/World/M'][field] = value
            self.assertTrue(compare(before, changed, {'part': {}}), field)
        self.assertTrue(compare(before, {}, {'part': {}}))
        self.assertTrue(compare(before, after, {}))

    @unittest.skipUnless(importlib.util.find_spec('pxr'), 'Requires jwst-dt USD')
    def test_real_semantic_manager_and_material_drift(self):
        from pxr import Usd, UsdGeom, UsdShade, Sdf
        from factory.semantics import SemanticManager
        stage = Usd.Stage.CreateInMemory()
        parent = UsdGeom.Xform.Define(stage, '/World').GetPrim()
        mesh = UsdGeom.Mesh.Define(stage, '/World/M').GetPrim()
        mesh.CreateAttribute('semantic:class', Sdf.ValueTypeNames.String).Set('part')
        material = UsdShade.Material.Define(stage, '/World/Looks/M')
        UsdShade.MaterialBindingAPI.Apply(parent).Bind(material)
        before = snapshot(stage, 'semantic:class')
        SemanticManager({'semantics': {'enabled': True, 'path_rules': [{'class': 'part', 'contains': ['/M']}]}}).apply(stage)
        after = snapshot(stage, 'semantic:class')
        self.assertEqual(compare(before, after, {'part': {}}), [])
        other = UsdShade.Material.Define(stage, '/World/Looks/Other')
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(other)
        self.assertTrue(any(x['field'] == 'bindings' for x in compare(before, snapshot(stage, 'semantic:class'), {'part': {}})))


if __name__ == '__main__':
    unittest.main()
