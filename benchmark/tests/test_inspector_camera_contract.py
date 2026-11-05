"""Unit conversion and calibration consistency for the opt-in inspector profile."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import yaml
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('inspector',ROOT/'src/generation/inspector_camera_contract.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class InspectorCameraTests(unittest.TestCase):
    def setUp(self):
        self.source=json.loads((ROOT/'interface/inspector_sensor_reference_v1.json').read_text())['spec']
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'spec.yaml'
        self.path.write_text(yaml.safe_dump(self.source))

    def test_si_to_usd_conversion_across_stage_scales(self):
        for scale in (1.0,0.01):
            mapping=module.load_contract(self.path,scale)
            self.assertAlmostEqual(mapping['usd']['focal_length']*0.1*scale,0.016)
            self.assertAlmostEqual(mapping['usd']['horizontal_aperture']*0.1*scale,2464*3.45e-6)
            self.assertAlmostEqual(mapping['usd']['focus_distance']*scale,20)
            self.assertAlmostEqual(mapping['usd']['clipping_range'][0]*scale,0.01)
            self.assertFalse(mapping['mount_applied_to_flight_body'])

    @unittest.skipUnless(importlib.util.find_spec("pxr"), "USD stage test requires jwst-dt")
    def test_authored_stage_matches_converted_calibration(self):
        from pxr import Usd, UsdGeom
        stage=Usd.Stage.CreateInMemory();UsdGeom.Camera.Define(stage,'/Camera')
        mapping=module.load_contract(self.path,1.0);module.apply_camera(stage,'/Camera',mapping)
        c=UsdGeom.Camera(stage.GetPrimAtPath('/Camera'))
        fx=2464*c.GetFocalLengthAttr().Get()/c.GetHorizontalApertureAttr().Get()
        fy=2056*c.GetFocalLengthAttr().Get()/c.GetVerticalApertureAttr().Get()
        self.assertAlmostEqual(fx,mapping['intrinsics_pixels'][0][0],places=2)
        self.assertAlmostEqual(fy,mapping['intrinsics_pixels'][1][1],places=2)
        self.assertEqual(c.GetFStopAttr().Get(),8)
        self.assertAlmostEqual(c.GetPrim().GetAttribute('exposure:time').Get(),0.005)

    def test_wrong_calibration_is_rejected(self):
        self.source['camera']['intrinsics_pixels'][0][0]=1
        self.path.write_text(yaml.safe_dump(self.source))
        with self.assertRaises(ValueError):module.load_contract(self.path,1.0)

    def test_invalid_stage_scale_or_mount_is_rejected(self):
        for scale in (0,-1,float('nan')):
            with self.assertRaises(ValueError):module.load_contract(self.path,scale)
        with self.assertRaises(ValueError):module.load_contract(self.path,1,'not-a-mount')

    def test_noninteger_resolution_is_rejected(self):
        self.source['camera']['resolution_pixels'][0]=2464.0
        self.path.write_text(yaml.safe_dump(self.source))
        with self.assertRaisesRegex(ValueError,'integer dimensions'):
            module.load_contract(self.path,1.0)

    def test_reversed_clipping_is_rejected(self):
        self.source['camera']['resolved']['near_clip_m']=2_000_000
        self.path.write_text(yaml.safe_dump(self.source))
        with self.assertRaisesRegex(ValueError,'Near clipping'):
            module.load_contract(self.path,1.0)

if __name__=='__main__':unittest.main()
