"""The camera-only HMI photosphere bound to the Sun disc at scene build, with the finite light left as the illuminant."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

from observatory import solar
from observatory.common import atomic_json
from observatory.layout import package_root

ATTEMPT = Path(os.environ["OBS_ATTEMPT"]) if os.environ.get("OBS_ATTEMPT") else None
if ATTEMPT is None:
    # the source-backed tests read retained inputs of one attempt; the component suite runner exports its root, a bare run skips them
    raise unittest.SkipTest("OBS_ATTEMPT names the attempt root whose retained inputs these tests read")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipUnless((ATTEMPT / "inputs/sky/colorimetry/CIE_xyz_1931_2deg.csv").is_file(), "retained CIE colorimetry data is needed for the luminance weights")
class PhotosphereBinding(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "inputs/sky").mkdir(parents=True)
        os.symlink(ATTEMPT / "inputs/sky/colorimetry", self.root / "inputs/sky/colorimetry")

    def tearDown(self):
        self.temporary.cleanup()

    def stage(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1000.0)
        UsdGeom.Xform.Define(stage, "/World/Bodies/Sun")
        disc = UsdGeom.Sphere.Define(stage, "/World/Bodies/Sun/Surface")
        light = UsdLux.SphereLight.Define(stage, "/World/Bodies/Sun/SolarRadiance")
        light.CreateRadiusAttr(695700.0)
        light.CreateColorAttr((1.0, 0.98, 0.95))
        light.GetPrim().CreateAttribute("photometric:illuminance", Sdf.ValueTypeNames.Float).Set(128000.0)
        light.GetPrim().CreateAttribute("photometric:illuminance:distance", Sdf.ValueTypeNames.Float).Set(149597870700.0)
        return stage, disc

    def surface(self, covered_rows=6):
        directory = self.root / "outputs/solar/surface/fixture"
        directory.mkdir(parents=True)
        contrast = np.full((8, 16), np.nan, dtype=np.float32)
        contrast[:covered_rows] = np.linspace(0.9, 1.1, 16, dtype=np.float32)[None, :]
        np.save(directory / "contrast.npy", contrast)
        (directory / "continuum_contrast.exr").write_bytes(b"fixture exr bytes")
        manifest = {
            "status": "complete",
            "shape": [8, 16],
            "covered_pixels": int(np.isfinite(contrast).sum()),
            "artifacts": [{"path": "continuum_contrast.exr", "sha256": digest(directory / "continuum_contrast.exr")}],
        }
        atomic_json(directory / "manifest.json", manifest)
        atomic_json(self.root / "outputs/solar/surface/latest.json", {"directory": str(directory), "manifest_sha256": digest(directory / "manifest.json")})
        return directory

    def test_without_a_prepared_surface_nothing_is_bound(self):
        stage, disc = self.stage()
        self.assertIsNone(solar.bind_photosphere(stage, self.root))
        self.assertFalse(UsdShade.MaterialBindingAPI(disc.GetPrim()).GetDirectBinding().GetMaterial())

    def test_photosphere_is_bound_camera_only_with_the_light_as_illuminant(self):
        directory = self.surface()
        stage, disc = self.stage()
        record = solar.bind_photosphere(stage, self.root)
        self.assertEqual(record["material"], "/World/Looks/SolarPhotosphere")
        bound = UsdShade.MaterialBindingAPI(disc.GetPrim()).ComputeBoundMaterial()[0]
        self.assertEqual(str(bound.GetPath()), "/World/Looks/SolarPhotosphere")
        shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/SolarPhotosphere/Shader"))
        self.assertEqual(shader.GetInput("continuum_contrast_map").Get().path, str(directory / "continuum_contrast.exr"))
        module = Path(shader.GetSourceAsset("mdl").path)
        # the module is the attempt's own copy, so a package built from this attempt never names the checkout
        self.assertTrue(module.is_relative_to(Path(self.root).resolve() / "outputs/solar/photosphere"), module)
        self.assertEqual(module.read_bytes(), (package_root() / "assets/materials/observatory/SolarPhotosphere.mdl").read_bytes())
        self.assertEqual(record["mdl"], str(module))
        self.assertTrue(shader.GetInput("use_continuum_contrast").Get())
        self.assertAlmostEqual(shader.GetInput("limb_coefficient").Get(), 0.6, places=6)
        expected = solar.surface_luminance(128000.0, 149597870700.0, 695700.0 * 1000.0, 0.6)
        # the disc emits at the display scale of its luminance (renderer emissive ceiling, D-294); the record keeps the physical value
        self.assertAlmostEqual(shader.GetInput("disk_center_luminance").Get() / (expected * 0.125), 1.0, places=5)
        self.assertAlmostEqual(record["model"]["disk_center_luminance_cd_m2"] / expected, 1.0, places=6)
        self.assertEqual(record["display_scale"], 0.125)
        self.assertEqual(disc.GetPrim().GetAttribute("observatory:photosphereDisplayScale").Get(), 0.125)
        primvar = UsdGeom.PrimvarsAPI(disc.GetPrim()).GetPrimvar("invisibleToSecondaryRays")
        self.assertTrue(primvar.IsDefined())
        self.assertTrue(primvar.Get())
        light = stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
        self.assertTrue(light.IsValid())
        self.assertEqual(UsdGeom.Imageable(light).GetVisibilityAttr().Get(), "inherited")
        self.assertIn("neutral contrast", record["coverage"])
        self.assertLess(record["covered_area_fraction"], 1.0)
        self.assertGreater(record["contrast_normalization"], 0.9)

    def test_changed_texture_bytes_are_refused(self):
        directory = self.surface()
        (directory / "continuum_contrast.exr").write_bytes(b"different bytes")
        stage, _ = self.stage()
        with self.assertRaisesRegex(ValueError, "texture changed"):
            solar.bind_photosphere(stage, self.root)

    def test_incomplete_surface_is_refused(self):
        directory = self.surface()
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["status"] = "partial"
        atomic_json(directory / "manifest.json", manifest)
        atomic_json(self.root / "outputs/solar/surface/latest.json", {"directory": str(directory), "manifest_sha256": digest(directory / "manifest.json")})
        stage, _ = self.stage()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            solar.bind_photosphere(stage, self.root)


if __name__ == "__main__":
    unittest.main()
