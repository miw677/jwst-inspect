"""The Mercury mosaic the observatory binds is a whole-globe simple-cylindrical map whose first row is the north edge and first column the -180 meridian, which is where the build's ellipsoid puts v=1 and u=0."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from observatory import planet_surface
from observatory.build import ellipsoid
from observatory.layout import package_root

CONFIG = planet_surface.config(package_root())["bodies"]["Mercury"]
SHARED = Path(json.loads((package_root() / "config/observatory/observatory.json").read_text())["input_roots"]["surfaces"]) / CONFIG["raw_relpath"]


class PlanetSurfaceTests(unittest.TestCase):
    @unittest.skipUnless(SHARED.is_file(), "the Mercury mosaic is not installed in shared raw")
    def test_mosaic_is_a_whole_globe_with_north_first_and_minus_180_first(self) -> None:
        geo = planet_surface.frame(SHARED, CONFIG["sphere_radius_m"])
        checked = planet_surface.check_global(geo)
        self.assertEqual(checked["raster"], [geo["width"], geo["height"]])
        self.assertEqual(geo["width"], 2 * geo["height"])
        self.assertTrue(np.isclose(geo["extent_deg"]["north"], 90.0) and np.isclose(geo["extent_deg"]["west"], -180.0))
        self.assertEqual(geo["compression"], 1)
        self.assertFalse(geo["tiled"])

    def test_ellipsoid_texture_coordinates_put_minus_180_at_u0_and_north_at_v1(self) -> None:
        stage = Usd.Stage.CreateInMemory()
        mesh = ellipsoid(stage, "/Globe", np.array([2.0, 2.0, 2.0]), 8, 16)
        points = np.asarray(mesh.GetPointsAttr().Get())
        st = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get())
        lon = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
        north = points[:, 2] > 1.999
        self.assertTrue(np.allclose(st[north, 1], 1.0))
        equator = np.abs(points[:, 2]) < 1e-9
        west = equator & np.isclose(np.abs(lon), 180.0, atol=1e-6) & (st[:, 0] < 0.5)
        self.assertTrue(west.any() and np.allclose(st[west, 0], 0.0))
        east = equator & np.isclose(lon, 90.0, atol=1e-6)
        self.assertTrue(np.allclose(st[east, 0], 0.75))

    @unittest.skipUnless(importlib.util.find_spec("cupy"), "the texture resample runs on the device; the CPU oracle lane has no CuPy")
    def test_texture_width_must_divide_the_mosaic(self) -> None:
        band = np.ones((8, 16), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "integer divisor"):
            planet_surface.texture(band, 0.0, 6)


if __name__ == "__main__":
    unittest.main()
