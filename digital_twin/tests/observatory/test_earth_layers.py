"""Verify Earth cloud, night-light, water roughness and smooth ocean-normal contracts."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from observatory import build, terrain_runtime, terrain_tiles
from observatory.ocean_material import beckmann_alpha


def equirectangular(width, height, fill):
    memory = MemoryFile()
    with memory.open(driver="GTiff", width=width, height=height, count=3, dtype="uint8", transform=from_origin(-540, 90, 1080 / width, 180 / height)) as dataset:
        pixels = np.full((3, height, width), fill, dtype=np.uint8)
        pixels[0] = (np.arange(width)[None, :] * 255 // width).astype(np.uint8)
        dataset.write(pixels)
    return memory.open()


class EarthLayers(unittest.TestCase):
    def test_earth_tiles_carry_a_night_crop_and_other_bodies_do_not(self):
        self.assertIn("night.png", terrain_tiles.tile_artifact_names("Earth"))
        self.assertNotIn("night.png", terrain_tiles.tile_artifact_names("Moon"))

    def test_night_crop_shares_the_colour_tile_grid(self):
        factory = terrain_tiles.TileFactory.__new__(terrain_tiles.TileFactory)
        factory.texture_size = 64
        factory.gutter = 2
        factory.images = {"Earth": equirectangular(1080, 180, 40), "EarthNight": equirectangular(2160, 360, 200)}
        bounds = (10.0, 20.0, 15.0, 25.0)
        size = factory.tile_pixels("Earth", bounds)
        colour, (lon, lat) = factory.texture("Earth", bounds, size)
        night = factory.night_texture(bounds, size)
        self.assertEqual(colour.shape, night.shape)
        self.assertEqual(colour.shape[0], size + 2 * factory.gutter)
        self.assertTrue(np.all(night[..., 1] == 200))
        # the night grid follows the colour grid, not the night raster's finer spacing
        self.assertNotEqual(size, factory.texture_size)
        polar_colour, _ = factory.texture("Earth", (0.0, 80.0, 10.0, 90.0), 5)
        polar_night = factory.night_texture((0.0, 80.0, 10.0, 90.0), 5)
        self.assertEqual(polar_colour.shape, polar_night.shape)
        for dataset in factory.images.values():
            dataset.close()

    def test_night_lights_below_the_floor_read_as_unlit(self):
        pixels = np.array([[0, 15, 16, 128, 255]], dtype=np.uint8)
        lifted = terrain_tiles.night_lights_above_floor(pixels, 0.06)
        self.assertEqual(lifted[0, 0], 0)
        self.assertEqual(lifted[0, 1], 0)
        self.assertGreater(lifted[0, 2], 0)
        self.assertEqual(lifted[0, 4], 255)
        self.assertLess(lifted[0, 3], 128)

    def test_default_ocean_roughness_is_the_cox_munk_slope_at_the_climatological_wind(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OBS_OCEAN_ROUGHNESS", None)
            os.environ.pop("OBS_OCEAN_DEFAULT_WIND_M_S", None)
            self.assertAlmostEqual(terrain_runtime.default_ocean_roughness(), float(beckmann_alpha(7.0)))
            self.assertLess(terrain_runtime.default_ocean_roughness(), 0.5)
            self.assertGreater(terrain_runtime.default_ocean_roughness(), 0.04)
        with patch.dict(os.environ, {"OBS_OCEAN_ROUGHNESS": "0.2"}):
            self.assertEqual(terrain_runtime.default_ocean_roughness(), 0.2)

    def test_ocean_mesh_preserves_smooth_geoid_normals_and_surface_keeps_its_field(self):
        stage = Usd.Stage.CreateInMemory()
        data = {
            "points_m": np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float),
            "normals": np.tile([0.0, 0.0, 1.0], (4, 1)),
            "ocean_normals": np.array([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 0.6, 0.8], [-0.6, 0.0, 0.8]]),
            "ocean_points_m": np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float),
            "indices": np.array([0, 1, 2, 3]),
            "uv": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float),
        }
        surface = terrain_runtime.mesh(stage, "/T/Surface", data, 1.0)
        ocean = terrain_runtime.mesh(stage, "/T/Ocean", data, 1.0, "ocean_points_m", "ocean_normals")
        self.assertTrue(surface.GetNormalsAttr().HasAuthoredValue())
        self.assertTrue(ocean.GetNormalsAttr().HasAuthoredValue())
        np.testing.assert_allclose(np.asarray(surface.GetNormalsAttr().Get()), data["normals"])
        np.testing.assert_allclose(np.asarray(ocean.GetNormalsAttr().Get()), data["ocean_normals"])
        self.assertEqual(ocean.GetNormalsInterpolation(), "vertex")
        self.assertEqual(ocean.GetSubdivisionSchemeAttr().Get(), "none")

    def test_cloud_shell_binds_the_cloud_composite_as_opacity_above_the_ellipsoid(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory)
            (inputs / "textures").mkdir()
            Image.fromarray(np.zeros((2, 4), dtype=np.uint8)).save(inputs / "textures/Earth_clouds.png")
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(stage, "/World/Bodies/Earth")
            radii = (6378137.0, 6378137.0, 6356752.3)
            with patch.dict(os.environ, {"OBS_GLOBE_LAT_SEGMENTS": "4", "OBS_GLOBE_LON_SEGMENTS": "8", "OBS_CLOUD_LAYER_ALTITUDE_M": "10000"}):
                shell = build.cloud_shell(stage, "/World/Bodies/Earth", radii, 1000.0, inputs)
            self.assertEqual(str(shell.GetPath()), "/World/Bodies/Earth/Clouds")
            points = np.asarray(shell.GetPointsAttr().Get())
            self.assertAlmostEqual(float(np.max(np.linalg.norm(points, axis=1))), (6378137.0 + 10000.0) / 1000.0, places=3)
            material = UsdShade.MaterialBindingAPI(shell.GetPrim()).ComputeBoundMaterial()[0]
            self.assertEqual(str(material.GetPath()), "/World/Looks/EarthClouds")
            surface = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/EarthClouds/Surface"))
            source = surface.GetInput("opacity").GetConnectedSource()
            self.assertEqual(str(source[0].GetPath()), "/World/Looks/EarthClouds/Clouds")
            self.assertEqual(source[1], "r")
            texture = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/EarthClouds/Clouds"))
            self.assertEqual(texture.GetInput("file").Get().path, str(inputs / "textures/Earth_clouds.png"))
            self.assertEqual(shell.GetPrim().GetAttribute("observatory:layer").Get(), "clouds")
            self.assertTrue(UsdGeom.PrimvarsAPI(shell.GetPrim()).GetPrimvar("doNotCastShadows").Get())

    def test_cloud_shell_refuses_a_missing_texture(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Usd.Stage.CreateInMemory()
            with self.assertRaisesRegex(FileNotFoundError, "fetch earth_layers"):
                build.cloud_shell(stage, "/World/Bodies/Earth", (1.0, 1.0, 1.0), 1.0, Path(directory))


if __name__ == "__main__":
    unittest.main()
