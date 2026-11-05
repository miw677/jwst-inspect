"""Verify packed NASA retrievals and native-grid source contracts."""

import json
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from pathlib import Path

import numpy as np

from observatory.ocean_color import decode_packed, nasa_contract, nasa_grid


class OceanColorTests(unittest.TestCase):
    def test_packed_fill_and_range_precede_scale(self):
        values, valid = decode_packed(
            np.array([-32767, -30001, -30000, -25000, 0, 25000, 25001], dtype=np.int16),
            {"_FillValue": -32767, "valid_min": -30000, "valid_max": 25000, "scale_factor": 0.000002, "add_offset": 0.05},
        )
        np.testing.assert_array_equal(valid, [False, False, True, True, True, True, False])
        self.assertTrue(np.isnan(values[0]))
        self.assertLess(values[2], 0.0)
        self.assertAlmostEqual(values[3], 0.0, places=15)

    def test_nan_infinity_and_multiple_missing_markers(self):
        values, valid = decode_packed(np.array([1.0, 2.0, 3.0, np.nan, np.inf]), {"missing_value": [1.0, 2.0]})
        np.testing.assert_array_equal(valid, [False, False, True, False, False])
        self.assertEqual(values[2], 3.0)

    def test_native_grid_accepts_only_source_precision_rounding(self):
        lat = np.array([67.5, 22.5, -22.5, -67.5], dtype=np.float32)
        lon = np.linspace(-157.5, 157.5, 8, dtype=np.float32)
        attrs = {
            "map_projection": "Equidistant Cylindrical",
            "westernmost_longitude": -180,
            "easternmost_longitude": 180,
            "southernmost_latitude": -90,
            "northernmost_latitude": 90,
        }
        result = nasa_grid(lat, lon, attrs)
        self.assertEqual(result["dx"], 45.0)
        with self.assertRaisesRegex(ValueError, "orientation"):
            nasa_grid(lat[::-1], lon, attrs)
        wrong = lat.copy()
        wrong[0] += 0.01
        with self.assertRaises(AssertionError):
            nasa_grid(wrong, lon, attrs)


@unittest.skipUnless(os.environ.get("OBS_TEST_NASA_MANIFEST"), "retained NASA source manifest required")
class RetainedNasaColorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads((Path(__file__).resolve().parents[2] / "config/observatory/nasa_ocean_sources.json").read_text())["reflectance"]
        cls.contract = nasa_contract(Path(os.environ["OBS_TEST_NASA_MANIFEST"]), config, "2025-09")

    def test_contract_selects_all_reflectance_and_excludes_aerosols(self):
        contract = self.contract
        self.assertEqual(len(set(contract["bands_nm"])), len(contract["records"]))
        self.assertTrue(contract["excluded"])
        self.assertIn("not supplied", contract["uncertainty"])
        for row in contract["records"]:
            self.assertEqual(row["field"]["attributes"]["units"], "sr^-1")

    def test_packed_decoder_matches_independent_netcdf_reader(self):
        import netCDF4

        for row in self.contract["records"]:
            with netCDF4.Dataset(row["source"]["path"]) as dataset:
                field = dataset.variables[row["name"]]
                height, width = field.shape
                for start in (0, height // 2, height - 1):
                    field.set_auto_maskandscale(True)
                    reference = field[start : start + 1, :].astype(np.float64)
                    field.set_auto_maskandscale(False)
                    actual, valid = decode_packed(field[start : start + 1, :], row["field"]["attributes"])
                    np.testing.assert_array_equal(valid, ~np.ma.getmaskarray(reference))
                    np.testing.assert_allclose(actual[valid], reference.data[valid], rtol=1e-5, atol=1e-8)
                grid = nasa_grid(np.array(dataset.variables["lat"][:]), np.array(dataset.variables["lon"][:]), row["attributes"])
                self.assertEqual(grid["dx"], 360 / width)


@unittest.skipUnless(os.environ.get("OBS_TEST_OCEAN_CANDIDATE"), "prepared NASA candidate and retained Earth tile required")
class RetainedOceanBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from observatory.ocean_material import OceanMaterial

        cls.root = Path(os.environ["OBS_TEST_ATTEMPT"])
        cls.original_path = Path(os.environ["OBS_TEST_TILE_MANIFEST"])
        cls.tile = json.loads(cls.original_path.read_text())
        cls.directory = Path(os.environ["OBS_TEST_OCEAN_OUTPUT"])
        cls.service = OceanMaterial(cls.root, cls.directory, Path(os.environ["OBS_TEST_OCEAN_CANDIDATE"]))
        cls.bound = cls.service.prepare_tile(cls.tile)
        cls.prepared = cls.service.prepare("2026-09-17T00:00:00", str(cls.service.wind.times[0]))

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def test_color_only_binding_preserves_geometry_and_old_material_assets(self):
        from observatory.common import sha256

        bound = self.bound
        self.assertEqual(bound["directory"], self.tile["directory"])
        self.assertEqual(bound["files"], self.tile["files"])
        self.assertEqual(bound["bounds_deg"], self.tile["bounds_deg"])
        self.assertNotEqual(bound["water_leaving_binding"]["color"], str(Path(self.tile["directory"]) / "ocean_color.tif"))
        for row in self.tile["files"]:
            self.assertEqual(sha256(row["path"]), row["sha256"])
        self.assertEqual(bound["ocean_color"]["provider"], "nasa")
        self.assertEqual(bound["ocean_color"]["source"]["sha256"], self.prepared["water_leaving"]["sha256"])
        self.assertIn("not supplied", bound["ocean_color"]["uncertainty"])
        path = Path(bound["water_leaving_binding"]["manifest"])
        stamp = path.stat().st_mtime_ns
        self.assertEqual(self.service.prepare_tile(self.tile), bound)
        self.assertEqual(path.stat().st_mtime_ns, stamp)

    def test_mdl_binding_uses_candidate_bytes_and_explicit_dated_wind(self):
        from pxr import Usd, UsdShade

        from observatory.ocean_material import author

        stage = Usd.Stage.CreateInMemory()
        material, record = author(stage, "/Ocean", self.bound, self.prepared)
        shader = UsdShade.Shader.Get(stage, "/Ocean/WindSurface")
        self.assertEqual(shader.GetInput("water_leaving").Get().path, self.bound["water_leaving_binding"]["color"])
        self.assertEqual(shader.GetInput("ocean_mask").Get().path, str(Path(self.tile["directory"]) / "ocean.png"))
        self.assertEqual(record["epoch_mode"], "explicit reference")
        self.assertNotEqual(record["simulation_utc"], record["wind_utc"])
        self.assertEqual(record["water_leaving"]["provider"], "nasa")
        altered = {
            **self.bound,
            "water_leaving_binding": {**self.bound["water_leaving_binding"], "color": str(Path(self.tile["directory"]) / "ocean_color.tif")},
        }
        with self.assertRaisesRegex(ValueError, "differs"):
            author(stage, "/Wrong", altered, self.prepared)


@unittest.skipUnless(os.environ.get("OBS_TEST_OCEAN_CANDIDATE"), "prepared NASA candidate and retained Earth tile required")
class OceanRuntimeAdoptionTests(unittest.TestCase):
    def setUp(self):
        import shutil
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch

        from pxr import Usd

        from observatory.common import Activity
        from observatory.terrain_runtime import TerrainRuntime

        source = Path(os.environ["OBS_TEST_ATTEMPT"])
        self.directory = Path(os.environ["OBS_TEST_OCEAN_OUTPUT"]).parent / "runtime" / self._testMethodName
        self.root = self.directory / "attempt"
        self.root.mkdir(parents=True, exist_ok=False)
        self.tile = json.loads(Path(os.environ["OBS_TEST_TILE_MANIFEST"]).read_text())
        self.holds = {}
        self.main_thread = threading.get_ident()
        for kind in ("color", "wind"):
            target = self.root / f"outputs/ocean/{kind}/latest.json"
            target.parent.mkdir(parents=True)
            shutil.copyfile(source / f"outputs/ocean/{kind}/latest.json", target)
        for relative in (
            "outputs/solar/photometry/latest.json",
            "inputs/sky/colorimetry/CIE_xyz_1931_2deg.csv",
            "inputs/sky/colorimetry/CIE_xyz_1931_2deg.csv_metadata.json",
        ):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)

        def acquire(owner, reason):
            self.holds[owner] = reason
            return owner

        def release(token):
            self.holds.pop(token)

        self.runtime = SimpleNamespace(
            root=self.root,
            session="cpu-nasa-ocean-adoption",
            stage=Usd.Stage.CreateInMemory(),
            units=1000.0,
            snapshot={"clock": {"utc": "2026-09-17T00:00:00"}},
            activity=Activity(self.directory),
            capture_hold=None,
            acquire_transport_hold=acquire,
            release_transport_hold=release,
        )
        with (
            patch("observatory.terrain_runtime.TileFactory", return_value=SimpleNamespace(close=lambda: None)),
            patch("observatory.terrain_runtime.CoastalNavigation", return_value=None),
        ):
            self.terrain = TerrainRuntime(self.runtime)
        self.terrain.author("Earth", tuple(self.tile["tile"]), self.tile, None)
        self.advance(lambda: self.terrain.ocean_status == "unavailable")

    def tearDown(self):
        if not self.terrain.closed:
            self.terrain.close()
        self.terrain.pool.shutdown(wait=True)
        self.assertEqual(self.holds, {})

    def advance(self, predicate):
        import time

        from observatory.common import knob

        changed = time.monotonic()
        last = None
        while not predicate():
            self.terrain.update_ocean()
            current = (self.terrain.ocean_status, len(self.terrain.ocean_apply_queue), self.terrain.ocean_work_kind, self.terrain.ocean_applied_tiles)
            if current != last:
                changed = time.monotonic()
                last = current
            if time.monotonic() - changed > knob("OBS_OCEAN_TEST_STALL_S", 30.0):
                self.fail(f"ocean adoption stalled: {self.terrain.ocean_state()}")
            time.sleep(knob("OBS_OCEAN_TEST_POLL_S", 0.005))

    def test_replacement_and_new_tiles_preserve_mesh_and_main_thread_authoring(self):
        import threading
        from unittest.mock import patch

        from pxr import UsdGeom, UsdShade

        from observatory.ocean_material import OceanMaterial, author

        terrain = self.terrain
        token = ("Earth", tuple(self.tile["tile"]))
        mesh = UsdGeom.Mesh(self.runtime.stage.GetPrimAtPath(str(terrain.loaded[token].GetPath()) + "/Ocean"))
        points = np.array(mesh.GetPointsAttr().Get())
        original_pool = terrain.pool
        original_factory_future = terrain.future
        threads = {"prepare": [], "author": []}
        real_prepare = OceanMaterial.prepare_tile

        def prepare(service, *args):
            threads["prepare"].append(threading.get_ident())
            return real_prepare(service, *args)

        def apply(*args, **kwargs):
            threads["author"].append(threading.get_ident())
            return author(*args, **kwargs)

        with patch.object(OceanMaterial, "prepare_tile", prepare), patch("observatory.terrain_runtime.author_ocean", side_effect=apply):
            pending = terrain.set_ocean("nearest", os.environ["OBS_TEST_OCEAN_CANDIDATE"])
            self.assertTrue(self.holds)
            self.advance(pending.future.done)
            record = pending.future.result()
            self.assertEqual(record["water_leaving"]["provider"], "nasa")
            self.assertEqual(record["epoch_mode"], "explicit reference")
            self.assertEqual(self.holds, {})
            np.testing.assert_array_equal(mesh.GetPointsAttr().Get(), points)
            self.assertIs(terrain.pool, original_pool)
            self.assertIs(terrain.future, original_factory_future)
            next_path = Path(self.tile["directory"]).parent / "0_2_0/manifest.json"
            next_tile = json.loads(next_path.read_text())
            new_token = ("Earth", tuple(next_tile["tile"]))
            terrain.author(*new_token, next_tile, None)
            self.assertFalse(terrain.ocean_tile_ready(new_token))
            self.assertEqual(terrain.ocean_status, "streaming")
            self.advance(lambda: terrain.ocean_status == "applied")
            self.assertTrue(terrain.ocean_tile_ready(new_token))
            path = str(terrain.loaded[new_token].GetPath()) + "/Looks/Ocean"
            shader = UsdShade.Shader.Get(self.runtime.stage, path + "/WindSurface")
            self.assertIn("/color_tiles/", shader.GetInput("water_leaving").Get().path)
        self.assertTrue(threads["prepare"] and all(value != self.main_thread for value in threads["prepare"]))
        self.assertTrue(threads["author"] and all(value == self.main_thread for value in threads["author"]))

    def test_failed_color_candidate_preserves_service_and_releases_hold(self):
        old = self.terrain.ocean_service
        invalid = self.directory / "invalid_manifest.json"
        invalid.write_text("{}")
        pending = self.terrain.set_ocean("nearest", str(invalid))
        self.advance(pending.future.done)
        with self.assertRaises(KeyError):
            pending.future.result()
        self.assertIs(self.terrain.ocean_service, old)
        self.assertIsNone(self.terrain.ocean_prepared)
        self.assertEqual(self.terrain.ocean_status, "failed")
        self.assertEqual(self.holds, {})

    def test_cancelled_caller_drains_started_material_work(self):
        pending = self.terrain.set_ocean("nearest", os.environ["OBS_TEST_OCEAN_CANDIDATE"])
        self.terrain.update_ocean()
        self.assertIsNotNone(self.terrain.ocean_future)
        self.assertTrue(pending.future.cancel())
        self.advance(lambda: self.terrain.ocean_request is None)
        self.assertTrue(pending.future.cancelled())
        self.assertEqual(self.terrain.ocean_status, "applied")
        self.assertIsNone(self.terrain.ocean_future)
        self.assertEqual(self.holds, {})

    def test_close_drains_candidate_service_without_native_application(self):
        import threading
        from unittest.mock import patch

        from observatory.ocean_material import OceanMaterial

        entered = threading.Event()
        release = threading.Event()
        created = []
        prepare = OceanMaterial.prepare
        close = OceanMaterial.close
        closed = []

        def blocked(service, *args, **kwargs):
            if service.color.get("provider") == "nasa":
                created.append(service)
                entered.set()
                release.wait()
            return prepare(service, *args, **kwargs)

        def tracked_close(service):
            closed.append(service)
            return close(service)

        with patch.object(OceanMaterial, "prepare", blocked), patch.object(OceanMaterial, "close", tracked_close):
            pending = self.terrain.set_ocean("nearest", os.environ["OBS_TEST_OCEAN_CANDIDATE"])
            self.terrain.update_ocean()
            try:
                from observatory.common import knob

                self.assertTrue(entered.wait(knob("OBS_OCEAN_TEST_STALL_S", 30.0)))
                self.terrain.close()
                self.assertTrue(pending.future.cancelled())
                self.assertEqual(self.holds, {})
            finally:
                release.set()
                self.terrain.pool.shutdown(wait=True)
        self.assertTrue(created)
        self.assertIn(created[0], closed)
        self.assertIsNone(self.terrain.ocean_prepared)

    def test_capture_blocks_adoption_without_hidden_worker(self):
        self.runtime.capture_hold = {"active": True}
        with self.assertRaisesRegex(RuntimeError, "capture"):
            self.terrain.set_ocean("nearest", os.environ["OBS_TEST_OCEAN_CANDIDATE"])
        self.assertIsNone(self.terrain.ocean_future)
        self.assertIsNone(self.terrain.ocean_request)
        self.assertEqual(self.holds, {})


if __name__ == "__main__":
    unittest.main()
