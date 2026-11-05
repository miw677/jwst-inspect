"""Check ocean optics and retained-source material authoring without a GPU."""

import importlib.util
import json
import os
import threading
import time
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import Activity, knob, sha256
from observatory.ocean_material import (
    OceanMaterial,
    author,
    beckmann_alpha,
    beckmann_alpha_components,
    beckmann_ndf,
    fresnel,
    model_parameters,
    reference_brdf,
    tile_wind_uv,
    uv_raster,
)


class OceanOpticsTests(unittest.TestCase):
    def test_fresnel_independent_trigonometric_form(self):
        ior = model_parameters()["ior"]
        theta = (
            np.linspace(knob("OBS_OCEAN_TEST_MIN_ANGLE_DEG", 0.01), knob("OBS_OCEAN_TEST_MAX_ANGLE_DEG", 89.9), knob("OBS_OCEAN_TEST_ANGLES", 301))
            * np.pi
            / 180
        )
        refracted = np.arcsin(np.sin(theta) / ior)
        expected = 0.5 * ((np.sin(theta - refracted) / np.sin(theta + refracted)) ** 2 + (np.tan(theta - refracted) / np.tan(theta + refracted)) ** 2)
        np.testing.assert_allclose(
            fresnel(np.cos(theta), ior), expected, atol=knob("OBS_OCEAN_OPTICS_ABS_TOL", 1e-10), rtol=knob("OBS_OCEAN_OPTICS_REL_TOL", 1e-9)
        )
        self.assertAlmostEqual(float(fresnel(1.0, ior)), ((ior - 1) / (ior + 1)) ** 2)
        self.assertEqual(float(fresnel(0.0, ior)), 1.0)

    def test_ndf_normalization_and_mean_square_slope(self):
        count = knob("OBS_OCEAN_TEST_WINDS", 5)
        maximum = knob("OBS_OCEAN_TEST_MAX_WIND_M_S", 20.0)
        for speed in np.linspace(0, maximum, count):
            alpha = float(beckmann_alpha(speed))
            integral = quad(lambda mu: float(beckmann_ndf(mu, alpha)) * mu * 2 * np.pi, 0, 1, epsabs=knob("OBS_OCEAN_OPTICS_ABS_TOL", 1e-10))[0]
            moment = quad(lambda mu: float(beckmann_ndf(mu, alpha)) * (1 - mu * mu) / mu * 2 * np.pi, 0, 1, epsabs=knob("OBS_OCEAN_OPTICS_ABS_TOL", 1e-10))[0]
            np.testing.assert_allclose([integral, moment], [1, alpha * alpha], atol=knob("OBS_OCEAN_OPTICS_ABS_TOL", 1e-10))

    def test_reciprocity_and_hemispherical_passivity(self):
        p = model_parameters()
        rho = 1 - float(fresnel(1.0, p["ior"]))
        nodes, weights = np.polynomial.legendre.leggauss(knob("OBS_OCEAN_TEST_QUADRATURE_N", 192))
        mu = (nodes + 1) / 2
        weights = weights / 2
        count = knob("OBS_OCEAN_TEST_AZIMUTHS", 768)
        phi = np.arange(count) * 2 * np.pi / count
        outgoing = np.stack(np.broadcast_arrays(np.sqrt(1 - mu[:, None] ** 2) * np.cos(phi), np.sqrt(1 - mu[:, None] ** 2) * np.sin(phi), mu[:, None]), axis=-1)
        for speed in np.linspace(knob("OBS_OCEAN_TEST_MIN_WIND_M_S", 0.0), knob("OBS_OCEAN_TEST_MAX_WIND_M_S", 20.0), knob("OBS_OCEAN_TEST_ENERGY_WINDS", 3)):
            for cosine in np.linspace(knob("OBS_OCEAN_TEST_MIN_INCIDENCE_COSINE", 0.1), 1.0, knob("OBS_OCEAN_TEST_INCIDENCES", 4)):
                incoming = np.array([np.sqrt(1 - cosine * cosine), 0, cosine])
                alpha = float(beckmann_alpha(speed))
                value = reference_brdf(incoming, outgoing, alpha, rho, p["ior"])
                reverse = reference_brdf(outgoing, incoming, alpha, rho, p["ior"])
                np.testing.assert_allclose(value, reverse, atol=knob("OBS_OCEAN_OPTICS_ABS_TOL", 1e-10))
                reflected = float(np.sum(value * mu[:, None] * weights[:, None]) * 2 * np.pi / count)
                self.assertLessEqual(reflected, 1 + knob("OBS_OCEAN_ENERGY_ABS_TOL", 1e-4))
                self.assertGreaterEqual(reflected, 0)

    def test_invalid_wind_and_angles_are_rejected(self):
        for value in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                beckmann_alpha(value)
        for value in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                fresnel(value, model_parameters()["ior"])


class OceanMaterialSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("OBS_OCEAN_MATERIAL_VALIDATION_ROOT")
        if not value:
            raise unittest.SkipTest("Set OBS_OCEAN_MATERIAL_VALIDATION_ROOT to an isolated private candidate")
        cls.directory = Path(value)
        cfg = json.loads((cls.directory / "inputs.json").read_text())
        cls.root = Path(cfg["attempt"])
        cls.tile = json.loads(Path(cfg["tile_manifest"]).read_text())
        cls.service = OceanMaterial(cls.root, cls.directory / "cache")
        cls.epoch = cls.service.wind.times[0]
        cls.prepared = cls.service.prepare(cls.epoch)

    @classmethod
    def tearDownClass(cls):
        cls.service.close()

    def test_native_source_grid_parameters_and_cache_reuse(self):
        import rasterio

        row = self.prepared
        wind = self.service.wind
        lon, lat = np.meshgrid(wind.longitude, wind.latitude)
        sample = wind.sample(self.epoch, lon, lat)
        with rasterio.open(row["texture"]) as image:
            field = image.read()[:, ::-1, :]
        self.assertTrue(sample["valid"].all(), "the packing assertions assume the assimilated grid is valid everywhere")
        upwind, crosswind = beckmann_alpha_components(sample["speed_m_s"])
        np.testing.assert_allclose(field[0], upwind, rtol=np.finfo(np.float32).eps)
        np.testing.assert_array_equal(field[1], sample["valid"])
        np.testing.assert_allclose(field[2], np.arctan2(sample["east_north_m_s"][..., 1], sample["east_north_m_s"][..., 0]), atol=1e-6)
        np.testing.assert_allclose(field[3], crosswind, rtol=np.finfo(np.float32).eps)
        self.assertEqual(len(field), 4)
        self.assertEqual(list(field.shape[1:]), [len(wind.latitude), len(wind.longitude)])
        before = Path(row["manifest"]).stat().st_mtime_ns
        reused = self.service.prepare(self.epoch)
        self.assertEqual(reused["manifest_sha256"], row["manifest_sha256"])
        self.assertEqual(Path(row["manifest"]).stat().st_mtime_ns, before)

    def test_anisotropic_components_and_rayleigh_sky_derivation(self):
        parameters = model_parameters()
        upwind, crosswind = beckmann_alpha_components(np.array([0.0, 7.0]), parameters)
        # calm sea: the upwind variance rests on the numerical floor while the crosswind keeps the Cox-Munk intercept
        self.assertLess(upwind[0], crosswind[0])
        np.testing.assert_allclose(upwind[0], np.sqrt(parameters["slope_variance_floor"]))
        np.testing.assert_allclose(
            upwind[1] ** 2 + crosswind[1] ** 2,
            parameters["slope_crosswind_intercept"] + (parameters["slope_upwind_per_m_s"] + parameters["slope_crosswind_per_m_s"]) * 7.0,
            rtol=1e-12,
        )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            beckmann_alpha_components(np.array([-1.0]), parameters)
        sky = self.prepared["sky_reflection"]
        self.assertEqual(sky["status"], "derived")
        red, green, blue = sky["chromaticity_rgb_luminance_one"]
        # the Rayleigh weighting blues the solar spectrum
        self.assertGreater(blue, red)
        self.assertGreater(blue, green)
        np.testing.assert_allclose(sky["radiance_rgb"], np.asarray(sky["chromaticity_rgb_luminance_one"]) * sky["diffuse_fraction"])
        self.assertEqual(sky["diffuse_fraction"], parameters["sky_diffuse_fraction"])
        self.assertIn("solar_spectrum", sky)

    def test_explicit_reference_epoch_and_missing_date(self):
        unsupported = self.service.wind.times[-1] + np.timedelta64(1, "D")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.service.prepare(unsupported)
        result = self.service.prepare(unsupported, reference_utc=self.epoch)
        self.assertEqual(result["epoch_mode"], "explicit reference")
        self.assertNotEqual(result["wind_utc"], result["simulation_utc"])
        self.assertEqual(result["water_leaving"]["reference_period"], self.tile["ocean_color"]["reference_period"])

    def test_tile_mapping_and_authored_provenance(self):
        import rasterio
        from pxr import Usd, UsdShade

        texture = Path(self.tile["directory"]) / "ocean_color.tif"
        with rasterio.open(texture) as image:
            offset, scale = tile_wind_uv(self.tile, (image.height, image.width), self.prepared)
            gutter = (image.width - self.tile["texture_pixels"]) / 2
            edge = gutter / image.width
        west, south, east, north = self.tile["bounds_deg"]
        dx, dy = self.prepared["coordinate_spacing_deg"]
        lon0, lat0 = self.prepared["coordinate_origin_deg"]
        height, width = self.prepared["shape"]
        expected = np.array(
            [
                [((west - lon0) / dx + 0.5) / width, ((south - lat0) / dy + 0.5) / height],
                [((east - lon0) / dx + 0.5) / width, ((north - lat0) / dy + 0.5) / height],
            ]
        )
        np.testing.assert_allclose(offset + np.array([[edge, edge], [1 - edge, 1 - edge]]) * scale, expected)
        stage = Usd.Stage.CreateInMemory()
        material, record = author(stage, "/Ocean", self.tile, self.prepared)
        shader = UsdShade.Shader(stage.GetPrimAtPath("/Ocean/WindSurface"))
        self.assertEqual(shader.GetSourceAsset("mdl").path, str(STUDY / "assets/materials/observatory/OceanSurface.mdl"))
        np.testing.assert_allclose(list(shader.GetInput("sky_radiance").Get()), self.prepared["sky_reflection"]["radiance_rgb"], rtol=1e-6)
        self.assertEqual(record["sky_reflection"]["status"], self.prepared["sky_reflection"]["status"])
        self.assertEqual(record["prepared_manifest_sha256"], sha256(self.prepared["manifest"]))
        self.assertEqual(record["color_missing_mode"], self.tile["ocean_color"]["missing_mode"])
        self.assertEqual(record["measured_color_coverage"], self.tile["ocean_color"]["mean_measured_coverage_on_water"])
        self.assertTrue(material.GetSurfaceOutput("mdl").HasConnectedSource())
        stage.Export(str(self.directory / "ocean_material.usda"))
        (self.directory / "material_record.json").write_text(json.dumps(record, indent=2) + "\n")

    def runtime_fixture(self, epoch):
        from pxr import Usd

        from observatory.terrain_runtime import TerrainRuntime

        runtime = SimpleNamespace(
            root=self.directory / "runtime" / self._testMethodName,
            session="cpu-ocean-integration",
            stage=Usd.Stage.CreateInMemory(),
            units=1000.0,
            snapshot={"clock": {"utc": str(epoch)}},
            activity=Activity(self.directory / "runtime" / self._testMethodName),
        )
        # the fixture root stands in for an attempt root, which always carries the solar photometry pointer the reflected-skylight derivation reads
        photometry = runtime.root / "outputs/solar/photometry/latest.json"
        photometry.parent.mkdir(parents=True, exist_ok=True)
        photometry.write_bytes((self.root / "outputs/solar/photometry/latest.json").read_bytes())
        colorimetry = runtime.root / "inputs/sky/colorimetry"
        colorimetry.mkdir(parents=True, exist_ok=True)
        for name in ("CIE_xyz_1931_2deg.csv", "CIE_xyz_1931_2deg.csv_metadata.json"):
            (colorimetry / name).write_bytes((self.root / "inputs/sky/colorimetry" / name).read_bytes())
        with (
            patch("observatory.terrain_runtime.TileFactory", return_value=SimpleNamespace(close=lambda: None)),
            patch("observatory.terrain_runtime.CoastalNavigation", return_value=None),
            patch("observatory.terrain_runtime.OceanMaterial", return_value=self.service),
        ):
            terrain = TerrainRuntime(runtime)
            terrain.ocean_init.result()
        terrain.author("Earth", tuple(self.tile["tile"]), self.tile, None)
        return terrain, runtime

    def advance_until(self, terrain, predicate):
        changed = time.monotonic()
        last = None
        while not predicate():
            terrain.update_ocean()
            current = (terrain.ocean_status, len(terrain.ocean_apply_queue))
            if current != last:
                changed = time.monotonic()
                last = current
            if time.monotonic() - changed > knob("OBS_OCEAN_TEST_STALL_S", 30.0):
                self.fail(f"ocean fixture stopped progressing: {terrain.ocean_state()}")
            time.sleep(knob("OBS_OCEAN_TEST_POLL_S", 0.005))

    def test_runtime_reference_applies_on_main_thread_and_preserves_mesh(self):
        from pxr import UsdGeom, UsdShade

        from observatory.ocean_material import author as real_author

        startup = self.service.wind.times[0] - np.timedelta64(1, "D")
        terrain, runtime = self.runtime_fixture(startup)
        main = threading.get_ident()
        threads = {"prepare": [], "author": []}
        prepare = self.service.prepare

        def recorded_prepare(*args, **kwargs):
            threads["prepare"].append(threading.get_ident())
            return prepare(*args, **kwargs)

        def recorded_author(*args, **kwargs):
            threads["author"].append(threading.get_ident())
            return real_author(*args, **kwargs)

        try:
            self.advance_until(terrain, lambda: terrain.ocean_status == "unavailable")
            self.assertIsNone(terrain.ocean_prepared)
            mesh = UsdGeom.Mesh(runtime.stage.GetPrimAtPath("/World/Bodies/Earth/Terrain/T_0_0_0/Ocean"))
            points = np.array(mesh.GetPointsAttr().Get())
            indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
            with (
                patch.object(self.service, "prepare", side_effect=recorded_prepare),
                patch("observatory.terrain_runtime.author_ocean", side_effect=recorded_author),
            ):
                pending = terrain.set_ocean(reference_utc="nearest")
                self.assertFalse(pending.future.done())
                retained = {
                    name: getattr(terrain, name)
                    for name in ("pool", "future", "coastal_future", "ocean_init", "ocean_request", "loaded", "geometry", "manifests")
                }
                terrain.initialize_ocean()
                for name, value in retained.items():
                    self.assertIs(getattr(terrain, name), value)
                self.advance_until(terrain, pending.future.done)
                record = pending.future.result()
                self.assertEqual(record["epoch_mode"], "explicit reference")
                self.assertEqual(np.datetime64(record["wind_utc"]), self.service.wind.times[0])
                self.assertEqual(record["reference_selection"], "nearest retained center to startup UTC")
                self.assertTrue(threads["prepare"] and all(value != main for value in threads["prepare"]))
                self.assertTrue(threads["author"] and all(value == main for value in threads["author"]))
                np.testing.assert_array_equal(mesh.GetPointsAttr().Get(), points)
                np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), indices)
                next_path = Path(self.tile["directory"]).parent / "0_1_0/manifest.json"
                next_tile = json.loads(next_path.read_text())
                terrain.author("Earth", tuple(next_tile["tile"]), next_tile)
                material = UsdShade.Material(runtime.stage.GetPrimAtPath("/World/Bodies/Earth/Terrain/T_0_1_0/Looks/Ocean"))
                self.assertTrue(material.GetSurfaceOutput("mdl").HasConnectedSource())
            persisted = json.loads((runtime.root / "outputs/ocean/material/sessions" / f"{runtime.session}.json").read_text())
            self.assertEqual(persisted["reference_utc"], str(self.service.wind.times[0]))
        finally:
            terrain.close()
            terrain.pool.shutdown(wait=True)

    def test_runtime_rejects_stale_simulation_epoch_and_closes_request(self):
        terrain, runtime = self.runtime_fixture(self.epoch)
        try:
            pending = terrain.set_ocean()
            runtime.snapshot["clock"]["utc"] = str(self.epoch + np.timedelta64(1, "s"))
            self.advance_until(terrain, pending.future.done)
            with self.assertRaisesRegex(RuntimeError, "epoch changed"):
                pending.future.result()
            self.assertIsNone(terrain.ocean_prepared)
            self.assertEqual(terrain.ocean_status, "failed")
            waiting = terrain.set_ocean(reference_utc="nearest")
            terrain.close()
            self.assertTrue(waiting.future.cancelled())
        finally:
            if not terrain.closed:
                terrain.close()
            terrain.pool.shutdown(wait=True)

    def test_uv_warning_scope_keeps_geographic_source_warnings(self):
        import rasterio
        from rasterio.errors import NotGeoreferencedWarning

        path = self.directory / "uv_warning.tif"
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with uv_raster(path, "w", driver="GTiff", width=1, height=1, count=1, dtype="float32") as image:
                image.write(np.ones((1, 1, 1), dtype=np.float32))
            self.assertFalse(any(isinstance(row.message, NotGeoreferencedWarning) for row in captured))
            with rasterio.open(path):
                pass
            self.assertTrue(any(isinstance(row.message, NotGeoreferencedWarning) for row in captured))


@unittest.skipUnless(importlib.util.find_spec("OpenEXR"), "OpenEXR is pinned in the venv lane only; the container lane skips the native reference analysis")
class OceanNativeReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        spec = importlib.util.spec_from_file_location("ocean_native_analysis", STUDY / "src/observatory/cli/validate/analyze_ocean_material.py")
        cls.analysis = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.analysis)

    def test_independent_normal_incidence_brdf(self):
        p = model_parameters()
        alpha = float(beckmann_alpha(0.0))
        rho = np.full(3, p["slope_intercept"])
        direction = np.array([0.0, 0.0, 1.0])
        expected = ((p["ior"] - 1) / (p["ior"] + 1)) ** 2 / (4 * np.pi * alpha * alpha) + rho / np.pi
        actual = self.analysis.independent_brdf(direction, direction, direction, alpha, rho, p["ior"], True)
        np.testing.assert_allclose(actual, expected, rtol=knob("OBS_OCEAN_OPTICS_REL_TOL", 1e-9))

    def test_finite_solar_disk_lambert_integral(self):
        p = model_parameters()
        rho = np.full(3, p["slope_intercept"])
        distance = knob("OBS_OCEAN_TEST_ANALYTIC_DISTANCE", 100.0)
        radius = knob("OBS_OCEAN_TEST_ANALYTIC_RADIUS", 1.0)
        illum = knob("OBS_OCEAN_TEST_ANALYTIC_ILLUMINANCE", 1.0)
        point = np.zeros((1, 1, 3))
        outgoing = np.array([[[0.0, 0.0, 1.0]]])
        normal = np.array([0.0, 0.0, 1.0])
        for angle in (0.0, np.pi / 3):
            capture = {
                "sample": {"reflectance": rho.tolist(), "alpha": float(beckmann_alpha(0.0))},
                "ior": p["ior"],
                "mode": "mdl_missing",
                "exposure_scale": 1.0,
                "light": {
                    "center_m": [distance * np.sin(angle), 0.0, distance * np.cos(angle)],
                    "radius_m": radius,
                    "reference_distance_m": distance,
                    "illuminance_lux": illum,
                    "color": [1.0, 1.0, 1.0],
                },
            }
            actual = self.analysis.disk_radiance(point, outgoing, normal, capture, 4, 16)
            np.testing.assert_allclose(actual[0, 0], rho * illum * np.cos(angle) / np.pi, rtol=knob("OBS_OCEAN_OPTICS_REL_TOL", 1e-9))

    def test_camera_center_ray_and_plate_intersection(self):
        capture = {
            "camera": {
                "eye_m": [0.0, 1.0, 0.0],
                "rotation": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                "focal_length": 1.0,
                "horizontal_aperture": 2.0,
            },
            "plate": {"center_m": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0], "half_width_m": 1.0},
        }
        region, points, outgoing, normal, valid = self.analysis.plate_rays(capture, (3, 3), 1.0)
        np.testing.assert_allclose(points[1, 1], np.zeros(3))
        np.testing.assert_allclose(outgoing[1, 1], normal)
        self.assertTrue(valid.all())

    def grazing_fixture(self):
        from observatory.frames import look_rotation

        incidence = np.radians(knob("OBS_OCEAN_TEST_GRAZING_INCIDENCE_DEG", 70.0))
        view = incidence + np.radians(knob("OBS_OCEAN_TEST_GRAZING_OFFSET_DEG", 12.0))
        distance = knob("OBS_OCEAN_TEST_ANALYTIC_DISTANCE", 100.0)
        eye = knob("OBS_OCEAN_TEST_CAMERA_FACTOR", 3.0) * np.array([-np.sin(view), np.cos(view), 0.0])
        center = np.zeros(3)
        p = model_parameters()
        capture = {
            "camera": {
                "eye_m": eye.tolist(),
                "rotation": look_rotation(eye, center, [0, 0, 1]).tolist(),
                "focal_length": knob("OBS_CAMERA_FOCAL_MM", 24.0),
                "horizontal_aperture": knob("OBS_CAMERA_APERTURE_MM", 36.0),
            },
            "plate": {"center_m": center.tolist(), "normal": [0.0, 1.0, 0.0], "half_width_m": 1.0},
            "sample": {"reflectance": [0.1, 0.2, 0.3], "alpha": float(beckmann_alpha(0.0))},
            "ior": p["ior"],
            "mode": "constant",
            "exposure_scale": 1.0,
            "light": {
                "center_m": [distance * np.sin(incidence), distance * np.cos(incidence), 0.0],
                "radius_m": knob("OBS_OCEAN_TEST_ANALYTIC_RADIUS", 1.0),
                "reference_distance_m": distance,
                "illuminance_lux": knob("OBS_OCEAN_TEST_ANALYTIC_ILLUMINANCE", 1.0),
                "color": [1.0, 1.0, 1.0],
            },
        }
        contract = {
            "center_fraction": knob("OBS_OCEAN_NATIVE_CENTER_FRACTION", 0.25),
            "disk_radial": knob("OBS_OCEAN_NATIVE_DISK_RADIAL", 4),
            "disk_azimuth": knob("OBS_OCEAN_NATIVE_DISK_AZIMUTH", 16),
            "convergence_stride": knob("OBS_OCEAN_TEST_GRAZING_CONVERGENCE_STRIDE", 2),
        }
        shape = (knob("OBS_OCEAN_TEST_GRAZING_HEIGHT", 72), knob("OBS_OCEAN_TEST_GRAZING_WIDTH", 128))
        return capture, contract, shape

    def test_grazing_plate_reference_excludes_only_geometric_background(self):
        capture, contract, shape = self.grazing_fixture()
        region, valid, expected, quadrature = self.analysis.plate_reference(capture, shape, contract)
        _, points, outgoing, normal, geometric = self.analysis.plate_rays(capture, shape, contract["center_fraction"])
        self.assertTrue(valid.any())
        self.assertTrue((~valid).any())
        self.assertTrue(np.any(outgoing @ normal < 0))
        np.testing.assert_array_equal(valid, geometric)
        self.assertTrue(np.isnan(expected[~valid]).all())
        vector = np.asarray(capture["light"]["center_m"]) - points[valid]
        distance = np.linalg.norm(vector, axis=-1)
        incident_cosine = (vector @ normal) / distance
        exact = (
            np.asarray(capture["sample"]["reflectance"])
            * capture["light"]["illuminance_lux"]
            / np.pi
            * (incident_cosine * (capture["light"]["reference_distance_m"] / distance) ** 2)[:, None]
        )
        np.testing.assert_allclose(expected[valid], exact, rtol=knob("OBS_OCEAN_OPTICS_REL_TOL", 1e-9))
        self.assertLessEqual(quadrature, knob("OBS_OCEAN_NATIVE_QUADRATURE_REL_TOL", 1e-5))

    def test_grazing_mask_does_not_hide_invalid_radiance_on_plate(self):
        capture, contract, shape = self.grazing_fixture()
        for invalid in (0.0, np.nan, np.inf):
            with (
                self.subTest(invalid=invalid),
                patch.object(self.analysis, "disk_radiance", side_effect=lambda points, *args: np.full((len(points), 3), invalid)),
                self.assertRaisesRegex(ValueError, "nonphysical radiance on the finite plate"),
            ):
                self.analysis.plate_reference(capture, shape, contract)

    def test_native_plate_and_control_authoring_match_analytic_contract(self):
        import ast

        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        parsed = ast.parse((STUDY / "src/observatory/native/native_ocean_checks.py").read_text())
        names = {"author_diagnostic_plate", "author_lambert_control"}
        namespace = {"Gf": Gf, "Sdf": Sdf, "UsdGeom": UsdGeom, "UsdShade": UsdShade}
        exec(
            compile(
                ast.Module(body=[node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[]),
                "<native authoring helpers>",
                "exec",
            ),
            namespace,
        )
        stage = Usd.Stage.CreateInMemory()
        plate = namespace["author_diagnostic_plate"](stage, "/Diagnostic/Plate")
        points = np.asarray(plate.GetPointsAttr().Get())
        normals = np.asarray(plate.GetNormalsAttr().Get())
        self.assertEqual(plate.GetNormalsInterpolation(), "vertex")
        self.assertEqual(len(points), len(normals))
        self.assertEqual(len(normals), len(plate.GetFaceVertexIndicesAttr().Get()))
        self.assertTrue(np.all(normals @ np.cross(points[1] - points[0], points[2] - points[0]) > 0))
        source = STUDY / "assets/materials/observatory/LambertReference.mdl"
        material, shader = namespace["author_lambert_control"](stage, "/Diagnostic/Lambert", source)
        self.assertEqual(shader.GetSourceAsset("mdl").path, str(source))
        self.assertEqual(shader.GetSourceAssetSubIdentifier("mdl"), "LambertReference")
        self.assertTrue(material.GetSurfaceOutput("mdl").HasConnectedSource())
        self.assertFalse(shader.GetIdAttr().HasAuthoredValueOpinion())


@unittest.skipUnless(importlib.util.find_spec("OpenEXR"), "OpenEXR is pinned in the venv lane only; the container lane skips the HDR capture path")
class OceanCalibrationOwnershipTests(unittest.TestCase):
    def setUp(self):
        import ast
        import asyncio
        import hashlib
        import importlib.util
        from concurrent.futures import Future

        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
        from test_background_transfer import BackgroundOwnershipTests

        from observatory.frames import look_rotation

        BackgroundOwnershipTests.setUp(self)
        self.r.eye = np.zeros(3)
        self.r.target = np.array([0.0, 0.0, -1.0])
        self.r.rotation = np.eye(3)
        self.r.camera_owned = False
        self.r.focus = "VERITAS"
        self.r.preset = "inspector_overview"
        self.r.snapshot.update(clock={"utc": "2026-09-19T00:00:00"}, states=np.zeros((3, 6)))
        self.r.ref = SimpleNamespace(names=["Sun", "Earth", "Moon"], indices={"Sun": 0, "Earth": 1, "Moon": 2})
        for name in (
            "/World/Bodies",
            "/World/Bodies/Sun",
            "/World/Bodies/Earth",
            "/World/Bodies/Moon",
            "/World/Environment",
            "/World/Inspector",
            "/World/Inspector/MetersToStage",
            "/World/Inspector/Sensors",
        ):
            UsdGeom.Xform.Define(self.r.stage, name)
        self.surface = UsdGeom.Sphere.Define(self.r.stage, "/World/Bodies/Sun/Surface")
        self.light = UsdLux.SphereLight.Define(self.r.stage, "/World/Bodies/Sun/SolarRadiance")
        self.light.CreateRadiusAttr(1.0)
        self.light.CreateTreatAsPointAttr(False)
        self.light.CreateColorAttr(Gf.Vec3f(1.0))
        for name, value in [("photometric:illuminance", 17.0), ("photometric:illuminance:distance", 1000.0)]:
            self.light.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
        self.light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        self.r.camera.GetPrim().CreateAttribute("omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d).Set(Gf.Vec3d(0, 0, -1))

        def render():
            matrix = Gf.Matrix4d(1.0)
            matrix.SetRotateOnly(Gf.Matrix3d(*self.r.rotation.T.flatten().tolist()))
            matrix.SetTranslateOnly(Gf.Vec3d(*((self.r.eye - self.r.origin) / self.r.units)))
            self.r.camera_op.Set(matrix)
            UsdGeom.Imageable(self.r.stage.GetPrimAtPath("/World/Inspector")).GetVisibilityAttr().Set("inherited")

        self.r._render = render
        self.r.stage.GetPrimAtPath("/World/Inspector").GetAttribute("visibility").Set("inherited")
        selected = {"fixture": "accepted CPU lifecycle selection"}
        self.source = self.root / "source.json"
        self.source.write_text("{}")
        self.texture = self.root / "wind.tif"
        self.texture.write_bytes(b"CPU fixture only")
        assets = {name: {"path": str(self.texture), "sha256": sha256(self.texture)} for name in ("color", "mask", "wind", "missing")}
        samples = [{"identifier": i, "reflectance": [0.1, 0.2, 0.3], "alpha": 0.1, "wind_uv": [0.5, 0.5], "textures": assets} for i in range(3)]
        self.prepared = {
            "wind_utc": self.r.snapshot["clock"]["utc"],
            "manifest": str(self.source),
            "manifest_sha256": sha256(self.source),
            "texture": str(self.texture),
            "texture_sha256": sha256(self.texture),
            "identity": {"parameters": {"ior": 1.333, "mask_threshold": 0.5}},
        }
        inputs = (
            {"spectral": {"solar_rgb_lux": [17.0, 17.0, 17.0]}},
            self.prepared,
            samples,
            {"path": str(self.source), "sha256": sha256(self.source)},
            selected,
        )
        self.r.terrain = SimpleNamespace(ocean_selection=selected, ocean_status="applied", ocean_request=None, pool=SimpleNamespace())

        def submit(*args):
            future = Future()
            future.set_result(inputs)
            return future

        self.r.terrain.pool.submit = submit
        script = STUDY / "src/observatory/native/native_ocean_checks.py"
        raw = script.read_bytes()
        self.scope.update(
            asyncio=asyncio,
            json=json,
            os=os,
            Usd=Usd,
            look_rotation=look_rotation,
            observatory_validation_source={"path": str(script), "sha256": hashlib.sha256(raw).hexdigest(), "text": raw.decode()},
        )
        nodes = [node for node in ast.parse(raw).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), self.scope)

        async def capture_result(filename):
            import OpenEXR

            if self.capture_error:
                raise self.capture_error
            OpenEXR.File({}, {"RGBA": self.buffer}).write(str(filename))
            return ["HdrColor"]

        self.scope["capture_viewport_to_file"] = lambda view, filename, **kwargs: SimpleNamespace(wait_for_result=lambda: capture_result(filename))
        self.r.view.frame_info["progression"] = 512
        self.settings.values.update({"/rtx/pathtracing/totalSpp": 512, "/rtx/pathtracing/spp": 1, "/rtx/pathtracing/clampSpp": 32})
        app = self.scope["omni"].kit.app.get_app()
        original_update = app.next_update_async

        async def next_update():
            UsdGeom.Imageable(self.r.stage.GetPrimAtPath("/World/Inspector")).GetVisibilityAttr().Set("inherited")
            self.r.view.frame_info["progression"] = self.settings.get("/rtx/pathtracing/totalSpp")
            await original_update()

        self.scope["omni"].kit.app.get_app = lambda: SimpleNamespace(next_update_async=next_update)
        native = self.root / "logs/fixture/isaac.log"
        native.parent.mkdir(parents=True)
        native.write_text("CPU mocked writer; no native render evidence\n")
        analyzer = STUDY / "src/observatory/cli/validate/analyze_ocean_material.py"
        spec = importlib.util.spec_from_file_location("ocean_owned_analysis", analyzer)
        self.analysis = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.analysis)
        self.original = self.r.stage.GetRootLayer().ExportToString()
        self.saved_settings = dict(self.settings.values)
        self.camera_saved = {name: getattr(self.r, name).copy() for name in ("eye", "target", "origin", "rotation")}

    def run_check(self):
        import asyncio

        with patch.dict("os.environ", {"OBS_OCEAN_TEST_RENDER_SAMPLES": "1", "OBS_OCEAN_RESTORE_SETTLE_FRAMES": "1"}):
            return asyncio.run(self.scope["checks"](self.r))

    def manifest(self):
        return json.loads(max(self.root.rglob("manifest.json"), key=lambda p: p.stat().st_mtime_ns).read_text())

    def assert_restored(self):
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), self.original)
        self.assertEqual(self.settings.values, self.saved_settings)
        self.assertFalse(self.r.sky.suspended)
        for key, value in self.camera_saved.items():
            np.testing.assert_array_equal(getattr(self.r, key), value)

    def test_all_original_cases_preserve_source_light_and_restore_exact_opinions(self):
        path = self.run_check()
        self.assert_restored()
        data = json.loads(path.read_text())
        self.assertEqual(data["status"], "captures complete")
        self.assertEqual(len(data["captures"]), 18)
        self.assertTrue(self.analysis.validate_isolation(data))
        self.assertEqual(data["acceptance"]["relative_tolerance"], 0.03)
        self.assertNotIn("/World/Inspector", data["hidden_branches"])
        self.assertIn("/World/Inspector/MetersToStage", data["hidden_branches"])
        self.assertIs(data["initial_illumination"]["primary_visibility"], False)
        for source in data["sources"]:
            self.assertEqual(sha256(source["path"]), source["sha256"])
        for capture in data["captures"]:
            self.assertTrue(capture["writer_readback"]["full_decode"])
            self.assertEqual(capture["writer_readback"]["sha256"], capture["sha256"])
        self.assertEqual(data["sampling_contract"]["accumulation_cap"], 1)
        self.assertEqual(data["sampling_contract"]["product_cap"], 1)
        for capture in data["captures"]:
            self.assertEqual(capture["sampling"]["actual_accumulated_samples"], 1)
            self.assertEqual(capture["sampling"]["capture_samples"], 1)

    def test_sample_cap_raises_and_restores_existing_product_opinion(self):
        import asyncio

        from pxr import Sdf

        cap = self.r.stage.GetPrimAtPath(self.r.view.render_product_path).CreateAttribute("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt)
        cap.Set(512)
        cap.SetDocumentation("operator accumulation setting")
        self.original = self.r.stage.GetRootLayer().ExportToString()
        with patch.dict("os.environ", {"OBS_OCEAN_TEST_RENDER_SAMPLES": "2048", "OBS_OCEAN_RESTORE_SETTLE_FRAMES": "1"}):
            path = asyncio.run(self.scope["checks"](self.r))
        self.assert_restored()
        data = json.loads(path.read_text())
        self.assertEqual(len(data["captures"]), 18)
        for capture in data["captures"]:
            self.assertEqual(capture["sampling"]["accumulation_cap"], 2048)
            self.assertEqual(capture["sampling"]["product_cap"], 2048)
            self.assertEqual(capture["sampling"]["actual_accumulated_samples"], 2048)
            self.assertEqual(capture["sampling"]["samples_per_iteration"], 1)
            self.assertEqual(capture["sampling"]["iteration_clamp"], 32)

    def test_invalid_sample_count_fails_before_artifacts_or_mutation(self):
        import asyncio

        for value in ("0", "-1", "1.5", str(int(np.iinfo(np.uint32).max) + 1)):
            with self.subTest(value=value), patch.dict("os.environ", {"OBS_OCEAN_TEST_RENDER_SAMPLES": value}), self.assertRaises(ValueError):
                asyncio.run(self.scope["checks"](self.r))
            self.assert_restored()
            self.assertFalse(list(self.root.rglob("manifest.json")))

    def test_stronger_product_cap_and_ignored_global_cap_are_rejected(self):
        from pxr import Sdf, Usd

        cap = self.r.stage.GetPrimAtPath(self.r.view.render_product_path).CreateAttribute("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt)
        cap.Set(512)
        self.original = self.r.stage.GetRootLayer().ExportToString()
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            cap.Set(256)
        session = self.r.stage.GetSessionLayer().ExportToString()
        with self.assertRaisesRegex(RuntimeError, "accumulation cap did not take effect"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetSessionLayer().ExportToString(), session)
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            cap.GetPrim().RemoveProperty(cap.GetName())
        self.settings.ignore = "/rtx/pathtracing/totalSpp"
        with self.assertRaisesRegex(RuntimeError, "accumulation cap did not take effect"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["captures"], [])

    def test_live_frames_with_stalled_accumulation_fail_and_restore(self):
        counter = iter(range(10000))
        self.scope["time"] = SimpleNamespace(perf_counter=lambda: float(next(counter)))
        self.change = lambda: self.r.view.frame_info.update(progression=0)
        with (
            patch.dict("os.environ", {"OBS_OCEAN_TEST_RENDER_STALL_S": "5"}),
            self.assertRaisesRegex(RuntimeError, "accumulation stopped advancing despite frame activity"),
        ):
            self.run_check()
        self.assertGreater(self.frames, 1)
        self.assert_restored()
        self.assertEqual(self.manifest()["captures"], [])

    def test_repeated_accumulation_resets_cannot_extend_stall_window(self):
        now = [0.0]
        progress = self.scope["OceanSampleProgress"](8, {"frame_number": 0, "progression": 512}, 3.0, clock=lambda: now[0])
        for frame, samples in enumerate((0, 1, 0, 1), 1):
            now[0] = float(frame)
            self.assertFalse(progress.update({"frame_number": frame, "progression": samples}))
        now[0] = 6.0
        with self.assertRaisesRegex(RuntimeError, "accumulation stopped advancing"):
            progress.update({"frame_number": 5, "progression": 1})

    def test_stale_above_cap_count_cannot_satisfy_requested_accumulation(self):
        now = [0.0]
        progress = self.scope["OceanSampleProgress"](2, {"frame_number": 0, "progression": 512}, 10.0, clock=lambda: now[0])
        for frame in (1, 2):
            now[0] = float(frame)
            self.assertFalse(progress.update({"frame_number": frame, "progression": 512}))
        now[0] = 3.0
        self.assertFalse(progress.update({"frame_number": 3, "progression": 1}))
        now[0] = 4.0
        self.assertTrue(progress.update({"frame_number": 4, "progression": 2}))
        self.assertTrue(progress.status()["initial_reset_observed"])

    def test_cancellation_and_writer_error_restore_without_claiming_complete(self):
        import asyncio

        for error in (RuntimeError("writer failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                self.capture_error = error
                with self.assertRaises(type(error)):
                    self.run_check()
                self.assert_restored()
                data = self.manifest()
                self.assertIn("restored_at", data)
                self.assertNotEqual(data["status"], "captures complete")

    def test_inspector_geometry_reveal_is_detected_before_capture(self):
        from pxr import UsdGeom

        def reveal():
            if self.r.sky.suspended:
                UsdGeom.Imageable(self.r.stage.GetPrimAtPath("/World/Inspector/MetersToStage")).GetVisibilityAttr().Set("inherited")

        self.change = reveal
        with self.assertRaisesRegex(RuntimeError, "visibility isolation"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["captures"], [])

    def test_solar_source_change_fails_without_overwriting_external_light_change(self):
        def change():
            if self.r.sky.suspended:
                self.light.GetPrim().GetAttribute("visibleInPrimaryRay").Set(True)

        self.change = change
        with self.assertRaisesRegex(RuntimeError, "illumination changed"):
            self.run_check()
        data = self.manifest()
        self.assertEqual(data["status"], "restoration failed")
        self.assertTrue(self.light.GetPrim().GetAttribute("visibleInPrimaryRay").Get())
        self.assertFalse(self.r.sky.suspended)

    def test_manual_camera_pose_is_not_replaced_by_cleanup(self):
        from pxr import Gf

        moved = Gf.Matrix4d(1.0)
        moved.SetTranslate(Gf.Vec3d(7, 0, 0))

        def change():
            if self.r.sky.suspended:
                self.r.camera_op.Set(moved)
                self.r.eye = self.r.origin + np.array([7.0, 0.0, 0.0])
                self.r.rotation = np.eye(3)

        self.change = change
        with self.assertRaisesRegex(RuntimeError, "navigation interrupted"):
            self.run_check()
        self.assertEqual(self.r.camera_op.Get(), moved)
        self.assertTrue(self.manifest()["interrupted"])
        self.assertFalse(self.r.sky.suspended)

    def test_ignored_restore_keeps_primary_error_and_restores_other_surfaces(self):
        key = "/rtx/post/tonemap/fNumber"
        self.settings.set(key, 11.0)
        original = self.settings.set
        self.settings.set = lambda name, value: original(name, value) if name != key or value != 11.0 else None
        self.capture_error = RuntimeError("original writer")
        with self.assertRaisesRegex(RuntimeError, "original writer"):
            self.run_check()
        self.assertEqual(self.manifest()["status"], "restoration failed")
        self.assertFalse(self.r.sky.suspended)
        self.assertFalse(self.r.stage.GetPrimAtPath("/ObservatoryOceanDiagnostic"))

    def test_operator_layer_choice_survives_without_diagnostic_authorship(self):
        session = self.r.stage.GetSessionLayer()
        original = session.ExportToString()
        self.change = lambda: self.r.stage.SetEditTarget(session)
        with self.assertRaisesRegex(RuntimeError, "controls changed"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetEditTarget().GetLayer(), session)
        for name in ("/ObservatoryOceanDiagnostic", "/Camera", "/Render/Product"):
            self.assertFalse(session.GetPrimAtPath(name))
        self.assertEqual(session.GetPropertyAtPath("/World/Inspector.visibility").default, "inherited")

    def test_another_bound_camera_is_refused_before_mutation(self):
        self.r.view.camera_path = "/World/Inspector/Sensors/PortNavigation"
        with self.assertRaisesRegex(RuntimeError, "operator camera bound"):
            self.run_check()
        self.assert_restored()
        self.assertFalse(list(self.root.rglob("manifest.json")))

    def test_analyzer_rejects_missing_or_corrupted_isolation(self):
        data = json.loads(self.run_check().read_text())
        for case in ("cleanup", "light", "await", "visibility"):
            modified = json.loads(json.dumps(data))
            if case == "cleanup":
                modified["restoration_readback"]["settings_verified"] = False
            elif case == "light":
                modified["captures"][0]["illumination"]["primary_visibility"] = True
            elif case == "await":
                modified["captures"][0]["isolation_observations"] = []
            else:
                modified["captures"][0]["applied_controls"]["hidden_visibility"] = {}
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.analysis.validate_isolation(modified)


if __name__ == "__main__":
    unittest.main()
