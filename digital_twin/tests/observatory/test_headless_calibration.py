"""Verify isolated calibration preparation and camera/light invariants without a GPU."""

import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.calibration import HeadlessCalibrationSession, apply_settings, headless_command, prepare_headless, require_headless_owner
from observatory.common import sha256


class Settings:
    def __init__(self, values, ignore=None):
        self.values = dict(values)
        self.ignore = ignore

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        if key != self.ignore:
            self.values[key] = value


class HeadlessCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.usda"
        self.output = self.root / "outputs/validation/headless"
        self.stage = Usd.Stage.CreateNew(str(self.source))
        UsdGeom.SetStageMetersPerUnit(self.stage, 1000.0)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        for name in ("/World", "/World/Bodies", "/World/Bodies/Sun", "/World/UnneededTarget"):
            UsdGeom.Xform.Define(self.stage, name)
        self.light = UsdLux.SphereLight.Define(self.stage, "/World/Bodies/Sun/SolarRadiance")
        self.light.CreateRadiusAttr(3.0)
        self.light.CreateTreatAsPointAttr(False)
        self.light.CreateColorAttr(Gf.Vec3f(0.7, 0.8, 1.0))
        self.light.GetPrim().CreateAttribute("photometric:illuminance", Sdf.ValueTypeNames.Float).Set(17.0)
        self.camera = UsdGeom.Camera.Define(self.stage, "/ObservatoryCamera")
        self.camera.CreateFocalLengthAttr(0.00024)
        self.camera.CreateHorizontalApertureAttr(0.00036)
        self.camera.CreateExposureFStopAttr(16.0)
        self.camera.CreateExposureIsoAttr(100.0)
        self.camera.CreateExposureTimeAttr(0.005)
        self.camera.CreateExposureResponsivityAttr(1.0)
        self.camera.AddTransformOp()
        self.stage.GetRootLayer().Save()
        self.state = self.root / "state.json"
        self.quality = self.root / "quality.json"
        self.inputs = self.root / "inputs.json"
        self.capture = {
            "identity": {"stage": str(self.source), "session": "retained_fixture"},
            "camera": {
                "path": "/ObservatoryCamera",
                "resolution": [2560, 1440],
                "eye_eclipj2000_m": [1e11, 2e10, 3e9],
                "target_eclipj2000_m": [1e11, 2e10, 3e9 - 20.0],
                "camera_to_eclipj2000": np.eye(3).tolist(),
            },
            "body_names": ["Sun"],
            "snapshot": {"states": [[1e9, 2e9, 3e9, 0.0, 0.0, 0.0]], "clock": {"utc": "2026-09-17T00:00:00.000"}},
            "capture_configuration": {
                "resolution": [2560, 1440],
                "renderer": {"/rtx/rendermode": "PathTracing", "/rtx/pathtracing": {"totalSpp": 512}},
                "camera": {"exposure:fStop": {"type": "float", "value": "2.8"}},
            },
        }
        self.state.write_text(json.dumps(self.capture))
        (self.root / "manifest.json").write_text(json.dumps({"files": [{"path": str(self.state), "sha256": sha256(self.state)}]}))
        self.quality.write_text(
            json.dumps(
                {
                    "resolution": [2560, 1440],
                    "quality": {"/rtx/pathtracing": {"totalSpp": 16}, "/app/runLoops/present": {"rateLimitFrequency": 60}},
                    "radiometry": {"/rtx/pathtracing/radianceBias": 0.0},
                }
            )
        )
        self.inputs.write_text(json.dumps({"scene_sha256": sha256(self.source), "runtime_image_sha256": "pinned_fixture"}))

    def prepare(self):
        def snapshot_fixture(source_root, destination):
            # stands in for readiness.snapshot_source: a frozen source root with one recorded file
            destination = Path(destination)
            destination.mkdir(parents=True)
            (destination / "fixture.py").write_text("source fixture\n")
            return destination, {"sha256": "fixture-source", "files": {"fixture.py": "fixture"}}

        with patch("observatory.calibration.snapshot_source", side_effect=snapshot_fixture):
            return prepare_headless(self.root, self.state, self.quality, self.inputs, self.output)

    def test_preparation_preserves_captured_resolution_exposure_and_solar_prim_without_full_scene(self):
        before = self.source.read_bytes()
        path = self.prepare()
        spec = json.loads(path.read_text())
        stage = Usd.Stage.Open(spec["stage"]["path"])
        self.assertEqual(spec["resolution"], [2560, 1440])
        self.assertEqual(spec["settings"]["/rtx/pathtracing/totalSpp"], 512)
        self.assertAlmostEqual(UsdGeom.Camera(stage.GetPrimAtPath("/ObservatoryCamera")).GetExposureFStopAttr().Get(), 2.8, places=6)
        light = UsdLux.SphereLight(stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance"))
        self.assertEqual(light.GetRadiusAttr().Get(), self.light.GetRadiusAttr().Get())
        self.assertEqual(light.GetColorAttr().Get(), self.light.GetColorAttr().Get())
        self.assertFalse(light.GetTreatAsPointAttr().Get())
        self.assertFalse(stage.GetPrimAtPath("/World/UnneededTarget"))
        self.assertEqual(self.source.read_bytes(), before)
        self.assertIn("/app/runLoops/present/rateLimitFrequency", spec["excluded_presentation_settings"])

    def test_tampered_capture_cannot_prepare_a_new_diagnostic(self):
        self.state.write_text(self.state.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "hash-verified"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_source_and_resolution_mismatch_fail_without_downscaling(self):
        quality = json.loads(self.quality.read_text())
        quality["resolution"] = [1280, 720]
        self.quality.write_text(json.dumps(quality))
        with self.assertRaisesRegex(ValueError, "resolution"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_existing_prepared_directory_is_never_overwritten(self):
        self.output.mkdir(parents=True)
        marker = self.output / "retained"
        marker.write_text("unchanged")
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(marker.read_text(), "unchanged")

    def test_setting_readback_rejects_unavailable_and_ignored_controls(self):
        key = "/rtx/pathtracing/totalSpp"
        with self.assertRaisesRegex(RuntimeError, "lacks"):
            apply_settings(Settings({}), {key: 512})
        with self.assertRaisesRegex(RuntimeError, "differ"):
            apply_settings(Settings({key: 16}, key), {key: 512})
        self.assertEqual(apply_settings(Settings({key: 16}), {key: 512}), {key: 512})

    def test_one_process_command_has_no_observatory_extension_or_visible_window(self):
        command = headless_command("/scratch/spec.json", "/clone/study")
        self.assertIn("--no-window", command)
        self.assertEqual(command.count("--exec"), 1)
        self.assertFalse(any("dt.solar.observatory" in item for item in command))
        self.assertNotIn("--enable", command)

    def test_native_process_cannot_enter_headless_work_or_its_automatic_shutdown(self):
        settings = Settings({"/observatory/calibration/spec": "/scratch/spec.json"})
        require_headless_owner(settings, Path("/scratch/spec.json"), None)
        for observed, runtime in ((Settings({}), None), (settings, SimpleNamespace(Runtime=SimpleNamespace(active_instance=object())))):
            with self.assertRaisesRegex(RuntimeError, "native observatory"):
                require_headless_owner(observed, Path("/scratch/spec.json"), runtime)

    def test_camera_relative_rebase_preserves_copied_finite_source_and_snapshot(self):
        spec = json.loads(self.prepare().read_text())
        stage = Usd.Stage.Open(spec["stage"]["path"])
        view = SimpleNamespace(resolution=spec["resolution"])
        session = HeadlessCalibrationSession(spec, stage, view)
        self.addCleanup(session.terrain.pool.shutdown)
        before = session.snapshot["states"].copy()
        light = stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
        properties = {attr.GetName(): attr.Get() for attr in light.GetAttributes()}
        session.origin = np.array([2e11, -3e10, 4e9])
        session.eye = session.origin + np.array([10.0, 20.0, 30.0])
        session._render()
        np.testing.assert_allclose(np.array(session.camera_op.Get())[3, :3] * session.units + session.origin, session.eye, atol=1e-5)
        np.testing.assert_allclose(np.array(session.sun_op.Get()) * session.units + session.origin, session.snapshot["states"][0, :3], atol=1e-5)
        np.testing.assert_array_equal(session.snapshot["states"], before)
        self.assertEqual(properties, {attr.GetName(): attr.Get() for attr in light.GetAttributes()})

    def test_matrix_modules_do_not_import_or_initialize_observatory_at_library_load(self):
        for name in ("native_ocean_checks.py", "native_background_transfer.py"):
            tree = ast.parse((STUDY / "src/observatory/native" / name).read_text())
            self.assertFalse(any(isinstance(node, ast.ImportFrom) and node.module == "observatory.runtime" for node in tree.body))
            functions = [node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)]
            self.assertTrue(any(any(arg.arg == "runtime" for arg in node.args.args) for node in functions))


if __name__ == "__main__":
    unittest.main()
