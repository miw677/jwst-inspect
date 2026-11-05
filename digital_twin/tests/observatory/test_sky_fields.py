"""Exercise sky diagnostic ownership and source integrity without a renderer."""

import ast
import asyncio
import copy
import hashlib
import importlib.util
import json
import os
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Gf, Sdf, UsdGeom

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

import test_background_transfer as background_fixtures

from observatory.common import atomic_json, input_directory, knob, sha256
from observatory.frames import look_rotation

script = STUDY / "src/observatory/native/native_sky_fields.py"
raw = script.read_bytes()
nodes = [node for node in ast.parse(raw).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
helpers = {"np": np, "time": time, "knob": knob, "hashlib": hashlib, "json": json, "Path": Path, "sha256": sha256, "input_directory": input_directory}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), helpers)
spec = importlib.util.spec_from_file_location("sky_field_analysis", STUDY / "src/observatory/cli/validate/analyze_sky_fields.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def catalog_fixture(root):
    directory = root / "outputs/sky/catalog"
    directory.mkdir(parents=True)
    records = np.array([(0, 1), (1, 2)], dtype=[("catalog", "u1"), ("source_id", "i8")])
    values = np.ones((2, 8))
    photometry = np.empty(2, dtype=[("catalog", "u1"), ("source_id", "i8"), ("rgb_lux", "f4", (3,))])
    for key in ("catalog", "source_id"):
        photometry[key] = records[key]
    photometry["rgb_lux"] = 1.0
    files = {}
    for name, data in [
        ("source", records),
        ("motion", values),
        ("ids", np.column_stack((records["catalog"].astype(np.int64), records["source_id"]))),
        ("flux", photometry),
    ]:
        path = directory / (name + ".npy")
        np.save(path, data)
        files[name] = {"path": str(path), "sha256": sha256(path)}
    catalog = directory / "manifest.json"
    atomic_json(catalog, {"tiles": [files["source"]]})
    motion_manifest = directory / "motion_manifest.json"
    atomic_json(motion_manifest, {"input": files["source"]})
    motion_dir = root / "outputs/sky/motion"
    motion_dir.mkdir(parents=True)
    motion_path = motion_dir / "motion.npy"
    np.save(motion_path, values)
    motion_manifest = motion_dir / "manifest.json"
    atomic_json(motion_manifest, {"input": files["source"]})
    motion = {
        "path": str(motion_path),
        "sha256": sha256(motion_path),
        "ids_path": files["ids"]["path"],
        "ids_sha256": files["ids"]["sha256"],
        "source_path": files["source"]["path"],
        "source_sha256": files["source"]["sha256"],
    }
    manifest = {
        "identity": {"catalog_sha256": sha256(catalog), "motion_sha256": sha256(motion_manifest)},
        "tiles": [{**files["flux"], "rows": len(records), "motion": motion}],
        "rows": len(records),
        "constants": {"fixture": "analytic identity only"},
    }
    path = root / "radiometry.json"
    atomic_json(path, manifest)
    color = root / "inputs/sky/colorimetry"
    color.mkdir(parents=True)
    for name in ("CIE_xyz_1931_2deg.csv", "CIE_xyz_1931_2deg.csv_metadata.json"):
        (color / name).write_text("analytic identity fixture only")
    return path, manifest, values, photometry["rgb_lux"].copy()


class SkyReadinessTests(unittest.TestCase):
    def test_full_default_matrix_is_preserved(self):
        self.assertEqual(len(helpers["field_plan"]()), 6)
        self.assertEqual({row["horizontal_fov_deg"] for row in helpers["field_plan"]()}, {60.0, 15.0})

    def test_bad_or_duplicate_matrix_is_rejected(self):
        for value in ("0:0,0:0", "0:91", "0:0:1", "nan:0"):
            with patch.dict("os.environ", {"OBS_SKY_FIELD_DIRECTIONS_DEG": value}), self.assertRaises(ValueError):
                helpers["field_plan"]()

    def test_no_python_tick_or_stale_accumulation_acceptance(self):
        clock = [0.0]
        state = helpers["FieldReadiness"]({"frame_number": 10}, 2, 8, 5.0, lambda: clock[0])
        self.assertFalse(state.update({"frame_number": 10, "progression": 8}))
        self.assertFalse(state.update({"frame_number": 11, "progression": 4}))
        self.assertFalse(state.update({"frame_number": 12, "progression": 7}))
        self.assertTrue(state.update({"frame_number": 13, "progression": 8}))

    def test_active_frames_cannot_hide_stalled_sample_count(self):
        clock = [0.0]
        state = helpers["FieldReadiness"]({"frame_number": 0}, 2, 8, 5.0, lambda: clock[0])
        state.update({"frame_number": 1, "progression": 4})
        clock[0] = 6.0
        with self.assertRaisesRegex(RuntimeError, "accumulation stalled"):
            state.update({"frame_number": 2, "progression": 4})

    def test_completed_samples_cannot_hide_frame_stall(self):
        clock = [0.0]
        state = helpers["FieldReadiness"]({"frame_number": 0}, 2, 8, 5.0, lambda: clock[0])
        clock[0] = 6.0
        with self.assertRaisesRegex(RuntimeError, "stopped producing"):
            state.update({"frame_number": 0, "progression": 8})

    def test_absent_and_invalid_counts_fail(self):
        for value in (None, True, -1, 2.5):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                helpers["FieldReadiness"]({"frame_number": 0}, 1, 8, 5.0).update({"frame_number": 1, "progression": value})

    def test_old_higher_cap_waits_for_reset_and_new_accumulation(self):
        clock = [0.0]
        state = helpers["FieldReadiness"]({"frame_number": 0, "progression": 32}, 2, 8, 5.0, lambda: clock[0])
        self.assertFalse(state.update({"frame_number": 1, "progression": 32}))
        self.assertFalse(state.update({"frame_number": 2, "progression": 1}))
        self.assertTrue(state.update({"frame_number": 3, "progression": 8}))
        self.assertTrue(state.state()["initial_reset_observed"])


class SkyOwnershipTests(unittest.TestCase):
    def setUp(self):
        background_fixtures.BackgroundOwnershipTests.setUp(self)
        # the fixture attempt carries its own colorimetry; the shared sky dataset holds the real publication's
        environment = patch.dict(os.environ, {"OBS_INPUT_ROOT_SKY": "attempt"})
        environment.start()
        self.addCleanup(environment.stop)
        self.scope.update(
            asyncio=asyncio,
            json=json,
            input_directory=input_directory,
            look_rotation=look_rotation,
            observatory_validation_source={"path": str(script), "sha256": hashlib.sha256(raw).hexdigest(), "text": raw.decode()},
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), self.scope)
        self.r.eye = np.zeros(3)
        self.r.target = np.array([0.0, 0.0, -1.0])
        self.r.rotation = np.eye(3)
        self.r.camera_owned = False
        self.r.snapshot["clock"] = {"jd_tdb": 2451545.0}
        self.snapshot = self.r.snapshot
        self.r.ref = SimpleNamespace(sky_rotation=lambda: np.eye(3))
        self.camera_before = {name: getattr(self.r, name).copy() for name in ("eye", "target", "rotation", "origin")}
        self.sample = 0
        self.sample_stuck = False

        def render():
            matrix = np.eye(4)
            matrix[:3, :3] = self.r.rotation.T
            matrix[3, :3] = self.r.eye - self.r.origin
            self.r.camera_op.Set(Gf.Matrix4d(*matrix.ravel()))
            self.sample = 0

        self.r._render = render
        path, manifest, parameters, flux = catalog_fixture(self.root)
        self.r.sky.manifest_path = path
        self.r.sky.manifest = manifest
        self.r.sky.parameters = SimpleNamespace(numpy=lambda: parameters.copy())
        self.r.sky.flux = SimpleNamespace(numpy=lambda: flux.copy())
        self.r.sky.pixels = SimpleNamespace(numpy=lambda: self.buffer.copy())
        self.loaded_arrays = (parameters, flux)
        self.r.sky.state = lambda: {
            "catalog": str(path),
            "catalog_sha256": sha256(path),
            "sources": len(parameters),
            "exposure_gain": 1.0,
            "rendered_et": self.r.snapshot["et"],
        }

        def sky_update(**kwargs):
            if self.r.sky.suspended:
                return
            self.settings.set("/rtx/background/source/texture/path", "dynamic://stellar")
            self.sync_product()

        self.r.sky.update = Mock(side_effect=sky_update)
        self.settings.values["/rtx/background/source/texture/path"] = "dynamic://stellar"
        self.sync_product()
        self.settings.values.update({"/rtx/pathtracing/totalSpp": 4, "/rtx/pathtracing/spp": 1, "/rtx/pathtracing/clampSpp": 4})
        self.r.stage.GetPrimAtPath("/Render/Product").CreateAttribute("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt).Set(4)

        async def next_update():
            await asyncio.sleep(0)
            self.frames += 1
            self.r.view.frame_info["frame_number"] = self.frames
            if not self.sample_stuck:
                self.sample = min(self.sample + 1, int(self.settings.get("/rtx/pathtracing/totalSpp")))
            self.r.view.frame_info["progression"] = self.sample
            self.sync_product()
            if self.change:
                self.change()

        self.scope["omni"].kit.app.get_app = lambda: SimpleNamespace(next_update_async=next_update)
        self.original = self.r.stage.GetRootLayer().ExportToString()
        self.saved_settings = dict(self.settings.values)

    def run_check(self, values=None):
        with patch.dict("os.environ", {"OBS_SKY_FIELD_SETTLE_FRAMES": "1", **(values or {})}):
            return asyncio.run(self.scope["check"](self.r))

    def manifest(self):
        return json.loads(max((self.root / "outputs/validation/sky_fields").rglob("manifest.json"), key=lambda p: p.stat().st_mtime_ns).read_text())

    def assert_restored(self):
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), self.original)
        self.assertEqual(self.settings.values, self.saved_settings)
        self.assertFalse(self.r.sky.suspended)
        self.assertIs(self.r.snapshot, self.snapshot)
        self.assertFalse(self.r.camera_owned)
        for name, value in self.camera_before.items():
            np.testing.assert_array_equal(getattr(self.r, name), value)

    def test_complete_matrix_retains_inputs_native_buffers_and_exact_restoration(self):
        path = self.run_check()
        self.assert_restored()
        data = json.loads(path.read_text())
        self.assertEqual(len(data["cases"]), 6)
        self.assertTrue(analysis.validate_manifest(data))
        self.assertEqual(data["acceptance"]["flux_relative_tolerance"], 0.03)
        self.assertEqual(data["acceptance"]["centroid_tolerance_px"], 0.25)
        for case in data["cases"]:
            self.assertEqual(case["readiness"]["actual_accumulated_samples"], 4)
            self.assertEqual(case["native_capture"]["submission_count"], 1)
            self.assertEqual(case["native_capture"]["callback_count"], 1)
            self.assertEqual(case["camera_contract"]["resolution"], [100, 40])
            self.assertEqual(case["sky"]["exposure_gain"], 1)

    def test_failed_and_cancelled_writer_restore_and_preserve_primary_failure(self):
        for error in (RuntimeError("writer failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                self.capture_error = error
                with self.assertRaises(type(error)):
                    self.run_check()
                self.assert_restored()
                self.assertIn("restored_at", self.manifest())
                with self.assertRaises(ValueError):
                    analysis.validate_manifest(self.manifest())

    def test_operator_camera_move_survives_cleanup(self):
        moved = Gf.Matrix4d(1.0)
        moved.SetTranslate(Gf.Vec3d(1, 2, 3))
        self.change = lambda: self.r.camera_op.Set(moved)
        with self.assertRaisesRegex(RuntimeError, "navigation interrupted"):
            self.run_check()
        self.assertEqual(self.r.camera_op.Get(), moved)
        self.assertTrue(self.manifest()["interrupted"])
        self.assertFalse(self.r.sky.suspended)

    def test_camera_binding_or_focal_change_survives_cleanup(self):
        for kind in ("binding", "focal"):
            with self.subTest(kind=kind):
                self.change = (
                    (lambda: setattr(self.r.view, "camera_path", "/Manual")) if kind == "binding" else lambda: self.r.camera.GetFocalLengthAttr().Set(37.0)
                )
                with self.assertRaisesRegex(RuntimeError, "optics interrupted"):
                    self.run_check()
                self.assertTrue(self.manifest()["interrupted"])
                if kind == "binding":
                    self.assertEqual(self.r.view.camera_path, "/Manual")
                    self.r.view.camera_path = str(self.r.camera.GetPath())
                else:
                    self.assertEqual(self.r.camera.GetFocalLengthAttr().Get(), 37.0)

    def test_world_leak_fails_before_capture(self):
        def reveal():
            if self.r.sky.suspended:
                UsdGeom.Imageable(self.r.stage.GetPrimAtPath("/World")).GetVisibilityAttr().Set("inherited")

        self.change = reveal
        with self.assertRaisesRegex(RuntimeError, "visibility isolation was lost"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["cases"], [])

    def test_product_replacement_fails_before_capture(self):
        def replace():
            if self.r.sky.suspended:
                self.r.stage.GetPrimAtPath("/Render/Product").GetAttribute("omni:rtx:background:source:texture:path").Set(Sdf.AssetPath("dynamic://wrong"))

        self.change = replace
        with self.assertRaisesRegex(RuntimeError, "render-product background differs"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["cases"], [])

    def test_ignored_override_and_sample_cap_fail(self):
        self.settings.ignore = "/rtx/rtpt/fp32Target"
        with self.assertRaisesRegex(RuntimeError, "did not take effect"):
            self.run_check({"OBS_SKY_FIELD_FP32": "on"})
        self.assert_restored()
        self.settings.ignore = "/rtx/pathtracing/totalSpp"
        with self.assertRaisesRegex(RuntimeError, "cap changed"):
            self.run_check({"OBS_SKY_FIELD_RENDER_SAMPLES": "8"})
        self.assert_restored()

    def test_ignored_cleanup_does_not_hide_writer_failure(self):
        key = "/rtx/pathtracing/optixDenoiser/enabled"
        original = self.settings.set

        def ignored(name, value):
            if not (name == key and value is True):
                original(name, value)

        self.settings.set = ignored
        self.capture_error = RuntimeError("original writer failure")
        with self.assertRaisesRegex(RuntimeError, "original writer failure"):
            self.run_check({"OBS_SKY_FIELD_DENOISER": "off"})
        data = self.manifest()
        self.assertEqual(data["status"], "restoration failed")
        self.assertIn("restoration differs", data["restoration_error"])
        self.assertIn("original writer failure", data["primary_error"])

    def test_immutable_source_and_catalog_ordering_reject_changes(self):
        args = (self.root, self.r.sky.manifest_path, self.r.sky.manifest, *self.loaded_arrays)
        self.scope["catalog_contract"](*args)
        values = self.loaded_arrays[0].copy()
        values[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "active sky arrays"):
            self.scope["catalog_contract"](*args[:3], values, self.loaded_arrays[1])
        tile = self.r.sky.manifest["tiles"][0]
        data = np.load(tile["path"])
        data["source_id"] = data["source_id"][::-1]
        np.save(tile["path"], data)
        tile["sha256"] = sha256(tile["path"])
        atomic_json(self.r.sky.manifest_path, self.r.sky.manifest)
        with self.assertRaisesRegex(ValueError, "ordering differ"):
            self.scope["catalog_contract"](*args)

    def test_motion_ids_require_generator_shape_type_and_semantics(self):
        tile = self.r.sky.manifest["tiles"][0]["motion"]
        original = np.load(tile["ids_path"])
        args = (self.root, self.r.sky.manifest_path, self.r.sky.manifest, *self.loaded_arrays)
        candidates = [
            original[:, ::-1],
            original.astype(np.float64),
            original.ravel(),
            np.array([(0, 1), (1, 2)], dtype=[("catalog", "u1"), ("source_id", "i8")]),
        ]
        for value in candidates:
            np.save(tile["ids_path"], value)
            tile["ids_sha256"] = sha256(tile["ids_path"])
            atomic_json(self.r.sky.manifest_path, self.r.sky.manifest)
            with self.assertRaisesRegex(ValueError, "row counts differ|generator integer"):
                self.scope["catalog_contract"](*args)

    def test_bad_executed_source_fails_before_mutation(self):
        self.scope["observatory_validation_source"]["sha256"] = "wrong"
        with self.assertRaisesRegex(RuntimeError, "exact execution-source"):
            self.run_check()
        self.assert_restored()
        self.r.sky.update.assert_not_called()

    def test_analyzer_rejects_missing_fields_failed_cleanup_or_lost_isolation(self):
        self.run_check()
        data = self.manifest()
        for mutate in (
            lambda d: d["cases"].pop(),
            lambda d: d.update(status="restoration failed"),
            lambda d: d["cases"][0]["isolation_observations"][0].update(world_visibility="inherited"),
            lambda d: d["cases"][0]["readiness"].update(actual_accumulated_samples=1),
        ):
            value = copy.deepcopy(data)
            mutate(value)
            with self.assertRaises(ValueError):
                analysis.validate_manifest(value)


class RetainedSkyCatalogTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("OBS_SKY_CATALOG_VALIDATION_ROOT"), "requires the complete retained catalog")
    def test_complete_retained_motion_photometry_and_ids(self):
        root = Path(os.environ["OBS_SKY_CATALOG_VALIDATION_ROOT"])
        latest = json.loads((root / "outputs/sky/radiometry/latest.json").read_text())
        path = Path(latest["directory"]) / "manifest.json"
        manifest = json.loads(path.read_text())
        motion = json.loads((Path(manifest["tiles"][0]["motion"]["path"]).parent / "manifest.json").read_text())
        self.assertEqual(motion["identity"]["implementation_sha256"], sha256(STUDY / "src/observatory/cli/data/prepare_sky_motion.py"))
        print(f"Complete sky source audit start manifest={path} rows={manifest['rows']} tiles={len(manifest['tiles'])}", flush=True)
        parameters = np.concatenate([np.load(tile["motion"]["path"], allow_pickle=False) for tile in manifest["tiles"]])
        flux = np.concatenate([np.load(tile["path"], allow_pickle=False)["rgb_lux"] for tile in manifest["tiles"]])
        result = helpers["catalog_contract"](root, path, manifest, parameters, flux)
        self.assertEqual(result["rows"], manifest["rows"])
        self.assertEqual(len(result["tiles"]), 4 * len(manifest["tiles"]) + 3)
        result.update(
            validation="complete retained catalog, motion and photometry including generator-shaped identities; GPU memory agreement remains a native check",
            generators=[
                {"path": str(STUDY / relative), "sha256": sha256(STUDY / relative)}
                for relative in ("src/observatory/cli/data/prepare_sky_motion.py", "src/observatory/cli/data/prepare_sky_radiometry.py")
            ],
        )
        if os.environ.get("OBS_SKY_CATALOG_VALIDATION_OUTPUT"):
            atomic_json(Path(os.environ["OBS_SKY_CATALOG_VALIDATION_OUTPUT"]), result)
        print(f"Complete sky source audit passed rows={result['rows']} catalog_sha256={result['catalog']['sha256']}", flush=True)


if __name__ == "__main__":
    unittest.main()
