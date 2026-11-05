"""Verify solar diagnostic ownership and native AOV discovery without starting Kit."""

import ast
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender, UsdShade

STUDY = Path(__file__).resolve().parents[2]
SOURCE = STUDY / "src/observatory/native/native_solar_irradiance.py"


class CaptureFixture:
    def __init__(self, names, paths, format_desc):
        self.names = names
        self.paths = paths
        self.format_desc = format_desc
        self.saved = []
        self.result = None

    def capture(self, aov_map, frame_info, hydra_texture, result_handle):
        for name, path in zip(self.names, self.paths, strict=False):
            self.capture_aov(path, aov_map[name])
        self._set_completed(self.names)

    def capture_aov(self, path, aov, format_desc=None):
        self.save_aov_to_file(path, aov, self.format_desc)

    def save_aov_to_file(self, path, aov, format_desc):
        self.saved.append((path, aov["name"], format_desc))

    def _set_completed(self, result):
        self.result = result


tree = ast.parse(SOURCE.read_text())
scope = {
    "traceback": traceback,
    "uuid": uuid,
    "json": json,
    "asyncio": asyncio,
    "time": time,
    "os": os,
    "hashlib": hashlib,
    "Path": Path,
    "np": np,
    "Gf": Gf,
    "Sdf": Sdf,
    "Usd": Usd,
    "UsdGeom": UsdGeom,
    "UsdShade": UsdShade,
    "MultiAOVFileCapture": CaptureFixture,
    "sha256": lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
}
exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))], type_ignores=[]), str(SOURCE), "exec"), scope)


class LoadedRecorderIdentityTests(unittest.TestCase):
    def test_receipt_retains_actual_loaded_code_and_original_source(self):
        class Recorder:
            def capture(self):
                return "loaded implementation"

        with tempfile.TemporaryDirectory() as value:
            result = scope["probe_recorder_identity"](Recorder(), Path(value))
            method = next(item for item in result["methods"] if item["method"] == "capture")
            self.assertEqual(method["source"], __file__)
            self.assertEqual(scope["sha256"](method["code"]), method["code_sha256"])
            source = next(item for item in result["sources"] if item["original_path"] == __file__)
            self.assertEqual(Path(source["path"]).read_bytes(), Path(__file__).read_bytes())


class SolarScientificLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_guard_failure_drains_child_before_return(self):
        events = []
        runtime = SimpleNamespace(camera_op=SimpleNamespace(Get=lambda: Gf.Matrix4d(1.0)), capture_hold=None)

        async def capture(keep_attached):
            self.assertTrue(keep_attached)
            events.append("started")
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                runtime.capture_hold = None
                events.append("drained")

        runtime.recorder = SimpleNamespace(busy=False, capture=capture)

        async def update():
            await asyncio.sleep(0)

        def observe(phase):
            raise RuntimeError("manual camera changed")

        namespace = dict(scope)
        node = next(x for x in tree.body if isinstance(x, ast.AsyncFunctionDef) and x.name == "probe_scientific_capture")
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
        with self.assertRaisesRegex(RuntimeError, "manual camera"):
            await namespace["probe_scientific_capture"](runtime, SimpleNamespace(next_update_async=update), observe)
        self.assertEqual(events, ["started", "drained"])
        self.assertIsNone(runtime.capture_hold)

    async def test_success_returns_exact_existing_receipt_and_child_failure_propagates(self):
        with tempfile.TemporaryDirectory() as value:
            path = Path(value) / "manifest.json"
            path.write_text('{"scientific":"retained"}')

            async def capture(keep_attached):
                await asyncio.sleep(0)
                return {"directory": value, "manifest": str(path)}

            async def update():
                await asyncio.sleep(0)

            runtime = SimpleNamespace(camera_op=SimpleNamespace(Get=lambda: Gf.Matrix4d(1.0)), recorder=SimpleNamespace(busy=False, capture=capture))
            namespace = dict(scope)
            node = next(x for x in tree.body if isinstance(x, ast.AsyncFunctionDef) and x.name == "probe_scientific_capture")
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
            result = await namespace["probe_scientific_capture"](runtime, SimpleNamespace(next_update_async=update), lambda phase: None)
            self.assertEqual(result["manifest_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

            async def failed(keep_attached):
                raise ValueError("writer failure")

            runtime.recorder.capture = failed
            with self.assertRaisesRegex(ValueError, "writer failure"):
                await namespace["probe_scientific_capture"](runtime, SimpleNamespace(next_update_async=update), lambda phase: None)


class SolarProbeGeometryTests(unittest.TestCase):
    def test_plane_winding_normals_and_physical_center_survive_rotated_render_frame(self):
        stage = Usd.Stage.CreateInMemory()
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        runtime = SimpleNamespace(stage=stage, origin=np.array([100.0, 200.0, 300.0]), frame_r=rotation, units=1000.0)
        material = UsdShade.Material.Define(stage, "/Material")
        for normal in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
            patch = {"center_m": [102.0, 204.0, 308.0], "normal": normal, "half_width_m": 1.0}
            mesh = scope["probe_patch"](runtime, "/Receiver", patch, material)
            points = np.asarray(mesh.GetPointsAttr().Get()) * runtime.units @ runtime.frame_r.T + runtime.origin
            np.testing.assert_allclose(points.mean(axis=0), patch["center_m"], atol=1e-6)
            cross = np.cross(points[1] - points[0], points[2] - points[1])
            cross /= np.linalg.norm(cross)
            np.testing.assert_allclose(cross, normal, atol=1e-6)
            np.testing.assert_allclose(np.asarray(mesh.GetNormalsAttr().Get()) @ runtime.frame_r.T, np.tile(normal, (4, 1)), atol=1e-6)

    def test_sample_count_rejects_invalid_realtime_only_requests(self):
        for value in (0, -1, 2**32, 1.5, True):
            with patch.dict(scope, {"knob": lambda name, default: value}), self.assertRaisesRegex(ValueError, "UInt"):
                scope["probe_sample_count"]()
        with patch.dict(scope, {"knob": lambda name, default: 512}):
            self.assertEqual(scope["probe_sample_count"](), 512)

    def test_accumulation_rejects_short_cap_and_detects_stalls_despite_frame_activity(self):
        stage = Usd.Stage.CreateInMemory()
        product = UsdRender.Product.Define(stage, "/Product")
        cap = product.GetPrim().CreateAttribute("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt)
        cap.Set(4)
        runtime = SimpleNamespace(stage=stage, view=SimpleNamespace(render_product_path="/Product"))
        settings = {"/rtx/pathtracing/totalSpp": 4, "/rtx/pathtracing/spp": 1, "/rtx/pathtracing/clampSpp": 1}
        self.assertEqual(scope["probe_sampling_contract"](runtime, settings, 4)["product_cap"], 4)
        for required in (0, 2, 8):
            with self.assertRaisesRegex(RuntimeError, "accumulation quality"):
                scope["probe_sampling_contract"](runtime, settings, required)
        clock = [0.0]
        progress = scope["SolarProbeProgress"](4, "PathTracing", {"frame_number": 0, "progression": 4}, 2.0, lambda: clock[0])
        for frame, count in ((1, 0), (2, 1), (3, 1)):
            clock[0] += 1.0
            self.assertFalse(progress.update({"frame_number": frame, "progression": count}))
        clock[0] += 2.0
        with self.assertRaisesRegex(RuntimeError, "accumulation stalled"):
            progress.update({"frame_number": 4, "progression": 1})
        clock[0] = 0.0
        progress = scope["SolarProbeProgress"](4, "PathTracing", {"frame_number": 0, "progression": 4}, 2.0, lambda: clock[0])
        for frame in range(1, 5):
            clock[0] += 0.25
            done = progress.update({"frame_number": frame, "progression": frame})
        self.assertTrue(done)
        self.assertEqual(progress.status()["actual_accumulated_samples"], 4)
        realtime = scope["SolarProbeProgress"](2, "RealTimePathTracing", {"frame_number": 0}, 2.0, lambda: clock[0])
        self.assertFalse(realtime.update({"frame_number": 1}))
        self.assertTrue(realtime.update({"frame_number": 2}))

    def test_exposure_metadata_and_values_are_guarded_and_restored_with_camera_pose(self):
        stage = Usd.Stage.CreateInMemory()
        camera = UsdGeom.Camera.Define(stage, "/Camera")
        camera.GetExposureIsoAttr().Set(100.0)
        before = scope["probe_exposure_contract"](camera)
        opinions = scope["SolarOpinions"](stage)
        opinions.retain(camera.GetExposureIsoAttr().GetPath())
        camera.GetExposureIsoAttr().Set(200.0)
        self.assertNotEqual(before, scope["probe_exposure_contract"](camera))
        opinions.restore()
        self.assertEqual(before, scope["probe_exposure_contract"](camera))

    def test_probe_has_opt_in_branch_and_no_emitter_or_global_gain_setting_write(self):
        check = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "checks")
        self.assertIsInstance(check.body[0], ast.If)
        self.assertIn("OBS_SOLAR_CAMERA_PROBE", ast.unparse(check.body[0]))
        probe = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "_camera_probe_checks")
        writes = [
            node
            for node in ast.walk(probe)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "settings"
            and node.func.attr in ("set", "set_bool", "set_int", "set_float")
        ]
        self.assertTrue(writes)
        self.assertEqual({ast.literal_eval(node.args[0]) for node in writes}, {"/rtx/rendermode"})
        self.assertNotIn("MakeVisible", ast.unparse(probe))
        self.assertIn("getattr", ast.unparse(probe))


class SolarProbePrecisionTests(unittest.TestCase):
    def fixture(self, root, registered=True):
        stage = Usd.Stage.CreateInMemory()
        product = UsdRender.Product.Define(stage, "/Product")
        name = "omni:rtx:rt:fp32Target"
        if registered:
            product.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Bool).Set(False)
        schema = Sdf.Layer.CreateAnonymous()
        prim = Sdf.CreatePrimInLayer(schema, "/OmniRtxDebugSettingsAPI_1")
        attr = Sdf.AttributeSpec(prim, name, Sdf.ValueTypeNames.Bool)
        attr.documentation = "deprecated carb setting path: '/rtx/raytracing/fp32Target'"
        path = root / "schema.usda"
        schema.Export(str(path))
        (root / "source").mkdir()

        class Settings(dict):
            def set(self, key, value):
                self[key] = value

        settings = Settings({"/rtx/rtpt/fp32Target": False, "/rtx/raytracing/fp32Target": False, "/rtx/raytracing/fp16RadianceScaleFactor": 128.0})
        return SimpleNamespace(stage=stage, view=SimpleNamespace(render_product_path="/Product")), settings, path

    def test_precision_product_and_settings_restore_exactly_after_capture_failure(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            runtime, settings, path = self.fixture(root)
            attr = runtime.stage.GetPrimAtPath("/Product").GetAttribute("omni:rtx:rt:fp32Target")
            with Usd.EditContext(runtime.stage, runtime.stage.GetSessionLayer()):
                attr.Set(False)
                attr.Set(False, 1.0)
                attr.SetCustomDataByKey("operator", "preserve")
            before = [layer.ExportToString() for layer in (runtime.stage.GetRootLayer(), runtime.stage.GetSessionLayer())]
            before_settings = dict(settings)
            opinions = scope["SolarOpinions"](runtime.stage)
            with patch.dict(os.environ, {"OBS_SOLAR_PRECISION_SCHEMA": str(path)}):
                precision = scope["SolarProbePrecision"](runtime, settings, opinions, True, root)
            precision.apply()
            self.assertTrue(precision.verify({"dtype": "<f4"})["requested"])
            self.assertIs(attr.Get(1.0), True)
            with self.assertRaisesRegex(RuntimeError, "native dtype"):
                precision.verify({"dtype": "<f2"})
            settings["/rtx/raytracing/fp32Target"] = False
            with self.assertRaisesRegex(RuntimeError, "setting or product"):
                precision.verify()
            opinions.restore()
            precision.restore_settings()
            self.assertEqual(before, [layer.ExportToString() for layer in (runtime.stage.GetRootLayer(), runtime.stage.GetSessionLayer())])
            self.assertEqual(settings, before_settings)

    def test_precision_preflight_and_absence_do_not_author_scene(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            runtime, settings, path = self.fixture(root, False)
            before = runtime.stage.GetRootLayer().ExportToString()
            opinions = scope["SolarOpinions"](runtime.stage)
            for enabled in (None, False):
                precision = scope["SolarProbePrecision"](runtime, settings, opinions, enabled, root)
                self.assertFalse(precision.apply()["requested"])
                precision.restore_settings()
            with patch.dict(os.environ, {"OBS_SOLAR_PRECISION_SCHEMA": str(path)}), self.assertRaisesRegex(RuntimeError, "product precision"):
                scope["SolarProbePrecision"](runtime, settings, opinions, True, root)
            self.assertEqual(before, runtime.stage.GetRootLayer().ExportToString())
            self.assertEqual(opinions.entries, [])
            settings["/rtx/rtpt/fp32Target"] = None
            with self.assertRaisesRegex(RuntimeError, "registered booleans"):
                scope["SolarProbePrecision"](runtime, settings, opinions, True, root)

    def test_partial_apply_failure_restores_before_settings_and_product(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            runtime, settings, path = self.fixture(root)
            before = [layer.ExportToString() for layer in (runtime.stage.GetRootLayer(), runtime.stage.GetSessionLayer())]
            original = dict(settings)
            opinions = scope["SolarOpinions"](runtime.stage)
            with patch.dict(os.environ, {"OBS_SOLAR_PRECISION_SCHEMA": str(path)}):
                precision = scope["SolarProbePrecision"](runtime, settings, opinions, True, root)
            actual = settings.set
            with (
                patch.object(settings, "set", side_effect=lambda key, value: None if key == "/rtx/raytracing/fp32Target" else actual(key, value)),
                self.assertRaisesRegex(RuntimeError, "setting or product"),
            ):
                precision.apply()
            opinions.restore()
            precision.restore_settings()
            self.assertEqual(dict(settings), original)
            self.assertEqual(before, [layer.ExportToString() for layer in (runtime.stage.GetRootLayer(), runtime.stage.GetSessionLayer())])

    def test_installed_precision_schema_witness(self):
        path = os.environ.get("OBS_SOLAR_PRECISION_SCHEMA")
        if not path:
            self.skipTest("installed schema witness is checked in the pinned CPU run")
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            runtime, settings, _ = self.fixture(root)
            opinions = scope["SolarOpinions"](runtime.stage)
            precision = scope["SolarProbePrecision"](runtime, settings, opinions, True, root)
            self.assertTrue(precision.witness)
            precision.apply()
            opinions.restore()
            precision.restore_settings()


class SolarProbePreflightTests(unittest.IsolatedAsyncioTestCase):
    async def test_stage_rejection_and_cancellation_keep_preparation_receipt_without_mutation(self):
        for error in (ValueError("source stage or units differ"), asyncio.CancelledError()):
            with tempfile.TemporaryDirectory() as value:
                stage = Usd.Stage.CreateInMemory()
                before = stage.GetRootLayer().ExportToString()
                runtime = SimpleNamespace(
                    root=Path(value), session="fixture", stage=stage, snapshot={"clock": {"utc": "fixture epoch"}}, identity=lambda: {"session": "fixture"}
                )

                async def fail(*args):
                    raise error

                namespace = {
                    **scope,
                    "Runtime": SimpleNamespace(active_instance=runtime),
                    "_camera_probe_checks": fail,
                    "utc": lambda: "runtime clock fixture",
                    "atomic_json": lambda path, data: Path(path).write_text(json.dumps(data)),
                }
                function = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "camera_probe_checks")
                exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
                with self.assertRaises(type(error)):
                    await namespace["camera_probe_checks"]()
                manifest = next(Path(value).rglob("manifest.json"))
                record = json.loads(manifest.read_text())
                self.assertFalse(record["scene_mutation_started"])
                self.assertEqual(record["phase"], "preparation")
                self.assertEqual(record["captures"], [])
                self.assertTrue(record["physical_snapshot_preserved"])
                self.assertEqual(before, stage.GetRootLayer().ExportToString())
                self.assertTrue(manifest.with_name("failure.json").exists())

    async def test_post_mutation_failure_preserves_existing_manifest_and_failure(self):
        with tempfile.TemporaryDirectory() as value:
            stage = Usd.Stage.CreateInMemory()
            runtime = SimpleNamespace(
                root=Path(value), session="fixture", stage=stage, snapshot={"clock": {"utc": "fixture epoch"}}, identity=lambda: {"session": "fixture"}
            )

            async def fail(r, out, progress):
                progress.update(phase="authoring", scene_mutation_started=True)
                (out / "failure.json").write_text('{"original":true}')
                (out / "manifest.json").write_text('{"status":"restoration failed"}')
                raise RuntimeError("retained failure")

            namespace = {
                **scope,
                "Runtime": SimpleNamespace(active_instance=runtime),
                "_camera_probe_checks": fail,
                "utc": lambda: "runtime clock fixture",
                "atomic_json": lambda path, data: Path(path).write_text(json.dumps(data)),
            }
            function = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "camera_probe_checks")
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
            with self.assertRaisesRegex(RuntimeError, "retained failure"):
                await namespace["camera_probe_checks"]()
            manifest = next(Path(value).rglob("manifest.json"))
            self.assertEqual(manifest.read_text(), '{"status":"restoration failed"}')
            self.assertEqual(manifest.with_name("failure.json").read_text(), '{"original":true}')


class SolarOwnershipTests(unittest.TestCase):
    def test_optional_surface_visibility_preserves_absence_and_restores_layered_opinions(self):
        for original in (None, "invisible", "inherited"):
            for requested in (None, False, True):
                stage = Usd.Stage.CreateInMemory()
                sun = UsdGeom.Mesh.Define(stage, "/World/Sun").GetPrim()
                sibling = UsdGeom.Sphere.Define(stage, "/World/Planet").GetPrim()
                if original is not None:
                    with Usd.EditContext(stage, stage.GetSessionLayer()):
                        attr = UsdGeom.Imageable(sun).GetVisibilityAttr()
                        attr.Set(original)
                        attr.Set("invisible", 1.0)
                        attr.SetCustomDataByKey("source", "retained")
                before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
                target = stage.GetEditTarget()
                opinions = scope["SolarOpinions"](stage)
                result = scope["surface_visibility_override"](opinions, sun, "sphere", requested)
                if requested is None:
                    self.assertIsNone(result)
                    self.assertEqual(opinions.entries, [])
                    self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])
                else:
                    expected = "inherited" if requested else "invisible"
                    self.assertEqual(UsdGeom.Imageable(sun).GetVisibilityAttr().Get(1.0), expected)
                    self.assertTrue(scope["visibility_contract"]([sun, sibling], {"/World/Sun": expected, "/World/Planet": "inherited"})["matches"])
                    json.dumps(result)
                self.assertEqual(stage.GetEditTarget(), target)
                self.assertEqual(stage.GetRootLayer().ExportToString(), before[0])
                stage.SetEditTarget(stage.GetSessionLayer())
                opinions.restore()
                self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_surface_override_rejects_other_emitters_and_invalid_values_without_mutation(self):
        stage = Usd.Stage.CreateInMemory()
        sun = UsdGeom.Mesh.Define(stage, "/Sun").GetPrim()
        opinions = scope["SolarOpinions"](stage)
        before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
        for emitter in ("custom", "omnisurface", "omniemissive"):
            self.assertIsNone(scope["surface_visibility_override"](opinions, sun, emitter, None))
            for value in (False, True):
                with self.assertRaisesRegex(ValueError, "sphere diagnostic"):
                    scope["surface_visibility_override"](opinions, sun, emitter, value)
        with self.assertRaisesRegex(ValueError, "boolean or absent"):
            scope["surface_visibility_override"](opinions, sun, "sphere", 0)
        self.assertEqual(opinions.entries, [])
        self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_surface_visibility_guard_detects_hidden_ancestor_and_capture_time_change(self):
        stage = Usd.Stage.CreateInMemory()
        parent = UsdGeom.Xform.Define(stage, "/World")
        sun = UsdGeom.Mesh.Define(stage, "/World/Sun").GetPrim()
        parent.GetVisibilityAttr().Set("invisible")
        before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
        opinions = scope["SolarOpinions"](stage)
        scope["surface_visibility_override"](opinions, sun, "sphere", True)
        self.assertFalse(scope["visibility_contract"]([sun], {"/World/Sun": "inherited"})["matches"])
        scope["surface_visibility_override"](opinions, sun, "sphere", False)
        self.assertTrue(scope["visibility_contract"]([sun], {"/World/Sun": "invisible"})["matches"])
        scope["verify_surface_visibility"](sun, False)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Imageable(sun).GetVisibilityAttr().Set("inherited")
        with self.assertRaisesRegex(RuntimeError, "override changed"):
            scope["verify_surface_visibility"](sun, False)
        scope["verify_surface_visibility"](sun, None)
        opinions.restore()
        self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])
        parent.GetVisibilityAttr().Set("inherited")
        opinions = scope["SolarOpinions"](stage)
        scope["surface_visibility_override"](opinions, sun, "sphere", False)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Imageable(sun).GetVisibilityAttr().Set("inherited")
        self.assertFalse(scope["visibility_contract"]([sun], {"/World/Sun": "invisible"})["matches"])
        opinions.restore()

    def test_session_override_wins_and_restores_exact_values_samples_and_metadata(self):
        for original in (None, False, True):
            for strong in (None, False, True):
                stage = Usd.Stage.CreateInMemory()
                light = UsdLux.SphereLight.Define(stage, "/World/Light").GetPrim()
                if original is not None:
                    light.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(original)
                if strong is not None:
                    with Usd.EditContext(stage, stage.GetSessionLayer()):
                        attr = light.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
                        attr.Set(strong)
                        attr.Set(not strong, 1.0)
                        attr.SetCustomDataByKey("source", "preserve")
                before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
                target = stage.GetEditTarget()
                opinions = scope["SolarOpinions"](stage)
                result = opinions.override_attribute(light, "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool, False)
                attr = light.GetAttribute("visibleInPrimaryRay")
                self.assertIs(attr.Get(), False)
                self.assertIs(attr.Get(1.0), False)
                self.assertEqual(stage.GetEditTarget(), target)
                self.assertEqual(stage.GetRootLayer().ExportToString(), before[0])
                self.assertEqual(result["target_layer"], stage.GetSessionLayer().identifier)
                json.dumps(result)
                stage.SetEditTarget(stage.GetSessionLayer())
                opinions.restore()
                self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_rejected_override_restores_original_stronger_opinion(self):
        stage = Usd.Stage.CreateInMemory()
        light = UsdLux.SphereLight.Define(stage, "/World/Light").GetPrim()
        light.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            light.GetAttribute("visibleInPrimaryRay").Set(True)
        before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
        opinions = scope["SolarOpinions"](stage)
        with patch.object(Usd.Attribute, "Set", return_value=True), self.assertRaisesRegex(RuntimeError, "did not take effect"):
            opinions.override_attribute(light, "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool, False)
        opinions.restore()
        self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_visibility_override_does_not_rewrite_hidden_parent_or_siblings(self):
        stage = Usd.Stage.CreateInMemory()
        parent = UsdGeom.Xform.Define(stage, "/World")
        light = UsdLux.SphereLight.Define(stage, "/World/Light").GetPrim()
        sibling = UsdGeom.Sphere.Define(stage, "/World/Sibling").GetPrim()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            parent.GetVisibilityAttr().Set("invisible")
        before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
        opinions = scope["SolarOpinions"](stage)
        opinions.override_attribute(light, "visibility", Sdf.ValueTypeNames.Token, "inherited")
        contract = scope["visibility_contract"]([light, sibling], {"/World/Light": "inherited", "/World/Sibling": "invisible"})
        self.assertFalse(contract["matches"])
        self.assertEqual(contract["prims"][0]["computed"], "invisible")
        self.assertEqual(contract["prims"][0]["ancestors"][0]["opinion"]["value"], "invisible")
        self.assertEqual(parent.GetVisibilityAttr().Get(), "invisible")
        self.assertEqual(UsdGeom.Imageable(sibling).GetVisibilityAttr().Get(), "inherited")
        json.dumps(contract)
        opinions.restore()
        self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_visibility_isolation_survives_weaker_render_writes_and_detects_stronger_changes(self):
        stage = Usd.Stage.CreateInMemory()
        body = UsdGeom.Xform.Define(stage, "/World/Body").GetPrim()
        opinions = scope["SolarOpinions"](stage)
        opinions.override_attribute(body, "visibility", Sdf.ValueTypeNames.Token, "invisible")
        UsdGeom.Imageable(body).GetVisibilityAttr().Set("inherited")
        self.assertTrue(scope["visibility_contract"]([body], {"/World/Body": "invisible"})["matches"])
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Imageable(body).GetVisibilityAttr().Set("inherited")
        self.assertFalse(scope["visibility_contract"]([body], {"/World/Body": "invisible"})["matches"])
        opinions.restore()
        self.assertFalse(stage.GetSessionLayer().GetPrimAtPath("/World"))

    def test_override_rejects_another_stage_without_mutation(self):
        stage = Usd.Stage.CreateInMemory()
        other = Usd.Stage.CreateInMemory()
        light = UsdLux.SphereLight.Define(other, "/Light").GetPrim()
        before = other.GetRootLayer().ExportToString()
        opinions = scope["SolarOpinions"](stage)
        with self.assertRaisesRegex(ValueError, "another stage"):
            opinions.override_attribute(light, "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool, False)
        self.assertEqual(other.GetRootLayer().ExportToString(), before)
        self.assertEqual(opinions.entries, [])

    def test_primary_visibility_absent_false_true_and_stronger_layer_restore(self):
        for original in (None, False, True):
            stage = Usd.Stage.CreateInMemory()
            light = UsdLux.SphereLight.Define(stage, "/Light").GetPrim()
            if original is not None:
                light.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(original)
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                light.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
            before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
            opinions = scope["SolarOpinions"](stage)
            opinions.retain("/Light.visibleInPrimaryRay")
            light.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
            stage.SetEditTarget(stage.GetSessionLayer())
            opinions.restore()
            self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_timesamples_metadata_and_layered_render_vars_restore_exactly(self):
        stage = Usd.Stage.CreateInMemory()
        camera = UsdGeom.Camera.Define(stage, "/Camera")
        camera.GetExposureIsoAttr().Set(80.0, 1.0)
        camera.GetExposureIsoAttr().Set(200.0, 2.0)
        product = UsdRender.Product.Define(stage, "/Render/Product")
        product.GetOrderedVarsRel().SetTargets(["/Render/Original"])
        stage.DefinePrim("/Render/Vars")
        stage.DefinePrim("/Render/Vars/HdrColor").CreateAttribute("sourceName", Sdf.ValueTypeNames.String).Set("original")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.OverridePrim("/Render/Vars/HdrColor").SetCustomDataByKey("original", True)
        before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
        opinions = scope["SolarOpinions"](stage)
        opinions.retain(camera.GetExposureIsoAttr().GetPath())
        opinions.retain_metadata(stage.GetRootLayer().pseudoRoot, "metersPerUnit")
        for layer in (stage.GetRootLayer(), stage.GetSessionLayer()):
            target = Usd.EditTarget(layer)
            opinions.retain(product.GetOrderedVarsRel().GetPath(), target)
            opinions.retain("/Render/Vars/HdrColor", target, prim=True)
            with Usd.EditContext(stage, target):
                product.GetOrderedVarsRel().AddTarget("/Render/Vars/HdrColor")
                stage.OverridePrim("/Render/Vars/HdrColor").SetCustomDataByKey("changed", True)
        camera.GetExposureIsoAttr().Clear()
        camera.GetExposureIsoAttr().Set(100.0)
        UsdGeom.SetStageMetersPerUnit(stage, 1000.0)
        opinions.restore()
        self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_failed_copy_is_reported_and_other_properties_still_restored(self):
        stage = Usd.Stage.CreateInMemory()
        prim = stage.DefinePrim("/Light")
        a = prim.CreateAttribute("a", Sdf.ValueTypeNames.Float)
        b = prim.CreateAttribute("b", Sdf.ValueTypeNames.Float)
        a.Set(1.0)
        b.Set(2.0)
        opinions = scope["SolarOpinions"](stage)
        opinions.retain(a.GetPath())
        opinions.retain(b.GetPath())
        a.Set(10.0)
        b.Set(20.0)
        copy = Sdf.CopySpec

        def failing(source, path, destination, target):
            return False if destination == stage.GetRootLayer() and target == a.GetPath() else copy(source, path, destination, target)

        with patch.object(Sdf, "CopySpec", side_effect=failing), self.assertRaisesRegex(RuntimeError, "restoration failed"):
            opinions.restore()
        self.assertEqual(b.Get(), 2.0)

    def test_product_renderer_opinions_restore_and_keep_unrelated_changes(self):
        for stronger in (False, True):
            stage = Usd.Stage.CreateInMemory()
            product = UsdRender.Product.Define(stage, "/Render/Product").GetPrim()
            key = "omni:rtx:pt:fireflyFilter:enabled"
            product.CreateAttribute(key, Sdf.ValueTypeNames.Bool).Set(True)
            if stronger:
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    product.CreateAttribute(key, Sdf.ValueTypeNames.Bool).Set(False)
            before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
            opinions = scope["SolarOpinions"](stage)
            for layer in (stage.GetRootLayer(), stage.GetSessionLayer()):
                target = Usd.EditTarget(layer)
                opinions.retain_namespace(product, "omni:rtx:", target)
                with Usd.EditContext(stage, target):
                    product.GetAttribute(key).Set(True)
                    product.CreateAttribute("omni:rtx:diagnosticOnly", Sdf.ValueTypeNames.Bool).Set(True)
            product.CreateAttribute("unrelated:note", Sdf.ValueTypeNames.String).Set("preserve")
            stage.SetEditTarget(stage.GetSessionLayer())
            opinions.restore()
            self.assertEqual(product.GetAttribute("unrelated:note").Get(), "preserve")
            with Usd.EditContext(stage, stage.GetRootLayer()):
                product.RemoveProperty("unrelated:note")
            self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_optional_switch_absence_preserves_existing_and_invalid_refused(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(scope["optional_switch"]("OBS_SOLAR_TEST_PRIMARY_VISIBILITY"))
        for value, expected in [("0", False), ("1", True)]:
            with patch.dict(os.environ, {"OBS_SOLAR_TEST_PRIMARY_VISIBILITY": value}):
                self.assertIs(scope["optional_switch"]("OBS_SOLAR_TEST_PRIMARY_VISIBILITY"), expected)
        with patch.dict(os.environ, {"OBS_SOLAR_TEST_PRIMARY_VISIBILITY": "true"}), self.assertRaises(ValueError):
            scope["optional_switch"]("OBS_SOLAR_TEST_PRIMARY_VISIBILITY")


class SolarCaptureTests(unittest.TestCase):
    def descriptor(self, name, resource=True):
        return {"name": name, "texture": {"rp_resource": object() if resource else None}}

    def test_discovers_actual_name_and_writes_both_from_same_callback(self):
        capture = scope["IrradianceCapture"](Path("/private/000.exr"), True)
        names = ["HdrColor", "nativeIncidentIlluminance"]
        data = {name: self.descriptor(name) for name in names}
        capture.capture(data, {"frame_number": 31, "progression": 512}, object(), 9)
        self.assertIsNone(capture.error)
        self.assertEqual([row[1] for row in capture.saved], names)
        self.assertEqual(capture.observed["frame_info"]["progression"], 512)
        self.assertEqual(capture.result, names)
        self.assertEqual(str(capture.files[names[1]]), "/private/000_incident_illuminance.exr")

    def test_missing_ambiguous_and_resource_less_aovs_fail_without_writes(self):
        for extra in ([], ["Illuminance", "otherIlluminance"], ["Illuminance"]):
            capture = scope["IrradianceCapture"](Path("/private/000.exr"), True)
            data = {"HdrColor": self.descriptor("HdrColor")}
            data.update({name: self.descriptor(name, resource=len(extra) != 1) for name in extra})
            capture.capture(data, {}, object(), 0)
            self.assertIsNotNone(capture.error)
            self.assertEqual(capture.saved, [])
            self.assertEqual(capture.result, [])
            self.assertEqual(capture.observed["names"], list(data))

    def test_disabled_illuminance_preserves_hdr_only(self):
        capture = scope["IrradianceCapture"](Path("/private/000.exr"), False)
        capture.capture({"HdrColor": self.descriptor("HdrColor")}, {}, object(), 0)
        self.assertIsNone(capture.error)
        self.assertEqual(list(capture.files), ["HdrColor"])

    def test_second_write_failure_cannot_report_aov_completed(self):
        capture = scope["IrradianceCapture"](Path("/private/000.exr"), True)
        names = ["HdrColor", "nativeIncidentIlluminance"]
        data = {name: self.descriptor(name) for name in names}
        save = capture.save_aov_to_file

        def failing(path, aov, format_desc):
            if aov["name"] != names[0]:
                raise RuntimeError("second writer refused")
            return save(path, aov, format_desc)

        capture.save_aov_to_file = failing
        capture.capture(data, {}, object(), 0)
        self.assertIn("second writer refused", capture.error)
        self.assertNotIn(names[1], capture.result)

    def test_nonidentity_frame_points_reconstruct_physical_plane(self):
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        runtime = SimpleNamespace(origin=np.array([1.0e10, 2.0e10, 3.0e10]), frame_r=rotation, units=1000.0)
        points = runtime.origin + np.array([[-1000.0, -30000.0, -1000.0], [-1000.0, -30000.0, 1000.0], [1000.0, -30000.0, 1000.0], [1000.0, -30000.0, -1000.0]])
        stage = scope["stage_points"](points, runtime)
        np.testing.assert_allclose(stage @ rotation.T * runtime.units + runtime.origin, points)

    def test_restoration_readback_detects_ignored_setting(self):
        expected = {"/rtx/pathtracing/illuminanceAOV": False, "absent": None}
        settings = SimpleNamespace(get=lambda key: {"/rtx/pathtracing/illuminanceAOV": True}.get(key))
        with self.assertRaisesRegex(RuntimeError, "restoration differs"):
            scope["verify_settings"](settings, expected)
        settings.get = expected.get
        self.assertEqual(scope["verify_settings"](settings, expected), expected)

    def test_geometric_contract_separates_mesh_points_world_transform_and_origin(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1000.0)
        light = UsdLux.SphereLight.Define(stage, "/Light")
        light.GetRadiusAttr().Set(695700.0)
        light.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set((0, 149597863.936, 0))
        plate = UsdGeom.Mesh.Define(stage, "/Plate")
        plate.CreatePointsAttr([(-1, -30, -1), (-1, -30, 1), (1, -30, 1), (1, -30, -1)])
        plate.AddTranslateOp().Set((0, 2, 0))
        camera = UsdGeom.Camera.Define(stage, "/Camera")
        runtime = SimpleNamespace(stage=stage, origin=np.array([1.0e10, 2.0e10, 3.0e10]), frame_r=np.eye(3), units=1000.0)
        with patch.dict(sys.modules, {"omni": None}):
            result = scope["geometry_contract"](
                runtime, {"light": light.GetPrim(), "plate": plate.GetPrim(), "camera": camera.GetPrim()}, {"source": "fixture"}
            )
        np.testing.assert_allclose(result["objects"]["plate"]["usd_center_stage"], [0, -28, 0])
        np.testing.assert_allclose(result["objects"]["plate"]["usd_center_physical_m"], runtime.origin + [0, -28000, 0])
        np.testing.assert_allclose(result["objects"]["light"]["usd_radius_axes_m"], [695700000] * 3)
        self.assertFalse(result["objects"]["light"]["fabric"]["available"])
        json.dumps(result)

    def test_geometry_retains_existing_fabric_surface_visibility_without_prefetch(self):
        stage = Usd.Stage.CreateInMemory()
        surface = UsdGeom.Mesh.Define(stage, "/Sun")
        surface.GetVisibilityAttr().Set("invisible")
        runtime = SimpleNamespace(stage=stage, origin=np.zeros(3), frame_r=np.eye(3), units=1.0)
        calls = []
        for available in (False, True):
            values = {"omni:fabric:worldMatrix": np.eye(4)}
            if available:
                values["visibility"] = "invisible"

            def attribute(name):
                return SimpleNamespace(IsValid=lambda: True, Get=lambda: values[name]) if name in values else None

            native = SimpleNamespace(IsValid=lambda: True, GetAttribute=attribute)

            def get_prim(path, prefetch):
                calls.append((path, prefetch))
                return native

            fabric = SimpleNamespace(GetPrimAtPath=get_prim)
            context = SimpleNamespace(get_stage=lambda: stage, get_stage_id=lambda: 11)
            usd = SimpleNamespace(get_context=lambda: context)
            with patch.dict(
                sys.modules,
                {
                    "omni": SimpleNamespace(usd=usd),
                    "omni.usd": usd,
                    "usdrt": SimpleNamespace(Usd=SimpleNamespace(Stage=SimpleNamespace(Attach=lambda stage_id: fabric))),
                },
            ):
                result = scope["geometry_contract"](runtime, {"surface": surface.GetPrim()}, {})
            row = result["objects"]["surface"]
            self.assertEqual(row["usd_visibility"]["computed"], "invisible")
            self.assertTrue(row["fabric"]["available"])
            self.assertEqual(row["fabric"]["attributes"].get("visibility"), "invisible" if available else None)
            json.dumps(result)
        self.assertEqual(calls, [("/Sun", False), ("/Sun", False)])


class InstalledCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_installed_capture_completes_only_after_both_writer_submissions(self):
        source = os.environ.get("OBS_SOLAR_CAPTURE_SOURCE")
        if not source:
            self.skipTest("Set OBS_SOLAR_CAPTURE_SOURCE to the pinned installed viewport capture.py witness")
        path = Path(source)
        installed = ast.parse(path.read_text())
        names = {"Capture", "_ListMarker", "RenderCapture", "MultiAOVFileCapture"}
        native_scope = {"asyncio": asyncio, "carb": SimpleNamespace(log_error=lambda message: self.fail(message))}
        exec(
            compile(
                ast.Module(
                    body=ast.parse("from __future__ import annotations").body
                    + [node for node in installed.body if isinstance(node, ast.ClassDef) and node.name in names],
                    type_ignores=[],
                ),
                str(path),
                "exec",
            ),
            native_scope,
        )
        native_scope.update(Path=Path, json_value=scope["json_value"])
        node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "IrradianceCapture")
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), native_scope)
        names = ["HdrColor", "nativeIncidentIlluminance"]
        data = {name: {"name": name, "texture": {"rp_resource": object()}} for name in names}
        for fail_second in (False, True):
            capture = native_scope["IrradianceCapture"](Path("/private/000.exr"), True)
            written = []

            def save(path, aov, format_desc):
                if fail_second and aov["name"] == names[1]:
                    raise RuntimeError("second native writer refused")
                written.append(aov["name"])

            capture.save_aov_to_file = save
            capture.capture(data, {"frame_number": 1, "progression": 512}, object(), 0)
            result = await capture.wait_for_result(completion_frames=0)
            if fail_second:
                self.assertEqual(result, [])
                self.assertIn("second native writer refused", capture.error)
            else:
                self.assertEqual(result, names)
                self.assertEqual(written, names)
                self.assertIsNone(capture.error)


if __name__ == "__main__":
    unittest.main()
