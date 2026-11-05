"""Check native transfer controls and reject nonphysical faint-light calibration."""

import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import tempfile
import time
import types
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

try:
    import OpenEXR
except ModuleNotFoundError as exc:
    # the OpenEXR pin lives in the attempt validation environment; the container lane records this module as skipped, never as an error
    raise unittest.SkipTest(f"OpenEXR is pinned in the venv lane only: {exc}") from exc
from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender, UsdShade

STUDY = Path(__file__).resolve().parents[2]
import ctypes  # noqa: F401  names reached through exec namespaces built from globals()
import sys  # noqa: F401  names reached through exec namespaces built from globals()

import observatory.calibration as calibration_module
from observatory.calibration import CalibrationGuard
from observatory.common import atomic_json, knob, sha256, utc

path = STUDY / "src/observatory/cli/validate/analyze_background_transfer.py"
spec = importlib.util.spec_from_file_location("background_transfer_analysis", path)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
native = STUDY / "src/observatory/native/native_background_transfer.py"
tree = ast.parse(native.read_text())
helpers = ast.Module(
    body=[
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("tone_operator_contract", "source_route_contract", "route_values", "transfer_cases", "apply_case")
    ],
    type_ignores=[],
)
scope = {"np": np, "knob": knob, "Path": Path, "Sdf": Sdf, "ast": ast, "sha256": sha256}
exec(compile(helpers, str(native), "exec"), scope)


def tone_sources(root):
    schema = root / "fixture_schema.usda"
    widgets = root / "fixture_widgets.py"
    schema.write_text(
        '#usda 1.0\nclass "OmniRtxPostTonemapAPI_1" {\n token omni:rtx:post:tonemap:operator = "acesApproximation" (allowedTokens = ["raw", "none", "reinhard", "modifiedReinhard", "hejiHableAlu", "hableUc2", "acesApproximation", "iray"])\n}\n'
    )
    widgets.write_text(
        'class ToneMappingSettingsFrame:\n def _build_ui(self):\n  tonemapper_ops=["Clamp","Linear (Off)","Reinhard","Modified Reinhard","HejlHableAlu","HableUc2","Aces","Iray"]\n'
    )
    return {"OBS_BACKGROUND_TRANSFER_TONEMAP_SCHEMA": str(schema), "OBS_BACKGROUND_TRANSFER_TONEMAP_WIDGETS": str(widgets)}


def route_sources(root):
    schema = root / "fixture_route_schema.usda"
    widgets = root / "fixture_route_widgets.py"
    schema.write_text(
        '#usda 1.0\nclass "OmniRtxSettingsCommonAPI_1" {\n token omni:rtx:background:source:type = "backplate" (allowedTokens = ["domeLight", "backplate", "color"])\n color3f omni:rtx:background:source:color = (0,0,0)\n}\n'
    )
    widgets.write_text('class BackgroundSettingsFrame:\n def _build_ui(self):\n  background_source_op={"None":0,"Texture":1,"Color":2}\n')
    return {"OBS_BACKGROUND_ROUTE_SCHEMA": str(schema), "OBS_BACKGROUND_ROUTE_WIDGETS": str(widgets)}


class Settings:
    def __init__(self, values, ignore=None):
        self.values = dict(values)
        self.ignore = ignore

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        if key != self.ignore:
            self.values[key] = value

    def destroy_item(self, key):
        self.values.pop(key, None)


class BackgroundTransferTests(unittest.TestCase):
    def test_installed_source_routes_bind_enums_and_schema(self):
        values = {key: os.getenv(key) for key in ("OBS_BACKGROUND_ROUTE_SCHEMA", "OBS_BACKGROUND_ROUTE_WIDGETS")}
        if not all(values.values()):
            self.skipTest("installed background route source witness is not configured")
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, values):
            contract = scope["source_route_contract"](Path(directory))
        self.assertEqual(
            contract["routes"],
            {"texture": {"setting": 1, "token": "backplate", "label": "Texture"}, "color": {"setting": 2, "token": "color", "label": "Color"}},
        )

    def test_route_matrix_is_one_matched_discriminator_and_rejects_changed_enum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = route_sources(root)
            with patch.dict(os.environ, env):
                contract = scope["source_route_contract"](root)
            cases = scope["transfer_cases"]("source_routes", routes=contract["routes"])
            self.assertEqual(len(cases), 8)
            self.assertEqual({c["source_route_name"] for c in cases}, {"color", "texture"})
            self.assertEqual({c["level"] for c in cases}, {0.0, float(np.float32(1e-7))})
            self.assertTrue(all(not c["overrides"] for c in cases))
            widget = Path(env["OBS_BACKGROUND_ROUTE_WIDGETS"])
            widget.write_text(widget.read_text().replace('"Color":2', '"Color":1'))
            with patch.dict(os.environ, env), self.assertRaisesRegex(RuntimeError, "disagree"):
                scope["source_route_contract"](root)
            with patch.dict(os.environ, {"OBS_BACKGROUND_ROUTE_LEVELS": "0,1e-7,1e-6"}), self.assertRaisesRegex(ValueError, "black and one"):
                scope["transfer_cases"]("source_routes", routes=contract["routes"])

    def test_installed_tone_operator_sources_bind_enum_mapping(self):
        values = {key: os.getenv(key) for key in ("OBS_BACKGROUND_TRANSFER_TONEMAP_SCHEMA", "OBS_BACKGROUND_TRANSFER_TONEMAP_WIDGETS")}
        if not all(values.values()):
            self.skipTest("installed renderer source witness is not configured")
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, values):
            contract = scope["tone_operator_contract"](Path(directory))
        self.assertEqual(
            {key: (v["setting"], v["token"]) for key, v in contract["operators"].items()},
            {"aces": (6, "acesApproximation"), "clamp": (0, "raw"), "linear": (1, "none")},
        )

    def test_tone_operator_matrix_keeps_reference_source_and_readable_operator_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, tone_sources(root)):
                contract = scope["tone_operator_contract"](root)
            cases = scope["transfer_cases"]("tone_operators", contract["operators"])
            self.assertEqual([case["tone_operator"]["token"] for case in cases], ["acesApproximation", "raw", "none", "acesApproximation"])
            self.assertEqual(cases[-1]["renderer"], "PathTracing")
            self.assertEqual({key for case in cases for key in case["overrides"]}, {"/rtx/post/tonemap/op"})
            for row in contract["sources"]:
                self.assertEqual(sha256(row["path"]), row["sha256"])
            with self.assertRaises(ValueError):
                scope["transfer_cases"]("tone_operators")

    def test_tone_operator_enum_disagreement_and_missing_sources_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = tone_sources(root)
            widget = Path(env["OBS_BACKGROUND_TRANSFER_TONEMAP_WIDGETS"])
            widget.write_text(widget.read_text().replace('"Clamp","Linear (Off)"', '"Linear (Off)","Clamp"'))
            with patch.dict(os.environ, env), self.assertRaisesRegex(RuntimeError, "disagree"):
                scope["tone_operator_contract"](root)
            env["OBS_BACKGROUND_TRANSFER_TONEMAP_SCHEMA"] = str(root / "absent")
            with patch.dict(os.environ, env), self.assertRaisesRegex(RuntimeError, "source paths"):
                scope["tone_operator_contract"](root)

    def test_tone_setting_rejects_boolean_or_ignored_integer_control(self):
        key = "/rtx/post/tonemap/op"
        case = {"overrides": {key: 0}}
        with self.assertRaisesRegex(RuntimeError, "registered"):
            scope["apply_case"](Settings({key: True}), case, {key: True})
        with self.assertRaisesRegex(RuntimeError, "take effect"):
            scope["apply_case"](Settings({key: 6}, ignore=key), case, {key: 6})

    def test_identity_preserves_black_and_faint_rgb(self):
        for level in (0.0, 1e-7, 1e-3):
            result = analysis.strip_statistics(np.full((5, 7, 3), level), level, 0.02, 1e-12)
            self.assertTrue(result["passed"])

    def test_black_floor_and_lost_faint_levels_fail_without_subtraction(self):
        for level in (0.0, 1e-7):
            result = analysis.strip_statistics(np.full((5, 7, 3), 3.03e-7), level, 0.02, 1e-12)
            self.assertFalse(result["passed"])
            self.assertGreater(result["median_rgb"][0], level)

    def test_error_in_one_colour_channel_cannot_be_hidden_by_mean(self):
        pixels = np.ones((5, 7, 3))
        pixels[:, :, 2] = 1.1
        self.assertFalse(analysis.strip_statistics(pixels, 1.0, 0.02, 1e-12)["passed"])

    def test_invalid_or_empty_radiance_is_refused(self):
        for pixels in (np.empty((0, 7, 3)), np.full((5, 7, 3), np.nan), np.zeros((5, 7, 4))):
            with self.assertRaises(ValueError):
                analysis.strip_statistics(pixels, 0.0, 0.02, 1e-12)

    def test_compositor_matrix_preserves_exposure_and_source_radiance_controls(self):
        cases = scope["transfer_cases"]("compositor")
        self.assertEqual(cases[0]["name"], "baseline")
        self.assertEqual(cases[-1]["renderer"], "PathTracing")
        for case in cases:
            self.assertFalse(any("exposure" in key.lower() or "luminance" in key.lower() or "/source/" in key for key in case["overrides"]))
            self.assertFalse(case["overrides"].get("/rtx/post/backgroundZeroAlpha/postTonemapBackgroundComposite", False))
        with self.assertRaises(ValueError):
            scope["transfer_cases"]("unknown")

    def test_each_case_resets_compositor_controls_to_matched_baseline(self):
        cases = scope["transfer_cases"]("compositor")
        keys = {key for case in cases for key in case["overrides"]}
        baseline = dict.fromkeys(keys, False)
        settings = Settings(baseline)
        candidate = next(case for case in cases if case["name"] == "native_alpha")
        scope["apply_case"](settings, candidate, baseline)
        self.assertTrue(settings.get("/rtx/post/backgroundZeroAlpha/enabled"))
        self.assertEqual(scope["apply_case"](settings, cases[0], baseline), baseline)

    def test_unregistered_and_ignored_native_controls_fail(self):
        key = "/rtx/post/registeredCompositing/enabled"
        case = {"overrides": {key: False}}
        with self.assertRaisesRegex(RuntimeError, "registered"):
            scope["apply_case"](Settings({}), case, {key: None})
        with self.assertRaisesRegex(RuntimeError, "take effect"):
            scope["apply_case"](Settings({key: True}, ignore=key), case, {key: True})

    def test_aa_choice_is_explicit_and_shared_by_matched_cases(self):
        with patch.dict("os.environ", {"OBS_BACKGROUND_TRANSFER_AA": "3"}):
            cases = scope["transfer_cases"]("compositor")
        self.assertEqual({case["aa"] for case in cases}, {3})


class RadiometryOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        stage = Usd.Stage.CreateInMemory()
        world = UsdGeom.Xform.Define(stage, "/World")
        camera = UsdGeom.Camera.Define(stage, "/Camera")
        camera.GetClippingRangeAttr().Set((0.1, 1000.0))
        camera.GetExposureFStopAttr().Set(16.0)
        camera_op = camera.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
        camera_op.Set(Gf.Matrix4d(1.0))
        product = UsdRender.Product.Define(stage, "/Render/Product")
        product.GetOrderedVarsRel().SetTargets(["/Render/Original"])
        self.settings = Settings(
            {"/rtx/background/source/texture/path": "dynamic://original", "/rtx/rendermode": "PathTracing", "/rtx/background/source/texture/textureMode": 2}
        )
        self.r = SimpleNamespace(
            root=self.root,
            session="fixture",
            stage=stage,
            camera=camera,
            camera_op=camera_op,
            origin=np.zeros(3),
            frame_r=np.eye(3),
            units=1.0,
            first_frame=True,
            playing=False,
            transition=None,
            physics=SimpleNamespace(future=None),
            tour=None,
            flyover=None,
            capture_hold=0,
            recorder=SimpleNamespace(busy=False),
            recording=SimpleNamespace(active=False),
            view=SimpleNamespace(render_product_path=str(product.GetPath()), frame_info={"frame_number": 0}),
            activity=SimpleNamespace(last_action=object(), emit=Mock()),
            snapshot={"et": 0.0},
            sky=SimpleNamespace(suspended=False, update=Mock()),
            identity=lambda: {"fixture": "CPU lifecycle only"},
        )
        self.suspended = []
        self.frames = 0
        self.change = None
        self.capture_error = None

        def sync_product(**kwargs):
            with Usd.EditContext(stage, stage.GetRootLayer()):
                for name, kind, value in [
                    ("type", Sdf.ValueTypeNames.Token, "backplate"),
                    ("texture:path", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(self.settings.get("/rtx/background/source/texture/path"))),
                    ("texture:colorSpace", Sdf.ValueTypeNames.Token, "lin_rec709"),
                    ("texture:textureMode", Sdf.ValueTypeNames.Token, "clamp"),
                    ("texture:luminanceScale", Sdf.ValueTypeNames.Float, 1.0),
                ]:
                    product.GetPrim().CreateAttribute("omni:rtx:background:source:" + name, kind).Set(value)

        sync_product()
        self.r.sky.update = Mock(side_effect=sync_product)

        async def next_update():
            self.frames += 1
            self.suspended.append(self.r.sky.suspended)
            if not self.r.sky.suspended:
                self.settings.set("/rtx/background/source/texture/path", "dynamic://stellar")
            sync_product()
            if self.change:
                self.change()

        async def capture_result(filename):
            if self.capture_error:
                raise self.capture_error
            Path(filename).write_bytes(b"CPU mocked writer; no rendered science evidence")
            return {"HdrColor": str(filename)}

        def capture(view, filename, **kwargs):
            return SimpleNamespace(wait_for_result=lambda: capture_result(filename))

        script = STUDY / "src/observatory/native/native_radiometry_checks.py"
        raw = script.read_bytes()
        self.scope = {
            "np": np,
            "time": time,
            "uuid": uuid,
            "hashlib": hashlib,
            "Path": Path,
            "knob": knob,
            "atomic_json": atomic_json,
            "sha256": sha256,
            "utc": utc,
            "CalibrationGuard": CalibrationGuard,
            "Gf": Gf,
            "Sdf": Sdf,
            "Usd": Usd,
            "UsdGeom": UsdGeom,
            "UsdRender": UsdRender,
            "UsdShade": UsdShade,
            "carb": SimpleNamespace(settings=SimpleNamespace(get_settings=lambda: self.settings)),
            "omni": SimpleNamespace(kit=SimpleNamespace(app=SimpleNamespace(get_app=lambda: SimpleNamespace(next_update_async=next_update)))),
            "ui": SimpleNamespace(
                DynamicTextureProvider=lambda name: SimpleNamespace(set_bytes_data_from_gpu=Mock()), TextureFormat=SimpleNamespace(RGBA32_SFLOAT="mock")
            ),
            "wp": SimpleNamespace(float32=np.float32, array=lambda *a, **k: SimpleNamespace(ptr=0)),
            "add_aov_to_viewport": lambda *a: product.GetOrderedVarsRel().SetTargets(["/Render/HdrColor"]),
            "capture_viewport_to_file": capture,
            "observatory_validation_source": {"path": str(script), "sha256": hashlib.sha256(raw).hexdigest(), "text": raw.decode()},
        }
        tree = ast.parse(raw)
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), self.scope)
        self.original = stage.GetRootLayer().ExportToString()
        self.saved_settings = dict(self.settings.values)
        self.snapshot = self.r.snapshot

    def run_check(self):
        with patch.dict("os.environ", {"OBS_RADIOMETRY_SETTLE_FRAMES": "1"}):
            return asyncio.run(self.scope["check"](self.r))

    def assert_restored(self):
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), self.original)
        self.assertEqual(self.settings.values, self.saved_settings)
        self.assertFalse(self.r.sky.suspended)
        self.r.sky.update.assert_called_once_with(force=True)

    def manifest(self):
        return json.loads(next(self.root.rglob("manifest.json")).read_text())

    def test_capture_suspends_stellar_owner_and_retains_exact_source(self):
        path = self.run_check()
        self.assert_restored()
        self.assertTrue(all(self.suspended))
        self.assertIs(self.r.snapshot, self.snapshot)
        data = json.loads(path.read_text())
        self.assertEqual(data["status"], "captures complete")
        self.assertEqual(len(data["captures"]), len(data["planned_cases"]))
        self.assertTrue(data["physical_snapshot_preserved"])
        self.assertFalse(data["interrupted"])
        self.assertIn("restored_at", data)
        for source in data["sources"]:
            self.assertEqual(sha256(source["path"]), source["sha256"])
        for capture in data["captures"]:
            self.assertTrue(capture["applied_controls"]["sky_suspended"])
            self.assertIn("observatory_radiometry_", capture["applied_controls"]["settings"]["/rtx/background/source/texture/path"])

    def test_capture_failure_and_cancellation_restore_every_owned_surface(self):
        for error in (RuntimeError("writer failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                self.capture_error = error
                self.r.sky.update.reset_mock()
                with self.assertRaises(type(error)):
                    self.run_check()
                self.assert_restored()
                latest = max(self.root.rglob("manifest.json"), key=lambda p: p.stat().st_mtime_ns)
                data = json.loads(latest.read_text())
                self.assertEqual(data["status"], "cancelled" if isinstance(error, asyncio.CancelledError) else "failed")
                self.assertIn("restored_at", data)

    def test_background_replacement_is_rejected_and_restored(self):
        self.change = lambda: self.settings.set("/rtx/background/source/texture/path", "dynamic://stellar")
        with self.assertRaisesRegex(RuntimeError, "controls changed"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["status"], "failed")

    def test_world_reveal_is_rejected_before_capturing(self):
        self.change = lambda: UsdGeom.Imageable(self.r.stage.GetPrimAtPath("/World")).GetVisibilityAttr().Set("inherited")
        with self.assertRaisesRegex(RuntimeError, "visibility isolation was lost"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["captures"], [])

    def test_stale_render_product_background_is_rejected(self):
        self.change = (
            lambda: self.r.stage.GetPrimAtPath("/Render/Product").GetAttribute("omni:rtx:background:source:texture:path").Set(Sdf.AssetPath("dynamic://stale"))
        )
        with self.assertRaisesRegex(RuntimeError, "render-product background differs"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["captures"], [])

    def test_operator_navigation_interrupts_without_restoring_camera_pose(self):
        moved = Gf.Matrix4d(1.0)
        moved.SetTranslate(Gf.Vec3d(1, 0, 0))
        self.change = lambda: self.r.camera_op.Set(moved)
        with self.assertRaisesRegex(RuntimeError, "navigation interrupted"):
            self.run_check()
        self.assertEqual(self.r.camera_op.Get(), moved)
        self.assertTrue(self.manifest()["interrupted"])
        self.assertFalse(self.r.sky.suspended)
        self.assertEqual(self.settings.values, self.saved_settings)
        self.assertIs(self.r.snapshot, self.snapshot)

    def test_ignored_settings_fail_before_capture(self):
        self.settings.ignore = "/rtx/background/source/texture/path"
        with self.assertRaisesRegex(RuntimeError, "did not take effect"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.frames, 0)

    def test_cleanup_failure_does_not_skip_other_restorations(self):
        state = self.scope["RadiometryState"](self.r, self.settings)
        state.suspend()
        self.settings.set("/rtx/rendermode", "changed")
        original = state.restore_property

        def fail_one(prop):
            if prop.GetName() == "orderedVars":
                raise RuntimeError("restore AOV failed")
            return original(prop)

        state.restore_property = fail_one
        with self.assertRaisesRegex(RuntimeError, "restore AOV failed"):
            state.restore("/Absent")
        self.assertFalse(self.r.sky.suspended)
        self.assertEqual(self.settings.values, self.saved_settings)
        self.r.sky.update.assert_called_once_with(force=True)
        self.assertFalse(state.visibility.HasAuthoredValueOpinion())

    def test_stronger_exposure_is_rejected_without_corrupting_weaker_opinion(self):
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            self.r.camera.GetExposureFStopAttr().Set(2.0)
        session = self.r.stage.GetSessionLayer().ExportToString()
        with self.assertRaisesRegex(RuntimeError, "camera exposure did not take effect"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetSessionLayer().ExportToString(), session)

    def test_ignored_restoration_is_reported_and_primary_error_survives(self):
        key = "/rtx/post/tonemap/fNumber"
        self.settings.set(key, 11.0)
        original = self.settings.set

        def ignore_restore(name, value):
            if name != key or value != 11.0:
                original(name, value)

        self.settings.set = ignore_restore
        self.capture_error = RuntimeError("original writer failure")
        with self.assertRaisesRegex(RuntimeError, "original writer failure"):
            self.run_check()
        data = self.manifest()
        self.assertEqual(data["status"], "restoration failed")
        self.assertIn("settings restoration readback", data["restoration_error"])
        self.assertIn("original writer failure", data["primary_error"])
        self.assertNotIn("restored_at", data)
        self.assertFalse(self.r.sky.suspended)
        self.r.sky.update.assert_called_once_with(force=True)

    def test_changed_edit_target_cannot_leak_diagnostic_or_override_operator_choice(self):
        self.change = lambda: self.r.stage.SetEditTarget(self.r.stage.GetSessionLayer())
        with self.assertRaisesRegex(RuntimeError, "controls changed"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetEditTarget().GetLayer(), self.r.stage.GetSessionLayer())

    def test_bad_source_provenance_fails_before_state_mutation(self):
        self.scope["observatory_validation_source"]["sha256"] = "changed"
        with self.assertRaisesRegex(RuntimeError, "exact execution-source"):
            self.run_check()
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), self.original)
        self.assertEqual(self.settings.values, self.saved_settings)
        self.r.sky.update.assert_not_called()


class BackgroundOwnershipTests(unittest.TestCase):
    def setUp(self):
        RadiometryOwnershipTests.setUp(self)
        self.r.view.resolution = (100, 40)
        self.r.view.camera_path = str(self.r.camera.GetPath())
        self.settings.values.update(
            {
                "/rtx/background/source/type": 1,
                "/rtx/background/source/texture/colorSpace": 1,
                "/rtx/background/source/texture/luminanceScale": 1.0,
                "/rtx/post/aa/op": 3,
                "/rtx/pathtracing/optixDenoiser/enabled": True,
                "/rtx/rtpt/fp32Target": False,
                "/rtx/raytracing/fp32Target": False,
            }
        )
        script = STUDY / "src/observatory/native/native_background_transfer.py"
        raw = script.read_bytes()
        self.scope.update(
            types=types,
            calibration_module=calibration_module,
            observatory_validation_source={"path": str(script), "sha256": hashlib.sha256(raw).hexdigest(), "text": raw.decode()},
        )
        tree = ast.parse(raw)
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), self.scope)
        runtime = ast.parse((STUDY / "src/observatory/runtime.py").read_text())
        cls = next(node for node in runtime.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in ("set_exposure", "daylight_distance_au")]
        exposure = {"knob": knob, "np": np}
        exec(compile(ast.Module(body=methods, type_ignores=[]), "runtime_exposure", "exec"), exposure)
        self.r.set_exposure = types.MethodType(exposure["set_exposure"], self.r)
        self.r.daylight_distance_au = types.MethodType(exposure["daylight_distance_au"], self.r)
        # the stub looks at Earth at one astronomical unit, so the daylight shutter stays the sunny-sixteen value
        self.r.focus = "Earth"
        self.r.ref = SimpleNamespace(indices={"Sun": 0, "Earth": 1})
        self.r.snapshot = {"et": 0.0, "active": [True, True], "states": np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [149597870700.0, 0.0, 0.0, 0.0, 0.0, 0.0]])}
        self.r.sky_enhanced = False
        self.r.camera.GetExposureResponsivityAttr().Set(1.0)

        def sync_product():
            with Usd.EditContext(self.r.stage, self.r.stage.GetRootLayer()):
                product = self.r.stage.GetPrimAtPath(self.r.view.render_product_path)
                for name, value in [
                    ("type", {1: "backplate", 2: "color"}[self.settings.get("/rtx/background/source/type")]),
                    ("texture:path", Sdf.AssetPath(self.settings.get("/rtx/background/source/texture/path"))),
                    ("texture:colorSpace", "lin_rec709"),
                    ("texture:textureMode", "clamp"),
                    ("texture:luminanceScale", self.settings.get("/rtx/background/source/texture/luminanceScale")),
                ]:
                    product.GetAttribute("omni:rtx:background:source:" + name).Set(value)

        self.sync_product = sync_product
        self.r.sky.update = Mock(side_effect=lambda **kwargs: sync_product())

        async def next_update():
            await asyncio.sleep(0)
            self.frames += 1
            self.r.view.frame_info["frame_number"] = self.frames
            self.suspended.append(self.r.sky.suspended)
            sync_product()
            if self.change:
                self.change()

        self.scope["omni"] = SimpleNamespace(kit=SimpleNamespace(app=SimpleNamespace(get_app=lambda: SimpleNamespace(next_update_async=next_update))))
        from test_hdr_capture import FORMATS, CaptureBase, deliver

        self.scope.update(MultiAOVFileCapture=CaptureBase, TextureFormat=FORMATS)
        self.scope["ast"] = ast
        self.buffer = np.ones((40, 100, 4), dtype=np.float32)

        def schedule(capture):
            if self.capture_error:
                capture.error = self.capture_error
                return capture
            capture.frame_info = {"frame_number": self.frames, "resolution": self.r.view.resolution}
            capture.capture_aov(str(capture.path), {"name": "HdrColor", "texture": {"rp_resource": object()}})
            deliver(capture.callback, self.buffer)
            OpenEXR.File({}, {"RGBA": self.buffer.astype(np.float16)}).write(str(capture.path))
            capture.result = ["HdrColor"]
            return capture

        self.r.view.schedule_capture = schedule
        self.original = self.r.stage.GetRootLayer().ExportToString()
        self.saved_settings = dict(self.settings.values)

    def run_check(self):
        with patch.dict("os.environ", {"OBS_BACKGROUND_TRANSFER_SETTLE_FRAMES": "1"}):
            return asyncio.run(self.scope["check"](self.r))

    assert_restored = RadiometryOwnershipTests.assert_restored
    manifest = RadiometryOwnershipTests.manifest

    def route_setup(self):
        values = route_sources(self.root)
        values["OBS_BACKGROUND_TRANSFER_MATRIX"] = "source_routes"
        self.settings.values["/rtx/background/source/color"] = [0.25, 0.5, 0.75]
        self.settings.values["/rtx/post/tonemap/op"] = 6
        self.r.stage.GetPrimAtPath(self.r.view.render_product_path).CreateAttribute("omni:rtx:post:tonemap:operator", Sdf.ValueTypeNames.Token).Set(
            "acesApproximation"
        )
        self.route_type = self.r.stage.GetPrimAtPath(self.r.view.render_product_path).GetAttribute("omni:rtx:background:source:type")
        self.route_color = self.r.stage.GetPrimAtPath(self.r.view.render_product_path).CreateAttribute(
            "omni:rtx:background:source:color", Sdf.ValueTypeNames.Color3f
        )
        self.route_color.Set((0.25, 0.5, 0.75))
        self.route_color.SetMetadata("documentation", "Original background color metadata")
        self.original = self.r.stage.GetRootLayer().ExportToString()
        self.saved_settings = dict(self.settings.values)
        return values

    def test_route_matrix_has_uniform_inputs_exact_ownership_and_restoration(self):
        with patch.dict(os.environ, self.route_setup()):
            path = self.run_check()
        self.assert_restored()
        data = json.loads(path.read_text())
        self.assertTrue(analysis.validate_manifest(data))
        self.assertEqual(len(data["cases"]), 8)
        self.assertEqual(data["input_layout"], "uniform per case")
        self.assertEqual(data["exposure_modes"], ["daylight"])
        self.assertEqual(data["restoration_readback"]["source_route"], data["original_source_route"])
        for case in data["cases"]:
            expected = np.ones((40, 100, 4), dtype=np.float32)
            expected[:, :, :3] = case["level"]
            self.assertEqual(case["input_buffer"]["sha256"], hashlib.sha256(expected.tobytes()).hexdigest())
            self.assertTrue(all(row["source_route"] == case["source_route_readback"] for row in case["isolation_observations"]))
        data["cases"][0]["isolation_observations"][0]["source_route"]["product_color"] = [1, 1, 1]
        with self.assertRaisesRegex(ValueError, "source-route"):
            analysis.validate_manifest(data)

    def test_route_product_change_and_stronger_opinion_fail_closed(self):
        values = self.route_setup()
        self.change = lambda: self.route_color.Set((1, 1, 1)) if self.r.sky.suspended else None
        with patch.dict(os.environ, values), self.assertRaisesRegex(RuntimeError, "source-route"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["cases"], [])
        self.change = None
        self.r.sky.update.reset_mock()
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            self.route_color.Set((1, 1, 1))
        original = self.r.stage.GetSessionLayer().ExportToString()
        with patch.dict(os.environ, values), self.assertRaisesRegex(RuntimeError, "did not take effect"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetSessionLayer().ExportToString(), original)

    def test_route_writer_failure_and_cancellation_restore_original_properties(self):
        values = self.route_setup()
        for error in (RuntimeError("writer original"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                self.capture_error = error
                self.r.sky.update.reset_mock()
                with patch.dict(os.environ, values), self.assertRaises(type(error)):
                    self.run_check()
                self.assert_restored()

    def test_route_changed_tone_is_rejected_without_overwriting_external_setting(self):
        values = self.route_setup()
        self.change = lambda: self.settings.set("/rtx/post/tonemap/op", 0) if self.r.sky.suspended else None
        with patch.dict(os.environ, values), self.assertRaisesRegex(RuntimeError, "tone controls changed"):
            self.run_check()
        self.assertEqual(self.settings.get("/rtx/post/tonemap/op"), 0)
        self.assertEqual(self.manifest()["cases"], [])
        self.assertFalse(self.r.sky.suspended)

    def test_route_ignored_color_and_changed_input_are_refused(self):
        values = self.route_setup()
        self.settings.ignore = "/rtx/background/source/color"
        with patch.dict(os.environ, values), self.assertRaisesRegex(RuntimeError, "did not take effect"):
            self.run_check()
        self.assert_restored()
        self.settings.ignore = None
        self.r.sky.update.reset_mock()
        with patch.dict(os.environ, values):
            data = json.loads(self.run_check().read_text())
        data["cases"][0]["input_buffer"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "uniform input"):
            analysis.validate_manifest(data)

    def test_route_analyzer_keeps_scientific_failure_and_uses_uniform_roi(self):
        values = self.route_setup()
        with patch.dict(os.environ, values):
            path = self.run_check()
        self.assertEqual(analysis.main(path.parent), 1)
        data = json.loads((path.parent / "transfer_analysis.json").read_text())
        self.assertEqual(len(data["cases"]), 8)
        for case in data["cases"]:
            self.assertEqual(len(case["levels"]), 1)
            self.assertEqual(case["levels"][0]["roi_y0_y1_x0_x1"], [6, 34, 15, 85])
            self.assertFalse(case["passed"])

    def tone_setup(self):
        values = tone_sources(self.root)
        values["OBS_BACKGROUND_TRANSFER_MATRIX"] = "tone_operators"
        self.settings.values["/rtx/post/tonemap/op"] = 6
        self.tone_attr = self.r.stage.GetPrimAtPath(self.r.view.render_product_path).CreateAttribute("omni:rtx:post:tonemap:operator", Sdf.ValueTypeNames.Token)
        self.tone_attr.Set("acesApproximation")
        self.tone_attr.SetMetadata("documentation", "Retain original operator metadata exactly")
        self.original = self.r.stage.GetRootLayer().ExportToString()
        self.saved_settings = dict(self.settings.values)
        return values

    def test_tone_matrix_restores_product_specs_and_keeps_all_levels_exposures(self):
        with patch.dict(os.environ, self.tone_setup()):
            path = self.run_check()
        self.assert_restored()
        data = json.loads(path.read_text())
        self.assertTrue(analysis.validate_manifest(data))
        self.assertEqual(len(data["cases"]), 8)
        self.assertEqual(len(data["levels"]), 10)
        self.assertEqual(data["exposure_modes"], ["daylight", "dark_sky"])
        self.assertEqual(data["restoration_readback"]["tone_operator"], data["original_tone_operator"])
        self.assertEqual(data["acceptance"]["relative_tolerance"], 0.02)
        for case in data["cases"]:
            for row in case["isolation_observations"]:
                self.assertEqual(row["tone_operator"], case["tone_operator"])
        data["cases"][0]["isolation_observations"][0]["tone_operator"]["product_token"] = "raw"
        with self.assertRaisesRegex(ValueError, "tone-operator"):
            analysis.validate_manifest(data)

    def test_tone_product_change_after_await_is_rejected_and_restored(self):
        values = self.tone_setup()
        self.change = lambda: self.tone_attr.Set("none") if self.r.sky.suspended else None
        with patch.dict(os.environ, values), self.assertRaisesRegex(RuntimeError, "tone-operator"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["cases"], [])

    def test_tone_capture_failure_and_cancellation_restore_both_surfaces(self):
        values = self.tone_setup()
        for error in (RuntimeError("writer failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                self.capture_error = error
                self.r.sky.update.reset_mock()
                with patch.dict(os.environ, values), self.assertRaises(type(error)):
                    self.run_check()
                self.assert_restored()

    def test_tone_stronger_product_opinion_is_refused(self):
        values = self.tone_setup()
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            self.tone_attr.Set("none")
        stronger = self.r.stage.GetSessionLayer().ExportToString()
        with patch.dict(os.environ, values), self.assertRaisesRegex(RuntimeError, "opinion did not take effect"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetSessionLayer().ExportToString(), stronger)

    def test_complete_matrix_has_exact_source_inputs_await_and_restoration_evidence(self):
        path = self.run_check()
        self.assert_restored()
        data = json.loads(path.read_text())
        self.assertTrue(analysis.validate_manifest(data))
        self.assertEqual(data["width"], 100)
        self.assertEqual(data["height"], 40)
        self.assertEqual(len(data["cases"]), len(scope["transfer_cases"]("baseline")))
        self.assertEqual(len(data["levels"]), 10)
        self.assertEqual(data["acceptance"]["relative_tolerance"], 0.02)
        self.assertTrue(all(self.suspended[:-1]))
        self.assertFalse(self.suspended[-1])
        for row in data["cases"]:
            self.assertTrue(row["isolation"]["verified"])
            self.assertEqual(row["applied_controls"]["world_visibility"], "invisible")

    def test_failed_and_cancelled_captures_restore_exact_opinions(self):
        for error in (RuntimeError("writer failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                self.capture_error = error
                self.r.sky.update.reset_mock()
                with self.assertRaises(type(error)):
                    self.run_check()
                self.assert_restored()
                data = json.loads(max(self.root.rglob("manifest.json"), key=lambda p: p.stat().st_mtime_ns).read_text())
                self.assertIn("restored_at", data)
                self.assertNotEqual(data["status"], "captures complete")
                with self.assertRaises(ValueError):
                    analysis.validate_manifest(data)

    def test_foreground_reveal_is_rejected_before_any_capture(self):
        def reveal():
            if self.r.sky.suspended:
                UsdGeom.Imageable(self.r.stage.GetPrimAtPath("/World")).GetVisibilityAttr().Set("inherited")

        self.change = reveal
        with self.assertRaisesRegex(RuntimeError, "visibility isolation"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.manifest()["cases"], [])

    def test_stellar_replacement_and_stale_product_fail(self):
        for kind in ("settings", "product"):
            with self.subTest(kind=kind):

                def replace():
                    if not self.r.sky.suspended:
                        return
                    if kind == "settings":
                        self.settings.set("/rtx/background/source/texture/path", "dynamic://wrong")
                    else:
                        self.r.stage.GetPrimAtPath("/Render/Product").GetAttribute("omni:rtx:background:source:texture:path").Set(
                            Sdf.AssetPath("dynamic://wrong")
                        )

                self.change = replace
                self.r.sky.update.reset_mock()
                with self.assertRaises(RuntimeError):
                    self.run_check()
                self.assert_restored()

    def test_manual_camera_takeover_preserves_the_new_pose(self):
        moved = Gf.Matrix4d(1.0)
        moved.SetTranslate(Gf.Vec3d(1, 0, 0))
        self.change = lambda: self.r.camera_op.Set(moved)
        with self.assertRaisesRegex(RuntimeError, "navigation interrupted"):
            self.run_check()
        self.assertEqual(self.r.camera_op.Get(), moved)
        self.assertEqual(self.settings.values, self.saved_settings)
        self.assertFalse(self.r.sky.suspended)
        self.assertTrue(self.manifest()["interrupted"])

    def test_ignored_cleanup_retains_primary_failure_and_never_reports_complete(self):
        key = "/rtx/post/tonemap/fNumber"
        self.settings.set(key, 11.0)
        original = self.settings.set
        self.settings.set = lambda name, value: original(name, value) if name != key or value != 11.0 else None
        self.capture_error = RuntimeError("writer original")
        with self.assertRaisesRegex(RuntimeError, "writer original"):
            self.run_check()
        data = self.manifest()
        self.assertEqual(data["status"], "restoration failed")
        self.assertIn("settings restoration differs", data["restoration_error"])
        self.assertNotIn("restored_at", data)

    def test_stronger_exposure_and_ignored_control_fail_before_capture(self):
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            self.r.camera.GetExposureFStopAttr().Set(2.0)
        original = self.r.stage.GetSessionLayer().ExportToString()
        with self.assertRaisesRegex(RuntimeError, "exposure did not take effect"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetSessionLayer().ExportToString(), original)
        self.assertEqual(self.manifest()["cases"], [])

    def test_operator_edit_target_is_preserved_and_owned_properties_cleaned(self):
        self.change = lambda: self.r.stage.SetEditTarget(self.r.stage.GetSessionLayer())
        with self.assertRaisesRegex(RuntimeError, "controls changed"):
            self.run_check()
        self.assert_restored()
        self.assertEqual(self.r.stage.GetEditTarget().GetLayer(), self.r.stage.GetSessionLayer())

    def test_changed_view_resolution_and_camera_binding_interrupt_capture(self):
        self.change = lambda: setattr(self.r.view, "resolution", (200, 80))
        with self.assertRaisesRegex(RuntimeError, "controls changed"):
            self.run_check()
        self.assertEqual(self.manifest()["cases"], [])
        self.assert_restored()

    def test_exact_runner_source_is_required_before_mutation(self):
        self.scope["observatory_validation_source"]["sha256"] = "tampered"
        with self.assertRaisesRegex(RuntimeError, "exact execution-source"):
            self.run_check()
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), self.original)
        self.r.sky.update.assert_not_called()

    def test_analyzer_rejects_partial_unrestored_changed_source_and_contamination(self):
        data = json.loads(self.run_check().read_text())

        def clone():
            return json.loads(json.dumps(data))

        for name in ("partial", "unrestored", "source", "visibility", "await", "input", "physical"):
            with self.subTest(name=name):
                changed = clone()
                if name == "partial":
                    changed["cases"].pop()
                elif name == "unrestored":
                    changed["restoration_readback"]["settings_verified"] = False
                elif name == "source":
                    changed["sources"][0]["sha256"] = "wrong"
                elif name == "visibility":
                    changed["cases"][0]["isolation"]["world_visibility"] = "inherited"
                elif name == "await":
                    changed["cases"][0]["isolation_observations"][0]["world_visibility"] = "inherited"
                elif name == "input":
                    changed["input_buffer"]["sha256"] = "wrong"
                elif name == "physical":
                    changed["physical_snapshot_preserved"] = False
                with self.assertRaises(ValueError):
                    analysis.validate_manifest(changed)

    def test_failed_scientific_transfer_is_retained_and_returns_failure(self):
        self.run_check()
        reader = Mock()
        reader.__enter__ = Mock(return_value=SimpleNamespace(channels=lambda: {"RGBA": SimpleNamespace(pixels=np.ones((40, 100, 4), dtype=np.float32))}))
        reader.__exit__ = Mock(return_value=False)
        directory = next(self.root.rglob("manifest.json")).parent
        self.assertEqual(analysis.main(directory), 1)
        self.assertEqual(json.loads((directory / "transfer_analysis.json").read_text())["status"], "failed")

    def test_wrong_active_camera_is_refused_before_mutation(self):
        self.r.view.camera_path = "/OtherCamera"
        with self.assertRaisesRegex(RuntimeError, "active operator camera"):
            self.run_check()
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), self.original)
        self.r.sky.update.assert_not_called()

    def test_original_float_buffer_can_pass_while_half_exr_fails(self):
        levels = np.asarray([0, 1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 0.01, 0.1], dtype=np.float32)
        self.buffer[:, :, :3] = levels[np.arange(100) * len(levels) // 100][None, :, None]
        path = self.run_check()
        self.assertEqual(analysis.main(path.parent), 0)
        result = json.loads((path.parent / "transfer_analysis.json").read_text())
        self.assertEqual(result["measurement_origin"], "native callback bytes")
        self.assertEqual(result["file_status"], "failed")
        self.assertTrue(all(case["quantization_only_file_failure"] for case in result["cases"]))

    def test_native_source_and_pair_tampering_is_rejected(self):
        data = json.loads(self.run_check().read_text())
        case = data["cases"][0]
        Path(case["native_capture"]["raw"]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            analysis.validate_manifest(data)


class RadiometryAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        path = STUDY / "src/observatory/cli/validate/analyze_radiometry.py"
        spec = importlib.util.spec_from_file_location("radiometry_analysis", path)
        self.analysis = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.analysis)
        self.capture = self.root / "fixture.exr"
        self.capture.write_bytes(b"analytic CPU fixture; no rendered science evidence")
        self.pixels = np.ones((256, 256, 4), dtype=np.float32)
        self.capture_row = {
            "path": str(self.capture),
            "luminance_cd_m2": 1000.0,
            "linear_exposure_scale": 0.001,
            "sha256": sha256(self.capture),
            "case": [16.0, 1000.0, 100.0, 0.005],
        }
        self.data = {
            "schema": "observatory-native-radiometry-v2",
            "status": "captures complete",
            "captures": [self.capture_row],
            "planned_cases": [self.capture_row["case"]],
            "physical_snapshot_preserved": True,
            "interrupted": False,
            "restored_at": "fixture",
            "sources": [],
        }

    def run_analysis(self):
        atomic_json(self.root / "manifest.json", self.data)
        reader = Mock()
        reader.__enter__ = Mock(return_value=SimpleNamespace(channels=lambda: {"RGBA": SimpleNamespace(pixels=self.pixels)}))
        reader.__exit__ = Mock(return_value=False)
        with patch.object(self.analysis.OpenEXR, "File", return_value=reader):
            self.analysis.main(self.root)

    def test_failed_background_never_reports_agreement(self):
        self.pixels[100:200, 100:200, :3] = 0.0
        self.pixels[108:148, 108:148, :3] = 1.0
        with self.assertRaisesRegex(ValueError, "comparison failed"):
            self.run_analysis()
        result = json.loads((self.root / "analysis.json").read_text())
        self.assertEqual(result["status"], "fail")
        self.assertIn("do not agree", result["conclusion"])
        self.assertEqual(result["cases"][0]["patch_mean_rgb"], [1.0, 1.0, 1.0])

    def test_agreement_requires_complete_unchanged_evidence(self):
        self.run_analysis()
        result = json.loads((self.root / "analysis.json").read_text())
        self.assertEqual(result["status"], "pass")
        self.capture.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum changed"):
            self.run_analysis()

    def test_empty_partial_interrupted_and_incomplete_cases_are_rejected(self):
        for update in ({"captures": []}, {"status": "in progress"}, {"interrupted": True}, {"physical_snapshot_preserved": False}, {"planned_cases": []}):
            original = dict(self.data)
            self.data.update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.run_analysis()
            self.data = original

    def test_visibility_evidence_is_required_for_current_schema(self):
        self.data["schema"] = "observatory-native-radiometry-v3"
        with self.assertRaisesRegex(ValueError, "verified world"):
            self.run_analysis()
        self.capture_row["applied_controls"] = {"settings": {"/rtx/background/source/texture/path": "dynamic://fixture"}}
        self.capture_row["isolation"] = {"verified": True, "world_visibility": "invisible", "background": {"texture:path": "dynamic://fixture"}}
        self.run_analysis()
        self.capture_row["isolation"]["world_visibility"] = "inherited"
        with self.assertRaisesRegex(ValueError, "verified world"):
            self.run_analysis()


if __name__ == "__main__":
    unittest.main()
