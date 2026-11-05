"""Check live foreground chapter ownership and render readiness without a renderer."""

import ast
import asyncio
import json
import sys
import tempfile
import time  # noqa: F401  names reached through exec namespaces built from globals()
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender

from observatory.calibration_state import ChapterAccumulation, DarkSkyChapter
from observatory.common import PendingAction, solver_owned
from observatory.readiness import startup_readiness_reason
from observatory.tour import GuidedTour


class Settings:
    def __init__(self, values):
        self.values = values.copy()
        self.ignore = None

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        if key != self.ignore:
            self.values[key] = value


class ChapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Sphere.Define(stage, "/World/Foreground")
        camera = UsdGeom.Camera.Define(stage, "/Camera")
        op = camera.AddTransformOp()
        op.Set(Gf.Matrix4d(1.0))
        product = UsdRender.Product.Define(stage, "/Render/Product")
        for name, kind, value in [
            ("omni:rtx:rendermode", Sdf.ValueTypeNames.Token, "Real-Time Path-Tracing"),
            ("omni:rtx:rt:fp32Target", Sdf.ValueTypeNames.Bool, False),
            ("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt, 64),
            ("omni:rtx:pt:denoising:enabled", Sdf.ValueTypeNames.Bool, True),
            ("omni:rtx:post:bloom:enabled", Sdf.ValueTypeNames.Bool, True),
        ]:
            product.GetPrim().CreateAttribute(name, kind).Set(value)
        attrs = [camera.GetExposureFStopAttr(), camera.GetExposureIsoAttr(), camera.GetExposureTimeAttr(), camera.GetExposureResponsivityAttr()]
        values = [16.0, 100.0, 0.005, 1.0]
        for attr, value in zip(attrs, values, strict=False):
            attr.Set(value)
            attr.SetCustomDataByKey("retained", "source exposure")
        settings = {
            "/rtx/rendermode": "RealTimePathTracing",
            "/rtx/raytracing/fp32Target": False,
            "/rtx/rtpt/fp32Target": False,
            "/rtx/pathtracing/totalSpp": 64,
            "/rtx/pathtracing/radianceBias": 1.0,
            "/rtx/pathtracing/optixDenoiser/enabled": True,
            "/rtx/post/lensFlares/enabled": True,
        }
        settings.update(
            {"/rtx/post/tonemap/" + name: attr.Get() for name, attr in zip(("fNumber", "filmIso", "exposureTime", "responsivity"), attrs, strict=False)}
        )
        self.settings = Settings(settings)
        self.r = SimpleNamespace(
            root=self.root,
            session="fixture",
            stage=stage,
            camera=camera,
            view=SimpleNamespace(
                camera_path="/Camera", render_product_path="/Render/Product", resolution=[2560, 1440], frame_info={"frame_number": 1, "progression": 64}
            ),
            snapshot={"et": 123.0},
            sky=SimpleNamespace(suspended=False, update=Mock()),
            sky_enhanced=True,
            activity=SimpleNamespace(emit=Mock(), progress=Mock()),
            camera_op=op,
            physics=object(),
            encounter=object(),
        )
        self.before = stage.GetRootLayer().ExportToString()
        self.physical = self.r.snapshot
        self.owners = (self.r.physics, self.r.encounter)
        self.original_settings = settings.copy()
        self.clock = [0.0]

    def owner(self):
        with patch.dict("os.environ", {"OBS_DARK_CHAPTER_SAMPLES": "128"}):
            return DarkSkyChapter(self.r, self.settings)

    def assert_preserved(self):
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), self.before)
        self.assertIs(self.r.snapshot, self.physical)
        self.assertEqual((self.r.physics, self.r.encounter), self.owners)
        self.assertFalse(self.r.sky.suspended)
        self.r.sky.update.assert_not_called()
        self.assertEqual(UsdGeom.Imageable(self.r.stage.GetPrimAtPath("/World/Foreground")).ComputeVisibility(), "inherited")

    def test_apply_verify_restore_exact_opinions_without_world_or_physics_edits(self):
        owner = self.owner()
        owner.apply()
        owner.verify()
        self.assert_preserved()
        self.assertFalse(self.r.sky_enhanced)
        self.assertEqual(self.settings.get("/rtx/rendermode"), "PathTracing")
        self.assertEqual(self.r.camera.GetExposureFStopAttr().Get(), 2.799999952316284)
        result = owner.restore()
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["preserved_external_groups"], [])
        self.assertEqual(self.settings.values, self.original_settings)
        self.assertTrue(self.r.sky_enhanced)
        self.assert_preserved()
        self.assertEqual(owner.restore(), result)
        for attr in self.r.camera.GetPrim().GetAttributes():
            self.assertFalse(self.r.stage.GetSessionLayer().GetPropertyAtPath(attr.GetPath()))

    def test_existing_session_metadata_and_edit_target_are_preserved(self):
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            self.r.camera.GetExposureIsoAttr().Set(200.0)
            self.r.camera.GetExposureIsoAttr().SetCustomDataByKey("session", "exact metadata")
        before = dict(self.r.stage.GetSessionLayer().GetPropertyAtPath("/Camera.exposure:iso").customData)
        owner = self.owner()
        owner.apply()
        self.r.stage.SetEditTarget(self.r.stage.GetSessionLayer())
        owner.restore()
        self.assertEqual(dict(self.r.stage.GetSessionLayer().GetPropertyAtPath("/Camera.exposure:iso").customData), before)
        self.assertEqual(self.r.camera.GetExposureIsoAttr().Get(), 200.0)
        self.assertEqual(self.r.stage.GetEditTarget().GetLayer(), self.r.stage.GetSessionLayer())
        self.assert_preserved()

    def test_operator_camera_and_exposure_edits_survive_restore(self):
        owner = self.owner()
        owner.apply()
        moved = Gf.Matrix4d(1.0)
        moved.SetTranslate(Gf.Vec3d(10, 20, 30))
        self.r.camera_op.Set(moved)
        with Usd.EditContext(self.r.stage, self.r.stage.GetSessionLayer()):
            self.r.camera.GetExposureIsoAttr().Set(320.0)
        self.settings.set("/rtx/post/tonemap/filmIso", 320.0)
        with self.assertRaisesRegex(RuntimeError, "externally"):
            owner.verify()
        result = owner.restore()
        self.assertTrue(result["preserved_external_groups"])
        self.assertEqual(self.r.camera.GetExposureIsoAttr().Get(), 320.0)
        self.assertEqual(self.settings.get("/rtx/post/tonemap/filmIso"), 320.0)
        self.assertEqual(self.r.camera_op.Get(), moved)
        self.assertIs(self.r.snapshot, self.physical)

    def test_operator_renderer_setting_is_not_overwritten(self):
        owner = self.owner()
        owner.apply()
        self.settings.set("/rtx/rendermode", "user renderer")
        result = owner.restore()
        self.assertEqual(self.settings.get("/rtx/rendermode"), "user renderer")
        self.assertIn(0, result["preserved_external_groups"])
        self.assertFalse(self.r.stage.GetSessionLayer().GetPropertyAtPath("/Render/Product.omni:rtx:rendermode"))

    def test_operator_weaker_exposure_edit_survives_release(self):
        owner = self.owner()
        owner.apply()
        self.r.camera.GetExposureIsoAttr().Set(320.0)
        result = owner.restore()
        self.assertTrue(result["preserved_external_groups"])
        self.assertEqual(self.r.camera.GetExposureIsoAttr().Get(), 320.0)
        self.assertEqual(self.settings.get("/rtx/post/tonemap/filmIso"), 320.0)

    def test_ignored_apply_and_cleanup_report_failures(self):
        owner = self.owner()
        self.settings.ignore = "/rtx/rtpt/fp32Target"
        with self.assertRaisesRegex(RuntimeError, "did not take effect"):
            owner.apply()
        owner.restore()
        self.assertEqual(self.settings.values, self.original_settings)
        self.assert_preserved()
        owner = self.owner()
        self.settings.ignore = None
        owner.apply()
        self.settings.ignore = "/rtx/pathtracing/totalSpp"
        with self.assertRaisesRegex(RuntimeError, "restoration failed"):
            owner.restore()
        self.assertEqual(self.settings.get("/rtx/rendermode"), self.original_settings["/rtx/rendermode"])
        self.assertFalse(self.r.sky.suspended)

    def test_missing_registered_product_rejects_before_mutation(self):
        self.r.stage.GetPrimAtPath("/Render/Product").RemoveProperty("omni:rtx:rt:fp32Target")
        before = self.r.stage.GetRootLayer().ExportToString()
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.owner()
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), before)
        self.assertEqual(self.settings.values, self.original_settings)

    def test_live_snapshot_updates_are_allowed_without_solver_interference(self):
        owner = self.owner()
        owner.apply()
        self.r.snapshot = {"et": 124.0}
        owner.verify()
        self.assertEqual(owner.state()["physical_et"], 124.0)
        owner.restore()
        self.assertEqual(self.r.snapshot, {"et": 124.0})
        self.assertEqual((self.r.physics, self.r.encounter), self.owners)

    def test_accumulation_requires_frames_and_exact_current_samples(self):
        with patch.dict("os.environ", {"OBS_DARK_CHAPTER_SETTLE_FRAMES": "2"}):
            ready = ChapterAccumulation({"frame_number": 0}, 128, lambda: self.clock[0])
        self.assertFalse(ready.update({"frame_number": 0, "progression": 128}))
        self.assertFalse(ready.update({"frame_number": 1, "progression": 127}))
        self.assertTrue(ready.update({"frame_number": 2, "progression": 128}))
        self.assertFalse(ready.update({"frame_number": 3, "progression": 1}))

    def test_continually_reset_samples_report_stall_without_pausing(self):
        with patch.dict("os.environ", {"OBS_DARK_CHAPTER_STALL_S": "2"}):
            ready = ChapterAccumulation({"frame_number": 0}, 128, lambda: self.clock[0])
        ready.update({"frame_number": 1, "progression": 1})
        self.clock[0] = 3.0
        with self.assertRaisesRegex(RuntimeError, "physical time was not changed"):
            ready.update({"frame_number": 2, "progression": 1})
        self.assertIs(self.r.snapshot, self.physical)

    def test_readiness_rejects_invalid_progress_and_frame_stalls(self):
        for value in (None, True, -1, 0.5):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                ChapterAccumulation({"frame_number": 0}, 128).update({"frame_number": 1, "progression": value})
        with patch.dict("os.environ", {"OBS_DARK_CHAPTER_STALL_S": "2"}):
            ready = ChapterAccumulation({"frame_number": 0}, 128, lambda: self.clock[0])
        self.clock[0] = 3.0
        with self.assertRaisesRegex(RuntimeError, "stopped producing"):
            ready.update({"frame_number": 0, "progression": 128})

    def make_tour(self):
        self.loop = asyncio.new_event_loop()
        self.addCleanup(self.loop.close)
        asyncio.set_event_loop(self.loop)
        self.r.ref = SimpleNamespace(names=["Sun"], crafts=[], indices={"Sun": 0})
        self.r.snapshot["active"] = [True]
        self.r.design_paths = SimpleNamespace(records=[])
        self.r.dispatch = Mock(return_value={"status": "success"})
        self.r.terrain = SimpleNamespace(failure=None)
        chapter = {"body": "Sun", "preset": "sky", "title": "Fixture dark sky", "terrain": False, "dark_sky": True, "actions": []}
        with patch("observatory.tour.chapters", return_value=[chapter]):
            tour = GuidedTour(self.r, "realtime")
        self.r.tour = tour
        return tour

    def update_tour(self, tour, now):
        module = SimpleNamespace(settings=SimpleNamespace(get_settings=lambda: self.settings))
        with patch.dict(sys.modules, {"carb": module}):
            tour.update(now)

    def test_tour_dwell_waits_for_accumulation_then_restores(self):
        tour = self.make_tour()
        with patch.dict("os.environ", {"OBS_DARK_CHAPTER_SAMPLES": "128", "OBS_DARK_CHAPTER_SETTLE_FRAMES": "1", "OBS_TOUR_STOP_S": "0"}):
            self.update_tour(tour, 0.0)
            self.assertEqual(tour.phase, "waiting for sky accumulation")
            self.assertFalse(tour.future.done())
            self.r.view.frame_info = {"frame_number": 2, "progression": 128}
            self.update_tour(tour, 1.0)
        self.assertTrue(tour.future.done())
        self.assertIsNone(tour.future.exception())
        self.assertEqual(self.settings.values, self.original_settings)
        self.assert_preserved()
        self.assertTrue(any("dark_sky_ready" in row for row in tour.history))

    def test_tour_manual_cancel_restores_without_camera_reset(self):
        tour = self.make_tour()
        self.update_tour(tour, 0.0)
        moved = Gf.Matrix4d(1.0)
        moved.SetTranslate(Gf.Vec3d(3, 4, 5))
        self.r.camera_op.Set(moved)
        tour.cancel("native pointer takeover")
        self.assertTrue(tour.future.cancelled())
        self.assertEqual(self.settings.values, self.original_settings)
        self.assertEqual(self.r.camera_op.Get(), moved)
        self.assertIs(self.r.snapshot, self.physical)

    def test_director_exposure_action_cancels_and_preserves_authored_user_choice(self):
        tour = self.make_tour()
        self.update_tour(tour, 0.0)
        self.r.camera.GetExposureIsoAttr().Set(320.0)
        self.r.activity.operations = {"manual": {"action": "exposure", "source": "button", "event": "action.completed"}}
        self.update_tour(tour, 1.0)
        self.assertTrue(tour.future.cancelled())
        self.assertIsNone(self.r.tour)
        self.assertEqual(self.r.camera.GetExposureIsoAttr().Get(), 320.0)
        self.assertEqual(self.settings.get("/rtx/post/tonemap/filmIso"), 320.0)

    def test_tour_retains_primary_error_and_cleanup_error(self):
        tour = self.make_tour()
        self.update_tour(tour, 0.0)
        self.settings.ignore = "/rtx/pathtracing/totalSpp"
        tour.dark.update = Mock(side_effect=RuntimeError("primary accumulation failure"))
        self.update_tour(tour, 1.0)
        self.assertIn("primary accumulation failure", str(tour.future.exception()))
        result = json.loads((tour.directory / "result.json").read_text())
        self.assertIn("restoration failed", result["restoration_error"])
        self.assertEqual(result["status"], "failed")

    def test_native_validator_accepts_additive_history_rows(self):
        source = Path(__file__).resolve().parents[2] / "src/observatory/native/native_tour_checks.py"
        node = next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "completed_flyovers")
        scope = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
        rows = [
            {"dark_sky_start": {}},
            {"dark_sky_ready": {}},
            {"dark_sky_restoration": {}},
            {"result": {"action": "flyover", "event": "action.completed", "result": {"body": "Earth"}}},
            {"result": {"action": "flyover", "event": "action.failed"}},
        ]
        self.assertEqual(scope["completed_flyovers"](rows), {"Earth"})


class RuntimeTourGateTests(unittest.TestCase):
    def setUp(self):
        ChapterTests.setUp(self)
        source = Path(__file__).resolve().parents[2] / "src/observatory/runtime.py"
        runtime = next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        nodes = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name in ("dispatch", "set_tour")]
        scope = {
            "__name__": "observatory.runtime",
            "__package__": "observatory",
            "PendingAction": PendingAction,
            "solver_owned": solver_owned,
            "startup_readiness_reason": startup_readiness_reason,
            "carb": SimpleNamespace(settings=SimpleNamespace(get_settings=lambda: self.settings)),
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
        for name in ("dispatch", "set_tour"):
            setattr(self.r, name, types.MethodType(scope[name], self.r))
        self.r.physics = SimpleNamespace(provider=SimpleNamespace(mode="external"))
        self.r.encounter = SimpleNamespace(active=True, packet={"status": "running", "phase": "SURVEY"})
        self.r.first_frame = True
        self.r.sub = object()
        self.r.calendar_task = None
        self.r.capture_hold = None
        self.r.recorder = SimpleNamespace(busy=False)
        self.r.recording = SimpleNamespace(active=False)
        self.r.provider_transition = None
        self.r.require_builtin_owner = Mock(side_effect=AssertionError("camera tour requested a physical owner"))
        self.r.state = lambda: {"et": self.r.snapshot["et"]}
        self.r.cancel_tour = Mock()
        self.r.film = None
        self.r.cancel_film = Mock()
        self.r.actions = {"tour": self.r.set_tour}
        self.r.activity.action = lambda name, source, params, fn, snapshot: fn(**params)
        self.inspector_patch = patch("observatory.inspectors.physics_authoring_status", return_value={})
        self.inspector_patch.start()
        self.addCleanup(self.inspector_patch.stop)

    def test_running_and_terminal_encounters_allow_camera_tour_for_external_owner(self):
        for status, phase in [("running", "SURVEY"), ("complete", "COMPLETE")]:
            self.r.encounter.packet = {"status": status, "phase": phase}
            before = (self.r.physics, self.r.physics.provider, self.r.encounter, self.r.encounter.packet, self.r.snapshot)
            instance = SimpleNamespace(future=object(), state=lambda: {"phase": "camera only"})
            with patch("observatory.tour.GuidedTour", return_value=instance):
                result = self.r.dispatch("tour", running=True)
            self.assertIsInstance(result, PendingAction)
            self.assertIs(self.r.tour, instance)
            self.assertEqual((self.r.physics, self.r.physics.provider, self.r.encounter, self.r.encounter.packet, self.r.snapshot), before)
            self.r.require_builtin_owner.assert_not_called()

    def test_physical_mutation_and_transition_guards_are_unchanged(self):
        for name in ("year", "mode", "reseed", "provider_handoff", "provider_release", "seek"):
            action = Mock()
            self.r.actions[name] = action
            with self.subTest(action=name), self.assertRaisesRegex(RuntimeError, "stop|Stop"):
                self.r.dispatch(name)
            action.assert_not_called()
        for name, value in [("provider_transition", object()), ("capture_hold", object())]:
            with patch.object(self.r, name, value), self.subTest(guard=name), self.assertRaises(RuntimeError):
                self.r.dispatch("tour", running=True)

    def test_each_tour_chapter_action_still_passes_through_dispatch(self):
        self.r.recording.active = True
        with self.assertRaisesRegex(RuntimeError, "scientific sequence"):
            self.r.dispatch("tour", running=True)
        self.r.actions["focus"] = Mock()
        self.r.capture_hold = True
        with self.assertRaisesRegex(RuntimeError, "synchronized"):
            self.r.dispatch("focus", source="tour", target="Earth")
        self.r.actions["focus"].assert_not_called()


if __name__ == "__main__":
    unittest.main()
