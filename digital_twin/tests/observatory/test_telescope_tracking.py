"""Check telescope camera ownership against independently moved physical frames."""

import ast
import asyncio
import copy
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import atomic_json, knob, solver_owned, utc
from observatory.director import Control, control_status
from observatory.frames import ease_curve, look_rotation
from observatory.presentation import VERITAS_TRANSFER_DISCLOSURE
from observatory.telescope_views import telescope_pose


def framing_targets():
    """The runtime's framing target table read from its source, since importing runtime.py needs Kit."""
    tree = ast.parse((Path(__file__).resolve().parents[2] / "src/observatory/runtime.py").read_text())
    node = next(item for item in tree.body if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", None) == "FRAMING_TARGETS")
    return ast.literal_eval(node.value)

def runtime_class(methods=None, extra=None):
    path = STUDY / "src/observatory/runtime.py"
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    methods = methods or ("apply_snapshot", "take_camera_control", "cancel_transition", "set_follow", "encounter_camera_pose", "track_view")
    node.body = [method for method in node.body if isinstance(method, ast.FunctionDef) and method.name in methods]
    namespace = {"__name__": "observatory.tracking_fixture", "__package__": "observatory", "np": np, "FRAMING_TARGETS": framing_targets(), **(extra or {})}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), namespace)
    return namespace["Runtime"]


class TelescopeTrackingTests(unittest.TestCase):
    def setUp(self):
        self.description = {
            "minimum_m": [-12.0, -3.0, -2.0],
            "maximum_m": [2.0, 4.0, 8.0],
            "axes": {"boresight": [0.0, 0.0, 1.0], "sunward": [1.0, 0.0, 0.0]},
            "geometry_path": "/GeometryAlignment",
        }
        self.center = np.array([1.4e11, -2.0e10, 7.0e8])
        self.events = []

    def runtime(self, preset):
        r = runtime_class()()
        r.ref = SimpleNamespace(indices={"Sun": 0, "JWST": 1}, crafts={"JWST": {}})
        r.focus = "JWST"
        r.frame = "heliocentric"
        r.preset = preset
        r.snapshot = {
            "states": np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [*self.center, 0.0, 30000.0, 0.0]]),
            "active": np.array([True, True]),
            "orientations": {"Sun": np.eye(3), "JWST": np.eye(3)},
        }
        pose = telescope_pose(preset, self.description, self.center, np.eye(3), self.center, [0.0, 30000.0, 0.0], np.radians(40.0), 1.6)
        r.eye = pose["eye"]
        r.target = pose["target"]
        r.rotation = pose["rotation"]
        r.origin = self.center + np.array([50.0, 60.0, 70.0])
        r.previous_guard_eye = r.eye.copy()
        r.telescope_geometry = lambda name: self.description
        r.camera_owned = True
        r.follow_enabled = True
        r.transition = None
        r.camera_adapter = None
        r.units = 1000.0
        r.frame_r = np.eye(3)
        r.recording = SimpleNamespace(active=False)
        r.cancel_tour = lambda reason: None
        r.activity = SimpleNamespace(emit=lambda event, **values: self.events.append((event, values)))
        return r

    def moved_snapshot(self, r):
        snapshot = copy.deepcopy(r.snapshot)
        snapshot["states"][1, :3] += np.array([200.0, 300.0, 400.0])
        snapshot["orientations"]["JWST"] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        return snapshot

    def test_body_attached_view_transports_pose_in_double_precision_and_origin_by_translation(self):
        r = self.runtime("body_inspection")
        snapshot = self.moved_snapshot(r)
        before = {name: getattr(r, name).copy() for name in ("eye", "target", "origin", "previous_guard_eye")}
        attitude = snapshot["orientations"]["JWST"]
        r.apply_snapshot(snapshot)
        for name in ("eye", "target", "previous_guard_eye"):
            np.testing.assert_allclose(getattr(r, name), snapshot["states"][1, :3] + attitude @ (before[name] - self.center), rtol=0, atol=2e-5)
        np.testing.assert_allclose(r.origin, before["origin"] + self.anchor(snapshot) - self.anchor(self.runtime("body_inspection").snapshot), rtol=0, atol=2e-5)
        np.testing.assert_allclose(r.rotation.T @ r.rotation, np.eye(3), rtol=0, atol=1e-12)

    def anchor(self, snapshot):
        """The body-attached anchor a telescope preset follows: the geometry center carried by the body's attitude."""
        local = (np.asarray(self.description["minimum_m"]) + np.asarray(self.description["maximum_m"])) / 2
        return snapshot["states"][1, :3] + snapshot["orientations"]["JWST"] @ local

    def test_a_far_origin_does_not_swing_stage_coordinates_when_the_anchor_turns(self):
        r = self.runtime("body_inspection")
        # the origin rides the camera up to the rebase threshold, about 84 km; a small attitude step must not move the anchor or the camera in stage space by that lever arm
        r.origin = r.eye + np.array([80000.0, 0.0, 0.0])
        snapshot = copy.deepcopy(r.snapshot)
        snapshot["states"][1, :3] += np.array([30000.0 * 4.7, 0.0, 0.0])
        snapshot["orientations"]["JWST"] = Rotation.from_euler("z", 0.16, degrees=True).as_matrix()
        stage_anchor = self.anchor(r.snapshot) - r.origin
        stage_eye = r.eye - r.origin
        r.apply_snapshot(snapshot)
        np.testing.assert_allclose(self.anchor(snapshot) - r.origin, stage_anchor, rtol=0, atol=1e-6)
        self.assertLess(float(np.linalg.norm((r.eye - r.origin) - stage_eye)), 1.0)

    def test_orbital_follow_tracks_rotating_geometry_center(self):
        r = self.runtime("orbital_follow")
        snapshot = copy.deepcopy(r.snapshot)
        snapshot["orientations"]["JWST"] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        r.apply_snapshot(snapshot)
        local_center = (np.asarray(self.description["minimum_m"]) + self.description["maximum_m"]) / 2
        expected = self.center + snapshot["orientations"]["JWST"] @ local_center
        np.testing.assert_allclose(
            r.target, expected, rtol=0, atol=2e-5, err_msg="orbital direction ownership must not freeze the body-attached geometry-center offset"
        )

    def test_boresight_sky_follows_attitude_but_explicit_icrs_pointing_does_not(self):
        for tracking in ("registered_boresight", None):
            r = self.runtime("body_inspection")
            r.preset = "sky"
            r.sky_tracking = tracking
            before = r.eye.copy()
            rotation = r.rotation.copy()
            snapshot = self.moved_snapshot(r)
            attitude = snapshot["orientations"]["JWST"] if tracking else np.eye(3)
            r.apply_snapshot(snapshot)
            np.testing.assert_allclose(r.eye, snapshot["states"][1, :3] + attitude @ (before - self.center), rtol=0, atol=2e-5)
            np.testing.assert_allclose(r.rotation, attitude @ rotation, atol=1e-12)

    def test_boresight_sky_manual_takeover_releases_attitude_follow(self):
        r = self.runtime("body_inspection")
        r.preset = "sky"
        r.sky_tracking = "registered_boresight"
        r.camera_owned = False
        r.follow_enabled = False
        eye = r.eye.copy()
        rotation = r.rotation.copy()
        r.apply_snapshot(self.moved_snapshot(r))
        np.testing.assert_array_equal(r.eye, eye)
        np.testing.assert_array_equal(r.rotation, rotation)

    def test_inactive_telescope_snapshot_preserves_finite_camera_without_halt(self):
        r = self.runtime("body_inspection")
        snapshot = copy.deepcopy(r.snapshot)
        snapshot["active"][1] = False
        snapshot["states"][1] = 0.0
        snapshot["orientations"].pop("JWST")
        r.apply_snapshot(snapshot)
        self.assertIs(r.snapshot, snapshot)
        self.assertTrue(np.isfinite(r.eye).all())
        self.assertTrue(np.isfinite(r.target).all())

    def test_manual_takeover_remains_inertial_across_pose_changes_and_rebase(self):
        r = self.runtime("body_inspection")
        eye = r.eye + np.array([13.0, -7.0, 4.0])
        target = r.target + np.array([2.0, 3.0, -1.0])
        rotation = look_rotation(eye, target, [0.0, 0.0, 1.0])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation.T
        matrix[3, :3] = (eye - r.origin) / r.units
        coi = (target - eye) @ rotation / r.units
        r.camera = SimpleNamespace(GetPrim=lambda: SimpleNamespace(GetAttribute=lambda name: SimpleNamespace(Get=lambda: coi)))
        r.take_camera_control(actual=matrix)
        self.assertFalse(r.camera_owned)
        self.assertFalse(r.follow_enabled)
        np.testing.assert_allclose(r.eye, eye, rtol=0, atol=2e-5)
        before = {name: getattr(r, name).copy() for name in ("eye", "target", "origin", "rotation")}
        r.apply_snapshot(self.moved_snapshot(r))
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(r, name), value)

    def test_inactive_telescope_presets_show_prerequisite(self):
        context = {
            "actions": {"preset"},
            "ready": True,
            "update_active": True,
            "capture_active": False,
            "recording_active": False,
            "calendar_pending": False,
            "physics_pending": False,
            "focus": "JWST",
            "active": {"JWST": False},
            "telescope_targets": ("JWST",),
            "telescope_presets": ("body_inspection",),
            "surface_targets": (),
            "terrain_ready": True,
        }
        status = control_status(Control("body inspection", "preset", {"preset": "body_inspection"}), context)
        self.assertFalse(status["enabled"])
        self.assertTrue(status["reason"])


class EncounterTrackingTests(unittest.TestCase):
    setUp = TelescopeTrackingTests.setUp
    runtime = TelescopeTrackingTests.runtime
    moved_snapshot = TelescopeTrackingTests.moved_snapshot

    def overview(self):
        r = self.runtime("body_inspection")
        r.preset = "inspector_overview"
        r.focus = "VERITAS"
        r.encounter_overview_autofit = True
        r.snapshot.update(et=0.0, branch="fixture")
        packet = {
            "name": "VERITAS",
            "et": 0.0,
            "environment_branch": "fixture",
            "body_state": [*self.center, 0.0, 0.0, 0.0],
            "body_to_inertial": np.eye(3).tolist(),
            "body_bounds_m": [[-2.0, -3.0, -1.0], [1.0, 4.0, 2.0]],
        }
        packet["body_state"][0] += 120.0
        r.encounter = SimpleNamespace(target="JWST", packet=packet, target_state=lambda: copy.deepcopy(packet))
        r.view = SimpleNamespace(resolution=(1600, 1000))
        r.camera = SimpleNamespace(
            GetHorizontalApertureAttr=lambda: SimpleNamespace(Get=lambda: 36.0), GetFocalLengthAttr=lambda: SimpleNamespace(Get=lambda: 50.0)
        )
        pose = r.encounter_camera_pose()
        r.eye = pose["eye"]
        r.target = pose["target"]
        r.rotation = pose["rotation"]
        return r

    def test_follow_fits_coherent_pair_without_following_inspector_attitude(self):
        r = self.overview()
        snapshot = copy.deepcopy(r.snapshot)
        snapshot["et"] = 1.0
        snapshot["states"][1, :3] += [200.0, 300.0, 400.0]
        r.encounter.packet = copy.deepcopy(r.encounter.packet)
        r.encounter.packet["et"] = 1.0
        r.encounter.packet["body_state"][:3] = (snapshot["states"][1, :3] + [50.0, 10.0, 0.0]).tolist()
        r.encounter.packet["body_to_inertial"] = Rotation.from_euler("z", 115.0, degrees=True).as_matrix().tolist()
        before = copy.deepcopy(snapshot)
        packet = copy.deepcopy(r.encounter.packet)
        rotation = r.rotation.copy()
        r.apply_snapshot(snapshot)
        expected = r.encounter_camera_pose(snapshot, r.encounter.packet)
        for key in ("eye", "target", "rotation"):
            np.testing.assert_array_equal(getattr(r, key), expected[key])
        np.testing.assert_array_equal(r.rotation, rotation)
        np.testing.assert_array_equal(snapshot["states"], before["states"])
        self.assertEqual(r.encounter.packet, packet)

    def test_manual_pose_is_preserved_after_autofit_disabled(self):
        r = self.overview()
        r.encounter_overview_autofit = False
        r.eye += np.array([10.0, 20.0, 30.0])
        r.target += np.array([7.0, 11.0, 13.0])
        snapshot = self.moved_snapshot(r)
        before = {name: getattr(r, name).copy() for name in ("eye", "target", "origin", "rotation")}
        delta = snapshot["orientations"]["JWST"]
        r.apply_snapshot(snapshot)
        for name in ("eye", "target"):
            np.testing.assert_allclose(getattr(r, name), snapshot["states"][1, :3] + delta @ (before[name] - self.center), rtol=0, atol=2e-5)
        np.testing.assert_allclose(r.origin, before["origin"] + snapshot["states"][1, :3] - self.center, rtol=0, atol=2e-5)
        np.testing.assert_allclose(r.rotation, delta @ before["rotation"], rtol=0, atol=1e-12)

    def test_mixed_epoch_or_branch_is_rejected_before_framing(self):
        r = self.overview()
        for key, value in (("et", 1.0), ("environment_branch", "other")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "coherent"):
                r.encounter_camera_pose(packet={**r.encounter.packet, key: value})

    def test_manual_zoom_orbit_and_pan_disable_automatic_fitting(self):
        controls = runtime_class(methods=("zoom", "orbit", "pan"))
        for name, arguments in (("zoom", {"factor": 0.8}), ("orbit", {"yaw_degrees": 15.0}), ("pan", {"horizontal": 0.1})):
            r = self.overview()
            r.guard_camera = lambda: None
            r.rebase_camera = lambda: None
            r._render = lambda: None
            r.surface_zoom = lambda eye, pivot, requested: (requested, {})
            r.camera_surface_clearance_m = None
            before = copy.deepcopy(r.snapshot)
            getattr(controls, name)(r, **arguments)
            self.assertFalse(r.encounter_overview_autofit)
            self.assertTrue(r.follow_enabled)
            np.testing.assert_array_equal(r.snapshot["states"], before["states"])


class TelescopeTransitionTests(unittest.IsolatedAsyncioTestCase):
    def transition_runtime(self):
        stage = object()
        events = []
        eye = np.array([0.0, 0.0, 10.0])
        target = np.zeros(3)
        omni = SimpleNamespace(usd=SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage)))
        namespace = {"time": time, "omni": omni, "knob": knob, "solver_owned": solver_owned, "look_rotation": look_rotation, "ease_curve": ease_curve, "atomic_json": atomic_json, "utc": utc, "VERITAS_TRANSFER_DISCLOSURE": VERITAS_TRANSFER_DISCLOSURE}
        r = runtime_class(methods=("update", "track_view"), extra=namespace)()
        r.stage = stage
        r.last_update = time.perf_counter()
        r.last_telemetry = r.last_update
        r.capture_hold = None
        r.last_camera = None
        r.camera_op = SimpleNamespace(Get=lambda: np.eye(4))
        r.poll_snapshot = lambda: None
        r.enforce_frame_budget = lambda: None
        r.enforce_antialiasing = lambda: None
        r.playing = False
        r.flyover = None
        r.tour = None
        r.film = None
        r.eye = eye.copy()
        r.target = target.copy()
        r.rotation = look_rotation(eye, target, [0.0, 1.0, 0.0])
        r.focus = "JWST"
        r.sub = object()
        r.activity = SimpleNamespace(emit=lambda event, **values: events.append((event, values)), progress=lambda *args, **kwargs: None)
        future = asyncio.get_running_loop().create_future()
        route = SimpleNamespace(position=lambda fraction: eye.copy())
        r.transition = {
            "start": 0.0,
            "duration": 1.0,
            "target0": target.copy(),
            "target1": target.copy(),
            "name": "body_inspection",
            "future": future,
            "route": route,
            "route_fraction": 0.0,
        }
        r.guard_camera = lambda: None
        r.rebase_camera = lambda: None
        r.settle_layout = lambda: None
        r.apply_startup_layout = lambda: None
        r.enforce_render_resolution = lambda: False
        r.last_ui_refresh = -np.inf
        r.cancel_tour = lambda reason: None
        r.auto_lamps = lambda: None
        r._render = lambda: None
        r.terrain = SimpleNamespace(update=lambda: None)
        r.sky = SimpleNamespace(update=lambda: None)
        r.overlay = SimpleNamespace(update=lambda: None)
        r.update_thermal = lambda: None
        r.update_wall = lambda: None
        r.tick_tracking = lambda: None
        r.sensor_wall = SimpleNamespace(timing={}, refresh=lambda: None)
        r.timeline = SimpleNamespace(drain=lambda: None, sync=lambda: None)
        r.transport = SimpleNamespace(next_target=lambda *args, **kwargs: None)
        r.calendar_task = None
        r.rate = 1.0
        r.pause = lambda: setattr(r, "playing", False)
        r.forces = lambda: r.snapshot["force_budget"]
        r.state = lambda: {
            "physical_provider": {"provider": {"id": "fixture"}, "mode": "builtin"},
            "calendar": {"day": 0.0, "days": 365, "year": 2026},
            "position_m": [0.0, 0.0, 0.0],
            "relative_velocity_m_s": [0.0, 0.0, 0.0],
            "camera_distance_m": 10.0,
            "branch_seed": {"utc": "fixture"},
            "propagated_span_s": 0.0,
            "reference_residual_m": {},
        }
        r.snapshot = {"clock": {"utc": "fixture", "tdb": "fixture"}, "force_budget": {"bodies": {}}}
        r.physics = SimpleNamespace(mode="fixture", future=None, provider=SimpleNamespace(mode="builtin"))
        r.frame = "heliocentric"
        r.year = 2026
        r.paths_visible = False
        r.view = SimpleNamespace(fps=1.0, resolution=(1, 1))
        r.tool_windows = {}
        r.clock_label = SimpleNamespace(text="")
        r.paths_label = SimpleNamespace(text="")
        r.telemetry_label = SimpleNamespace(text="")
        r.refresh_activity_display = lambda: None
        return r, events, future

    def run_update(self, r):
        with tempfile.TemporaryDirectory() as directory, patch("observatory.director.update_director"):
            r.root = Path(directory)
            r.session = "fixture"
            r.update(None)

    async def test_failed_final_camera_write_cannot_complete_transition(self):
        r, events, future = self.transition_runtime()

        def fail():
            raise RuntimeError("final camera write failed")

        r._render = fail
        self.run_update(r)
        self.assertTrue(future.done())
        with self.assertRaisesRegex(RuntimeError, "final camera write failed"):
            future.result()
        self.assertFalse(any(event == "camera.arrived" for event, _ in events))

    async def test_camera_success_is_reported_after_render_write(self):
        r, events, future = self.transition_runtime()
        observed = []
        r._render = lambda: observed.append(future.done())
        self.run_update(r)
        self.assertEqual(observed, [False])
        self.assertTrue(future.result()["camera_applied"])
        self.assertIsNone(r.transition)
        self.assertEqual([event for event, _ in events], ["camera.arrived"])

    async def test_guard_cancellation_does_not_report_arrival(self):
        r, events, future = self.transition_runtime()

        def cancel():
            future.cancel()
            r.transition = None

        r.guard_camera = cancel
        self.run_update(r)
        self.assertTrue(future.cancelled())
        self.assertFalse(any(event == "camera.arrived" for event, _ in events))

    async def test_render_failure_survives_tour_cleanup_cancellation(self):
        r, events, future = self.transition_runtime()

        def fail():
            raise RuntimeError("final camera write failed")

        r._render = fail
        r.cancel_tour = lambda reason: future.cancel()
        self.run_update(r)
        with self.assertRaisesRegex(RuntimeError, "final camera write failed"):
            future.result()
        self.assertFalse(any(event == "camera.arrived" for event, _ in events))


if __name__ == "__main__":
    unittest.main()


class BodyWriteGateTests(unittest.TestCase):
    """The scene phase authors a body transform only when the change is visible and rides the origin on the focus body."""

    def build(self, prims_per_body):
        from pxr import Gf, Sdf, Usd, UsdGeom

        from observatory.frames import rotation_quaternion

        def quat(matrix):
            w, x, y, z = rotation_quaternion(matrix)
            return Gf.Quatd(w, Gf.Vec3d(x, y, z))

        def set_changed(attribute, value):
            if attribute.Get() != value:
                attribute.Set(value)

        stage = Usd.Stage.CreateInMemory()
        names = list(prims_per_body)
        for name, count in prims_per_body.items():
            body = UsdGeom.Xform.Define(stage, f"/World/Bodies/{name}")
            body.AddTranslateOp()
            body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            asset = UsdGeom.Xform.Define(stage, f"/World/Bodies/{name}/MetersToStage")
            for index in range(count):
                UsdGeom.Mesh.Define(stage, f"{asset.GetPath()}/part_{index}")
        namespace = {
            "Gf": Gf,
            "Sdf": Sdf,
            "Usd": Usd,
            "UsdGeom": UsdGeom,
            "knob": knob,
            "solver_owned": solver_owned,
            "quat": quat,
            "set_changed": set_changed,
            "rotation_quaternion": rotation_quaternion,
            "time": time,
        }
        r = runtime_class(methods=("write_bodies", "pixels_per_radian", "rebase_camera", "origin_anchor"), extra=namespace)()
        r.stage = stage
        r.ref = SimpleNamespace(
            names=names, indices={n: i for i, n in enumerate(names)}, radii=np.array([[10.0, 10.0, 10.0], [6.4e6, 6.4e6, 6.4e6]]), crafts={"JWST": {}}
        )
        r.body_ops = {n: UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/Bodies/{n}")).GetOrderedXformOps() for n in names}
        r.view = SimpleNamespace(resolution=(2560, 1440))
        r.camera = SimpleNamespace(
            GetHorizontalApertureAttr=lambda: SimpleNamespace(Get=lambda: 36.0), GetFocalLengthAttr=lambda: SimpleNamespace(Get=lambda: 50.0)
        )
        r.units = 1000.0
        r.frame_r = np.eye(3)
        r.activity = SimpleNamespace(emit=lambda *args, **kwargs: None)
        r.camera_owned = True
        return r, stage

    def snapshot(self, jwst, earth):
        return {
            "states": np.array([[*jwst, 0.0, 0.0, 0.0], [*earth, 0.0, 0.0, 0.0]]),
            "active": np.array([True, True]),
            "orientations": {"JWST": np.eye(3), "Earth": np.eye(3)},
        }

    def test_far_heavy_asset_is_hidden_and_unposed_while_nearby_bodies_are_written_once_per_visible_change(self):
        from pxr import UsdGeom

        r, stage = self.build({"JWST": 150, "Earth": 3})
        r.origin = np.zeros(3)
        r.eye = np.array([0.0, 0.0, 7.0e6])
        r.focus = "Earth"
        jwst = np.array([1.5e9, 0.0, 0.0])
        r.snapshot = self.snapshot(jwst, np.zeros(3))
        first = r.write_bodies(r.snapshot)
        self.assertEqual(first, {"written": 1, "skipped": 0, "hidden": 1, "viewer": "operator"})
        # a planet far enough to be sub-pixel is never hidden: it is a point of light, not a hierarchy
        r.snapshot = self.snapshot(jwst, np.array([0.0, 0.0, -3.0e11]))
        self.assertEqual(r.write_bodies(r.snapshot)["hidden"], 1)
        r.snapshot = self.snapshot(jwst, np.zeros(3))
        r.write_bodies(r.snapshot)
        self.assertEqual(UsdGeom.Imageable(stage.GetPrimAtPath("/World/Bodies/JWST/MetersToStage")).GetVisibilityAttr().Get(), "invisible")
        self.assertEqual(UsdGeom.Imageable(stage.GetPrimAtPath("/World/Bodies/Earth/MetersToStage")).GetVisibilityAttr().Get(), "inherited")
        # the same pose again is not re-authored; a sub-pixel move is not either
        self.assertEqual(r.write_bodies(r.snapshot)["written"], 0)
        r.snapshot = self.snapshot(jwst + 1000.0, np.array([0.1, 0.0, 0.0]))
        self.assertEqual(r.write_bodies(r.snapshot), {"written": 0, "skipped": 1, "hidden": 1, "viewer": "operator"})
        # a visible move on Earth is authored; JWST coming within a pixel is shown and posed again
        r.snapshot = self.snapshot(np.array([0.0, 0.0, 6.99e6]), np.array([5.0e3, 0.0, 0.0]))
        report = r.write_bodies(r.snapshot)
        self.assertEqual(report, {"written": 2, "skipped": 0, "hidden": 0, "viewer": "operator"})
        self.assertEqual(UsdGeom.Imageable(stage.GetPrimAtPath("/World/Bodies/JWST/MetersToStage")).GetVisibilityAttr().Get(), "inherited")
        translate = r.body_ops["Earth"][0].Get()
        self.assertAlmostEqual(translate[0], 5.0)

    def test_origin_rides_the_focus_body_inside_the_precision_window(self):
        r, stage = self.build({"JWST": 150, "Earth": 3})
        r.origin = np.zeros(3)
        r.focus = "JWST"
        jwst = np.array([1.5e9, 0.0, 0.0])
        r.eye = jwst + np.array([0.0, -50.0, 0.0])
        r.snapshot = self.snapshot(jwst, np.zeros(3))
        r.rebase_camera()
        np.testing.assert_array_equal(r.origin, jwst)
        self.assertEqual(r.origin_anchor(), "JWST")
        self.assertTrue(r.camera_rebased)
        # the focus body then keeps a constant authored transform as it moves with the origin
        r.write_bodies(r.snapshot)
        moved = jwst + np.array([1000.0, 0.0, 0.0])
        r.eye = moved + np.array([0.0, -50.0, 0.0])
        r.snapshot = self.snapshot(moved, np.zeros(3))
        r.rebase_camera()
        report = r.write_bodies(r.snapshot)
        # JWST keeps its zero transform; the far Earth's 1 km origin shift is a thousandth of a pixel and is not re-authored either
        self.assertEqual(report["skipped"], 2)
        np.testing.assert_array_equal(r.body_ops["JWST"][0].Get(), (0.0, 0.0, 0.0))
        # a planet view far from the surface still rides the focus body; a flyover metres above the surface rides the camera
        r.focus = "Earth"
        r.eye = np.array([0.0, -2.0e7, 0.0])
        r.rebase_camera()
        np.testing.assert_array_equal(r.origin, np.zeros(3))
        self.assertEqual(r.origin_anchor(), "Earth")
        r.eye = np.array([0.0, -(6.4e6 + 100.0), 0.0])
        r.rebase_camera()
        np.testing.assert_array_equal(r.origin, r.eye)
        self.assertEqual(r.origin_anchor(), "camera")
        # during a camera blend the anchor never switches to the focus body; the camera rule alone moves the origin when precision needs it
        r.transition = object()
        r.eye = np.array([0.0, -2.0e7, 0.0])
        r.rebase_camera()
        np.testing.assert_array_equal(r.origin, r.eye)
        self.assertEqual(r.origin_anchor(), "camera")
        r.transition = None
        r.rebase_camera()
        np.testing.assert_array_equal(r.origin, np.zeros(3))


class CaptureOriginTests(unittest.TestCase):
    def runtime(self):
        """The capture origin methods on a stub runtime whose viewport starts on the operator camera and whose renders are counted."""
        cls = runtime_class(methods=("begin_capture_origin", "end_capture_origin"), extra={"Gf": SimpleNamespace(Matrix4d=lambda value: value)})
        r = cls()
        r.origin = np.array([39_000.0, 0.0, 0.0])
        r.snapshot = object()
        r.camera = SimpleNamespace(GetPath=lambda: "/ObservatoryCamera")
        r.view = SimpleNamespace(camera_path="/ObservatoryCamera")
        r.camera_op = SimpleNamespace(Get=lambda: "matrix")
        r.capture_hold = {"matrix": None}
        r.capture_origin_token = None
        r.sensor_viewport_binding = None
        r.body_written = {"Roman": "cached pose"}
        r.renders = []
        r._render = lambda: r.renders.append(r.origin.copy())
        return r

    def test_a_sequence_keeps_the_sensor_origin_between_photographs(self):
        r = self.runtime()
        sensor = np.array([1.0, 2.0, 3.0])
        token = r.begin_capture_origin(sensor, 900.0)
        self.assertEqual(r.body_written, {})
        r.view.camera_path = r.sensor_viewport_binding = "/World/Inspector/Sensors/PortNavigation"
        r.end_capture_origin(token)
        np.testing.assert_array_equal(r.origin, sensor)
        self.assertEqual(len(r.renders), 1)
        # the next photograph rebases by the sensor's own motion, not by the operator origin's separation
        moved = sensor + np.array([0.6, 0.0, 0.0])
        token = r.begin_capture_origin(moved, 900.0)
        np.testing.assert_array_equal(token["origin"], sensor)
        r.end_capture_origin(token)
        np.testing.assert_array_equal(r.origin, moved)

    def test_a_single_photograph_restores_the_operator_origin(self):
        r = self.runtime()
        operator = r.origin.copy()
        token = r.begin_capture_origin(np.array([1.0, 2.0, 3.0]), 900.0)
        r.end_capture_origin(token)
        np.testing.assert_array_equal(r.origin, operator)
        self.assertEqual(len(r.renders), 2)
        self.assertIsNone(r.capture_origin_token)


class AutoLampTests(unittest.TestCase):
    # the earlier boresight-point rule, kept behind OBS_LAMP_PLANNER=0 and as the plan's legacy verdict
    def runtime(self, strobe_heads, sensor="PortTelephoto", area="secondary_mirror"):
        import math

        # the phase-angle switch is this test's subject; the shadow-aware switch reads the live thermal mesh and is proven on a session
        patcher = patch.dict("os.environ", {"OBS_LAMP_AUTO_SHADOW": "0"})
        patcher.start()
        self.addCleanup(patcher.stop)
        r = runtime_class(methods=("legacy_auto_lamps", "lamp_surface_light", "lamp_purpose", "lamp_auto_strobes", "track_view"), extra={"knob": knob, "math": math})()
        self.calls = []
        r.ref = SimpleNamespace(indices={"Sun": 0, "JWST": 1})
        # VERITAS H 40 m beyond JWST on the far side from the Sun, so the camera looks at the unlit side
        r.display_snapshot = {"states": np.array([[0.0, 0.0, 0.0], [1.5e11, 0.0, 0.0]])}
        r.display_packet = None
        actuators = SimpleNamespace(composed={"lamps": {"LeftTop": {}}, "strobes": strobe_heads}, lamps={"LeftTop": {"on": False}})
        packet = {"body_state": [1.5e11 + 40.0, 0.0, 0.0], "tracking": {"track": {"sensor": sensor, "area": area}}}
        r.encounter = SimpleNamespace(packet=packet, target="JWST", active=True, actuators=actuators, receipt={"thermal_sensors": ["/World/Inspector/Sensors/UpperLWIR", "/World/Inspector/Sensors/ZoomLWIR"]})
        r.exposure_mode = "daylight"
        r.veritas_strobes = lambda on: self.calls.append(("strobes", on)) or {"solver": {}}
        r.veritas_lamp = lambda lamp, on, center=False: self.calls.append(("floodlights", lamp, on)) or {"solver": {}}
        r.set_exposure = lambda mode, **kwargs: self.calls.append(("exposure", mode)) or setattr(r, "exposure_mode", mode)
        r.lamp_exposure = lambda: {}
        r.activity = SimpleNamespace(emit=lambda event, **fields: self.calls.append((event, fields.get("light"))))
        return r

    def test_a_telephoto_on_an_area_lights_it_with_the_strobe_heads(self):
        self.runtime({"UpperPortSpot": object()}).legacy_auto_lamps()
        self.assertIn(("strobes", True), self.calls)
        self.assertFalse([call for call in self.calls if call[0] in ("floodlights", "exposure")])
        self.assertIn(("veritas.lamps_auto", "strobes"), self.calls)

    def test_a_navigation_camera_on_the_whole_target_takes_the_floodlights_and_their_exposure(self):
        self.runtime({"UpperPortSpot": object()}, sensor="PortNavigation", area=None).legacy_auto_lamps()
        self.assertIn(("floodlights", "all", True), self.calls)
        self.assertIn(("exposure", "custom"), self.calls)
        self.assertNotIn(("strobes", True), self.calls)

    def test_a_vehicle_without_strobe_heads_keeps_its_floodlights_and_their_exposure(self):
        self.runtime({}).legacy_auto_lamps()
        self.assertIn(("floodlights", "all", True), self.calls)
        self.assertIn(("exposure", "custom"), self.calls)
        self.assertNotIn(("strobes", True), self.calls)

    def test_a_thermal_sensor_sees_emission_so_no_light_comes_on(self):
        r = self.runtime({"UpperPortSpot": object()}, sensor="ZoomLWIR")
        r.legacy_auto_lamps()
        self.assertFalse([call for call in self.calls if call[0] in ("strobes", "floodlights") and call[-1] is True])
        self.assertIn(("veritas.lamps_auto", None), self.calls)

    def test_moving_from_the_whole_target_to_an_area_hands_the_floodlights_to_the_strobes(self):
        r = self.runtime({"UpperPortSpot": object()}, sensor="PortNavigation", area=None)
        r.legacy_auto_lamps()
        r.encounter.actuators.lamps["LeftTop"]["on"] = True
        r.encounter.packet["tracking"]["track"] = {"sensor": "PortTelephoto", "area": "secondary_mirror"}
        self.calls.clear()
        r.legacy_auto_lamps()
        # the light that no longer serves the view goes off before the strobes come on
        self.assertEqual([call for call in self.calls if call[0] in ("strobes", "floodlights")], [("floodlights", "all", False), ("strobes", True)])
        self.assertIn(("exposure", "daylight"), self.calls)


class PlannedLampRecordTests(unittest.TestCase):
    # the plan's record and battery budget across the packets a live session holds; sessions 87de85dc and b4aed208 found each case
    def runtime(self, encounter_packet, display_packet=None):
        import math

        try:
            import warp as wp
        except ImportError:
            self.skipTest("warp is not installed")
        from observatory import lamp_planner as lp

        wp.init()
        # a square face 20 m ahead of the camera, its far side towards the Sun, so the whole view is in shadow
        points = np.array([[-5.0, 20.0, -5.0], [5.0, 20.0, -5.0], [5.0, 20.0, 5.0], [-5.0, 20.0, 5.0]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        corners = points[tris]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        self.mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device="cpu"), indices=wp.array(tris.reshape(-1), dtype=wp.int32, device="cpu"))
        camera = lp.Camera(name="PortTelephoto", role="tracked", position=np.zeros(3), forward=np.array([0.0, 1.0, 0.0]), up=np.array([0.0, 0.0, 1.0]),
                           tan_half_w=0.2, tan_half_h=0.2, need_lux=100.0, kinds=("strobe", "flood"))
        lights = [lp.Light(name="UpperPortSpot", kind="strobe", position=np.array([0.3, 0.0, 0.3]), axis=np.array([0.0, 1.0, 0.0]), on_axis_cd=1.0e6,
                           cone_half_rad=math.radians(2.5), softness=0.3, power_w=4.0),
                  lp.Light(name="LeftTop", kind="flood", position=np.array([0.7, 0.0, 1.2]), on_axis_cd=4.8e4, cone_half_rad=math.radians(22.0), softness=0.3,
                           power_w=248.0, body_axes=np.eye(3), pan_limits=(-2.9, 2.9), tilt_limits=(-1.57, 1.57))]
        r = runtime_class(methods=("plan_lamps", "apply_lamp_plan", "lamps_release"), extra={"knob": knob, "math": math, "time": time})()
        r.lamp_planner = lp.LampPlanner(self.mesh, wp.array(normals.astype(np.float32), dtype=wp.vec3, device="cpu"), 1.0, "cpu")
        r.lamp_scene = lambda encounter, target, states, packet: ([camera], lights, np.array([0.0, 1.0, 0.0]), 1.28e5)
        self.commands = []
        self.actuators = SimpleNamespace(composed={"lamps": {"LeftTop": {}}, "strobes": {"UpperPortSpot": {}}}, lamps={"LeftTop": {"on": False, "pan_rad": 0.0, "tilt_rad": 0.0}},
                                         strobe_heads={}, command_lamps=lambda name, on, pan_deg=None, tilt_deg=None: self.commands.append((name, on)),
                                         command_strobes=lambda on, heads: self.commands.append((tuple(heads), on)))
        r.encounter = SimpleNamespace(packet=encounter_packet, target="JWST", active=True, actuators=self.actuators, command_lamps=lambda: {}, pose_now=lambda: {})
        r.display_packet = display_packet
        r.display_snapshot = {"states": np.array([[0.0, 0.0, 0.0], [1.5e11, 0.0, 0.0]])}
        r.ref = SimpleNamespace(indices={"Sun": 0, "JWST": 1})
        r.exposure_mode = "daylight"
        r.set_exposure = lambda mode, **kwargs: setattr(r, "exposure_mode", mode)
        r.lamp_exposure = lambda: {}
        r.lamp_exposure_modes = lambda: {}
        r.legacy_lamp_verdict = lambda encounter, target, states: {"hit": False, "would_light": None, "sensor": "PortTelephoto"}
        return r

    def rows(self, root):
        import json

        return [json.loads(line) for line in (Path(root) / "logs/activity.jsonl").read_text().splitlines()]

    def test_a_plan_without_a_battery_reading_is_recorded_and_shown_as_unknown(self):
        from observatory.common import Activity
        from observatory.sensor_wall import lights_text

        # a recorded encounter's packet carries no battery reading; session 87de85dc raised on every plan record until the live encounter took over
        r = self.runtime({"body_state": [1.5e11 + 40.0, 0.0, 0.0]})
        with tempfile.TemporaryDirectory() as root:
            r.activity = Activity(root)
            r.plan_lamps()
            planned = lights_text(r)
            # VERITAS H moves beyond the lamp range, so the next plan releases every light it switched on
            r.encounter.packet["body_state"][0] += 2.0 * knob("OBS_LAMP_AUTO_RANGE_M", 1000.0)
            self.actuators.lamps["LeftTop"]["on"] = True
            self.actuators.strobe_heads["UpperPortSpot"] = True
            r.lamp_plan_due = 0.0
            r.plan_lamps()
            rows = self.rows(root)
        plans = [row for row in rows if row["event"] == "veritas.lamp_plan"]
        sample = next(row for row in rows if row["event"] == "veritas.lamp_plan.sample")
        self.assertEqual([row["change"] for row in plans], ["changed", "released"])
        self.assertIsNone(sample["battery_fraction"])
        self.assertEqual(sample["battery_source"], "none")
        self.assertEqual(sample["tier"], "unknown battery")
        # without a reading the budget is unlimited, so the shadowed view still gets its lights
        self.assertIn(("LeftTop", True), self.commands)
        self.assertIn("unknown battery", planned)
        self.assertNotIn("nan", planned)
        self.assertEqual(self.commands[-2:], [("LeftTop", False), (("UpperPortSpot",), False)])

    def test_a_playing_session_budgets_the_lights_from_the_encounters_charge(self):
        from observatory.common import Activity
        from observatory.sensor_wall import lights_text

        # while the observatory plays, the displayed pose is presentation-only and carries no resources; session b4aed208 planned 741 of 763 samples with no charge, one of them at 0.095
        encounter_packet = {"body_state": [1.5e11 + 40.0, 0.0, 0.0], "resources": {"battery_fraction": 0.095}}
        display_packet = {"presentation_only": True, "body_state": [1.5e11 + 40.0, 0.0, 0.0]}
        r = self.runtime(encounter_packet, display_packet)
        with tempfile.TemporaryDirectory() as root:
            r.activity = Activity(root)
            r.plan_lamps()
            shown = lights_text(r)
            sample = next(row for row in self.rows(root) if row["event"] == "veritas.lamp_plan.sample")
        self.assertEqual(sample["battery_source"], "encounter")
        self.assertAlmostEqual(sample["battery_fraction"], 0.095)
        self.assertEqual(sample["tier"], "lights off to save the battery")
        self.assertEqual(sample["on"], [])
        self.assertNotIn(("LeftTop", True), self.commands)
        self.assertIn("battery 9.5%", shown)
