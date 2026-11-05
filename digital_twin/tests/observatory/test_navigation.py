"""Check swept ellipsoid clearance and scale-independent camera controls."""

import asyncio
import getpass
import json
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from observatory.camera_guard import constrain_segment, surface_point
from observatory.flyover import SurfaceFlyover
from observatory.frames import controller_rebase_state, orbit_pose, pan_pose, rotation_quaternion, unit


class CameraClearanceTests(unittest.TestCase):
    def setUp(self):
        self.settings = patch.dict(
            os.environ, {"OBS_CAMERA_CLEARANCE_M": "0.01", "OBS_CAMERA_GUARD_POSITION_TOL_M": "1e-10", "OBS_CAMERA_GUARD_ROUNDOFF_MARGIN_M": "1e-8"}
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)

    def test_oblate_equatorial_chord_cannot_tunnel_above_polar_core(self):
        radii = np.array([10.0, 10.0, 5.0])
        start = np.array([-20.0, 9.0, 0.0])
        end = np.array([20.0, 9.0, 0.0])
        point, report = constrain_segment(start, end, radii)
        self.assertIsNotNone(report)
        self.assertLess(point[0], 0.0)
        expected_x = -np.sqrt((radii[0] + 0.01) ** 2 - start[1] ** 2)
        self.assertAlmostEqual(point[0], expected_x, places=7)
        self.assertAlmostEqual(np.linalg.norm(point), 10.01, places=7)

    def test_stationary_embedded_camera_is_repaired(self):
        point = np.array([9.0, 0.0, 0.0])
        corrected, report = constrain_segment(point, point, [10.0, 10.0, 5.0])
        self.assertEqual(report["kind"], "invalid starting clearance")
        np.testing.assert_allclose(corrected, [10.01, 0.0, 0.0], rtol=0, atol=1e-10)

    def test_stationary_clear_camera_is_unchanged(self):
        point = np.array([12.0, 0.0, 0.0])
        corrected, report = constrain_segment(point, point, [10.0, 10.0, 5.0])
        np.testing.assert_array_equal(corrected, point)
        self.assertIsNone(report)

    def test_tangent_outside_body_and_clearance_is_unchanged(self):
        end = np.array([20.0, 10.02, 0.0])
        corrected, report = constrain_segment([-20.0, 10.02, 0.0], end, [10.0, 10.0, 5.0])
        np.testing.assert_array_equal(corrected, end)
        self.assertIsNone(report)

    def test_ellipsoid_normal_is_perpendicular_to_parametric_surface_tangent(self):
        angle = np.pi / 4
        surface = np.array([10 * np.cos(angle), 0.0, 5 * np.sin(angle)])
        tangent = np.array([-10 * np.sin(angle), 0.0, 5 * np.cos(angle)])
        actual, normal = surface_point(surface, [10.0, 10.0, 5.0])
        np.testing.assert_allclose(actual, surface, rtol=0, atol=1e-12)
        self.assertAlmostEqual(float(np.dot(normal, tangent)), 0.0, places=12)
        self.assertGreater(np.linalg.norm(normal - unit(surface)), 0.1)

    def test_invalid_clearance_geometry_is_rejected(self):
        for radii in ([10.0, 0.0, 5.0], [10.0, np.nan, 5.0], [10.0, 5.0]):
            with self.subTest(radii=radii), self.assertRaises(ValueError):
                constrain_segment([20.0, 0.0, 0.0], [30.0, 0.0, 0.0], radii)


class CameraControlTests(unittest.TestCase):
    def test_active_controller_rebase_preserves_gesture_anchor_and_picked_world_point(self):
        initial = np.eye(4)
        initial[3, :3] = [100.0, 200.0, 300.0]
        current = initial.copy()
        current[3, :3] += [5.0, -7.0, 11.0]
        shift = current[3, :3].copy()
        rebased = current.copy()
        rebased[3, :3] -= shift
        picked = np.array([50.0, 60.0, 70.0])
        values = {"initial_transform": initial.ravel().tolist(), "center_of_interest_picked": picked.tolist()}
        updated = controller_rebase_state(values, rebased, shift, [0.0, 0.0, -12.0], True)
        np.testing.assert_array_equal(np.asarray(updated["initial_transform"]).reshape(4, 4)[3, :3] + shift, initial[3, :3])
        np.testing.assert_array_equal(np.asarray(updated["center_of_interest_picked"]) + shift, picked)
        np.testing.assert_array_equal(np.asarray(updated["transform"]).reshape(4, 4), rebased)
        self.assertNotIn("center_of_interest_start", updated)
        np.testing.assert_array_equal(values["center_of_interest_picked"], picked)

    def test_owned_camera_resets_stale_controller_anchor_without_scene_mutation(self):
        matrix = np.eye(4)
        matrix[3, :3] = [1.0, 2.0, 3.0]
        updated = controller_rebase_state({}, matrix, [100.0, 200.0, 300.0], [0.0, 0.0, -15.0], False)
        self.assertEqual(updated["initial_transform"], updated["transform"])
        self.assertEqual(updated["center_of_interest_picked"], [])
        self.assertEqual(updated["center_of_interest_start"], [0.0, 0.0, -15.0])

    def test_orbit_quarter_turns_keep_target_and_radius(self):
        eye = np.array([0.0, 0.0, 10.0])
        target = np.zeros(3)
        rotation = np.eye(3)
        for yaw, pitch, expected in ((90.0, 0.0, [10.0, 0.0, 0.0]), (0.0, 90.0, [0.0, 10.0, 0.0]), (0.0, 180.0, [0.0, 0.0, -10.0])):
            actual, fixed, basis = orbit_pose(eye, target, rotation, yaw, pitch)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            np.testing.assert_array_equal(fixed, target)
            np.testing.assert_allclose(basis[:, 2], actual / 10.0, atol=1e-12)
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
        np.testing.assert_array_equal(eye, [0.0, 0.0, 10.0])
        np.testing.assert_array_equal(rotation, np.eye(3))

    def test_per_frame_orbit_stays_a_proper_rotation_for_minutes(self):
        from observatory.frames import look_rotation

        eye = np.array([0.0, -4.0e11, 2.8e11])
        target = np.zeros(3)
        rotation = look_rotation(eye, target, [0.0, 0.0, 1.0])
        radius = np.linalg.norm(eye)
        for _ in range(20000):
            eye, target, rotation = orbit_pose(eye, target, rotation, 2.5 / 60, 0.3 / 60)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0, places=12)
        self.assertAlmostEqual(np.linalg.norm(eye - target) / radius, 1.0, places=9)

    def test_pan_uses_full_frustum_fractions_and_preserves_view_direction(self):
        eye, target, basis = pan_pose([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], np.eye(3), 0.25, 0.5, np.pi / 2, 2.0)
        np.testing.assert_allclose(eye, [10.0, 10.0, 10.0], atol=1e-12)
        np.testing.assert_allclose(target, [10.0, 10.0, 0.0], atol=1e-12)
        np.testing.assert_array_equal(basis, np.eye(3))
        np.testing.assert_array_equal(eye - target, [0.0, 0.0, 10.0])

    def test_orbit_is_equivalent_after_astronomical_translation(self):
        offset = np.array([4e12, -3e12, 2e12])
        eye = np.array([0.0, 0.0, 1000.0])
        small = orbit_pose(eye, np.zeros(3), np.eye(3), 31.0, 27.0)
        large = orbit_pose(offset + eye, offset, np.eye(3), 31.0, 27.0)
        np.testing.assert_allclose(large[0] - offset, small[0], rtol=0, atol=np.spacing(abs(offset)).max())
        np.testing.assert_array_equal(large[1], offset)
        np.testing.assert_allclose(large[2], small[2], rtol=0, atol=1e-14)

    def test_invalid_controls_cannot_author_nan_or_reflections(self):
        with self.assertRaises(ValueError):
            orbit_pose([0, 0, 10], [0, 0, 0], np.eye(3), np.nan, 0)
        with self.assertRaises(ValueError):
            orbit_pose([0, 0, 10], [0, 0, 0], np.diag([-1, 1, 1]), 0, 0)
        with self.assertRaises(ValueError):
            pan_pose([0, 0, 10], [0, 0, 0], np.eye(3), 0, 0, np.pi, 1)
        with self.assertRaises(ValueError):
            pan_pose([0, 0, 0], [0, 0, 0], np.eye(3), 0, 0, 1, 1)

    def test_direction_normalization_is_finite_at_extreme_float_scales(self):
        expected = np.array([1.0, -1.0, 1.0]) / np.sqrt(3)
        for scale in (1e-300, 1e300):
            np.testing.assert_allclose(unit([scale, -scale, scale]), expected, rtol=1e-15)
        for value in ([np.inf, 0, 0], [np.nan, 0, 0], [0, 0, 0]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                unit(value)


class FlyoverLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        scratch = Path(os.environ.get("OBS_TEST_SCRATCH", f"/data/scratch/{getpass.getuser()}"))
        self.temporary = tempfile.TemporaryDirectory(prefix="observatory-navigation-test-", dir=scratch)
        self.addCleanup(self.temporary.cleanup)
        self.flyover = SurfaceFlyover.__new__(SurfaceFlyover)
        f = self.flyover
        now = time.perf_counter()
        f.runtime = SimpleNamespace(terrain=SimpleNamespace(failure=None, visible=set()), activity=Mock(), cancel_transition=Mock(), flyover=f)
        f.route = SimpleNamespace(body="Moon", parameters={})
        f.selection = {}
        f.id = "fixture"
        f.directory = Path(self.temporary.name)
        f.future = asyncio.get_running_loop().create_future()
        f.approach = asyncio.get_running_loop().create_future()
        f.cancel_event = threading.Event()
        f.preparing = Mock()
        f.started = now
        f.last_progress = now
        f.duration = 10.0
        f.phase = "activating terrain"
        f.fraction = 0.0
        f.uploaded = 0
        f.pending_upload = None
        f.uploads = []
        f.samples = []
        f.prepared = {"tiles": [], "desired": [[0, 0, 0]]}

    async def test_failed_terrain_is_reported_before_waiting_for_visible_tiles(self):
        f = self.flyover
        f.runtime.terrain.failure = "measured tile source failed"
        f.approach.set_result({})
        f.update(time.perf_counter())
        self.assertTrue(f.future.done())
        self.assertIsInstance(f.future.exception(), RuntimeError)
        self.assertIn("measured tile source failed", str(f.future.exception()))
        self.assertIsNone(f.runtime.flyover)
        self.assertEqual(json.loads((f.directory / "result.json").read_text())["status"], "failed")

    async def test_pending_upload_is_awaited_before_consuming_cancelled_approach(self):
        f = self.flyover
        f.pending_upload = asyncio.get_running_loop().create_future()
        f.approach.cancel()
        f.update(time.perf_counter())
        self.assertFalse(f.future.done())
        f.pending_upload.set_result({"resident": True})
        f.update(time.perf_counter())
        self.assertTrue(f.future.cancelled())
        self.assertIsNone(f.pending_upload)
        self.assertEqual(json.loads((f.directory / "result.json").read_text())["status"], "cancelled")

    async def test_failed_upload_cannot_advance_to_camera_motion(self):
        f = self.flyover
        f.pending_upload = asyncio.get_running_loop().create_future()
        f.pending_upload.set_exception(ValueError("retained geometry failed validation"))
        f.approach.set_result({})
        f.update(time.perf_counter())
        self.assertIsInstance(f.future.exception(), ValueError)
        self.assertIsNone(f.runtime.flyover)
        self.assertEqual(json.loads((f.directory / "result.json").read_text())["status"], "failed")

    async def test_cancelled_approach_releases_flyover_and_records_cancellation(self):
        f = self.flyover
        f.approach.cancel()
        f.update(time.perf_counter())
        self.assertTrue(f.future.cancelled())
        self.assertTrue(f.cancel_event.is_set())
        self.assertIsNone(f.runtime.flyover)
        self.assertEqual(json.loads((f.directory / "result.json").read_text())["status"], "cancelled")


class TransitionDurationTests(unittest.TestCase):
    """The camera blend scales with the route it travels; a fixed 2.5 s made every solar-system jump a cut."""

    def runtime_method(self):
        import ast
        import math

        from observatory.camera_route import CameraRoute

        tree = ast.parse((Path(__file__).resolve().parents[2] / "src/observatory/runtime.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Runtime")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "transition_duration")
        namespace = {"__name__": "observatory.runtime", "np": np, "math": math, "knob": __import__("observatory.common", fromlist=["knob"]).knob}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "runtime.py", "exec"), namespace)
        return namespace["transition_duration"], CameraRoute

    def test_route_length_sums_segments_and_same_body_blend_stays_near_base(self):
        duration, CameraRoute = self.runtime_method()
        route = CameraRoute([0.0, 0.0, 30.0], [30.0, 0.0, 0.0], [])
        self.assertAlmostEqual(route.length, np.linalg.norm([30.0, 0.0, -30.0]))
        seconds = duration(SimpleNamespace(), route, 30.0, 30.0)
        self.assertGreaterEqual(seconds, 2.5)
        self.assertLess(seconds, 4.0)

    def test_astronomical_dolly_takes_longer_and_is_capped(self):
        duration, CameraRoute = self.runtime_method()
        au = 1.495978707e11
        near = CameraRoute([0.0, 0.0, 2.0e7], [0.0, 0.0, 3.0e7], [])
        far = CameraRoute([0.0, 0.0, 5 * au], [0.0, 0.0, 2.0e7], [])
        short = duration(SimpleNamespace(), near, 2.0e7, 3.0e7)
        long = duration(SimpleNamespace(), far, 5 * au, 2.0e7)
        self.assertGreater(long, short)
        self.assertLessEqual(long, 10.0)
        with patch.dict(os.environ, {"OBS_CAMERA_TRANSITION_MAX_S": "6.0"}):
            self.assertEqual(duration(SimpleNamespace(), far, 5 * au, 2.0e7), 6.0)

    def test_explicit_request_wins_and_invalid_requests_are_refused(self):
        duration, CameraRoute = self.runtime_method()
        route = CameraRoute([0.0, 0.0, 30.0], [30.0, 0.0, 0.0], [])
        self.assertEqual(duration(SimpleNamespace(), route, 30.0, 30.0, requested=7.25), 7.25)
        for bad in (0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                duration(SimpleNamespace(), route, 30.0, 30.0, requested=bad)
        with patch.dict(os.environ, {"OBS_CAMERA_TRANSITION_MIN_S": "5.0"}):
            with self.assertRaises(ValueError):
                duration(SimpleNamespace(), route, 30.0, 30.0)


class RotationQuaternionTests(unittest.TestCase):
    def test_quaternion_matches_scipy_up_to_sign_for_every_branch(self):
        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng(50)
        samples = [Rotation.random(random_state=int(seed)).as_matrix() for seed in rng.integers(0, 10**6, 200)]
        samples += [np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0]), np.eye(3)]
        for matrix in samples:
            w, x, y, z = rotation_quaternion(matrix)
            expected = Rotation.from_matrix(matrix).as_quat()
            ours = np.array([x, y, z, w])
            self.assertAlmostEqual(float(np.linalg.norm(ours)), 1.0, places=12)
            self.assertLess(min(np.abs(ours - expected).max(), np.abs(ours + expected).max()), 1e-12)


class GuidedGeometryTests(unittest.TestCase):
    def test_telescope_chapters_inspect_registered_sides_and_return_to_context(self):
        from observatory.telescope_views import PRESETS
        from observatory.tour import chapters

        names = ("Sun", "Earth", "Moon", "JWST", "Roman")
        runtime = SimpleNamespace(
            ref=SimpleNamespace(names=names, crafts={"JWST": {}, "Roman": {}}),
            snapshot={"active": [True] * len(names)},
            design_paths=SimpleNamespace(records=[]),
        )
        itinerary = chapters(runtime, "realtime")
        for name in runtime.ref.crafts:
            visits = [chapter for chapter in itinerary if chapter["body"] == name]
            presets = [chapter["preset"] for chapter in visits]
            self.assertTrue(set(PRESETS).issubset(presets))
            self.assertNotIn("limb", presets)
            self.assertEqual(presets[0], "orbit_oblique")
            self.assertEqual(presets[-1], "orbit_top")
            self.assertTrue(all(action not in ("seek", "year", "mode", "reseed") for chapter in visits for action, params in chapter["actions"]))
        self.assertTrue(any(chapter["terrain"] and chapter["body"] == "Earth" for chapter in itinerary))


if __name__ == "__main__":
    unittest.main()


class EaseCurveTests(unittest.TestCase):
    def test_rolling_ease_keeps_speed_at_the_edges_and_smoothstep_rests(self):
        from observatory.frames import ease_curve

        for kind in ("smoothstep", "rolling"):
            self.assertEqual(ease_curve(0.0, kind, 0.6), 0.0)
            self.assertEqual(ease_curve(1.0, kind, 0.6), 1.0)
            values = [ease_curve(t, kind, 0.6) for t in np.linspace(0, 1, 101)]
            self.assertTrue(all(b >= a for a, b in zip(values[:-1], values[1:], strict=True)))
        # the first percent of a rolling blend already moves; smoothstep is flat there
        self.assertGreater(ease_curve(0.01, "rolling", 0.6), 0.003)
        self.assertLess(ease_curve(0.01, "smoothstep", 0.6), 0.0004)
        with self.assertRaises(ValueError):
            ease_curve(0.5, "bounce", 0.6)
        with self.assertRaises(ValueError):
            ease_curve(0.5, "rolling", 1.0)

class InspectorOriginPrecisionTests(unittest.TestCase):
    """Exercise the numeric origin decision without constructing a renderer or simulator."""

    @staticmethod
    def decision():
        import ast

        from observatory.common import knob

        tree = ast.parse((Path(__file__).resolve().parents[2] / "src/observatory/runtime.py").read_text())
        runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        method = next(node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name == "rebase_camera")
        namespace = {"np": np, "time": time, "knob": knob}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "runtime.py", "exec"), namespace)
        return namespace["rebase_camera"]

    @staticmethod
    def context():
        center = np.array([1e11, 2e10, 0.0])
        snapshot = {"states": np.array([np.r_[center + [1e5, 0, 0], np.zeros(3)]]), "active": np.array([True])}
        packet = {"active": True, "body_state": np.r_[center, np.zeros(3)], "body_to_inertial": np.eye(3), "body_bounds_m": [[-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]]}
        return SimpleNamespace(snapshot=snapshot, display_snapshot=snapshot, display_packet=packet, eye=center + [0.0, 0.0, 9.68], display_eye=center + [0.0, 0.0, 9.68], origin=center + [0.0, 0.0, 35700.0], ref=SimpleNamespace(indices={"JWST": 0}, radii=np.ones((1, 3))), focus="VERITAS", transition=None, camera_owned=True, camera_rebased=False, pixels_per_radian=lambda: 1000.0, last_rebase_report=time.perf_counter())

    def test_inspector_display_position_anchors_before_absolute_threshold(self):
        context = self.context()
        authoritative = context.display_packet["body_state"].copy()
        context.encounter = SimpleNamespace(packet={**context.display_packet, "body_state": authoritative + [100000, 0, 0, 0, 0, 0]})
        self.decision()(context)
        np.testing.assert_array_equal(context.origin, authoritative[:3])
        np.testing.assert_array_equal(context.display_packet["body_state"], authoritative)
        self.assertTrue(context.camera_rebased)
        self.assertLess(context.origin_precision_report["anchor_error_px"], context.origin_precision_report["budget_px"])
        self.assertAlmostEqual(context.origin_precision_report["inspector_surface_bound_m"], 6.68)

    def test_inspector_bound_uses_display_attitude_and_tracks_display_translation(self):
        context = self.context()
        center = context.display_packet["body_state"][:3].copy()
        basis = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        context.display_packet["body_to_inertial"] = basis
        context.display_eye = center + basis @ np.array([4.0, 0.0, 0.0])
        self.decision()(context)
        self.assertEqual(context.origin_precision_report["inspector_surface_bound_m"], 3.0)
        context.display_packet["body_state"] = context.display_packet["body_state"] + [0.0, 0.125, 0.0, 0.0, 0.0, 0.0]
        context.display_eye = context.display_eye + [0.0, 0.125, 0.0]
        self.decision()(context)
        np.testing.assert_array_equal(context.origin, context.display_packet["body_state"][:3])

    def test_unsafe_focus_precision_uses_camera_origin_below_absolute_threshold(self):
        context = self.context()
        center = context.display_packet["body_state"][:3]
        context.display_packet["body_bounds_m"] = [[-1000.0, -1.0, -1.0], [1000.0, 1.0, 1.0]]
        context.display_eye = center + [1000.001, 0.0, 0.0]
        context.origin = center.copy()
        self.decision()(context)
        self.assertGreater(context.origin_precision_report["anchor_error_px"], context.origin_precision_report["budget_px"])
        np.testing.assert_array_equal(context.origin, context.display_eye)

    def test_origin_anchor_respects_transition_pending_pick_and_visibility(self):
        for condition in ("transition", "pick", "invisible"):
            with self.subTest(condition=condition):
                context = self.context()
                before = context.origin.copy()
                if condition == "transition":
                    context.transition = {"active": True}
                elif condition == "pick":
                    context.camera_adapter = SimpleNamespace(can_rebase=lambda: False)
                else:
                    context.display_packet["active"] = False
                self.decision()(context)
                np.testing.assert_array_equal(context.origin, before)
                self.assertFalse(context.camera_rebased)
