"""Reproduce installed native zoom defects and verify distance and unit invariance."""

import ast
import math
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Gf

from observatory.camera_guard import constrain_segment, surface_zoom_displacement
from observatory.frames import current_camera_pivot, logarithmic_zoom_translation, perspective_ndc_scale


def projection(near=1e-5, far=1e11):
    value = Gf.Frustum()
    value.SetPerspective(60.0, 16 / 9, near, far)
    return value.ComputeProjectionMatrix()


def installed_function(source, name):
    matches = [node for node in ast.walk(ast.parse(source.read_text())) if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise AssertionError(f"installed API changed: {source}:{name}")
    node = matches[0]
    node.decorator_list = []
    namespace = {"Gf": Gf, "math": math}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


class InstalledZoomRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("OBS_CAMERA_TEST_INSTALLED_SOURCE")
        if not path:
            raise unittest.SkipTest("set OBS_CAMERA_TEST_INSTALLED_SOURCE to the pinned native camera source directory")
        cls.source = Path(path)

    def test_native_depth_roundtrip_loses_astronomical_scale(self):
        calculate = installed_function(self.source / "model.py", "_calculate_pixel_to_world")
        p = projection()
        coi = Gf.Vec3d(0, 0, -1e12)
        lo, hi = calculate(None, coi, p, p.GetInverse())
        native = np.array(lo) - np.array(hi)
        fixed = perspective_ndc_scale(coi, p)
        self.assertGreater(np.linalg.norm(native[:2] - fixed[:2]) / np.linalg.norm(fixed[:2]), 0.1)
        np.testing.assert_allclose(fixed[:2], [-2e12 / p[0][0], -2e12 / p[1][1]], rtol=1e-15)

    def test_native_wheel_formula_crosses_pivot_and_changes_with_stage_units(self):
        source = ast.parse((self.source / "gestures.py").read_text())
        enclosing = next(node for node in ast.walk(source) if isinstance(node, ast.ClassDef) and node.name == "_ZoomGestureBase")
        node = next(node for node in enclosing.body if isinstance(node, ast.FunctionDef) and node.name == "on_mouse_move")
        namespace = {"Gf": Gf}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(self.source / "gestures.py"), "exec"), namespace)
        update = installed_function(self.source / "gestures.py", "__update")
        fractions = []
        for units in (1.0, 1000.0):
            distance = 1e15 / units
            coi = Gf.Vec3d(0, 0, -distance)
            amounts = []
            gesture = SimpleNamespace(
                disable_zoom=False,
                world_speed=Gf.Vec3d(*perspective_ndc_scale(coi, projection())),
                zoom_speed=[math.sqrt(2)],
                move_speed=[1, 1, 1],
                center_of_interest=coi,
                scroll_speed=[0.025, 0.025, 0.025],
                model=SimpleNamespace(get_as_floats=lambda name: list(coi)),
            )
            for key, value in {"__orth_zoom": False, "__direction": None, "__item": "move", "__zoom": (0, 0), "__center_of_interest": None}.items():
                setattr(gesture, key, value)
            gesture._accumulate_values = lambda item, *values: amounts.append(values)
            gesture.on_mouse_move = lambda movement: namespace["on_mouse_move"](gesture, movement)
            update(gesture, [0, 1])
            fractions.append(np.linalg.norm(amounts[-1]) / distance)
        self.assertTrue(all(value > 1 for value in fractions))
        self.assertNotAlmostEqual(*fractions)


class StableZoomTests(unittest.TestCase):
    def zoom(self, pivot, movement):
        return logarithmic_zoom_translation(pivot, movement, projection(), [1, 1, 1], math.sqrt(2), 1.0)

    def test_gain_is_independent_of_distance_and_stage_units(self):
        fractions = []
        for metres in (1e-2, 45.0, 7e8, 1.5e11, 4.5e12, 1e24):
            for units in (1.0, 1000.0):
                pivot = np.array([0.0, 0.0, -metres / units])
                moved = self.zoom(pivot, [0, 0.025])
                fractions.append(np.linalg.norm(moved) / np.linalg.norm(pivot))
                self.assertGreater(np.dot(moved, pivot), 0.0)
                self.assertLess(np.linalg.norm(moved), np.linalg.norm(pivot))
        np.testing.assert_allclose(fractions, fractions[0], rtol=2e-15)

    def test_inward_and_outward_steps_are_reciprocal(self):
        pivot = np.array([10.0, 5.0, -100.0])
        motion = np.array([0.0, 0.1])
        remaining = pivot - self.zoom(pivot, motion)
        restored = remaining - self.zoom(remaining, -motion)
        np.testing.assert_allclose(restored, pivot, rtol=1e-15)

    def test_event_batching_matches_individual_steps(self):
        initial = np.array([0.0, 0.0, -100.0])
        current = initial.copy()
        for _ in range(8):
            current -= self.zoom(current, [0, 0.025])
        np.testing.assert_allclose(current, initial - self.zoom(initial, [0, 0.2]), rtol=1e-15)

    def test_current_pivot_and_zoom_survive_origin_rebases(self):
        initial = np.eye(4)
        initial[3, :3] = [1000, 2000, 3000]
        current = initial.copy()
        current[3, :3] += [4, 5, 6]
        pivot = current_camera_pivot([2, 3, -40], initial, current)
        for shift in ([0.0, 0.0, 0.0], [1000, 2000, 3000], [1e8, -2e8, 3e8]):
            start = initial.copy()
            end = current.copy()
            start[3, :3] -= shift
            end[3, :3] -= shift
            actual = current_camera_pivot([2, 3, -40], start, end)
            np.testing.assert_array_equal(actual, pivot)
            np.testing.assert_array_equal(self.zoom(actual, [0, 0.025]), self.zoom(pivot, [0, 0.025]))

    def test_pinhole_span_does_not_depend_on_clipping_or_lens_shift(self):
        coi = np.array([15.0, -5.0, -1e12])
        expected = perspective_ndc_scale(coi, projection())
        for near, far in ((1e-8, 1e30), (10.0, 1e14), (1e5, 1e11)):
            p = np.asarray(projection(near, far))
            p[2, :2] = [0.2, -0.3]
            np.testing.assert_array_equal(perspective_ndc_scale(coi, p), expected)

    def test_orthographic_is_explicitly_delegated_and_invalid_input_rejected(self):
        self.assertIsNone(perspective_ndc_scale([0, 0, -10], np.eye(4)))
        with self.assertRaises(ValueError):
            self.zoom([0, 0, 0], [0, 0.025])
        with self.assertRaises(ValueError):
            self.zoom([0, 0, -10], [0, np.nan])
        with self.assertRaises(ValueError):
            perspective_ndc_scale([0, 0, np.nan], projection())

    def test_surface_zoom_repeated_inward_input_never_overshoots_or_fights_guard(self):
        radius = 7e8
        body = {"name": "analytic sphere", "center": np.zeros(3), "basis": np.eye(3), "radii": np.full(3, radius)}
        eye = np.array([0.0, 0.0, radius * 1.01])
        for _ in range(80):
            pivot = -eye
            delta, limits = surface_zoom_displacement(eye, pivot, pivot * 0.25, [body])
            next_eye = eye + delta
            _, report = constrain_segment(eye, next_eye, body["radii"])
            self.assertIsNone(report)
            self.assertTrue(limits)
            self.assertLessEqual(np.linalg.norm(next_eye), np.linalg.norm(eye))
            eye = next_eye
        self.assertGreaterEqual(np.linalg.norm(eye) - radius, 1.0)
        outward, _ = surface_zoom_displacement(eye, -eye, eye * 0.5, [body])
        self.assertGreater(np.dot(outward, eye), 0.0)

    def test_surface_zoom_allows_retreat_from_an_existing_clamped_pose(self):
        radius = 7e8
        body = {"name": "analytic sphere", "center": np.zeros(3), "basis": np.eye(3), "radii": np.full(3, radius)}
        eye = np.array([0.0, 0.0, radius + 1.0001])
        pivot = -eye
        inward, _ = surface_zoom_displacement(eye, pivot, pivot * 0.25, [body])
        np.testing.assert_array_equal(inward, np.zeros(3))
        outward, _ = surface_zoom_displacement(eye, pivot, -pivot * 0.5, [body])
        self.assertGreater(np.linalg.norm(outward), 0.0)
        _, report = constrain_segment(eye, eye + outward, body["radii"])
        self.assertIsNone(report)

    def test_surface_zoom_preserves_open_space_and_source_state(self):
        eye = np.array([0.0, 0.0, 20.0])
        pivot = np.array([100.0, 0.0, 0.0])
        requested = pivot * 0.2
        body = {"name": "analytic sphere", "center": np.zeros(3), "basis": np.eye(3), "radii": np.ones(3)}
        result, limits = surface_zoom_displacement(eye, pivot, requested, [body])
        np.testing.assert_array_equal(result, requested)
        self.assertFalse(limits)
        np.testing.assert_array_equal(eye, [0.0, 0.0, 20.0])
        np.testing.assert_array_equal(body["radii"], np.ones(3))


if __name__ == "__main__":
    unittest.main()
