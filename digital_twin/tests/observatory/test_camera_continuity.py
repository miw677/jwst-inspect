"""Check analytic camera continuity without a renderer or runtime replacement."""

import unittest

import numpy as np

from observatory.camera_continuity import CameraOrientation, inverse_follow_pose, transported_rotation
from observatory.camera_route import CameraRoute
from observatory.frames import ease_curve, look_rotation


def rotation_angle(first, last):
    return float(np.arccos(np.clip((np.trace(first.T @ last) - 1) / 2, -1.0, 1.0)))


class RouteContinuityTests(unittest.TestCase):
    def setUp(self):
        self.route = CameraRoute([-100.0, 0.0, 0.0], [100.0, 0.0, 0.0], [{"name": "clearance sphere", "center": [0.0, 0.0, 0.0], "radius": 10.0}])

    def test_tangent_joins_keep_nonzero_matching_velocity(self):
        route = self.route
        self.assertGreater(len(route.segments), 1)
        for knot in route.knots[1:-1]:
            delta = 1e-8
            before = (route.position(knot) - route.position(knot - delta)) / delta
            after = (route.position(knot + delta) - route.position(knot)) / delta
            self.assertGreater(np.linalg.norm(before), 1.0)
            np.testing.assert_allclose(before, after, rtol=2e-4, atol=2e-4)

    def test_timing_is_monotone_and_retains_exact_clearance_geometry(self):
        route = self.route
        for index in range(len(route.segments)):
            values = np.array([route.fraction(index, t) for t in np.linspace(*route.knots[index : index + 2], 1001)])
            self.assertGreaterEqual(float(np.diff(values).min()), -np.finfo(float).eps)
            self.assertAlmostEqual(values[0], 0.0)
            self.assertAlmostEqual(values[-1], 1.0)
        self.assertGreater(route.minimum_distance(np.zeros(3)), 10.0)
        np.testing.assert_array_equal(route.position(0), route.start)
        np.testing.assert_array_equal(route.position(1), route.end)

    def test_single_line_has_only_the_requested_endpoint_easing(self):
        route = CameraRoute([0, 0, 10], [10, 0, 10], [])
        for progress in np.linspace(0, 1, 101):
            ease = ease_curve(progress, "smoothstep", 0.6)
            np.testing.assert_allclose(route.position(ease), [10 * ease, 0, 10], atol=1e-13)

    def test_stationary_route_and_zero_length_detour_segments_are_finite(self):
        route = CameraRoute([20, 0, 0], [20, 0, 0], [])
        for progress in np.linspace(0, 1, 101):
            np.testing.assert_array_equal(route.position(progress), [20, 0, 0])


class OrientationContinuityTests(unittest.TestCase):
    def route_orientation(self):
        route = CameraRoute([0.0, -20.0, 10.0], [0.0, 20.0, 10.0], [{"name": "clearance sphere", "center": [0.0, 0.0, 0.0], "radius": 10.0}])
        initial = look_rotation(route.start, np.zeros(3), [0, 0, 1])
        angle = np.pi / 3
        roll = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        initial = initial @ roll
        return route, initial, CameraOrientation(route, np.zeros(3), np.zeros(3), initial, [0, 0, 1])

    def test_roll_and_preset_orientation_are_exact_at_endpoints(self):
        route, initial, orientation = self.route_orientation()
        np.testing.assert_allclose(orientation.position(route.start, np.zeros(3), 0), initial, atol=1e-13)
        np.testing.assert_allclose(orientation.position(route.end, np.zeros(3), 1), look_rotation(route.end, np.zeros(3), [0, 0, 1]), atol=1e-13)

    def test_transport_crosses_world_up_pole_without_flipping(self):
        route, initial, orientation = self.route_orientation()
        previous = initial
        for progress in np.linspace(0, 1, 1001):
            eye = route.position(progress)
            rotation = orientation.position(eye, np.zeros(3), progress)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-13)
            np.testing.assert_allclose(rotation[:, 2], eye / np.linalg.norm(eye), atol=1e-13)
            self.assertLess(rotation_angle(previous, rotation), 0.05)
            previous = rotation

    def test_interruption_preserves_the_current_roll(self):
        route, _, orientation = self.route_orientation()
        eye = route.position(0.4)
        current = orientation.position(eye, np.zeros(3), 0.4)
        successor = CameraRoute(eye, [0.0, -40.0, 30.0], [])
        next_orientation = CameraOrientation(successor, np.zeros(3), np.zeros(3), current, [0, 0, 1])
        np.testing.assert_allclose(next_orientation.position(eye, np.zeros(3), 0), current, atol=1e-13)

    def test_reference_frame_transport_preserves_the_pose(self):
        route, _, orientation = self.route_orientation()
        progress = 0.4
        eye = route.position(progress)
        previous = orientation.position(eye, np.zeros(3), progress)
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        orientation.transport(rotation)
        np.testing.assert_allclose(orientation.position(rotation @ eye, np.zeros(3), progress), rotation @ previous, atol=1e-13)

    def test_look_basis_does_not_switch_axes_at_the_previous_threshold(self):
        rotations = [look_rotation(np.zeros(3), [np.sin(angle), 0, np.cos(angle)], [0, 0, 1]) for angle in np.linspace(0.1, 0.2, 101)]
        self.assertLess(max(rotation_angle(a, b) for a, b in zip(rotations[:-1], rotations[1:], strict=True)), 0.00101)

    def test_exact_pole_and_antipodal_transport_have_valid_defined_roll(self):
        initial = np.eye(3)
        np.testing.assert_array_equal(look_rotation([0, 0, 0], [0, 0, -1], [0, 0, 1], previous_rotation=initial), initial)
        result = transported_rotation(initial, [0, 0, 1])
        np.testing.assert_array_equal(result[:, 1], initial[:, 1])
        np.testing.assert_allclose(result.T @ result, np.eye(3), atol=1e-13)
        self.assertAlmostEqual(np.linalg.det(result), 1.0)


class FollowFrameContinuityTests(unittest.TestCase):
    def test_new_follow_anchor_preserves_eye_target_and_roll_at_astronomical_origin(self):
        source = np.array([1e11, -2e11, 3e10])
        display = source + np.array([-90000.0, 60000.0, -1200.0])
        angle = np.pi / 4
        follow = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
        eye = display + np.array([200.0, -100.0, 80.0])
        target = display + np.array([0.0, 0.0, 15.0])
        rotation = look_rotation(eye, target, [0.3, 0.0, 1.0])
        start_eye, start_target, start_rotation = inverse_follow_pose(eye, target, rotation, source, display, follow)
        np.testing.assert_allclose(display + follow @ (start_eye - source), eye, rtol=0, atol=np.spacing(abs(source)).max())
        np.testing.assert_allclose(display + follow @ (start_target - source), target, rtol=0, atol=np.spacing(abs(source)).max())
        np.testing.assert_allclose(follow @ start_rotation, rotation, atol=1e-14)
        self.assertGreater(np.linalg.norm(display + follow @ (eye - source) - eye), 1000.0)

    def test_interrupted_route_starts_at_same_displayed_pose_under_new_attitude(self):
        route = CameraRoute([0.0, -20.0, 10.0], [0.0, 20.0, 10.0], [])
        initial = look_rotation(route.start, np.zeros(3), [1.0, 0.0, 1.0])
        orientation = CameraOrientation(route, np.zeros(3), np.zeros(3), initial, [0, 0, 1])
        eye = route.position(0.37)
        current = orientation.position(eye, np.zeros(3), 0.37)
        new_follow = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        source, displayed = np.array([20.0, -30.0, 50.0]), np.array([-70.0, 80.0, 10.0])
        start_eye, start_target, start_rotation = inverse_follow_pose(eye, np.zeros(3), current, source, displayed, new_follow)
        successor = CameraRoute(start_eye, start_eye + [100.0, 20.0, 30.0], [])
        successor_orientation = CameraOrientation(successor, start_target, start_target + [30.0, 0.0, 0.0], start_rotation, [0, 0, 1])
        np.testing.assert_allclose(displayed + new_follow @ (successor.position(0) - source), eye, atol=1e-13)
        np.testing.assert_allclose(new_follow @ successor_orientation.position(start_eye, start_target, 0), current, atol=1e-13)

    def test_identity_follow_frame_retains_pose_without_numerical_recentering(self):
        eye, target, rotation = np.array([1.0, 2.0, 3.0]), np.zeros(3), np.eye(3)
        actual = inverse_follow_pose(eye, target, rotation, np.zeros(3), np.zeros(3), np.eye(3))
        for got, wanted in zip(actual, (eye, target, rotation), strict=True):
            np.testing.assert_array_equal(got, wanted)


if __name__ == "__main__":
    unittest.main()
