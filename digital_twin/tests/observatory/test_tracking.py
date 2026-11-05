"""Target tracking math: a sensor's boresight through a point from its own mount, the centroid law as its special case, the checks a track command passes, and the visible-area rule."""

import math
import os
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from observatory.encounter import pointing
from observatory.tracking import boresight_error, frame, roll_hint, sensor_mounts, sun_elongation_rad, track_attitude, validated_track, visible_areas

SEED = int(os.environ.get("OBS_SEED", "50"))
CASES = int(os.environ.get("OBS_TEST_TRACK_CASES", "400"))


def engineering():
    """A vehicle with a centred camera and a toed-in, offset one, in the payload layout the adapters write."""
    toe = Rotation.from_euler("xz", [0.4, -0.75], degrees=True).apply([0.0, 1.0, 0.0])
    return {
        "camera": {"focal_length_m": 0.016, "pixel_pitch_m": 3.45e-6, "resolution_pixels": [2464, 2056], "mounts": []},
        "payload_v3": {
            "cameras": [
                {"name": "Centre", "position_body_m": [0.0, 0.0, 0.0], "optical_axis_body": [0, 1, 0], "up_body": [0, 0, 1], "focal_length_m": 0.016, "pixel_pitch_m": 3.45e-6, "resolution_pixels": [2464, 2056]},
                {"name": "Zoom", "position_body_m": [-0.3, 0.312, -0.15], "optical_axis_body": toe.tolist(), "up_body": [0, -toe[2], toe[1]], "focal_length_m": 0.0728, "pixel_pitch_m": 1.2e-5, "resolution_pixels": [640, 512], "band": "lwir"},
            ]
        },
    }


class TrackAttitudeTests(unittest.TestCase):
    def setUp(self):
        self.mounts = sensor_mounts(engineering())
        self.rng = np.random.default_rng(SEED)

    def test_the_mounts_carry_their_angular_pixel_and_field(self):
        zoom = self.mounts["Zoom"]
        self.assertAlmostEqual(zoom["ifov_rad"], 1.2e-5 / 0.0728)
        self.assertAlmostEqual(math.degrees(2 * zoom["half_fov_rad"][0]), 2 * math.degrees(math.atan(640 * 1.2e-5 / (2 * 0.0728))))
        self.assertEqual(zoom["band"], "lwir")
        self.assertEqual(self.mounts["Centre"]["band"], "visible")

    def test_the_boresight_passes_through_the_point_from_its_own_mount(self):
        for _ in range(CASES):
            relative = self.rng.normal(size=3) * 40.0
            point = self.rng.normal(size=3) * 8.0
            com = self.rng.normal(size=3) * 0.05
            up = self.rng.normal(size=3)
            for name in ("Centre", "Zoom"):
                rotation = track_attitude(relative, com, self.mounts[name], point, up, 8)
                np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(rotation), 1.0, places=12)
                error = boresight_error(rotation, relative, com, self.mounts[name], point)
                self.assertLess(error["error_rad"], 1e-9, name)
                self.assertTrue(error["in_field"])

    def test_a_centred_sensor_at_the_centre_of_mass_reduces_to_the_centroid_law(self):
        for _ in range(50):
            relative = self.rng.normal(size=3) * 30.0
            up = self.rng.normal(size=3)
            rotation = track_attitude(relative, np.zeros(3), self.mounts["Centre"], np.zeros(3), up, 3)
            np.testing.assert_allclose(rotation, pointing(-relative, up), atol=1e-12)

    def test_the_sun_elongation_is_measured_along_the_sensor_boresight(self):
        rotation = frame([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        self.assertAlmostEqual(sun_elongation_rad(rotation, self.mounts["Centre"], [0.0, 1.0, 0.0]), 0.0, places=12)
        self.assertAlmostEqual(sun_elongation_rad(rotation, self.mounts["Centre"], [1.0, 0.0, 0.0]), math.pi / 2, places=12)


class TrackCommandTests(unittest.TestCase):
    def setUp(self):
        self.mounts = sensor_mounts(engineering())
        self.box = np.array([[-10.0, -5.0, -3.0], [10.0, 5.0, 9.0]])

    def test_a_track_names_a_mounted_sensor_and_a_point_on_the_target(self):
        track = validated_track({"mode": "manual", "sensor": "Zoom", "point_body_m": [1.0, 2.0, 3.0], "area": "secondary_mirror"}, self.mounts, self.box)
        self.assertEqual(track, {"mode": "manual", "sensor": "Zoom", "point_body_m": [1.0, 2.0, 3.0], "area": "secondary_mirror"})
        self.assertIsNone(validated_track({"mode": "off"}, self.mounts, self.box))
        with self.assertRaisesRegex(ValueError, "is not mounted"):
            validated_track({"mode": "auto", "sensor": "Missing", "point_body_m": [0.0, 0.0, 0.0]}, self.mounts, self.box)
        with self.assertRaisesRegex(ValueError, "outside the target bounds"):
            validated_track({"mode": "auto", "sensor": "Zoom", "point_body_m": [0.0, 0.0, 12.0]}, self.mounts, self.box)
        with self.assertRaisesRegex(ValueError, "finite point"):
            validated_track({"mode": "auto", "sensor": "Zoom", "point_body_m": [0.0, float("nan"), 0.0]}, self.mounts, self.box)
        with self.assertRaisesRegex(ValueError, "track mode"):
            validated_track({"mode": "sweep", "sensor": "Zoom", "point_body_m": [0.0, 0.0, 0.0]}, self.mounts, self.box)

    def test_a_line_of_sight_through_the_roll_reference_keeps_the_roll_continuous(self):
        mount, up = self.mounts["Zoom"], np.array([0.0, 0.0, 1.0])
        relative, com = np.array([0.0, 0.0, -40.0]), np.zeros(3)
        step = math.radians(float(os.environ.get("OBS_TEST_ROLL_SWEEP_STEP_DEG", "0.02")))
        singular, blend = math.radians(5.0), math.radians(10.0)
        # the point slides past the axis the reference names, as Roman's support truss does from the survey ring
        offsets = np.arange(-math.radians(3.0), math.radians(3.0), step)
        points = [relative + 40.0 * np.array([math.sin(a), 0.3 * math.sin(a), math.cos(a)]) for a in offsets]
        fixed = [track_attitude(relative, com, mount, p, up, 6) for p in points]
        blended, previous = [], fixed[0]
        for p in points:
            hint = roll_hint(p - relative, up, previous @ mount["up_body"], singular, blend)
            previous = track_attitude(relative, com, mount, p, hint, 6)
            blended.append(previous)
        turns = lambda rotations: [float(np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec())) for a, b in zip(rotations, rotations[1:], strict=False)]
        # with the reference alone the roll flips through the singularity; carried by the present roll every step turns about as far as the line of sight does
        self.assertGreater(max(turns(fixed)), math.radians(30.0))
        self.assertLess(max(turns(blended)), 3.0 * step)
        for rotation, p in zip(blended, points, strict=False):
            self.assertLess(boresight_error(rotation, relative, com, mount, p)["error_rad"], 1e-9)

    def test_only_areas_on_the_inspector_side_are_visible(self):
        areas = [{"area": "front", "point_body_m": [0.0, 4.0, 0.0]}, {"area": "back", "point_body_m": [0.0, -4.0, 0.0]}, {"area": "side", "point_body_m": [4.0, 0.0, 0.0]}]
        seen = [row["area"] for row in visible_areas(areas, np.array([0.0, 30.0, 0.0]), np.zeros(3))]
        self.assertEqual(seen, ["front"])


if __name__ == "__main__":
    unittest.main()
