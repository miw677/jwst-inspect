"""The L2 and Earth + Telescopes framing targets: the L2 geometry, the region bounds and the Director controls they add."""

import json
import unittest
from pathlib import Path

import numpy as np

from observatory.director import Control, control_groups, control_status
from observatory.lagrange import l2_fraction, l2_position, l2_state
from observatory.orbit_framing import fit_distance, point_bound, union_bound
from observatory.presentation import control_help, target_label


class LagrangeGeometry(unittest.TestCase):
    def test_l2_fraction_matches_the_sun_earth_hill_scale(self):
        mu_sun = 1.32712440018e20
        mu_earth = 3.986004418e14
        fraction = l2_fraction(mu_earth, mu_sun)
        # the collinear L2 point lies just past the Hill radius cube-root estimate (mu/3)^(1/3) of about 0.01001
        self.assertAlmostEqual(fraction, 0.01008, places=4)
        self.assertGreater(fraction, (mu_earth / (mu_earth + mu_sun) / 3) ** (1 / 3))

    def test_l2_state_rides_beyond_earth_along_the_sun_earth_line(self):
        states = np.zeros((2, 6))
        states[1, :3] = [1.5e11, 0.0, 0.0]
        states[1, 3:] = [0.0, 3.0e4, 0.0]
        indices = {"Sun": 0, "Earth": 1}
        state = l2_state(states, indices, 0.01)
        np.testing.assert_allclose(state[:3], [1.515e11, 0.0, 0.0])
        np.testing.assert_allclose(state[3:], [0.0, 3.03e4, 0.0])
        np.testing.assert_allclose(l2_position(states, indices, 0.01), state[:3])


class RegionBounds(unittest.TestCase):
    def setUp(self):
        self.states = np.zeros((4, 6))
        self.states[1, :3] = [1.5e11, 0.0, 0.0]
        self.states[2, :3] = [1.5e11 + 1.5e9, 2.0e8, 0.0]
        self.states[3, :3] = [1.5e11 + 1.5e9, -3.0e8, 1.0e8]
        self.indices = {"Sun": 0, "Earth": 1, "JWST": 2, "Roman": 3}
        self.radii = np.array([[6.96e8] * 3, [6.371e6] * 3, [11.0] * 3, [8.0] * 3])
        self.active = np.array([True, True, True, True])

    def test_point_bound_holds_every_body_and_its_retained_path(self):
        origin = self.states[1, :3]
        point = np.array([1.5e9, 0.0, 0.0])
        paths = {"JWST": np.array([[1.5e9 + 8.0e8, 0.0, 0.0]]), "Roman": np.array([[1.5e9, 0.0, -6.0e8]])}
        bound, framed = point_bound(point, ("JWST", "Roman"), self.states, self.indices, self.radii, self.active, origin, lambda name: paths[name])
        self.assertEqual(framed, ["JWST", "Roman"])
        self.assertGreaterEqual(bound, 8.0e8 + 11.0)
        self.assertGreaterEqual(bound, np.linalg.norm(self.states[3, :3] - origin - point) + 8.0)

    def test_point_bound_skips_inactive_bodies_and_refuses_an_empty_region(self):
        active = np.array([True, True, True, False])
        bound, framed = point_bound(np.zeros(3), ("JWST", "Roman"), self.states, self.indices, self.radii, active, self.states[1, :3], lambda name: [])
        self.assertEqual(framed, ["JWST"])
        with self.assertRaises(ValueError):
            point_bound(np.zeros(3), ("Roman",), self.states, self.indices, self.radii, active, self.states[1, :3], lambda name: [])

    def test_point_bound_frames_the_point_itself_when_no_body_is_covered(self):
        # L2 past the telescopes' kernel coverage: the point stays framed at the minimum radius and no body is listed as framed
        active = np.array([True, True, False, False])
        bound, framed = point_bound(np.zeros(3), ("JWST", "Roman"), self.states, self.indices, self.radii, active, self.states[1, :3], lambda name: [], minimum=1.0e9)
        self.assertEqual(framed, [])
        self.assertEqual(bound, 1.0e9)
        # a covered body farther out than the minimum still grows the bound past it
        bound, framed = point_bound(np.zeros(3), ("JWST", "Roman"), self.states, self.indices, self.radii, np.array([True, True, True, False]), self.states[1, :3], lambda name: [], minimum=1.0)
        self.assertEqual(framed, ["JWST"])
        self.assertGreater(bound, 1.0)
        with self.assertRaises(ValueError):
            point_bound(np.zeros(3), ("JWST",), self.states, self.indices, self.radii, active, self.states[1, :3], lambda name: [], minimum=-1.0)

    def test_union_bound_encloses_earth_and_both_telescopes(self):
        center, radius, framed = union_bound(("Earth", "JWST", "Roman"), self.states, self.indices, self.radii, self.active)
        self.assertEqual(framed, ["Earth", "JWST", "Roman"])
        for name in framed:
            index = self.indices[name]
            self.assertLessEqual(np.linalg.norm(self.states[index, :3] - center) + max(self.radii[index]), radius * (1 + 1e-9))
        # the sphere is not wastefully large: it is bounded by the full Earth to telescope span plus the radii
        span = np.linalg.norm(self.states[3, :3] - self.states[1, :3]) + 6.371e6 + 8.0
        self.assertLessEqual(radius, span)

    def test_fit_distance_places_the_sphere_inside_the_narrower_field(self):
        distance = fit_distance(1.0e9, np.radians(40.0), 16 / 9, 1.15)
        self.assertGreater(distance, 1.0e9 / np.sin(np.radians(20.0)))


class FramingControls(unittest.TestCase):
    def setUp(self):
        study = Path(__file__).resolve().parents[2]
        self.configuration = json.loads((study / "config/observatory/observatory.json").read_text())
        self.targets = [body["name"] for body in self.configuration["bodies"]] + ["L2", "EarthTelescopes"]

    def test_focus_section_offers_the_framing_targets_with_their_own_labels_and_help(self):
        groups = control_groups(self.configuration, self.targets, ["Earth", "Moon"])
        focus = [control for control in groups["Focus"] if control.action == "focus"]
        labels = {control.params["target"]: control.display_label for control in focus}
        self.assertEqual(labels["L2"], "L2")
        self.assertEqual(labels["EarthTelescopes"], "Earth + Telescopes")
        helps = {control.params["target"]: control.help for control in focus}
        self.assertIn("halo", helps["L2"])
        self.assertIn("Earth, JWST and Roman together", helps["EarthTelescopes"])
        for target in ("L2", "EarthTelescopes"):
            self.assertGreater(len(helps[target].split()), 8)
        self.assertEqual(target_label("L2"), "Sun-Earth L2")
        self.assertEqual(target_label("EarthTelescopes"), "Earth + Telescopes")

    def test_framing_control_is_refused_while_its_anchor_has_no_state(self):
        control = Control("L2", "focus", {"target": "L2"})
        groups = control_groups(self.configuration, self.targets, ["Earth", "Moon"])
        context = {
            "actions": {item.action for controls in groups.values() for item in controls},
            "ready": True,
            "update_active": True,
            "capture_active": False,
            "recording_active": False,
            "calendar_pending": False,
            "physics_pending": False,
            "focus": "Sun",
            "active": {**dict.fromkeys(self.targets, True), "L2": False},
            "terrain_ready": True,
            "surface_targets": ["Earth", "Moon"],
            "playing": False,
        }
        status = control_status(control, context)
        self.assertIn("L2", status["reason"])
        context["active"]["L2"] = True
        self.assertEqual(control_status(control, context)["reason"], "")

    def test_help_for_the_plain_body_focus_is_unchanged(self):
        self.assertIn("Approach Earth", control_help("focus", {"target": "Earth"}))


if __name__ == "__main__":
    unittest.main()
