"""The Earth return pieces of the leg solver: burn anchoring inside a leg, the declared capture orbit, and the osculating perigee that locates a fast pass between coarse samples."""

import unittest
from types import SimpleNamespace

import numpy as np

from observatory.mission_legs import STANDARD_GRAVITY_M_S2, capture_orbit, capture_station, check_schedule, finite_burns, osculating_perigee

MU_EARTH = 3.986004418e14
EQUATORIAL_M = 6378137.0


class Reference:
    indices = {"Earth": 0, "Sun": 1}
    mu = np.array([MU_EARTH, 1.32712440018e20])
    radii = np.array([[EQUATORIAL_M, EQUATORIAL_M, 6356752.3], [6.957e8] * 3])


def two_body_state(mu, a, e, nu, direction, normal):
    """Position and velocity on a Kepler orbit at true anomaly nu, perigee along direction, angular momentum along normal."""
    tangent = np.cross(normal, direction)
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nu))
    position = r * (np.cos(nu) * direction + np.sin(nu) * tangent)
    velocity = np.sqrt(mu / p) * (-np.sin(nu) * direction + (e + np.cos(nu)) * tangent)
    return np.r_[position, velocity]


class ReturnPieces(unittest.TestCase):
    def test_burns_anchor_to_their_epochs_and_a_clipped_window_is_refused(self):
        engine = {"thrust_n": 1.0, "specific_impulse_s": 227.5}
        burns = [{"name": "departure", "epoch_et": 1000.0, "anchor": "start"}, {"name": "capture", "epoch_et": 50000.0, "anchor": "end"}, {"name": "mid", "epoch_et": 25000.0}]
        schedule = finite_burns(burns, np.array([[50.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 10.0]]), 60.0, engine)
        by_name = {burn["name"]: burn for burn in schedule}
        self.assertEqual(by_name["departure"]["start_et"], 1000.0)
        self.assertAlmostEqual(by_name["capture"]["start_et"] + by_name["capture"]["duration_s"], 50000.0, places=9)
        self.assertAlmostEqual(by_name["mid"]["start_et"] + by_name["mid"]["duration_s"] / 2, 25000.0, places=9)
        # the rocket equation fixes each duration from the mass it starts with
        exhaust = engine["specific_impulse_s"] * STANDARD_GRAVITY_M_S2
        expected = (60.0 - 60.0 * np.exp(-50.0 / exhaust)) / (engine["thrust_n"] / exhaust)
        self.assertAlmostEqual(by_name["departure"]["duration_s"], expected, places=6)
        check_schedule(schedule, 0.0, 50000.0)
        with self.assertRaises(ValueError):
            check_schedule(schedule, 1500.0, 50000.0)
        with self.assertRaises(ValueError):
            check_schedule(schedule, 0.0, 49000.0)

    def test_capture_orbit_and_station_follow_the_declared_altitudes(self):
        reference = Reference()
        arrival = {"perigee_altitude_m": 1.0e6, "apogee_altitude_m": 4.0e8, "perigee_direction": [1.0, 0.0, 0.0], "orbit_normal": [0.0, 0.0, 1.0]}
        orbit = capture_orbit(reference, arrival)
        self.assertAlmostEqual(orbit["perigee_radius_m"], EQUATORIAL_M + 1.0e6)
        self.assertAlmostEqual(orbit["apogee_radius_m"], EQUATORIAL_M + 4.0e8)
        vis_viva = np.sqrt(MU_EARTH * (2.0 / orbit["perigee_radius_m"] - 1.0 / orbit["semi_major_axis_m"]))
        self.assertAlmostEqual(orbit["perigee_speed_m_s"], vis_viva, places=9)
        earth = np.array([1.0e11, 2.0e11, 0.0, 10.0, 20.0, 0.0])
        dynamics = SimpleNamespace(reference=reference, body_state=lambda name, et: earth.copy())
        station = capture_station(dynamics, arrival, 0.0)
        np.testing.assert_allclose(station[:3] - earth[:3], [orbit["perigee_radius_m"], 0.0, 0.0])
        np.testing.assert_allclose(station[3:] - earth[3:], [0.0, orbit["perigee_speed_m_s"], 0.0])
        with self.assertRaises(ValueError):
            capture_orbit(reference, {**arrival, "apogee_altitude_m": 5.0e5})

    def test_osculating_perigee_recovers_an_analytic_ellipse_from_any_sample(self):
        direction = np.array([0.6, 0.8, 0.0])
        normal = np.array([0.0, 0.0, 1.0])
        a, e = 2.0e8, 0.96
        period = 2 * np.pi * np.sqrt(a**3 / MU_EARTH)
        perigee_radius = a * (1 - e)
        for nu in (np.radians(350.0), np.radians(10.0), np.radians(181.0)):
            state = two_body_state(MU_EARTH, a, e, nu, direction, normal)
            perigee = osculating_perigee(MU_EARTH, state)
            self.assertAlmostEqual(perigee["radius_m"] / perigee_radius, 1.0, places=9)
            np.testing.assert_allclose(perigee["direction"], direction, atol=1e-9)
            np.testing.assert_allclose(perigee["normal"], normal, atol=1e-9)
            self.assertAlmostEqual(perigee["speed_m_s"], np.sqrt(MU_EARTH * (1 + e) / (a * (1 - e))), places=6)
            # the signed time to perigee: an inbound sample is ahead of it, an outbound one behind it
            eccentric = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
            expected = -(eccentric - e * np.sin(eccentric)) / (2 * np.pi) * period
            self.assertAlmostEqual(perigee["time_to_perigee_s"], expected, places=6)
        inbound = osculating_perigee(MU_EARTH, two_body_state(MU_EARTH, a, e, np.radians(355.0), direction, normal))
        outbound = osculating_perigee(MU_EARTH, two_body_state(MU_EARTH, a, e, np.radians(5.0), direction, normal))
        self.assertGreater(inbound["time_to_perigee_s"], 0.0)
        self.assertLess(outbound["time_to_perigee_s"], 0.0)

    def test_osculating_perigee_handles_a_hyperbolic_pass(self):
        direction = np.array([1.0, 0.0, 0.0])
        normal = np.array([0.0, 0.0, 1.0])
        a, e = 5.0e7, 1.2
        p = a * (e**2 - 1)
        nu = np.radians(-30.0)
        r = p / (1 + e * np.cos(nu))
        tangent = np.cross(normal, direction)
        position = r * (np.cos(nu) * direction + np.sin(nu) * tangent)
        velocity = np.sqrt(MU_EARTH / p) * (-np.sin(nu) * direction + (e + np.cos(nu)) * tangent)
        perigee = osculating_perigee(MU_EARTH, np.r_[position, velocity])
        self.assertAlmostEqual(perigee["radius_m"] / (p / (1 + e)), 1.0, places=9)
        self.assertGreater(perigee["time_to_perigee_s"], 0.0)
        self.assertAlmostEqual(perigee["eccentricity"], e, places=9)


if __name__ == "__main__":
    unittest.main()
