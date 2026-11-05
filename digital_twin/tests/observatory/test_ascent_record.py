"""The recorded ascent reconstruction: published events reproduced, track geometry, injection extension and the coast to separation."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

from observatory.ascent_record import coast, extend_injection, ground_track, interpolants, launch_sources, osculating

STUDY = Path(__file__).resolve().parents[2]
ATTEMPT = Path(os.environ["OBS_ATTEMPT"]) if os.environ.get("OBS_ATTEMPT") else None
if ATTEMPT is None:
    # the source-backed tests read retained inputs of one attempt; the component suite runner exports its root, a bare run skips them
    raise unittest.SkipTest("OBS_ATTEMPT names the attempt root whose retained inputs these tests read")
EARTH_RADIUS_M = 6378136.6
EARTH_MU = 3.986004418e14
ROTATION_RAD_S = 7.292115e-5


class AscentRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launch = launch_sources()
        cls.events = cls.launch["profile"]["events"]
        cls.site = cls.launch["site"]

    def test_configured_profile_is_the_published_table(self):
        self.assertEqual(len(self.events), 10)
        self.assertEqual(self.events[0]["event"], "Liftoff")
        self.assertEqual(self.events[-1]["event"], "Second stage engine cutoff 2 (SECO-2)")
        times = [row["time_s"] for row in self.events]
        self.assertEqual(times, sorted(times))
        self.assertEqual(self.launch["profile"]["source"]["sha256"], "d16ac318098ebcc7ffd36ce7961ee7731697efa00dd820a735593631d35c51a2")

    def test_interpolants_pass_through_every_event(self):
        altitude, speed = interpolants(self.events)
        for row in self.events:
            self.assertAlmostEqual(float(altitude(row["time_s"])), row["altitude_km"] * 1e3, places=6)
            self.assertAlmostEqual(float(speed(row["time_s"])), row["velocity_km_s"] * 1e3, places=6)
        with self.assertRaises(ValueError):
            interpolants([{"time_s": 1, "altitude_km": 0, "velocity_km_s": 0}, {"time_s": 1, "altitude_km": 1, "velocity_km_s": 1}])

    def test_eastward_track_starts_at_the_pad_and_moves_east_at_the_published_altitude(self):
        track = ground_track(self.events, self.site, 90.0, EARTH_RADIUS_M, ROTATION_RAD_S, 1.0)
        self.assertEqual(len(track["time_s"]), 1664)
        self.assertAlmostEqual(np.degrees(track["latitude_rad"][0]), self.site["latitude_deg"])
        self.assertAlmostEqual(np.degrees(track["longitude_rad"][0]), self.site["longitude_deg"])
        self.assertGreater(track["longitude_rad"][-1], track["longitude_rad"][0])
        self.assertAlmostEqual(track["altitude_m"][-1], self.events[-1]["altitude_km"] * 1e3, places=3)
        radii = np.linalg.norm(track["fixed_m"], axis=1)
        np.testing.assert_allclose(radii, EARTH_RADIUS_M + track["altitude_m"], rtol=1e-12)
        # the pad's own rotation speed is the published liftoff speed, so the first second of ground motion is near zero
        self.assertLess(abs(track["longitude_rad"][1] - track["longitude_rad"][0]) * EARTH_RADIUS_M, 50.0)

    def test_extension_reaches_the_target_apoapsis_and_costs_propellant(self):
        radius = EARTH_RADIUS_M + 223e3
        gto_speed = 10220.0
        state = np.array([radius, 0.0, 0.0, 0.0, gto_speed, 0.0])
        stage = self.launch["stage"]
        result = extend_injection(state, EARTH_MU, EARTH_RADIUS_M, self.launch["injection"], stage, 2850.0 + 57.3, 0.5, 600.0)
        target = EARTH_RADIUS_M + self.launch["injection"]["target_apogee_altitude_km"] * 1e3
        self.assertGreaterEqual(result["osculating"]["apoapsis_radius_m"], target)
        self.assertLess(result["osculating"]["apoapsis_radius_m"], target * 1.001)
        self.assertGreater(result["delta_v_m_s"], 500.0)
        self.assertLess(result["delta_v_m_s"], 1000.0)
        self.assertAlmostEqual(
            result["propellant_kg"], (2850.0 + 57.3) * (1 - np.exp(-result["delta_v_m_s"] / (stage["specific_impulse_s"] * 9.80665))), places=6
        )
        self.assertGreater(result["burn_s"], 10.0)
        with self.assertRaises(RuntimeError):
            extend_injection(state, EARTH_MU, EARTH_RADIUS_M, self.launch["injection"], stage, 2850.0 + 57.3, 0.5, 1.0)

    def test_coast_conserves_energy_and_returns_the_requested_span(self):
        state = np.array([EARTH_RADIUS_M + 223e3, 0.0, 0.0, 0.0, 10900.0, 0.0])
        times, states = coast(state, EARTH_MU, 169.0, 1.0)
        self.assertEqual(times[-1], 169.0)
        before = osculating(state, EARTH_MU)["energy_j_kg"]
        after = osculating(states[-1], EARTH_MU)["energy_j_kg"]
        self.assertAlmostEqual(before, after, delta=abs(before) * 1e-9)
        equator = np.eye(3)
        self.assertIn("inclination_equatorial_deg", osculating(state, EARTH_MU, equator))

    @unittest.skipUnless((ATTEMPT / "inputs/veritas/launch/manifest.json").is_file(), "retained launch profile required")
    def test_retained_record_reproduces_the_published_speeds(self):
        records = sorted((ATTEMPT / "outputs/mission/veritas_mission_v1/ascent").glob("*/ascent.json"))
        if not records:
            self.skipTest("no ascent record built in the attempt")
        record = json.loads(records[-1].read_text())
        self.assertEqual(record["schema"], "observatory-ascent-record-v1")
        self.assertLess(record["worst_speed_residual_m_s"], record["knobs"]["OBS_ASCENT_SPEED_RESIDUAL_TOL_M_S"])
        self.assertEqual(record["recorded"]["samples"], 1664)
        self.assertGreater(record["separation"]["perigee_altitude_m"], 0)
        target = self.launch["injection"]["target_apogee_altitude_km"] * 1e3
        self.assertAlmostEqual(record["separation"]["apogee_altitude_m"] / target, 1.0, delta=1e-3)
        states = np.load(record["states"]["path"])
        self.assertEqual(list(states["state_kind"][: record["recorded"]["samples"]]), ["recorded"] * record["recorded"]["samples"])
        self.assertTrue(all(kind == "propagated" for kind in states["state_kind"][record["recorded"]["samples"] :]))


if __name__ == "__main__":
    unittest.main()
