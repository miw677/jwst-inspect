"""The mission sequencer's chain rules: boundary checks, propellant sizing against the declared load, and the dwell hold that follows a target's station."""

import unittest
from types import SimpleNamespace

import numpy as np

from observatory.mission_legs import STANDARD_GRAVITY_M_S2
from observatory.mission_sequencer import check_boundary, dwell_segment, propellant_sizing


class SequencerRules(unittest.TestCase):
    def test_boundary_check_reports_gaps_and_refuses_a_broken_chain(self):
        left = np.array([1.0e9, 2.0e9, 3.0e9, 10.0, 20.0, 30.0])
        result = check_boundary("a to b", left, left + np.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.001]), 100.0, 0.01)
        self.assertAlmostEqual(result["position_gap_m"], 5.0)
        self.assertAlmostEqual(result["velocity_gap_m_s"], 0.001)
        with self.assertRaises(RuntimeError):
            check_boundary("a to b", left, left + np.array([150.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 100.0, 0.01)
        with self.assertRaises(RuntimeError):
            check_boundary("a to b", left, left + np.array([0.0, 0.0, 0.0, 0.02, 0.0, 0.0]), 100.0, 0.01)

    def test_propellant_sizing_applies_the_rocket_equation_with_the_margin(self):
        engineering = {
            "stores": {"hydrazine_kg": {"initial_kg": 62.0}},
            "initial_wet": {"mass_kg": 117.0},
            "transfer_propulsion": {"engine": {"specific_impulse_s": 227.5}},
        }
        records = [{"delta_v_total_m_s": 300.0}, {"delta_v_total_m_s": 788.0}, {"delta_v_total_m_s": 435.0}]
        sizing = propellant_sizing(engineering, records, 0.10)
        dry = 117.0 - 62.0
        expected = dry * (np.exp(1523.0 * 1.10 / (227.5 * STANDARD_GRAVITY_M_S2)) - 1.0)
        self.assertAlmostEqual(sizing["required_load_kg"], expected, places=9)
        self.assertEqual(sizing["inspector_delta_v_m_s"], 1523.0)
        self.assertTrue(sizing["sufficient"])
        short = propellant_sizing({**engineering, "stores": {"hydrazine_kg": {"initial_kg": 50.0}}, "initial_wet": {"mass_kg": 105.0}}, records, 0.10)
        self.assertFalse(short["sufficient"])

    def test_dwell_hold_samples_the_station_and_carries_the_mass(self):
        # a target drifting along +x with the Sun far along +y: the station sits a clearance sunward of it
        def body_state(name, et):
            if name == "Sun":
                return np.array([0.0, 1.5e11, 0.0, 0.0, 0.0, 0.0])
            return np.array([1000.0 * et, 0.0, 0.0, 1000.0, 0.0, 0.0])

        dynamics = SimpleNamespace(body_state=body_state)
        reference = SimpleNamespace(clock=lambda et: {"utc": f"et{et:.0f}"})
        hold = dwell_segment(reference, dynamics, "dwell_test", "JWST", 100.0, 0.0, 3600.0, 77.5, 600.0)
        self.assertEqual(hold["owner"], "inspector")
        self.assertEqual(len(hold["et"]), 7)
        self.assertEqual(float(hold["et"][-1]), 3600.0)
        np.testing.assert_allclose(hold["state"][:, 1], 100.0)
        np.testing.assert_allclose(hold["state"][:, 0], 1000.0 * hold["et"])
        np.testing.assert_allclose(hold["state"][:, 3], 1000.0)
        np.testing.assert_allclose(hold["mass_kg"], 77.5)
        self.assertTrue(all(kind == "hold" for kind in hold["state_kind"]))
        with self.assertRaises(ValueError):
            dwell_segment(reference, dynamics, "dwell_test", "JWST", 100.0, 3600.0, 3600.0, 77.5, 600.0)


if __name__ == "__main__":
    unittest.main()
