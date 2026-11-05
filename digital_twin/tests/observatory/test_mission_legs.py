"""Finite-burn rendezvous legs: vehicle derivation, burn placement, propagation against Kepler, mass ledger, Newton targeting and the independent replay on a toy two-body world."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from observatory import mission_legs
from observatory.mission_legs import (
    LegDynamics,
    ballistic_survey,
    finite_burns,
    leg_definition,
    newton,
    propagate,
    solve_leg,
    station_clearance,
    vehicle_from_engineering,
)

MU_EARTH = 3.986004418e14
G0 = mission_legs.STANDARD_GRAVITY_M_S2


class ToyReference:
    """Sun at the barycentre and Earth on a circular orbit; JWST parked on a circular orbit around Earth so every leg has a moving station."""

    def __init__(self):
        self.names = ["Sun", "Earth", "Moon", "JWST"]
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.mu = np.array([1.32712440018e20, MU_EARTH, 0.0, 0.0])
        self.radii = np.array([[6.96e8] * 3, [6.371e6] * 3, [1.7374e6] * 3, [21.0] * 3])
        self.bodies = [{"name": name} for name in self.names]
        self.config = {"physical_constants": {"solar_irradiance_w_m2": 1361.0, "speed_of_light_m_s": 299792458.0, "au_m": 1.495978707e11}}
        self.au = 1.495978707e11
        self.earth_rate = np.sqrt(self.mu[0] / self.au**3)
        self.jwst_radius = 1.5e9
        self.jwst_rate = np.sqrt(MU_EARTH / self.jwst_radius**3)

    def states(self, et):
        states = np.zeros((4, 6))
        angle = self.earth_rate * et
        states[1] = [
            self.au * np.cos(angle),
            self.au * np.sin(angle),
            0.0,
            -self.au * self.earth_rate * np.sin(angle),
            self.au * self.earth_rate * np.cos(angle),
            0.0,
        ]
        # the Moon rides far out of the way so shadows never matter in the toy
        states[2] = states[1] + np.array([0.0, 0.0, 1e12, 0.0, 0.0, 0.0])
        phase = self.jwst_rate * et
        relative = np.array(
            [
                self.jwst_radius * np.cos(phase),
                self.jwst_radius * np.sin(phase),
                0.0,
                -self.jwst_radius * self.jwst_rate * np.sin(phase),
                self.jwst_radius * self.jwst_rate * np.cos(phase),
                0.0,
            ]
        )
        states[3] = states[1] + relative
        return states, np.ones(4, dtype=bool)

    def gravity_centers(self, et, states):
        return states[:, :3]

    def body_orientation(self, name, et):
        return np.eye(3)

    def clock(self, et):
        return {"utc": f"et{et:.3f}"}


def toy_dynamics(vehicle):
    dynamics = LegDynamics.__new__(LegDynamics)
    reference = ToyReference()
    dynamics.reference = reference
    dynamics.vehicle = vehicle
    dynamics.sources = np.flatnonzero(reference.mu > 0)
    dynamics.sun, dynamics.earth, dynamics.moon = 0, 1, 2
    dynamics.harmonics = SimpleNamespace(acceleration=lambda position: np.zeros(3))
    dynamics.controls = mission_legs.numerics()
    dynamics.pressure_1au = 1361.0 / 299792458.0
    dynamics.au = reference.au
    dynamics.area = float(vehicle["srp_area_m2"])
    dynamics.reflectivity = float(vehicle["srp_reflectivity"])
    dynamics.evaluations = 0
    return dynamics


ENGINEERING = {
    "stores": {"nitrogen_kg": {"initial_kg": 2.0}, "hydrazine_kg": {"initial_kg": 10.0}},
    "initial_wet": {"mass_kg": 57.0, "center_of_mass_body_m": [0.0, 0.0, 0.0]},
    "transfer_propulsion": {
        "engine": {"name": "MONARC-1", "maximum_thrust_n": 1.0, "specific_impulse_s": 227.5},
        "delta_v_allocation_m_s": {"leg_a_midcourse": 40.0},
        "delta_v_capability_m_s": 428.0,
    },
    "body_bounds_m": [[-1.0, -0.5, -0.5], [1.0, 0.5, 0.5]],
}
SPECIFICATION = {"radiation_pressure": {"reflectivity_coefficient": 1.0, "basis": "absorbing", "area_basis": "cauchy"}}
VEHICLE = vehicle_from_engineering(ENGINEERING, SPECIFICATION)


class VehicleTests(unittest.TestCase):
    def test_vehicle_dry_mass_excludes_only_hydrazine_and_area_is_the_mean_projected_box(self):
        self.assertAlmostEqual(VEHICLE["dry_mass_kg"], 47.0)
        self.assertAlmostEqual(VEHICLE["initial_mass_kg"], 57.0)
        # box 2 x 1 x 1: surface 2(2 + 1 + 2) = 10, mean projection 2.5
        self.assertAlmostEqual(VEHICLE["srp_area_m2"], 2.5)
        self.assertEqual(VEHICLE["engine"], {"thrust_n": 1.0, "specific_impulse_s": 227.5, "name": "MONARC-1"})
        self.assertEqual(VEHICLE["srp_reflectivity"], 1.0)
        with self.assertRaisesRegex(ValueError, "positive box"):
            vehicle_from_engineering({**ENGINEERING, "body_bounds_m": [[0, 0, 0], [1, 0, 1]]}, SPECIFICATION)

    def test_station_clearance_sums_target_inspector_and_encounter_clearance(self):
        reference = ToyReference()
        encounter = {"parameters": {"initial_surface_clearance_m": 60.0}}
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OBS_ENCOUNTER_INITIAL_SURFACE_CLEARANCE_M", None)
            row = station_clearance(reference, "JWST", ENGINEERING, encounter)
        self.assertAlmostEqual(row["target_radius_m"], 21.0)
        self.assertAlmostEqual(row["inspector_radius_m"], np.sqrt(1.0 + 0.25 + 0.25))
        self.assertAlmostEqual(row["clearance_m"], 21.0 + np.sqrt(1.5) + 60.0)


class DefinitionTests(unittest.TestCase):
    def test_burns_are_placed_from_start_or_before_arrival_and_must_fall_inside_the_leg(self):
        reference = ToyReference()
        leg = leg_definition(
            "leg_a", reference, 0.0, np.arange(6.0), 57.0, "JWST", 1e6, {"clearance_m": 80.0}, VEHICLE["engine"], {"midcourse": 86400.0, "arrival": -3600.0}
        )
        self.assertEqual([burn["name"] for burn in leg["burns"]], ["midcourse", "arrival"])
        self.assertEqual(leg["burns"][0]["epoch_et"], 86400.0)
        self.assertEqual(leg["burns"][1]["epoch_et"], 1e6 - 3600.0)
        self.assertEqual(leg["arrival"]["clearance_m"], 80.0)
        with self.assertRaisesRegex(ValueError, "outside the leg"):
            leg_definition("leg_a", reference, 0.0, np.zeros(6), 57.0, "JWST", 1e6, {"clearance_m": 80.0}, VEHICLE["engine"], {"late": 2e6})


class PropagationTests(unittest.TestCase):
    def test_coast_matches_kepler_energy_and_finite_burn_mass_follows_the_rocket_equation(self):
        dynamics = toy_dynamics(VEHICLE)
        reference = dynamics.reference
        et0 = 0.0
        earth = reference.states(et0)[0][1]
        radius = 7.0e6
        speed = np.sqrt(MU_EARTH / radius)
        state = earth + np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])
        with patch.dict(os.environ, {"OBS_LEG_SAMPLE_S": "300", "OBS_LEG_MAX_STEP_S": "120", "OBS_LEG_HARMONICS_RADIUS_M": "1"}):
            dynamics.controls = mission_legs.numerics()
            epochs, samples, evaluations = propagate(dynamics, et0, state, 57.0, [], 3000.0)
        self.assertEqual(epochs[0], et0)
        self.assertEqual(epochs[-1], 3000.0)
        self.assertGreater(evaluations, 10)
        earth_end = reference.states(3000.0)[0][1]
        relative = samples[-1, :6] - earth_end
        energy = np.linalg.norm(relative[3:]) ** 2 / 2 - MU_EARTH / np.linalg.norm(relative[:3])
        # the Sun's tide over 50 minutes at 7000 km is far below this tolerance, so the two-body energy is the check
        self.assertAlmostEqual(energy, speed**2 / 2 - MU_EARTH / radius, delta=5.0)
        np.testing.assert_allclose(samples[:, 6], 57.0)
        schedule = finite_burns(
            [{"name": "a", "epoch_et": 1000.0}, {"name": "b", "epoch_et": 2000.0}],
            [np.array([1.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])],
            57.0,
            VEHICLE["engine"],
        )
        self.assertEqual(len(schedule), 2)
        first = 57.0 * np.exp(-1.0 / (227.5 * G0))
        self.assertAlmostEqual(schedule[0]["propellant_kg"], 57.0 - first)
        self.assertAlmostEqual(schedule[0]["duration_s"], (57.0 - first) / (1.0 / (227.5 * G0)))
        self.assertAlmostEqual(schedule[0]["start_et"] + schedule[0]["duration_s"] / 2, 1000.0)
        self.assertAlmostEqual(schedule[1]["propellant_kg"], first - first * np.exp(-2.0 / (227.5 * G0)))
        self.assertEqual(finite_burns([{"name": "z", "epoch_et": 5.0}], [np.zeros(3)], 57.0, VEHICLE["engine"]), [])


class LambertTests(unittest.TestCase):
    def test_lambert_recovers_the_velocity_of_a_propagated_kepler_arc(self):
        from scipy.integrate import solve_ivp

        mu = 3.986004418e14
        r1 = np.array([6.6e6, 0.0, 0.0])
        v1 = np.array([0.0, 7.2e3, 2.5e3])
        tof = 4200.0

        def rhs(_, y):
            return np.r_[y[3:], -mu * y[:3] / np.linalg.norm(y[:3]) ** 3]

        arc = solve_ivp(rhs, (0.0, tof), np.r_[r1, v1], method="DOP853", rtol=1e-12, atol=1e-6)
        r2, v2 = arc.y[:3, -1], arc.y[3:, -1]
        got1, got2 = mission_legs.lambert_velocities(r1, r2, tof, mu)
        self.assertLess(float(np.linalg.norm(got1 - v1)), 1e-3)
        self.assertLess(float(np.linalg.norm(got2 - v2)), 1e-3)
        # a near-escape arc to lunar distance, the regime of the injection seed
        v1 = np.array([0.0, 10.9e3, 0.0])
        tof = 3.0 * 86400.0
        arc = solve_ivp(rhs, (0.0, tof), np.r_[r1, v1], method="DOP853", rtol=1e-12, atol=1e-6)
        got1, _ = mission_legs.lambert_velocities(r1, arc.y[:3, -1], tof, mu)
        self.assertLess(float(np.linalg.norm(got1 - v1)), 1e-2)
        with self.assertRaises(ValueError):
            mission_legs.lambert_velocities(r1, -r1, tof, mu)


class TargetingTests(unittest.TestCase):
    def test_newton_solves_a_square_system_and_reports_every_iteration(self):
        target = np.array([1.0, -2.0, 0.5, 0.1, 0.2, 0.3])

        def residual(x):
            return np.r_[x[:3] - target[:3], 2 * (x[3:] - target[3:])]

        lines = []
        x, history, converged = newton(residual, np.zeros(6), (1e-9, 1e-9), 6, 1e-6, lines.append)
        self.assertTrue(converged)
        np.testing.assert_allclose(x, target, atol=1e-7)
        self.assertGreaterEqual(len(history), 2)
        self.assertTrue(all("position_residual_m" in row for row in history))
        self.assertTrue(lines)
        _, history, converged = newton(lambda x: x + 1.0, np.zeros(6), (1e-12, 1e-12), 0, 1e-6, lambda text: None)
        self.assertFalse(converged)
        self.assertEqual(len(history), 1)

    def test_shooting_the_iteration_together_reproduces_the_serial_newton(self):
        # a residual that overshoots from the start and is infeasible past x=5, so the line search both backtracks and meets refused trials
        def residual(x):
            if abs(x[0]) > 5.0:
                raise ValueError("burn runs outside the leg")
            return np.array([np.sign(x[0]) * x[0] ** 2 - 4.0, x[1] - 1.0])

        batches = []

        def together(points):
            batches.append(len(points))
            out = []
            for point in points:
                try:
                    out.append(residual(point))
                except ValueError as exc:
                    out.append(exc)
            return out

        serial_lines, pooled_lines = [], []
        serial = newton(residual, np.array([0.3, 0.0]), (1e-9, 1e-9), 30, 1e-7, serial_lines.append, weights=np.ones(2))
        pooled = newton(residual, np.array([0.3, 0.0]), (1e-9, 1e-9), 30, 1e-7, pooled_lines.append, weights=np.ones(2), evaluate=together)
        self.assertTrue(serial[2] and pooled[2])
        np.testing.assert_array_equal(serial[0], pooled[0])
        self.assertEqual(serial[1], pooled[1])
        self.assertEqual(serial_lines, pooled_lines)
        self.assertTrue(any("infeasible" in line for line in serial_lines), "the first full step lands past the feasible region")
        # every iteration shot its two Jacobian columns together and its backtrack trials together
        self.assertIn(2, batches)
        self.assertIn(int(mission_legs.knob("OBS_LEG_NEWTON_BACKTRACKS", 4)) + 1, batches)

    def test_leg_solve_reaches_a_moving_station_and_the_replay_agrees(self):
        dynamics = toy_dynamics(VEHICLE)
        reference = dynamics.reference
        start_et = 0.0
        arrival_et = 40000.0
        # start on the station's own orbit a little behind it, so a small pair of burns closes the gap
        earth0 = reference.states(start_et)[0][1]
        radius = reference.jwst_radius
        phase0 = reference.jwst_rate * start_et - 2.0e-4
        speed = radius * reference.jwst_rate
        state = earth0 + np.array([radius * np.cos(phase0), radius * np.sin(phase0), 0.0, -speed * np.sin(phase0), speed * np.cos(phase0), 0.0])
        clearance = {"clearance_m": 80.0}
        leg = leg_definition(
            "toy", reference, start_et, state, 57.0, "JWST", arrival_et, clearance, VEHICLE["engine"], {"midcourse": 2000.0, "arrival": -4000.0}
        )
        knobs = {
            "OBS_LEG_SAMPLE_S": "1000",
            "OBS_LEG_MAX_STEP_S": "600",
            "OBS_LEG_HARMONICS_RADIUS_M": "1",
            "OBS_LEG_RTOL": "1e-10",
            "OBS_LEG_POSITION_TOL_M": "5.0",
            "OBS_LEG_VELOCITY_TOL_M_S": "1e-3",
            "OBS_LEG_REPLAY_POSITION_TOL_M": "200.0",
            "OBS_LEG_REPLAY_VELOCITY_TOL_M_S": "1e-2",
            "OBS_LEG_NEWTON_ITERATIONS": "8",
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, knobs), patch("builtins.print"):
            dynamics.controls = mission_legs.numerics()
            record = solve_leg(dynamics, leg, directory)
            self.assertTrue((Path(directory) / "leg.json").is_file())
            self.assertTrue((Path(directory) / "states.npz").is_file())
            stored = json.loads((Path(directory) / "leg.json").read_text())
        self.assertEqual(record["status"], "passed")
        self.assertEqual(stored["name"], "toy")
        self.assertLess(record["residual"]["position_m"], 5.0)
        self.assertLess(record["residual"]["velocity_m_s"], 1e-3)
        self.assertGreater(record["delta_v_total_m_s"], 0.0)
        self.assertLess(record["delta_v_total_m_s"], 20.0)
        self.assertTrue(record["replay"]["agreement"])
        self.assertEqual(len(record["burns"]), 2)
        self.assertAlmostEqual(sum(burn["propellant_kg"] for burn in record["burns"]), record["propellant_used_kg"], places=9)
        for burn in record["burns"]:
            self.assertGreater(burn["start_et"], start_et)
            self.assertLess(burn["start_et"] + burn["duration_s"], arrival_et)

    def test_weighted_least_norm_step_lands_on_the_cheap_parameters_and_the_trust_radius_clips(self):
        # two parameters map to one residual: the step should spend the cheap (weight 1) parameter, not the dear (weight 100) one
        lines = []
        with patch.dict(os.environ, {"OBS_LEG_NEWTON_MAX_STEP_M_S": "1000"}):
            x, history, converged = newton(
                lambda x: np.array([x[0] + x[1] - 10.0]), np.zeros(2), (1e-9, 0.0), 4, 1e-6, lines.append, weights=np.array([1.0, 100.0])
            )
        self.assertTrue(converged)
        self.assertAlmostEqual(x[0] + x[1], 10.0, places=6)
        self.assertGreater(x[0], 9.8, "the cheap parameter carries the step")
        self.assertLess(abs(x[1]), 0.2)
        with patch.dict(os.environ, {"OBS_LEG_NEWTON_MAX_STEP_M_S": "2"}):
            x, history, converged = newton(
                lambda x: np.array([x[0] + x[1] - 10.0]), np.zeros(2), (1e-9, 0.0), 1, 1e-6, lines.append, weights=np.array([1.0, 100.0])
            )
        self.assertFalse(converged)
        self.assertAlmostEqual(float(np.linalg.norm(x)), 2.0, places=6, msg="one iteration moves at most the trust radius")
        self.assertTrue(any("scaled by" in line and "trust radii" in line for line in lines))

    def test_line_search_backtracks_when_the_full_step_overshoots_and_stage_parameters_keep_a_tighter_radius(self):
        # a residual that is linear near the root but blows up far from it: the full Newton step from x=3 overshoots, the backtrack lands
        lines = []
        residual = lambda x: np.array([np.sign(x[0]) * x[0] ** 2 - 4.0])
        x, history, converged = newton(residual, np.array([0.5]), (1e-6, 0.0), 30, 1e-7, lines.append, weights=np.array([1.0]))
        self.assertTrue(converged)
        self.assertAlmostEqual(float(x[0]), 2.0, places=5)
        self.assertTrue(any("backtracking" in line for line in lines), "the first step from 0.5 asks for x=4.25 and is rejected")
        limits = mission_legs.burn_step_limits([{"name": "injection", "owner": "upper_stage"}, {"name": "arrival"}])
        with patch.dict(os.environ, {"OBS_LEG_STAGE_STEP_M_S": "5", "OBS_LEG_NEWTON_MAX_STEP_M_S": "200"}):
            limits = mission_legs.burn_step_limits([{"name": "injection", "owner": "upper_stage"}, {"name": "arrival"}])
        self.assertEqual(limits.tolist(), [5.0] * 3 + [200.0] * 3)
        # a 6-parameter linear system whose solution needs 50 m/s of stage change takes ten scaled iterations rather than one clipped guess
        target = np.array([50.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        x, history, converged = newton(lambda x: x - target, np.zeros(6), (1e-9, 1e-9), 20, 1e-6, lines.append, weights=np.ones(6), step_limits=limits)
        self.assertTrue(converged)
        self.assertEqual(sum(1 for line in lines if "trust radii" in line), 9, "each of the first nine steps is held to 5 m/s of stage change")

    def test_upper_stage_injection_is_impulsive_free_of_inspector_propellant_and_counted_apart(self):
        dynamics = toy_dynamics(VEHICLE)
        reference = dynamics.reference
        start_et = 0.0
        arrival_et = 40000.0
        earth0 = reference.states(start_et)[0][1]
        radius = reference.jwst_radius
        phase0 = reference.jwst_rate * start_et - 2.0e-4
        speed = radius * reference.jwst_rate
        state = earth0 + np.array([radius * np.cos(phase0), radius * np.sin(phase0), 0.0, -speed * np.sin(phase0), speed * np.cos(phase0), 0.0])
        leg = leg_definition(
            "toy",
            reference,
            start_et,
            state,
            57.0,
            "JWST",
            arrival_et,
            {"clearance_m": 80.0},
            VEHICLE["engine"],
            {"midcourse": 2000.0, "arrival": -4000.0},
            injection=True,
        )
        self.assertEqual([burn["name"] for burn in leg["burns"]], ["injection", "midcourse", "arrival"])
        self.assertEqual(leg["burns"][0]["owner"], "upper_stage")
        self.assertEqual(leg["burns"][0]["epoch_et"], start_et)
        weights = mission_legs.burn_weights(leg["burns"])
        self.assertEqual(weights.tolist(), [1.0] * 3 + [100.0] * 6)
        # the impulsive model charges no inspector mass for the stage burn and all of it for the inspector's own
        _, mass_after = mission_legs.impulsive_shoot(
            dynamics, start_et, state, 57.0, leg["burns"][:1], start_et + 10.0, np.array([[5.0, 0.0, 0.0]]), VEHICLE["engine"]
        )
        self.assertEqual(mass_after, 57.0)
        _, mass_after = mission_legs.impulsive_shoot(
            dynamics, start_et, state, 57.0, leg["burns"][1:2], arrival_et, np.array([[5.0, 0.0, 0.0]]), VEHICLE["engine"]
        )
        self.assertLess(mass_after, 57.0)
        schedule = mission_legs.finite_burns(leg["burns"], np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 57.0, VEHICLE["engine"])
        self.assertEqual([burn["name"] for burn in schedule], ["injection", "arrival"])
        self.assertTrue(schedule[0]["impulsive"])
        self.assertEqual(schedule[0]["duration_s"], 0.0)
        self.assertEqual(schedule[0]["propellant_kg"], 0.0)
        injected = mission_legs.apply_impulses(state, schedule, start_et)
        np.testing.assert_allclose(injected[3:6] - state[3:6], [3.0, 0.0, 0.0])
        np.testing.assert_allclose(injected[:3], state[:3])
        knobs = {
            "OBS_LEG_SAMPLE_S": "1000",
            "OBS_LEG_MAX_STEP_S": "600",
            "OBS_LEG_HARMONICS_RADIUS_M": "1",
            "OBS_LEG_RTOL": "1e-10",
            "OBS_LEG_POSITION_TOL_M": "5.0",
            "OBS_LEG_VELOCITY_TOL_M_S": "1e-3",
            "OBS_LEG_REPLAY_POSITION_TOL_M": "200.0",
            "OBS_LEG_REPLAY_VELOCITY_TOL_M_S": "1e-2",
            "OBS_LEG_NEWTON_ITERATIONS": "8",
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, knobs), patch("builtins.print"):
            dynamics.controls = mission_legs.numerics()
            record = solve_leg(dynamics, leg, directory)
        self.assertEqual(record["status"], "passed")
        self.assertIsNotNone(record["injection"])
        self.assertEqual(record["injection"]["owner"], "upper_stage")
        self.assertGreater(record["upper_stage_delta_v_m_s"], 0.0)
        # the inspector's own burns shrink when the stage carries the correction
        self.assertLess(record["delta_v_total_m_s"], 20.0)
        self.assertAlmostEqual(sum(burn["propellant_kg"] for burn in record["burns"]), record["propellant_used_kg"], places=9)
        self.assertNotIn("injection", [burn["name"] for burn in record["burns"] if burn["propellant_kg"] > 0])

    def test_ballistic_survey_reports_the_closest_station_pass_inside_the_window(self):
        dynamics = toy_dynamics(VEHICLE)
        reference = dynamics.reference
        earth0 = reference.states(0.0)[0][1]
        radius = reference.jwst_radius
        speed = radius * reference.jwst_rate
        # a body on the same orbit far behind never catches the station within the window, so the pass is the window's earliest sample
        state = earth0 + np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])
        with patch.dict(os.environ, {"OBS_LEG_SAMPLE_S": "5000", "OBS_LEG_MAX_STEP_S": "2500", "OBS_LEG_HARMONICS_RADIUS_M": "1"}), patch("builtins.print"):
            dynamics.controls = mission_legs.numerics()
            best = ballistic_survey(dynamics, 0.0, state, 57.0, "JWST", 80.0, (10000.0, 30000.0), 5000.0)
        self.assertGreaterEqual(best["epoch_et"], 10000.0)
        self.assertLessEqual(best["epoch_et"], 30000.0)
        self.assertGreater(best["miss_m"], 0.0)
        self.assertGreater(best["delta_v_estimate_m_s"], best["relative_speed_m_s"])
        self.assertIn("evaluations", best)


if __name__ == "__main__":
    unittest.main()
