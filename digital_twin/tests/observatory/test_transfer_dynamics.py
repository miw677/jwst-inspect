"""Validate a qualified fixed-mode component with analytic and retained-source fixtures."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from observatory.state_provider import FRAME, STATE_SCHEMA, UNITS
from observatory.transfer_dynamics import TransferArc, body_accelerations
from observatory.veritas_transfer import TransferCandidate


class AnalyticEnvironment:
    def __init__(self, flux=0.0, outward=(0.0, 1.0, 0.0)):
        self.flux = flux
        self.outward = np.array(outward)
        self.identity = {"kind": "analytic component environment", "flux": flux, "direction": list(outward)}

    def sample(self, et, position):
        return {
            "gravity_m_s2": np.zeros(3),
            "outward_solar_direction": self.outward,
            "flux_w_m2": self.flux,
            "illumination_fraction": 1.0 if self.flux else 0.0,
            "speed_of_light_m_s": 299792458.0,
        }


class TransferArcTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ("OBS_TEST_VERITAS_ENGINEERING", "OBS_TEST_MICRO_PDF", "OBS_TEST_TRANSFER_MOUNT_REQUEST")
        if any(not os.environ.get(name) for name in names):
            raise unittest.SkipTest("retained source and mount fixture required")
        cls.candidate = TransferCandidate(
            Path(__file__).resolve().parents[2] / "config/observatory/veritas_transfer_candidate.json", os.environ[names[0]], os.environ[names[1]]
        )
        cls.request = json.loads(Path(os.environ[names[2]]).read_text())

    def packet(self, et=0.0, omega=None):
        return {
            "schema": STATE_SCHEMA,
            "provider": {"id": "analytic-source", "version": "fixture-v1", "session": "fixture", "lease_id": "retained-fixture"},
            "sequence": 0,
            "branch": "analytic-transfer",
            "state_kind": "propagated",
            "epoch": {"tdb_et_s": et, "utc": str(et), "time_scale": "TDB", "reference_epoch": "J2000"},
            "frame": FRAME.copy(),
            "units": UNITS.copy(),
            "bodies": {
                "VERITAS": {
                    "active": True,
                    "position_m": [100.0, 200.0, 300.0],
                    "velocity_m_s": [1.0, 2.0, 3.0],
                    "body_to_inertial": np.eye(3).tolist(),
                    "angular_velocity_inertial_rad_s": list(omega or [0.0, 0.0, 0.0]),
                }
            },
            "frame_kinematics": {},
            "provenance": {"qualification": "analytic component fixture, not mission", "position_reference_points": {"VERITAS": "center_of_mass"}},
        }

    def configuration(self, mode="nominal", duration=20.0):
        flow = (
            -self.candidate.spec["nominal"]["thrust_n"] / (self.candidate.spec["nominal"]["specific_impulse_s"] * self.candidate.spec["standard_gravity_m_s2"])
            if mode == "nominal"
            else 0.0
        )
        return {
            "schema": "observatory-fixed-mode-transfer-arc-v1",
            "qualification": "analytic finite-arc fixture only",
            "payload": "VERITAS",
            "mode": mode,
            "duration_s": duration,
            "initial_mass_flow_kg_s": flow,
            "initial": {"battery_wh": 30.0, "main_propellant_kg": 1.25, "proximity_nitrogen_kg": 2.0, "lifetime_impulse_ns": 0.0},
            "power_system": {
                "basis": "explicit hypothetical electrical fixture",
                "supply_voltage_v": 28.0,
                "propulsion_bus_limit_w": 120.0,
                "battery_capacity_wh": 40.0,
                "battery_reserve_wh": 4.0,
                "battery_discharge_limit_w": 150.0,
                "battery_charge_limit_w": 50.0,
                "charge_efficiency": 0.9,
                "discharge_efficiency": 0.9,
            },
            "panel": {"normal_body": [0.0, 1.0, 0.0], "area_each_m2": 0.3, "efficiency": 0.28, "basis": "unchanged encounter assumption"},
            "radiation": {"reflectivity": 0.0, "pressure_center_body_m": [0.0, 0.0, 0.0], "basis": "analytic zero SRP only"},
            "other_load_w": 20.0,
        }

    def arc(self, config=None, packet=None, env=None):
        config = self.configuration() if config is None else config
        packet = self.packet() if packet is None else packet
        return TransferArc(
            self.candidate.prepare_mount(self.request, config["initial"]["proximity_nitrogen_kg"]), env or AnalyticEnvironment(), config, packet, float
        )

    def test_prepared_mass_matches_full_audit_and_exact_derivatives(self):
        mount = self.candidate.prepare_mount(self.request, 2.0)
        fuel = 0.8
        rate = -1e-5
        props = mount.at(fuel, rate)
        request = copy.deepcopy(self.request)
        request["resource_states"] = [{"label": "check", "main_propellant_kg": fuel, "proximity_nitrogen_kg": 2.0}]
        expected = self.candidate.audit_mount(request)["resource_states"][0]["mass_properties"]
        self.assertAlmostEqual(props["mass_kg"], expected["mass_kg"])
        np.testing.assert_allclose(props["center_m"], expected["center_of_mass_body_m"], atol=1e-15, rtol=0)
        np.testing.assert_allclose(props["inertia_kg_m2"], expected["inertia_com_body_kg_m2"], atol=1e-13, rtol=0)
        h = 0.1
        left = mount.at(fuel - rate * h)
        right = mount.at(fuel + rate * h)
        np.testing.assert_allclose((right["center_m"] - left["center_m"]) / (2 * h), props["center_rate_m_s"], atol=1e-14, rtol=0)
        np.testing.assert_allclose((right["inertia_kg_m2"] - left["inertia_kg_m2"]) / (2 * h), props["inertia_rate_kg_m2_s"], atol=1e-12, rtol=0)

    def test_initial_com_derivative_is_not_body_origin_velocity(self):
        arc = self.arc(packet=self.packet(omega=[0.01, 0.02, 0.03]))
        row = arc.sample(0.0, arc.initial_values)
        np.testing.assert_allclose(row["com_m"], [100.0, 200.0, 300.0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(row["com_velocity_m_s"], [1.0, 2.0, 3.0], atol=1e-14, rtol=0)
        self.assertGreater(np.linalg.norm(row["origin_velocity_m_s"] - row["com_velocity_m_s"]), 0.0)

    def test_free_coast_conserves_com_angular_momentum_and_energy(self):
        config = self.configuration("off", 100.0)
        config["other_load_w"] = 0.0
        arc = self.arc(config, self.packet(omega=[0.01, 0.02, 0.03]))
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "component_passed")
            H = []
            energy = []
            for artifact in result["artifacts"]:
                with np.load(artifact["path"]) as data:
                    for t, y in zip(data["elapsed_s"], data["values"], strict=False):
                        row = arc.sample(t, y)
                        inertia = row["mass"]["inertia_kg_m2"]
                        w = y[10:13]
                        H.append(row["rotation"] @ inertia @ w)
                        energy.append(0.5 * w @ inertia @ w)
                        np.testing.assert_allclose(row["com_m"], np.array([100.0, 200.0, 300.0]) + t * np.array([1.0, 2.0, 3.0]), atol=1e-8, rtol=0)
            np.testing.assert_allclose(H, np.tile(H[0], (len(H), 1)), atol=1e-10, rtol=0)
            self.assertLess(np.ptp(energy), 1e-11)
            self.assertEqual(result["final"]["resources"]["battery_wh"], 30.0)

    def test_nominal_fuel_energy_and_nonzero_thrust_torque(self):
        config = self.configuration()
        config["initial"]["proximity_nitrogen_kg"] = 0.0
        arc = self.arc(config)
        row = arc.sample(0.0, arc.initial_values)
        self.assertGreater(np.linalg.norm(row["alpha_rad_s2"]), 0.0)
        r = arc.mount.exhaust_origin - row["mass"]["center_m"]
        expected = np.cross(r, arc.thrust * arc.mount.thrust_axis)
        np.testing.assert_allclose(row["mass"]["inertia_kg_m2"] @ row["alpha_rad_s2"], expected, atol=1e-18, rtol=0)
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            state = result["final"]
            self.assertEqual(result["status"], "component_passed")
            self.assertAlmostEqual(state["resources"]["main_propellant_kg"], 1.25 + arc.flow * 20.0)
            self.assertAlmostEqual(state["resources"]["lifetime_impulse_ns"], 0.02)
            self.assertAlmostEqual(state["resources"]["battery_wh"], 30.0 - 130.0 / 0.9 * 20.0 / 3600.0)
            self.assertGreater(np.linalg.norm(state["angular_velocity_body_rad_s"]), 0.0)

    def test_spinning_offset_flow_satisfies_unsimplified_equations(self):
        arc = self.arc()
        mount = arc.mount
        fuel = 0.9
        flow = -0.002
        omega = np.array([0.03, -0.02, 0.04])
        force = np.array([0.2, -0.1, 0.3])
        torque = np.array([0.01, 0.02, -0.03])
        a, alpha, com, mass = body_accelerations(mount, fuel, flow, omega, force, torque)
        m = mass["mass_kg"]
        c = mass["center_m"]
        dc = mass["center_rate_m_s"]
        ddc = mass["center_acceleration_m_s2"]
        nozzle = mount.exhaust_origin
        left19 = a + np.cross(alpha, c)
        right19 = (
            force / m
            - 2 * flow / m * (dc + np.cross(omega, c))
            - ddc
            - 2 * np.cross(omega, dc)
            - np.cross(omega, np.cross(omega, c))
            + 2 * flow / m * np.cross(omega, nozzle)
        )
        np.testing.assert_allclose(left19, right19, atol=1e-17, rtol=0)

        def shift(v):
            return np.dot(v, v) * np.eye(3) - np.outer(v, v)

        origin_tensor = mass["inertia_kg_m2"] + m * shift(c)
        tensor_rate = flow * (mount.unit_inertia + shift(mount.tank_center))
        K = tensor_rate - flow * shift(nozzle)
        left35 = origin_tensor @ alpha + m * np.cross(c, a)
        right35 = torque - np.cross(omega, origin_tensor @ omega) - K @ omega
        np.testing.assert_allclose(left35, right35, atol=1e-16, rtol=0)
        reconstructed = a + np.cross(alpha, c) + np.cross(omega, np.cross(omega, c)) + 2 * np.cross(omega, dc) + ddc
        np.testing.assert_allclose(com, reconstructed, atol=1e-17, rtol=0)
        self.assertGreater(np.linalg.norm(2 * flow / m * np.cross(omega, nozzle - mount.tank_center)), 1e-8)

    def test_full_charge_event_holds_then_releases_and_resumes(self):
        class DecliningLight(AnalyticEnvironment):
            def sample(self, et, position):
                row = super().sample(et, position)
                row["flux_w_m2"] = max(0.0, 1361.0 - et * 60.0)
                return row

        config = self.configuration("off", 30.0)
        config["initial"]["battery_wh"] = 39.999
        arc = self.arc(config, env=DecliningLight(1361.0))
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "component_passed")
            events = [x for x in result["chunks"] if x["charge_boundary"]]
            self.assertEqual(len(events), 2)
            self.assertTrue(events[0]["battery_full_after"])
            self.assertFalse(events[1]["battery_full_after"])
            self.assertLess(result["final"]["resources"]["battery_wh"], 40.0)
            for artifact in result["artifacts"]:
                with np.load(artifact["path"]) as data:
                    self.assertLessEqual(float(np.max(data["values"][:, 13])), 40.0 + arc.numerics["energy_atol_wh"])
            self.assertEqual(arc.run(directory)["final"], result["final"])
            self.assertLess(sum(x["evaluations"] for x in result["chunks"]), 1000)

    def test_panel_projection_changes_with_rotation_and_shadow(self):
        arc = self.arc(env=AnalyticEnvironment(1361.0))
        y = arc.initial_values.copy()
        self.assertAlmostEqual(arc.sample(0.0, y)["generation_w"], 114.324)
        y[6:10] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        self.assertLess(arc.sample(0.0, y)["generation_w"], 1e-12)
        self.assertEqual(self.arc().sample(0.0, self.arc().initial_values)["generation_w"], 0.0)

    def test_resource_stop_preserves_failure_instead_of_clipping(self):
        config = self.configuration(duration=10.0)
        config["initial"]["battery_wh"] = 4.01
        arc = self.arc(config)
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "battery reserve")
            self.assertLess(result["completed_s"], 10.0)
            self.assertAlmostEqual(result["final"]["resources"]["battery_wh"], 4.0)
            self.assertEqual(arc.run(directory)["status"], "failed")

    def test_lifetime_stop_keeps_residual_propellant(self):
        config = self.configuration(duration=20.0)
        config["initial"]["lifetime_impulse_ns"] = 25999.99
        config["initial"]["main_propellant_kg"] = 1.25 - 25999.99 / (2700 * 9.80665)
        arc = self.arc(config)
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "engine lifetime impulse")
            self.assertGreater(result["final"]["resources"]["main_propellant_kg"], 0.0)

    def test_split_resume_and_corruption_rejection(self):
        with patch.dict(os.environ, {"OBS_TRANSFER_ARC_CHECKPOINT_S": "10"}):
            arc = self.arc(self.configuration(duration=30.0))
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as baseline:
            original = arc.rhs

            def interrupted(t, y, battery_full=None):
                if t > 15.0:
                    raise RuntimeError("deliberate component interruption")
                return original(t, y, battery_full)

            with patch.object(arc, "rhs", side_effect=interrupted), self.assertRaisesRegex(RuntimeError, "deliberate"):
                arc.run(directory)
            checkpoint = json.loads((Path(directory) / "checkpoint.json").read_text())
            self.assertEqual(checkpoint["cursor_s"], 10.0)
            result = arc.run(directory)
            whole = arc.run(baseline)
            self.assertEqual(result["final"], whole["final"])
            checkpoint = json.loads((Path(directory) / "checkpoint.json").read_text())
            checkpoint["values"][13] += 0.01
            (Path(directory) / "checkpoint.json").write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "checkpoint cursor or resource"):
                arc.run(directory)

    def test_mode_switch_at_entry_is_recorded_and_bad_entry_flows_are_refused(self):
        config = self.configuration()
        config["initial_mass_flow_kg_s"] = 0.0
        arc = self.arc(config)
        self.assertIsNotNone(arc.mode_switch)
        self.assertEqual(arc.mode_switch["entry_flow_kg_s"], 0.0)
        self.assertEqual(arc.mode_switch["arc_flow_kg_s"], arc.flow)
        self.assertIsNone(self.arc().mode_switch)
        for bad in (True, float("nan"), 1e-6):
            config["initial_mass_flow_kg_s"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "entry flow"):
                self.arc(config)

    def test_effective_source_and_boundary_drift_rejected(self):
        arc = self.arc()
        arc.mount.fixed_mass += 1.0
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "mass model changed"):
            arc.run(directory)
        arc = self.arc()
        arc.panel_area *= 2.0
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "effective transfer"):
            arc.run(directory)


class EquationCases(unittest.TestCase):
    def test_centered_fixed_axis_reproduces_rocket_equation(self):
        class Centered:
            tank_center = np.zeros(3)
            exhaust_origin = np.zeros(3)
            unit_inertia = np.eye(3)

            def at(self, fuel, flow):
                return {
                    "mass_kg": 10.0 + fuel,
                    "center_m": np.zeros(3),
                    "center_rate_m_s": np.zeros(3),
                    "center_acceleration_m_s2": np.zeros(3),
                    "inertia_kg_m2": (10.0 + fuel) * np.eye(3),
                }

        mount = Centered()
        thrust = 1.0
        exhaust = 100.0
        flow = -thrust / exhaust

        def rhs(t, y):
            a, alpha, com, mass = body_accelerations(mount, 2.0 + flow * t, flow, np.zeros(3), np.array([thrust, 0.0, 0.0]), np.zeros(3))
            return np.r_[y[3:], a]

        solution = solve_ivp(rhs, (0.0, 100.0), np.zeros(6), rtol=1e-11, atol=1e-12)
        self.assertAlmostEqual(solution.y[3, -1], exhaust * np.log(12.0 / 11.0), places=9)


if __name__ == "__main__":
    unittest.main()
