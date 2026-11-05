"""Check bounded control, two-tank equations and retained-source authority without native adoption."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.spatial.transform import Rotation
from test_transfer_dynamics import AnalyticEnvironment, TransferArcTests

from observatory.transfer_attitude import CommandedTransferArc, cone_box_intersects, pulse_shape, schedule_pulses, solar_rotation, variable_accelerations
from observatory.transfer_dynamics import body_accelerations, parallel
from observatory.veritas_transfer import PreparedVariableMount  # noqa: F401  names reached through exec namespaces built from globals()


class AttitudeMathTests(unittest.TestCase):
    def test_cone_boxes_and_unsupported_axis(self):
        self.assertTrue(cone_box_intersects(np.zeros(3), [0, 0, 1], np.pi / 6, [[-0.1, -0.1, 1], [0.1, 0.1, 2]]))
        self.assertFalse(cone_box_intersects(np.zeros(3), [0, 0, 1], np.pi / 6, [[-2, -2, -2], [2, 2, -1]]))
        self.assertFalse(cone_box_intersects(np.zeros(3), [0, 0, 1], np.pi / 6, [[2, 2, 1], [3, 3, 2]]))
        with self.assertRaises(ValueError):
            cone_box_intersects(np.zeros(3), np.ones(3) / np.sqrt(3), np.pi / 6, [[-1, -1, 1], [1, 1, 2]])

    def test_finite_pulse_integral_derivative_and_minimum(self):
        pulse = {"start_s": 0.05, "plateau_s": 0.01}
        ramp = 0.004
        area = quad(lambda t: pulse_shape(t, pulse, ramp)[0], 0, 0.1, points=[0.05, 0.054, 0.064, 0.068], epsabs=1e-13)[0]
        self.assertAlmostEqual(area, 0.014, places=13)
        for t in (0.049, 0.05, 0.068, 0.07):
            self.assertEqual(pulse_shape(t, pulse, ramp), (0.0, 0.0))
        for t in (0.052, 0.066):
            h = 1e-7
            derivative = (pulse_shape(t + h, pulse, ramp)[0] - pulse_shape(t - h, pulse, ramp)[0]) / (2 * h)
            self.assertAlmostEqual(derivative, pulse_shape(t, pulse, ramp)[1], places=5)

    def test_solar_roll_preserves_exact_thrust_and_maximizes_projection(self):
        axis = np.array([0.0, 0.0, 1.0])
        panel = np.array([0.0, 1.0, 0.0])
        target = np.array([1.0, 0.0, 0.0])
        sun = np.array([0.0, 1.0, 0.0])
        rotation = solar_rotation(axis, panel, target, sun, np.eye(3))
        np.testing.assert_allclose(rotation @ axis, target, atol=1e-14)
        self.assertAlmostEqual(abs(rotation @ panel @ sun), 1.0)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)

    def test_power_slots_stagger_finite_pulses_and_preserve_credit(self):
        credit = np.full(8, 0.022)
        remaining, pulses = schedule_pulses(credit, [], 0.05, 0.25, 0.01, 0.002, 7)
        self.assertEqual(len(pulses), 8)
        self.assertGreater(max(p["start_s"] for p in pulses), 0.05)
        scheduled = np.zeros(8)
        for p in pulses:
            scheduled[p["nozzle"]] += p["plateau_s"] + 0.002
            self.assertGreaterEqual(p["plateau_s"], 0.01)
        np.testing.assert_allclose(remaining + scheduled, credit, atol=1e-17, rtol=0)
        edges = sorted({0.05, 0.25, *[t for p in pulses for t in (p["start_s"], p["start_s"] + p["plateau_s"] + 0.004)]})
        for left, right in zip(edges[:-1], edges[1:], strict=False):
            t = (left + right) / 2
            self.assertLessEqual(sum(p["start_s"] < t < p["start_s"] + p["plateau_s"] + 0.004 for p in pulses), 7)
        remaining, none = schedule_pulses(credit, [], 0.05, 0.25, 0.01, 0.002, 0)
        self.assertEqual(none, [])
        np.testing.assert_array_equal(remaining, credit)

    def test_pending_same_nozzle_and_deferred_window_are_respected(self):
        pending = [{"nozzle": 0, "start_s": 0.04, "plateau_s": 0.18}]
        credit = np.array([0.102, 0.102])
        remaining, pulses = schedule_pulses(credit, pending, 0.05, 0.25, 0.01, 0.002, 1)
        self.assertEqual(len(pulses), 1)
        self.assertGreaterEqual(pulses[0]["start_s"], 0.224)
        self.assertGreater(remaining.sum(), 0.0)
        self.assertAlmostEqual(remaining.sum() + sum(p["plateau_s"] + 0.002 for p in pulses), credit.sum())
        later, last = schedule_pulses(remaining, pending + pulses, 0.25, 0.45, 0.01, 0.002, 1)
        self.assertGreater(len(last), 0)
        self.assertLess(later.sum(), remaining.sum())


class CommandedArcTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TransferArcTests.setUpClass()
        cls.fixture = TransferArcTests()
        cls.fixture.candidate = TransferArcTests.candidate
        cls.fixture.request = TransferArcTests.request

    def controls(self, axis):
        p = json.loads((Path(__file__).resolve().parents[2] / "config/observatory/encounter_jwst.json").read_text())["parameters"]
        names = (
            "control_period_s",
            "attitude_gain_s2",
            "angular_rate_gain_s",
            "maximum_command_angular_rate_rad_s",
            "maximum_command_torque_nm",
            "maximum_angular_rate_rad_s",
            "allocation_torque_length_m",
            "valve_power_each_w",
        )
        return {
            "schema": "observatory-transfer-attitude-controls-v1",
            "basis": "analytic component fixture; existing encounter gains/power remain assumed; finite .002 s cosine valve ramps are explicit unmeasured engineering assumption",
            **{key: p[key] for key in names},
            "thrust_direction_eclipj2000": list(axis),
            "ramp_s": 0.002,
            "nitrogen_reserve_kg": 0.1,
            "pointing_tolerance_rad": 0.02,
            "allocation_residual_limit": 0.001,
            "checkpoint_s": 2.0,
        }

    def arc(self, duration=2.0, mode="nominal", flux=0.0):
        b = self.fixture.arc(self.fixture.configuration(mode, duration), env=AnalyticEnvironment(flux))
        return CommandedTransferArc(b, self.controls(b.mount.thrust_axis))

    def test_variable_mass_matches_audit_and_time_derivatives(self):
        arc = self.arc()
        mount = arc.mount
        masses = np.array([0.8, 1.2])
        rates = np.array([-1e-5, -2e-5])
        second = np.array([0.0, 2e-7])
        p = mount.at_resources(masses, rates, second)
        request = copy.deepcopy(mount.request)
        request["resource_states"] = [{"label": "variable", "main_propellant_kg": masses[0], "proximity_nitrogen_kg": masses[1]}]
        expected = mount.candidate.audit_mount(request)["resource_states"][0]["mass_properties"]
        self.assertAlmostEqual(p["mass_kg"], expected["mass_kg"])
        np.testing.assert_allclose(p["center_m"], expected["center_of_mass_body_m"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(p["inertia_kg_m2"], expected["inertia_com_body_kg_m2"], atol=1e-12, rtol=0)
        h = 0.1
        left = mount.at_resources(masses - rates * h + second * h * h / 2)
        right = mount.at_resources(masses + rates * h + second * h * h / 2)
        np.testing.assert_allclose((right["center_m"] - left["center_m"]) / (2 * h), p["center_rate_m_s"], atol=1e-12, rtol=0)
        np.testing.assert_allclose((right["center_m"] - 2 * p["center_m"] + left["center_m"]) / (h * h), p["center_acceleration_m_s2"], atol=1e-12, rtol=0)

    def test_general_equations_equal_fixed_flow_and_independent_balance(self):
        arc = self.arc()
        m = arc.mount
        fuel = 0.8
        gas = arc.base.mount.nitrogen
        w = np.array([0.03, -0.02, 0.04])
        force = np.array([0.1, 0.2, -0.3])
        torque = np.array([0.01, -0.02, 0.03])
        flow = arc.base.flow
        fixed = body_accelerations(arc.base.mount, fuel, flow, w, force, torque)
        general = variable_accelerations(m, [fuel, gas], np.array([flow]), np.array([0.0]), np.array([m.exhaust_origin]), np.array([0]), w, force, torque)
        np.testing.assert_allclose(fixed[0], general[0], atol=1e-14, rtol=0)
        np.testing.assert_allclose(fixed[1], general[1], atol=1e-14, rtol=0)
        exits = arc.exits[[0, 2, 4]]
        tanks = np.array([0, 1, 1])
        rates = np.array([flow, -0.001, -0.002])
        second = np.array([0.0, 0.003, -0.004])
        a, alpha, p = variable_accelerations(m, [fuel, gas], rates, second, exits, tanks, w, force, torque)
        mass = p["mass_kg"]
        c = p["center_m"]
        cdot = p["center_rate_m_s"]
        cddot = p["center_acceleration_m_s2"]
        total = rates.sum()
        ddtotal = second.sum()
        rhs19 = (
            force / mass
            - 2 * total / mass * (cdot + np.cross(w, c))
            - cddot
            - 2 * np.cross(w, cdot)
            - ddtotal / mass * c
            - np.cross(w, np.cross(w, c))
            + sum(second[i] * exits[i] + 2 * rates[i] * np.cross(w, exits[i]) for i in range(len(rates))) / mass
        )
        np.testing.assert_allclose(a - np.cross(c, alpha), rhs19, atol=1e-14, rtol=0)
        lhs35 = p["origin_inertia_kg_m2"] @ alpha + mass * np.cross(c, a)
        rhs35 = (
            torque
            - np.cross(w, p["origin_inertia_kg_m2"] @ w)
            - p["origin_inertia_rate_kg_m2_s"] @ w
            + sum(rate * parallel(exit) @ w for rate, exit in zip(rates, exits, strict=False))
        )
        np.testing.assert_allclose(lhs35, rhs35, atol=1e-13, rtol=0)

    def test_source_mask_full_wrench_rank_and_bounded_command(self):
        arc = self.arc(flux=1361.0)
        self.assertEqual(len(arc.enabled), 28)
        self.assertEqual(int(arc.enabled.sum()), 20)
        matrix = np.vstack((arc.directions.T, np.cross(arc.nozzles, arc.directions).T))
        self.assertEqual(np.linalg.matrix_rank(matrix[:, arc.enabled]), 6)
        values = arc.initial_values.copy()
        values[6:10] = Rotation.from_rotvec([1.0, 1.2, -1.5]).as_quat()
        credit, pulses, command = arc.command(0.0, values, np.zeros(len(arc.nozzles)), [])
        self.assertTrue(command["saturated"])
        self.assertGreater(len(pulses), 0)
        for p in pulses:
            self.assertTrue(arc.enabled[p["nozzle"]])
            self.assertGreaterEqual(p["start_s"], arc.delay)
            self.assertGreaterEqual(p["plateau_s"], arc.minimum)

    def test_flux_exits_are_bound_to_face_geometry_separate_from_force_points(self):
        from unittest.mock import patch

        arc = self.arc()
        np.testing.assert_array_equal(arc.exits[1:], arc.nozzles)
        authority = copy.deepcopy(arc.authority)
        authority["rows"][1]["exit_face_body_m"][1] -= 0.01
        with patch("observatory.transfer_attitude.nozzle_authority", return_value=authority):
            changed = CommandedTransferArc(arc.base, arc.controls)
        np.testing.assert_array_equal(changed.nozzles, arc.nozzles)
        self.assertNotEqual(changed.exits[2, 1], arc.exits[2, 1])
        self.assertEqual(changed.exits[2, 1], authority["rows"][1]["exit_face_body_m"][1])

    def test_resources_delay_power_and_cache(self):
        base = self.arc(flux=1361.0).base
        axis = Rotation.from_rotvec([0.0, 0.0, 0.02]).as_matrix() @ base.mount.thrust_axis
        arc = CommandedTransferArc(base, self.controls(axis))
        initial = arc.sample(0.0, arc.initial_values)
        self.assertEqual(initial["valve_power_w"], 0.0)
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "component_passed")
            self.assertGreater(result["final"]["rcs_impulse_ns"], 0.0)
            self.assertGreater(result["final"]["valve_energy_wh"], 0.0)
            self.assertAlmostEqual(
                result["final"]["nitrogen_kg"] + result["final"]["rcs_impulse_ns"] / arc.exhaust_speed, arc.base.initial["proximity_nitrogen_kg"], places=10
            )
            self.assertEqual(arc.run(directory), result)
            checkpoint = Path(directory) / "checkpoint.json"
            record = json.loads(checkpoint.read_text())
            record["memory"]["credit"][0] += 0.01
            checkpoint.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "history"):
                arc.run(directory)

    def test_impossible_initial_rate_fails_and_never_assigns_attitude(self):
        arc = self.arc()
        arc.base.initial_values[10] = 1.0
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "changed"):
                arc.run(directory)
        b = self.fixture.arc(self.fixture.configuration("nominal", 1.0), self.fixture.packet(omega=[0.1, 0, 0]))
        bad = CommandedTransferArc(b, self.controls(b.mount.thrust_axis))
        with tempfile.TemporaryDirectory() as directory:
            result = bad.run(directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "angular rate")
            self.assertEqual(result["completed_s"], 0.0)
            np.testing.assert_array_equal(result["final"]["body_to_inertial"], b.rotation0)

    def test_changed_numerical_gate_cannot_reuse_cache(self):
        from unittest.mock import patch

        arc = self.arc(0.2)
        with tempfile.TemporaryDirectory() as directory:
            arc.run(directory)
            with patch.dict(os.environ, {"OBS_TRANSFER_RCS_MASS_GATE_KG": "0.000001"}):
                with self.assertRaisesRegex(ValueError, "changed"):
                    arc.run(directory)

    def test_unavailable_power_and_authority_remain_visible(self):
        from unittest.mock import patch

        b = self.fixture.arc(self.fixture.configuration("nominal", 0.4))
        c = self.controls(Rotation.from_rotvec([0, 0, 0.2]).as_matrix() @ b.mount.thrust_axis)
        authority = copy.deepcopy(self.arc().authority)
        for row in authority["rows"]:
            row["enabled"] = False
            row["bounds_conflicts"] = ["analytic all-blocked case"]
        with patch("observatory.transfer_attitude.nozzle_authority", return_value=authority):
            arc = CommandedTransferArc(b, c)
        _, pulses, record = arc.command(0.0, arc.initial_values, np.zeros(len(arc.nozzles)), [])
        self.assertEqual(pulses, [])
        self.assertFalse(record["allocation_within_limit"])
        config = self.fixture.configuration("nominal", 0.4)
        config["power_system"]["battery_discharge_limit_w"] = 1.0
        b = self.fixture.arc(config)
        arc = CommandedTransferArc(b, self.controls(b.mount.thrust_axis))
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "battery discharge power")

    def test_peak_power_scheduling_preserves_limits_and_tracks_deferred_wrench(self):
        base = self.arc(2.0, flux=200.0).base
        axis = Rotation.from_rotvec([0.0, 0.0, 0.2]).as_matrix() @ base.mount.thrust_axis
        arc = CommandedTransferArc(base, self.controls(axis))
        credit, pulses, command = arc.command(0.0, arc.initial_values, np.zeros(len(arc.nozzles)), [])
        self.assertEqual(command["simultaneous_valve_capacity"], 2)
        self.assertGreater(len(pulses), 0)
        self.assertIn("scheduled_wrench_residual", command)
        self.assertEqual(command["scheduled_window_s"], [arc.delay, arc.delay + arc.period])
        self.assertIn("excludes pending pulses", command["scheduled_wrench_basis"])
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "component_passed")
            self.assertGreater(result["final"]["rcs_impulse_ns"], 0.0)
            for artifact in result["artifacts"]:
                metadata = json.loads(Path(artifact["metadata"]["path"]).read_text())
                for row in metadata["telemetry"]:
                    self.assertLessEqual((row["demand_w"] - row["generation_w"]) / 0.9, base.power["battery_discharge_limit_w"])
        dark = self.arc()
        credit, pulses, record = dark.command(0.0, dark.initial_values, np.zeros(len(dark.nozzles)), [])
        self.assertEqual(record["simultaneous_valve_capacity"], 0)
        self.assertEqual(pulses, [])
        self.assertGreater(credit.sum(), 0.0)

    def test_changing_illumination_keeps_actual_power_failure_authoritative(self):
        class DecliningLight(AnalyticEnvironment):
            def sample(self, et, position):
                row = super().sample(et, position)
                row["flux_w_m2"] = max(0.0, 1361.0 - et * 26000.0)
                return row

        base = self.fixture.arc(self.fixture.configuration("nominal", 0.4), env=DecliningLight(1361.0))
        axis = Rotation.from_rotvec([0.0, 0.0, 0.2]).as_matrix() @ base.mount.thrust_axis
        arc = CommandedTransferArc(base, self.controls(axis))
        _, pulses, _ = arc.command(0.0, arc.initial_values, np.zeros(len(arc.nozzles)), [])
        self.assertGreater(len(pulses), 0)
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "battery discharge power")
            self.assertLess(result["completed_s"], 0.4)

    def test_finite_valve_energy_matches_independent_powered_duration(self):
        from unittest.mock import patch

        arc = self.arc(2.0, mode="off")
        emitted = []

        def analytic_command(elapsed, values, credit, pending):
            pulse = {"nozzle": int(np.flatnonzero(arc.enabled)[0]), "start_s": elapsed + arc.delay, "plateau_s": 0.1}
            emitted.append(pulse)
            return credit, [pulse], {"basis": "analytic permitted one-valve pulse train, not guidance", "pulses": [pulse]}

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(arc, "command", analytic_command):
                result = arc.run(directory)
            self.assertEqual(result["status"], "component_passed")
            duration = sum(min(result["completed_s"] - p["start_s"], p["plateau_s"] + 2 * arc.ramp) for p in emitted)
            expected = arc.controls["valve_power_each_w"] * duration / 3600
            self.assertLessEqual(abs(result["final"]["valve_energy_wh"] - expected), arc.base.numerics["energy_atol_wh"])
            baseline = arc.base.other_load * result["completed_s"] / 3600
            expected_battery = arc.base.initial["battery_wh"] - (baseline + expected) / arc.base.power["discharge_efficiency"]
            self.assertLessEqual(abs(result["final"]["battery_wh"] - expected_battery), arc.base.numerics["energy_atol_wh"])

    def test_battery_capacity_and_main_inventory_are_terminal_boundaries(self):
        config = self.fixture.configuration("off", 2.0)
        config["initial"]["battery_wh"] = 39.99
        b = self.fixture.arc(config, env=AnalyticEnvironment(1361.0))
        arc = CommandedTransferArc(b, self.controls(b.mount.thrust_axis))
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "component_passed")
            self.assertEqual(result["final"]["battery_wh"], 40.0)
        config = self.fixture.configuration("nominal", 2.0)
        spec = self.fixture.candidate.spec
        used = spec["nominal"]["lifetime_total_impulse_ns"] - 0.0003
        config["initial"]["lifetime_impulse_ns"] = used
        config["initial"]["main_propellant_kg"] = spec["module"]["initial_propellant_kg"] - used / (
            spec["nominal"]["specific_impulse_s"] * spec["standard_gravity_m_s2"]
        )
        b = self.fixture.arc(config, env=AnalyticEnvironment(1361.0))
        arc = CommandedTransferArc(b, self.controls(b.mount.thrust_axis))
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "main lifetime impulse")
            self.assertLess(result["completed_s"], 0.4)

    def test_checkpoint_resume_uses_exact_actuator_memory(self):
        from unittest.mock import patch

        base = self.arc(4.0, flux=1361.0).base
        axis = Rotation.from_rotvec([0.0, 0.0, 0.02]).as_matrix() @ base.mount.thrust_axis
        arc = CommandedTransferArc(base, self.controls(axis))
        original = arc.command

        def interrupted(elapsed, *args):
            if elapsed >= 2.0:
                raise RuntimeError("analytic interruption after checkpoint")
            return original(elapsed, *args)

        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            with patch.object(arc, "command", interrupted):
                with self.assertRaisesRegex(RuntimeError, "analytic interruption"):
                    arc.run(left)
            resumed = arc.run(left)
            whole = arc.run(right)
            np.testing.assert_array_equal(resumed["values"], whole["values"])
            self.assertEqual(resumed["memory"], whole["memory"])
            self.assertGreater(resumed["final"]["rcs_impulse_ns"], 0.0)

    def test_solar_aware_acquisition_keeps_state_and_reduces_error(self):
        arc = self.arc(float(os.environ.get("OBS_TEST_TRANSFER_ATTITUDE_DURATION_S", "40")), "nominal", 1361.0)
        initial = arc.sample(0.0, arc.initial_values)["pointing_error_rad"]
        desired = Rotation.from_rotvec([0.0, 0.0, 0.1]) * Rotation.from_matrix(arc.base.rotation0)
        axis = desired.as_matrix() @ arc.mount.thrust_axis
        arc = CommandedTransferArc(arc.base, self.controls(axis))
        initial = arc.sample(0.0, arc.initial_values)["pointing_error_rad"]
        with tempfile.TemporaryDirectory() as directory:
            result = arc.run(directory)
            self.assertEqual(result["status"], "component_passed")
            self.assertLess(result["final"]["pointing_error_rad"], initial)
            self.assertGreater(result["final"]["rcs_impulse_ns"], 0.0)
            self.assertLess(result["final"]["battery_wh"], arc.base.initial["battery_wh"])


if __name__ == "__main__":
    unittest.main()
