"""Check analytic dynamics, finite actuation, ownership and transactional integration."""

import copy
import json
import os
import tempfile
import threading
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.common import atomic_json, sha256
from observatory.encounter import Encounter, differential_gravity, interpolate, pointing, swept_clearance, validate_environment
from observatory.encounter_service import EncounterService
from observatory.veritas_asset import mass_properties, wrench_matrix

STUDY = Path(__file__).resolve().parents[2]
ATTEMPT = Path(os.environ["OBS_ATTEMPT"]) if os.environ.get("OBS_ATTEMPT") else None
if ATTEMPT is None:
    # the source-backed tests read retained inputs of one attempt; the component suite runner exports its root, a bare run skips them
    raise unittest.SkipTest("OBS_ATTEMPT names the attempt root whose retained inputs these tests read")
ENGINEERING = Path(current_adapter(ATTEMPT)["engineering"])


def environment(et=0.0):
    au = 149597870700.0
    gm = 1.32712440018e20
    acceleration = -gm / au**2
    return {
        "schema": "observatory-encounter-environment-v1",
        "et": et,
        "frame": "ECLIPJ2000",
        "origin": "SSB",
        "branch": "analytic-test",
        "target": {
            "name": "JWST",
            "state": [au + acceleration * et * et / 2, 0.0, 0.0, acceleration * et, 0.0, 0.0],
            "body_to_inertial": np.eye(3).tolist(),
            "bounds_body_m": [[-14.0, -7.0, -6.0], [14.0, 7.0, 6.0]],
            "non_gravity_acceleration_m_s2": [0.0, 0.0, 0.0],
        },
        "gravitating_bodies": [{"name": "Sun", "state": [0.0] * 6, "gm_m3_s2": gm, "radius_m": 695700000.0}],
        "constants": {"au_m": au, "solar_irradiance_w_m2": 1361.0, "speed_of_light_m_s": 299792458.0},
        "provenance": {"qualification": "analytic test, not retained mission data"},
    }


class EncounterTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        self.core = Encounter(self.engineering, self.config, environment())

    def test_arriving_state_starts_the_encounter_at_the_station_and_misses_are_refused(self):
        nominal = np.r_[self.core.relative, self.core.velocity]
        arriving = nominal + np.array([20.0, -10.0, 5.0, 2e-3, -1e-3, 0.0])
        core = Encounter(self.engineering, self.config, environment(), initial_state=arriving)
        np.testing.assert_allclose(core.relative, arriving[:3])
        np.testing.assert_allclose(core.velocity, arriving[3:])
        self.assertAlmostEqual(core.arrival["offset_m"], float(np.linalg.norm(arriving[:3] - nominal[:3])))
        self.assertEqual(core.state()["arrival"]["windows"], {"position_m": 100.0, "speed_m_s": 1e-2})
        self.assertIsNone(self.core.arrival)
        with self.assertRaisesRegex(ValueError, "misses the encounter station"):
            Encounter(self.engineering, self.config, environment(), initial_state=nominal + np.array([150.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "misses the encounter station"):
            Encounter(self.engineering, self.config, environment(), initial_state=nominal + np.array([0.0, 0.0, 0.0, 0.05, 0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "finite target-relative six-vector"):
            Encounter(self.engineering, self.config, environment(), initial_state=[0.0, 1.0])

    def test_second_survey_pass_tilts_the_ring_about_the_current_radial(self):
        self.assertEqual(self.core.survey_passes, 2)
        self.assertEqual(self.core.survey_pass, 0)
        before = self.core.basis.copy()
        outward = before[:, 1].copy()
        self.core.actual_survey_angle = 6.2
        self.core.next_survey_pass(outward)
        after = self.core.basis
        # a proper rotation that keeps the radial the inspector sits on and turns the ring normal by the declared tilt
        np.testing.assert_allclose(after.T @ after, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(after)), 1.0, places=12)
        np.testing.assert_allclose(after[:, 1], outward, atol=1e-12)
        self.assertAlmostEqual(float(np.dot(after[:, 2], before[:, 2])), np.cos(self.config["parameters"]["survey_pass_tilt_rad"]), places=12)
        self.assertEqual(self.core.survey_pass, 1)
        self.assertEqual(self.core.actual_survey_angle, 0.0)
        self.assertAlmostEqual(self.core.angle, 0.0, places=12)
        self.assertEqual(self.core.event_log[-1]["event"], "survey_pass")
        self.assertEqual(self.core.state()["evidence"]["survey_passes"], 2)

    def test_tidal_gravity_matches_high_precision_independent_formula(self):
        with localcontext() as context:
            context.prec = 60
            distance = Decimal("149597870700")
            offset = Decimal("123.456")
            mu = Decimal("1.32712440018e20")
            expected = float(mu / distance**2 - mu / (distance + offset) ** 2)
        actual = differential_gravity([float(offset), 0, 0], [float(distance), 0, 0], environment()["gravitating_bodies"])
        self.assertAlmostEqual(actual[0] / expected, 1, places=13)
        np.testing.assert_array_equal(actual[1:], [0, 0])
        np.testing.assert_array_equal(differential_gravity([0, 0, 0], [float(distance), 0, 0], environment()["gravitating_bodies"]), [0, 0, 0])
        with self.assertRaisesRegex(ValueError, "coincident"):
            differential_gravity([0, 0, 0], [0, 0, 0], environment()["gravitating_bodies"])

    def test_environment_rejects_wrong_frame_invalid_sources_and_orientation(self):
        for field, value in [("frame", "J2000"), ("origin", "Sun"), ("et", float("nan"))]:
            item = environment()
            item[field] = value
            with self.assertRaises(ValueError):
                validate_environment(item)
        item = environment()
        item["gravitating_bodies"][0]["gm_m3_s2"] = float("nan")
        with self.assertRaises(ValueError):
            validate_environment(item)
        item = environment()
        item["target"]["body_to_inertial"][0][0] = -1
        with self.assertRaises(ValueError):
            validate_environment(item)

    def test_hermite_preserves_endpoint_velocity_and_constant_acceleration(self):
        left, right = environment(), environment(2)
        for et in (0, 1, 2):
            actual = interpolate(left, right, et)["target"]["state"]
            expected = environment(et)["target"]["state"]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
        a = np.array([0.0, 1.0, 0.0])
        before = a.copy()
        matrix = pointing(a, [0, 0, 1])
        np.testing.assert_array_equal(a, before)
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3))
        self.assertAlmostEqual(np.linalg.det(matrix), 1)

    def test_body_origin_and_com_are_distinct_and_packet_is_finite(self):
        result = self.core.state()
        json.dumps(result, allow_nan=False)
        delta = np.array(result["com_state"][:3]) - np.array(result["body_state"][:3])
        np.testing.assert_allclose(delta, self.core.rotation @ result["center_of_mass_body_m"], atol=2e-5)
        self.assertEqual(result["tdb_et_s"], result["et"])
        self.assertEqual(result["state"], result["body_state"])
        self.assertGreaterEqual(result["safety"]["surface_clearance_bound_m"], self.core.p["initial_surface_clearance_m"] - 1e-10)
        self.assertEqual(result["solver_owner"], "observatory-local-development-encounter")

    def test_finite_delayed_pulses_preserve_minimum_impulse(self):
        core = self.core
        core.pending = [(0.05, np.ones(len(core.duty)) * 0.25)]
        timeline = []
        for index in range(40):
            core.et = index * 0.005
            timeline.append(core.pulses(0.005, np.ones(len(core.duty), bool))[0])
        self.assertFalse(any(timeline[:10]))
        first = next(i for i, x in enumerate(timeline) if x)
        self.assertGreaterEqual(first, 10)
        self.assertEqual(timeline[first : first + 2], [1.0, 1.0])
        self.assertAlmostEqual(
            sum(timeline) * 0.005 / core.engineering["propulsion"]["minimum_on_time_s"],
            round(sum(timeline) * 0.005 / core.engineering["propulsion"]["minimum_on_time_s"]),
        )
        core.pending = [(0, np.ones(len(core.duty)))]
        core.et = 1
        np.testing.assert_array_equal(core.pulses(0.02, np.zeros(len(core.duty), bool)), 0)

    def test_actual_plume_mask_protects_entire_target_envelope(self):
        core = self.core
        center = (
            core.environment["target"]["body_to_inertial"] @ core.target_center
            if isinstance(core.environment["target"]["body_to_inertial"], np.ndarray)
            else core.target_center
        )
        mask = core.plume_mask(center)
        self.assertGreater(sum(~mask), 0)
        self.assertGreater(sum(mask), 0)
        for row, enabled in zip(core.engineering["propulsion"]["thrusters"], mask, strict=False):
            origin = core.relative + core.rotation @ (np.array(row["position_body_m"]) - core.mass["center_of_mass_body_m"])
            toward = center - origin
            angle = np.arccos(np.clip((core.rotation @ row["exhaust_direction_body"]) @ (toward / np.linalg.norm(toward)), -1, 1))
            bound = np.radians(core.engineering["propulsion"]["plume_half_angle_deg"]["value"]) + np.arcsin(core.target_radius / np.linalg.norm(toward))
            if enabled:
                self.assertGreater(angle, bound)

    def test_coast_does_not_consume_fuel_or_change_clock_and_deterministic(self):
        self.core.status = "complete"
        other = copy.deepcopy(self.core)
        fuel = self.core.fuel
        one = self.core.advance(environment(0.1))
        two = other.advance(environment(0.1))
        self.assertEqual(one, two)
        self.assertEqual(one["resources"]["propellant_kg"], fuel)
        self.assertEqual(one["et"], 0.1)
        self.assertEqual(len(self.core.interval_records), 10)
        self.assertGreater(np.linalg.norm(one["relative_com_state"][3:]), 0)
        np.testing.assert_allclose(np.array(one["body_to_inertial"]).T @ one["body_to_inertial"], np.eye(3), atol=1e-12)

    def test_braking_margin_aborts_and_camera_sun_is_reported(self):
        core = self.core
        center = core.target_center
        direction = core.relative - center
        direction /= np.linalg.norm(direction)
        core.relative = center + direction * (core.target_radius + core.inspector_radius + 6)
        core.velocity = -direction * 0.04
        state = core.safety(environment())
        self.assertEqual(core.phase, "abort")
        self.assertGreater(state["minimum_required_m"], 6)
        core.rotation = pointing([-1, 0, 0], [0, 0, 1])
        self.assertFalse(core.safety(environment())["camera_sun_safe"])

    def test_retreat_slew_commands_reserve_below_the_unchanged_safety_limit(self):
        core = self.core
        core.phase = "retreat"
        core.maneuver_attitude = False
        core.rotation = pointing(-core.radial, core.basis[:, 2])
        core.guidance(environment())
        desired = np.asarray(core.last_forces["commanded_angular_velocity_body_rad_s"])
        self.assertAlmostEqual(np.linalg.norm(desired), core.p["maximum_command_angular_rate_rad_s"])
        self.assertLess(np.linalg.norm(desired), core.p["maximum_angular_rate_rad_s"])

    def survey_inside_the_ring(self, depth_m):
        """Place the inspector inside its survey ring so the ring keeper asks for outward thrust, which calls for the maneuver attitude."""
        core = self.core
        core.phase = "survey"
        core.maneuver_attitude = False
        radius = core.target_radius + core.inspector_radius + core.p["survey_surface_clearance_m"]
        core.relative = core.target_center + core.radial * (radius - depth_m)
        core.velocity = core.tangent * core.p["survey_speed_m_s"]
        return pointing(-core.radial, core.roll_up())

    def test_a_survey_mode_change_waits_for_the_slew_in_progress_to_settle(self):
        core = self.core
        pointed = self.survey_inside_the_ring(10.0)
        # mid-slew toward the pointing attitude: outside the settle angle and still turning
        core.rotation = pointed @ Rotation.from_rotvec([0.0, 0.0, 4 * core.p["attitude_mode_settle_rad"]]).as_matrix()
        core.omega = np.array([0.0, 0.0, 2 * core.p["attitude_mode_settle_rate_rad_s"]])
        core.guidance(environment())
        self.assertFalse(core.maneuver_attitude)
        core.rotation, core.omega = pointed, np.zeros(3)
        core.guidance(environment())
        self.assertTrue(core.maneuver_attitude)

    def test_leaving_the_survey_takes_the_maneuver_attitude_without_waiting(self):
        core = self.core
        pointed = self.survey_inside_the_ring(10.0)
        core.phase = "retreat"
        core.rotation = pointed @ Rotation.from_rotvec([0.0, 0.0, 4 * core.p["attitude_mode_settle_rad"]]).as_matrix()
        core.omega = np.array([0.0, 0.0, 2 * core.p["attitude_mode_settle_rate_rad_s"]])
        core.guidance(environment())
        self.assertTrue(core.maneuver_attitude)

    def test_slew_command_never_exceeds_what_the_enabled_thrusters_can_stop(self):
        core = self.core
        pointed = self.survey_inside_the_ring(0.0)
        small = [0.0, 0.0, 0.02]
        rates = [core.brakeable_rate(np.asarray(small) * scale, core.target_center) for scale in (1.0, 4.0)]
        self.assertAlmostEqual(rates[1] / rates[0], 2.0)
        core.rotation = pointed @ Rotation.from_rotvec(small).as_matrix()
        core.guidance(environment())
        commanded = np.linalg.norm(core.last_forces["commanded_angular_velocity_body_rad_s"])
        self.assertLessEqual(commanded, core.brakeable_rate(Rotation.from_matrix(core.rotation.T @ pointed).as_rotvec(), core.target_center) + 1e-15)
        with patch.object(Encounter, "plume_mask", lambda self, center, predictive=True: np.zeros(len(self.duty), bool)):
            self.assertEqual(core.brakeable_rate(np.asarray(small), core.target_center), 0.0)
            core.guidance(environment())
            self.assertEqual(np.linalg.norm(core.last_forces["commanded_angular_velocity_body_rad_s"]), 0.0)

    def test_saturation_and_fuel_never_produce_negative_mass(self):
        core = self.core
        core.fuel = 1e-10
        core.next_control = 1e10
        core.pending = [(0, np.ones(len(core.duty)))]
        core.credit[:] = 1
        before = core.fuel
        result = core.advance(environment(0.01))
        self.assertEqual(result["resources"]["propellant_kg"], 0)
        self.assertEqual(result["status"], "failed")
        self.assertAlmostEqual(result["actuators"]["fuel_consumed_kg"], before, places=20)
        self.assertTrue(all(0 <= x <= 1 for x in result["actuators"]["thruster_fraction"]))

    def test_collision_and_changed_inputs_reject(self):
        for mutation in ("branch", "geometry", "epoch"):
            item = environment(0.1)
            if mutation == "branch":
                item["branch"] = "changed"
            if mutation == "geometry":
                item["target"]["bounds_body_m"][0][0] -= 1
            if mutation == "epoch":
                item["et"] = 6
            with self.assertRaises(ValueError):
                self.core.advance(item)
        self.core.relative = np.array([1.0, 0.0, 0.0])
        with self.assertRaisesRegex(RuntimeError, "collision"):
            self.core.advance(environment(0.1))

    def test_swept_guard_finds_crossing_missed_by_endpoint_distance(self):
        self.assertGreater(np.linalg.norm([-5, 0, 0]) - 1, 0)
        self.assertGreater(np.linalg.norm([5, 0, 0]) - 1, 0)
        self.assertLess(swept_clearance([-5, 0, 0], [5, 0, 0], 1, 0), 0)
        self.assertEqual(swept_clearance([-5, 2, 0], [5, 2, 0], 1, 0), 1)
        self.assertLess(swept_clearance([-5, 2, 0], [5, 2, 0], 1, 2), 0)

    def test_service_preserves_world_on_failed_interval_and_input_aliases(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as tmp:
            service = EncounterService(self.engineering, self.config, Path(tmp) / "run")
            try:
                initial = service.initialize(environment()).result()
                original = copy.deepcopy(initial)
                item = environment(0.1)
                item["branch"] = "wrong"
                with self.assertRaises(ValueError):
                    service.request_advance(item).result()
                self.assertEqual(service.state(), original)
                self.assertTrue(list((Path(tmp) / "run").glob("*.failure.json")))
                result = service.request_advance(environment(0.1)).result()
                result["state"][0] = 0
                self.assertNotEqual(service.state()["state"][0], 0)
                self.assertEqual(service.state()["et"], 0.1)
                self.assertEqual(json.loads((Path(tmp) / "run/latest.json").read_text())["et"], 0.1)
                with self.assertRaises(RuntimeError):
                    service.initialize(environment()).result()
            finally:
                service.close().result()

    def test_checkpoint_resume_is_exact_and_rejects_internal_tampering(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as tmp:
            first = EncounterService(self.engineering, self.config, Path(tmp) / "first")
            second = EncounterService(self.engineering, self.config, Path(tmp) / "second")
            try:
                first.initialize(environment()).result()
                first.request_advance(environment(0.1)).result()
                latest = json.loads((Path(tmp) / "first/latest.json").read_text())
                checkpoint = Path(tmp) / "first" / (latest["id"] + ".checkpoint.json")
                self.assertEqual(second.resume(checkpoint).result(), first.state())
                self.assertEqual(first.request_advance(environment(0.2)).result(), second.request_advance(environment(0.2)).result())
                data = json.loads(checkpoint.read_text())
                data["core"]["credit"][0] += 1
                changed = Path(tmp) / "changed.json"
                changed.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "internal state"):
                    second.resume(changed)
            finally:
                first.close().result()
                second.close().result()

    def test_worker_single_owner_input_copy_and_busy_barrier(self):
        # the barrier is observed by patching the advance this process runs, so the service integrates here rather than in its solver child
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as tmp, patch.dict(os.environ, {"OBS_ENCOUNTER_SOLVER_PROCESS": "0"}):
            service = EncounterService(self.engineering, self.config, Path(tmp) / "worker")
            entered = threading.Event()
            release = threading.Event()
            threads = []
            original = Encounter.advance

            def delayed(core, item):
                threads.append(threading.get_ident())
                entered.set()
                release.wait()
                return original(core, item)

            try:
                initial = service.initialize(environment()).result()
                item = environment(0.1)
                with patch.object(Encounter, "advance", delayed):
                    future = service.request_advance(item)
                    entered.wait()
                    item["branch"] = "mutated outside worker"
                    self.assertEqual(service.state(), initial)
                    self.assertTrue(service.busy)
                    with self.assertRaisesRegex(RuntimeError, "pending"):
                        service.request_advance(environment(0.2))
                    release.set()
                    self.assertEqual(future.result()["et"], 0.1)
                self.assertNotEqual(threads, [threading.get_ident()])
            finally:
                release.set()
                closing = service.close()
                self.assertIs(closing, service.close())
                closing.result()
                self.assertIs(closing, service.close())

    def test_harmonic_source_is_verified_and_own_field_is_added(self):
        field = {
            "attempt_root": str(ATTEMPT),
            "degree": 2,
            "metadata_sha256": sha256(ATTEMPT / "inputs/gravity/egm96.json"),
            "coefficients_sha256": sha256(ATTEMPT / "inputs/gravity/egm96_coefficients.npy"),
            "earth_state": [149597870700.0 - 1.5e9, 0, 0, 0, 0, 0],
            "body_to_inertial": np.eye(3).tolist(),
        }
        left, right = environment(), environment(0.01)
        left["earth_harmonics"] = field
        right["earth_harmonics"] = copy.deepcopy(field)
        core = Encounter(self.engineering, self.config, left)
        core.status = "complete"
        result = core.advance(right)
        self.assertGreater(np.linalg.norm(result["actuators"]["earth_nonspherical_acceleration_m_s2"]), 0)
        left["earth_harmonics"]["metadata_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source pin"):
            Encounter(self.engineering, self.config, left)

    def test_approach_accelerates_from_rest_only_with_finite_actuation(self):
        start = self.core.state()
        duration = float(os.environ.get("OBS_ENCOUNTER_TEST_APPROACH_S", "60"))
        interval = self.core.p["maximum_environment_interval_s"]
        et = 0.0
        while et < duration:
            et = min(duration, et + interval)
            result = self.core.advance(environment(et))
        self.assertEqual(result["status"], "running")
        self.assertEqual(result["phase"], "approach")
        self.assertLess(result["safety"]["surface_clearance_bound_m"], start["safety"]["surface_clearance_bound_m"])
        self.assertLess(result["resources"]["propellant_kg"], start["resources"]["propellant_kg"])
        self.assertLess(result["evidence"]["maximum_relative_speed_m_s"], self.core.p["maximum_relative_speed_m_s"])
        self.assertGreater(result["evidence"]["minimum_swept_origin_clearance_m"], self.core.p["minimum_surface_clearance_m"])

    def test_midpoint_converges_against_independent_central_gravity_solver(self):
        left = environment()
        left["target"]["state"] = [10000.0, 0, 0, 0, 0, 0]
        left["target"]["non_gravity_acceleration_m_s2"] = [100.0, 0, 0]
        left["gravitating_bodies"][0].update(gm_m3_s2=1e10, radius_m=1.0)
        right = copy.deepcopy(left)
        right["et"] = 0.1
        errors = []
        for step in (0.01, 0.005):
            core = Encounter(self.engineering, self.config, left)
            core.status = "complete"
            core.p["integration_step_s"] = step
            core.p["srp_reflectivity"] = 0
            initial = np.r_[np.array(left["target"]["state"][:3]) + core.relative, core.velocity]

            def rhs(t, y):
                return np.r_[y[3:], -1e10 * y[:3] / np.linalg.norm(y[:3]) ** 3]

            independent = solve_ivp(rhs, [0, 0.1], initial, method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
            result = core.advance(right)
            errors.append(np.linalg.norm(np.array(result["com_state"]) - independent))
        self.assertGreater(errors[0] / errors[1], 3.8)
        self.assertLess(errors[0] / errors[1], 4.2)

    def test_cached_mass_and_vector_wrench_match_full_component_aggregation(self):
        for fuel in np.linspace(0, self.engineering["propulsion"]["initial_propellant_kg"], 9):
            actual = self.core.mass_for_fuel(fuel)
            expected = mass_properties(self.engineering, float(fuel))
            for key in ("mass_kg", "center_of_mass_body_m", "inertia_com_body_kg_m2"):
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(
                self.core.wrench(actual["center_of_mass_body_m"]), wrench_matrix(self.engineering, actual["center_of_mass_body_m"]), rtol=0, atol=0
            )

    def test_maneuver_attitude_retains_bounded_plume_safe_braking_authority(self):
        core = self.core
        center = core.target_center
        outward = core.radial
        core.relative = center + outward * (core.target_radius + core.inspector_radius + core.p["survey_surface_clearance_m"])
        core.rotation = pointing(-outward, core.basis[:, 2]) @ core.maneuver_rotation
        enabled = core.plume_mask(center)
        matrix = core.wrench(core.mass["center_of_mass_body_m"])[:, enabled]
        force = core.engineering["propulsion"]["nominal_thrust_n"] * core.p["braking_acceleration_fraction"]
        demand = np.r_[core.rotation.T @ (outward * force), np.zeros(3)]
        answer = linprog(np.ones(matrix.shape[1]), A_eq=matrix, b_eq=demand, bounds=(0, core.engineering["propulsion"]["nominal_thrust_n"]), method="highs")
        self.assertTrue(answer.success, answer.message)
        np.testing.assert_allclose(matrix @ answer.x, demand, atol=1e-10)
        for row, flag in zip(core.engineering["propulsion"]["thrusters"], enabled, strict=False):
            if flag:
                point = core.relative + core.rotation @ (np.array(row["position_body_m"]) - core.mass["center_of_mass_body_m"])
                direction = center - point
                direction /= np.linalg.norm(direction)
                angle = np.degrees(np.arccos(np.clip((core.rotation @ row["exhaust_direction_body"]) @ direction, -1, 1)))
                self.assertGreater(angle, core.engineering["propulsion"]["plume_half_angle_deg"]["value"])

    def test_receipt_auditor_counts_camera_time_and_rejects_tampering_and_step_gaps(self):
        from observatory.encounter_validation import audit_trial

        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as tmp:
            root = Path(tmp)
            trial = root / "trial"
            trial.mkdir()
            atomic_json(trial / "inputs.json", {"configuration": self.config})
            service = EncounterService(self.engineering, self.config, trial / "intervals")
            try:
                service.initialize(environment()).result()
                service.request_advance(environment(0.1)).result()
                service.request_advance(environment(0.2)).result()
            finally:
                service.close().result()
            atomic_json(trial / "result.json", {"qualification": "test fixture; no full encounter completion claim"})
            result = audit_trial(trial, root / "audit")
            self.assertEqual(result["step_count"], 20)
            self.assertAlmostEqual(result["physical_duration_s"], 0.2)
            self.assertAlmostEqual(result["phase_durations"]["approach"]["camera_valid_s"], 0.2)
            self.assertEqual(result["final_status"], "running")
            self.assertEqual(result["status"], "verified")
            self.assertLess(result["fuel_balance_error_kg"], 1e-12)
            checkpoint_path = max((trial / "intervals").glob("*.checkpoint.json"), key=lambda p: json.loads(p.read_text())["core"]["step_id"])
            checkpoint = json.loads(checkpoint_path.read_text())
            receipt_path = Path(checkpoint["receipt"])
            raw = receipt_path.read_text()
            record = json.loads(raw)
            record["physics_steps"][0]["step_id"] += 1
            atomic_json(receipt_path, record)
            with self.assertRaisesRegex(ValueError, "receipt hash"):
                audit_trial(trial, root / "hash_rejection")
            checkpoint["receipt_sha256"] = sha256(receipt_path)
            atomic_json(checkpoint_path, checkpoint)
            with self.assertRaisesRegex(ValueError, "gap, duplicate"):
                audit_trial(trial, root / "gap_rejection")
            record = json.loads(raw)
            record["physics_steps"][0]["safety"]["camera_valid"] = False
            atomic_json(receipt_path, record)
            checkpoint["receipt_sha256"] = sha256(receipt_path)
            atomic_json(checkpoint_path, checkpoint)
            with self.assertRaisesRegex(ValueError, "camera-valid"):
                audit_trial(trial, root / "camera_rejection")


if __name__ == "__main__":
    unittest.main()
