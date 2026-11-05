"""Operator flight and wing commands of VERITAS H: the array law per wing, and the proximity controller flying commanded waypoints and pointings inside its keep-out."""

import copy
import importlib.util
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from observatory.array_drive import (
    array_illumination,
    closed_angle,
    commanded_illumination,
    validated_wing_commands,
    wing_drive_angle,
    wing_normal_body,
    wing_travel,
)

STUDY = Path(__file__).resolve().parents[2]
LIMIT = math.radians(80.0)


class WingCommandLawTests(unittest.TestCase):
    def test_closed_wings_fold_aft_and_their_travel_holds_both_the_tracking_authority_and_the_fold(self):
        self.assertAlmostEqual(closed_angle("Left"), math.pi / 2)
        self.assertAlmostEqual(closed_angle("Right"), -math.pi / 2)
        # folded aft, the front face of each wing looks outboard
        np.testing.assert_allclose(wing_normal_body(closed_angle("Left")), [-1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(wing_normal_body(closed_angle("Right")), [1.0, 0.0, 0.0], atol=1e-12)
        self.assertEqual(wing_travel("Left", LIMIT), (-LIMIT, math.pi / 2))
        self.assertEqual(wing_travel("Right", LIMIT), (-math.pi / 2, LIMIT))

    def test_tracking_commands_reproduce_the_drive_law_exactly(self):
        sun = np.array([0.3, 0.8, 0.52]) / np.linalg.norm([0.3, 0.8, 0.52])
        law = array_illumination(sun, wing_drive_angle(sun, LIMIT), 0.3, 2, 0.2304, 2)
        tracked = commanded_illumination(sun, {}, LIMIT, 0.3, 0.2304, 2)
        for key in ("wing_angle_rad", "wing_cosine", "rear_cosine", "wing_area_m2", "rear_area_m2", "total_area_m2"):
            self.assertAlmostEqual(tracked[key], law[key], places=12, msg=key)

    def test_a_closed_wing_is_lit_only_on_its_outboard_face(self):
        outboard_left = np.array([-1.0, 0.0, 0.0])
        commands = {"Left": {"mode": "closed", "angle_rad": 0.0}, "Right": {"mode": "closed", "angle_rad": 0.0}}
        lit = commanded_illumination(outboard_left, commands, LIMIT, 0.3, 0.2304, 2)
        self.assertAlmostEqual(lit["wings"]["Left"]["cosine"], 1.0)
        self.assertAlmostEqual(lit["wings"]["Right"]["cosine"], 0.0)
        self.assertAlmostEqual(lit["wing_area_m2"], 0.3)
        # a Sun straight ahead grazes both folded wings
        ahead = commanded_illumination(np.array([0.0, 1.0, 0.0]), commands, LIMIT, 0.3, 0.2304, 2)
        self.assertAlmostEqual(ahead["wing_area_m2"], 0.0, places=12)

    def test_held_angles_outside_the_travel_and_unknown_wings_or_modes_are_refused(self):
        self.assertEqual(validated_wing_commands({"Left": {"mode": "hold", "angle_rad": 1.5}}, LIMIT)["Left"]["angle_rad"], 1.5)
        with self.assertRaisesRegex(ValueError, "outside its travel"):
            validated_wing_commands({"Right": {"mode": "hold", "angle_rad": 1.5}}, LIMIT)
        with self.assertRaisesRegex(ValueError, "unknown solar wing"):
            validated_wing_commands({"Top": {"mode": "track"}}, LIMIT)
        with self.assertRaisesRegex(ValueError, "mode must be one of"):
            validated_wing_commands({"Left": {"mode": "stowed"}}, LIMIT)


ATTEMPT = Path(os.environ["OBS_ATTEMPT"]) if os.environ.get("OBS_ATTEMPT") else None


@unittest.skipUnless(ATTEMPT, "OBS_ATTEMPT names the attempt whose retained VERITAS engineering these tests fly")
class OperatorFlightTests(unittest.TestCase):
    def setUp(self):
        from test_encounter import environment

        from observatory.cli.data.prepare_veritas_adapter import current_adapter
        from observatory.encounter import Encounter

        self.environment = environment
        self.engineering = json.loads(Path(current_adapter(ATTEMPT)["engineering"]).read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        self.core = Encounter(self.engineering, self.config, environment())

    def clearance(self, core, waypoint_body):
        center = np.asarray(core.environment["target"]["body_to_inertial"]) @ core.target_center
        return (
            float(np.linalg.norm(np.asarray(core.environment["target"]["body_to_inertial"]) @ waypoint_body - center))
            - core.target_radius
            - core.inspector_radius
        )

    def test_hold_enters_operator_flight_where_the_vehicle_is_and_resume_hands_it_back(self):
        start = self.core.phase
        self.core.operator_command({"kind": "hold"})
        self.assertEqual(self.core.phase, "operator")
        np.testing.assert_allclose(self.core.operator_waypoint_body, self.core.relative)
        self.assertEqual(self.core.state()["operator"]["resume_phase"], start)
        self.core.operator_command({"kind": "resume"})
        self.assertEqual(self.core.phase, "approach")
        self.assertIsNone(self.core.operator_waypoint_body)
        with self.assertRaisesRegex(ValueError, "resume applies to operator flight"):
            self.core.operator_command({"kind": "resume"})

    def test_a_move_steps_the_waypoint_along_the_body_axis_and_a_move_inside_the_survey_ring_changes_nothing(self):
        self.core.operator_command({"kind": "hold"})
        before = np.array(self.core.operator_waypoint_body)
        # forward is the boresight, which looks at the target: one metre closer
        self.core.operator_command({"kind": "move", "delta_body_m": [0.0, 1.0, 0.0]})
        np.testing.assert_allclose(self.core.operator_waypoint_body - before, self.core.rotation @ [0.0, 1.0, 0.0], atol=1e-12)
        low, high = self.core.operator_clearance_range()
        present = self.clearance(self.core, self.core.operator_waypoint_body)
        saved = copy.deepcopy(self.core.__dict__.get("operator_waypoint_body"))
        events = len(self.core.event_log)
        with self.assertRaisesRegex(ValueError, "operator flight stays between the survey ring"):
            self.core.operator_command({"kind": "move", "delta_body_m": [0.0, present - low + 1.0, 0.0]})
        np.testing.assert_array_equal(self.core.operator_waypoint_body, saved)
        self.assertEqual(len(self.core.event_log), events)
        self.assertLess(low, high)

    def test_a_turn_moves_the_commanded_attitude_and_look_restores_the_target_pointing(self):
        self.core.operator_command({"kind": "turn", "rotation_body_rad": [0.0, 0.0, math.radians(20.0)]})
        self.assertEqual(self.core.phase, "operator")
        self.assertAlmostEqual(np.linalg.norm(self.core.state()["operator"]["attitude_offset_rotvec_rad"]), math.radians(20.0), places=12)
        self.core.operator_command({"kind": "look"})
        np.testing.assert_allclose(self.core.operator_attitude_offset, np.eye(3), atol=1e-12)

    def place(self, core, clearance_m):
        """Put the vehicle on its present bearing at a given surface clearance."""
        center = np.asarray(core.environment["target"]["body_to_inertial"]) @ core.target_center
        bearing = (core.relative - center) / np.linalg.norm(core.relative - center)
        core.relative = center + bearing * (core.target_radius + core.inspector_radius + clearance_m)

    def test_look_turn_and_hold_just_inside_the_survey_ring_are_accepted_and_an_inward_move_is_still_refused(self):
        low, _ = self.core.operator_clearance_range()
        for kind, extra in (("look", {}), ("turn", {"rotation_body_rad": [0.0, 0.0, math.radians(5.0)]}), ("hold", {})):
            core = copy.deepcopy(self.core)
            self.place(core, low - 0.03)
            core.operator_command({"kind": kind, **extra})
            self.assertEqual(core.phase, "operator", kind)
            # once in operator flight the same command again is accepted too
            core.operator_command({"kind": kind, **extra})
            events = len(core.event_log)
            with self.assertRaisesRegex(ValueError, "operator flight stays between the survey ring"):
                core.operator_command({"kind": "move", "delta_body_m": [0.0, 1.0, 0.0]})
            self.assertEqual(len(core.event_log), events)

    def test_re_pointing_is_never_refused_by_round_off_under_any_target_attitude(self):
        from scipy.spatial.transform import Rotation

        low, _ = self.core.operator_clearance_range()
        rotations = Rotation.random(int(os.environ.get("OBS_TEST_ROUNDOFF_CASES", "500")), random_state=int(os.environ.get("OBS_SEED", "50"))).as_matrix()
        for rotation in rotations:
            core = copy.deepcopy(self.core)
            core.environment["target"]["body_to_inertial"] = rotation.tolist()
            # on the ring to the last bit, where a round trip through the target frame can land a few ulp deeper
            self.place(core, low - np.finfo(float).eps * 64)
            core.operator_command({"kind": "look"})
            self.assertEqual(core.phase, "operator")

    def test_a_logged_look_at_the_ring_edge_replays_to_the_same_command_state(self):
        from dtlib.fault_episodes_v2 import reapply_operator

        low, _ = self.core.operator_clearance_range()
        core = copy.deepcopy(self.core)
        self.place(core, low - 0.03)
        replay = copy.deepcopy(core)
        core.operator_command({"kind": "look"})
        event = core.event_log[-1]
        self.assertEqual(sorted(event), ["attitude_offset_rotvec_rad", "et", "event", "surface_clearance_m", "waypoint_target_body_m"])
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as tmp:
            checkpoint = Path(tmp) / "checkpoint.json"
            checkpoint.write_text(json.dumps({"core": {"event_log": [event]}}))
            applied = reapply_operator(replay, {"checkpoint": checkpoint}, 1e-6)
        self.assertEqual([row["event"] for row in applied], ["operator_look"])
        self.assertEqual((replay.phase, replay.operator_resume_phase), (core.phase, core.operator_resume_phase))
        np.testing.assert_array_equal(replay.operator_waypoint_body, core.operator_waypoint_body)
        np.testing.assert_allclose(replay.operator_attitude_offset, core.operator_attitude_offset, atol=1e-12)

    def tracked_point(self, core, fraction):
        """A point of the target box between its centre and a corner, in the target body frame."""
        box = np.asarray(core.target_box)
        return (box.mean(axis=0) + fraction * (box[1] - box.mean(axis=0))).tolist()

    def test_a_track_keeps_the_phase_logs_its_command_and_off_returns_to_the_centroid_law(self):
        start = self.core.phase
        self.core.operator_command({"kind": "track", "mode": "manual", "sensor": "ZoomLWIR", "point_body_m": self.tracked_point(self.core, 0.3), "area": "secondary_mirror"})
        self.assertEqual(self.core.phase, start)
        self.assertEqual(self.core.event_log[-1]["event"], "operator_track")
        self.assertEqual(self.core.state()["tracking"]["track"]["sensor"], "ZoomLWIR")
        with self.assertRaisesRegex(ValueError, "is not mounted"):
            self.core.operator_command({"kind": "track", "mode": "manual", "sensor": "Periscope", "point_body_m": self.tracked_point(self.core, 0.0)})
        self.core.operator_command({"kind": "track", "mode": "off"})
        self.assertIsNone(self.core.track)
        self.core.guidance(self.core.environment)
        self.assertIsNone(self.core.state()["tracking"]["status"])

    def test_the_approach_keeps_its_maneuver_attitude_under_a_track_and_reports_the_hold(self):
        core = copy.deepcopy(self.core)
        self.assertEqual(core.phase, "approach")
        core.operator_command({"kind": "track", "mode": "auto", "sensor": "PortNavigation", "point_body_m": self.tracked_point(core, 0.0)})
        core.guidance(core.environment)
        self.assertTrue(core.maneuver_attitude)
        self.assertEqual(core.track_status["held"], "maneuver")

    def test_tracking_turns_the_chosen_sensor_onto_the_point_and_the_error_falls(self):
        from observatory import encounter

        core = copy.deepcopy(self.core)
        # held station under operator flight the tracker owns the attitude, as it does on the survey ring
        core.operator_command({"kind": "hold"})
        core.operator_command({"kind": "track", "mode": "manual", "sensor": "PortTelephoto", "point_body_m": self.tracked_point(core, 0.5), "area": "test"})
        core.guidance(core.environment)
        first = core.track_status["error_deg"]
        self.assertGreater(first, 0.0)
        errors = []
        for index in range(1, int(os.environ.get("OBS_TEST_TRACK_INTERVALS", "12")) + 1):
            core.advance(self.environment(5.0 * index))
            errors.append(core.track_status["error_deg"])
        self.assertEqual(core.status, "running")
        self.assertLess(min(errors), first)
        self.assertIn(encounter.LAST_INTEGRATION["kernel"], ("numba", "python"))
        # the status the Director shows is the solver's own record of the sensor it holds
        self.assertEqual(core.state()["tracking"]["status"]["sensor"], "PortTelephoto")

    def test_an_acquisition_is_a_rate_capped_slew_the_loop_follows_without_ringing(self):
        core = copy.deepcopy(self.core)
        core.operator_command({"kind": "hold"})
        core.operator_command({"kind": "track", "mode": "manual", "sensor": "PortTelephoto", "point_body_m": self.tracked_point(core, 0.8), "area": "test"})
        core.guidance(core.environment)
        status = dict(core.track_status)
        self.assertTrue(status["slewing"])
        self.assertGreater(status["slew_angle_deg"], 1.0)
        cap = float(os.environ.get("OBS_TRACK_SLEW_RATE_RAD_S", "0.0015"))
        self.assertAlmostEqual(status["slew_end_et"] - status["slew_started_et"], 1.5 * math.radians(status["slew_angle_deg"]) / cap, places=6)
        settle = float(os.environ.get("OBS_TRACK_SETTLE_S", "60"))
        after, rates, index = [], [], 0
        while core.et < status["slew_end_et"] + settle:
            index += 1
            core.advance(self.environment(5.0 * index))
            # every interval receipt and checkpoint is strict JSON; a NumPy scalar in the tracking status halts the live runtime
            json.dumps(core.state(), allow_nan=False)
            rates.append(float(np.linalg.norm(core.omega)))
            if not core.track_status["slewing"]:
                after.append(core.track_status["error_px"])
        self.assertEqual(core.status, "running")
        self.assertFalse(core.track_status["slewing"])
        # the loop follows the shaped turn: its body rate stays near the cap, and from the reported end of the turn the point never leaves the acceptance limit
        from observatory.tracking import sensor_mounts

        mount = sensor_mounts(self.engineering)["PortTelephoto"]
        limit = float(os.environ.get("OBS_TRACK_MAX_FIELD_FRACTION", "0.5")) * min(mount["half_fov_rad"]) / mount["ifov_rad"]
        self.assertLess(max(rates), float(os.environ.get("OBS_TEST_SLEW_RATE_MARGIN", "1.25")) * cap)
        self.assertLess(max(after), limit)

    def test_a_held_track_gives_the_attitude_torque_priority_over_a_translation_it_cannot_meet(self):
        core = copy.deepcopy(self.core)
        center = np.asarray(core.environment["target"]["body_to_inertial"]) @ core.target_center
        outward = (core.relative - center) / np.linalg.norm(core.relative - center)
        side = np.cross(outward, [0.0, 0.0, 1.0])
        # a sideways burn the thrusters cannot meet in full, with a turn the attitude loop asks for
        acceleration, torque = side / np.linalg.norm(side) * 0.002, np.array([0.01, 0.0, 0.0])

        def residual(reference):
            trial = copy.deepcopy(core)
            trial.track_reference = reference
            trial.allocate(trial.environment, acceleration, torque, center)
            return np.asarray(trial.last_forces["allocation_residual"])

        free, held = residual(None), residual({"et": core.et, "rotation": core.rotation.tolist(), "key": ["PortTelephoto", 0.0, 0.0, 0.0]})
        # the torque shortfall shrinks severalfold while the translation gives up almost nothing
        self.assertLess(np.linalg.norm(held[3:]), 0.25 * np.linalg.norm(free[3:]))
        self.assertLess(np.linalg.norm(held[:3]) - np.linalg.norm(free[:3]), 0.01 * np.linalg.norm(free[:3]))

    def test_a_tracked_survey_past_the_deadband_takes_the_burn_and_its_state_stays_json(self):
        core = copy.deepcopy(self.core)
        center = np.asarray(core.environment["target"]["body_to_inertial"]) @ core.target_center
        radius = core.target_radius + core.inspector_radius + core.p["survey_surface_clearance_m"]
        bearing = (core.relative - center) / np.linalg.norm(core.relative - center)
        # deeper inside the ring than the deadband: the outward correction is no longer deferred
        core.phase, core.relative, core.velocity = "survey", center + bearing * (radius - 2.0 * float(os.environ.get("OBS_TRACK_RADIAL_DEADBAND_M", "1.0"))), np.zeros(3)
        core.operator_command({"kind": "track", "mode": "auto", "sensor": "PortTelephoto", "point_body_m": self.tracked_point(core, 0.0)})
        core.guidance(core.environment)
        self.assertIs(core.track_status["deferred_outward_push"], False)
        json.dumps(core.state(), allow_nan=False)

    def test_a_track_that_would_put_the_sun_in_the_sensor_holds_the_present_attitude(self):
        core = copy.deepcopy(self.core)
        center = np.asarray(core.environment["target"]["body_to_inertial"]) @ core.target_center
        # behind the target from the Sun, the boresight toward the target is the boresight toward the Sun
        core.relative = center - core.radial * (core.target_radius + core.inspector_radius + core.p["survey_surface_clearance_m"])
        core.rotation = np.asarray(core.rotation)
        core.operator_command({"kind": "track", "mode": "auto", "sensor": "UpperLWIR", "point_body_m": self.tracked_point(core, 0.0)})
        before = core.rotation.copy()
        pointed, held = core.pointed_attitude(core.environment, (core.relative - center) / np.linalg.norm(core.relative - center))
        self.assertTrue(held)
        self.assertEqual(core.track_status["held"], "sun")
        self.assertLess(core.track_status["commanded_sun_elongation_deg"], core.track_status["sun_exclusion_deg"])
        np.testing.assert_array_equal(pointed, before)

    @unittest.skipUnless(importlib.util.find_spec("numba"), "the compiled kernel needs numba in this interpreter; the live solver's interpreter carries it")
    def test_the_compiled_and_reference_integrators_fly_the_same_tracked_interval(self):
        from observatory import encounter

        results = {}
        for kernel in ("numba", "python"):
            core = copy.deepcopy(self.core)
            core.operator_command({"kind": "track", "mode": "manual", "sensor": "ZoomLWIR", "point_body_m": self.tracked_point(core, 0.4), "area": "test"})
            with patch.dict(os.environ, {"OBS_ENCOUNTER_KERNEL": kernel}):
                for index in range(1, 4):
                    core.advance(self.environment(5.0 * index))
            results[kernel] = (core.relative.copy(), core.rotation.copy(), core.track_status["error_deg"], encounter.LAST_INTEGRATION["kernel"])
        self.assertEqual((results["numba"][3], results["python"][3]), ("numba", "python"))
        tolerance = float(os.environ.get("OBS_TEST_KERNEL_PARITY_M", "1e-9"))
        np.testing.assert_allclose(results["numba"][0], results["python"][0], atol=tolerance)
        np.testing.assert_allclose(results["numba"][1], results["python"][1], atol=tolerance)
        self.assertAlmostEqual(results["numba"][2], results["python"][2], places=6)

    def test_a_checkpoint_written_before_tracking_restores_and_a_tracked_one_replays(self):
        from observatory.encounter import Encounter
        from observatory.encounter_service import plain

        core = copy.deepcopy(self.core)
        stored = plain({key: value for key, value in core.__dict__.items() if key not in ("interval_records", "earth_model", "track", "track_status")})
        restored = Encounter.restore(stored)
        self.assertIsNone(restored.track)
        core.operator_command({"kind": "track", "mode": "manual", "sensor": "ZoomLWIR", "point_body_m": self.tracked_point(core, 0.2), "area": "test"})
        stored = plain({key: value for key, value in core.__dict__.items() if key not in ("interval_records", "earth_model")})
        self.assertEqual(Encounter.restore(stored).track, core.track)
        from dtlib.fault_episodes_v2 import reapply_operator

        replay = copy.deepcopy(self.core)
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as tmp:
            checkpoint = Path(tmp) / "checkpoint.json"
            checkpoint.write_text(json.dumps({"core": {"event_log": [core.event_log[-1]]}}))
            reapply_operator(replay, {"checkpoint": checkpoint}, 1e-6)
        self.assertEqual(replay.track, core.track)

    def test_the_controller_flies_a_commanded_waypoint_in_the_reference_loop(self):
        self.core.operator_command({"kind": "hold"})
        self.core.operator_command({"kind": "move", "delta_body_m": [0.5, 0.0, 0.0]})
        goal = np.array(self.core.operator_waypoint_body)
        before = float(np.linalg.norm(goal - self.core.relative))
        fuel = self.core.fuel
        from observatory import encounter

        result = self.core.advance(self.environment(5.0))
        self.assertEqual(result["phase"], "operator")
        if encounter.LAST_INTEGRATION["kernel"] == "numba":
            self.assertEqual(encounter.LAST_INTEGRATION["fallback_reason"], "phase operator status running integrates in the reference loop")
        self.assertLess(float(np.linalg.norm(goal - self.core.relative)), before)
        self.assertLess(result["resources"]["propellant_kg"], fuel)
        self.assertGreater(result["safety"]["surface_clearance_bound_m"], result["safety"]["minimum_required_m"])
        self.assertEqual(result["status"], "running")

    def test_closed_wings_reach_the_power_model_and_all_tracking_leaves_no_command(self):
        self.core.operator_command({"kind": "arrays", "wings": {"Left": {"mode": "closed"}, "Right": {"mode": "closed"}}})
        self.assertEqual(sorted(self.core.array_commands), ["Left", "Right"])
        self.core.advance(self.environment(0.1))
        arrays = self.core.last_forces["solar_arrays"]
        self.assertTrue(arrays["commanded"])
        self.assertEqual({row["mode"] for row in arrays["wings"].values()}, {"closed"})
        self.core.operator_command({"kind": "arrays", "wings": {"Left": {"mode": "track"}, "Right": {"mode": "track"}}})
        self.assertEqual(self.core.array_commands, {})

    def test_lamps_switched_on_draw_their_electrical_input_from_the_battery(self):
        from observatory.encounter_runtime import physical_engineering

        each = self.core.lamp_power_each_w()
        self.assertEqual(each, self.engineering["geometry_provenance"]["power"]["floodlights"]["electrical_power_each_w"])
        self.assertGreater(each, 0.0)
        # the session hands the solver the physical engineering, which must still carry the lamps' input
        self.core.engineering = physical_engineering(self.engineering)
        self.assertEqual(self.core.lamp_power_each_w(), each)
        self.assertEqual(self.core.lamp_load_w(), 0.0)
        # below full charge, so an array surplus is not clipped at the capacity and the lamps' draw shows in the energy
        self.core.energy_j = 0.5 * self.core.p["battery_capacity_wh"] * 3600
        dark = copy.deepcopy(self.core)
        self.core.operator_command({"kind": "lamps", "lamps": {"LeftTop": True, "RightBottom": True}})
        self.assertEqual(self.core.state()["operator"]["lamps_on"], ["LeftTop", "RightBottom"])
        self.assertAlmostEqual(self.core.lamp_load_w(), 2 * each)
        lit_result, dark_result = self.core.advance(self.environment(0.1)), dark.advance(self.environment(0.1))
        steps = len(self.core.interval_records) or 1
        self.assertAlmostEqual(self.core.last_forces["lamp_load_w"], 2 * each)
        self.assertAlmostEqual(self.core.last_forces["load_power_w"] - dark.last_forces["load_power_w"], 2 * each, places=9)
        # the same interval with two lamps on leaves the battery lower by their energy over its duration
        spent = dark_result["resources"]["battery_energy_j"] - lit_result["resources"]["battery_energy_j"]
        self.assertAlmostEqual(spent, 2 * each * 0.1, delta=2 * each * 0.1 * 1e-6 + 1e-9 * steps)
        self.core.operator_command({"kind": "lamps", "lamps": {"LeftTop": False}})
        self.assertEqual(sorted(self.core.lamp_commands), ["RightBottom"])
        with self.assertRaisesRegex(ValueError, "maps lamp names to on or off"):
            self.core.operator_command({"kind": "lamps", "lamps": {"LeftTop": "on"}})
        # an aim update with the same lamps on moves the recorded beams without an operator event
        events = len(self.core.event_log)
        self.core.operator_command({"kind": "lamps", "lamps": {"LeftTop": False, "RightBottom": True}, "angles": {"RightBottom": {"pan_deg": 12.5, "tilt_deg": -4.0}, "LeftTop": {"pan_deg": 0.0, "tilt_deg": 0.0}}})
        self.assertEqual(len(self.core.event_log), events)
        self.assertEqual(self.core.state()["operator"]["lamp_angles"]["RightBottom"], {"pan_deg": 12.5, "tilt_deg": -4.0, "on": True})
        self.assertFalse(self.core.state()["operator"]["lamp_angles"]["LeftTop"]["on"])
        with self.assertRaisesRegex(ValueError, "lamp angles map lamp names to pan_deg and tilt_deg"):
            self.core.operator_command({"kind": "lamps", "lamps": {}, "angles": {"LeftTop": {"pan": 1.0}}})

    def test_the_service_queues_commands_for_the_next_interval_and_records_one_refused_at_apply_time(self):
        from observatory.encounter_service import EncounterService

        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as tmp, patch.dict(os.environ, {"OBS_ENCOUNTER_SOLVER_PROCESS": "0"}):
            service = EncounterService(self.engineering, self.config, Path(tmp) / "encounter")
            service.initialize(self.environment(), "JWST").result()
            accepted = service.command({"kind": "hold"})
            self.assertEqual((accepted["queued"], accepted["phase"]), (1, "operator"))
            self.assertEqual(service.state()["phase"], "approach")
            result = service.request_advance(self.environment(0.1)).result()
            self.assertEqual(result["phase"], "operator")
            self.assertTrue(any(row["event"] == "operator_hold" for row in result["events"]))
            # a queued move valid against the accepted state that the interval then finds out of range is refused on record, not fatal
            service.operator_commands.append({"kind": "move", "delta_body_m": [0.0, 1.0e6, 0.0]})
            result = service.request_advance(self.environment(0.2)).result()
            refused = [row for row in result["events"] if row["event"] == "operator_refused"]
            self.assertEqual([row["command"]["kind"] for row in refused], ["move"])
            self.assertEqual(result["status"], "running")
            service.close().result()


if __name__ == "__main__":
    unittest.main()
