"""Check conditional resource accounting without inventing a transfer trajectory."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from observatory.common import atomic_json, sha256
from observatory.state_provider import FRAME, STATE_SCHEMA, UNITS
from observatory.veritas_transfer import TransferCandidate, digest


class TransferResources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("OBS_TEST_VERITAS_ENGINEERING") or not os.environ.get("OBS_TEST_MICRO_PDF"):
            raise unittest.SkipTest("retained engineering and manufacturer source fixtures required")
        cls.specification = Path(__file__).resolve().parents[2] / "config/observatory/veritas_transfer_candidate.json"
        cls.candidate = TransferCandidate(cls.specification, os.environ["OBS_TEST_VERITAS_ENGINEERING"], os.environ["OBS_TEST_MICRO_PDF"])

    def schedule(self, mode="nominal", duration=3600.0, generation=150.0):
        return {
            "schema": "observatory-transfer-resource-schedule-v1",
            "qualification": "analytic component fixture only; no mission demand or validated power system",
            "power_system": {
                "basis": "explicit analytic power fixture",
                "supply_voltage_v": 28.0,
                "propulsion_bus_limit_w": 120.0,
                "battery_capacity_wh": 40.0,
                "battery_reserve_wh": 4.0,
                "battery_discharge_limit_w": 150.0,
                "battery_charge_limit_w": 50.0,
                "charge_efficiency": 0.9,
                "discharge_efficiency": 0.9,
            },
            "initial": {"battery_wh": 40.0, "main_propellant_kg": 1.25, "proximity_nitrogen_kg": 2.0, "lifetime_impulse_ns": 0.0},
            "segments": [
                {"duration_s": duration, "mode": mode, "generation_w": generation, "other_load_w": 20.0, "basis": "piecewise constant analytic input"}
            ],
        }

    def test_nominal_mass_flow_and_impulse_keep_integration_unaccepted(self):
        result = self.candidate.evaluate(self.schedule())
        row = result["rows"][0]
        self.assertTrue(result["resource_schedule_passed"])
        self.assertAlmostEqual(row["impulse_ns"], 3.6)
        self.assertAlmostEqual(row["fuel_consumed_kg"], 3.6 / (2700 * 9.80665))
        self.assertAlmostEqual(row["screened_mass_before_kg"] - row["screened_mass_after_kg"], row["fuel_consumed_kg"])
        self.assertEqual(result["unchanged_proximity_nitrogen_kg"], 2.0)
        self.assertFalse(result["integration_accepted"])
        self.assertIsNone(result["mission_feasible"])
        self.assertTrue(all(value is False for value in result["integration_gates"].values()))
        self.assertFalse(result["electrical_accommodation_test_passed"])

    def test_sustained_nominal_exhausts_usable_battery(self):
        result = self.candidate.evaluate(self.schedule(duration=3 * 3600.0, generation=114.324))
        self.assertFalse(result["resource_schedule_passed"])
        self.assertIn("battery_reserve", result["failures"][0]["reasons"])
        self.assertEqual(result["accepted_elapsed_s"], 0.0)
        self.assertEqual(result["last_accepted"]["battery_wh"], 40.0)

    def test_power_peak_rejected_even_when_energy_would_fit(self):
        schedule = self.schedule(duration=1.0, generation=0.0)
        schedule["power_system"]["battery_discharge_limit_w"] = 10.0
        result = self.candidate.evaluate(schedule)
        self.assertIn("battery_discharge_power", result["failures"][0]["reasons"])

    def test_battery_charge_rate_efficiency_and_curtailment(self):
        schedule = self.schedule(mode="off", duration=3600.0, generation=100.0)
        schedule["initial"]["battery_wh"] = 30.0
        result = self.candidate.evaluate(schedule)
        row = result["rows"][0]
        self.assertAlmostEqual(row["battery_after_wh"], 40.0)
        self.assertAlmostEqual(row["charge_input_w"], 10 / 0.9)
        self.assertAlmostEqual(row["curtailed_generation_w"], 80 - 10 / 0.9)

    def test_proven_capacity_saturation_has_exact_inventory(self):
        schedule = self.schedule(mode="standby_upper", duration=2592.0, generation=114.324 * 0.8)
        schedule["power_system"].update(charge_efficiency=1.0, discharge_efficiency=1.0)
        schedule["initial"]["battery_wh"] = 4.000000000000007
        result = self.candidate.evaluate(schedule)
        self.assertEqual(result["last_accepted"]["battery_wh"], schedule["power_system"]["battery_capacity_wh"])
        schedule["segments"][0]["duration_s"] = 2500.0
        shorter = self.candidate.evaluate(schedule)
        self.assertLess(shorter["last_accepted"]["battery_wh"], schedule["power_system"]["battery_capacity_wh"])

    def test_accommodation_is_contiguous_electrical_capability_not_thrust(self):
        schedule = self.schedule(mode="accommodation_test", duration=1200.0, generation=114.324)
        result = self.candidate.evaluate(schedule)
        self.assertTrue(result["electrical_accommodation_test_passed"])
        self.assertEqual(result["rows"][0]["impulse_ns"], 0.0)
        self.assertFalse(result["integration_accepted"])
        phase = copy.deepcopy(schedule["segments"][0])
        phase["duration_s"] = 600.0
        gap = {**phase, "mode": "off", "duration_s": 1.0}
        schedule["segments"] = [phase, gap, phase]
        self.assertFalse(self.candidate.evaluate(schedule)["electrical_accommodation_test_passed"])

    def test_lifetime_impulse_is_cumulative_and_precedes_tank_empty(self):
        schedule = self.schedule(duration=2000.0, generation=150.0)
        schedule["initial"]["lifetime_impulse_ns"] = 25999.0
        schedule["initial"]["main_propellant_kg"] = 1.25 - 25999.0 / (2700 * 9.80665)
        result = self.candidate.evaluate(schedule)
        self.assertFalse(result["resource_schedule_passed"])
        self.assertIn("lifetime_total_impulse", result["failures"][0]["reasons"])
        self.assertGreater(result["rows"][0]["main_propellant_after_kg"], 0.0)

    def test_split_burn_preserves_cumulative_resources(self):
        whole = self.candidate.evaluate(self.schedule(duration=3600.0, generation=130.0))
        split = self.schedule(duration=1800.0, generation=130.0)
        split["segments"] *= 2
        result = self.candidate.evaluate(split)
        for key, value in whole["last_accepted"].items():
            self.assertAlmostEqual(result["last_accepted"][key], value)
        self.assertEqual(result["rows"][0]["main_propellant_after_kg"], result["rows"][1]["main_propellant_before_kg"])
        self.assertEqual(result["rows"][0]["battery_after_wh"], result["rows"][1]["battery_before_wh"])

    def test_resumption_keeps_both_fuel_inventories(self):
        schedule = self.schedule(duration=100.0, generation=130.0)
        schedule["initial"]["proximity_nitrogen_kg"] = 1.0
        first = self.candidate.evaluate(schedule)
        schedule["initial"].update(first["last_accepted"])
        second = self.candidate.evaluate(schedule)
        self.assertEqual(first["rows"][-1]["screened_mass_after_kg"], second["rows"][0]["screened_mass_before_kg"])
        self.assertEqual(second["unchanged_proximity_nitrogen_kg"], 1.0)
        self.assertAlmostEqual(second["last_accepted"]["lifetime_impulse_ns"], 0.2)

    def test_bad_source_pin_and_unknown_gate_acceptance_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "spec.json"
            spec = json.loads(self.specification.read_text())
            spec["integration_gates"]["mount_and_clearance"] = True
            changed.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "integration gates"):
                TransferCandidate(changed, os.environ["OBS_TEST_VERITAS_ENGINEERING"], os.environ["OBS_TEST_MICRO_PDF"])
            spec["integration_gates"]["mount_and_clearance"] = False
            spec["source"]["sha256"] = "changed"
            changed.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "PDF identity"):
                TransferCandidate(changed, os.environ["OBS_TEST_VERITAS_ENGINEERING"], os.environ["OBS_TEST_MICRO_PDF"])

    def test_invalid_inputs_and_implicit_throttle_rejected(self):
        cases = [("mode", "throttle"), ("duration_s", float("nan")), ("duration_s", 0.0), ("generation_w", -1.0), ("other_load_w", True)]
        for key, value in cases:
            schedule = self.schedule()
            schedule["segments"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.candidate.evaluate(schedule)
        for key, value in [("supply_voltage_v", 12.0), ("propulsion_bus_limit_w", 110.0), ("charge_efficiency", 0.0)]:
            schedule = self.schedule()
            schedule["power_system"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.candidate.evaluate(schedule)
        schedule = self.schedule()
        schedule["initial"]["lifetime_impulse_ns"] = 1.0
        with self.assertRaisesRegex(ValueError, "fuel is incompatible"):
            self.candidate.evaluate(schedule)

    def test_effective_candidate_changes_are_rejected_before_evaluation(self):
        original_spec = copy.deepcopy(self.candidate.spec)
        original_engineering = copy.deepcopy(self.candidate.engineering)
        original_nitrogen = self.candidate.nitrogen
        try:
            self.candidate.spec["nominal"]["thrust_n"] *= 2.0
            with self.assertRaisesRegex(ValueError, "parsed source changed"):
                self.candidate.evaluate(self.schedule())
            self.candidate.spec = original_spec
            self.candidate.engineering["dry"]["mass_kg"] += 1.0
            with self.assertRaisesRegex(ValueError, "parsed source changed"):
                self.candidate.evaluate(self.schedule())
            self.candidate.engineering = original_engineering
            self.candidate.nitrogen += 1.0
            with self.assertRaisesRegex(ValueError, "derived mass changed"):
                self.candidate.evaluate(self.schedule())
        finally:
            self.candidate.spec = original_spec
            self.candidate.engineering = original_engineering
            self.candidate.nitrogen = original_nitrogen


class ChargeCoast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TransferResources.setUpClass.__func__(cls)

    schedule = TransferResources.schedule

    def request(self):
        schedule = self.schedule(duration=10800.0, generation=114.324)
        return {
            "schema": "observatory-charge-coast-request-v1",
            "qualification": "conditional component test only; no actual mission demand, mounting or EPS ratings",
            "power_system": schedule["power_system"],
            "initial": schedule["initial"],
            "requested_impulse_ns": self.candidate.spec["nominal"]["thrust_n"] * 10800.0,
            "environment": {
                "nominal_generation_w": 114.324,
                "standby_generation_w": 114.324,
                "nominal_other_load_w": 20.0,
                "standby_other_load_w": 20.0,
                "basis": "fixed favorable analytic generation assumption",
            },
            "policy": {
                "maximum_firing_duration_s": 3600.0,
                "battery_floor_wh": 4.0,
                "recharge_target_wh": 40.0,
                "basis": "explicit numerical scheduling policy, not thermal/restart qualification",
            },
        }

    def test_charging_closes_resource_deficit_without_inventing_throttle(self):
        request = self.request()
        result = self.candidate.plan_charge_coast(request)
        self.assertFalse(result["continuous_comparison"]["resource_schedule_passed"])
        self.assertTrue(result["resource_schedule_passed"])
        self.assertTrue(all(result["checks"].values()))
        self.assertAlmostEqual(result["achieved_impulse_ns"], request["requested_impulse_ns"])
        self.assertEqual(result["audit"]["last_accepted"]["battery_wh"], request["initial"]["battery_wh"])
        self.assertGreater(result["elapsed_s"], result["nominal_duration_s"])
        self.assertEqual({r["mode"] for r in result["schedule"]["segments"]}, {"nominal", "standby_upper"})
        self.assertFalse(result["integration_accepted"])
        self.assertIsNone(result["mission_feasible"])
        self.assertFalse(result["audit"]["electrical_accommodation_test_passed"])
        energy = sum(
            (row["charge_input_w"] * request["power_system"]["charge_efficiency"] - row["discharge_from_storage_w"]) * row["duration_s"] / 3600.0
            for row in result["audit"]["rows"]
        )
        self.assertAlmostEqual(energy, result["audit"]["last_accepted"]["battery_wh"] - request["initial"]["battery_wh"])

    def test_charging_initial_partial_battery_keeps_inventory(self):
        request = self.request()
        request["initial"].update(battery_wh=25.0, main_propellant_kg=1.2, proximity_nitrogen_kg=1.5, lifetime_impulse_ns=100.0)
        result = self.candidate.plan_charge_coast(request)
        self.assertTrue(result["resource_schedule_passed"])
        self.assertEqual(result["schedule"]["segments"][0]["mode"], "standby_upper")
        self.assertEqual(result["audit"]["unchanged_proximity_nitrogen_kg"], 1.5)
        self.assertAlmostEqual(result["audit"]["last_accepted"]["lifetime_impulse_ns"], 110.8)
        self.assertLess(result["audit"]["last_accepted"]["main_propellant_kg"], 1.2)

    def test_charger_limit_and_losses_reduce_duty_without_changing_thrust(self):
        request = self.request()
        first = self.candidate.plan_charge_coast(request)
        request["power_system"]["battery_charge_limit_w"] = 10.0
        second = self.candidate.plan_charge_coast(request)
        self.assertTrue(second["resource_schedule_passed"])
        self.assertLess(second["duty_fraction"], first["duty_fraction"])
        self.assertAlmostEqual(first["achieved_impulse_ns"], second["achieved_impulse_ns"])
        nominal = self.candidate.spec["nominal"]["thrust_n"]
        self.assertTrue(all(row["thrust_n"] in (0.0, nominal) for row in second["audit"]["rows"]))

    def test_reduced_generation_restores_exact_battery_capacity(self):
        request = self.request()
        request["environment"]["nominal_generation_w"] *= 0.8
        request["environment"]["standby_generation_w"] *= 0.8
        request["power_system"].update(charge_efficiency=1.0, discharge_efficiency=1.0)
        result = self.candidate.plan_charge_coast(request)
        self.assertTrue(result["resource_schedule_passed"])
        self.assertEqual(result["audit"]["last_accepted"]["battery_wh"], request["policy"]["recharge_target_wh"])

    def test_eclipse_and_no_recharge_are_retained_failures(self):
        request = self.request()
        request["environment"]["standby_generation_w"] = 0.0
        result = self.candidate.plan_charge_coast(request)
        self.assertFalse(result["resource_schedule_passed"])
        self.assertEqual(result["reason"], "standby_cannot_recharge")
        self.assertIsNone(result["schedule"])

    def test_peak_power_cannot_be_repaired_by_shorter_firings(self):
        request = self.request()
        request["power_system"]["battery_discharge_limit_w"] = 1.0
        result = self.candidate.plan_charge_coast(request)
        self.assertEqual(result["reason"], "battery_discharge_power")
        self.assertFalse(result["resource_schedule_passed"])

    def test_cumulative_impulse_and_fuel_limit_remain_hard(self):
        request = self.request()
        request["initial"]["lifetime_impulse_ns"] = 25999.0
        request["initial"]["main_propellant_kg"] = 1.25 - 25999.0 / (2700 * 9.80665)
        result = self.candidate.plan_charge_coast(request)
        self.assertEqual(result["reason"], "main_propellant_or_lifetime_impulse")
        self.assertFalse(result["resource_schedule_passed"])

    def test_battery_window_and_invalid_throttle_are_rejected(self):
        request = self.request()
        request["policy"]["battery_floor_wh"] = 3.0
        with self.assertRaisesRegex(ValueError, "battery bounds"):
            self.candidate.plan_charge_coast(request)
        request = self.request()
        request["environment"]["throttle_fraction"] = 0.5
        with self.assertRaises(ValueError):
            self.candidate.plan_charge_coast(request)

    def test_generation_sufficient_for_nominal_needs_no_charge_stop(self):
        request = self.request()
        request["environment"]["nominal_generation_w"] = 140.0
        request["environment"]["standby_generation_w"] = 0.0
        result = self.candidate.plan_charge_coast(request)
        self.assertTrue(result["resource_schedule_passed"])
        self.assertEqual(result["duty_fraction"], 1.0)


class DeliveryBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TransferResources.setUpClass.__func__(cls)

    schedule = TransferResources.schedule

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.schedule(duration=100.0, generation=130.0)
        self.input["initial"].update(main_propellant_kg=1.2, proximity_nitrogen_kg=1.5, battery_wh=25.0, lifetime_impulse_ns=100.0)
        self.packet = {
            "schema": STATE_SCHEMA,
            "provider": {"id": "analytic-source", "version": "fixture-v1", "session": "fixture", "lease_id": "retained-fixture"},
            "sequence": 3,
            "branch": "analytic-delivery",
            "state_kind": "propagated",
            "epoch": self.epoch(20.0),
            "frame": FRAME.copy(),
            "units": UNITS.copy(),
            "bodies": {
                "VERITAS": {
                    "active": True,
                    "position_m": [1.0e11, 2.0e10, 3.0e9],
                    "velocity_m_s": [1200.0, -24000.0, 300.0],
                    "body_to_inertial": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "angular_velocity_inertial_rad_s": [0.01, 0.02, 0.03],
                }
            },
            "frame_kinematics": {},
            "provenance": {"qualification": "analytic continuity fixture only; no ascent or mission source"},
        }
        self.packet["provenance"]["position_reference_points"] = {"VERITAS": "center_of_mass"}
        self.transfer = copy.deepcopy(self.packet)
        self.transfer["provider"]["id"] = "analytic-destination"
        self.transfer["branch"] = "analytic-transfer"
        self.configuration = {
            "launch": {"vehicle": "analytic fixture only", "upper_stage": "analytic stage only", "epoch": self.epoch(0.0)},
            "payload": "VERITAS",
            "qualification": "not a selected launch vehicle, epoch or flight mission",
        }
        self.receipt = {
            "schema": "observatory-upper-stage-delivery-v1",
            "status": "passed",
            "qualification": "analytic producer fixture; no ascent acceptance",
            "payload": "VERITAS",
            "launch": {**self.configuration["launch"], "configuration": self.write("configuration", self.configuration)},
            "packet": self.write("delivered", self.packet),
            "resources": copy.deepcopy(self.input["initial"]),
            "candidate": {key: self.candidate.identity[key] for key in ("specification_sha256", "base_engineering_sha256", "manufacturer_sha256")},
            "upper_stage_resources": {"dry_mass_kg": 12.0, "remaining_propellant_kg": 5.0},
            "separation_validation": None,
        }
        self.validation = {
            "schema": "observatory-separation-validation-v1",
            "status": "passed",
            "qualification": "analytic finite separation receipt fixture; no real source",
            "post_packet_sha256": self.receipt["packet"]["sha256"],
            "resources_sha256": digest(self.receipt["resources"]),
            "launch_configuration_sha256": self.receipt["launch"]["configuration"]["sha256"],
            "upper_stage_resources_sha256": digest(self.receipt["upper_stage_resources"]),
        }
        self.receipt["separation_validation"] = self.write("separation", self.validation)
        self.binding = {
            "schema": "observatory-delivery-boundary-v1",
            "qualification": "analytic component fixture only",
            "delivery_receipt": self.write("receipt", self.receipt),
            "transfer_packet": self.write("transfer", self.transfer),
            "schedule_sha256": digest(self.input),
        }

    def epoch(self, et):
        return {"tdb_et_s": et, "utc": f"analytic-clock-{et}", "time_scale": "TDB", "reference_epoch": "J2000"}

    def clock(self, text):
        return float(text.removeprefix("analytic-clock-"))

    def write(self, name, value):
        path = self.root / (name + ".json")
        atomic_json(path, value)
        return {"path": str(path), "sha256": sha256(path)}

    def audit(self):
        return self.candidate.audit_delivery(self.binding, self.input, self.clock)

    def update_receipt(self):
        self.binding["delivery_receipt"] = self.write("receipt", self.receipt)

    def test_exact_state_and_supplies_carry_without_stage_mass_or_mission_claim(self):
        before = copy.deepcopy(self.packet)
        result = self.audit()
        delivery = result["delivery_boundary"]
        self.assertTrue(delivery["continuity_passed"])
        self.assertEqual(delivery["initial_payload_resources"], self.input["initial"])
        self.assertEqual(delivery["upper_stage_resources_excluded"], self.receipt["upper_stage_resources"])
        self.assertEqual(result["rows"][0]["screened_mass_before_kg"], self.candidate.base_dry + 1.5 + 2.6 + 1.2)
        self.assertFalse(delivery["launch_implementation_accepted"])
        self.assertFalse(result["integration_accepted"])
        self.assertIsNone(result["mission_feasible"])
        self.assertEqual(self.packet, before)

    def test_six_state_attitude_angular_rate_and_epoch_changes_rejected(self):
        original = copy.deepcopy(self.transfer)
        for key in ("position_m", "velocity_m_s", "body_to_inertial", "angular_velocity_inertial_rad_s", "epoch"):
            with self.subTest(key=key):
                changed = copy.deepcopy(original)
                if key == "epoch":
                    changed["epoch"] = self.epoch(21.0)
                elif key == "body_to_inertial":
                    changed["bodies"]["VERITAS"][key] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
                else:
                    changed["bodies"]["VERITAS"][key][0] += 1.0
                self.binding["transfer_packet"] = self.write("transfer", changed)
                with self.assertRaises(ValueError):
                    self.audit()

    def test_resource_reset_or_schedule_substitution_rejected(self):
        original = copy.deepcopy(self.input)
        for key in original["initial"]:
            with self.subTest(key=key):
                self.input = copy.deepcopy(original)
                self.input["initial"][key] += 1.0
                self.binding["schedule_sha256"] = digest(self.input)
                with self.assertRaisesRegex(ValueError, "propellant, battery or cumulative"):
                    self.audit()
        self.input = original
        self.binding["schedule_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "different transfer schedule"):
            self.audit()

    def test_failed_or_unbound_separation_and_changed_payload_candidate_rejected(self):
        original = copy.deepcopy(self.validation)
        for key, value in [
            ("status", "failed"),
            ("post_packet_sha256", "wrong"),
            ("resources_sha256", "wrong"),
            ("upper_stage_resources_sha256", "wrong"),
            ("launch_configuration_sha256", "wrong"),
        ]:
            with self.subTest(key=key):
                changed = copy.deepcopy(original)
                changed[key] = value
                self.receipt["separation_validation"] = self.write("separation", changed)
                self.update_receipt()
                with self.assertRaises(ValueError):
                    self.audit()
        self.receipt["separation_validation"] = self.write("separation", original)
        self.receipt["candidate"]["specification_sha256"] = "different"
        self.update_receipt()
        with self.assertRaisesRegex(ValueError, "candidate differs"):
            self.audit()

    def test_modified_source_bytes_and_failed_producer_rejected(self):
        path = Path(self.receipt["packet"]["path"])
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "source identity"):
            self.audit()
        self.receipt["packet"] = self.write("delivered", self.packet)
        self.receipt["status"] = "failed"
        self.update_receipt()
        with self.assertRaisesRegex(ValueError, "passed qualified"):
            self.audit()

    def test_missing_vehicle_wrong_frame_and_reference_replay_rejected(self):
        self.receipt["launch"]["vehicle"] = ""
        self.update_receipt()
        with self.assertRaisesRegex(ValueError, "vehicle and upper-stage"):
            self.audit()
        self.receipt["launch"]["vehicle"] = self.configuration["launch"]["vehicle"]
        self.update_receipt()
        for mutate in (
            lambda p: p["frame"].update(origin="Earth"),
            lambda p: p.update(state_kind="reference"),
            lambda p: p["bodies"]["VERITAS"].update(active=False),
            lambda p: p["provenance"].pop("position_reference_points"),
        ):
            changed = copy.deepcopy(self.transfer)
            mutate(changed)
            self.binding["transfer_packet"] = self.write("transfer", changed)
            with self.assertRaises(ValueError):
                self.audit()

    def test_equal_endpoints_do_not_override_resource_screen_failure(self):
        self.input["segments"][0]["duration_s"] = 3 * 3600.0
        self.input["segments"][0]["generation_w"] = 0.0
        self.binding["schedule_sha256"] = digest(self.input)
        result = self.audit()
        self.assertTrue(result["delivery_boundary"]["continuity_passed"])
        self.assertFalse(result["resource_schedule_passed"])
        self.assertFalse(result["integration_accepted"])
        self.assertEqual(result["accepted_elapsed_s"], 0.0)

    def test_launch_epoch_cannot_follow_delivery_or_have_invalid_clock(self):
        for et in (30.0, float("nan")):
            if et == et:
                self.configuration["launch"]["epoch"] = self.epoch(et)
                self.receipt["launch"]["epoch"] = self.epoch(et)
                self.receipt["launch"]["configuration"] = self.write("configuration", self.configuration)
                self.update_receipt()
                with self.assertRaisesRegex(ValueError, "post-launch epoch"):
                    self.audit()
            else:
                with self.assertRaisesRegex(ValueError, "UTC and TDB"):
                    self.candidate.audit_delivery(self.binding, self.input, lambda text: float("nan"))


if __name__ == "__main__":
    unittest.main()
