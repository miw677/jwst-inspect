"""Exercise physical component balances without manufacturing a launch trajectory."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from observatory import upper_stage
from observatory.common import atomic_json, sha256
from observatory.state_provider import FRAME, STATE_SCHEMA, UNITS
from observatory.upper_stage import finite_release, propagate_delivery, reference
from observatory.veritas_transfer import TransferCandidate, digest


class AnalyticEnvironment:
    def __init__(self, acceleration=(0.0, 0.0, 0.0)):
        self.value = np.asarray(acceleration)
        self.identity = {"qualification": "analytic constant-force component fixture; no real Earth epoch or ascent", "acceleration": self.value.tolist()}

    def acceleration(self, et, positions, coefficients):
        return np.broadcast_to(self.value, positions.shape).copy()


def release_input():
    return {
        "qualification": "analytic ideal axial release test; no hardware or flight claim",
        "duration_s": 2.0,
        "force_n": 3.0,
        "max_force_n": 5.0,
        "max_duration_s": 3.0,
        "initial_separation_m": 2.0,
        "maximum_stroke_m": 10.0,
        "energy_budget_j": 20.0,
        "direction_eclipj2000": [1.0, 0.0, 0.0],
        "gravitational_constant_m3_kg_s2": 0.0,
    }


class SeparationPhysics(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        self.release = release_input()
        self.initial = np.array([1e11, 2e10, 3e9, 1200.0, -24000.0, 300.0])
        self.masses = np.array([12.0, 4.0])

    def run_release(self, environment=None):
        return finite_release(environment or AnalyticEnvironment(), 10.0, self.initial, self.masses, [0.0, 0.0], self.release, self.path)

    def test_finite_reaction_momentum_work_and_no_mass_discard(self):
        times, states, result = self.run_release()
        elapsed = self.release["duration_s"]
        force = self.release["force_n"]
        self.assertEqual(result["status"], "passed")
        self.assertTrue(all(result["checks"].values()))
        with np.load(self.path / "states.npz") as raw:
            local = raw["local"][-1, :12].reshape(2, 6)
        np.testing.assert_allclose(local[:, 3], [-force * elapsed / self.masses[0], force * elapsed / self.masses[1]], rtol=0, atol=1e-12)
        expected_stroke = 0.5 * force * elapsed**2 * np.sum(1 / self.masses)
        self.assertAlmostEqual(result["maximum_stroke_m"], expected_stroke)
        self.assertAlmostEqual(result["actuator_work_j"], force * expected_stroke)
        self.assertAlmostEqual(result["actuator_impulse_ns"], force * elapsed)
        np.testing.assert_allclose(np.sum(local[:, :3] * self.masses[:, None], axis=0), 0.0, rtol=0, atol=1e-12)
        self.assertEqual(times[-1], 12.0)
        self.assertEqual(states.shape, (len(times), 2, 6))

    def test_zero_release_force_and_coast_preserve_relative_state(self):
        self.release["force_n"] = 0.0
        _, states, result = self.run_release()
        np.testing.assert_array_equal(states[0, :, 3:], states[-1, :, 3:])
        self.assertEqual(result["actuator_work_j"], 0.0)
        self.assertEqual(result["actuator_impulse_ns"], 0.0)

    def test_external_force_is_not_misreported_as_momentum_failure(self):
        _, _, result = self.run_release(AnalyticEnvironment((0.01, -0.02, 0.03)))
        self.assertTrue(result["checks"]["external_momentum_balance"])
        self.assertTrue(result["checks"]["work_energy_balance"])

    def test_mutual_gravity_is_integrated_with_energy_accounting(self):
        self.release["gravitational_constant_m3_kg_s2"] = 0.01
        _, _, result = self.run_release()
        self.assertTrue(result["checks"]["work_energy_balance"])
        self.assertGreater(result["actuator_work_j"], 0.0)
        with np.load(self.path / "states.npz") as raw:
            self.assertGreater(raw["local"][-1, 18], 0.0)

    def test_energy_and_stroke_terminate_without_success_receipt(self):
        base = self.path
        for key in ("energy_budget_j", "maximum_stroke_m"):
            with self.subTest(key=key):
                self.path = base / key
                self.release = release_input()
                self.release[key] = 0.01
                with self.assertRaisesRegex(RuntimeError, "physical limit"):
                    self.run_release()
                retained = json.loads((self.path / "failed_event.json").read_text())
                self.assertEqual(retained["status"], "failed")
                self.assertTrue(any(row["elapsed_s"] for row in retained["events"].values()))
                self.assertFalse((self.path / "result.json").exists())

    def test_successful_release_directory_cannot_be_reused_for_changed_input(self):
        _, _, first = self.run_release()
        _, _, repeated = self.run_release()
        self.assertEqual(first, repeated)
        self.release["energy_budget_j"] = 0.01
        with self.assertRaisesRegex(ValueError, "immutable input identity"):
            self.run_release()
        self.assertEqual(json.loads((self.path / "result.json").read_text()), first)

    def test_loaded_source_drift_is_rejected_without_success(self):
        actual = upper_stage.sha256
        changed = str(Path(upper_stage.__file__).resolve())
        with mock.patch.object(upper_stage, "sha256", side_effect=lambda path: "changed" if str(Path(path).resolve()) == changed else actual(path)):
            with self.assertRaisesRegex(ValueError, "loaded vacuum-delivery source changed"):
                self.run_release()
        self.assertFalse((self.path / "result.json").exists())

    def test_force_duration_and_missing_source_qualification_rejected(self):
        for key, value in (("force_n", 6.0), ("duration_s", 4.0), ("qualification", ""), ("direction_eclipj2000", [2.0, 0.0, 0.0])):
            with self.subTest(key=key):
                self.release = release_input()
                self.release[key] = value
                with self.assertRaises(ValueError):
                    self.run_release()


class VacuumDelivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ("OBS_TEST_VERITAS_ENGINEERING", "OBS_TEST_MICRO_PDF", "OBS_TEST_ATLAS_PDF")
        if any(not os.environ.get(name) for name in names):
            raise unittest.SkipTest("retained manufacturer and engineering fixtures required")
        cls.study = Path(__file__).resolve().parents[2]
        cls.fixture = json.loads((cls.study / "config/observatory/atlas_2010_centaur_fixture.json").read_text())
        if sha256(os.environ["OBS_TEST_ATLAS_PDF"]) != cls.fixture["source"]["sha256"]:
            raise ValueError("Atlas reference bytes changed")
        cls.candidate = TransferCandidate(
            cls.study / "config/observatory/veritas_transfer_candidate.json", os.environ["OBS_TEST_VERITAS_ENGINEERING"], os.environ["OBS_TEST_MICRO_PDF"]
        )

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.prepare_fixture(Path(self.temporary.name))

    def prepare_fixture(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.environment = AnalyticEnvironment()
        body = {
            "active": True,
            "position_m": [1.0e11, 2.0e10, 3.0e9],
            "velocity_m_s": [1200.0, -24000.0, 300.0],
            "body_to_inertial": np.eye(3).tolist(),
            "angular_velocity_inertial_rad_s": [0.0, 0.0, 0.0],
        }
        packet = {
            "schema": STATE_SCHEMA,
            "provider": {"id": "analytic parking source", "version": "fixture-v1", "session": "fixture", "lease_id": "retained-fixture"},
            "sequence": 0,
            "branch": "analytic",
            "state_kind": "propagated",
            "epoch": self.epoch(100.0),
            "frame": FRAME.copy(),
            "units": UNITS.copy(),
            "bodies": {"assembly": body},
            "frame_kinematics": {},
            "provenance": {
                "qualification": "analytic component state only, not actual parking or launch",
                "position_reference_points": {"assembly": "center_of_mass"},
            },
        }
        f = self.fixture
        g0 = self.candidate.spec["standard_gravity_m_s2"]
        impulse = f["propellant_capacity_kg"] * f["nominal_specific_impulse_s"] * g0
        schedule = {
            "schema": "observatory-transfer-resource-schedule-v1",
            "qualification": "analytic input, no actual power-system acceptance",
            "power_system": {
                "basis": "explicit hypothetical test bus",
                "supply_voltage_v": 28.0,
                "propulsion_bus_limit_w": 120.0,
                "battery_capacity_wh": 40.0,
                "battery_reserve_wh": 4.0,
                "battery_discharge_limit_w": 150.0,
                "battery_charge_limit_w": 50.0,
                "charge_efficiency": 0.9,
                "discharge_efficiency": 0.9,
            },
            "initial": {"battery_wh": 25.0, "main_propellant_kg": 1.2, "proximity_nitrogen_kg": 1.5, "lifetime_impulse_ns": 100.0},
            "segments": [{"duration_s": 4.0, "mode": "off", "generation_w": 0.0, "other_load_w": 20.0, "basis": "analytic battery drain"}],
        }
        self.config = {
            "schema": "observatory-vacuum-delivery-v1",
            "qualification": "heritage parameters and analytic source state for component validation only",
            "sources": [reference(os.environ["OBS_TEST_ATLAS_PDF"])],
            "launch": {
                "vehicle": "heritage Atlas2010 analytic fixture; no selected flight",
                "upper_stage": "heritage Centaur4X1 fixture",
                "epoch": self.epoch(0.0),
            },
            "payload": "VERITAS",
            "assembly": "assembly",
            "parking_packet": self.write("parking", packet),
            "stage": {
                "dry_mass_kg": f["dry_mass_kg"],
                "initial_propellant_kg": f["propellant_capacity_kg"],
                "propellant_capacity_kg": f["propellant_capacity_kg"],
                "reserve_kg": 0.0,
                "standard_gravity_m_s2": g0,
                "available_engine_count": f["engine_count"],
                "active_engine_count": f["engine_count"],
                "engine_thrust_range_n": [f["nominal_thrust_n"]] * 2,
                "specific_impulse_range_s": [f["nominal_specific_impulse_s"]] * 2,
                "single_firing_limit_s": impulse / f["nominal_thrust_n"],
                "engine_total_impulse_n_s": impulse,
                "engine_total_on_time_s": impulse / f["nominal_thrust_n"],
                "engine_firing_count_limit": 2,
                "thrust_axis_body": [1.0, 0.0, 0.0],
                "resource_history": {
                    "engine_on_time_s": 0.0,
                    "engine_impulse_n_s": 0.0,
                    "engine_firings": 0,
                    "propellant_used_kg": 0.0,
                    "initial_inventory_mass_kg": f["dry_mass_kg"] + f["propellant_capacity_kg"],
                    "remaining_mass_kg": f["dry_mass_kg"] + f["propellant_capacity_kg"],
                    "active_engine_count": 1,
                },
                "qualification": "published revision parameters; full parking fill, zero reserve and firing count are analytic test assumptions; impulse/time caps are propellant-derived, not certified engine limits",
            },
            "payload_additional_dry_mass_kg": 0.0,
            "payload_mass_basis": "zero added mass is an optimistic analytic component fixture, not vehicle integration acceptance",
            "payload_resources": self.write("power", schedule),
            "optical_areas_m2": {"assembly": 0.0, "stage": 0.0, "payload": 0.0},
            "commands": [
                {"duration_s": 1.0, "thrust_n": f["nominal_thrust_n"], "specific_impulse_s": f["nominal_specific_impulse_s"]},
                {"duration_s": 1.0, "thrust_n": 0.0, "specific_impulse_s": f["nominal_specific_impulse_s"]},
            ],
            "release": release_input(),
        }

    def epoch(self, et):
        return {"tdb_et_s": float(et), "utc": f"analytic-{float(et)}", "time_scale": "TDB", "reference_epoch": "J2000"}

    def clock(self, text):
        return float(text.removeprefix("analytic-"))

    def write(self, name, value):
        path = self.root / (name + ".json")
        atomic_json(path, value)
        return reference(path)

    def run_delivery(self):
        source = self.write("configuration", self.config)
        return propagate_delivery(source["path"], self.candidate, self.environment, self.clock, lambda et: self.epoch(et)["utc"], self.root / "outputs")

    def test_rocket_mass_flow_impulse_coast_and_finite_delivery(self):
        result = self.run_delivery()
        self.assertEqual(result["status"], "component_passed")
        self.assertFalse(result["launch_implementation_accepted"])
        self.assertFalse(result["integration_accepted"])
        self.assertIsNone(result["mission_feasible"])
        burn = json.loads(Path(result["arc_receipts"][0]["path"]).read_text())
        coast = json.loads(Path(result["arc_receipts"][1]["path"]).read_text())
        f = self.fixture
        used = f["nominal_thrust_n"] / (f["nominal_specific_impulse_s"] * self.candidate.spec["standard_gravity_m_s2"])
        self.assertAlmostEqual(burn["propellant_used_kg"], used)
        self.assertEqual(coast["propellant_used_kg"], 0.0)
        self.assertAlmostEqual(result["final_stage_resources"]["remaining_propellant_kg"], f["propellant_capacity_kg"] - used)
        with np.load(burn["path"]) as values:
            velocity = values["local_state"][-1, 3:6]
            mass = values["state"][0, 6]
            exhaust = f["nominal_specific_impulse_s"] * self.candidate.spec["standard_gravity_m_s2"]
            np.testing.assert_allclose(velocity, [exhaust * np.log(mass / (mass - used)), 0.0, 0.0], rtol=0, atol=1e-9)
        with np.load(burn["path"]) as first, np.load(coast["path"]) as second:
            np.testing.assert_array_equal(first["state"][-1], second["state"][0])
            self.assertEqual(first["et"][-1], second["et"][0])
            np.testing.assert_array_equal(first["state"][-1, :6], coast["identity"]["initial_state"])
        self.assertEqual(result["stage_resource_history"]["engine_firings"], 1)
        self.assertEqual(result["stage_resource_history"]["engine_on_time_s"], 1.0)

    def test_exact_delivered_packet_and_resources_pass_existing_boundary(self):
        result = self.run_delivery()
        receipt = json.loads(Path(result["delivery_receipt"]["path"]).read_text())
        schedule = json.loads(Path(self.config["payload_resources"]["path"]).read_text())
        schedule["initial"] = receipt["resources"]
        schedule["segments"][0]["duration_s"] = 1.0
        binding = {
            "schema": "observatory-delivery-boundary-v1",
            "qualification": "component receipt continuity only",
            "delivery_receipt": result["delivery_receipt"],
            "transfer_packet": receipt["packet"],
            "schedule_sha256": digest(schedule),
        }
        audited = self.candidate.audit_delivery(binding, schedule, self.clock)
        self.assertTrue(audited["delivery_boundary"]["continuity_passed"])
        self.assertLess(receipt["resources"]["battery_wh"], 25.0)
        self.assertEqual(receipt["resources"]["main_propellant_kg"], 1.2)
        self.assertEqual(receipt["resources"]["proximity_nitrogen_kg"], 1.5)

    def test_mass_depletion_is_rejected_and_retained(self):
        self.config["stage"]["initial_propellant_kg"] = 0.001
        self.config["stage"]["resource_history"]["initial_inventory_mass_kg"] = self.config["stage"]["dry_mass_kg"] + 0.001
        self.config["stage"]["resource_history"]["remaining_mass_kg"] = self.config["stage"]["dry_mass_kg"] + 0.001
        with self.assertRaisesRegex(ValueError, "exhausts"):
            self.run_delivery()
        failures = list((self.root / "outputs").glob("*/failure.json"))
        self.assertEqual(len(failures), 1)
        self.assertEqual(json.loads(failures[0].read_text())["accepted_arcs"], 0)

    def test_stage_lifetime_is_not_reset_at_each_arc(self):
        self.config["commands"][1]["thrust_n"] = self.fixture["nominal_thrust_n"]
        self.config["stage"]["engine_firing_count_limit"] = 1
        with self.assertRaisesRegex(ValueError, "cumulative propulsion"):
            self.run_delivery()
        saved = json.loads(next((self.root / "outputs").glob("*/failure.json")).read_text())
        self.assertEqual(saved["accepted_arcs"], 1)

    def test_long_coast_does_not_consume_powered_firing_duration(self):
        self.config["stage"]["single_firing_limit_s"] = 2.0
        self.config["commands"][1]["duration_s"] = 3.0
        schedule = json.loads(Path(self.config["payload_resources"]["path"]).read_text())
        schedule["segments"][0]["duration_s"] = 6.0
        self.config["payload_resources"] = self.write("power", schedule)
        result = self.run_delivery()
        self.assertEqual(result["stage_resource_history"]["engine_on_time_s"], 1.0)
        self.assertEqual(result["stage_resource_history"]["engine_firings"], 1)
        coast = json.loads(Path(result["arc_receipts"][1]["path"]).read_text())
        self.assertEqual(coast["propellant_used_kg"], 0.0)
        self.assertEqual(coast["identity"]["command"]["duration_s"], 3.0)
        self.config["commands"][0]["duration_s"] = 3.0
        schedule["segments"][0]["duration_s"] = 8.0
        self.config["payload_resources"] = self.write("power", schedule)
        with self.assertRaisesRegex(ValueError, "single-firing limit"):
            self.run_delivery()

    def test_preparking_engine_history_cannot_be_reset(self):
        stage = self.config["stage"]
        stage["initial_propellant_kg"] -= 10.0
        history = stage["resource_history"]
        history.update(
            propellant_used_kg=10.0,
            remaining_mass_kg=history["remaining_mass_kg"] - 10.0,
            engine_firings=1,
            engine_impulse_n_s=10.0 * stage["specific_impulse_range_s"][0] * stage["standard_gravity_m_s2"],
        )
        history["engine_on_time_s"] = history["engine_impulse_n_s"] / stage["engine_thrust_range_n"][0]
        result = self.run_delivery()
        self.assertEqual(result["stage_resource_history"]["engine_firings"], 2)
        self.assertGreater(result["stage_resource_history"]["propellant_used_kg"], 10.0)
        stage["engine_firing_count_limit"] = 1
        with self.assertRaisesRegex(ValueError, "cumulative propulsion"):
            self.run_delivery()

    def test_missing_or_discontinuous_parking_resources_rejected(self):
        stage = self.config["stage"]
        original = copy.deepcopy(stage["resource_history"])
        stage["resource_history"]["remaining_mass_kg"] += 1.0
        with self.assertRaisesRegex(ValueError, "parking stage history"):
            self.run_delivery()
        stage["resource_history"] = original
        del stage["resource_history"]["engine_firings"]
        with self.assertRaisesRegex(ValueError, "source stage history"):
            self.run_delivery()

    def test_changed_used_resources_create_separate_identity(self):
        stage = self.config["stage"]
        stage["initial_propellant_kg"] -= 10.0
        history = stage["resource_history"]
        history.update(
            propellant_used_kg=10.0,
            remaining_mass_kg=history["remaining_mass_kg"] - 10.0,
            engine_firings=1,
            engine_impulse_n_s=10.0 * stage["specific_impulse_range_s"][0] * stage["standard_gravity_m_s2"],
        )
        history["engine_on_time_s"] = history["engine_impulse_n_s"] / stage["engine_thrust_range_n"][0]
        stage["engine_firing_count_limit"] = 3
        first = self.run_delivery()
        history["engine_firings"] = 2
        second = self.run_delivery()
        self.assertNotEqual(first["branch"], second["branch"])
        self.assertEqual(second["stage_resource_history"]["engine_firings"], 3)

    def test_stopped_release_never_publishes_delivery_receipt(self):
        self.config["release"]["energy_budget_j"] = 1e-6
        with self.assertRaisesRegex(RuntimeError, "physical limit"):
            self.run_delivery()
        self.assertFalse(list((self.root / "outputs").glob("*/delivery_receipt.json")))
        self.assertFalse(list((self.root / "outputs").glob("*/result.json")))
        self.assertTrue(list((self.root / "outputs").glob("*/release/failed_event.json")))

    def test_changed_input_during_integration_cannot_publish_delivery(self):
        original = self.environment.acceleration
        source = self.root / "configuration.json"
        changed = False

        def change_during_force(et, positions, coefficients):
            nonlocal changed
            if not changed:
                source.write_text(source.read_text() + " ")
                changed = True
            return original(et, positions, coefficients)

        self.environment.acceleration = change_during_force
        with self.assertRaisesRegex(ValueError, "input changed during execution"):
            self.run_delivery()
        self.assertFalse(list((self.root / "outputs").glob("*/delivery_receipt.json")))
        self.assertTrue(list((self.root / "outputs").glob("*/failure.json")))

    def test_payload_power_and_duration_are_not_defaulted(self):
        schedule = json.loads(Path(self.config["payload_resources"]["path"]).read_text())
        schedule["initial"]["battery_wh"] = 4.0
        self.config["payload_resources"] = self.write("power", schedule)
        with self.assertRaisesRegex(ValueError, "resource schedule failed"):
            self.run_delivery()
        schedule["initial"]["battery_wh"] = 25.0
        schedule["segments"][0]["duration_s"] = 5.0
        self.config["payload_resources"] = self.write("power", schedule)
        with self.assertRaisesRegex(ValueError, "exact delivery duration"):
            self.run_delivery()

    def test_invalid_parking_frame_attitude_or_epoch_rejected(self):
        original = json.loads(Path(self.config["parking_packet"]["path"]).read_text())
        for kind in ("rotation", "inactive", "clock"):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(original)
                if kind == "rotation":
                    changed["bodies"]["assembly"]["angular_velocity_inertial_rad_s"] = [0.1, 0.0, 0.0]
                if kind == "inactive":
                    changed["bodies"]["assembly"]["active"] = False
                if kind == "clock":
                    changed["epoch"]["tdb_et_s"] = 101.0
                self.config["parking_packet"] = self.write("parking", changed)
                with self.assertRaises(ValueError):
                    self.run_delivery()

    def test_source_and_cache_tampering_are_rejected(self):
        result = self.run_delivery()
        repeated = self.run_delivery()
        self.assertEqual(result["branch"], repeated["branch"])
        source = Path(result["delivery_receipt"]["path"])
        source.write_text(source.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "retained delivery result changed"):
            self.run_delivery()
        self.config["sources"][0]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "source hash changed"):
            self.run_delivery()

    def test_mutable_candidate_cannot_reuse_a_different_mass(self):
        first = self.run_delivery()
        original = self.candidate.base_dry
        try:
            self.candidate.base_dry += 1.0
            with self.assertRaisesRegex(ValueError, "candidate derived mass"):
                self.run_delivery()
        finally:
            self.candidate.base_dry = original
        self.assertEqual(self.run_delivery()["branch"], first["branch"])

    def test_manufacturer_source_is_checked_before_cached_delivery(self):
        first = self.run_delivery()
        original = self.candidate.source_pdf_path
        changed = self.root / "changed.pdf"
        changed.write_bytes(original.read_bytes() + b" ")
        try:
            self.candidate.source_pdf_path = changed
            with self.assertRaisesRegex(ValueError, "candidate source changed"):
                self.run_delivery()
        finally:
            self.candidate.source_pdf_path = original
        self.assertEqual(self.run_delivery()["branch"], first["branch"])

    def test_changed_force_identity_creates_separate_branch(self):
        first = self.run_delivery()
        self.environment = AnalyticEnvironment((0.001, 0.0, 0.0))
        second = self.run_delivery()
        self.assertNotEqual(first["branch"], second["branch"])


if __name__ == "__main__":
    unittest.main()
