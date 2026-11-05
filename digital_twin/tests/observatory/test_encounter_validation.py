"""Reject corrupted nozzle, propellant and power evidence using independent equations."""

import asyncio
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_encounter import ENGINEERING, STUDY, environment

from observatory.common import Activity, atomic_json
from observatory.encounter import Encounter
from observatory.encounter_service import EncounterService
from observatory.encounter_validation import (
    NativeEncounterContinuation,
    actuator_resource_residuals,
    analytic_load_case,
    analytic_load_controls,
    analytic_load_fixtures,
    audit_actuator_resources,
    audit_solar_environment,
    audit_trial,
    native_continuation_parameters,
    native_encounter_safety_violations,
    solar_disc_visibility,
    solar_environment_residuals,
)
from observatory.provider_runtime import immutable, serializable
from observatory.transport import Transport


class AnalyticLoadTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.configuration = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        self.acceptance = Path(os.environ.get("OBS_ENCOUNTER_ACCEPTANCE_SOURCE", "/data/shared/docs/project_alignment.md"))
        self.controls = analytic_load_controls(self.engineering, self.configuration, self.acceptance.read_text())

    def case(self, name, divisor=1):
        return analytic_load_case(self.engineering, self.configuration, environment(), name, self.controls["base_step_s"] / divisor, self.controls)

    def test_actual_integrator_matches_nonzero_force_torque_and_zero_solutions(self):
        originals = copy.deepcopy((self.engineering, self.configuration))
        for name in ("zero", "constant_force", "constant_torque"):
            with self.subTest(case=name):
                result, records = self.case(name)
                self.assertTrue(result["passed"], result["measurements"])
                self.assertEqual(len(records), result["steps"])
                self.assertTrue(all(result["resources"][key] for key in ("fuel_unchanged", "mass_unchanged", "no_thruster_activation", "battery_passed")))
                quantities = {row["quantity"]: row for row in result["measurements"]}
                if name != "zero":
                    self.assertGreater(
                        quantities["velocity_change_m_s" if name == "constant_force" else "angular_velocity_change_rad_s"]["reference_norm"], 0.0
                    )
                self.assertEqual(result["final"]["status"], "running")
                self.assertEqual(result["final"]["phase"], "approach")
        self.assertEqual((self.engineering, self.configuration), originals)

    def test_timestep_refinement_uses_actual_distinct_steps(self):
        rows = [self.case("constant_torque", divisor)[0] for divisor in self.controls["step_divisors"]]
        self.assertTrue(all(row["passed"] for row in rows))
        self.assertTrue(all(a["steps"] < b["steps"] and a["actual_step_s"] > b["actual_step_s"] for a, b in zip(rows, rows[1:], strict=False)))

    def test_wrong_evolution_is_detected_against_analytic_solution(self):
        advance = Encounter.advance

        def corrupt(core, endpoint):
            packet = advance(core, endpoint)
            packet["relative_com_state"][3:] = (np.asarray(packet["relative_com_state"][3:]) * 1.1).tolist()
            packet["angular_velocity_body_rad_s"] = (np.asarray(packet["angular_velocity_body_rad_s"]) * 1.1).tolist()
            return packet

        with patch.object(Encounter, "advance", corrupt):
            for name in ("constant_force", "constant_torque"):
                with self.subTest(case=name):
                    self.assertFalse(self.case(name)[0]["passed"])

    def test_zero_drift_uses_absolute_tolerance(self):
        advance = Encounter.advance

        def corrupt(core, endpoint):
            packet = advance(core, endpoint)
            packet["relative_com_state"][3] += 1e-6
            packet["angular_velocity_body_rad_s"][0] += 1e-6
            return packet

        with patch.object(Encounter, "advance", corrupt):
            result = self.case("zero")[0]
            self.assertFalse(result["passed"])
            rows = {row["quantity"]: row for row in result["measurements"]}
            self.assertEqual(rows["velocity_change_m_s"]["acceptance_bound"], self.controls["zero_velocity_atol_m_s"])
            self.assertEqual(rows["angular_velocity_change_rad_s"]["acceptance_bound"], self.controls["zero_omega_atol_rad_s"])

    def test_mass_summation_roundoff_is_reported_but_physical_drift_is_rejected(self):
        from observatory.encounter import mass_properties

        def rounded(engineering, fuel, **stores):
            result = mass_properties(engineering, fuel, **stores)
            result["mass_kg"] = float(np.nextafter(result["mass_kg"], np.inf))
            return result

        with patch("observatory.encounter.mass_properties", rounded):
            result = self.case("zero")[0]
            self.assertTrue(result["passed"])
            self.assertGreater(result["resources"]["mass_error_kg"], 0.0)
            self.assertLess(result["resources"]["mass_error_kg"], result["resources"]["mass_bound_kg"])
        advance = Encounter.advance

        def corrupt(core, endpoint):
            packet = advance(core, endpoint)
            packet["resources"]["mass_kg"] += 1e-6
            return packet

        with patch.object(Encounter, "advance", corrupt):
            self.assertFalse(self.case("zero")[0]["resources"]["mass_unchanged"])

    def test_source_geometry_and_acceptance_are_not_silently_relaxed(self):
        self.engineering["body_bounds_m"] = (np.asarray(self.engineering["body_bounds_m"]) + 1.0).tolist()
        result = self.case("constant_torque")[0]
        loads = result["loads"]
        self.assertTrue(result["passed"], result["measurements"])
        self.assertGreater(np.linalg.norm(loads["compensating_body_torque_nm"]), 0.0)
        axis, torque = np.asarray(loads["principal_axis_body"]), np.asarray(loads["torque_body_nm"])
        self.assertLessEqual(np.linalg.norm(torque - axis * (axis @ torque)), self.controls["principal_perpendicular_tolerance"] * np.linalg.norm(torque))
        for name, value in [
            ("OBS_ENCOUNTER_FIXTURE_RELATIVE_TOLERANCE", "0.02"),
            ("OBS_ENCOUNTER_FIXTURE_FORCE_N", "nan"),
            ("OBS_ENCOUNTER_FIXTURE_STEP_DIVISORS", "[1,1]"),
        ]:
            with self.subTest(knob=name), patch.dict(os.environ, {name: value}):
                with self.assertRaises(ValueError):
                    analytic_load_controls(self.engineering, self.configuration, self.acceptance.read_text())
        with self.assertRaisesRegex(ValueError, "G1-23"):
            analytic_load_controls(self.engineering, self.configuration, "no acceptance card")

    def test_retained_suite_records_source_thresholds_steps_and_qualification(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            directory = Path(folder)
            fixture = directory / "environment.json"
            atomic_json(fixture, environment())
            result = analytic_load_fixtures(ENGINEERING, STUDY / "config/observatory/encounter_jwst.json", fixture, self.acceptance, directory / "fixtures")
            inputs = json.loads((directory / "fixtures/inputs.json").read_text())
            self.assertEqual(result["status"], "passed")
            self.assertEqual(inputs["controls"]["acceptance_card"], "G1-23")
            self.assertIn("no thruster fuel", result["qualification"])
            self.assertTrue(Path(result["csv"]["path"]).is_file())
            self.assertTrue(
                all(
                    row["observed_orders"] == [None] * (len(self.controls["step_divisors"]) - 1)
                    for row in result["convergence"]
                    if "roundoff-limited" in row["interpretation"]
                )
            )
            with self.assertRaises(FileExistsError):
                analytic_load_fixtures(ENGINEERING, STUDY / "config/observatory/encounter_jwst.json", fixture, self.acceptance, directory / "fixtures")


class ActuatorBudgetTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        core = Encounter(self.engineering, self.config, environment())
        core.next_control = 1.0
        index = int(np.flatnonzero(core.plume_mask(core.target_center))[0])
        core.duty[index] = 1.0
        self.initial = core.state()
        core.advance(environment(0.1))
        self.steps = copy.deepcopy(core.interval_records)
        self.parameters = core.p
        self.assertTrue(any(row["actuators"]["fuel_consumed_kg"] for row in self.steps))

    def evaluate(self):
        return actuator_resource_residuals(self.initial, self.steps, self.engineering, self.parameters, 0.1)

    def test_actual_step_budget_matches_independent_equations(self):
        result = self.evaluate()
        self.assertTrue(all(row["passed"] for row in result.values()), result)

    def test_force_sign_corruption_fails(self):
        row = next(row for row in self.steps if np.linalg.norm(row["actuators"]["actual_force_body_n"]))
        row["actuators"]["actual_force_body_n"] = (-np.asarray(row["actuators"]["actual_force_body_n"])).tolist()
        self.assertFalse(self.evaluate()["force_n"]["passed"])

    def test_wrong_center_of_mass_torque_fails(self):
        row = next(row for row in self.steps if np.linalg.norm(row["actuators"]["actual_torque_body_nm"]))
        row["actuators"]["actual_torque_body_nm"][0] += 0.001
        self.assertFalse(self.evaluate()["torque_nm"]["passed"])

    def test_wrong_fuel_or_missing_valve_energy_fails(self):
        self.steps[-1]["actuators"]["fuel_consumed_kg"] += 0.001
        self.steps[-1]["resources"]["battery_energy_j"] -= 1.0
        result = self.evaluate()
        self.assertFalse(result["consumed_fuel_kg"]["passed"])
        self.assertFalse(result["battery_energy_j"]["passed"])

    def test_nonfinite_and_out_of_range_inputs_rejected(self):
        self.steps[0]["actuators"]["thruster_fraction"][0] = 1.1
        with self.assertRaisesRegex(ValueError, "valve duty"):
            self.evaluate()
        self.steps[0]["actuators"]["thruster_fraction"][0] = 0
        self.steps[0]["actuators"]["solar_power_w"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.evaluate()

    def test_negative_resource_and_invalid_tolerance_rejected(self):
        self.steps[-1]["resources"]["propellant_kg"] = -0.001
        with self.assertRaisesRegex(ValueError, "propellant or battery"):
            self.evaluate()
        self.steps[-1]["resources"]["propellant_kg"] = self.initial["resources"]["propellant_kg"]
        with patch.dict(os.environ, {"OBS_ENCOUNTER_BUDGET_RTOL": "nan"}):
            with self.assertRaisesRegex(ValueError, "relative tolerance"):
                self.evaluate()

    def test_complete_receipt_audit_keeps_input_identity_and_outputs(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            root = Path(folder)
            trial = root / "trial"
            trial.mkdir()
            service = EncounterService(self.engineering, self.config, trial / "intervals")
            try:
                service.initialize(environment()).result()
                result = service.request_advance(environment(0.1)).result()
            finally:
                service.close().result()
            atomic_json(trial / "inputs.json", {"configuration": self.config})
            atomic_json(trial / "result.json", {"final": result})
            audited = audit_actuator_resources(trial, root / "audit")
            self.assertEqual(audited["status"], "passed")
            self.assertEqual(audited["step_count"], 10)
            self.assertTrue(Path(audited["csv"]["path"]).exists())
            self.assertIn("no independent trajectory", audited["qualification"])


class SolarEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        self.left = environment()
        self.right = environment(0.1)
        core = Encounter(self.engineering, self.config, self.left)
        self.initial = core.state()
        core.advance(self.right)
        self.steps = copy.deepcopy(core.interval_records)
        self.parameters = core.p

    def evaluate(self):
        return solar_environment_residuals(self.initial, self.steps, self.engineering, self.parameters, self.left, self.right)

    def test_real_integrator_midpoints_match_separate_solar_equations(self):
        result = self.evaluate()
        self.assertTrue(all(row["passed"] for row in result["quantities"].values()), result)
        self.assertEqual(result["regimes"], {"full_sun_steps": len(self.steps), "penumbra_steps": 0, "umbra_steps": 0})
        self.assertEqual(result["phase_steps"], {"approach": len(self.steps)})

    def test_force_torque_power_and_shadow_corruptions_are_detected(self):
        for key, delta in [("srp_acceleration_m_s2", 0.01), ("srp_torque_body_nm", 0.01), ("solar_power_w", 1.0), ("illuminated_solar_fraction", -0.5)]:
            with self.subTest(quantity=key):
                saved = copy.deepcopy(self.steps[-1]["actuators"][key])
                self.steps[-1]["actuators"][key] = (np.asarray(saved) + delta).tolist()
                self.assertFalse(self.evaluate()["quantities"][key]["passed"])
                self.steps[-1]["actuators"][key] = saved

    def test_analytic_disc_overlap_covers_full_partial_annular_and_hidden_sources(self):
        observer = np.zeros((1, 3))
        sun = np.array([[0.0, 0.0, 1000.0]])
        alpha = np.arcsin(0.01)

        def fraction(body, radius):
            return solar_disc_visibility(observer, sun, np.asarray([body]), 10.0, radius)[0]

        self.assertEqual(fraction([100.0, 0.0, 100.0], 1.0), 1.0)
        self.assertEqual(fraction([0.0, 0.0, 100.0], 2.0), 0.0)
        self.assertEqual(fraction([0.0, 0.0, 2000.0], 100.0), 1.0)
        self.assertEqual(fraction([0.0, 0.0, 0.0], 1.0), 0.0)
        self.assertAlmostEqual(fraction([0.0, 0.0, 100.0], 100 * np.sin(alpha / 2)), 0.75, places=12)
        self.assertAlmostEqual(fraction([100 * np.sin(alpha), 0.0, 100 * np.cos(alpha)], 1.0), 1 / 3 + np.sqrt(3) / (2 * np.pi), places=12)

    def test_changed_environment_and_invalid_controls_are_refused(self):
        self.right["constants"] = {**self.right["constants"], "au_m": 1.0}
        with self.assertRaisesRegex(ValueError, "identity"):
            self.evaluate()
        self.right = environment(0.1)
        with patch.dict(os.environ, {"OBS_ENCOUNTER_SOLAR_AUDIT_RTOL": "nan"}):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                self.evaluate()
        self.steps[0]["actuators"]["solar_power_w"] = float("nan")
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.evaluate()

    def test_complete_audit_resumes_without_recomputing_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            root = Path(folder)
            trial = root / "trial"
            trial.mkdir()
            service = EncounterService(self.engineering, self.config, trial / "intervals")
            try:
                service.initialize(self.left).result()
                result = service.request_advance(self.right).result()
            finally:
                service.close().result()
            atomic_json(trial / "inputs.json", {"configuration": self.config})
            atomic_json(trial / "result.json", {"final": result})
            audit_trial(trial, root / "integrity")
            audit = root / "integrity/result.json"
            output = root / "solar"
            first = audit_solar_environment(trial, output, audit)
            self.assertEqual(first["status"], "passed")
            self.assertEqual(first["computed_intervals"], 1)
            with patch("observatory.encounter_validation.solar_environment_residuals", side_effect=AssertionError("cached interval recomputed")):
                second = audit_solar_environment(trial, output, audit)
            self.assertEqual(second["cached_intervals"], 1)
            self.assertEqual(second["computed_intervals"], 0)
            self.assertEqual(first["quantities"], second["quantities"])
            with patch.dict(os.environ, {"OBS_ENCOUNTER_SOLAR_AUDIT_RTOL": "1e-9"}):
                with self.assertRaisesRegex(ValueError, "resume identity"):
                    audit_solar_environment(trial, output, audit)
            chunk = next((output / "intervals").glob("*.json"))
            chunk.write_text("{}")
            with self.assertRaisesRegex(ValueError, "cached interval changed"):
                audit_solar_environment(trial, output, audit)


class NativeContinuationFixture:
    def __init__(self, root):
        self.root = Path(root)
        self.session = "test-session"
        self.activity = Activity(self.root)
        self.tick = 0.0
        self.playing = False
        self.mode = "normal"
        self.capture_count = 0
        self.calls = []
        self.pending = None
        self.transport = Transport(100.0, 100.0, self.activity.emit, rate=0.5)
        core = Encounter(json.loads(ENGINEERING.read_text()), json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text()), environment())
        packet = copy.deepcopy(core.state())
        packet.update(
            et=100.0,
            phase="survey",
            status="running",
            step_id=20,
            branch="inspector-branch",
            environment_branch="world-branch",
            source={"fixture": "control-flow only"},
        )
        packet["evidence"].update(minimum_clearance_m=25.0, maximum_relative_speed_m_s=0.03, force_closure_warning=False)
        self.snapshot = {"et": 100.0, "branch": "world-branch", "mode": "dynamics", "states": np.zeros((2, 6))}
        self.encounter = SimpleNamespace(
            packet=packet,
            active=True,
            busy=False,
            receipt={"cameras": ["/mounted"]},
            config=core.config,
            service=SimpleNamespace(directory=self.root / "intervals", pool=object()),
        )
        self.physics = SimpleNamespace(mode="dynamics", future=None, provider=object(), directory=self.root / "world")
        self.recorder = SimpleNamespace(pool=object(), writer=None, product=None, busy=False)
        self.recording = SimpleNamespace(active=False)
        self.capture_hold = None
        self.transition = None
        self.tour = None
        self.flyover = None
        self.runtime_error = None
        self.timeline = SimpleNamespace(state=lambda: {"playing": self.playing, "auto_update": False, "pending_playback_echo": None})
        self.view = SimpleNamespace(frame_info={"frame_number": 0, "progression": 0})
        self.native_encounter_validation = {"status": "scheduled"}

    def identity(self):
        return {"session": self.session, "qualification": "CPU lifecycle fixture, not native evidence"}

    def dispatch(self, action, source, **parameters):
        self.calls.append(action)
        if action in ("pause", "play"):
            self.playing = action == "play"
            self.transport.set_playing(self.playing, source)
        elif action == "rate":
            self.transport.set_rate(parameters["value"])
        elif action == "capture":
            self.capture_count += 1
            operation = f"capture-{self.capture_count}"
            self.pending = operation
            self.recorder.busy = True
            self.activity.emit("action.accepted", operation=operation, action=action)
            return {"status": "accepted", "operation": operation}
        else:
            raise AssertionError(f"forbidden test action {action}")
        return {"status": "success", "action": action}

    async def update(self):
        await asyncio.sleep(0)
        self.tick += 1
        if self.pending:
            path = self.root / f"capture-{self.capture_count}"
            path.mkdir()
            packet = copy.deepcopy(self.encounter.packet)
            if self.mode == "capture_corruption":
                packet["et"] += 1
            atomic_json(
                path / "state.json",
                {"snapshot": {"et": self.snapshot["et"]}, "camera": {"composite_epoch": {"et": self.snapshot["et"]}}, "truth": {"inspector_packet": packet}},
            )
            atomic_json(path / "manifest.json", {"status": "test fixture"})
            if self.recorder.writer is None:
                self.recorder.writer = SimpleNamespace(received=0)
                self.recorder.product = "persistent-product"
            self.recorder.writer.received += 1
            self.recorder.busy = False
            self.activity.emit("action.completed", operation=self.pending, result={"manifest": str(path / "manifest.json")})
            self.pending = None
        elif self.playing:
            if self.mode == "stall":
                return
            if self.mode == "interrupt":
                self.playing = False
                self.transport.set_playing(False, "operator")
                return
            if self.mode == "cancel":
                raise asyncio.CancelledError()
            if self.mode == "branch":
                self.snapshot["branch"] = "other-world"
            if self.mode == "owner":
                self.physics.provider = object()
            if self.mode == "configuration":
                self.encounter.config = copy.deepcopy(self.encounter.config)
                self.encounter.config["parameters"]["integration_step_s"] /= 2
            packet = self.encounter.packet
            packet["et"] += 1
            packet["step_id"] += 1
            self.snapshot["et"] = packet["et"]
            self.transport.accepted(packet["et"])
            if self.mode == "abort":
                packet["phase"] = "abort"
            elif self.mode == "unsafe":
                packet["safety"]["relative_speed_m_s"] = self.encounter.config["parameters"]["maximum_relative_speed_m_s"] * 2
            elif packet["step_id"] == 22:
                packet["phase"] = "retreat"
            elif packet["step_id"] >= 24:
                packet["status"] = "complete"
                self.playing = False
                self.transport.set_playing(False, "runtime_terminal")


class NativeContinuationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT"))
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runtime = NativeContinuationFixture(self.root)

    def validator(self, **settings):
        return NativeEncounterContinuation(
            self.runtime,
            {"camera_path": "/mounted", "progress_seconds": 1.0, "stall_seconds": 2.0, **settings},
            self.root / "validation",
            self.runtime.update,
            clock=lambda: self.runtime.tick,
        )

    async def test_survey_continuation_preserves_branches_captures_and_restores_rate(self):
        validator = self.validator()
        result = await validator.run()
        retained = json.loads(Path(result["path"]).read_text())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(retained["remaining_phases"], ["survey", "retreat"])
        self.assertEqual([row["actual_phase"] for row in retained["captures"]], ["survey", "retreat"])
        self.assertEqual(retained["initial"]["step_id"], 20)
        self.assertEqual(retained["final"]["step_id"], 24)
        self.assertEqual(retained["owners_initial"], retained["owners_final"])
        self.assertEqual(self.runtime.transport.rate, 0.5)
        self.assertFalse(self.runtime.playing)
        self.assertEqual(self.runtime.calls.count("play"), 2)
        self.assertEqual(len({row["writer_identity"] for row in retained["captures"]}), 1)
        self.assertEqual(set(self.runtime.calls), {"capture", "play", "pause", "rate"})

    async def test_safety_retreat_pauses_without_claiming_completion(self):
        self.runtime.mode = "abort"
        result = await self.validator().run()
        retained = json.loads(Path(result["path"]).read_text())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(retained["final"]["phase"], "abort")
        self.assertFalse(self.runtime.playing)
        self.assertEqual(self.runtime.transport.rate, 0.5)

    async def test_unsafe_packet_stops_even_when_controller_still_reports_running(self):
        self.runtime.mode = "unsafe"
        with self.assertRaisesRegex(RuntimeError, "safety bounds"):
            await self.validator().run()
        self.assertEqual(self.runtime.encounter.packet["status"], "running")
        self.assertFalse(self.runtime.playing)
        self.assertEqual(self.runtime.transport.rate, 0.5)
        receipt = json.loads((self.root / "validation/safety_stop.json").read_text())
        self.assertEqual(receipt["violations"][0]["quantity"], "relative_speed_m_s")

    def test_all_declared_physical_safety_limits_are_independently_checked(self):
        packet = self.runtime.encounter.packet
        config = self.runtime.encounter.config
        cases = [
            ("safety", "surface_clearance_bound_m", 0),
            ("safety", "relative_speed_m_s", 1),
            ("resources", "propellant_kg", 0),
            ("resources", "battery_energy_j", 0),
            ("resources", "battery_fraction", 0),
            ("evidence", "minimum_clearance_m", 0),
            ("evidence", "maximum_relative_speed_m_s", 1),
            ("evidence", "force_closure_warning", True),
            ("evidence", "maximum_target_force_velocity_residual_m_s", 1),
            ("evidence", "minimum_swept_origin_clearance_m", 0),
        ]
        for section, key, value in cases:
            with self.subTest(key=key):
                changed = copy.deepcopy(packet)
                changed[section][key] = value
                self.assertTrue(native_encounter_safety_violations(changed, config))
        changed = copy.deepcopy(packet)
        changed["angular_velocity_body_rad_s"] = [1, 0, 0]
        self.assertTrue(native_encounter_safety_violations(changed, config))
        changed = copy.deepcopy(packet)
        changed["safety"]["relative_speed_m_s"] = float("nan")
        self.assertTrue(native_encounter_safety_violations(changed, config))
        changed = copy.deepcopy(packet)
        changed["safety"].update(camera_sun_safe=False, camera_target_center_in_frame=False, camera_valid=False)
        self.assertFalse(native_encounter_safety_violations(changed, config))

    async def test_branch_owner_and_configuration_changes_fail_without_reset(self):
        for mode, text in [("branch", "branch"), ("owner", "owners"), ("configuration", "configuration")]:
            with self.subTest(mode=mode):
                folder = self.root / mode
                folder.mkdir()
                self.runtime = NativeContinuationFixture(folder)
                self.runtime.mode = mode
                validator = NativeEncounterContinuation(
                    self.runtime, {"camera_path": "/mounted"}, folder / "validation", self.runtime.update, clock=lambda: self.runtime.tick
                )
                with self.assertRaisesRegex(RuntimeError, text):
                    await validator.run()
                self.assertFalse(self.runtime.playing)
                self.assertEqual(self.runtime.transport.rate, 0.5)
                self.assertNotIn("reset", self.runtime.calls)
                self.assertEqual(json.loads((folder / "validation/result.json").read_text())["status"], "failed")

    async def test_capture_composite_corruption_is_not_accepted(self):
        self.runtime.mode = "capture_corruption"
        with self.assertRaisesRegex(RuntimeError, "metadata differs"):
            await self.validator().run()
        self.assertFalse(self.runtime.playing)
        self.assertEqual(self.runtime.calls.count("play"), 0)

    async def test_lost_play_intent_is_not_overridden(self):
        self.runtime.mode = "interrupt"
        with self.assertRaisesRegex(RuntimeError, "Play intent"):
            await self.validator().run()
        self.assertEqual(self.runtime.calls.count("play"), 1)
        self.assertFalse(self.runtime.playing)

    async def test_stall_retains_probe_without_canceling_service(self):
        self.runtime.mode = "stall"
        service = self.runtime.encounter.service
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            await self.validator().run()
        probe = json.loads((self.root / "validation/stall.json").read_text())
        self.assertEqual(probe["liveness"]["step"], 20)
        self.assertIs(service, self.runtime.encounter.service)
        self.assertFalse(self.runtime.playing)

    async def test_task_cancel_retains_result_and_paused_transport(self):
        self.runtime.mode = "cancel"
        with self.assertRaises(asyncio.CancelledError):
            await self.validator().run()
        self.assertFalse(self.runtime.playing)
        self.assertEqual(self.runtime.transport.rate, 0.5)
        self.assertEqual(json.loads((self.root / "validation/result.json").read_text())["error"]["type"], "CancelledError")

    def test_preflight_rejects_running_state_wrong_camera_and_source_hash(self):
        with self.assertRaisesRegex(ValueError, "published"):
            self.validator(camera_path="/other")
        with self.assertRaisesRegex(RuntimeError, "source differs"):
            self.validator(source_sha256="wrong")
        self.runtime.playing = True
        with self.assertRaisesRegex(RuntimeError, "paused"):
            self.validator()
        self.assertFalse((self.root / "validation").exists())

    def test_frozen_composite_sources_and_inactive_rows_are_exported_safely(self):
        self.runtime.snapshot["active"] = [True, False]
        self.runtime.snapshot["states"][1] = np.nan
        self.runtime.snapshot["clock"] = {"tdb": "fixture", "utc": "fixture"}
        self.runtime.snapshot = immutable(self.runtime.snapshot)
        self.runtime.encounter.packet = immutable(self.runtime.encounter.packet)
        self.runtime.encounter.config = immutable(self.runtime.encounter.config)
        validator = self.validator()
        validator.coherent()
        encoded = json.dumps({"world": validator.initial_world, "inspector": validator.initial, "config": validator.physics_configuration}, allow_nan=False)
        self.assertEqual(json.loads(encoded)["world"]["states"][1], [None] * 6)
        self.assertEqual(validator.source, serializable(self.runtime.encounter.packet["source"]))

    def test_parameters_reject_nonphysical_rate_and_missing_camera(self):
        with self.assertRaises(ValueError):
            native_continuation_parameters({})
        for rate in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                native_continuation_parameters({"camera_path": "/mounted", "rate": rate})


if __name__ == "__main__":
    unittest.main()
