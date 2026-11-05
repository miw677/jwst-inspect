"""Check physical continuity and single-owner rollback using the retained VERITAS model."""

import copy
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_encounter import ENGINEERING, STUDY, environment

from observatory.common import atomic_json
from observatory.encounter import Encounter
from observatory.encounter_service import EncounterHandoffCommittedError, EncounterService


class EncounterHandoffTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        self.destination_config = copy.deepcopy(self.config)
        self.destination_config["target"] = "Roman"
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT"))
        self.directory = Path(self.temp.name)
        self.services = []

    def tearDown(self):
        for service in self.services:
            if service.outgoing_handoff is not None and not service.outgoing_handoff["started"]:
                service.cancel_handoff(service.outgoing_handoff["offer"])
        for service in self.services:
            service.close().result()
        self.temp.cleanup()

    def service(self, name, config=None):
        value = EncounterService(self.engineering, config or self.config, self.directory / name)
        self.services.append(value)
        return value

    def target_environment(self, et):
        value = environment(et)
        value["target"]["name"] = "Roman"
        value["target"]["state"][0] += 5.0
        value["branch"] = "explicit-target-environment"
        return value

    def source(self, name="source"):
        service = self.service(name)
        service.initialize(environment()).result()
        core = service.core
        core.next_control = 1.0
        core.energy_j *= 0.9
        nozzle = int(np.flatnonzero(core.plume_mask(core.target_center))[0])
        core.duty[nozzle] = 1.0
        core.credit[nozzle] = core.engineering["propulsion"]["minimum_on_time_s"]
        delayed = np.zeros(len(core.duty))
        delayed[nozzle] = 0.4
        core.pending = [(0.5, delayed)]
        service.request_advance(environment(0.005)).result()
        self.assertGreater(core.engineering["propulsion"]["initial_propellant_kg"] - service.core.fuel, 0)
        self.assertTrue(np.any(service.core.remaining_on > 0))
        return service

    def assert_physical_equal(self, left, right):
        for key in (
            "com_state",
            "body_state",
            "state",
            "body_to_inertial",
            "body_to_eclipj2000",
            "angular_velocity_body_rad_s",
            "center_of_mass_body_m",
            "center_of_mass_rate_body_m_s",
            "inertia_com_body_kg_m2",
            "body_bounds_m",
            "resources",
            "et",
            "tdb_et_s",
            "branch",
            "step_id",
        ):
            self.assertEqual(left[key], right[key], key)

    def test_core_round_trip_preserves_real_mass_resources_and_active_actuation(self):
        source = self.source()
        packet = source.core.handoff_state()
        original = copy.deepcopy(packet)
        changed = Encounter.from_state(self.engineering, self.destination_config, self.target_environment(0.005), packet)
        self.assert_physical_equal(changed.state(), source.state())
        self.assertEqual(changed.handoff_state()["actuator_memory"], packet["actuator_memory"])
        restored = Encounter.from_state(self.engineering, self.config, environment(0.005), changed.handoff_state())
        self.assert_physical_equal(restored.state(), source.state())
        self.assertEqual(restored.handoff_state()["actuator_memory"], packet["actuator_memory"])
        changed.pending[0][1][0] = 0.9
        changed.duty[0] = 0.9
        changed.mass["center_of_mass_body_m"][0] += 1
        self.assertEqual(source.core.handoff_state(), original)
        self.assertEqual(packet, original)

    def test_fresh_seed_can_transfer_without_rounding_its_mass_distribution(self):
        source = Encounter(self.engineering, self.config, environment())
        result = Encounter.from_state(self.engineering, self.destination_config, self.target_environment(0), source.handoff_state())
        self.assert_physical_equal(result.state(), source.state())

    def test_invalid_state_resource_identity_and_actuator_values_are_rejected(self):
        source = self.source()
        original = source.core.handoff_state()
        changes = [
            lambda p: p["state"].update(frame="J2000"),
            lambda p: p["state"].update(et=0.006),
            lambda p: p["state"].update(branch=""),
            lambda p: p["state"].update(status="failed"),
            lambda p: p["state"]["resources"].update(propellant_kg=3),
            lambda p: p["state"]["resources"].update(battery_fraction=1),
            lambda p: p["state"]["resources"].update(mass_kg=1),
            lambda p: p["state"]["source"].update(engineering_sha256="invalid"),
            lambda p: p["state"]["body_to_inertial"][0].__setitem__(0, 2),
            lambda p: p["state"]["com_state"].__setitem__(0, float("nan")),
            lambda p: p["state"]["inertia_com_body_kg_m2"][0].__setitem__(0, 1e6),
            lambda p: p["actuator_memory"]["duty"].__setitem__(0, 2),
            lambda p: p["actuator_memory"]["remaining_on"].__setitem__(0, 1),
            lambda p: p["actuator_memory"].pop("pending"),
            lambda p: p["actuator_memory"].update(fuel_rate=1),
            lambda p: p["configuration"]["parameters"].update(battery_capacity_wh=80),
        ]
        for change in changes:
            with self.subTest(change=changes.index(change)):
                packet = copy.deepcopy(original)
                change(packet)
                with self.assertRaises((ValueError, KeyError)):
                    Encounter.from_state(self.engineering, self.destination_config, self.target_environment(0.005), packet)
        self.assertEqual(source.core.handoff_state(), original)

    def test_unsafe_destination_or_active_plume_is_rejected(self):
        source = self.source()
        packet = source.core.handoff_state()
        collision = self.target_environment(0.005)
        collision["target"]["state"][:3] = packet["state"]["com_state"][:3]
        with self.assertRaises((ValueError, RuntimeError)):
            Encounter.from_state(self.engineering, self.destination_config, collision, packet)
        changed = Encounter.from_state(self.engineering, self.destination_config, self.target_environment(0.005), packet)
        blocked = int(np.flatnonzero(~changed.plume_mask(changed.target_center))[0])
        packet["actuator_memory"]["remaining_on"][blocked] = 0.005
        with self.assertRaisesRegex(ValueError, "active pulse"):
            Encounter.from_state(self.engineering, self.destination_config, self.target_environment(0.005), packet)

    def test_handoff_cannot_silently_reset_an_abort_in_progress(self):
        source = self.source()
        source.abort("explicit safety test")
        source.request_advance(environment(0.01)).result()
        packet = source.core.handoff_state()
        self.assertEqual(packet["state"]["phase"], "abort")
        with self.assertRaisesRegex(ValueError, "explicit recovery"):
            Encounter.from_state(self.engineering, self.destination_config, self.target_environment(0.01), packet)

    def test_source_checkpoint_mutation_rejects_offer_before_ownership_changes(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        source.core.credit[0] += 0.01
        with self.assertRaisesRegex(ValueError, "accepted physical checkpoint"):
            source.prepare_handoff(destination, self.target_environment(0.005))
        self.assertIsNone(source.outgoing_handoff)
        self.assertIsNone(destination.incoming_handoff)

    def test_executor_submission_failure_restores_both_owners(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)
        with patch.object(destination.pool, "submit", side_effect=RuntimeError("executor submission rejected")):
            with self.assertRaisesRegex(RuntimeError, "submission rejected"):
                destination.initialize_from_state(env, **offered)
        self.assertIsNone(source.outgoing_handoff)
        self.assertIsNone(destination.incoming_handoff)
        self.assertIsNone(destination.core)
        self.assertEqual(source.request_advance(environment(0.01)).result()["et"], 0.01)

    def test_start_log_failure_does_not_leave_ownership_pending(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)
        with patch("builtins.print", side_effect=OSError("simulated stdout failure")):
            with self.assertRaisesRegex(OSError, "stdout failure"):
                destination.initialize_from_state(env, **offered).result()
        self.assertIsNone(source.outgoing_handoff)
        self.assertIsNone(destination.incoming_handoff)
        self.assertIsNone(destination.core)
        self.assertEqual(source.request_advance(environment(0.01)).result()["et"], 0.01)

    def test_inherited_process_objects_cannot_claim_or_advance_ownership(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        env = self.target_environment(0.005)
        with patch("observatory.encounter_service.os.getpid", return_value=-1):
            with self.assertRaisesRegex(RuntimeError, "creating process"):
                source.prepare_handoff(destination, env)
            with self.assertRaisesRegex(RuntimeError, "creating process"):
                source.request_advance(environment(0.01))
        offered = source.prepare_handoff(destination, env)
        with patch("observatory.encounter_service.os.getpid", return_value=-1):
            with self.assertRaisesRegex(RuntimeError, "creating process"):
                destination.initialize_from_state(env, **offered)
        source.cancel_handoff(offered["handoff_receipt"])

    def test_post_commit_logging_failure_has_typed_committed_state_even_if_reporting_fails(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)

        def failing_print(message, **kwargs):
            if "handoff complete" in message or "handoff failure persistence" in message:
                raise OSError("simulated completion console failure")

        def failing_report(path, value):
            if str(path).endswith(".failure.json"):
                raise OSError("simulated error report failure")
            return atomic_json(path, value)

        with patch("builtins.print", side_effect=failing_print), patch("observatory.encounter_service.atomic_json", side_effect=failing_report):
            with self.assertRaises(EncounterHandoffCommittedError) as raised:
                destination.initialize_from_state(env, **offered).result()
        outcome = raised.exception.outcome
        self.assertEqual(outcome["status"], "committed")
        self.assertFalse(outcome["cleanup_pending"])
        self.assertEqual(len(outcome["reporting_errors"]), 2)
        self.assertEqual(outcome["state"], destination.state())
        self.assertEqual(outcome["destination_owner"], destination.owner_id)
        self.assertTrue(Path(outcome["receipt"]).is_file())
        outcome["state"]["com_state"][0] = 0
        self.assertNotEqual(destination.state()["com_state"][0], 0)
        with self.assertRaisesRegex(RuntimeError, "transferred"):
            source.request_advance(environment(0.01))
        self.assertEqual(destination.request_advance(self.target_environment(0.01)).result()["et"], 0.01)

    def test_post_commit_shutdown_failure_is_typed_and_cleanup_can_be_retried(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)
        with patch.object(source.pool, "shutdown", side_effect=RuntimeError("simulated executor cleanup failure")):
            with self.assertRaises(EncounterHandoffCommittedError) as raised:
                destination.initialize_from_state(env, **offered).result()
        outcome = raised.exception.outcome
        self.assertEqual(outcome["status"], "committed")
        self.assertTrue(outcome["cleanup_pending"])
        self.assertEqual(outcome["state"], destination.state())
        self.assertTrue(source.ownership_transferred)
        self.assertFalse(source.executor_retired)
        self.assertEqual(source.close().result()["status"], "transferred")
        self.assertTrue(source.executor_retired)
        failure = json.loads(next(destination.directory.glob("*.failure.json")).read_text())
        self.assertTrue(failure["state_committed"])
        with self.assertRaisesRegex(RuntimeError, "transferred"):
            source.request_advance(environment(0.01))
        self.assertEqual(destination.request_advance(self.target_environment(0.01)).result()["et"], 0.01)

    def test_offer_acceptance_preserves_physics_and_permanently_revokes_source(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        before = source.state()
        env = self.target_environment(before["et"])
        offered = source.prepare_handoff(destination, env)
        with self.assertRaisesRegex(RuntimeError, "handoff"):
            source.request_advance(environment(0.01))
        with self.assertRaisesRegex(RuntimeError, "handoff"):
            source.abort("blocked during ownership transfer")
        with self.assertRaisesRegex(RuntimeError, "handoff"):
            destination.initialize(env, "Roman")
        result = destination.initialize_from_state(env, **offered).result()
        self.assert_physical_equal(result, before)
        self.assertEqual(destination.core.handoff_state()["actuator_memory"], offered["state_packet"]["actuator_memory"])
        self.assertEqual(source.state(), before)
        self.assertTrue(source.ownership_transferred)
        self.assertEqual(source.close().result()["status"], "transferred")
        with self.assertRaisesRegex(RuntimeError, "transferred"):
            source.request_advance(environment(0.01))
        with self.assertRaisesRegex(RuntimeError, "offer"):
            destination.initialize_from_state(env, **offered)
        self.assertIsNot(source.core.duty, destination.core.duty)
        self.assertIsNot(source.core.pending[0][1], destination.core.pending[0][1])
        self.assertIsNot(source.core.mass, destination.core.mass)
        later = destination.request_advance(self.target_environment(0.01)).result()
        self.assertGreater(later["step_id"], before["step_id"])
        self.assertLess(later["resources"]["propellant_kg"], before["resources"]["propellant_kg"])
        latest = json.loads((destination.directory / "latest.json").read_text())
        checkpoint = destination.directory / (latest["id"] + ".checkpoint.json")
        resumed = self.service("resumed", self.destination_config)
        self.assertEqual(resumed.resume(checkpoint).result(), later)

    def test_tampering_rolls_back_offer_without_changing_previous_packet(self):
        for kind in ("state", "environment", "receipt"):
            with self.subTest(kind=kind):
                source = self.source("source-" + kind)
                destination = self.service("destination-" + kind, self.destination_config)
                before = source.state()
                env = self.target_environment(before["et"])
                offered = source.prepare_handoff(destination, env)
                if kind == "state":
                    offered["state_packet"]["state"]["resources"]["propellant_kg"] += 0.1
                elif kind == "environment":
                    env["branch"] = "unoffered"
                else:
                    path = Path(offered["handoff_receipt"]["preceding_receipt"])
                    data = json.loads(path.read_text())
                    data["state"]["resources"]["mass_kg"] += 1
                    atomic_json(path, data)
                with self.assertRaisesRegex(ValueError, "differs|changed"):
                    destination.initialize_from_state(env, **offered).result()
                self.assertEqual(source.state(), before)
                self.assertIsNone(destination.core)
                self.assertFalse(source.ownership_transferred)
                self.assertIsNone(source.outgoing_handoff)
                self.assertFalse((destination.directory / "latest.json").exists())
                self.assertTrue(list(destination.directory.glob("*.failure.json")))
                self.assertEqual(source.request_advance(environment(0.01)).result()["et"], 0.01)

    def test_commit_io_failure_does_not_revoke_source_even_if_failure_log_also_fails(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)
        before = source.state()

        def failing(path, value):
            if Path(path).name == "latest.json" or str(path).endswith(".failure.json"):
                raise OSError("simulated commit storage failure")
            return atomic_json(path, value)

        with patch("observatory.encounter_service.atomic_json", side_effect=failing):
            with self.assertRaisesRegex(OSError, "commit storage"):
                destination.initialize_from_state(env, **offered).result()
        self.assertEqual(source.state(), before)
        self.assertIsNone(destination.core)
        self.assertIsNone(source.outgoing_handoff)
        self.assertFalse(source.ownership_transferred)
        self.assertEqual(source.request_advance(environment(0.01)).result()["et"], 0.01)

    def test_cancelled_and_wrong_destination_offers_are_rejected(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        other = self.service("other", self.destination_config)
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)
        with self.assertRaisesRegex(RuntimeError, "offer"):
            other.initialize_from_state(env, **offered)
        wrong = copy.deepcopy(offered)
        wrong["handoff_receipt"]["id"] = "wrong"
        with self.assertRaisesRegex(RuntimeError, "mismatched"):
            destination.initialize_from_state(env, **wrong)
        source.cancel_handoff(offered["handoff_receipt"])
        with self.assertRaisesRegex(RuntimeError, "offer"):
            destination.initialize_from_state(env, **offered)
        again = source.prepare_handoff(destination, env)
        with self.assertRaisesRegex(RuntimeError, "mismatched"):
            destination.initialize_from_state(env, **offered)
        self.assert_physical_equal(destination.initialize_from_state(env, **again).result(), source.state())

    def test_cancellation_before_worker_entry_restores_source_ownership(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        entered = threading.Event()
        release = threading.Event()

        def block():
            entered.set()
            release.wait()

        blocker = destination.pool.submit(block)
        entered.wait()
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)
        try:
            future = destination.initialize_from_state(env, **offered)
            self.assertTrue(future.cancel())
            self.assertIsNone(source.outgoing_handoff)
            self.assertIsNone(destination.incoming_handoff)
            self.assertIsNone(destination.core)
            self.assertEqual(source.request_advance(environment(0.01)).result()["et"], 0.01)
        finally:
            release.set()
            blocker.result()

    def test_pending_worker_keeps_source_fenced_and_inputs_copied(self):
        source = self.source()
        destination = self.service("destination", self.destination_config)
        env = self.target_environment(0.005)
        offered = source.prepare_handoff(destination, env)
        entered = threading.Event()
        release = threading.Event()
        original = Encounter.from_state

        def blocked(*args):
            entered.set()
            release.wait()
            return original(*args)

        with patch.object(Encounter, "from_state", side_effect=blocked):
            future = destination.initialize_from_state(env, **offered)
            entered.wait()
            try:
                offered["state_packet"]["actuator_memory"]["duty"][0] = 1.0
                env["branch"] = "changed after submission"
                with self.assertRaisesRegex(RuntimeError, "handoff"):
                    source.close()
                with self.assertRaisesRegex(RuntimeError, "handoff"):
                    destination.close()
                with self.assertRaisesRegex(RuntimeError, "pending"):
                    source.cancel_handoff(offered["handoff_receipt"])
                self.assertIsNone(destination.core)
                self.assertFalse(source.ownership_transferred)
            finally:
                release.set()
            self.assert_physical_equal(future.result(), source.state())


if __name__ == "__main__":
    unittest.main()
