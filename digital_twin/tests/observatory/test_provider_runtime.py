"""Exercise whole-world handoff against controlled asynchronous worker lifecycles."""

import ast
import asyncio
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

STUDY = Path(__file__).resolve().parents[2]
from datetime import timedelta  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import knob, sha256
from observatory.provider_runtime import NativePhysics, ProviderRuntime, serializable
from observatory.state_provider import packet_from_snapshot


class CheckpointRecoveryTests(unittest.TestCase):
    def test_propagation_ignores_later_unpublished_candidate_and_copies_prior_checkpoint(self):
        from scipy.integrate import solve_ivp

        path = STUDY / "src/observatory/dynamics.py"
        tree = ast.parse(path.read_text())
        method = next(
            node
            for cls in tree.body
            if isinstance(cls, ast.ClassDef) and cls.name == "Propagator"
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "propagate"
        )
        namespace = {"np": np, "time": time, "knob": knob, "solve_ivp": solve_ivp}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        accepted = np.ones((1, 6))
        later = np.full((1, 6), 1000.0)
        active = np.array([True])
        core = SimpleNamespace(
            mode="dynamics",
            checkpoints={1.0: (accepted.copy(), active.copy()), 10.0: (later.copy(), active.copy())},
            ref=SimpleNamespace(crafts={}, states=lambda epoch: (np.zeros((1, 6)), active.copy()), indices={}, names=["unit-fixture"]),
            burns=[],
            mission=SimpleNamespace(boundaries=lambda start, end: []),
            rhs=lambda epoch, value, flags: np.ones_like(value),
            rtol=1e-10,
            atol=1e-12,
            max_step=0.5,
            primary_model="analytic-unit-fixture",
            hold_spacecraft=lambda *args: None,
            activity=SimpleNamespace(emit=lambda *args, **kwargs: None),
            branch="fixture",
            _save=lambda *args: None,
            snapshot=lambda epoch, state, flags, *args: {"et": epoch, "states": state, "active": flags},
        )
        result = namespace["propagate"](core, 2.0)
        np.testing.assert_allclose(result["states"], np.full((1, 6), 2.0), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(core.checkpoints[1.0][0], accepted)
        np.testing.assert_array_equal(core.checkpoints[10.0][0], later)


class ProcessFixture:
    def __init__(self):
        self.pid = 1
        self.exited = threading.Event()
        self.code = 0

    def poll(self):
        return self.code if self.exited.is_set() else None

    def wait(self):
        self.exited.wait()
        return self.code


class WorkerFixture:
    def __init__(self, snapshot=None):
        self.process = ProcessFixture()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.closed = False
        self.close_started = threading.Event()
        self.close_gate = threading.Event()
        self.snapshot = snapshot
        self.mode = "dynamics"

    def request(self, et):
        self.future = Future()
        return True

    def initialize(self, et):
        self.future = Future()
        self.future.set_result(copy.deepcopy(self.snapshot))
        return self.future

    def paths(self, year):
        return Future()

    def seed(self, et):
        return copy.deepcopy(self.snapshot)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.close_started.set()

        def finish():
            self.close_gate.wait()
            self.process.exited.set()

        self.pool.submit(finish)
        self.pool.shutdown(wait=False)


class ProviderRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        environment = patch.dict(os.environ, {"OBS_PROVIDER_PROGRESS_S": ".005"})
        environment.start()
        self.addCleanup(environment.stop)
        self.names = ["Sun", "Earth", "Moon", "Target"]
        self.epoch = datetime(2000, 1, 1, 12)
        self.convert = lambda utc: (datetime.fromisoformat(utc) - self.epoch).total_seconds()
        self.events = []
        self.workers = []
        self.snapshot = {
            "et": 0.0,
            "clock": {"utc": self.epoch.isoformat()},
            "branch": "builtin-fixture",
            "branch_seed_et": 0.0,
            "mode": "dynamics",
            "states": np.array([[0, 0, 0, 0, 0, 0], [100, 0, 0, 0, 10, 0], [101, 0, 0, 0, 11, 0], [105, 0, 0, 0, 10.5, 0]], dtype=np.float64),
            "active": np.ones(4, dtype=bool),
            "orientations": {name: np.eye(3) for name in self.names},
            "frame_kinematics": {"sun_earth_rotating": {"angular_velocity_inertial_rad_s": [0, 0, 0.1]}},
        }
        self.worker = self.worker_factory()
        self.adapter = ProviderRuntime(
            self.names,
            self.convert,
            ("builtin", "v1", "fixture"),
            lambda: self.worker,
            {"source": "analytic lifecycle fixture"},
            lambda event, **values: self.events.append((event, values)),
        )
        self.adapter.accept_builtin(self.snapshot, self.adapter.lease)

    def worker_factory(self):
        worker = WorkerFixture(self.snapshot)
        self.workers.append(worker)
        return worker

    async def asyncTearDown(self):
        for worker in self.workers:
            worker.close_gate.set()
            worker.close()
        for worker in self.workers:
            await asyncio.to_thread(worker.pool.shutdown, wait=True)

    async def until(self, predicate):
        started = time.perf_counter()
        while not predicate():
            if time.perf_counter() - started > knob("OBS_PROVIDER_TEST_STALL_S", 5.0):
                self.fail("fixture stopped progressing")
            await asyncio.sleep(0)

    async def test_rejected_candidate_preserves_accepted_truth_and_clears_only_owned_request(self):
        before = self.adapter.snapshot()
        packet_before = self.adapter.export_packet()
        sequence = self.adapter.sequence
        boundary = self.adapter.boundary
        future = self.adapter.request(1.0)
        candidate = copy.deepcopy(self.snapshot)
        candidate["et"] = 1.0
        candidate["states"][3, 0] += 1.0
        future.set_result(candidate)
        facade = NativePhysics(self.adapter)
        receipt = facade.reject(future, facade.lease, "paired inspector interval failed")
        self.assertEqual(receipt["candidate_epoch_tdb_s"], 1.0)
        self.assertEqual(receipt["candidate"]["states"][3][0], 106.0)
        self.assertIs(self.adapter.snapshot(), before)
        self.assertIs(self.adapter.boundary, boundary)
        self.assertEqual(self.adapter.export_packet(), packet_before)
        self.assertEqual(self.adapter.sequence, sequence)
        self.assertIsNone(self.worker.future)
        self.assertNotIn(future, self.adapter.pending)
        self.assertEqual(self.events[-1][0], "provider.snapshot.rejected")
        self.assertFalse(receipt["accepted_state_changed"])
        with self.assertRaisesRegex(RuntimeError, "current completed owned"):
            facade.reject(future, facade.lease, "duplicate")
        retry = self.adapter.request(0.5)
        self.assertIsNotNone(retry)
        retry.set_result(self.snapshot)

    async def test_rejection_refuses_pending_foreign_stale_and_seed_requests(self):
        future = self.adapter.request(1.0)
        with self.assertRaisesRegex(RuntimeError, "current completed owned"):
            self.adapter.reject_builtin(future, self.adapter.lease, "not complete")
        future.set_result(self.snapshot)
        with self.assertRaisesRegex(RuntimeError, "stale built-in"):
            self.adapter.reject_builtin(future, object(), "wrong lease")
        foreign = Future()
        foreign.set_result(self.snapshot)
        with self.assertRaisesRegex(RuntimeError, "current completed owned"):
            self.adapter.reject_builtin(foreign, self.adapter.lease, "wrong future")
        with self.assertRaises(ValueError):
            self.adapter.reject_builtin(future, self.adapter.lease, " ")
        self.assertIs(self.worker.future, future)
        self.assertIn(future, self.adapter.pending)
        self.adapter.reject_builtin(future, self.adapter.lease, "completed fixture")
        seed = self.adapter.initialize(0.0, "explicit fixture seed")
        with self.assertRaisesRegex(RuntimeError, "propagation request"):
            self.adapter.reject_builtin(seed, self.adapter.lease, "cannot silently restore old branch")
        self.assertIs(self.worker.future, seed)
        self.assertIn(seed, self.adapter.pending)

    async def test_failed_request_rejection_records_failure_without_publishing_epoch(self):
        before = self.adapter.snapshot()
        future = self.adapter.request(1.0)
        future.set_exception(ValueError("force model rejected state"))
        receipt = self.adapter.reject_builtin(future, self.adapter.lease, "retain accepted checkpoint")
        self.assertEqual(receipt["failure"], "ValueError: force model rejected state")
        self.assertIsNone(receipt["candidate"])
        self.assertEqual(receipt["candidate_epoch_tdb_s"], 1.0)
        self.assertIs(self.adapter.snapshot(), before)
        self.assertFalse(self.adapter.pending)
        self.assertIsNone(self.worker.future)

    async def test_failed_rejection_logging_does_not_release_request(self):
        future = self.adapter.request(1.0)
        future.set_result(self.snapshot)
        with patch.object(self.adapter, "emit", side_effect=OSError("evidence storage unavailable")):
            with self.assertRaisesRegex(OSError, "evidence storage unavailable"):
                self.adapter.reject_builtin(future, self.adapter.lease, "fixture")
        self.assertIs(self.worker.future, future)
        self.assertIn(future, self.adapter.pending)

    def external(self):
        offer = self.adapter.offer_external(("external", "v1", "consumer"))
        lease = self.adapter.offers[offer["provider"]["lease_id"]][1]
        packet = packet_from_snapshot(self.snapshot, self.names, lease, 0, {"source": "recorded analytic fixture"})
        packet["state_kind"] = "recorded"
        return offer, packet

    async def transfer(self):
        offer, packet = self.external()
        self.worker.close_gate.set()
        await self.adapter.handoff(offer, packet, kind="packet_only")
        return packet

    async def test_invalid_first_packet_leaves_builtin_running_and_owned(self):
        offer, packet = self.external()
        packet["bodies"]["Target"]["position_m"] = [np.nan, 0.0, 0.0]
        with self.assertRaises(ValueError):
            await self.adapter.handoff(offer, packet, kind="packet_only")
        self.assertEqual(self.adapter.mode, "builtin")
        self.assertFalse(self.worker.closed)
        self.assertEqual(self.adapter.query("Target")["provider"]["id"], "builtin")

    async def test_lease_switch_waits_for_pending_work_process_exit_and_executor_join(self):
        old_boundary = self.adapter.boundary
        old_lease = self.adapter.lease
        old_packet = packet_from_snapshot(self.snapshot, self.names, old_lease, 1, {"source": "late analytic result"})
        future = self.adapter.request(1.0)
        offer, packet = self.external()
        task = asyncio.create_task(self.adapter.handoff(offer, packet, kind="packet_only"))
        await self.until(lambda: self.adapter.mode == "quiescing")
        with self.assertRaisesRegex(RuntimeError, "quiesced"):
            self.adapter.request(2.0)
        self.assertFalse(self.worker.closed)
        self.assertEqual(self.adapter.query("Target")["provider"], old_lease.identity())
        future.set_result(self.snapshot)
        await self.until(self.worker.close_started.is_set)
        self.assertFalse(task.done())
        self.assertIsNone(self.worker.process.poll())
        self.assertEqual(old_boundary.ownership()["Target"]["provider"], old_lease.identity())
        self.worker.close_gate.set()
        await task
        self.assertEqual(self.worker.process.poll(), 0)
        self.assertEqual(self.adapter.query("Target")["provider"]["id"], "external")
        with self.assertRaisesRegex(RuntimeError, "stale or released"):
            old_boundary.publish(old_lease, old_packet)
        with self.assertRaisesRegex(RuntimeError, "quiesced"):
            self.adapter.accept_builtin(self.snapshot, old_lease)

    async def test_cancelled_handoff_finishes_drain_and_keeps_old_lease(self):
        old = self.adapter.lease
        future = self.adapter.request(1.0)
        offer, packet = self.external()
        task = asyncio.create_task(self.adapter.handoff(offer, packet, kind="packet_only"))
        await self.until(lambda: self.adapter.mode == "quiescing")
        task.cancel()
        await asyncio.sleep(0)
        future.set_result(self.snapshot)
        await self.until(self.worker.close_started.is_set)
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.worker.close_gate.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.adapter.mode, "stopped")
        self.assertEqual(self.adapter.lease, old)
        self.assertEqual(self.worker.process.poll(), 0)

    async def test_failed_worker_exit_never_grants_external_ownership(self):
        old = self.adapter.lease
        self.worker.process.code = 3
        self.worker.close_gate.set()
        offer, packet = self.external()
        with self.assertRaisesRegex(RuntimeError, "status 3"):
            await self.adapter.handoff(offer, packet, kind="packet_only")
        self.assertEqual(self.adapter.lease, old)
        self.assertEqual(self.adapter.mode, "stopped")

    async def test_retained_worker_close_future_failure_prevents_handoff(self):
        old = self.adapter.lease
        close = self.worker.close
        failure = Future()
        failure.set_exception(RuntimeError("worker protocol cleanup failed"))

        def failing_close():
            close()
            return failure

        self.worker.close = failing_close
        self.worker.close_gate.set()
        offer, packet = self.external()
        with self.assertRaisesRegex(RuntimeError, "protocol cleanup failed"):
            await self.adapter.handoff(offer, packet, kind="packet_only")
        self.assertEqual(self.worker.process.poll(), 0)
        self.assertEqual(self.adapter.lease, old)

    async def test_frozen_packets_are_retained_without_copies_and_queries_stay_plain(self):
        from types import MappingProxyType

        from observatory.state_provider import immutable, serializable

        frozen = immutable({"a": [1, 2], "b": {"c": np.zeros(3)}})
        self.assertIs(immutable(frozen), frozen)
        self.assertIsInstance(self.adapter.provenance, MappingProxyType)
        self.assertIsInstance(self.adapter.packet(), MappingProxyType)
        retained = self.adapter.boundary.latest["Target"]["packet"]
        self.assertIsInstance(retained, MappingProxyType)
        self.assertIs(retained["provenance"], self.adapter.provenance)
        with self.assertRaises(TypeError):
            retained["sequence"] = 99
        answer = self.adapter.query("Target")
        self.assertEqual(json.loads(json.dumps(answer))["provider"], serializable(retained["provider"]))
        self.assertIsInstance(answer["provenance"], dict)

    async def test_reverse_seek_publishes_a_recorded_packet_without_editing_shared_provenance(self):
        earlier = copy.deepcopy(self.snapshot)
        earlier["et"] = self.snapshot["et"] - 10.0
        earlier["clock"] = {"utc": "2000-01-01T11:59:50"}
        future = self.adapter.request(earlier["et"])
        future.set_result(earlier)
        self.adapter.accept_builtin(earlier, self.adapter.lease, future)
        packet = self.adapter.packet()
        self.assertEqual(packet["state_kind"], "recorded")
        self.assertIn("no reverse force integration", packet["provenance"]["navigation"])
        self.assertNotIn("navigation", self.adapter.provenance)

    async def test_immutable_snapshot_has_no_writable_array_escape(self):
        saved = self.adapter.snapshot()
        self.snapshot["states"][3, 0] = 999.0
        self.assertEqual(saved["states"][3, 0], 105.0)
        with self.assertRaises(TypeError):
            saved["branch"] = "changed"
        with self.assertRaises(ValueError):
            saved["states"].setflags(write=True)
        self.assertEqual(self.adapter.query("Target")["position_m"][0], 105.0)

    async def test_external_replay_and_failed_packet_do_not_change_last_state(self):
        packet = await self.transfer()
        packet["sequence"] = 1
        packet["bodies"]["Target"]["position_m"][0] = 106.0
        self.adapter.publish_external(packet)
        packet["bodies"]["Target"]["position_m"][0] = 999.0
        self.assertEqual(self.adapter.packet()["bodies"]["Target"]["position_m"][0], 106.0)
        with self.assertRaisesRegex(ValueError, "sequence"):
            self.adapter.publish_external(packet)
        self.assertEqual(self.adapter.query("Target")["position_m"][0], 106.0)

    async def test_external_snapshot_keeps_inactive_coordinates_unavailable(self):
        offer, packet = self.external()
        packet["bodies"]["Target"] = {
            "active": False,
            "position_m": None,
            "velocity_m_s": None,
            "body_to_inertial": None,
            "angular_velocity_inertial_rad_s": None,
        }
        self.worker.close_gate.set()
        await self.adapter.handoff(offer, packet, kind="packet_only")
        snapshot = self.adapter.snapshot()
        self.assertTrue(np.isnan(snapshot["states"][3]).all())
        self.assertFalse(snapshot["active"][3])
        self.assertNotIn("Target", snapshot["orientations"])
        self.assertNotIn("force_budget", snapshot)
        self.assertEqual(snapshot["mode"], "external")
        with self.assertRaises(ValueError):
            snapshot["states"].setflags(write=True)

    async def test_builtin_result_cannot_be_substituted_for_another_request(self):
        future = self.adapter.request(1.0)
        future.set_result(self.snapshot)
        with self.assertRaisesRegex(ValueError, "result of its owned request"):
            self.adapter.accept_builtin(copy.deepcopy(self.snapshot), self.adapter.lease, future)
        self.adapter.accept_builtin(self.snapshot, self.adapter.lease, future)
        self.assertFalse(self.adapter.pending)

    async def test_frame_aware_truth_is_available_without_camera_inputs(self):
        await self.transfer()
        query = self.adapter.query("Target", "sun_earth_rotating")
        np.testing.assert_allclose(query["velocity_m_s"], np.zeros(3), atol=1e-15)
        self.assertEqual(query["classification"], "truth_label")

    async def test_resume_requires_explicit_reseed_and_rejects_old_builtin_publication(self):
        old = self.adapter.lease
        await self.transfer()
        with self.assertRaisesRegex(ValueError, "explicit reason"):
            await self.adapter.resume_builtin(("builtin", "v1", "resumed"), self.worker_factory, 0.0, "", {"source": "fixture"})
        receipt = await self.adapter.resume_builtin(
            ("builtin", "v1", "resumed"), self.worker_factory, 0.0, "reference initial condition restart", {"source": "analytic fixture"}
        )
        self.assertEqual(self.adapter.mode, "builtin")
        self.assertNotEqual(receipt["provider"], old.identity())
        self.assertFalse(self.events[-1][1]["continuity"])
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.adapter.accept_builtin(self.snapshot, old)

    async def test_local_external_process_must_exit_before_new_worker_starts(self):
        offer, packet = self.external()
        process = ProcessFixture()
        self.worker.close_gate.set()
        order = []

        def stop():
            order.append("external stopped")
            process.exited.set()

        await self.adapter.handoff(offer, packet, kind="local_process", process=process, stop=stop)

        def factory():
            self.assertEqual(process.poll(), 0)
            order.append("builtin started")
            return self.worker_factory()

        await self.adapter.resume_builtin(("builtin", "v1", "resumed"), factory, 0.0, "restart", {"source": "fixture"})
        self.assertEqual(order, ["external stopped", "builtin started"])

    async def test_close_revokes_only_after_worker_has_terminated(self):
        lease = self.adapter.lease
        task = asyncio.create_task(self.adapter.close())
        await self.until(self.worker.close_started.is_set)
        self.assertFalse(task.done())
        self.assertEqual(self.adapter.boundary.ownership()["Target"]["provider"], lease.identity())
        self.worker.close_gate.set()
        await task
        self.assertEqual(self.adapter.mode, "closed")
        self.assertFalse(self.adapter.boundary.ownership())

    async def test_completed_result_cannot_be_overwritten_before_acceptance(self):
        future = self.adapter.request(1.0)
        future.set_result(self.snapshot)
        self.assertIsNone(self.adapter.request(2.0))
        self.assertIs(self.worker.future, future)
        with self.assertRaisesRegex(RuntimeError, "accept the owned result"):
            self.adapter.initialize(2.0, "explicit reseed")
        with self.assertRaisesRegex(RuntimeError, "requires its completed future"):
            self.adapter.accept_builtin(self.snapshot, self.adapter.lease)
        self.adapter.accept_builtin(self.snapshot, self.adapter.lease, future)
        self.assertIsNotNone(self.adapter.request(2.0))
        self.worker.future.set_result(self.snapshot)

    async def test_native_adoption_preserves_worker_and_copies_existing_snapshot(self):
        worker = self.worker_factory()
        events = []
        facade = NativePhysics.adopt(
            self.names,
            self.convert,
            ("native", "v1", "live"),
            worker,
            self.snapshot,
            {"source": "settled analytic fixture"},
            lambda event, **values: events.append((event, values)),
            all_work_settled=True,
        )
        self.assertIs(facade.provider.worker, worker)
        self.assertFalse(worker.closed)
        self.assertEqual(facade.mode, "dynamics")
        self.assertEqual(facade.seed_et, 0.0)
        self.assertEqual(events[0][0], "provider.builtin.adopted")
        self.snapshot["states"][3, 0] = 999.0
        self.assertEqual(facade.provider.snapshot()["states"][3, 0], 105.0)
        worker.close_gate.set()
        await facade.close()

    async def test_native_adoption_requires_explicit_settled_state_and_no_unconsumed_future(self):
        worker = self.worker_factory()
        args = (self.names, self.convert, ("native", "v1", "live"), worker, self.snapshot, {"source": "fixture"}, lambda *args, **kwargs: None)
        with self.assertRaisesRegex(RuntimeError, "settled"):
            NativePhysics.adopt(*args, all_work_settled=False)
        worker.future = Future()
        worker.future.set_result(self.snapshot)
        with self.assertRaisesRegex(RuntimeError, "unconsumed"):
            NativePhysics.adopt(*args, all_work_settled=True)
        self.assertFalse(worker.closed)

    async def test_native_adoption_invalid_packet_does_not_stop_existing_worker(self):
        worker = self.worker_factory()
        invalid = copy.deepcopy(self.snapshot)
        invalid["states"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            NativePhysics.adopt(
                self.names, self.convert, ("native", "v1", "live"), worker, invalid, {"source": "fixture"}, lambda *args, **kwargs: None, all_work_settled=True
            )
        self.assertIsNone(worker.process.poll())
        self.assertFalse(worker.closed)

    async def test_native_facade_preserves_default_temporal_call_surface(self):
        facade = NativePhysics(self.adapter)
        lease = facade.lease
        self.assertTrue(facade.request(1.0))
        future = facade.future
        future.set_result(self.snapshot)
        with self.assertRaisesRegex(RuntimeError, "settle owned"):
            facade.mode = "reference"
        result = facade.accept(future.result(), lease, future)
        self.assertIsNone(facade.future)
        self.assertEqual(result["branch"], facade.branch)
        facade.mode = "reference"
        self.assertEqual(self.worker.mode, "reference")
        future = facade.paths(2026)
        future.set_result({"calendar": 2026})
        self.assertEqual(facade.complete_auxiliary(future), {"calendar": 2026})
        self.assertFalse(self.adapter.pending)

    async def test_native_fresh_seed_claims_before_worker_creation(self):
        worker = self.worker_factory()
        events = []
        facade = NativePhysics.create(
            self.names, self.convert, ("native", "v1", "new"), lambda: worker, {"source": "fixture"}, lambda event, **values: events.append((event, values))
        )
        snapshot = facade.seed(0.0)
        self.assertEqual(facade.provider.query("Target")["position_m"][0], 105.0)
        self.assertEqual(snapshot["mode"], "dynamics")
        worker.close_gate.set()
        await facade.close()

    async def test_external_facade_never_exposes_previous_worker_identity_or_seed(self):
        facade = NativePhysics(self.adapter)
        await self.transfer()
        self.assertEqual(facade.mode, "external")
        self.assertIsNone(facade.future)
        self.assertIsNone(facade.process)
        self.assertIsNone(facade.directory)
        self.assertIsNone(facade.seed_et)
        self.assertEqual(facade.session, "consumer")
        for action in (lambda: facade.request(1.0), lambda: facade.initialize(0.0), lambda: facade.paths(2026), lambda: facade.seed(0.0)):
            with self.assertRaisesRegex(RuntimeError, "quiesced"):
                action()
        with self.assertRaisesRegex(RuntimeError, "quiesced"):
            facade.mode = "dynamics"
        self.assertFalse(facade.provider.snapshot()["diagnostics"]["force_budget"]["available"])

    async def test_packet_export_is_json_compatible_and_detached(self):
        packet = self.adapter.export_packet()
        json.dumps(packet, allow_nan=False)
        packet["bodies"]["Target"]["position_m"][0] = 999.0
        self.assertEqual(self.adapter.query("Target")["position_m"][0], 105.0)
        before = serializable(self.adapter.snapshot())
        before["states"][3][0] = 998.0
        self.assertEqual(self.adapter.snapshot()["states"][3, 0], 105.0)

    async def test_external_process_exit_refuses_new_packet_and_reports_retained_state(self):
        offer, packet = self.external()
        process = ProcessFixture()
        self.worker.close_gate.set()
        await self.adapter.handoff(offer, packet, kind="local_process", process=process, stop=process.exited.set)
        process.code = 7
        process.exited.set()
        packet["sequence"] = 1
        packet["bodies"]["Target"]["position_m"][0] = 999.0
        with self.assertRaisesRegex(RuntimeError, "has exited"):
            self.adapter.publish_external(packet)
        status = self.adapter.status()
        self.assertFalse(status["can_publish"])
        self.assertEqual(status["external_process"]["exit_code"], 7)
        self.assertEqual(self.adapter.query("Target")["position_m"][0], 105.0)

    async def test_external_process_exit_during_drain_never_receives_ownership(self):
        old = self.adapter.lease
        offer, packet = self.external()
        process = ProcessFixture()
        task = asyncio.create_task(self.adapter.handoff(offer, packet, kind="local_process", process=process, stop=process.exited.set))
        await self.until(self.worker.close_started.is_set)
        process.exited.set()
        self.worker.close_gate.set()
        with self.assertRaisesRegex(RuntimeError, "before ownership transfer"):
            await task
        self.assertEqual(self.adapter.lease, old)
        self.assertIsNone(self.adapter.external)

    async def test_tampered_offer_identity_never_quiesces_builtin(self):
        offer, packet = self.external()
        offer["provider"]["session"] = "wrong"
        with self.assertRaisesRegex(ValueError, "provisional provider identity"):
            await self.adapter.handoff(offer, packet, kind="packet_only")
        self.assertEqual(self.adapter.mode, "builtin")
        self.assertFalse(self.worker.closed)


class WorkerCloseTests(unittest.TestCase):
    def test_completion_future_retains_cleanup_failure_and_is_idempotent(self):
        from observatory.physics_service import ProcessPropagator

        with tempfile.TemporaryDirectory() as directory:
            worker = ProcessPropagator.__new__(ProcessPropagator)
            worker.directory = Path(directory)
            worker.session = "fixture"
            worker.closed = False
            worker.pool = ThreadPoolExecutor(max_workers=1)
            worker.process = ProcessFixture()
            worker.log = io.StringIO()
            worker.process.stdin = io.StringIO()
            worker.process.stdout = io.StringIO()

            def fail(command):
                worker.process.exited.set()
                raise RuntimeError("owned close failure")

            worker._exchange = fail
            future = worker.close()
            self.assertIs(worker.close(), future)
            with self.assertRaisesRegex(RuntimeError, "owned close failure"):
                future.result()
            worker.pool.shutdown(wait=True)
            self.assertTrue(worker.log.closed)
            self.assertTrue(worker.process.stdin.closed)
            self.assertTrue(worker.process.stdout.closed)


class PropagationChainTests(unittest.TestCase):
    def test_chain_is_the_same_sequential_propagation_with_decorated_intermediates(self):
        from observatory.physics_worker import propagate_chain

        calls = []

        class Physics:
            def propagate(self, et):
                calls.append(et)
                return {"et": et, "states": [[et]]}

        result = propagate_chain(Physics(), [105, 110.0, 115.0], lambda snapshot: {**snapshot, "decorated": True})
        # every epoch was propagated once, in order, exactly as three single requests would have been
        self.assertEqual(calls, [105.0, 110.0, 115.0])
        self.assertEqual(result["et"], 115.0)
        self.assertEqual([row["et"] for row in result["intermediate_snapshots"]], [105.0, 110.0])
        self.assertTrue(all(row["decorated"] for row in result["intermediate_snapshots"]))
        self.assertNotIn("decorated", result)
        for epochs in ([110.0], [110.0, 110.0], [115.0, 110.0]):
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                propagate_chain(Physics(), epochs, lambda snapshot: snapshot)

    def test_process_propagator_request_sends_one_chain_exchange_and_the_adapter_records_it(self):
        from observatory.physics_service import ProcessPropagator

        worker = ProcessPropagator.__new__(ProcessPropagator)
        worker.closed = False
        worker.future = None
        worker.mode = "reference"
        worker.branch = "fixture-branch"
        worker.pool = ThreadPoolExecutor(max_workers=1)
        exchanges = []

        def exchange(command, **params):
            exchanges.append((command, params))
            return {"et": params.get("et", params.get("epochs", [None])[-1]), "states": [[0.0]], "mode": "reference", "branch": "fixture-branch"}

        worker._exchange = exchange
        self.assertTrue(worker.request(130.0, via=[110.0, 120.0]))
        worker.future.result()
        self.assertEqual(exchanges, [("propagate_chain", {"epochs": [110.0, 120.0, 130.0], "mode": "reference", "branch": "fixture-branch"})])
        self.assertTrue(worker.request(135.0))
        worker.future.result()
        self.assertEqual(exchanges[-1], ("propagate", {"et": 135.0, "mode": "reference", "branch": "fixture-branch"}))
        worker.pool.shutdown(wait=True)

        adapter = ProviderRuntime.__new__(ProviderRuntime)
        adapter._configure(("Sun",), lambda value: 0.0, ("fixture", "1", "session"), {"source": "fixture"}, lambda *a, **k: None)
        adapter.worker = SimpleNamespace(future=None, branch="fixture-branch")
        calls = []

        def request(et, via=None):
            calls.append((et, via))
            adapter.worker.future = Future()
            return True

        adapter.worker.request = request
        adapter.mode = "builtin"
        future = adapter.request(130.0, via=[110, 120.0])
        self.assertEqual(calls, [(130.0, [110.0, 120.0])])
        self.assertEqual(adapter.request_records[future]["kind"], "propagate_chain")
        self.assertEqual(adapter.request_records[future]["via_epochs_tdb_s"], [110.0, 120.0])
        adapter.worker.future = None
        future = adapter.request(140.0)
        self.assertEqual(calls[-1], (140.0, None))
        self.assertEqual(adapter.request_records[future]["kind"], "propagate")
        self.assertIsNone(adapter.request_records[future]["via_epochs_tdb_s"])


class RecordedProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_retained_physical_packet_and_real_cpu_process_handoff(self):
        path = os.environ.get("OBS_PROVIDER_RECORDED_PACKET")
        attempt = os.environ.get("OBS_PROVIDER_ATTEMPT")
        if not path or not attempt:
            self.skipTest("Set OBS_PROVIDER_RECORDED_PACKET and OBS_PROVIDER_ATTEMPT for retained-source validation")
        from observatory.ephemeris import Reference

        path = Path(path)
        manifest = json.loads((path.parent / "manifest.json").read_text())
        record = next(item for item in manifest["files"] if item["path"] == str(path))
        self.assertEqual(sha256(path), record["sha256"])
        packet = json.loads(path.read_text())
        reference = Reference(Path(attempt), json.loads((Path(attempt) / "outputs/config.json").read_text()))
        names = reference.names
        snapshot = {
            "et": packet["epoch"]["tdb_et_s"],
            "clock": {"utc": packet["epoch"]["utc"]},
            "mode": "reference",
            "branch": packet["branch"],
            "states": np.asarray(
                [[*(packet["bodies"][name]["position_m"] or [np.nan] * 3), *(packet["bodies"][name]["velocity_m_s"] or [np.nan] * 3)] for name in names]
            ),
            "active": np.asarray([packet["bodies"][name]["active"] for name in names]),
            "orientations": {name: np.asarray(packet["bodies"][name]["body_to_inertial"]) for name in names if packet["bodies"][name]["active"]},
            "frame_kinematics": packet["frame_kinematics"],
        }
        process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.readline()"], stdin=subprocess.PIPE, text=True)
        pool = ThreadPoolExecutor(max_workers=1)

        class Worker:
            future = None

            def close(self):
                pool.submit(lambda: (process.stdin.write("stop\n"), process.stdin.flush(), process.wait(), process.stdin.close()))
                pool.shutdown(wait=False)

        worker = Worker()
        worker.process = process
        worker.pool = pool
        adapter = ProviderRuntime(
            names,
            reference.epoch,
            ("retained-fixture", "v1", "fixture"),
            lambda: worker,
            packet["provenance"],
            lambda event, **values: print(json.dumps({"event": event, **values}), flush=True),
        )
        adapter.accept_builtin(snapshot, adapter.lease)
        before = {name: adapter.query(name, "earth") for name in reference.crafts if packet["bodies"][name]["active"]}
        offer = adapter.offer_external(("recorded-consumer", "v1", "fixture"))
        packet["provider"] = offer["provider"]
        packet["sequence"] = 0
        try:
            await adapter.handoff(offer, packet, kind="packet_only")
            self.assertEqual(process.poll(), 0)
            for name, query in before.items():
                np.testing.assert_array_equal(adapter.query(name, "earth")["position_m"], query["position_m"])
            await adapter.close()
        finally:
            if process.poll() is None:
                process.stdin.write("stop\n")
                process.stdin.flush()
                await asyncio.to_thread(process.wait)
                process.stdin.close()
            await asyncio.to_thread(pool.shutdown, wait=True)


if __name__ == "__main__":
    unittest.main()
