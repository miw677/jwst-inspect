"""Verify inspector ownership and lifecycle boundaries without opening Kit."""

import ast
import asyncio
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

STUDY = Path(__file__).resolve().parents[2]
from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.common import PendingAction, sha256
from observatory.encounter_runtime import EncounterRuntime, physical_engineering
from observatory.recording_replay import exterior_substitution

ATTEMPT = Path(os.environ["OBS_ATTEMPT"]) if os.environ.get("OBS_ATTEMPT") else None
if ATTEMPT is None:
    # the source-backed tests read retained inputs of one attempt; the component suite runner exports its root, a bare run skips them
    raise unittest.SkipTest("OBS_ATTEMPT names the attempt root whose retained inputs these tests read")
MANIFEST = Path(current_adapter(ATTEMPT)["manifest"])
CONFIG = STUDY / "config/observatory/encounter_jwst.json"


def packet(et=100.0, branch="unit-lifecycle"):
    return {
        "et": et,
        "environment_branch": branch,
        "phase": "approach",
        "status": "running",
        "body_state": [1000.0, 2000.0, 3000.0, 0.0, 0.0, 0.0],
        "body_to_inertial": np.eye(3).tolist(),
        "solver_owner": "unit-lifecycle-fixture",
    }


class ControlledPool:
    def __init__(self, **kwargs):
        self.jobs = []
        self.stopped = False

    def submit(self, callback):
        future = Future()
        future.set_running_or_notify_cancel()
        self.jobs.append((callback, future))
        return future

    def shutdown(self, wait):
        self.stopped = True


class ControlledService:
    def __init__(self, engineering, config, directory, receipt_lag=0):
        self.engineering = engineering
        self.directory = directory
        directory.mkdir(parents=True)
        self.closing = False
        self.close_future = Future()
        self.close_calls = 0

    def close(self):
        self.closing = True
        self.close_calls += 1
        return self.close_future

    def initialize(self, environment, target):
        self.environment = environment
        future = Future()
        future.set_result(packet(environment["et"], environment["branch"]))
        return future

    def request_advance(self, environment):
        return self.initialize(environment, "JWST")


class EncounterRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        fixture_root = ATTEMPT / "outputs/validation/encounter_runtime_fixtures"
        fixture_root.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=fixture_root)
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1000.0)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(self.stage, "/World")
        UsdGeom.Xform.Define(self.stage, "/World/Unrelated")
        self.holds = {}
        self.tasks = []

        def hold(owner, reason):
            self.holds[owner] = reason
            return owner

        def release(token):
            self.holds.pop(token)

        def track(coroutine, name):
            task = asyncio.create_task(coroutine)
            self.tasks.append(task)
            return task

        self.r = SimpleNamespace(
            root=Path(self.directory.name),
            session="unit-lifecycle",
            stage_path="anonymous USD unit fixture",
            stage=self.stage,
            playing=False,
            physics=SimpleNamespace(future=None, provider=SimpleNamespace(status=lambda: {"provider": "unit-lifecycle-fixture"})),
            transition=None,
            capture_hold=None,
            snapshot={"et": 100.0, "branch": "unit-lifecycle", "states": np.zeros((1, 6))},
            ref=SimpleNamespace(indices={"Sun": 0}),
            telescope_geometry=lambda name: {"minimum_m": [-1.0, -1.0, -1.0], "maximum_m": [1.0, 1.0, 1.0]},
            acquire_transport_hold=hold,
            release_transport_hold=release,
            track_task=track,
            activity=Mock(),
            origin=np.zeros(3),
            frame_r=np.eye(3),
            units=1000.0,
            focus="JWST",
        )
        self.schema_patch = patch.dict(sys.modules, {"usd.schema.render_settings.rtx": SimpleNamespace(apply_rtx_schemas=Mock())})
        self.schema_patch.start()
        self.pool_patch = patch("observatory.encounter_runtime.ThreadPoolExecutor", ControlledPool)
        self.pool_patch.start()
        self.service_patch = patch("observatory.encounter_service.EncounterService", ControlledService)
        self.service_patch.start()
        self.adapter = EncounterRuntime(self.r)

    async def asyncTearDown(self):
        service = self.adapter.service
        if service is not None and not service.close_future.done():
            service.close_future.set_result({"status": "closed"})
        for _, future in self.adapter.pool.jobs:
            if not future.done():
                future.set_exception(RuntimeError("unit fixture teardown"))
        for task in self.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.adapter.pool.shutdown(wait=False)
        self.pool_patch.stop()
        self.service_patch.stop()
        self.schema_patch.stop()
        self.directory.cleanup()

    async def pump(self):
        for _ in range(8):
            await asyncio.sleep(0)

    async def initialized(self, manifest=MANIFEST, config=CONFIG):
        action = self.adapter.initialize(manifest, config)
        await self.pump()
        self.adapter.future.set_result(packet())
        await self.pump()
        service = self.adapter.service
        if service is not None and service.closing and not service.close_future.done():
            service.close_future.set_result({"status": "closed after composition failure"})
        result = await action.future
        self.assertFalse(result["busy"])
        self.assertFalse(self.holds)
        return self.adapter

    async def test_source_composition_reuse_and_physical_pose_in_kilometre_stage(self):
        from observatory.build import apply_inspector_asset

        receipt = apply_inspector_asset(self.stage, MANIFEST)
        before = list(self.stage.Traverse())
        adapter = await self.initialized()
        self.assertEqual(list(self.stage.Traverse()), before)
        self.assertEqual(adapter.receipt["sha256"], receipt["sha256"])
        prim = self.stage.GetPrimAtPath("/World/Inspector")
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        self.assertEqual(len(ops), 2)
        self.assertEqual(ops[0].Get(), Gf.Vec3d(1.0, 2.0, 3.0))
        self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(), "inherited")
        self.assertEqual(adapter.packet["et"], self.r.snapshot["et"])
        self.assertTrue(adapter.active)

    async def test_transform_restore_retains_edits_and_preserves_owned_pose(self):
        adapter = await self.initialized()
        self.r.recorder = SimpleNamespace(busy=False)
        root = self.stage.GetPrimAtPath("/World/Inspector")
        mesh = next(prim for prim in self.stage.Traverse() if prim.IsA(UsdGeom.Mesh) and prim.GetPath().HasPrefix(root.GetPath()))
        UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(0.3, 9.0, 0.0))
        with self.assertRaisesRegex(ValueError, "geometry"):
            adapter.verify_geometry()
        pose = UsdGeom.Xformable(root).GetLocalTransformation()
        packet_before = copy.deepcopy(adapter.packet)
        cameras_before = [UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).GetLocalTransformation() for path in adapter.receipt["cameras"]]
        result = adapter.restore_geometry()
        self.assertTrue(result["geometry_integrity"]["passed"])
        self.assertEqual(adapter.packet, packet_before)
        self.assertEqual(UsdGeom.Xformable(root).GetLocalTransformation(), pose)
        self.assertEqual(cameras_before, [UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).GetLocalTransformation() for path in adapter.receipt["cameras"]])
        receipt = json.loads(Path(result["receipt"]).read_text())
        self.assertTrue(receipt["layers"])
        for row in receipt["layers"]:
            layer = Sdf.Layer.FindOrOpen(row["backup"])
            self.assertEqual(sha256(row["backup"]), row["sha256"])
            self.assertTrue(layer.GetPrimAtPath(mesh.GetPath()))

    async def test_transform_restore_rolls_back_when_acceptance_fails(self):
        adapter = await self.initialized()
        self.r.recorder = SimpleNamespace(busy=False)
        mesh = next(prim for prim in self.stage.Traverse() if prim.IsA(UsdGeom.Mesh))
        UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(0.3, 9.0, 0.0))
        before = self.stage.GetRootLayer().ExportToString()
        with patch("observatory.veritas_asset.require_geometry_integrity", side_effect=ValueError("acceptance failed")):
            with self.assertRaisesRegex(ValueError, "acceptance failed"):
                adapter.restore_geometry()
        self.assertEqual(before, self.stage.GetRootLayer().ExportToString())

    async def test_cancelled_initialization_keeps_hold_until_worker_and_service_drain(self):
        action = self.adapter.initialize(MANIFEST, CONFIG)
        await self.pump()
        service = self.adapter.service
        worker = self.adapter.future
        action.future.cancel()
        await self.pump()
        self.assertFalse(worker.cancelled())
        self.assertTrue(self.holds)
        self.assertFalse(action.future.done())
        worker.set_result(packet())
        await self.pump()
        self.assertTrue(service.closing)
        self.assertTrue(self.holds)
        action.future.cancel()
        await self.pump()
        self.assertFalse(service.close_future.cancelled())
        service.close_future.set_result({"status": "closed"})
        with self.assertRaises(asyncio.CancelledError):
            await action.future
        self.assertFalse(self.holds)
        self.assertFalse(self.adapter.active)
        self.assertIsNone(self.adapter.packet)
        self.assertFalse(self.stage.GetPrimAtPath("/World/Inspector"))

    async def test_cancel_before_first_update_creates_no_worker_and_releases_hold(self):
        action = self.adapter.initialize(MANIFEST, CONFIG)
        action.future.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await action.future
        await self.pump()
        self.assertFalse(self.holds)
        self.assertFalse(self.adapter.active)
        self.assertFalse(self.adapter.pool.jobs)

    async def test_task_scheduling_failure_closes_coroutine_without_allocating_service(self):
        self.r.track_task = Mock(side_effect=RuntimeError("scheduler unavailable"))
        with self.assertRaisesRegex(RuntimeError, "scheduler unavailable"):
            self.adapter.initialize(MANIFEST, CONFIG)
        self.assertIsNone(self.r.track_task.call_args.args[0].cr_frame)
        self.assertFalse(self.holds)
        self.assertFalse(self.adapter.active)
        self.assertFalse(self.adapter.pool.jobs)

    async def test_worker_failure_drains_service_and_preserves_original_exception(self):
        action = self.adapter.initialize(MANIFEST, CONFIG)
        await self.pump()
        service = self.adapter.service
        self.adapter.future.set_exception(ValueError("missing force provenance"))
        await self.pump()
        self.assertFalse(action.future.done())
        self.assertTrue(service.closing)
        self.assertTrue(self.holds)
        service.close_future.set_result({"status": "closed"})
        with self.assertRaisesRegex(ValueError, "missing force provenance"):
            await action.future
        self.assertFalse(self.holds)
        self.assertFalse(self.adapter.active)
        self.assertIsNone(self.adapter.future)

    async def test_failed_native_composition_rolls_back_only_inspector_subtree(self):
        action = self.adapter.initialize(MANIFEST, CONFIG)
        await self.pump()
        service = self.adapter.service

        def broken_render(display):
            self.stage.GetPrimAtPath("/World/Unrelated").CreateAttribute("unit:preserved", Sdf.ValueTypeNames.String).Set("concurrent authoring")
            raise RuntimeError("native render rejected pose")

        self.adapter.render = broken_render
        self.adapter.future.set_result(packet())
        await self.pump()
        service.close_future.set_result({"status": "closed"})
        with self.assertRaisesRegex(RuntimeError, "native render rejected pose"):
            await action.future
        self.assertFalse(self.stage.GetPrimAtPath("/World/Inspector"))
        self.assertEqual(self.stage.GetPrimAtPath("/World/Unrelated").GetAttribute("unit:preserved").Get(), "concurrent authoring")
        self.assertIsNone(self.adapter.receipt)
        self.assertIsNone(self.adapter.packet)
        self.assertFalse(self.holds)

    async def test_failed_reuse_restores_existing_inspector_exactly(self):
        from observatory.build import apply_inspector_asset

        apply_inspector_asset(self.stage, MANIFEST)
        layer = self.stage.GetRootLayer()
        before = layer.ExportToString()
        action = self.adapter.initialize(MANIFEST, CONFIG)
        await self.pump()
        service = self.adapter.service
        self.adapter.render = Mock(side_effect=RuntimeError("pose rejected"))
        self.adapter.future.set_result(packet())
        await self.pump()
        service.close_future.set_result({"status": "closed"})
        with self.assertRaisesRegex(RuntimeError, "pose rejected"):
            await action.future
        self.assertEqual(layer.ExportToString(), before)

    async def test_packet_is_staged_until_world_commit_and_rollback_restores_prior_epoch(self):
        adapter = await self.initialized()
        # the runtime snapshot carries the body states the wing pose reads on render
        snapshot = {"et": 101.0, "branch": "unit-lifecycle", "states": np.zeros((1, 6))}
        self.assertFalse(adapter.prepare_snapshot(snapshot))
        self.assertFalse(adapter.prepare_snapshot(snapshot))
        adapter.future.set_result(packet(101.0))
        self.assertTrue(adapter.prepare_snapshot(snapshot))
        self.assertEqual(adapter.state()["packet"]["et"], 100.0)
        self.assertEqual(adapter.state()["pending_epoch"], 101.0)
        self.assertTrue(adapter.prepare_snapshot(snapshot))
        self.assertEqual(len(adapter.pool.jobs), 2)
        token = adapter.commit_snapshot(snapshot)
        self.assertEqual(adapter.packet["et"], 101.0)
        self.assertEqual(adapter.previous_packet["et"], 100.0)
        adapter.restore_committed(token)
        self.assertEqual(adapter.packet["et"], 100.0)
        self.assertEqual(adapter.staged_packet["et"], 101.0)
        adapter.commit_snapshot(snapshot)
        self.r.snapshot = snapshot
        adapter.render(None)
        self.assertEqual(adapter.packet["et"], self.r.snapshot["et"])

    async def test_render_preserves_hidden_ancestor_and_sibling_visibility(self):
        adapter = await self.initialized()
        world = UsdGeom.Imageable(self.stage.GetPrimAtPath("/World"))
        sibling = UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Unrelated"))
        world.GetVisibilityAttr().Set("invisible")
        packet_before = copy.deepcopy(adapter.packet)
        service = adapter.service
        snapshot = self.r.snapshot
        sibling_before = sibling.GetVisibilityAttr().HasAuthoredValueOpinion()
        adapter.render(None)
        adapter.render(None)
        self.assertEqual(world.ComputeVisibility(), "invisible")
        self.assertEqual(sibling.GetVisibilityAttr().HasAuthoredValueOpinion(), sibling_before)
        self.assertEqual(UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Inspector")).GetVisibilityAttr().Get(), "inherited")
        self.assertEqual(adapter.packet, packet_before)
        self.assertIs(adapter.service, service)
        self.assertIs(self.r.snapshot, snapshot)
        world.GetVisibilityAttr().Clear()
        self.assertEqual(UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Inspector")).ComputeVisibility(), "inherited")

    async def test_wrong_epoch_or_branch_never_replaces_accepted_packet(self):
        adapter = await self.initialized()
        snapshot = {"et": 101.0, "branch": "unit-lifecycle"}
        adapter.prepare_snapshot(snapshot)
        adapter.future.set_result(packet(102.0))
        with self.assertRaisesRegex(RuntimeError, "epoch or branch"):
            adapter.prepare_snapshot(snapshot)
        self.assertEqual(adapter.packet["et"], 100.0)
        self.assertIsNone(adapter.staged_packet)
        self.assertTrue(adapter.future.done())
        adapter.future = Future()
        adapter.future.set_result(packet(101.0, "different-branch"))
        with self.assertRaisesRegex(RuntimeError, "epoch or branch"):
            adapter.prepare_snapshot(snapshot)
        self.assertEqual(adapter.packet["environment_branch"], "unit-lifecycle")
        with self.assertRaisesRegex(RuntimeError, "no inspector packet"):
            adapter.commit_snapshot(snapshot)

    async def test_future_environment_uses_copied_snapshot_and_advance_limits(self):
        adapter = await self.initialized()
        snapshot = {"et": 101.0, "branch": "unit-lifecycle", "states": [[1.0]]}
        adapter.prepare_snapshot(snapshot)
        snapshot["states"][0][0] = 99.0
        callback, future = adapter.pool.jobs[-1]
        with patch("observatory.encounter_runtime.environment", side_effect=lambda ref, state, *args: state):
            future.set_result(callback())
        self.assertEqual(adapter.service.environment["states"], [[1.0]])
        adapter.prepare_snapshot(snapshot)
        adapter.commit_snapshot(snapshot)
        for epoch in (100.0, 101.0 + adapter.maximum_step_s + 1.0):
            with self.assertRaisesRegex(ValueError, "supported forward step"):
                adapter.prepare_snapshot({"et": epoch, "branch": "unit-lifecycle"})

    async def test_chained_world_snapshot_advances_the_solver_through_every_intermediate_in_order(self):
        adapter = await self.initialized()
        step = adapter.maximum_step_s
        intermediates = [{"et": 100.0 + step * k, "branch": "unit-lifecycle", "states": [[float(k)]]} for k in (1, 2)]
        snapshot = {"et": 100.0 + step * 3, "branch": "unit-lifecycle", "states": [[3.0]], "intermediate_snapshots": intermediates}
        calls = []

        def request_advance(environment):
            calls.append(environment)
            future = Future()
            future.set_result(packet(environment["et"], environment["branch"]))
            return future

        adapter.service.request_advance = request_advance
        self.assertFalse(adapter.prepare_snapshot(snapshot))
        callback, future = adapter.pool.jobs[-1]
        with patch("observatory.encounter_runtime.environment", side_effect=lambda ref, state, *args: state):
            future.set_result(callback())
        # the solver saw the same three bounded advances one step at a time would have produced, and none of them carried the chain again
        self.assertEqual([row["et"] for row in calls], [100.0 + step, 100.0 + step * 2, 100.0 + step * 3])
        self.assertEqual([row["states"] for row in calls], [[[1.0]], [[2.0]], [[3.0]]])
        self.assertTrue(all("intermediate_snapshots" not in row for row in calls))
        self.assertTrue(adapter.prepare_snapshot(snapshot))
        self.assertEqual(adapter.state()["pending_epoch"], 100.0 + step * 3)
        adapter.commit_snapshot(snapshot)
        self.assertEqual(adapter.packet["et"], 100.0 + step * 3)

    async def test_chained_world_snapshot_refuses_an_oversized_or_branch_changing_link(self):
        adapter = await self.initialized()
        step = adapter.maximum_step_s
        with self.assertRaisesRegex(ValueError, "supported forward step"):
            adapter.prepare_snapshot(
                {"et": 100.0 + step * 3, "branch": "unit-lifecycle", "intermediate_snapshots": [{"et": 100.0 + step * 1.5, "branch": "unit-lifecycle"}]}
            )
        with self.assertRaisesRegex(RuntimeError, "more than one environment branch"):
            adapter.prepare_snapshot({"et": 100.0 + step * 2, "branch": "unit-lifecycle", "intermediate_snapshots": [{"et": 100.0 + step, "branch": "other"}]})
        self.assertIsNone(adapter.future)
        self.assertEqual(adapter.packet["et"], 100.0)

    async def test_stop_with_a_state_in_flight_lands_it_then_stops_instead_of_refusing(self):
        # session 73e1fce7 logged seven refusals when Stop Encounter followed Pause while an interval was still in flight
        adapter = await self.initialized()
        self.r.physics.future = object()
        frames = SimpleNamespace(count=0)

        async def next_update_async():
            frames.count += 1
            if frames.count == 3:
                self.r.physics.future = None
            await asyncio.sleep(0)

        app = SimpleNamespace(get_app=lambda: SimpleNamespace(next_update_async=next_update_async))
        with patch.dict(sys.modules, {"omni": SimpleNamespace(kit=SimpleNamespace(app=app)), "omni.kit": SimpleNamespace(app=app), "omni.kit.app": app}):
            request = adapter.stop()
            self.assertIs(adapter.stop().future, request.future)
            self.assertTrue(self.holds)
            self.assertIsNone(adapter.lifecycle)
            await self.pump()
            self.assertEqual(adapter.lifecycle, "stopping")
            adapter.service.close_future.set_result({"status": "closed"})
            self.assertEqual(await request.future, {"status": "closed"})
        self.assertGreaterEqual(frames.count, 3)
        self.assertFalse(self.holds)
        self.assertIsNone(adapter.service)

    async def test_stop_is_idempotent_held_and_cancellation_drains_before_hiding(self):
        adapter = await self.initialized()
        self.r.focus = "VERITAS"
        service = adapter.service
        request = adapter.stop()
        again = adapter.stop()
        self.assertIs(request.future, again.future)
        self.assertTrue(adapter.busy)
        self.assertTrue(self.holds)
        await self.pump()
        request.future.cancel()
        await self.pump()
        self.assertFalse(request.future.done())
        self.assertFalse(service.close_future.cancelled())
        self.assertTrue(adapter.active)
        service.close_future.set_result({"status": "closed"})
        with self.assertRaises(asyncio.CancelledError):
            await request.future
        self.assertFalse(self.holds)
        self.assertFalse(adapter.active)
        self.assertEqual(self.r.focus, "JWST")
        self.assertEqual(UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Inspector")).ComputeVisibility(), "invisible")

    async def test_close_drains_failed_worker_and_already_closing_service(self):
        adapter = await self.initialized()
        service = adapter.service
        adapter.future = Future()
        adapter.future.set_exception(ValueError("interval rejected"))
        service.close()
        task = asyncio.create_task(adapter.close())
        self.tasks.append(task)
        await self.pump()
        self.assertFalse(task.done())
        self.assertFalse(adapter.pool.stopped)
        service.close_future.set_result({"status": "closed"})
        with self.assertRaisesRegex(ValueError, "interval rejected"):
            await task
        self.assertTrue(adapter.pool.stopped)
        self.assertTrue(adapter.closed)
        self.assertFalse(self.holds)

    async def test_modified_asset_is_rejected_before_solver_or_hold(self):
        document = json.loads(MANIFEST.read_text())
        document["engineering_sha256"] = "invalid"
        with patch("observatory.encounter_runtime.json.loads", return_value=document):
            with self.assertRaisesRegex(ValueError, "adapter bytes changed"):
                self.adapter.initialize(MANIFEST, CONFIG)
        self.assertFalse(self.holds)
        self.assertFalse(self.adapter.active)
        self.assertFalse(self.adapter.pool.jobs)

    async def test_recovery_drains_failed_interval_and_retains_evidence_before_release(self):
        adapter = await self.initialized()
        service = adapter.service
        self.r.focus = "VERITAS"
        adapter.prepare_snapshot({"et": 101.0, "branch": "unit-lifecycle"})
        task = asyncio.create_task(adapter.recover_failed_interval("native encounter force rejection"))
        self.tasks.append(task)
        await self.pump()
        self.assertTrue(adapter.busy)
        self.assertTrue(self.holds)
        self.assertFalse(service.closing)
        adapter.future.set_exception(ValueError("unsupported interpolation interval"))
        await self.pump()
        self.assertTrue(service.closing)
        self.assertTrue(self.holds)
        self.assertIsNotNone(adapter.future)
        self.assertEqual(adapter.packet["et"], 100.0)
        service.close_future.set_result({"status": "closed"})
        receipt = await task
        self.assertEqual(receipt["errors"][0]["type"], "ValueError")
        self.assertEqual(receipt["accepted_inspector"]["et"], 100.0)
        self.assertEqual(receipt["accepted_world_epoch"], 100.0)
        self.assertFalse(receipt["physical_world_changed"])
        retained = json.loads(next(adapter.directory.glob("recovery_*.json")).read_text())
        self.assertEqual(retained, receipt)
        self.assertFalse(adapter.active)
        self.assertFalse(adapter.busy)
        self.assertIsNone(adapter.packet)
        self.assertFalse(self.holds)
        self.assertEqual(self.r.focus, "JWST")
        self.assertEqual(UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Inspector")).ComputeVisibility(), "invisible")
        self.assertEqual(adapter.receipt["sha256"], sha256(MANIFEST))

    async def test_recovery_close_failure_retains_diagnostic_receipt_and_closed_state(self):
        adapter = await self.initialized()
        service = adapter.service
        service.close_future.set_exception(ValueError("close evidence failed"))
        with self.assertRaisesRegex(RuntimeError, "close reported an error"):
            await adapter.recover_failed_interval("explicit fixture recovery")
        retained = json.loads(next(adapter.directory.glob("recovery_*.json")).read_text())
        self.assertEqual(retained["status"], "closed_with_error")
        self.assertEqual(retained["errors"][0]["phase"], "close")
        self.assertFalse(adapter.active)
        self.assertFalse(self.holds)
        self.assertEqual(self.r.snapshot["et"], 100.0)

    async def test_successful_stop_and_reinitialize_preserve_composed_asset(self):
        adapter = await self.initialized()
        prim = self.stage.GetPrimAtPath("/World/Inspector")
        service = adapter.service
        service.close_future.set_result({"status": "closed"})
        await adapter.stop().future
        action = adapter.initialize(MANIFEST, CONFIG)
        await self.pump()
        adapter.future.set_result(packet())
        await action.future
        self.assertEqual(self.stage.GetPrimAtPath("/World/Inspector"), prim)
        self.assertEqual(len(UsdGeom.Xformable(prim).GetOrderedXformOps()), 2)

    async def test_different_verified_adapter_replaces_composition_only_while_inactive(self):
        adapter = await self.initialized()
        # every other retained adapter of the attempt is a different verified manifest; the previous source adapter stands in for the rebuilt one
        others = sorted(
            p
            for p in MANIFEST.parent.parent.glob("*/manifest.json")
            if p != MANIFEST and json.loads(p.read_text()).get("schema") == "observatory-veritas-adapter-v1"
        )
        if not others:
            self.skipTest("the attempt retains a single adapter; replacement needs two verified manifests")
        other = others[0]
        document = json.loads(other.read_text())
        with self.assertRaisesRegex(ValueError, "stop the encounter before selecting another adapter"):
            adapter._compose(other, document)
        self.assertEqual(self.stage.GetPrimAtPath("/World/Inspector").GetAttribute("observatory:assetManifest").Get(), str(MANIFEST))
        service = adapter.service
        service.close_future.set_result({"status": "closed"})
        await adapter.stop().future
        receipt = adapter._compose(other, document)
        self.assertEqual(receipt["status"], "replaced previous inspector composition")
        self.assertEqual(receipt["replaced"]["manifest"], str(MANIFEST))
        prim = self.stage.GetPrimAtPath("/World/Inspector")
        self.assertEqual(prim.GetAttribute("observatory:assetManifest").Get(), str(other))
        self.assertEqual(prim.GetAttribute("observatory:assetManifestSha256").Get(), sha256(other))
        self.assertTrue(all(self.stage.GetPrimAtPath(path).IsA(UsdGeom.Camera) for path in receipt["cameras"]))
        self.assertTrue(receipt["geometry_integrity"]["passed"])

    async def test_mounted_engineering_reads_the_composed_adapter_without_a_solver(self):
        adapter = await self.initialized()
        with_solver = adapter.mounted_engineering()
        self.assertEqual(with_solver, adapter.service.engineering)
        service = adapter.service
        service.close_future.set_result({"status": "closed"})
        await adapter.stop().future
        self.assertIsNone(adapter.service)
        without_solver = adapter.mounted_engineering()
        self.assertEqual(without_solver["camera"]["mounts"], with_solver["camera"]["mounts"])
        self.assertLessEqual(set(without_solver.get("geometry_provenance", {})), {"power"})

    def test_physical_engineering_strips_only_documentation_keys(self):
        record = {"schema": "observatory-veritas-derived-v2", "dry": {"mass_kg": 53.2}, "geometry_provenance": {"derivation": "v3"}}
        self.assertEqual(physical_engineering(record), {"schema": "observatory-veritas-derived-v2", "dry": {"mass_kg": 53.2}})
        self.assertEqual(physical_engineering({"dry": {"mass_kg": 53.2}}), {"dry": {"mass_kg": 53.2}})
        # the power model is a battery load the solver integrates, so it survives while the rest of the provenance does not
        power = {"floodlights": {"count": 4, "electrical_power_each_w": 91.5}}
        record["geometry_provenance"]["power"] = power
        self.assertEqual(physical_engineering(record), {"schema": "observatory-veritas-derived-v2", "dry": {"mass_kg": 53.2}, "geometry_provenance": {"power": power}})

    async def test_exterior_substitution_admits_identical_physics_and_rejects_changed_mass(self):
        adapter = await self.initialized()
        current_document = json.loads(MANIFEST.read_text())
        current_engineering = json.loads((MANIFEST.parent / current_document["engineering"]).read_text())
        runtime = SimpleNamespace(encounter=adapter)
        with tempfile.TemporaryDirectory() as tmp:
            # the recorded exterior carries the same physics, the power model included, without the documentation a later republish adds
            recorded_dir = Path(tmp) / "recorded"
            recorded_dir.mkdir()
            recorded_engineering = {k: v for k, v in current_engineering.items() if k != "geometry_provenance"}
            if "power" in current_engineering.get("geometry_provenance", {}):
                recorded_engineering["geometry_provenance"] = {"power": current_engineering["geometry_provenance"]["power"]}
            self.assertEqual(physical_engineering(recorded_engineering), physical_engineering(current_engineering))
            (recorded_dir / "engineering.json").write_text(json.dumps(recorded_engineering))
            recorded = recorded_dir / "manifest.json"
            recorded.write_text(json.dumps({"schema": "observatory-veritas-adapter-v1", "engineering": "engineering.json"}))
            selection = {"manifest": {"path": str(recorded), "sha256": sha256(recorded)}}
            document, receipt = exterior_substitution(runtime, selection, MANIFEST)
            self.assertEqual(receipt["schema"], "observatory-exterior-substitution-v1")
            self.assertEqual(receipt["manifest"]["path"], str(MANIFEST))
            self.assertEqual(receipt["recorded_manifest"]["path"], str(recorded))
            self.assertEqual(receipt["non_physical_keys"], ["geometry_provenance"])
            self.assertEqual(document["schema"], "observatory-veritas-adapter-v1")
            # a one kilogram dry mass change is a physical change and is refused
            changed_dir = Path(tmp) / "changed"
            changed_dir.mkdir()
            engineering = copy.deepcopy(recorded_engineering)
            engineering["dry"]["mass_kg"] = engineering["dry"]["mass_kg"] + 1.0
            (changed_dir / "engineering.json").write_text(json.dumps(engineering))
            fake = changed_dir / "manifest.json"
            fake.write_text(json.dumps({"engineering": "engineering.json"}))
            with self.assertRaisesRegex(ValueError, "physically identical"):
                exterior_substitution(runtime, {"manifest": {"path": str(fake), "sha256": sha256(fake)}}, MANIFEST)

    async def test_flattened_composition_rejects_reintroduced_reference_or_changed_normals(self):
        adapter = await self.initialized()
        document = json.loads(MANIFEST.read_text())
        asset = self.stage.GetPrimAtPath("/World/Inspector/MetersToStage")
        self.assertEqual(asset.GetAttribute("observatory:compositionRepresentation").Get(), "flattened-face-varying-v1")
        asset.GetReferences().AddReference(str(MANIFEST.parent / document["stage"]), document["default_prim"])
        with self.assertRaisesRegex(ValueError, "must not retain composition arcs"):
            adapter._compose(MANIFEST, document)
        asset.GetReferences().ClearReferences()
        mesh = next(UsdGeom.Mesh(p) for p in Usd.PrimRange(asset) if p.IsA(UsdGeom.Mesh))
        mesh.SetNormalsInterpolation("vertex")
        with self.assertRaisesRegex(ValueError, "normal representation changed"):
            adapter._compose(MANIFEST, document)

    async def test_successful_selection_restores_without_creating_physical_state(self):
        adapter = await self.initialized()
        path = self.r.root / "outputs/encounter_selection.json"
        record = json.loads(path.read_text())
        before = self.stage.GetRootLayer().ExportToString()
        snapshot = self.r.snapshot
        tasks = list(self.tasks)
        restored = EncounterRuntime(self.r)
        self.assertEqual(restored.selection, adapter.selection)
        self.assertEqual(restored.selection_record, record)
        self.assertFalse(restored.active)
        self.assertIsNone(restored.packet)
        self.assertIsNone(restored.service)
        self.assertFalse(restored.pool.jobs)
        self.assertEqual(before, self.stage.GetRootLayer().ExportToString())
        self.assertIs(self.r.snapshot, snapshot)
        self.assertEqual(self.tasks, tasks)
        self.assertFalse(self.r.playing)
        self.assertEqual(record["composition"]["sha256"], sha256(record["composition"]["path"]))

    async def test_changed_configuration_is_rejected_without_rewriting_selection(self):
        config = self.r.root / "scenario.json"
        config.write_bytes(CONFIG.read_bytes())
        await self.initialized(config=config)
        path = self.r.root / "outputs/encounter_selection.json"
        before = path.read_bytes()
        config.write_text(config.read_text() + "\n")
        restored = EncounterRuntime(self.r)
        self.assertFalse(restored.selection)
        self.assertIn("configuration bytes changed", restored.selection_error)
        self.assertIn("Initialize explicitly", restored.selection_error)
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(restored.active)

    async def test_superseded_selection_falls_back_to_the_current_adapter_pointer(self):
        config = self.r.root / "scenario.json"
        config.write_bytes(CONFIG.read_bytes())
        await self.initialized(config=config)
        path = self.r.root / "outputs/encounter_selection.json"
        before = path.read_bytes()
        config.write_text(config.read_text() + "\n")
        pointer = self.r.root / "outputs/assets/veritas/current.json"
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(json.dumps({"manifest": str(MANIFEST), "manifest_sha256": sha256(MANIFEST)}))
        restored = EncounterRuntime(self.r)
        # the saved record is superseded, not rewritten; the Director stays configured on the attempt's verified adapter and the mission scenario
        self.assertEqual(restored.selection_error, "")
        self.assertEqual(restored.selection["manifest"], str(MANIFEST))
        self.assertEqual(restored.selection["source"], "adapter_pointer")
        self.assertEqual(restored.selection["superseded_record"], str(path))
        self.assertTrue(restored.selection["config"].endswith("encounter_jwst.json"))
        self.assertIsNone(restored.selection_record)
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(restored.active)
        pointer.write_text(json.dumps({"manifest": str(self.r.root / "missing.json")}))
        restored = EncounterRuntime(self.r)
        self.assertFalse(restored.selection)
        self.assertIn("does not verify", restored.selection_error)

    async def test_newer_adapter_pointer_supersedes_a_verified_selection(self):
        config = self.r.root / "scenario.json"
        config.write_bytes(CONFIG.read_bytes())
        await self.initialized(config=config)
        path = self.r.root / "outputs/encounter_selection.json"
        before = path.read_bytes()
        # a second verified adapter: the same bytes under another directory, as a newly prepared adapter would be
        newer = self.r.root / "outputs/assets/veritas/newer"
        document = json.loads(MANIFEST.read_text())
        names = [document["stage"], document["engineering"], document["source"]["retained_path"], "specification.json", MANIFEST.name, *(row["path"] for row in document["textures"])]
        for name in names:
            target = newer / name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = MANIFEST.parent / name
            if source.stat().st_dev == target.parent.stat().st_dev:
                os.link(source, target)
            else:
                shutil.copy2(source, target)
        pointer = self.r.root / "outputs/assets/veritas/current.json"
        pointer.write_text(json.dumps({"manifest": str(newer / MANIFEST.name)}))
        restored = EncounterRuntime(self.r)
        self.assertEqual(restored.selection_error, "")
        self.assertEqual(restored.selection["manifest"], str((newer / MANIFEST.name).resolve()))
        self.assertEqual(restored.selection["source"], "adapter_pointer")
        self.assertEqual(restored.selection["superseded_record"], str(path))
        # the saved scenario still verifies, so the supersession keeps it
        self.assertEqual(Path(restored.selection["config"]).resolve(), config.resolve())
        self.assertEqual(path.read_bytes(), before)
        # a pointer naming the saved adapter leaves the saved selection in place
        pointer.write_text(json.dumps({"manifest": str(MANIFEST)}))
        restored = EncounterRuntime(self.r)
        self.assertEqual(restored.selection, {"manifest": str(MANIFEST.resolve()), "config": str(config.resolve())})
        # an unverifiable pointer does not displace a verified saved selection
        pointer.write_text(json.dumps({"manifest": str(self.r.root / "missing.json")}))
        restored = EncounterRuntime(self.r)
        self.assertEqual(restored.selection["manifest"], str(MANIFEST.resolve()))

    async def test_changed_environment_override_is_rejected_until_explicit_initialization(self):
        await self.initialized()
        with patch.dict(os.environ, {"OBS_ENCOUNTER_SURVEY_SPEED_M_S": ".015"}):
            restored = EncounterRuntime(self.r)
        self.assertFalse(restored.selection)
        self.assertIn("environment overrides", restored.selection_error)

    async def test_missing_or_changed_initialization_receipt_rejects_selection(self):
        adapter = await self.initialized()
        Path(adapter.selection_record["composition"]["path"]).write_text("{}")
        restored = EncounterRuntime(self.r)
        self.assertFalse(restored.selection)
        self.assertIn("initialization evidence changed", restored.selection_error)

    async def test_invalid_saved_schema_does_not_crash_runtime(self):
        path = self.r.root / "outputs/encounter_selection.json"
        path.parent.mkdir(parents=True)
        for value in ([], {"schema": "unsupported"}):
            path.write_text(json.dumps(value))
            restored = EncounterRuntime(self.r)
            self.assertFalse(restored.selection)
            self.assertIn("unsupported encounter selection schema", restored.selection_error)

    async def test_failed_new_initialization_keeps_prior_successful_selection(self):
        adapter = await self.initialized()
        path = self.r.root / "outputs/encounter_selection.json"
        before = path.read_bytes()
        selected = copy.deepcopy(adapter.selection)
        adapter.service.close_future.set_result({"status": "closed"})
        await adapter.stop().future
        config = self.r.root / "other-scenario.json"
        config.write_bytes(CONFIG.read_bytes())
        action = adapter.initialize(MANIFEST, config)
        await self.pump()
        service = adapter.service
        adapter.future.set_exception(ValueError("fixture rejected candidate"))
        await self.pump()
        service.close_future.set_result({"status": "closed"})
        with self.assertRaisesRegex(ValueError, "fixture rejected candidate"):
            await action.future
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(adapter.selection, selected)
        self.assertFalse(adapter.active)

    async def test_mid_initialization_config_change_never_persists_candidate(self):
        config = self.r.root / "scenario.json"
        config.write_bytes(CONFIG.read_bytes())
        action = self.adapter.initialize(MANIFEST, config)
        await self.pump()
        service = self.adapter.service
        config.write_text(config.read_text() + "\n")
        self.adapter.future.set_result(packet())
        await self.pump()
        service.close_future.set_result({"status": "closed"})
        with self.assertRaisesRegex(ValueError, "configuration bytes changed"):
            await action.future
        self.assertFalse((self.r.root / "outputs/encounter_selection.json").exists())
        self.assertFalse(self.adapter.selection)

    async def test_selection_write_failure_rolls_back_initialization_and_keeps_prior_record(self):
        adapter = await self.initialized()
        path = self.r.root / "outputs/encounter_selection.json"
        before = path.read_bytes()
        selected = copy.deepcopy(adapter.selection)
        adapter.service.close_future.set_result({"status": "closed"})
        await adapter.stop().future
        from observatory.common import atomic_json

        def write(destination, payload):
            if destination == path:
                raise OSError("fixture selection storage failure")
            return atomic_json(destination, payload)

        with patch("observatory.encounter_runtime.atomic_json", side_effect=write):
            action = adapter.initialize(MANIFEST, CONFIG)
            await self.pump()
            service = adapter.service
            adapter.future.set_result(packet())
            await self.pump()
            service.close_future.set_result({"status": "closed"})
            with self.assertRaisesRegex(OSError, "selection storage failure"):
                await action.future
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(adapter.selection, selected)
        self.assertFalse(adapter.active)

    async def test_refresh_missing_fields_preserves_active_selection_and_branch(self):
        adapter = await self.initialized()
        selected = adapter.selection
        packet_before = adapter.packet
        service = adapter.service
        pool = adapter.pool
        snapshot = self.r.snapshot
        del adapter.selection_record
        del adapter.selection_error
        with patch.object(adapter, "_restore_selection", side_effect=AssertionError("must not restore active selection")):
            adapter.initialize_missing_fields()
        self.assertIs(adapter.selection, selected)
        self.assertIs(adapter.packet, packet_before)
        self.assertIs(adapter.service, service)
        self.assertIs(adapter.pool, pool)
        self.assertIs(self.r.snapshot, snapshot)


class PhotographedTargetTests(unittest.TestCase):
    def test_a_photograph_names_the_recorded_station_not_the_last_encounter_target(self):
        recorded = SimpleNamespace(recorded=True, target="Roman", archive=SimpleNamespace(handover_target=lambda et: "JWST" if et > 0 else None))
        self.assertEqual(EncounterRuntime.photographed_target(recorded, 1.0), "JWST")
        self.assertIsNone(EncounterRuntime.photographed_target(recorded, -1.0))
        live = SimpleNamespace(recorded=False, target="Roman", archive=None)
        self.assertEqual(EncounterRuntime.photographed_target(live, 1.0), "Roman")


class RuntimeEncounterActionTests(unittest.TestCase):
    def setUp(self):
        path = STUDY / "src/observatory/runtime.py"
        tree = ast.parse(path.read_text())
        node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        node.body = [node for node in node.body if isinstance(node, ast.FunctionDef) and node.name == "set_encounter"]
        layout_tree = ast.parse((STUDY / "src/observatory/layout.py").read_text())
        helper = next(item for item in layout_tree.body if isinstance(item, ast.FunctionDef) and item.name == "scenario_path")
        namespace = {"PendingAction": PendingAction, "Path": Path, "config_dir": lambda: STUDY / "config/observatory"}
        exec(compile(ast.Module(body=[helper, node], type_ignores=[]), str(path), "exec"), namespace)
        self.runtime = namespace["Runtime"]()
        # an attempt root without an adapter pointer, so only the selection or explicit paths can name the manifest
        self.runtime.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runtime.encounter = SimpleNamespace(
            active=True,
            lifecycle=None,
            operation_task=object(),
            state=Mock(return_value={"et": 100.0, "branch": "retained"}),
            initialize=Mock(),
            stop=Mock(),
            selection={"manifest": "verified-manifest", "config": "verified-config"},
        )

    def test_repeated_start_preserves_the_existing_encounter(self):
        result = self.runtime.set_encounter()
        self.assertTrue(result["reused"])
        self.assertEqual(result["branch"], "retained")
        self.runtime.encounter.initialize.assert_not_called()
        self.runtime.encounter.stop.assert_not_called()

    def test_repeated_start_waits_for_the_same_initialization(self):
        self.runtime.encounter.lifecycle = "initializing"
        result = self.runtime.set_encounter()
        self.assertIs(result.future, self.runtime.encounter.operation_task)
        self.runtime.encounter.initialize.assert_not_called()

    def test_explicit_selection_still_reaches_the_scenario_validation_gate(self):
        self.runtime.set_encounter(manifest="changed-manifest")
        self.runtime.encounter.initialize.assert_called_once_with("changed-manifest", "verified-config")

    def test_inactive_start_and_stop_keep_the_lifecycle_implementation(self):
        self.runtime.encounter.active = False
        self.runtime.set_encounter()
        self.runtime.encounter.initialize.assert_called_once_with("verified-manifest", "verified-config")
        self.runtime.set_encounter(running=False)
        self.runtime.encounter.stop.assert_called_once_with()

    def test_implicit_inactive_start_revalidates_the_record_at_click_time(self):
        encounter = self.runtime.encounter
        encounter.active = False
        encounter.selection_record = {"schema": "retained-fixture"}
        encounter._validated_selection = Mock(return_value={"manifest": "verified-now", "config": "verified-scenario"})
        self.runtime.set_encounter()
        encounter._validated_selection.assert_called_once_with(encounter.selection_record, require_receipt=True)
        encounter.initialize.assert_called_once_with("verified-now", "verified-scenario")

    def test_stale_implicit_selection_blocks_initialization_and_explains_review(self):
        encounter = self.runtime.encounter
        encounter.active = False
        encounter.selection_record = {"schema": "retained-fixture"}
        encounter._validated_selection = Mock(side_effect=ValueError("configuration bytes changed"))
        with self.assertRaisesRegex(ValueError, "Initialize explicitly"):
            self.runtime.set_encounter()
        encounter.initialize.assert_not_called()
        encounter.stop.assert_not_called()
        self.assertEqual(encounter.selection, {})
        self.assertIn("configuration bytes changed", encounter.selection_error)
        self.assertEqual(encounter.selection_record, {"schema": "retained-fixture"})

    def test_explicit_replacement_bypasses_only_the_prior_selection_check(self):
        encounter = self.runtime.encounter
        encounter.active = False
        encounter.selection_record = {"schema": "retained-fixture"}
        encounter._validated_selection = Mock(side_effect=ValueError("old record differs"))
        self.runtime.set_encounter(manifest="reviewed-manifest", config="reviewed-config")
        encounter._validated_selection.assert_not_called()
        encounter.initialize.assert_called_once_with("reviewed-manifest", "reviewed-config")

    def test_active_or_initializing_branch_does_not_revalidate_or_reseed(self):
        encounter = self.runtime.encounter
        encounter.selection_record = {"schema": "retained-fixture"}
        encounter._validated_selection = Mock(side_effect=AssertionError("must not touch active ownership"))
        self.assertTrue(self.runtime.set_encounter()["reused"])
        encounter.lifecycle = "initializing"
        self.assertIs(self.runtime.set_encounter().future, encounter.operation_task)
        encounter._validated_selection.assert_not_called()
        encounter.initialize.assert_not_called()
        encounter.stop.assert_not_called()


class RuntimeEpochBarrierTests(unittest.IsolatedAsyncioTestCase):
    def runtime(self):
        path = STUDY / "src/observatory/runtime.py"
        tree = ast.parse(path.read_text())
        node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        node.body = [node for node in node.body if isinstance(node, ast.FunctionDef) and node.name == "poll_snapshot"]
        namespace = {"coordinate": lambda ref, epoch: {"year": int(epoch), "days": 365, "day": 0}, "serializable": lambda value: value}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        runtime = namespace["Runtime"]()
        runtime.ref = object()
        runtime.snapshot = {"et": 2026.0, "clock": {"year": 2026}}
        candidate = {"et": 2027.0, "clock": {"year": 2027}, "branch": "fixture", "elapsed_s": 0.0}
        pending = Future()
        pending.set_result(candidate)
        calendar = Future()
        runtime.physics = SimpleNamespace(
            future=pending,
            lease="fixture-lease",
            process=SimpleNamespace(pid=0),
            paths=Mock(return_value=calendar),
            complete_auxiliary=lambda future: future.result(),
            accept=Mock(side_effect=lambda value, *args: value),
        )
        runtime.year = 2026
        runtime.calendar_task = None
        runtime.calendar_prefetch = {}
        runtime.calendar_prefetch_year = None
        runtime.prefetch_calendar = Mock()
        runtime.activity = Mock()
        runtime.overlay = Mock()
        runtime.year_model = Mock()
        runtime.day_model = Mock()
        runtime.day_slider = SimpleNamespace(max=365)
        runtime.transport = SimpleNamespace(epoch=2026.0, accepted=Mock())
        runtime.timeline = Mock()
        runtime.configure_timeline_range = Mock()
        runtime.snapshot_applied = {}
        runtime.encounter = SimpleNamespace(packet=packet(2026.0), prepare_snapshot=Mock(return_value=False))

        def commit(snapshot):
            token = (runtime.encounter.packet, None, packet(snapshot["et"]))
            runtime.encounter.packet = token[2]
            return token

        runtime.encounter.commit_snapshot = Mock(side_effect=commit)
        runtime.encounter.restore_committed = Mock(side_effect=lambda token: setattr(runtime.encounter, "packet", token[0]))
        runtime.provider_snapshot = runtime.snapshot

        def accept(snapshot, *args):
            runtime.provider_snapshot = snapshot
            return snapshot

        runtime.physics.accept.side_effect = accept
        runtime.apply_snapshot = Mock(side_effect=lambda snapshot: setattr(runtime, "snapshot", snapshot))
        runtime.pause = Mock()
        runtime.display_buffer = Mock()
        return runtime, candidate, calendar

    async def test_world_and_inspector_are_not_committed_while_either_barrier_is_pending(self):
        runtime, candidate, calendar = self.runtime()
        runtime.poll_snapshot()
        runtime.physics.accept.assert_not_called()
        runtime.apply_snapshot.assert_not_called()
        runtime.display_buffer.push.assert_not_called()
        runtime.physics.paths.assert_not_called()
        runtime.encounter.prepare_snapshot.return_value = True
        runtime.poll_snapshot()
        runtime.physics.accept.assert_not_called()
        runtime.encounter.commit_snapshot.assert_not_called()
        self.assertEqual(runtime.snapshot["et"], 2026.0)
        calendar.set_result({"schema": "observatory-reference-paths-v2", "year": 2027})
        runtime.poll_snapshot()
        runtime.physics.accept.assert_called_once_with(candidate, "fixture-lease", runtime.physics.future)
        runtime.encounter.commit_snapshot.assert_called_once_with(candidate)
        runtime.apply_snapshot.assert_called_once_with(candidate)
        runtime.display_buffer.push.assert_called_once_with(candidate, runtime.encounter.packet, discontinuity=False)
        self.assertEqual(runtime.snapshot["et"], 2027.0)
        runtime.transport.accepted.assert_called_once_with(2027.0)

    async def test_failed_presentation_retains_accepted_provider_world_and_inspector_epoch(self):
        runtime, candidate, calendar = self.runtime()
        old = runtime.snapshot
        runtime.year = 2027
        runtime.encounter.prepare_snapshot.return_value = True

        def fail(snapshot):
            runtime.snapshot = snapshot
            raise RuntimeError("camera application rejected")

        runtime.apply_snapshot.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "camera application rejected"):
            runtime.poll_snapshot()
        self.assertIs(runtime.snapshot, candidate)
        self.assertIs(runtime.provider_snapshot, candidate)
        self.assertEqual(runtime.encounter.packet["et"], candidate["et"])
        runtime.encounter.restore_committed.assert_not_called()
        runtime.transport.accepted.assert_called_once_with(candidate["et"])
        runtime.timeline.sync.assert_not_called()

    async def test_rejected_provider_lease_restores_inspector_without_applying_world(self):
        runtime, candidate, calendar = self.runtime()
        runtime.year = 2027
        runtime.encounter.prepare_snapshot.return_value = True
        runtime.physics.accept.side_effect = RuntimeError("stale physical ownership lease")
        with self.assertRaisesRegex(RuntimeError, "stale physical ownership lease"):
            runtime.poll_snapshot()
        runtime.encounter.commit_snapshot.assert_called_once_with(candidate)
        runtime.encounter.restore_committed.assert_called_once()
        self.assertEqual(runtime.encounter.packet["et"], 2026.0)
        self.assertIs(runtime.provider_snapshot, runtime.snapshot)
        runtime.apply_snapshot.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class RuntimeSeekTests(unittest.TestCase):
    def runtime(self, mode):
        path = STUDY / "src/observatory/runtime.py"
        tree = ast.parse(path.read_text())
        node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        node.body = [node for node in node.body if isinstance(node, ast.FunctionDef) and node.name in ("seek", "_seek_epoch")]
        namespace = {"np": __import__("numpy"), "knob": lambda name, default: default}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        r = namespace["Runtime"]()
        r.require_builtin_owner = lambda action: None
        r.require_calendar = lambda et: None
        r.pause = Mock()
        r.snapshot = {"et": 1000.0, "branch": "b", "branch_seed_et": 0.0}
        r.year = 2026
        r.ref = SimpleNamespace(clock=lambda et: {"et": et}, epoch=lambda text: 0.0)
        r.transport = SimpleNamespace(holds={}, submitted=Mock())
        r.activity = SimpleNamespace(emit=Mock())
        r.physics = SimpleNamespace(mode=mode, future=None, seed_et=0.0, request=Mock(), initialize=Mock(return_value="init-future"))
        r.pending_snapshot = lambda future, action, details: {"future": future, "action": action, **details}
        return r

    def test_a_seek_longer_than_the_reference_span_lands_in_reference_mode(self):
        r = self.runtime("dynamics")
        r.seek(tdb_et=1000.0 + 10 * 31557600.0)
        self.assertEqual(r.physics.mode, "reference", "ten years is navigation, not integration")
        self.assertEqual(r.activity.emit.call_args.args[0], "physics.reference_jump")
        r.physics.request.assert_called_once()

    def test_a_short_seek_keeps_integrating_in_dynamics_mode(self):
        r = self.runtime("dynamics")
        r.seek(tdb_et=1000.0 + 30 * 86400.0)
        self.assertEqual(r.physics.mode, "dynamics")
        r.activity.emit.assert_not_called()
        r.physics.request.assert_called_once_with(1000.0 + 30 * 86400.0, None)

    def test_a_chained_seek_passes_its_intermediate_epochs_to_one_worker_request(self):
        r = self.runtime("dynamics")
        result = r._seek_epoch(1030.0, via=[1010.0, 1020.0])
        r.physics.request.assert_called_once_with(1030.0, [1010.0, 1020.0])
        r.transport.submitted.assert_called_once_with(1030.0)
        self.assertEqual(result["chained_substeps"], 3)
        # a chain never crosses back over the branch seed into a reseed
        r.physics.seed_et = 2000.0
        with self.assertRaisesRegex(ValueError, "cannot cross the branch seed"):
            r._seek_epoch(1030.0, via=[1010.0])
        r.physics.initialize.assert_not_called()
