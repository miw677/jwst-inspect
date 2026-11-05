"""Validate selected-date initialization, active propagation and checkpoint navigation in Kit."""

import asyncio
import json
import os
import time
import uuid

import numpy as np
import omni.kit.app

from observatory.common import atomic_json, knob, sha256
from observatory.runtime import Runtime


async def checks():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    out = r.root / "outputs/validation/native_startup_epoch" / r.session / uuid.uuid4().hex
    rows = []

    async def complete(action, **params):
        started = time.perf_counter()
        updates = 0
        answer = r.dispatch(action, source="validation", **params)
        submitted_s = time.perf_counter() - started
        if answer["status"] != "accepted":
            raise RuntimeError(answer)
        previous = None
        changed = time.perf_counter()
        while True:
            await app.next_update_async()
            updates += 1
            operation = r.activity.operation(answer["operation"])
            if operation["event"] in ("action.completed", "action.failed", "action.cancelled"):
                break
            worker_log = r.physics.directory / "worker.log"
            stat = worker_log.stat()
            signature = (r.snapshot["et"], stat.st_size, stat.st_mtime_ns)
            if signature != previous:
                previous = signature
                changed = time.perf_counter()
            if time.perf_counter() - changed > knob("OBS_STARTUP_TEST_STALL_S", 120.0):
                raise RuntimeError(f"epoch action stalled: {operation}; worker={worker_log}")
        if operation["event"] != "action.completed":
            raise RuntimeError(operation)
        rows.append(
            {
                "action": action,
                "params": params,
                "operation": operation["operation"],
                "event": operation["event"],
                "state": r.state(),
                "solver_evaluations": r.snapshot["evaluations"],
                "submission_s": submitted_s,
                "app_updates_while_waiting": updates,
            }
        )
        atomic_json(out / "progress.json", {"checks": rows})
        return r.snapshot

    try:
        if r.playing or r.transition or r.tour or r.flyover or (r.physics.future and not r.physics.future.done()):
            raise RuntimeError("startup validation requires a settled paused initial scene")
        initial = r.ref.epoch(r.config["epoch_utc"])
        seed = r.ref.epoch(knob("OBS_DYNAMICS_SEED_UTC", r.config["epoch_utc"]))
        if r.snapshot["et"] != initial or r.physics.seed_et != seed:
            raise RuntimeError("configured startup and branch initialization epochs differ from native state")
        if r.physics.mode != "dynamics":
            raise RuntimeError("startup did not select the active dynamics solver")
        if "OBS_DYNAMICS_SEED_UTC" in os.environ:
            raise RuntimeError("default startup acceptance requires the seed override to be absent")
        initial_states = r.snapshot["states"].copy()
        active = r.snapshot["active"].copy()
        branch = r.physics.branch
        reference, known = r.ref.states(initial)
        np.testing.assert_array_equal(active, known)
        np.testing.assert_array_equal(initial_states[known], reference[known])
        identity = r.root / "checkpoints" / branch / "identity.json"
        if json.loads(identity.read_text())["seed_et"] != initial:
            raise RuntimeError("retained branch identity does not name the startup epoch")
        rows.append(
            {
                "action": "startup",
                "state": r.state(),
                "branch_identity": str(identity),
                "branch_identity_sha256": sha256(identity),
                "reference_initial_state_exact": True,
            }
        )
        span = knob("OBS_STARTUP_TEST_FORWARD_S", 3600.0)
        target = initial + span
        if not np.isfinite(span) or span <= 0:
            raise ValueError("startup validation propagation span must be finite and positive")
        snapshot = await complete("step", seconds=span)
        craft_indices = [r.ref.indices[name] for name in r.ref.crafts if known[r.ref.indices[name]]]
        if not craft_indices:
            raise RuntimeError("startup epoch has no known spacecraft to validate active propagation")
        if r.physics.branch != branch or snapshot["et"] != target:
            raise RuntimeError("forward propagation changed the branch or applied the wrong epoch")
        if np.array_equal(snapshot["states"][craft_indices], initial_states[craft_indices]):
            raise RuntimeError("forward propagation left spacecraft motion frozen")
        target_reference, _ = r.ref.states(target)
        residual = np.linalg.norm(snapshot["states"][craft_indices, :3] - target_reference[craft_indices, :3], axis=1)
        if not np.any(residual > 0):
            raise RuntimeError("forward spacecraft states match replay exactly; active propagation has not been demonstrated")
        propagated = snapshot["states"].copy()
        await complete("seek", utc=r.ref.clock(initial)["utc"])
        if r.physics.branch != branch:
            raise RuntimeError("reverse navigation within the branch reseeded the solver")
        np.testing.assert_array_equal(r.snapshot["states"], initial_states)
        await complete("step", seconds=span)
        np.testing.assert_array_equal(r.snapshot["states"], propagated)
        await complete("seek", utc=r.ref.clock(initial)["utc"])
        np.testing.assert_array_equal(r.snapshot["states"], initial_states)
        earlier_utc = r.ref.clock(initial - span)["utc"]
        earlier = r.ref.epoch(earlier_utc)
        await complete("seek", utc=earlier_utc)
        if r.physics.seed_et != earlier or r.snapshot["et"] != earlier or r.snapshot["evaluations"] != 0:
            raise RuntimeError("earlier navigation propagated an unrequested interval instead of initializing at the selected date")
        if r.physics.branch == branch:
            raise RuntimeError("earlier initialization did not create a separate branch")
        earlier_states, earlier_active = r.ref.states(earlier)
        np.testing.assert_array_equal(r.snapshot["active"], earlier_active)
        np.testing.assert_array_equal(r.snapshot["states"][earlier_active], earlier_states[earlier_active])
        await complete("mode", mode="reference")
        await complete("seek", utc=r.ref.clock(initial)["utc"])
        await complete("reseed")
        await complete("mode", mode="dynamics")
        if r.physics.branch != branch:
            raise RuntimeError("explicit original-date reseed did not recover its retained branch identity")
        np.testing.assert_array_equal(r.snapshot["states"], initial_states)
        atomic_json(
            out / "result.json",
            {
                "status": "passed",
                "identity": r.identity(),
                "checks": rows,
                "forward_span_s": span,
                "reference_initial_state_exact": True,
                "recorded_reverse_bitwise_equal": True,
                "checkpoint_forward_bitwise_equal": True,
                "initial_epoch_restored": True,
                "earlier_epoch_initialized_exactly": True,
                "async_reseed_exercised": True,
                "scope": "selected-date initial conditions, active spacecraft force propagation and reproducible navigation; long-horizon trajectory accuracy and reconstructed launch acceptance remain separate",
            },
        )
        r.activity.emit("validation.startup_epoch.completed", path=str(out / "result.json"))
    except asyncio.CancelledError:
        atomic_json(out / "result.json", {"status": "cancelled", "checks": rows})
        raise
    except Exception as exc:
        atomic_json(out / "result.json", {"status": "failed", "checks": rows, "error": f"{type(exc).__name__}: {exc}"})
        raise


validation_task = Runtime.active_instance.track_task(checks(), "native_startup_epoch_validation")
