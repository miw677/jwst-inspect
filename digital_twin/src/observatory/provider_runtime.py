"""Drain solver lifecycles before transferring whole-world physical-state ownership."""

import asyncio
import copy
import inspect
import threading
import time
from concurrent.futures import Future

import numpy as np

from .common import knob
from .state_provider import StateBoundary, immutable, packet_from_snapshot, serializable


def external_snapshot(packet, names):
    states = np.full((len(names), 6), np.nan, dtype=np.float64)
    active = np.zeros(len(names), dtype=bool)
    orientations = {}
    angular = {}
    for index, name in enumerate(names):
        body = packet["bodies"][name]
        active[index] = body["active"]
        if not body["active"]:
            continue
        states[index] = [*body["position_m"], *body["velocity_m_s"]]
        orientations[name] = np.asarray(body["body_to_inertial"], dtype=np.float64)
        if body.get("angular_velocity_inertial_rad_s") is not None:
            angular[name] = np.asarray(body["angular_velocity_inertial_rad_s"], dtype=np.float64)
    diagnostics = {
        name: {"available": False, "reason": "not supplied by the state-provider-v1 contract"}
        for name in ("force_budget", "primary_model", "mission_model", "reference_residual_m", "branch_seed_et")
    }
    return immutable(
        {
            "et": packet["epoch"]["tdb_et_s"],
            "clock": {"utc": packet["epoch"]["utc"], "tdb_et_s": packet["epoch"]["tdb_et_s"]},
            "mode": "external",
            "branch": packet["branch"],
            "state_kind": packet["state_kind"],
            "states": states,
            "active": active,
            "orientations": orientations,
            "angular_velocities": angular,
            "frame_kinematics": packet.get("frame_kinematics", {}),
            "provider": packet["provider"],
            "provenance": packet["provenance"],
            "diagnostics": diagnostics,
            "classification": "truth_label",
        }
    )


class ProviderRuntime:
    def __init__(self, names, utc_to_et, provider, worker_factory, provenance, emit):
        self._configure(names, utc_to_et, provider, provenance, emit)
        try:
            self.worker = worker_factory()
        except Exception:
            self.boundary.release(self.lease)
            self.mode = "failed"
            raise
        self.mode = "builtin"

    def _configure(self, names, utc_to_et, provider, provenance, emit):
        self.names = tuple(names)
        self.utc_to_et = utc_to_et
        self.emit = emit
        self.lock = threading.RLock()
        self.boundary = StateBoundary(self.names, utc_to_et)
        self.lease = self.boundary.claim(*provider, self.names)
        self.provenance = immutable(provenance)
        self.sequence = -1
        self.mode = "starting"
        self.pending = set()
        self.offers = {}
        self._snapshot = None
        self._packet = None
        self.external = None
        self.worker = None
        self.request_records = {}
        self.last_rejection = None

    @classmethod
    def adopt(cls, names, utc_to_et, provider, worker, snapshot, provenance, emit, *, all_work_settled):
        if all_work_settled is not True or worker.future is not None:
            raise RuntimeError("adoption requires paused, settled native work and no unconsumed worker future")
        if worker.closed or worker.process.poll() is not None:
            raise RuntimeError("adoption requires the existing live orbital worker")
        instance = cls.__new__(cls)
        instance._configure(names, utc_to_et, provider, provenance, emit)
        instance.worker = worker
        instance.mode = "builtin"
        try:
            instance.accept_builtin(snapshot, instance.lease)
        except BaseException:
            instance.boundary.release(instance.lease)
            instance.worker = None
            instance.mode = "failed"
            raise
        instance.emit("provider.builtin.adopted", **instance.status(), existing_worker_preserved=True)
        return instance

    def _builtin(self):
        if self.mode != "builtin":
            raise RuntimeError(f"built-in solver requests are quiesced: {self.mode}")

    def request(self, et, via=None):
        with self.lock:
            self._builtin()
            if self.worker.future is not None:
                return None
            via = [float(value) for value in via] if via else None
            if not (self.worker.request(et, via) if via else self.worker.request(et)):
                return None
            self.pending.add(self.worker.future)
            if not hasattr(self, "request_records"):
                self.request_records = {}
            self.request_records[self.worker.future] = {
                "kind": "propagate_chain" if via else "propagate",
                "requested_epoch_tdb_s": float(et),
                "via_epochs_tdb_s": via,
                "branch": self._snapshot["branch"] if self._snapshot is not None else getattr(self.worker, "branch", None),
            }
            return self.worker.future

    def initialize(self, et, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reseed requires an explicit reason")
        with self.lock:
            self._builtin()
            if self.worker.future is not None:
                raise RuntimeError("accept the owned result before requesting another seed")
            future = self.worker.initialize(et)
            self.pending.add(future)
            if not hasattr(self, "request_records"):
                self.request_records = {}
            self.request_records[future] = {"kind": "seed", "requested_epoch_tdb_s": float(et)}
            self.emit("provider.reseed.requested", provider=self.lease.identity(), epoch_tdb_s=float(et), reason=reason)
            return future

    def paths(self, year):
        with self.lock:
            self._builtin()
            future = self.worker.paths(year)
            self.pending.add(future)
            return future

    def complete_auxiliary(self, future):
        with self.lock:
            self._builtin()
            if future not in self.pending:
                raise RuntimeError("auxiliary result is not owned by this adapter")
            result = future.result()
            self.pending.remove(future)
            return result

    def accept_builtin(self, snapshot, lease, future=None):
        with self.lock:
            self._builtin()
            if lease != self.lease:
                raise RuntimeError("stale built-in owner lease")
            if future is None and self.pending:
                raise RuntimeError("an outstanding owned request requires its completed future")
            if future is not None and (future not in self.pending or not future.done()):
                raise RuntimeError("snapshot does not belong to a completed owned request")
            if future is not None and future.result() is not snapshot:
                raise ValueError("accepted snapshot must be the result of its owned request")
            frozen = immutable(snapshot)
            packet = packet_from_snapshot(snapshot, self.names, self.lease, self.sequence + 1, self.provenance)
            if (
                self._snapshot is not None
                and snapshot["mode"] == "dynamics"
                and snapshot["branch"] == self._snapshot["branch"]
                and snapshot["et"] < self._snapshot["et"]
            ):
                packet["state_kind"] = "recorded"
                # the shared frozen provenance is never edited; the recorded packet carries its own annotated copy
                packet["provenance"] = {
                    **packet["provenance"],
                    "navigation": "earlier epoch reconstructed from built-in checkpoints with forward integration; no reverse force integration",
                }
            # freeze once and publish the frozen packet: the boundary retains it without a deep copy and no producer can mutate it
            frozen_packet = immutable(packet)
            receipt = self.boundary.publish(self.lease, frozen_packet)
            self.sequence += 1
            self._snapshot = frozen
            self._packet = frozen_packet
            if future is not None:
                self.pending.remove(future)
                getattr(self, "request_records", {}).pop(future, None)
                if self.worker.future is future:
                    self.worker.future = None
            return receipt

    def reject_builtin(self, future, lease, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("rejecting a candidate requires an explicit reason")
        with self.lock:
            self._builtin()
            if lease != self.lease:
                raise RuntimeError("stale built-in owner lease")
            if future is not self.worker.future or future not in self.pending or not future.done():
                raise RuntimeError("rejection requires the current completed owned physical request")
            request = getattr(self, "request_records", {}).get(future)
            if request is None or request["kind"] != "propagate":
                raise RuntimeError("only a recorded propagation request may be rejected without reseeding the worker branch")
            if self._snapshot is None or request["branch"] != self._snapshot["branch"]:
                raise RuntimeError("rejection requires an unchanged accepted dynamics branch")
            try:
                candidate = serializable(future.result())
                failure = None
            except BaseException as exc:
                candidate = None
                failure = f"{type(exc).__name__}: {exc}"
            receipt = {
                "status": "rejected",
                "provider": self.lease.identity(),
                "reason": reason,
                "request": copy.deepcopy(request),
                "candidate_epoch_tdb_s": candidate.get("et") if candidate is not None else request["requested_epoch_tdb_s"],
                "candidate": candidate,
                "failure": failure,
                "accepted_epoch_tdb_s": self._snapshot["et"],
                "accepted_branch": self._snapshot["branch"],
                "accepted_sequence": self.sequence,
                "accepted_state_changed": False,
                "continuation": "subsequent propagation reconstructs from the latest retained branch checkpoint at or before its requested epoch; no implicit seed or mutable current state",
            }
            self.emit("provider.snapshot.rejected", **receipt)
            self.pending.remove(future)
            self.request_records.pop(future)
            self.worker.future = None
            self.last_rejection = immutable(receipt)
            return serializable(receipt)

    def snapshot(self):
        with self.lock:
            if self._snapshot is None:
                raise RuntimeError("current owner has no accepted native snapshot")
            return self._snapshot

    def packet(self):
        with self.lock:
            if self._packet is None:
                raise RuntimeError("current owner has no accepted physical packet")
            return self._packet

    def export_packet(self):
        return serializable(self.packet())

    def query(self, body, frame="barycentric"):
        with self.lock:
            return self.boundary.query(body, frame)

    def status(self):
        with self.lock:
            process = self.external.get("process") if self.external else None
            health = (
                "not_supervised"
                if self.external and process is None
                else ("running" if process and process.poll() is None else "exited" if process else "not_external")
            )
            return {
                "mode": self.mode,
                "provider": self.lease.identity(),
                "ownership": self.boundary.ownership(),
                "sequence": self.sequence,
                "pending_requests": len(self.pending),
                "worker_pid": self.worker.process.pid if self.worker else None,
                "external_kind": self.external["kind"] if self.external else None,
                "external_process": {"status": health, "pid": process.pid if process else None, "exit_code": process.poll() if process else None},
                "can_publish": self.mode == "external" and health != "exited",
                "classification": "truth_label",
            }

    def offer_external(self, provider):
        with self.lock:
            if self.mode not in ("builtin", "stopped"):
                raise RuntimeError(f"cannot prepare external handoff while {self.mode}")
            candidate = StateBoundary(self.names, self.utc_to_et)
            lease = candidate.claim(*provider, self.names)
            self.offers[lease.lease_id] = (candidate, lease)
            return {"provider": lease.identity(), "bodies": list(self.names), "status": "provisional; no solver ownership until handoff completes"}

    def _progress(self, phase, started, worker, pending):
        process = worker.process if worker else None
        values = {
            "phase": phase,
            "elapsed_s": time.perf_counter() - started,
            "provider": self.lease.identity(),
            "pending": len(pending),
            "worker_pid": process.pid if process else None,
            "worker_exit_code": process.poll() if process else None,
        }
        if worker and getattr(worker, "directory", None):
            log = worker.directory / "worker.log"
            if log.is_file():
                stat = log.stat()
                values.update(worker_log_bytes=stat.st_size, worker_log_age_s=time.time() - stat.st_mtime)
        self.emit("provider.drain.progress", **values)

    async def _wait(self, futures, phase, worker, errors, cancelled):
        interval = knob("OBS_PROVIDER_PROGRESS_S", 2.0)
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError("OBS_PROVIDER_PROGRESS_S must be finite and positive")
        tasks = [asyncio.wrap_future(value) if isinstance(value, Future) else asyncio.ensure_future(value) for value in futures]
        pending = set(tasks)
        started = time.perf_counter()
        while pending:
            try:
                self._progress(phase, started, worker, pending)
            except Exception as exc:
                failure = f"progress reporting: {type(exc).__name__}: {exc}"
                if failure not in errors:
                    errors.append(failure)
            try:
                _, pending = await asyncio.wait(pending, timeout=interval)
            except asyncio.CancelledError:
                cancelled.append(True)
        for task in tasks:
            if task.cancelled():
                errors.append(f"{phase}: owned task was cancelled")
            elif task.exception() is not None:
                errors.append(f"{phase}: {type(task.exception()).__name__}: {task.exception()}")
        return [task.result() if not task.cancelled() and task.exception() is None else None for task in tasks]

    async def _stop_worker(self, worker, errors, cancelled):
        await self._wait(tuple(self.pending), "draining submitted solver work", worker, errors, cancelled)
        self.pending.clear()
        getattr(self, "request_records", {}).clear()
        try:
            completion = worker.close()
        except Exception as exc:
            errors.append(f"worker close request: {type(exc).__name__}: {exc}")
            raise
        futures = [asyncio.to_thread(worker.process.wait), asyncio.to_thread(worker.pool.shutdown, wait=True, cancel_futures=False)]
        if completion is not None:
            if not isinstance(completion, Future) and not inspect.isawaitable(completion):
                raise TypeError("worker close must return an awaitable or None")
            futures.append(completion)
        await self._wait(futures, "verifying worker exit and executor drainage", worker, errors, cancelled)
        code = worker.process.poll()
        if code is None:
            raise RuntimeError("owning worker has not terminated; its lease remains active")
        if code != 0:
            errors.append(f"owning worker exited with status {code}")
        self.emit("provider.worker.stopped", provider=self.lease.identity(), pid=worker.process.pid, exit_code=code, executor_joined=True)

    async def handoff(self, offer, packet, *, kind, process=None, stop=None):
        if kind not in ("packet_only", "local_process"):
            raise ValueError("external lifecycle must be packet_only or local_process")
        if kind == "local_process" and (process is None or not callable(stop) or process.poll() is not None):
            raise ValueError("local external solver requires its live process handle and cooperative stop callback")
        if kind == "packet_only" and (process is not None or stop is not None):
            raise ValueError("packet-only ownership cannot claim a process lifecycle")
        with self.lock:
            if self.mode not in ("builtin", "stopped"):
                raise RuntimeError(f"handoff cannot start while {self.mode}")
            candidate, lease = self.offers[offer["provider"]["lease_id"]]
            if offer["provider"] != lease.identity():
                raise ValueError("provisional provider identity differs from its offer")
            accepted = copy.deepcopy(packet)
            frozen = immutable(accepted)
            receipt = candidate.publish(lease, accepted)
            snapshot = external_snapshot(accepted, self.names)
            self.mode = "quiescing"
            worker = self.worker
        errors = []
        cancelled = []
        try:
            if worker is not None:
                await self._stop_worker(worker, errors, cancelled)
            with self.lock:
                self.mode = "stopped"
                self.worker = None
                if errors:
                    raise RuntimeError(f"provider handoff drainage failed: {errors}")
                if cancelled:
                    raise asyncio.CancelledError("handoff cancelled after old owner drainage; lease retained")
                if process is not None and process.poll() is not None:
                    raise RuntimeError("external solver exited before ownership transfer; former lease retained")
                self.boundary.release(self.lease)
                self.boundary = candidate
                self.lease = lease
                self.sequence = receipt["sequence"]
                self._packet = frozen
                self._snapshot = snapshot
                self.external = {"kind": kind, "process": process, "stop": stop}
                self.mode = "external"
                self.offers.clear()
            self.emit(
                "provider.handoff.completed",
                **self.status(),
                state_continuity="first external packet validated; continuity and model fidelity require separate comparison",
            )
            return receipt
        except BaseException:
            with self.lock:
                if self.mode == "quiescing":
                    self.mode = "stopped" if worker and worker.process.poll() is not None else "failed"
            self.emit("provider.handoff.failed", **self.status(), errors=errors, cancelled=bool(cancelled))
            raise

    def publish_external(self, packet):
        with self.lock:
            if self.mode != "external":
                raise RuntimeError(f"external publication is quiesced: {self.mode}")
            process = self.external.get("process")
            if process is not None and process.poll() is not None:
                raise RuntimeError("external solver has exited; publication refused and last accepted snapshot retained")
            packet = copy.deepcopy(packet)
            frozen = immutable(packet)
            snapshot = external_snapshot(packet, self.names)
            receipt = self.boundary.publish(self.lease, packet)
            self._packet = frozen
            self._snapshot = snapshot
            self.sequence = receipt["sequence"]
            return receipt

    async def resume_builtin(self, provider, worker_factory, epoch, reason, provenance):
        if not np.isfinite(epoch) or not isinstance(reason, str) or not reason.strip():
            raise ValueError("return to built-in dynamics requires a finite reseed epoch and explicit reason")
        with self.lock:
            if self.mode not in ("external", "stopped") or self.external is None:
                raise RuntimeError(f"built-in reseed cannot start while {self.mode}")
            self.mode = "quiescing"
            external = self.external
        errors = []
        cancelled = []
        worker = None
        try:
            if external["kind"] == "local_process":
                if external["process"].poll() is None:
                    result = external["stop"]()
                    if inspect.isawaitable(result) or isinstance(result, Future):
                        await self._wait([result], "stopping external solver", None, errors, cancelled)
                await self._wait([asyncio.to_thread(external["process"].wait)], "verifying external worker exit", None, errors, cancelled)
                if external["process"].poll() != 0:
                    errors.append("external solver exited unsuccessfully")
            if errors:
                raise RuntimeError(f"external solver drainage failed: {errors}")
            if cancelled:
                raise asyncio.CancelledError("built-in resume cancelled after external drainage; lease retained")
            candidate = StateBoundary(self.names, self.utc_to_et)
            lease = candidate.claim(*provider, self.names)
            worker = worker_factory()
            worker.mode = "dynamics"
            future = worker.initialize(float(epoch))
            values = await self._wait([future], "seeding a separate built-in dynamics ownership branch", worker, errors, cancelled)
            if errors:
                raise RuntimeError(f"built-in reseed failed: {errors}")
            if cancelled:
                raise asyncio.CancelledError("built-in reseed cancelled; external lease retained")
            snapshot = values[0]
            if snapshot["mode"] != "dynamics" or snapshot["branch_seed_et"] != float(epoch) or snapshot["et"] != float(epoch):
                raise ValueError("worker did not return the explicitly requested dynamics seed")
            provenance = {
                **copy.deepcopy(provenance),
                "handoff_reseed": {
                    "epoch_tdb_s": float(epoch),
                    "reason": reason,
                    "previous_provider": self.lease.identity(),
                    "continuity": "explicit reference reseed; no continuity with external states is claimed",
                },
            }
            packet = packet_from_snapshot(snapshot, self.names, lease, 0, provenance)
            receipt = candidate.publish(lease, packet)
            frozen = immutable(snapshot)
            frozen_packet = immutable(packet)
            with self.lock:
                self.boundary.release(self.lease)
                self.boundary = candidate
                self.lease = lease
                self.worker = worker
                self.provenance = provenance
                self.sequence = 0
                self._snapshot = frozen
                self._packet = frozen_packet
                self.external = None
                self.mode = "builtin"
                worker.future = None
            self.emit("provider.reseed.completed", **self.status(), reason=reason, epoch_tdb_s=float(epoch), continuity=False)
            return receipt
        except BaseException:
            if worker is not None:
                await self._stop_worker(worker, errors, cancelled)
            with self.lock:
                self.mode = "stopped"
            self.emit("provider.reseed.failed", **self.status(), errors=errors, cancelled=bool(cancelled))
            raise

    async def close(self):
        with self.lock:
            if self.mode == "closed":
                return
            if self.mode in ("starting", "quiescing"):
                raise RuntimeError("finish the current provider transition before closing ownership")
            self.mode = "quiescing"
            worker = self.worker
            external = self.external
        errors = []
        cancelled = []
        try:
            if worker is not None:
                await self._stop_worker(worker, errors, cancelled)
            elif external and external["kind"] == "local_process":
                if external["process"].poll() is None:
                    result = external["stop"]()
                    if inspect.isawaitable(result) or isinstance(result, Future):
                        await self._wait([result], "stopping external solver", None, errors, cancelled)
                await self._wait([asyncio.to_thread(external["process"].wait)], "verifying external worker exit", None, errors, cancelled)
                if external["process"].poll() != 0:
                    errors.append("external solver exited unsuccessfully")
            if errors:
                raise RuntimeError(f"provider shutdown failed: {errors}")
            if cancelled:
                raise asyncio.CancelledError("shutdown cancelled after drainage; owner lease retained")
            with self.lock:
                self.boundary.release(self.lease)
                self.worker = None
                self.external = None
                self._snapshot = None
                self._packet = None
                self.mode = "closed"
                self.offers.clear()
            self.emit("provider.closed", provider=self.lease.identity())
        except BaseException:
            with self.lock:
                self.mode = "stopped" if worker is None or worker.process.poll() is not None else "failed"
            self.emit("provider.close.failed", **self.status(), errors=errors, cancelled=bool(cancelled))
            raise


class NativePhysics:
    """Preserve native worker calls while routing state ownership through one adapter."""

    def __init__(self, provider):
        self.provider = provider

    @classmethod
    def create(cls, names, utc_to_et, provider, worker_factory, provenance, emit):
        return cls(ProviderRuntime(names, utc_to_et, provider, worker_factory, provenance, emit))

    @classmethod
    def adopt(cls, names, utc_to_et, provider, worker, snapshot, provenance, emit, *, all_work_settled):
        return cls(ProviderRuntime.adopt(names, utc_to_et, provider, worker, snapshot, provenance, emit, all_work_settled=all_work_settled))

    @property
    def lease(self):
        return self.provider.lease

    @property
    def mode(self):
        return self.provider.worker.mode if self.provider.mode == "builtin" else self.provider.mode

    @mode.setter
    def mode(self, value):
        with self.provider.lock:
            self.provider._builtin()
            if value not in ("dynamics", "reference"):
                raise ValueError("built-in mode must be dynamics or reference")
            if self.provider.pending:
                raise RuntimeError("settle owned requests before changing solver mode")
            self.provider.worker.mode = value

    @property
    def future(self):
        return self.provider.worker.future if self.provider.mode == "builtin" else None

    @property
    def branch(self):
        return self.provider.snapshot()["branch"] if self.provider._snapshot is not None else self.provider.worker.branch

    @property
    def seed_et(self):
        return self.provider.snapshot().get("branch_seed_et") if self.provider._snapshot is not None else None

    @property
    def session(self):
        return self.provider.lease.session

    @property
    def process(self):
        return self.provider.worker.process if self.provider.worker else self.provider.external.get("process") if self.provider.external else None

    @property
    def directory(self):
        return getattr(self.provider.worker, "directory", None)

    @property
    def closed(self):
        return self.provider.mode == "closed"

    def seed(self, et):
        with self.provider.lock:
            self.provider._builtin()
            if self.provider.pending:
                raise RuntimeError("settle owned requests before synchronous seed")
            snapshot = self.provider.worker.seed(et)
            self.provider.accept_builtin(snapshot, self.lease)
            return self.provider.snapshot()

    def request(self, et, via=None):
        return self.provider.request(et, via) is not None

    def initialize(self, et, reason="native runtime requested an explicit epoch reseed"):
        return self.provider.initialize(et, reason)

    def paths(self, year):
        return self.provider.paths(year)

    def prefetch_paths(self, year):
        """A year's path bundle requested ahead of need; it stays outside the owned set, so it never blocks an acceptance, a seed or a handoff, until adopt_auxiliary claims it."""
        with self.provider.lock:
            self.provider._builtin()
            return self.provider.worker.paths(year)

    def adopt_auxiliary(self, future):
        with self.provider.lock:
            self.provider._builtin()
            self.provider.pending.add(future)
            return future

    def complete_auxiliary(self, future):
        return self.provider.complete_auxiliary(future)

    def accept(self, snapshot, lease, future):
        self.provider.accept_builtin(snapshot, lease, future)
        return self.provider.snapshot()

    def reject(self, future, lease, reason):
        return self.provider.reject_builtin(future, lease, reason)

    async def close(self):
        await self.provider.close()
