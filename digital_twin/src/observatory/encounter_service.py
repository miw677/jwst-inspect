"""Serialize immutable encounter intervals away from the Kit event thread."""

import copy
import hashlib
import json
import os
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc
from .encounter import Encounter
from .encounter_timing import atomic_json_measured, retain


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def owner_locks(first, second):
    ordered = sorted((first, second), key=lambda item: item.owner_id)
    with ordered[0].lock, ordered[1].lock:
        yield


class EncounterHandoffCommittedError(RuntimeError):
    """Report a committed owner transition whose secondary cleanup or reporting failed."""

    def __init__(self, state, receipt, offer, cause, reporting_errors, cleanup_pending):
        self.outcome = {
            "status": "committed",
            "state": copy.deepcopy(state),
            "receipt": str(receipt),
            "offer_id": offer["id"],
            "source_owner": offer["source_owner"],
            "destination_owner": offer["destination_owner"],
            "cleanup_pending": bool(cleanup_pending),
            "secondary_error": f"{type(cause).__name__}: {cause}",
            "reporting_errors": copy.deepcopy(reporting_errors),
        }
        super().__init__(
            f"Encounter handoff committed to {offer['destination_owner']}; secondary cleanup/reporting failed: {type(cause).__name__}: {cause}; receipt={receipt}"
        )


def persist_interval(directory, identifier, current, environment, result, initialize, arrival, integration):
    """Write one interval's receipt with its physics steps, the checkpoint of the core it produced, and the latest pointer; returns the receipt path."""
    started = time.perf_counter()
    timing = {}
    directory = Path(directory)
    if result["et"] != environment["et"]:
        raise RuntimeError("encounter did not produce the accepted environment epoch")
    stored = plain({key: value for key, value in current.__dict__.items() if key not in ("interval_records", "earth_model")})
    copied = time.perf_counter()
    checkpoint_digest = hashlib.sha256(json.dumps(stored, sort_keys=True, allow_nan=False).encode()).hexdigest()
    timing.update(core_plain_s=copied - started, core_digest_s=time.perf_counter() - copied)
    receipt = {
        "schema": "observatory-encounter-interval-v1",
        "id": identifier,
        "created_utc": utc(),
        "environment": plain(environment),
        "state": result,
        "physics_steps": getattr(current, "interval_records", []),
        "source": current.identity,
        "initialization": initialize,
        "arrival": arrival,
        "checkpoint_core_sha256": checkpoint_digest,
        "integration": integration,
    }
    path = directory / (identifier + ".json")
    atomic_json_measured(path, receipt, timing, "receipt")
    hash_started = time.perf_counter()
    receipt_sha256 = sha256(path)
    timing["receipt_hash_s"] = time.perf_counter() - hash_started
    atomic_json_measured(
        directory / (identifier + ".checkpoint.json"),
        {"schema": "observatory-encounter-checkpoint-v1", "core": stored, "receipt": str(path), "receipt_sha256": receipt_sha256},
        timing,
        "checkpoint",
    )
    atomic_json_measured(
        directory / "latest.json",
        {"id": identifier, "receipt": str(path), "sha256": receipt_sha256, "et": result["et"], "step_id": result["step_id"]},
        timing,
        "latest",
    )
    timing.update(
        total_s=time.perf_counter() - started,
        receipt_sha256=receipt_sha256,
        receipt_path=str(path),
        physics_steps=len(getattr(current, "interval_records", [])),
    )
    retain(directory, identifier, "persistence", timing)
    return path


class EncounterService:
    def __init__(self, engineering, config, directory, receipt_lag=0):
        self.engineering = copy.deepcopy(engineering)
        # answered intervals whose receipt the solver may still be writing; 0 has every receipt on disk when its result returns
        self.receipt_lag = int(receipt_lag)
        self.config = copy.deepcopy(config)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observatory-encounter")
        self.lock = threading.RLock()
        self.core = None
        self.future = None
        self.closing = False
        self.close_future = None
        self.abort_reason = None
        self.operator_commands = []
        self.owner_id = uuid.uuid4().hex
        self.owner_pid = os.getpid()
        self.outgoing_handoff = None
        self.incoming_handoff = None
        self.ownership_transferred = False
        self.executor_retired = False
        self.solver = None
        self.last_timing = {}

    def _solver(self):
        """The child process that integrates the intervals, started on the first advance; OBS_ENCOUNTER_SOLVER_PROCESS=0 integrates in this process."""
        if not bool(int(knob("OBS_ENCOUNTER_SOLVER_PROCESS", 1))):
            return None
        if self.solver is None:
            from .encounter_worker import SolverProcess

            self.solver = SolverProcess(self.directory, knob, self.receipt_lag)
            print(f"Encounter solver process started pid={self.solver.pid} log={self.solver.log_path}", flush=True)
        return self.solver

    def _require_process(self):
        if self.owner_pid != os.getpid():
            raise RuntimeError("encounter ownership is valid only in its creating process")

    @property
    def busy(self):
        with self.lock:
            return self.future is not None and not self.future.done()

    def _submit(self, environment, initialize, checkpoint=None, arrival=None):
        submitted = time.perf_counter()
        self._require_process()
        environment = copy.deepcopy(environment)
        arrival = copy.deepcopy(arrival)
        with self.lock:
            if self.ownership_transferred:
                raise RuntimeError("encounter ownership transferred; this service cannot submit again")
            if self.outgoing_handoff is not None or self.incoming_handoff is not None:
                raise RuntimeError("encounter ownership handoff is pending")
            if self.closing:
                raise RuntimeError("encounter service is closing")
            if self.busy:
                raise RuntimeError("encounter interval already pending; retain the previous composed packet")
            if initialize and self.core is not None:
                raise RuntimeError("encounter already initialized; create an explicit new branch")
            if not initialize and self.core is None:
                raise RuntimeError("encounter initialization has not completed")
            copy_started = time.perf_counter()
            candidate = copy.deepcopy(self.core)
            candidate_copy_s = time.perf_counter() - copy_started
            reason = self.abort_reason
            self.abort_reason = None
            commands = self.operator_commands
            self.operator_commands = []
            identifier = uuid.uuid4().hex

            queued = time.perf_counter()

            def work():
                started = time.perf_counter()
                timing = {"submission_s": queued - submitted, "candidate_copy_s": candidate_copy_s, "queue_wait_s": started - queued}
                print(f"Encounter interval start id={identifier} et={environment['et']} initialization={initialize}", flush=True)
                try:
                    current = (
                        Encounter.restore(checkpoint)
                        if checkpoint is not None
                        else Encounter(
                            self.engineering,
                            self.config,
                            environment,
                            resources=None if arrival is None else arrival["resources"],
                            initial_state=None if arrival is None else arrival["initial_state"],
                        )
                        if initialize
                        else candidate
                    )
                    if reason:
                        current.abort(reason)
                    for command in commands:
                        try:
                            current.operator_command(command)
                        except ValueError as refused:
                            # accepted against an earlier state, refused against this one: the interval flies on and the refusal is on record
                            current.event_log.append({"et": current.et, "event": "operator_refused", "command": copy.deepcopy(command), "reason": str(refused)})
                            print(f"Encounter operator command refused id={identifier} kind={command.get('kind')} reason={refused}", flush=True)
                    prepared = time.perf_counter()
                    timing["prepare_s"] = prepared - started
                    solver = None if initialize else self._solver()
                    if initialize:
                        result = current.state()
                        path = persist_interval(self.directory, identifier, current, environment, result, initialize, arrival, None)
                    elif solver is None:
                        from .encounter import LAST_INTEGRATION

                        result = current.advance(environment)
                        path = persist_interval(self.directory, identifier, current, environment, result, initialize, arrival, dict(LAST_INTEGRATION))
                    else:
                        # the child writes the receipt beside the steps it integrated and returns the core without them
                        current, result, _ = solver.advance(
                            current, environment, persist={"directory": str(self.directory), "identifier": identifier, "arrival": arrival}
                        )
                        path = Path(solver.last_receipt)
                    timing["integrate_persist_exchange_s"] = time.perf_counter() - prepared
                    response_started = time.perf_counter()
                    response = copy.deepcopy(result)
                    timing["response_copy_s"] = time.perf_counter() - response_started
                    timing["total_s"] = time.perf_counter() - submitted
                    if solver is not None:
                        timing["solver_exchange"] = solver.last_timing
                    with self.lock:
                        self.core = current
                        self.last_timing = timing
                    retain(self.directory, identifier, "service", timing)
                    print(
                        f"Encounter interval complete id={identifier} et={result['et']} phase={result['phase']} clearance_m={result['safety']['surface_clearance_bound_m']} receipt={path}",
                        flush=True,
                    )
                    return response
                except BaseException as exc:
                    with self.lock:
                        if reason and self.abort_reason is None:
                            self.abort_reason = reason
                        # a rejected interval committed nothing, so its operator commands wait for the next one
                        self.operator_commands = commands + self.operator_commands
                    atomic_json(
                        self.directory / (identifier + ".failure.json"),
                        {
                            "id": identifier,
                            "created_utc": utc(),
                            "requested_environment": plain(environment),
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                            "previous_epoch": None if candidate is None else candidate.et,
                            "state_committed": False,
                        },
                    )
                    print(f"Encounter interval rejected id={identifier} error={exc} state_committed=False", flush=True)
                    raise

            self.future = self.pool.submit(work)
            return self.future

    def initialize(self, environment, target="JWST", arrival=None):
        """Seed the proximity encounter at the nominal station, or, with an arrival, from the target-relative state and stores a recorded leg hands over."""
        if target != environment["target"]["name"]:
            raise ValueError("requested encounter target differs from environment")
        return self._submit(environment, True, arrival=arrival)

    def request_advance(self, environment_end):
        return self._submit(environment_end, False)

    def flush(self):
        """Wait until every answered interval's receipt is on disk (a receipt lag above zero answers before writing)."""
        if self.solver is not None and not self.busy:
            self.solver.flush()

    def prepare_handoff(self, destination, environment):
        """Quiesce an idle same-process owner and bind one destination to an accepted receipt."""
        if not isinstance(destination, EncounterService) or destination is self:
            raise ValueError("handoff needs a different same-process encounter service")
        self._require_process()
        destination._require_process()
        environment = copy.deepcopy(environment)
        with owner_locks(self, destination):
            for owner in (self, destination):
                if owner.closing or owner.ownership_transferred or owner.busy or owner.incoming_handoff is not None or owner.outgoing_handoff is not None:
                    raise RuntimeError("handoff owner is busy, closed, transferred or already reserved")
            if self.core is None or destination.core is not None:
                raise RuntimeError("handoff requires an initialized source and an empty destination")
            if self.abort_reason is not None:
                raise RuntimeError("process the accepted abort command before a handoff")
            if self.engineering != destination.engineering:
                raise ValueError("handoff cannot change the vehicle engineering model")
            if environment["target"]["name"] != destination.config["target"] or environment["et"] != self.core.et:
                raise ValueError("handoff destination target and exact epoch must be explicit")
            if self.solver is not None:
                # the child answers an interval before its receipt is written; the handoff binds the latest receipt on disk
                self.solver.flush()
            latest = json.loads((self.directory / "latest.json").read_text())
            path = Path(latest["receipt"])
            if path.parent != self.directory or sha256(path) != latest["sha256"]:
                raise ValueError("handoff preceding receipt is not the current source receipt")
            receipt = json.loads(path.read_text())
            stored = plain({k: v for k, v in self.core.__dict__.items() if k not in ("interval_records", "earth_model")})
            if receipt["state"] != self.core.state() or receipt["checkpoint_core_sha256"] != digest(stored):
                raise ValueError("handoff source differs from its accepted physical checkpoint")
            packet = self.core.handoff_state()
            offer = {
                "schema": "observatory-encounter-handoff-offer-v1",
                "id": uuid.uuid4().hex,
                "ownership_scope": "same_process_only",
                "owner_pid": self.owner_pid,
                "source_owner": self.owner_id,
                "destination_owner": destination.owner_id,
                "source_branch": self.core.branch,
                "source_environment_branch": self.core.environment["branch"],
                "destination_environment_branch": environment["branch"],
                "source_target": self.core.config["target"],
                "destination_target": environment["target"]["name"],
                "et": self.core.et,
                "state_sha256": digest(packet),
                "environment_sha256": digest(environment),
                "preceding_receipt": str(path),
                "preceding_receipt_sha256": latest["sha256"],
            }
            atomic_json(self.directory / (offer["id"] + ".handoff.offer.json"), offer)
            reservation = {"offer": copy.deepcopy(offer), "source": self, "destination": destination, "started": False}
            self.outgoing_handoff = reservation
            destination.incoming_handoff = reservation
            return {"state_packet": packet, "handoff_receipt": copy.deepcopy(offer)}

    def cancel_handoff(self, handoff_receipt):
        """Return ownership after an unconsumed offer without changing accepted state."""
        self._require_process()
        reservation = self.outgoing_handoff
        if reservation is None:
            raise RuntimeError("stale or consumed handoff offer")
        destination = reservation["destination"]
        with owner_locks(self, destination):
            if self.outgoing_handoff is not reservation or destination.incoming_handoff is not reservation or reservation["offer"] != handoff_receipt:
                raise RuntimeError("stale or mismatched handoff offer")
            if reservation["started"]:
                raise RuntimeError("handoff acceptance is already pending")
            atomic_json(
                self.directory / (handoff_receipt["id"] + ".handoff.cancelled.json"),
                {"offer": handoff_receipt, "utc": utc(), "status": "cancelled", "source_state_preserved": True},
            )
            self.outgoing_handoff = None
            destination.incoming_handoff = None
            return {"status": "cancelled", "source_owner": self.owner_id}

    def initialize_from_state(self, environment, state_packet, handoff_receipt):
        """Consume a bound offer transactionally without reseeding the physical vehicle."""
        self._require_process()
        reservation = self.incoming_handoff
        if reservation is None:
            raise RuntimeError("no live same-process ownership offer for this destination")
        source = reservation["source"]
        environment = copy.deepcopy(environment)
        state_packet = copy.deepcopy(state_packet)
        offer = copy.deepcopy(handoff_receipt)
        with owner_locks(source, self):
            if (
                source.outgoing_handoff is not reservation
                or self.incoming_handoff is not reservation
                or reservation["started"]
                or reservation["offer"] != offer
            ):
                raise RuntimeError("stale, consumed or mismatched handoff offer")
            if self.core is not None or self.busy or self.closing or source.closing:
                raise RuntimeError("handoff source or destination lifecycle changed")
            reservation["started"] = True
            identifier = uuid.uuid4().hex

            def rollback():
                with owner_locks(source, self):
                    if source.outgoing_handoff is reservation:
                        source.outgoing_handoff = None
                    if self.incoming_handoff is reservation:
                        self.incoming_handoff = None

            def work():
                committed = False
                try:
                    print(f"Encounter handoff start id={identifier} offer={offer['id']} source={source.owner_id} destination={self.owner_id}", flush=True)
                    if digest(state_packet) != offer["state_sha256"] or digest(environment) != offer["environment_sha256"]:
                        raise ValueError("handoff state or destination environment differs from the ownership offer")
                    previous = Path(offer["preceding_receipt"])
                    if sha256(previous) != offer["preceding_receipt_sha256"]:
                        raise ValueError("handoff preceding receipt changed")
                    current = Encounter.from_state(self.engineering, self.config, environment, state_packet)
                    result = current.state()
                    stored = plain({k: v for k, v in current.__dict__.items() if k not in ("interval_records", "earth_model")})
                    receipt = {
                        "schema": "observatory-encounter-interval-v1",
                        "id": identifier,
                        "created_utc": utc(),
                        "environment": plain(environment),
                        "state": result,
                        "physics_steps": [],
                        "source": current.identity,
                        "initialization": True,
                        "checkpoint_core_sha256": digest(stored),
                        "handoff": offer,
                    }
                    path = self.directory / (identifier + ".json")
                    atomic_json(path, receipt)
                    receipt_sha256 = sha256(path)
                    atomic_json(
                        self.directory / (identifier + ".checkpoint.json"),
                        {"schema": "observatory-encounter-checkpoint-v1", "core": stored, "receipt": str(path), "receipt_sha256": receipt_sha256},
                    )
                    response = copy.deepcopy(result)
                    close_response = {"status": "transferred", "destination_owner": self.owner_id, "last_state": source.state()}
                    with owner_locks(source, self):
                        if (
                            source.outgoing_handoff is not reservation
                            or self.incoming_handoff is not reservation
                            or source.core.handoff_state() != state_packet
                        ):
                            raise RuntimeError("handoff ownership or accepted source state changed before commit")
                        atomic_json(
                            self.directory / "latest.json",
                            {
                                "id": identifier,
                                "receipt": str(path),
                                "sha256": receipt_sha256,
                                "et": result["et"],
                                "step_id": result["step_id"],
                                "ownership_transfer": offer["id"],
                            },
                        )
                        self.core = current
                        source.ownership_transferred = True
                        source.closing = True
                        source.close_future = Future()
                        source.close_future.set_result(close_response)
                        source.outgoing_handoff = None
                        self.incoming_handoff = None
                        committed = True
                    source.pool.shutdown(wait=False)
                    source.executor_retired = True
                    print(f"Encounter handoff complete id={identifier} branch={current.branch} et={current.et} receipt={path}", flush=True)
                    return response
                except BaseException as exc:
                    if not committed:
                        rollback()
                    reporting_errors = []
                    try:
                        atomic_json(
                            self.directory / (identifier + ".failure.json"),
                            {
                                "id": identifier,
                                "utc": utc(),
                                "offer": offer,
                                "error": str(exc),
                                "traceback": traceback.format_exc(),
                                "state_committed": committed,
                                "source_state_preserved": True,
                            },
                        )
                    except BaseException as logging_error:
                        reporting_errors.append(f"persistence: {type(logging_error).__name__}: {logging_error}")
                        try:
                            print(
                                f"Encounter handoff failure persistence error id={identifier} error={logging_error} original={exc} committed={committed}",
                                flush=True,
                            )
                        except BaseException as console_error:
                            reporting_errors.append(f"console: {type(console_error).__name__}: {console_error}")
                    if committed:
                        raise EncounterHandoffCommittedError(response, path, offer, exc, reporting_errors, not source.executor_retired) from exc
                    raise

            try:
                self.future = self.pool.submit(work)
            except BaseException:
                rollback()
                raise

            def cancelled(future):
                if not future.cancelled():
                    return
                rollback()
                try:
                    atomic_json(
                        self.directory / (identifier + ".cancelled.json"),
                        {"id": identifier, "utc": utc(), "offer": offer, "status": "cancelled", "state_committed": False, "source_state_preserved": True},
                    )
                except BaseException as exc:
                    print(f"Encounter handoff cancellation persistence error id={identifier} error={exc}", flush=True)

            self.future.add_done_callback(cancelled)
            return self.future

    def resume(self, checkpoint_path):
        record = json.loads(Path(checkpoint_path).read_text())
        if record["schema"] != "observatory-encounter-checkpoint-v1" or sha256(record["receipt"]) != record["receipt_sha256"]:
            raise ValueError("checkpoint receipt identity is invalid")
        retained = json.loads(Path(record["receipt"]).read_text())
        if hashlib.sha256(json.dumps(record["core"], sort_keys=True, allow_nan=False).encode()).hexdigest() != retained["checkpoint_core_sha256"]:
            raise ValueError("checkpoint internal state differs from retained hash")
        core = Encounter.restore(record["core"])
        if core.state() != retained["state"]:
            raise ValueError("checkpoint physical state differs from interval receipt")
        if core.engineering != self.engineering or core.config != Encounter(self.engineering, self.config, core.environment).config:
            raise ValueError("resume configuration differs from service")
        return self._submit(core.environment, True, record["core"])

    def fork_checkpoint(self, checkpoint_path, equivalence_receipt):
        """Start an explicit source transition from an unchanged verified physical checkpoint."""
        from .recording_replay import transitioned_checkpoint

        with self.lock:
            if self.core is not None or self.busy or self.closing:
                raise RuntimeError("source transition requires a new idle encounter service")
            core = transitioned_checkpoint(checkpoint_path, equivalence_receipt, self.engineering, self.config)
            self.config = copy.deepcopy(core["config"])
            return self._submit(core["environment"], True, core)

    def state(self):
        with self.lock:
            if self.core is None:
                raise RuntimeError("encounter initialization has not completed")
            return copy.deepcopy(self.core.state())

    def target_state(self):
        with self.lock:
            if self.core is None:
                raise RuntimeError("encounter initialization has not completed")
            return copy.deepcopy(self.core.target_state())

    def abort(self, reason):
        self._require_process()
        if not str(reason).strip():
            raise ValueError("abort reason is required")
        with self.lock:
            if self.ownership_transferred or self.outgoing_handoff is not None or self.incoming_handoff is not None:
                raise RuntimeError("encounter ownership is transferred or a handoff is pending")
            if self.closing:
                raise RuntimeError("encounter service is closing")
            self.abort_reason = str(reason)
        return {"status": "accepted", "effect": "next serialized physical interval", "reason": str(reason)}

    def command(self, command):
        """Queue one operator command for the next serialized physical interval, after checking it against the accepted state and every command already queued."""
        self._require_process()
        with self.lock:
            if self.ownership_transferred or self.outgoing_handoff is not None or self.incoming_handoff is not None:
                raise RuntimeError("encounter ownership is transferred or a handoff is pending")
            if self.closing:
                raise RuntimeError("encounter service is closing")
            if self.core is None:
                raise RuntimeError("encounter initialization has not completed")
            trial = copy.deepcopy(self.core)
            for queued in self.operator_commands:
                trial.operator_command(queued)
            trial.operator_command(command)
            self.operator_commands.append(copy.deepcopy(command))
            return {
                "status": "accepted",
                "effect": "next serialized physical interval",
                "queued": len(self.operator_commands),
                "phase": trial.phase,
                "operator": trial.state()["operator"],
            }

    def close(self):
        self._require_process()
        with self.lock:
            if self.close_future is not None:
                if self.ownership_transferred and not self.executor_retired:
                    self.pool.shutdown(wait=False)
                    self.executor_retired = True
                return self.close_future
            if self.outgoing_handoff is not None or self.incoming_handoff is not None:
                raise RuntimeError("cancel or finish the pending ownership handoff before closing")
            self.closing = True

            def closed():
                if self.solver is not None:
                    self.solver.close()
                return {"status": "closed", "last_state": None if self.core is None else self.core.state()}

            self.close_future = self.pool.submit(closed)
            self.pool.shutdown(wait=False)
            self.executor_retired = True
            return self.close_future
