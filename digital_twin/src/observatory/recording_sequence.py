"""Record checkpointed scientific frames at explicit physical epochs with one writer."""

import asyncio
import copy
import json
import math
import re
import time
import uuid
from pathlib import Path

import numpy as np
import omni.kit.app

from .capture_contract import accepted_inspector, camera_sample, configuration, require_same
from .common import PendingAction, atomic_json, knob, sha256, utc
from .coverage import sequence_coverage, target_components
from .sequence_grid import frame_indices

# multiple of the settling estimate carried in a survey-sized record; the record ends early at encounter completion, so the cost of a high bound is only reserved frames
SETTLE_ALLOWANCE = float(knob("OBS_SURVEY_SETTLE_ALLOWANCE", 2.0))


def survey_span_s(packet, parameters):
    """An upper bound on the physical seconds the encounter still needs: the approach or the rest of the current pass, the remaining passes, and the retreat, at the declared speeds."""
    evidence = packet["evidence"]
    ring = float(evidence["survey_ring_radius_m"])
    passes = int(evidence["survey_passes"])
    current = int(evidence["survey_pass"])
    pass_s = float(parameters["survey_angle_rad"]) * ring / float(parameters["survey_speed_m_s"])
    approach_s = (float(parameters["initial_surface_clearance_m"]) - float(parameters["survey_surface_clearance_m"])) / float(parameters["approach_speed_m_s"])
    # the proportional-derivative station controller settles asymptotically at each arrival, so the travel time at the declared speed is not a bound on its own;
    # the slowest closed-loop root of e'' + kv e' + kp e = 0 gives the decay rate, and the arrival tolerance is reached after ln(travel / tolerance) time constants
    kp, kv = float(parameters["position_gain_s2"]), float(parameters["velocity_gain_s"])
    roots = np.roots([1.0, kv, kp])
    decay = float(min(abs(root.real) for root in roots))
    travel = float(parameters["initial_surface_clearance_m"]) - float(parameters["survey_surface_clearance_m"])
    settle_s = SETTLE_ALLOWANCE * math.log(max(travel / float(parameters["arrival_position_tolerance_m"]), math.e)) / decay if decay > 0 else float("inf")
    if packet["phase"] == "approach":
        remaining = approach_s + settle_s + passes * pass_s
    elif packet["phase"] == "survey":
        swept = max(0.0, min(float(evidence["actual_survey_angle_rad"]), float(parameters["survey_angle_rad"])))
        remaining = (float(parameters["survey_angle_rad"]) - swept) * ring / float(parameters["survey_speed_m_s"]) + (passes - current) * pass_s
    else:
        remaining = 0.0
    total = remaining + approach_s + settle_s
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"encounter phase {packet['phase']} leaves no survey span to record")
    return total


def verify_frames(record):
    frame_indices(record)
    for frame in record["frames"]:
        path = frame["manifest"]
        if sha256(path) != frame["manifest_sha256"]:
            raise ValueError(f"recorded frame manifest changed: {path}")
        manifest = json.loads(open(path).read())
        for item in manifest["files"]:
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError(f"recorded scientific output changed: {item['path']}")


class RecordingSequence:
    def __init__(self, runtime):
        self.runtime = runtime
        self.future = None
        self.record = None
        self.stop_requested = False

    @property
    def active(self):
        return self.future is not None and not self.future.done()

    def state(self):
        record = self.record or {}
        return {
            "active": self.active,
            "stop_requested": self.stop_requested,
            "id": record.get("id"),
            "status": record.get("status"),
            "completed_frames": len(record.get("frames", [])),
            "requested_frames": record.get("count"),
            "step_tdb_seconds": record.get("step_tdb_seconds"),
            "manifest": record.get("manifest"),
            "sampling": record.get("sampling", "epochs"),
            "camera_path": record.get("camera_path"),
            "coverage": {k: v for k, v in record.get("coverage", {}).items() if k != "summary"} or None,
            "backpressure": "one held composite state, one render, one persisted payload; no frame dropping",
        }

    def stop(self, reason):
        self.stop_requested = True
        self.runtime.activity.emit("recording.stop_requested", reason=reason, sequence=self.state())
        return {"stop_requested": self.active, "reason": reason, "policy": "finish and retain the current synchronized frame before stopping"}

    def start(self, frames=None, step_seconds=None, resume=None, camera_path=None, sampling="epochs", capture_phases=None, require_target_in_frame=None):
        r = self.runtime
        window = None
        if capture_phases is not None or require_target_in_frame is not None:
            if sampling != "encounter":
                raise ValueError("a capture window follows the encounter; it requires encounter sampling")
            phases = [str(phase) for phase in (capture_phases or [])]
            if capture_phases is not None and not phases:
                raise ValueError("a capture window needs at least one encounter phase")
            window = {"phases": phases or None, "require_target_in_frame": bool(require_target_in_frame)}
        if self.active:
            raise RuntimeError("a scientific sequence is already running")
        if sampling not in ("epochs", "encounter"):
            raise ValueError("sampling must be epochs or encounter")
        if r.recorder.busy or r.transition or r.tour or r.flyover:
            raise RuntimeError("settle the camera, terrain tour and recorder before recording a scientific sequence")
        if sampling == "epochs" and (r.playing or r.physics.future or r.calendar_task and not r.calendar_task.done()):
            raise RuntimeError("pause and settle propagation before an explicit epoch sequence")
        if sampling == "encounter" and (camera_path is None or not getattr(r, "encounter", None) or not r.encounter.active):
            raise ValueError("encounter sampling requires an active inspector and an explicit mounted camera path")
        if resume is not None:
            if not re.fullmatch(r"[0-9a-f]{32}", str(resume)):
                raise ValueError("resume requires a retained sequence identifier")
            path = r.root / "outputs/sequences" / str(resume) / "manifest.json"
            record = json.loads(path.read_text())
            if record["session"] != r.session or record["source_sha256"] != r.identity()["source_sha256"]:
                raise ValueError("sequence belongs to another native session or source; reconnect to its owning session")
            if frames is not None and int(frames) != record["count"]:
                raise ValueError("resume cannot change the sequence frame count")
            if step_seconds is not None and float(step_seconds) != record["step_tdb_seconds"]:
                raise ValueError("resume cannot change physical cadence")
            if record.get("sampling", "epochs") != sampling or record.get("camera_path") != camera_path:
                raise ValueError("resume cannot change sampling mode or camera path")
            if record.get("capture_window") != window:
                raise ValueError("resume cannot change the capture window")
        else:
            interval = float(knob("OBS_RECORDING_STEP_S", 60.0) if step_seconds is None else step_seconds)
            if not np.isfinite(interval) or interval <= 0:
                raise ValueError("recording cadence must be finite positive TDB seconds")
            if frames == "survey":
                # a full-sweep record sizes itself from the encounter's remaining approach, survey passes and retreat; it ends early once the encounter completes
                if sampling != "encounter":
                    raise ValueError("a survey-sized record requires encounter sampling")
                count = math.ceil(survey_span_s(r.encounter.packet, r.encounter.config["parameters"]) / interval)
            else:
                count = knob("OBS_RECORDING_FRAMES", 120) if frames is None else frames
            if isinstance(count, bool) or int(count) != count or count < 1:
                raise ValueError("recording frame count must be a positive integer")
            identifier = uuid.uuid4().hex
            path = r.root / "outputs/sequences" / identifier / "manifest.json"
            record = {
                "schema": "observatory-scientific-sequence-v1",
                "id": identifier,
                "manifest": str(path),
                "session": r.session,
                "source_sha256": r.identity()["source_sha256"],
                "created_utc": utc(),
                "mode": r.physics.mode,
                "branch": r.snapshot["branch"],
                "initial_et": r.snapshot["et"],
                "count": int(count),
                "step_tdb_seconds": interval,
                "frames": [],
                "status": "preparing",
                "exposure_model": "instantaneous synchronized samples; camera exposure does not yet integrate motion over a shutter interval",
                "resume_scope": "same identified native session and branches; encounter continuation never rewinds or reseeds",
                "sampling": sampling,
                "camera_path": camera_path,
                "capture_window": window,
                "next_index": 0,
                "skipped": [],
            }
            if sampling == "epochs":
                record["capture_configuration"] = configuration(r) if camera_path is None else configuration(r, camera_path)
        if r.snapshot["branch"] != record["branch"] or r.physics.mode != record["mode"]:
            raise ValueError("resume requires the same physical branch and solver owner")
        self.record = record
        self.stop_requested = False
        r.recorder.busy = True
        token = r.acquire_transport_hold("scientific_sequence", "advance only through the explicit recorded frame epochs")
        coroutine = self.run(resume is not None, token)
        try:
            self.future = r.track_task(coroutine, "scientific_sequence")
        except BaseException:
            coroutine.close()
            r.recorder.busy = False
            r.release_transport_hold(token)
            raise
        return PendingAction(
            self.future,
            {
                "sequence": record["id"],
                "manifest": record["manifest"],
                "frames": record["count"],
                "step_tdb_seconds": record["step_tdb_seconds"],
                "resume": resume is not None,
            },
        )

    async def action(self, name, **params):
        r = self.runtime
        answer = r.dispatch(name, source="recorder", **params)
        if answer["status"] == "error":
            raise RuntimeError(answer)
        if answer["status"] == "accepted":
            app = omni.kit.app.get_app()
            reported = time.perf_counter()
            while True:
                await app.next_update_async()
                operation = r.activity.operation(answer["operation"])
                if operation["event"] in ("action.completed", "action.failed", "action.cancelled"):
                    break
                if time.perf_counter() - reported >= knob("OBS_RECORDING_PROGRESS_S", 1.0):
                    reported = time.perf_counter()
                    r.activity.progress(
                        self.future, phase="advancing physical state", completed_frames=len(self.record["frames"]), requested_frames=self.record["count"]
                    )
            if operation["event"] != "action.completed":
                raise RuntimeError(operation)

    def checkpoint(self, status, **extra):
        self.record.update(status=status, updated_utc=utc(), **extra)
        atomic_json(self.record["manifest"], self.record)

    async def settle(self):
        r = self.runtime
        app = omni.kit.app.get_app()
        requested = time.perf_counter()
        r.terrain.last_plan = 0.0
        previous = None
        changed = requested
        reported = requested
        while not self.stop_requested:
            await app.next_update_async()
            if r.sub is None or r.terrain.failure:
                raise RuntimeError(f"cannot synchronize terrain: {r.terrain.state()}")
            plan = r.terrain.plan
            if plan and plan["selection_started"] >= requested and all(token in r.terrain.loaded for token in plan["desired"]):
                r.sky.update(force=True)
                return True
            signature = (tuple(sorted(r.terrain.loaded)), len(r.terrain.queue), r.terrain.pending_key)
            now = time.perf_counter()
            if signature != previous:
                changed = now
                previous = signature
            if now - reported >= knob("OBS_RECORDING_PROGRESS_S", 1.0):
                reported = now
                r.activity.progress(
                    self.future,
                    phase="synchronizing terrain and sky",
                    terrain=r.terrain.state(),
                    completed_frames=len(self.record["frames"]),
                    requested_frames=self.record["count"],
                )
            if now - changed > knob("OBS_RECORDING_STREAM_STALL_S", 120.0):
                raise RuntimeError(f"terrain synchronization stopped progressing: {r.terrain.state()}")
        return False

    def require_encounter(self):
        r = self.runtime
        packet = accepted_inspector(r)
        record = self.record
        identity = {
            "branch": packet["branch"],
            "environment_branch": packet["environment_branch"],
            "source": packet["source"],
            "solver_owner": packet["solver_owner"],
        }
        if record.get("encounter_identity") is not None and record["encounter_identity"] != identity:
            raise RuntimeError("accepted inspector owner, source or physical branch changed while recording")
        return identity

    async def advance_encounter(self, epoch):
        r = self.runtime
        if r.snapshot["et"] > epoch:
            raise ValueError("encounter continuation cannot rewind the accepted composite epoch; start a new sequence")
        while r.snapshot["et"] < epoch:
            if self.stop_requested:
                return False
            self.require_encounter()
            if r.encounter.packet["status"] == "complete":
                # the survey and retreat finished: the sweep record ends here rather than failing
                self.record["completion"] = {"reason": "encounter_complete", "frames": len(self.record["frames"]), "packet": copy.deepcopy(r.encounter.packet)}
                r.activity.emit("recording.survey_complete", sequence=self.record["id"], frames=len(self.record["frames"]), et=r.snapshot["et"])
                return False
            if r.encounter.packet["status"] != "running":
                raise RuntimeError("encounter reached a terminal safety or mission condition before the next sample")
            before = r.snapshot["et"]
            # one step per recorded cadence: the runtime chains the sub-steps inside the worker exchange (OBS_ENCOUNTER_CHAIN_STEPS=0 restores one step per environment interval)
            interval = epoch - before if bool(int(knob("OBS_ENCOUNTER_CHAIN_STEPS", 1))) else min(epoch - before, r.encounter.maximum_step_s)
            if not np.isfinite(interval) or interval <= 0 or before + interval == before:
                raise ValueError("encounter sampling interval cannot advance finite ephemeris time")
            await self.action("step", seconds=interval)
            self.require_encounter()
            if r.snapshot["et"] <= before or r.snapshot["et"] > epoch:
                raise RuntimeError("explicit encounter step did not produce the requested forward bounded progress")
        return True

    async def coverage(self, record):
        """Coverage of the target's labelled components read off every retained frame's semantic segmentation; a failure is recorded beside the frames it could not score rather than discarding them."""
        r = self.runtime
        target = r.encounter.target
        try:
            components = target_components(r.stage, target)
            coverage = await asyncio.get_running_loop().run_in_executor(
                r.recorder.pool, sequence_coverage, record, target, [*r.ref.names, "VERITAS"], components
            )
        except Exception as exc:
            r.activity.emit("recording.coverage_failed", sequence=record["id"], target=target, error=f"{type(exc).__name__}: {exc}")
            print(f"Coverage failed sequence={record['id']} target={target} error={type(exc).__name__}: {exc}", flush=True)
            return {"target": target, "error": f"{type(exc).__name__}: {exc}"}
        return {
            "manifest": coverage["manifest"],
            "target": target,
            "components": len(components),
            "resolved_components": sum(1 for row in coverage["summary"] if row["frames_resolved"] > 0),
            "summary": coverage["summary"],
        }

    async def run(self, resuming, token=None):
        r = self.runtime
        record = self.record
        started = time.perf_counter()
        app = omni.kit.app.get_app()
        if token is None:
            token = r.acquire_transport_hold("scientific_sequence", "advance only through the explicit recorded frame epochs")
        mounted = record.get("camera_path")
        encounter_mode = record.get("sampling", "epochs") == "encounter"
        r.recorder.discard_idle_writer("scientific sequence starts with a writer built against the current scene")
        try:
            if encounter_mode:
                await r.recorder.settle_physics()
                identity = self.require_encounter()
                sample = camera_sample(r, mounted)
                instrument = sample["reference_instrument"]
                minimum = max(1 / float(instrument["maximum_rate_hz"]), float(instrument["resolved"]["exposure_s"]))
                if record["step_tdb_seconds"] < minimum:
                    raise ValueError("sampling cadence exceeds the declared reference instrument frame or exposure rate")
                if not resuming:
                    record.update(
                        initial_et=r.snapshot["et"], branch=r.snapshot["branch"], encounter_identity=identity, capture_configuration=configuration(r, mounted)
                    )
            require_same(record["capture_configuration"], configuration(r) if mounted is None else configuration(r, mounted))
            if resuming:
                r.activity.progress(
                    self.future, phase="verifying retained scientific frames", completed_frames=len(record["frames"]), requested_frames=record["count"]
                )
                await asyncio.get_running_loop().run_in_executor(r.recorder.pool, verify_frames, record)
                if record.get("status") == "completed" and (len(record["frames"]) == record["count"] or record.get("completion", {}).get("reason") in ("encounter_complete", "capture_window_closed")):
                    r.activity.emit(
                        "recording.cache_hit",
                        sequence=record["id"],
                        manifest=record["manifest"],
                        verified_frames=len(record["frames"]),
                        age_s=time.time() - Path(record["manifest"]).stat().st_mtime,
                    )
                    return {"sequence": dict(self.state(), active=False), "cache_hit": True}
                if record["frames"] and not encounter_mode and mounted is None:
                    previous = json.loads(open(record["frames"][-1]["state"]).read())
                    camera = previous["camera"]
                    state = previous["state"]
                    await self.action("seek", tdb_et=previous["snapshot"]["et"])
                    await self.action("frame", frame=state["frame"])
                    r.focus = state["focus"]
                    r.preset = state["preset"]
                    r.camera_owned = True
                    r.eye = np.asarray(camera["eye_eclipj2000_m"])
                    r.target = np.asarray(camera["target_eclipj2000_m"])
                    r.rotation = np.asarray(camera["camera_to_eclipj2000"])
                    r.origin = np.asarray(camera["render_origin_m"])
                    await app.next_update_async()
            self.checkpoint("recording")
            # epochs the capture window skips still advance the encounter, so the next epoch is counted apart from the retained frames
            for index in range(int(record.get("next_index", len(record["frames"]))), record["count"]):
                if self.stop_requested:
                    break
                epoch = record["initial_et"] + index * record["step_tdb_seconds"]
                if encounter_mode:
                    if not await self.advance_encounter(epoch):
                        break
                elif r.snapshot["et"] != epoch:
                    await self.action("seek", tdb_et=epoch)
                await app.next_update_async()
                if self.stop_requested:
                    break
                if r.snapshot["branch"] != record["branch"] or r.physics.mode != record["mode"]:
                    raise RuntimeError("physical branch or solver owner changed while recording")
                if not await self.settle():
                    break
                window = record.get("capture_window")
                if encounter_mode and window:
                    packet = r.encounter.packet
                    phase_open = window["phases"] is None or packet["phase"] in window["phases"]
                    facing = not window["require_target_in_frame"] or bool(packet["safety"].get("camera_target_center_in_frame"))
                    if not phase_open and record["frames"]:
                        record["completion"] = {"reason": "capture_window_closed", "et": epoch, "phase": packet["phase"], "frames": len(record["frames"]), "packet": copy.deepcopy(packet)}
                        r.activity.emit("recording.window_closed", sequence=record["id"], index=index, et=epoch, phase=packet["phase"])
                        break
                    if not (phase_open and facing):
                        record.setdefault("skipped", []).append({"index": index, "et": epoch, "phase": packet["phase"], "target_in_frame": bool(packet["safety"].get("camera_target_center_in_frame"))})
                        record["next_index"] = index + 1
                        r.activity.progress(self.future, phase="advancing outside the capture window", frame=index, requested_frames=record["count"], et=epoch, encounter_phase=packet["phase"])
                        self.checkpoint("recording", elapsed_s=time.perf_counter() - started)
                        continue
                require_same(record["capture_configuration"], configuration(r) if mounted is None else configuration(r, mounted))
                r.capture_hold = {"matrix": copy.deepcopy(r.camera_op.Get()), "started": time.perf_counter()}
                r.activity.progress(
                    self.future,
                    phase="capturing synchronized frame",
                    frame=index,
                    completed_frames=len(record["frames"]),
                    requested_frames=record["count"],
                    et=epoch,
                )
                capture = await r.recorder.capture(
                    keep_attached=True,
                    sequence={"id": record["id"], "index": index, "requested_et": epoch, "sampling": record.get("sampling", "epochs")},
                    camera_path=mounted,
                )
                require_same(record["capture_configuration"], configuration(r) if mounted is None else configuration(r, mounted))
                state = Path(capture["directory"]) / "state.json"
                metadata = json.loads(state.read_text())
                if metadata["snapshot"]["et"] != epoch:
                    raise RuntimeError("captured frame belongs to another physical epoch")
                if encounter_mode:
                    self.require_encounter()
                    if metadata["camera"]["composite_epoch"]["et"] != epoch:
                        raise RuntimeError("captured mounted camera belongs to another inspector epoch")
                record["frames"].append(
                    {
                        "index": index,
                        "et": epoch,
                        "manifest": capture["manifest"],
                        "manifest_sha256": sha256(capture["manifest"]),
                        "state": str(state),
                        "writer_identity": id(r.recorder.writer),
                        "render_product": r.recorder.product,
                    }
                )
                record["next_index"] = index + 1
                self.checkpoint("recording", elapsed_s=time.perf_counter() - started)
            if encounter_mode and record["frames"]:
                record["coverage"] = await self.coverage(record)
            completed = len(record["frames"]) == record["count"] or record.get("completion", {}).get("reason") in ("encounter_complete", "capture_window_closed")
            self.checkpoint("completed" if completed else "stopped", elapsed_s=time.perf_counter() - started)
            return {
                "sequence": dict(self.state(), active=False),
                "manifest": record["manifest"],
                "frames_written": len(record["frames"]),
                "physical_epoch": dict(r.snapshot["clock"]),
                "instantaneous_samples": True,
                "coverage": record.get("coverage"),
            }
        except asyncio.CancelledError:
            self.checkpoint("cancelled", elapsed_s=time.perf_counter() - started)
            raise
        except Exception as exc:
            self.checkpoint("failed", error=f"{type(exc).__name__}: {exc}", elapsed_s=time.perf_counter() - started)
            raise
        finally:
            try:
                await r.recorder.release()
            finally:
                try:
                    r.recorder.restore_camera()
                finally:
                    r.recorder.busy = False
                    r.capture_hold = None
                    r.release_transport_hold(token)
