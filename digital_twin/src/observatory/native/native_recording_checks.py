"""Validate scientific annotations or mounted-capture transport handoff in the native session."""

import copy
import hashlib
import time
import uuid
from pathlib import Path

import numpy as np
import omni.kit.app

from observatory.common import atomic_json, knob, sha256, utc
from observatory.runtime import Runtime


async def annotation_checks():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    if r.playing or r.physics.future or r.transition or r.tour:
        raise RuntimeError("recording validation requires a settled paused scene")
    out = r.root / "outputs/validation/native_recording" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    original = r.paths_visible
    physical = r.snapshot["states"].copy()
    cases = []
    try:
        for visible in (False, False, True, False):
            before = hashlib.sha256(r.stage.GetRootLayer().ExportToString().encode()).hexdigest()
            result = r.dispatch("paths", source="validation", visible=visible)
            if result["status"] != "success":
                raise RuntimeError(result)
            after = hashlib.sha256(r.stage.GetRootLayer().ExportToString().encode()).hexdigest()
            if before != after:
                raise RuntimeError("annotation visibility changed the physical USD layer")
            capture = r.dispatch("capture", source="validation")
            started = time.perf_counter()
            reported = started
            while True:
                await app.next_update_async()
                operation = r.activity.operation(capture["operation"])
                if operation["event"] in ("action.completed", "action.failed", "action.cancelled"):
                    break
                if time.perf_counter() - reported > knob("OBS_RECORDING_TEST_PROGRESS_S", 10.0):
                    reported = time.perf_counter()
                    r.activity.emit("validation.recording.waiting", operation=capture["operation"], elapsed_s=reported - started, recorder=r.recorder.state())
            if operation["event"] != "action.completed":
                raise RuntimeError(operation)
            if not np.array_equal(physical, r.snapshot["states"]):
                raise RuntimeError("scientific recording changed physical state")
            cases.append(
                {
                    "paths_visible": visible,
                    "capture": operation["result"],
                    "root_layer_unchanged_by_annotations": True,
                    "elapsed_s": time.perf_counter() - started,
                }
            )
            atomic_json(out / "progress.json", {"status": "running", "cases": cases})
        atomic_json(
            out / "result.json",
            {"status": "captures complete; pixel and calibration analysis pending", "cases": cases, "physical_state_unchanged": True, "scene": r.identity()},
        )
        r.activity.emit("validation.recording.captured", path=str(out / "result.json"))
    except Exception as exc:
        atomic_json(out / "result.json", {"status": "failed", "cases": cases, "error": str(exc)})
        raise
    finally:
        r.dispatch("paths", source="validation", visible=original)


def transport_parameters(configuration):
    settings = {
        "camera_path": configuration.get("camera_path", knob("OBS_RECORDING_TRANSPORT_CAMERA", "")),
        "cycles": configuration.get("cycles", knob("OBS_RECORDING_TRANSPORT_CYCLES", 2)),
        "advance_seconds": configuration.get("advance_seconds", knob("OBS_RECORDING_TRANSPORT_ADVANCE_S", 1.0)),
        "rate": configuration.get("rate", knob("OBS_RECORDING_TRANSPORT_RATE", 1.0)),
        "progress_seconds": configuration.get("progress_seconds", knob("OBS_RECORDING_TEST_PROGRESS_S", 10.0)),
        "stall_seconds": configuration.get("stall_seconds", knob("OBS_RECORDING_TRANSPORT_STALL_S", 120.0)),
    }
    if not isinstance(settings["camera_path"], str) or not settings["camera_path"]:
        raise ValueError("post-capture transport validation requires an explicit mounted camera_path")
    if isinstance(settings["cycles"], bool) or int(settings["cycles"]) != settings["cycles"] or settings["cycles"] < 1:
        raise ValueError("transport validation cycles must be a positive integer")
    settings["cycles"] = int(settings["cycles"])
    for key in ("advance_seconds", "rate", "progress_seconds", "stall_seconds"):
        settings[key] = float(settings[key])
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"transport validation {key} must be finite and positive")
    return settings


def transport_checkpoint(r):
    packet = r.encounter.packet
    writer = r.recorder.writer
    return {
        "utc": utc(),
        "operator_playing": bool(r.playing),
        "transport": r.transport.state(),
        "native_timeline": r.timeline.state(),
        "physical_et": float(r.snapshot["et"]),
        "physical_branch": r.snapshot["branch"],
        "inspector_et": float(packet["et"]),
        "inspector_branch": packet["branch"],
        "inspector_environment_branch": packet["environment_branch"],
        "inspector_step_id": packet["step_id"],
        "inspector_status": packet["status"],
        "physics_pending": r.physics.future is not None,
        "inspector_busy": bool(r.encounter.busy),
        "recorder_busy": bool(r.recorder.busy),
        "capture_hold": r.capture_hold is not None,
        "writer_identity": id(writer) if writer is not None else None,
        "writer_received": getattr(writer, "received", None),
        "render_product": r.recorder.product,
        "viewport_camera": str(r.view.camera_path),
    }


async def post_capture_transport_checks(configuration):
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    settings = transport_parameters(configuration)
    source = "validation_recording_transport"
    if (
        r.playing
        or r.transport.playing
        or r.timeline.state()["playing"]
        or r.physics.future
        or r.encounter.busy
        or r.capture_hold
        or r.recorder.busy
        or r.recording.active
        or r.transition
        or r.tour
        or r.flyover
    ):
        raise RuntimeError("post-capture transport validation requires paused and settled world, inspector, camera and recorder")
    if not r.encounter.packet or r.encounter.packet["status"] != "running" or settings["camera_path"] not in r.encounter.receipt["cameras"]:
        raise RuntimeError("transport validation requires an active running encounter and its published mounted camera")
    out = r.root / "outputs/validation/native_recording" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    initial = transport_checkpoint(r)
    original_rate = r.transport.rate
    rows = []
    captures = []
    persistent = None
    error = None
    activity_start = r.activity.path.stat().st_size
    started = time.perf_counter()

    def checkpoint(phase, cycle):
        value = transport_checkpoint(r)
        value.update(phase=phase, cycle=cycle, elapsed_s=time.perf_counter() - started)
        rows.append(value)
        atomic_json(out / "progress.json", {"mode": "post_capture_transport", "settings": settings, "checkpoints": rows, "captures": captures})
        r.activity.emit(
            "validation.recording.transport.progress",
            phase=phase,
            cycle=cycle,
            physical_et=value["physical_et"],
            inspector_step_id=value["inspector_step_id"],
            operator_playing=value["operator_playing"],
            native_auto_update=value["native_timeline"]["auto_update"],
            path=str(out / "progress.json"),
        )
        return value

    def require_coherent():
        current = transport_checkpoint(r)
        if (
            current["physical_et"] != current["inspector_et"]
            or current["physical_et"] != current["transport"]["applied_et"]
            or current["physical_branch"] != current["inspector_environment_branch"]
        ):
            raise RuntimeError("transport validation observed incoherent accepted world, inspector or clock")
        if current["physical_branch"] != initial["physical_branch"] or current["inspector_branch"] != initial["inspector_branch"]:
            raise RuntimeError("transport validation changed a physical branch")
        if getattr(r, "runtime_error", None):
            raise RuntimeError(f"native runtime reported an error: {r.runtime_error}")
        return current

    def liveness(capture):
        result = {
            "physical_et": r.snapshot["et"],
            "inspector_step_id": r.encounter.packet["step_id"],
            "physics_pending": r.physics.future is not None,
            "inspector_busy": bool(r.encounter.busy),
            "worker_files": {},
        }
        directory = getattr(r.physics, "directory", None)
        service = getattr(r.encounter, "service", None)
        paths = ([Path(directory) / "worker.log"] if directory else []) + (
            [Path(service.directory) / "latest.json"] if service and getattr(service, "directory", None) else []
        )
        for path in paths:
            if path.is_file():
                stat = path.stat()
                result["worker_files"][str(path)] = [stat.st_size, stat.st_mtime_ns]
        if capture:
            result["renderer"] = {key: r.view.frame_info.get(key) for key in ("frame_number", "progression")}
            result["writer_received"] = getattr(r.recorder.writer, "received", None)
        return result

    async def wait_until(predicate, phase, cycle, capture=False, require_play=False):
        changed = reported = time.perf_counter()
        previous = None
        while not predicate():
            await app.next_update_async()
            current = require_coherent()
            now = time.perf_counter()
            if require_play and (not current["operator_playing"] or not current["transport"]["playing"]):
                raise RuntimeError("Play intent was lost before the requested accepted physical advance")
            if not capture and current["native_timeline"]["auto_update"]:
                raise RuntimeError("native timeline regained an independent updating clock outside recorder ownership")
            pulse = liveness(capture)
            if pulse != previous:
                previous = copy.deepcopy(pulse)
                changed = now
            if now - reported >= settings["progress_seconds"]:
                checkpoint(phase, cycle)
                reported = now
            if now - changed > settings["stall_seconds"]:
                probe = {
                    "phase": phase,
                    "cycle": cycle,
                    "stall_seconds": settings["stall_seconds"],
                    "unchanged_seconds": now - changed,
                    "liveness": pulse,
                    "state": current,
                    "policy": "report stalled validation; do not cancel a live renderer or physical worker",
                }
                atomic_json(out / "stall.json", probe)
                r.activity.emit("validation.recording.transport.failed", **probe)
                raise RuntimeError(f"no capture or solver progress within the configured stall window; probe={out / 'stall.json'}")

    def dispatch(action, **parameters):
        answer = r.dispatch(action, source=source, **parameters)
        if answer["status"] not in ("success", "accepted"):
            raise RuntimeError(answer)
        return answer

    try:
        require_coherent()
        checkpoint("initial paused", 0)
        dispatch("rate", value=settings["rate"])
        for cycle in range(1, settings["cycles"] + 1):
            before = require_coherent()
            capture = dispatch("capture", camera_path=settings["camera_path"])
            if capture["status"] != "accepted":
                raise RuntimeError("mounted capture did not return an asynchronous operation")
            terminal = ("action.completed", "action.failed", "action.cancelled")
            await wait_until(lambda: r.activity.operation(capture["operation"])["event"] in terminal, "mounted capture", cycle, capture=True)
            operation = r.activity.operation(capture["operation"])
            if operation["event"] != "action.completed":
                raise RuntimeError(operation)
            after = require_coherent()
            if after["physical_et"] != before["physical_et"] or after["inspector_step_id"] != before["inspector_step_id"]:
                raise RuntimeError("mounted capture advanced the physical scene")
            owners = (after["writer_identity"], after["render_product"])
            if None in owners or (persistent is not None and owners != persistent):
                raise RuntimeError("mounted capture rebuilt or lost its persistent writer or render product")
            persistent = owners
            manifest = Path(operation["result"]["manifest"])
            captures.append(
                {
                    "cycle": cycle,
                    "operation": operation,
                    "manifest": str(manifest),
                    "manifest_sha256": sha256(manifest),
                    "writer_identity": owners[0],
                    "render_product": owners[1],
                }
            )
            checkpoint("capture completed paused", cycle)
            if after["native_timeline"]["auto_update"] or after["operator_playing"] or after["transport"]["playing"]:
                raise RuntimeError("mounted capture did not release native clock ownership into the paused operator state")
            target = after["physical_et"] + settings["advance_seconds"]
            dispatch("play")
            checkpoint("play requested", cycle)
            await wait_until(lambda: r.snapshot["et"] >= target, "accepted physical advancement", cycle, require_play=True)
            checkpoint("advance observed", cycle)
            dispatch("pause")
            await wait_until(
                lambda: r.physics.future is None
                and not r.encounter.busy
                and not r.timeline.state()["playing"]
                and r.timeline.state()["pending_playback_echo"] is None,
                "drain accepted physical result",
                cycle,
            )
            final = checkpoint("paused and settled", cycle)
            if (
                final["operator_playing"]
                or final["transport"]["playing"]
                or final["native_timeline"]["playing"]
                or final["native_timeline"]["auto_update"]
                or final["physical_et"] < target
            ):
                raise RuntimeError("capture-to-Play cycle failed its paused settled endpoint")
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        cleanup = []
        for action, parameters in (("pause", {}), ("rate", {"value": original_rate})):
            answer = r.dispatch(action, source=source, **parameters)
            if answer["status"] != "success":
                cleanup.append(answer)
        result = {
            "schema": "observatory-native-capture-transport-v1",
            "status": "passed" if error is None and not cleanup else "failed",
            "mode": "post_capture_transport",
            "settings": settings,
            "configuration": configuration,
            "identity": r.identity(),
            "initial": initial,
            "final": transport_checkpoint(r),
            "checkpoints": rows,
            "captures": captures,
            "error": error,
            "cleanup_errors": cleanup,
            "activity": {"path": str(r.activity.path), "start_offset": activity_start, "end_offset": r.activity.path.stat().st_size, "source": source},
            "qualification": "real native mounted captures and dispatcher Play/Pause; accepted physical time advances and remains advanced; no synthetic timeline events, state reset or claimed full-mission acceptance",
        }
        atomic_json(out / "result.json", result)
        r.activity.emit(
            "validation.recording.transport.completed" if result["status"] == "passed" else "validation.recording.transport.failed",
            path=str(out / "result.json"),
            status=result["status"],
        )
        if cleanup and error is None:
            raise RuntimeError(f"transport validation cleanup failed: {cleanup}")
    return {"path": str(out / "result.json"), "sha256": sha256(out / "result.json"), "status": "passed"}


async def checks():
    configuration = globals().get("observatory_recording_validation_config", {})
    mode = configuration.get("mode", knob("OBS_RECORDING_TEST_MODE", "annotations"))
    if mode == "annotations":
        return await annotation_checks()
    if mode == "post_capture_transport":
        return await post_capture_transport_checks(configuration)
    raise ValueError(f"unknown recording validation mode: {mode}")


validation_task = Runtime.active_instance.track_task(checks(), "native_recording_validation")
