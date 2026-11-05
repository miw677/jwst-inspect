"""Exercise native flyover buttons, interruption, terrain residency and physical-state isolation."""

import asyncio
import json
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import CancelledError as WorkerCancelledError
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
from omni.kit.viewport.utility import capture_viewport_to_file
from pxr import Gf

from observatory.common import atomic_json, knob, sha256, utc
from observatory.native_ui_validation import NativeDirector
from observatory.runtime import Runtime


def route_reporting_parameters(configuration):
    settings = {
        "cancel_after_completed": configuration.get("cancel_after_completed", knob("OBS_ROUTE_REPORTING_CANCEL_AFTER_COMPLETED", 1)),
        "progress_seconds": configuration.get("progress_seconds", knob("OBS_ROUTE_REPORTING_PROGRESS_S", 5.0)),
        "stall_seconds": configuration.get("stall_seconds", knob("OBS_ROUTE_REPORTING_STALL_S", 120.0)),
    }
    value = settings["cancel_after_completed"]
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError("route reporting cancellation requires a positive completed-work count")
    settings["cancel_after_completed"] = int(value)
    for name in ("progress_seconds", "stall_seconds"):
        settings[name] = float(settings[name])
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"route reporting {name} must be finite and positive")
    for name in ("request", "source"):
        record = configuration.get(name, {})
        if not isinstance(record, dict) or not record.get("path") or not record.get("sha256"):
            raise ValueError(f"route reporting requires a retained {name} path and sha256")
        path = Path(record["path"]).resolve()
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"route reporting {name} source changed")
        settings[name] = {"path": str(path), "sha256": record["sha256"]}
    return settings


async def route_reporting_checks(configuration, runtime=None, next_update=None):
    from observatory.flyover import SurfaceRoute, prepare_route, retain_preparation

    r = Runtime.active_instance if runtime is None else runtime
    next_update = omni.kit.app.get_app().next_update_async if next_update is None else next_update
    settings = route_reporting_parameters(configuration)
    request = json.loads(Path(settings["request"]["path"]).read_text())
    parameters = request["route"]
    selection = request.get("selection", {})
    if selection.get("manifest") and sha256(selection["manifest"]) != selection.get("manifest_sha256"):
        raise ValueError("retained route selection manifest changed")
    if getattr(r, "runtime_error", None) or r.sub is None or not r.terrain.ready or r.terrain.closed:
        raise RuntimeError("route reporting requires healthy initialized native terrain")
    if r.transition or r.flyover or r.tour or r.capture_hold or r.recorder.busy or r.recording.active:
        raise RuntimeError("route reporting requires settled navigation and scientific capture")
    if any(not future.done() for future in getattr(r.terrain, "route_preparation_futures", ())):
        raise RuntimeError("route reporting requires previous route preparation workers to settle")
    if parameters["body"] != "Earth":
        raise ValueError("route reporting requires the retained Earth route request")
    route = SurfaceRoute(
        r.terrain.factory,
        parameters["body"],
        parameters["longitude_deg"],
        parameters["latitude_deg"],
        parameters["heading_deg"],
        parameters["span_deg"],
        parameters["altitude_above_source_m"],
    )
    if route.parameters != parameters:
        raise ValueError("route reporting cannot alter the retained route or its look-ahead setting")
    resolution = list(map(int, r.view.resolution))
    horizontal = float(r.camera.GetHorizontalApertureAttr().Get())
    vertical = float(r.camera.GetVerticalApertureAttr().Get())
    focal = float(r.camera.GetFocalLengthAttr().Get())
    if len(resolution) != 2 or min(resolution) <= 0 or not np.isfinite([horizontal, vertical, focal]).all() or min(horizontal, vertical, focal) <= 0:
        raise ValueError("route reporting requires the native positive resolution and camera projection")
    out = r.root / "outputs/validation/native_flyover" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    (out / "native_flyover_checks.py").write_bytes(Path(settings["source"]["path"]).read_bytes())
    (out / "request.json").write_bytes(Path(settings["request"]["path"]).read_bytes())
    progress_path = out / "preparation.json"
    cancel = threading.Event()
    started = time.perf_counter()
    last_change = started
    last_report = started
    previous = None
    observations = []
    cancelled_at = None
    worker = None
    status = "failed"
    error = None
    owners = {
        "physics": r.physics,
        "provider": r.physics.provider,
        "encounter": r.encounter,
        "inspector": r.encounter.service,
        "terrain": r.terrain,
        "pool": r.terrain.pool,
        "factory": r.terrain.factory,
        "recorder": r.recorder,
        "timeline": r.timeline,
        "transport": r.transport,
        "camera": r.camera,
        "subscription": r.sub,
    }
    initial = {
        "et": float(r.snapshot["et"]),
        "world_branch": r.snapshot["branch"],
        "inspector_branch": r.encounter.packet["branch"] if r.encounter.packet else None,
        "playing": bool(r.playing),
        "rate": float(r.rate),
        "focus": r.focus,
        "preset": r.preset,
        "camera_eye_m": r.eye.tolist(),
        "camera_rotation": r.rotation.tolist(),
    }
    sources = {
        name: {"path": str(Path(sys.modules["observatory." + name].__file__)), "sha256": sha256(sys.modules["observatory." + name].__file__)}
        for name in ("surface_route", "flyover", "terrain_planner", "terrain_tiles")
    }
    inputs = {
        "schema": "observatory-native-route-reporting-v1",
        "created_utc": utc(),
        "settings": settings,
        "request": request,
        "runtime": r.identity(),
        "sources": sources,
        "source_refresh": getattr(r, "live_route_reporting_refresh", None),
        "initial": initial,
        "projection": {
            "resolution": resolution,
            "horizontal_aperture": horizontal,
            "vertical_aperture": vertical,
            "focal_length": focal,
            "qualification": "current native projection; the retained cancelled request did not store its original projection",
        },
        "terrain": {
            "key": r.terrain.factory.key,
            "directory": str(r.terrain.factory.directory),
            "screen_error_px": knob("OBS_TERRAIN_SCREEN_ERROR_PX", 2.0),
            "footprint_fraction": knob("OBS_FLYOVER_PREFETCH_FOOTPRINT_FRACTION", 0.25),
        },
        "qualification": "real native terrain preparation and cooperative cancellation only; no camera, physical transport, viewport, window or scene actions; accepted physical epochs may advance under the existing owner",
    }
    atomic_json(out / "inputs.json", inputs)
    r.native_flyover_validation = {
        "mode": "route_reporting_only",
        "status": "running",
        "directory": str(out),
        "progress": str(out / "progress.json"),
        "result": str(out / "result.json"),
    }

    def observe():
        preparation = json.loads(progress_path.read_text()) if progress_path.exists() else None
        return {
            "utc": utc(),
            "elapsed_s": time.perf_counter() - started,
            "preparation": preparation,
            "worker_running": bool(worker and worker.running()),
            "worker_done": bool(worker and worker.done()),
            "cancel_requested": cancel.is_set(),
            "physical_et": float(r.snapshot["et"]),
        }

    def report(row):
        observations.append(row)
        atomic_json(out / "progress.json", {"status": "running", "observations": observations, "cancel_requested_after_progress": cancelled_at})
        r.activity.emit("validation.flyover.route_reporting.progress", path=str(out / "progress.json"), **row)

    try:
        r.activity.emit("validation.flyover.route_reporting.started", path=str(out / "inputs.json"), request=settings["request"], resolution=resolution)
        worker = retain_preparation(
            r.terrain,
            r.terrain.pool.submit(
                prepare_route, route, resolution[0] * focal / horizontal, (horizontal / (2 * focal), vertical / (2 * focal)), progress_path, cancel
            ),
        )
        while not worker.done():
            await next_update()
            now = time.perf_counter()
            row = observe()
            preparation = row["preparation"]
            signature = (json.dumps(preparation, sort_keys=True), row["worker_running"], row["worker_done"])
            if signature != previous:
                previous = signature
                last_change = now
            if (
                cancelled_at is None
                and preparation
                and preparation.get("phase") in ("selecting terrain", "preparing terrain")
                and preparation.get("completed", 0) >= settings["cancel_after_completed"]
            ):
                cancelled_at = row
                cancel.set()
                atomic_json(
                    out / "cancellation.json",
                    {"requested_utc": utc(), "observed_progress": row, "reason": "explicit reporting regression after actual completed terrain work"},
                )
                r.activity.emit(
                    "validation.flyover.route_reporting.cancellation_requested",
                    path=str(out / "cancellation.json"),
                    completed=preparation["completed"],
                    phase=preparation["phase"],
                )
            if now - last_report >= settings["progress_seconds"]:
                last_report = now
                report(row)
            if now - last_change > settings["stall_seconds"]:
                cancel.set()
                atomic_json(
                    out / "stall.json",
                    {
                        "unchanged_seconds": now - last_change,
                        "stall_seconds": settings["stall_seconds"],
                        "last_observation": row,
                        "policy": "cooperative cancellation requested; retain the terrain future, do not kill or replace its worker",
                    },
                )
                raise RuntimeError(f"route preparation stopped reporting progress; liveness retained at {out / 'stall.json'}")
            if getattr(r, "runtime_error", None):
                raise RuntimeError(f"native runtime error during route reporting: {r.runtime_error}")
        try:
            worker.result()
        except WorkerCancelledError:
            terminal = json.loads(progress_path.read_text())
            if cancelled_at is None or terminal.get("phase") != "cancelled":
                raise RuntimeError("terrain cancellation did not retain the requested terminal outcome")
            status = "passed"
        else:
            status = "inconclusive: preparation finished before cooperative cancellation took effect"
        current = {
            "physics": r.physics,
            "provider": r.physics.provider,
            "encounter": r.encounter,
            "inspector": r.encounter.service,
            "terrain": r.terrain,
            "pool": r.terrain.pool,
            "factory": r.terrain.factory,
            "recorder": r.recorder,
            "timeline": r.timeline,
            "transport": r.transport,
            "camera": r.camera,
            "subscription": r.sub,
        }
        if any(current[name] is not value for name, value in owners.items()):
            raise RuntimeError("a native physical, terrain or camera owner changed during route reporting")
        if r.snapshot["branch"] != initial["world_branch"] or (r.encounter.packet["branch"] if r.encounter.packet else None) != initial["inspector_branch"]:
            raise RuntimeError("a physical branch changed during route reporting")
        if bool(r.playing) != initial["playing"] or float(r.rate) != initial["rate"] or r.focus != initial["focus"] or r.preset != initial["preset"]:
            raise RuntimeError("native playback or navigation intent changed during route reporting")
        report(observe())
    except BaseException as exc:
        cancel.set()
        status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        record = {
            "schema": "observatory-native-route-reporting-v1",
            "status": status,
            "utc": utc(),
            "inputs": {"path": str(out / "inputs.json"), "sha256": sha256(out / "inputs.json")},
            "observations": observations,
            "cancel_requested_after_progress": cancelled_at,
            "final": observe(),
            "error": error,
            "worker_retained_by_terrain": worker is not None and worker in r.terrain.route_preparation_futures,
            "window_actions": [],
            "camera_actions": [],
            "physical_actions": [],
            "console_classification": "verify actual stdout/stderr classification in the retained Kit log; this receipt does not infer it from a successful future",
            "qualification": inputs["qualification"],
        }
        atomic_json(out / "result.json", record)
        r.native_flyover_validation.update(status=status)
        r.activity.emit(
            "validation.flyover.route_reporting.completed", status=status, path=str(out / "result.json"), worker_done=record["final"]["worker_done"]
        )
    return {"status": status, "path": str(out / "result.json"), "sha256": sha256(out / "result.json")}


async def checks():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    out = r.root / "outputs/validation/native_flyover" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    if r.playing or r.physics.future or r.transition or r.tour or r.flyover:
        raise RuntimeError("flyover validation requires a settled paused scene")
    physical = r.snapshot["states"].copy()
    epoch = r.snapshot["et"]
    branch = r.physics.branch
    rows = []
    inputs = []
    navigator = NativeDirector(r)

    async def updates():
        for _ in range(knob("OBS_FLYOVER_TEST_SETTLE_UPDATES", 3)):
            await app.next_update_async()

    async def click(label):
        control = navigator.select(label, "flyover")
        result = await navigator.click(control, accepted_only=control.params.get("running", True))
        inputs.append(result)
        return result["operation"]["operation"]

    async def finish(operation):
        previous = None
        last_change = time.perf_counter()
        last_write = 0.0
        samples = []
        while True:
            await app.next_update_async()
            now = time.perf_counter()
            record = r.activity.operation(operation)
            if record["event"] in ("action.completed", "action.failed", "action.cancelled"):
                break
            if r.flyover is None:
                raise RuntimeError("flyover disappeared without a terminal action result")
            state = r.flyover.state()
            preparation = r.flyover.directory / "preparation.json"
            state["preparation"] = json.loads(preparation.read_text()) if preparation.exists() else None
            signature = (state["phase"], state["uploaded_tiles"], state["fraction"], json.dumps(state["preparation"], sort_keys=True))
            if signature != previous:
                previous = signature
                last_change = now
            if now - last_change > knob("OBS_FLYOVER_TEST_PROGRESS_STALL_S", 120.0):
                raise RuntimeError(f"flyover stopped making progress: {state}")
            if state["phase"] == "flying":
                body = r.flyover.route.body
                desired = {(body, tuple(tile)) for tile in r.flyover.prepared["desired"]}
                if not desired.issubset(r.terrain.visible):
                    raise RuntimeError("moving flyover lost prefetched visible terrain")
                fraction = state["fraction"]
                expected_eye, expected_target, expected_up = r.flyover.world_pose(fraction * fraction * (3 - 2 * fraction))
                error = float(np.linalg.norm(r.eye - expected_eye))
                if error > knob("OBS_FLYOVER_NATIVE_CAMERA_TOL_M", 1e-3):
                    raise RuntimeError(f"native camera departed from the source-backed route: error_m={error}")
                samples.append(
                    {
                        "frame_number": r.view.frame_info.get("frame_number"),
                        "wall_s": now,
                        "render_fps": float(r.view.fps),
                        "eye_m": r.eye.tolist(),
                        "camera_route_error_m": error,
                        "state": state,
                    }
                )
            if now - last_write >= knob("OBS_FLYOVER_TEST_PROGRESS_S", 5.0):
                last_write = now
                atomic_json(out / "progress.json", {"operation": operation, "state": state, "terrain": r.terrain.state(), "checks": rows, "inputs": inputs})
            if r.snapshot["et"] != epoch or r.physics.branch != branch or not np.array_equal(physical, r.snapshot["states"]):
                raise RuntimeError("camera flyover changed paused physical state")
        if record["event"] != "action.completed":
            raise RuntimeError(record)
        frames = {row["frame_number"] for row in samples}
        if len(frames) < knob("OBS_FLYOVER_TEST_MIN_RENDERED_FRAMES", 3):
            raise RuntimeError("flyover did not produce enough distinct rendered frames")
        return record, samples

    try:
        await navigator.prepare()
        first = await click("Earth flyover")
        stopped = await click("Stop flyover")
        await updates()
        if r.flyover or r.transition or r.activity.operation(first)["event"] != "action.cancelled":
            raise RuntimeError("Stop flyover did not cancel camera motion and its action")
        rows.append({"kind": "native stop button", "started": r.activity.operation(first), "stopped": r.activity.operation(stopped)})
        second = await click("Earth flyover")
        matrix = np.asarray(r.camera_op.Get()).copy()
        matrix[3, 0] += knob("OBS_FLYOVER_TEST_MANUAL_DISPLACEMENT_M", 1000.0) / r.units
        r.camera_op.Set(Gf.Matrix4d(*matrix.ravel().tolist()))
        await updates()
        if r.flyover or r.transition or r.camera_owned or r.activity.operation(second)["event"] != "action.cancelled":
            raise RuntimeError("native camera mutation did not cancel flyover ownership")
        rows.append({"kind": "native camera takeover", "operation": r.activity.operation(second)})
        for body in r.terrain.factory.models:
            operation = await click(body + " flyover")
            record, samples = await finish(operation)
            await updates()
            result_path = record["result"]["path"]
            result = json.loads(open(result_path).read())
            altitude = result["state"]["route"]["altitude_above_source_m"]
            np.testing.assert_allclose([row["clearance_m"] for row in result["samples"]], altitude, rtol=0, atol=knob("OBS_FLYOVER_CLEARANCE_TOL_M", 1e-6))
            if result["samples"][0]["route_fraction"] != 0 or result["samples"][-1]["route_fraction"] != 1:
                raise RuntimeError("flyover did not retain both route endpoints")
            filename = out / (body + ".png")
            capture = await capture_viewport_to_file(r.view, str(filename)).wait_for_result()
            written = time.perf_counter()
            while not filename.is_file() or not filename.stat().st_size:
                if time.perf_counter() - written > knob("OBS_CAPTURE_WRITE_STALL_S", 30.0):
                    raise RuntimeError(f"viewport capture writer stalled: {capture}")
                await app.next_update_async()
            if body == "Earth" and result["state"]["selection"]["mode"] != "source-derived sunlit coast":
                raise RuntimeError("default Earth flyover did not select the source-backed coast")
            sidecar = {
                "identity": r.identity(),
                "state": r.state(),
                "camera_eye_m": r.eye.tolist(),
                "camera_rotation": r.rotation.tolist(),
                "render_fps": float(r.view.fps),
                "resolution": list(r.view.resolution),
                "terrain": r.terrain.state(),
                "image_sha256": sha256(filename),
                "flyover_result": result_path,
                "flyover_sha256": sha256(result_path),
                "physical_state_unchanged": True,
                "renderer": carb.settings.get_settings().get("/rtx/rendermode"),
                "exposure": {
                    "fstop": r.camera.GetExposureFStopAttr().Get(),
                    "iso": r.camera.GetExposureIsoAttr().Get(),
                    "seconds": r.camera.GetExposureTimeAttr().Get(),
                    "linear_scale": r.camera.ComputeLinearExposureScale(),
                },
            }
            atomic_json(filename.with_suffix(".sidecar.json"), sidecar)
            rows.append(
                {
                    "kind": "completed source-backed flyover",
                    "body": body,
                    "operation": record,
                    "render_samples": samples,
                    "capture": str(filename),
                    "sidecar": str(filename.with_suffix(".sidecar.json")),
                }
            )
            atomic_json(out / "progress.json", {"checks": rows, "inputs": inputs})
        await navigator.restore()
        atomic_json(
            out / "result.json",
            {
                "status": "passed",
                "identity": r.identity(),
                "checks": rows,
                "inputs": inputs,
                "window_restored": navigator.window_state(),
                "physical_state_unchanged": True,
                "scope": "native Earth/Moon flyover and stop buttons, direct camera mutation takeover, complete prefetched routes and camera-only state isolation; dense terrain geometry, actual mouse navigation and complete tour validation remain separate",
            },
        )
        r.activity.emit("validation.flyover.completed", path=str(out / "result.json"))
    except asyncio.CancelledError:
        r.cancel_flyover("validation cancelled")
        atomic_json(out / "result.json", {"status": "cancelled", "checks": rows, "inputs": inputs})
        raise
    except Exception as exc:
        r.cancel_flyover(f"validation failed: {exc}")
        atomic_json(out / "result.json", {"status": "failed", "checks": rows, "inputs": inputs, "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        await navigator.restore()


configuration = globals().get("observatory_flyover_validation", {})
mode = configuration.get("mode", "buttons")
if mode not in ("buttons", "route_reporting_only"):
    raise ValueError("native flyover validation mode is unsupported")
previous = getattr(Runtime.active_instance, "native_flyover_validation_task", None)
if previous is not None and not previous.done():
    raise RuntimeError("native flyover validation is already active")
validation_task = Runtime.active_instance.track_task(
    route_reporting_checks(configuration) if mode == "route_reporting_only" else checks(), "native_flyover_validation"
)
Runtime.active_instance.native_flyover_validation_task = validation_task
