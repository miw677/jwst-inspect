"""Exercise the owned native runtime and retain camera and action evidence."""

import asyncio
import difflib
import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np
import omni.kit.app
from pxr import Gf, Usd, UsdGeom

from observatory.common import atomic_json, knob
from observatory.runtime import Runtime


class NativeInspectorChecks:
    def __init__(self, runtime, app, workspace):
        from observatory.inspectors import INSPECTORS, find_window

        self.r = runtime
        self.app = app
        self.workspace = workspace
        self.specs = INSPECTORS
        self.find_window = find_window
        self.directory = runtime.root / "outputs/validation/native_inspectors" / runtime.session / uuid.uuid4().hex
        self.rows = []
        self.restore = []
        self.lifecycle = []
        self.prerequisites = []
        self.layer_evidence = []
        self.layer_retention_errors = []
        self.stall = knob("OBS_NATIVE_INSPECTOR_STALL_S", 30.0)
        self.settle_frames = knob("OBS_NATIVE_INSPECTOR_SETTLE_FRAMES", 3)
        if self.stall <= 0 or self.settle_frames < 1:
            raise ValueError("native inspector stall and settling frames must be positive")

    @staticmethod
    def digest(value):
        from observatory.provider_runtime import serializable

        return hashlib.sha256(json.dumps(serializable(value), sort_keys=True, allow_nan=False).encode()).hexdigest()

    def baseline(self):
        r = self.r
        if r.playing or r.physics.future or r.encounter.busy or r.capture_hold or r.recorder.busy or r.recording.active or r.transition or r.tour or r.flyover:
            raise RuntimeError("native inspector checks require paused and settled physics, capture and navigation")
        if getattr(r, "runtime_error", None) or r.sub is None:
            raise RuntimeError("native inspector checks require a healthy update subscription")
        for name in ("provider_transition", "reset_task", "calendar_task", "encounter_recovery_task"):
            task = getattr(r, name, None)
            if task is not None and not task.done():
                raise RuntimeError(f"native inspector checks require settled ownership: {name}")
        if any(task is not asyncio.current_task() and not task.done() for task in getattr(r, "capture_tasks", ())):
            raise RuntimeError("native inspector checks require other asynchronous tools and captures to settle")
        self.owners = {
            name: getattr(r, name) for name in ("physics", "encounter", "stage", "sub", "timeline", "transport", "recorder", "recording", "camera_op")
        }
        self.provider = r.physics.provider
        self.service = r.encounter.service
        self.pool = r.encounter.pool
        self.physical = self.digest(r.snapshot)
        self.packet = self.digest(r.encounter.packet)
        self.camera = np.asarray(r.camera_op.Get()).copy()
        self.pose = {name: getattr(r, name).copy() for name in ("eye", "target", "rotation")}
        self.view_camera = str(r.view.camera_path)
        self.playing = r.playing
        self.rate = r.rate
        self.recorder = {name: getattr(r.recorder, name, None) for name in ("writer", "product", "pool", "attached")}
        self.layers = [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())]
        self.layer_hashes = [hashlib.sha256(value.encode()).hexdigest() for value in self.layers]
        self.layer_baseline = self.retain_layers("before inspector actions")
        for window in self.workspace.get_windows():
            if str(window.title).startswith(self.specs["physics_inspector"].title) and getattr(window, "_model_inspector", None) is not None:
                self.require_clean(window)

    def unchanged(self, check_layers=False):
        r = self.r
        if (
            any(getattr(r, name) is not owner for name, owner in self.owners.items())
            or r.physics.provider is not self.provider
            or r.encounter.service is not self.service
            or r.encounter.pool is not self.pool
        ):
            raise RuntimeError("inspector action changed a physical, camera, recorder or update owner")
        if self.digest(r.snapshot) != self.physical or self.digest(r.encounter.packet) != self.packet:
            raise RuntimeError("inspector action changed an accepted physical packet")
        if (
            not np.array_equal(np.asarray(r.camera_op.Get()), self.camera)
            or any(not np.array_equal(getattr(r, name), value) for name, value in self.pose.items())
            or str(r.view.camera_path) != self.view_camera
        ):
            raise RuntimeError("inspector action changed the camera")
        if (
            r.playing != self.playing
            or r.rate != self.rate
            or r.physics.future
            or r.encounter.busy
            or r.recorder.busy
            or r.recording.active
            or any(getattr(r.recorder, name, None) is not owner for name, owner in self.recorder.items())
        ):
            raise RuntimeError("inspector action changed transport or scientific recording")
        if check_layers and [layer.ExportToString() for layer in (r.stage.GetRootLayer(), r.stage.GetSessionLayer())] != self.layers:
            error = RuntimeError("inspector action changed a scene layer")
            try:
                self.retain_layers("strict layer guard failure")
            except Exception as retention:
                detail = f"{type(retention).__name__}: {retention}"
                self.layer_retention_errors.append(detail)
                error.add_note(f"layer evidence retention failed: {detail}")
            raise error

    def retain_layers(self, phase):
        directory = self.directory / "layers" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        rows = []
        stage = self.r.stage
        roots = {"root": stage.GetRootLayer(), "session": stage.GetSessionLayer()}
        layers = list(stage.GetLayerStack(True))
        for layer in roots.values():
            if layer not in layers:
                layers.append(layer)
        baseline = {row["identifier"]: row for row in getattr(self, "layer_baseline", {}).get("layers", [])}
        for index, layer in enumerate(layers):
            text = layer.ExportToString()
            path = directory / f"layer_{index:03d}.usda"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(text)
            temporary.replace(path)
            row = {
                "identifier": layer.identifier,
                "anonymous": layer.anonymous,
                "real_path": layer.realPath,
                "role": next((role for role, value in roots.items() if value == layer), "composed"),
                "sublayers": list(layer.subLayerPaths),
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            previous = baseline.get(layer.identifier)
            if previous and previous["sha256"] != row["sha256"]:
                difference = "".join(
                    difflib.unified_diff(
                        Path(previous["path"]).read_text().splitlines(keepends=True),
                        text.splitlines(keepends=True),
                        fromfile=previous["path"],
                        tofile=str(path),
                    )
                )
                diff = path.with_suffix(".diff")
                temporary = diff.with_suffix(".tmp")
                temporary.write_text(difference)
                temporary.replace(diff)
                row["diff"] = {"path": str(diff), "sha256": hashlib.sha256(diff.read_bytes()).hexdigest()}
            rows.append(row)
        record = {
            "phase": phase,
            "layers": rows,
            "added_identifiers": [row["identifier"] for row in rows if row["identifier"] not in baseline] if baseline else [],
            "removed_identifiers": [identifier for identifier in baseline if identifier not in {row["identifier"] for row in rows}],
            "scene_layer_policy": "exact root/session bytes; no owner-layer exception accepted",
        }
        atomic_json(directory / "layers.json", record)
        record["manifest"] = str(directory / "layers.json")
        self.layer_evidence.append(record)
        return record

    def require_clean(self, window):
        if getattr(window, "_model_inspector", None) is None:
            raise RuntimeError("Physics Inspector has no live native model")
        owner = getattr(window, "_inspector", None)
        simulation = getattr(owner, "_inspector_simulation", None)
        if simulation is None or not hasattr(simulation, "simulation_dirty") or not hasattr(simulation, "_sub_async_sim_run"):
            raise RuntimeError("Physics Inspector owner lifecycle differs from the reviewed installed API")
        if simulation.simulation_dirty.as_bool or simulation._sub_async_sim_run is not None:
            raise RuntimeError("Physics Inspector has uncommitted or running authoring work; preserve it")
        return owner

    async def wait(self, predicate, phase):
        started = time.monotonic()
        while not predicate():
            if time.monotonic() - started >= self.stall:
                raise RuntimeError(f"{phase} did not settle within {self.stall}s")
            await self.app.next_update_async()
            self.unchanged()

    async def settle(self):
        for _ in range(self.settle_frames):
            await self.app.next_update_async()
            self.unchanged()
        self.unchanged(check_layers=True)

    async def action(self, name, **params):
        accepted = self.r.dispatch(name, source="validation.inspectors", **params)
        if accepted.get("status") not in ("accepted", "success"):
            raise RuntimeError(f"inspector dispatcher rejected action: {accepted}")
        operation = accepted["operation"]
        row = {"action": name, "params": params, "accepted": accepted}
        self.rows.append(row)
        try:
            await self.wait(
                lambda: self.r.activity.operation(operation)["event"] in ("action.completed", "action.failed", "action.cancelled"),
                f"{name} operation {operation}",
            )
        finally:
            row["completion"] = self.r.activity.operation(operation)
            atomic_json(self.directory / "progress.json", {"session": self.r.session, "checks": self.rows, "lifecycle": self.lifecycle})
        completed = self.r.activity.operation(operation)
        if completed["event"] != "action.completed" or completed.get("status") != "success":
            raise RuntimeError(f"inspector operation did not complete successfully: {completed}")
        await self.settle()
        return completed["result"]

    async def close_physics(self, window, phase):
        owner = self.require_clean(window)
        model = window._model_inspector
        window.visible = False
        await self.wait(lambda: window._model_inspector is None and window not in owner._inspector_windows, phase)
        await self.wait(lambda: not self.r.transport_status()["inspection_prerequisites"]["physics_authoring"]["blocked"], phase + " authoring owner release")
        await self.settle()
        row = {
            "phase": phase,
            "window": str(window.title),
            "window_id": id(window),
            "model_id_before": id(model),
            "model_cleared": window._model_inspector is None,
            "removed_from_owner": window not in owner._inspector_windows,
            "close_trigger": "visible=False",
            "vendor_cleanup": "installed close callback stops clean authoring simulation and resets its authoring-start state; no direct reset API invoked",
        }
        self.lifecycle.append(row)
        self.observe_prerequisites(False, phase)
        return row

    def observe_prerequisites(self, blocked, phase):
        from observatory.director import Control, control_status, director_context

        transport = self.r.transport_status()["inspection_prerequisites"]
        context = director_context(self.r)
        controls = {
            action: control_status(Control(action, action, {"tool": "state"} if action == "inspect" else {}), context)
            for action in ("play", "capture", "orbit", "inspect", "pause")
        }
        row = {"phase": phase, "expected_blocked": blocked, "transport": transport, "director": controls, "physical_actions_invoked": False}
        self.prerequisites.append(row)
        atomic_json(self.directory / "prerequisites.json", self.prerequisites)
        authoring = transport["physics_authoring"]
        if authoring != context["inspection_prerequisites"]["physics_authoring"]:
            raise RuntimeError("Director and transport disagree about Physics Inspector authoring")
        if bool(authoring["blocked"]) != blocked or not blocked and authoring["phase"] != "inactive":
            raise RuntimeError(f"Physics Inspector prerequisite did not reach expected state: {row}")
        for action in ("play", "capture"):
            if controls[action]["enabled"] == blocked or blocked and controls[action]["reason"] != authoring["reason"]:
                raise RuntimeError(f"{action} prerequisite disagrees with Physics Inspector lifecycle: {row}")
        if any(not controls[action]["enabled"] for action in ("orbit", "inspect", "pause")):
            raise RuntimeError(f"Physics Inspector restricted required navigation or read-only/stop controls: {row}")
        self.unchanged(check_layers=True)
        return row

    async def restore_visibility(self):
        errors = []
        for tool, visible in reversed(self.restore):
            try:
                window = self.r.tool_windows.get("script") if tool == "script" else self.find_window(self.workspace, self.specs[tool])
                if window is None:
                    continue
                if tool == "physics_inspector":
                    if getattr(window, "_model_inspector", None) is None:
                        continue
                    if not visible and window.visible:
                        await self.close_physics(window, "restore initially hidden Physics Inspector")
                    elif visible:
                        window.visible = True
                else:
                    window.visible = visible
                await self.settle()
            except Exception as exc:
                errors.append({"tool": tool, "error": f"{type(exc).__name__}: {exc}"})
        return errors

    async def drain_actions(self):
        errors = []
        for row in self.rows:
            operation = row["accepted"]["operation"]
            started = time.monotonic()
            try:
                while self.r.activity.operation(operation)["event"] not in ("action.completed", "action.failed", "action.cancelled"):
                    if time.monotonic() - started >= self.stall:
                        raise RuntimeError(f"accepted operation {operation} remains pending; visibility restoration deferred")
                    await self.app.next_update_async()
                row["completion"] = self.r.activity.operation(operation)
            except Exception as exc:
                errors.append({"operation": operation, "error": f"{type(exc).__name__}: {exc}"})
        return errors

    async def run(self):
        self.directory.mkdir(parents=True)
        report = {
            "schema": "observatory-native-inspector-checks-v1",
            "status": "running",
            "session": self.r.session,
            "pid": self.r.identity()["pid"],
            "checks": self.rows,
            "lifecycle": self.lifecycle,
            "prerequisites": self.prerequisites,
            "layer_evidence": self.layer_evidence,
            "layer_retention_errors": self.layer_retention_errors,
            "interaction": "ordinary runtime dispatcher and native window visibility property; no pointer or OS-window injection",
            "scope": "inspection-tool integration; no PhysX or scientific recording start, telescope mission, physical calibration or native-click claim",
            "live_inspectors_refresh": getattr(self.r, "live_inspectors_refresh", None),
        }
        error = None
        try:
            self.baseline()
            report.update(physical_sha256_before=self.physical, encounter_sha256_before=self.packet, stage_layer_sha256_before=self.layer_hashes)
            source = globals().get("observatory_validation_source")
            if source:
                raw = source["text"].encode("utf-8")
                if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                    raise RuntimeError("executed validation source hash differs from payload")
                retained = self.directory / "native_checks.py"
                retained.write_bytes(raw)
                report["executed_source"] = {"path": str(retained), "original_path": source["path"], "sha256": source["sha256"]}
            else:
                report["executed_source"] = {"available": False, "reason": "runner did not provide an executed source record"}
            spec = self.specs["physics_inspector"]
            previous = self.find_window(self.workspace, spec)
            initially_visible = bool(previous.visible) if previous is not None else False
            self.restore.append(("physics_inspector", initially_visible))
            first = await self.action("inspect", tool="physics_inspector")
            window = self.find_window(self.workspace, spec)
            if window is None or not window.visible:
                raise RuntimeError("completed Physics Inspector action has no visible live window")
            self.require_clean(window)
            first_model = window._model_inspector
            self.observe_prerequisites(True, "first live Physics Inspector")
            await self.close_physics(window, "close and await installed owner cleanup")
            second = await self.action("inspect", tool="physics_inspector")
            reopened = self.find_window(self.workspace, spec)
            if reopened is None or not reopened.visible:
                raise RuntimeError("reopen action has no visible live Physics Inspector")
            self.require_clean(reopened)
            self.observe_prerequisites(True, "reopened live Physics Inspector")
            if reopened is window or reopened._model_inspector is first_model or second.get("reused_window"):
                raise RuntimeError("Physics Inspector reopen reused the closed window or native model")
            report["physics_reopen"] = {
                "first": first,
                "second": second,
                "old_window_dead": window._model_inspector is None,
                "new_window": reopened is not window,
                "new_model": reopened._model_inspector is not first_model,
            }
            for tool in ("semantics", "physics", "recorder"):
                spec = self.specs[tool]
                previous = self.find_window(self.workspace, spec)
                visible = bool(previous.visible) if previous is not None else False
                self.restore.append((tool, visible))
                result = await self.action("inspect", tool=tool)
                window = self.find_window(self.workspace, spec)
                if window is None or not window.visible:
                    raise RuntimeError(f"{tool} action completed without a visible native window")
                self.rows[-1]["visible"] = bool(window.visible)
                self.rows[-1]["applicability"] = result
            previous = self.r.tool_windows.get("script")
            visible = bool(previous.visible) if previous is not None else False
            self.restore.append(("script", visible))
            result = await self.action("script_editor")
            window = self.r.tool_windows.get("script")
            if window is None or not window.visible:
                raise RuntimeError("Script Editor action completed without a visible window")
            editor = window._script_editor_widget.current_editor
            text = editor.text
            diagnostic = Path(result["diagnostic_script"]).read_text()
            if not text or text.rstrip("\n") != diagnostic.rstrip("\n"):
                raise RuntimeError("Script Editor text differs from its diagnostic document")
            retained = self.directory / "diagnostic_script.py"
            retained.write_text(text)
            self.rows[-1]["document"] = {
                "path": str(retained),
                "sha256": hashlib.sha256(retained.read_bytes()).hexdigest(),
                "visible": True,
                "text_matches_diagnostic": True,
                "executed": False,
            }
            self.unchanged(check_layers=True)
        except BaseException as exc:
            error = exc
            report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        drainage = await self.drain_actions()
        report["action_drain_errors"] = drainage
        restoration = (
            await self.restore_visibility() if not drainage else [{"error": "visibility restoration deferred while an accepted tool action remains unresolved"}]
        )
        report["visibility_restoration_errors"] = restoration
        try:
            self.retain_layers("after visibility restoration")
        except Exception as cleanup:
            report["layer_retention_error"] = f"{type(cleanup).__name__}: {cleanup}"
            if error is None:
                error = cleanup
        if error is None and restoration:
            error = RuntimeError(f"inspector visibility restoration failed: {restoration}")
            report["error"] = {"type": type(error).__name__, "message": str(error)}
        report["status"] = "cancelled" if isinstance(error, asyncio.CancelledError) else ("failed" if error else "passed")
        if error is None:
            report.update(
                physical_state_unchanged=True,
                physical_owners_unchanged=True,
                camera_unchanged=True,
                recorder_unchanged=True,
                update_subscription_unchanged=True,
                playback_unchanged=True,
                stage_layers_unchanged=True,
            )
        try:
            atomic_json(self.directory / "result.json", report)
            self.r.activity.emit(
                "validation.inspectors.failed" if error else "validation.inspectors.completed",
                path=str(self.directory / "result.json"),
                status=report["status"],
            )
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"inspector validation reporting: {type(cleanup).__name__}: {cleanup}")
        if error:
            raise error
        return report


async def inspector_checks():
    import omni.ui

    return await NativeInspectorChecks(Runtime.active_instance, omni.kit.app.get_app(), omni.ui.Workspace).run()


def check_scope():
    scope = knob("OBS_NATIVE_CHECK_SCOPE", "navigation")
    if scope not in ("navigation", "inspector_navigation", "inspectors"):
        raise ValueError(f"unsupported native check scope: {scope}")
    return scope


def telescope_frustum(runtime, target):
    root = runtime.stage.GetPrimAtPath("/World/Inspector" if target == "VERITAS" else f"/World/Bodies/{target}/MetersToStage/GeometryAlignment")
    cache = UsdGeom.XformCache()
    camera_inverse = cache.GetLocalToWorldTransform(runtime.camera.GetPrim()).GetInverse()
    projection = np.asarray(runtime.camera.GetCamera().frustum.ComputeProjectionMatrix())
    minimum = np.full(3, np.inf)
    maximum = -minimum
    count = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        geometry = UsdGeom.Imageable(prim)
        if geometry.ComputeVisibility() == UsdGeom.Tokens.invisible or geometry.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        if not len(points):
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * camera_inverse)
        camera = points @ matrix[:3, :3] + matrix[3, :3]
        clip = np.column_stack((camera, np.ones(len(camera)))) @ projection
        if np.any(clip[:, 3] <= 0):
            raise ValueError(f"{target} source geometry extends behind the fitted camera")
        normalized = clip[:, :3] / clip[:, 3, None]
        minimum = np.minimum(minimum, normalized.min(axis=0))
        maximum = np.maximum(maximum, normalized.max(axis=0))
        count += len(points)
    if not count:
        raise ValueError(f"{target} has no visible reconstructed mesh points")
    tolerance = knob("OBS_CAMERA_CHECK_NDC_TOL", 1e-5)
    if np.any(minimum[:2] < -1 - tolerance) or np.any(maximum[:2] > 1 + tolerance):
        raise ValueError(f"{target} fitted view crops source geometry: {minimum}, {maximum}")
    return {
        "mesh_points": count,
        "ndc_minimum": minimum.tolist(),
        "ndc_maximum": maximum.tolist(),
        "method": "every visible composed mesh point projected through the actual USD camera and stage transforms",
    }


async def checks():
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    if r.playing or r.physics.future or r.encounter.busy or r.transition or r.capture_hold or r.recorder.busy or r.recording.active:
        raise RuntimeError("navigation checks require paused, settled physics, camera and capture")
    directory = r.root / "outputs/validation/native_controls" / r.session / uuid.uuid4().hex
    directory.mkdir(parents=True)
    executed = globals().get("observatory_validation_source")
    if executed is None or hashlib.sha256(executed["text"].encode("utf-8")).hexdigest() != executed["sha256"]:
        raise RuntimeError("navigation checks require exact executed-source provenance")
    retained = directory / "native_checks.py"
    retained.write_bytes(executed["text"].encode("utf-8"))
    source = {"path": str(retained), "sha256": executed["sha256"], "original_path": executed["path"]}
    rows = []
    physical = r.snapshot["states"].copy()
    snapshot = r.snapshot
    inspector_packet = r.encounter.packet
    inspector_only = check_scope() == "inspector_navigation"
    if inspector_only and inspector_packet is None:
        raise RuntimeError("inspector navigation requires an initialized physical encounter")
    targets = ["VERITAS"] if inspector_only else r.targets()

    def physical_unchanged():
        if r.snapshot is not snapshot or r.encounter.packet is not inspector_packet or not np.array_equal(physical, r.snapshot["states"]):
            raise ValueError("camera checks changed a physical snapshot or inspector packet")

    async def settled():
        started = time.perf_counter()
        while r.transition:
            if r.sub is None:
                raise RuntimeError("runtime update subscription halted")
            if time.perf_counter() - started > knob("OBS_CAMERA_CHECK_STALL_S", 15.0):
                raise RuntimeError("camera transition failed to complete")
            await app.next_update_async()

    try:
        for target in targets:
            if target != "VERITAS" and not r.snapshot["active"][r.ref.indices[target]]:
                continue
            result = r.dispatch("focus", source="validation", target=target)
            if result["status"] not in ("success", "accepted"):
                raise RuntimeError(result)
            await settled()
            await app.next_update_async()
            operation = r.activity.operation(result["operation"])
            if operation["event"] != "action.completed" or operation.get("status") != "success":
                raise RuntimeError(f"focus operation did not complete: {operation}")
            measured = r.state()["camera_distance_m"]
            tolerance = max(knob("OBS_CAMERA_CHECK_ABSOLUTE_M", 0.01), measured * knob("OBS_CAMERA_CHECK_RELATIVE", 1e-9))
            row = {
                "target": target,
                "operation": result["operation"],
                "completion_event": operation["event"],
                "actual_distance_m": measured,
                "render_fps": r.view.fps,
            }
            if target in r.ref.crafts:
                row["frustum"] = telescope_frustum(r, target)
                from observatory.telescope_views import PRESETS

                for preset in PRESETS:
                    selected = r.dispatch("preset", source="validation", preset=preset)
                    if selected["status"] != "accepted":
                        raise RuntimeError(selected)
                    await settled()
                    await app.next_update_async()
                    completed = r.activity.operation(selected["operation"])
                    if completed["event"] != "action.completed":
                        raise RuntimeError(completed)
                    row.setdefault("inspection_views", []).append(
                        {"preset": preset, "operation": selected["operation"], "frustum": telescope_frustum(r, target)}
                    )
            elif target == "VERITAS":
                expected = max(np.linalg.norm(np.asarray(inspector_packet["body_bounds_m"]), axis=1)) * knob("OBS_BODY_CAMERA_RADII", 3.5)
                error = abs(measured - expected)
                if error > tolerance:
                    raise ValueError(f"focus {target}: error={error} tolerance={tolerance}")
                row.update(expected_distance_m=expected, absolute_error_m=error, frustum=telescope_frustum(r, target))
                for preset in ("inspector_overview", "inspector_chase", "inspector_camera"):
                    selected = r.dispatch("preset", source="validation", preset=preset)
                    if selected["status"] != "accepted":
                        raise RuntimeError(selected)
                    await settled()
                    await app.next_update_async()
                    physical_unchanged()
                    completed = r.activity.operation(selected["operation"])
                    if completed["event"] != "action.completed":
                        raise RuntimeError(completed)
                    view = {
                        "preset": preset,
                        "operation": selected["operation"],
                        "camera_path": str(r.view.camera_path),
                        "qualification": "geometric camera navigation only; mounted acquisition and target coverage are separate checks",
                    }
                    if preset == "inspector_overview":
                        view["inspector_frustum"] = telescope_frustum(r, target)
                        view["target_frustum"] = telescope_frustum(r, r.encounter.target)
                    row.setdefault("inspection_views", []).append(view)
                restored = r.dispatch("preset", source="validation", preset="body")
                if restored["status"] != "accepted":
                    raise RuntimeError(restored)
                await settled()
                await app.next_update_async()
                physical_unchanged()
            else:
                expected = max(r.ref.radii[r.ref.indices[target]]) * knob("OBS_BODY_CAMERA_RADII", 3.5)
                error = abs(measured - expected)
                if error > tolerance:
                    raise ValueError(f"focus {target}: error={error} tolerance={tolerance}")
                row.update(expected_distance_m=expected, absolute_error_m=error)
            rows.append(row)
            for frame in r.config["frames"]:
                pose = (r.eye.copy(), r.target.copy(), r.rotation.copy())
                changed = r.dispatch("frame", source="validation", frame=frame)
                if changed["status"] != "success":
                    raise RuntimeError(changed)
                for actual, wanted in zip((r.eye, r.target, r.rotation), pose, strict=False):
                    np.testing.assert_array_equal(actual, wanted)
                turn = knob("OBS_CAMERA_CHECK_TURN_DEGREES", 5.0)
                pan = knob("OBS_CAMERA_CHECK_PAN_FRACTION", 0.02)
                actions = [
                    ("zoom", {"factor": 2.0}),
                    ("zoom", {"factor": 0.5}),
                    ("orbit", {"yaw_degrees": turn, "pitch_degrees": 0.0}),
                    ("orbit", {"yaw_degrees": -turn, "pitch_degrees": 0.0}),
                    ("pan", {"horizontal": pan, "vertical": 0.0}),
                    ("pan", {"horizontal": -pan, "vertical": 0.0}),
                    ("follow", {"enabled": False}),
                    ("follow", {"enabled": True}),
                ]
                for action, params in actions:
                    outcome = r.dispatch(action, source="validation", **params)
                    if outcome["status"] != "success":
                        raise RuntimeError(outcome)
                    await app.next_update_async()
                    physical_unchanged()
                np.testing.assert_allclose(r.eye, pose[0], rtol=0, atol=tolerance)
                np.testing.assert_allclose(r.target, pose[1], rtol=0, atol=tolerance)
                np.testing.assert_allclose(r.rotation, pose[2], rtol=0, atol=knob("OBS_CAMERA_CHECK_ROTATION_TOL", 1e-9))
                rows[-1].setdefault("navigation_frames", []).append(frame)
            atomic_json(directory / "progress.json", {"session": r.session, "checks": rows})
        r.dispatch("focus", source="validation", target="Earth")
        await settled()
        rotation = r.rotation.copy()
        distance = np.linalg.norm(r.eye - r.target)
        for fraction in np.linspace(knob("OBS_CAMERA_TEST_SHIFT_MIN", 0.01), knob("OBS_CAMERA_TEST_SHIFT_MAX", 0.05), knob("OBS_CAMERA_TEST_SHIFTS", 5)):
            base = np.asarray(r.camera_op.Get()).copy()
            origin = r.origin.copy()
            m = base.copy()
            m[3, :3] = base[3, :3] + rotation[:, 0] * distance * fraction / r.units
            r.camera_op.Set(Gf.Matrix4d(*m.ravel().tolist()))
            await app.next_update_async()
            await app.next_update_async()
            expected = origin + r.frame_r @ (m[3, :3] * r.units)
            error = np.linalg.norm(r.eye - expected)
            if error > knob("OBS_CAMERA_CHECK_ABSOLUTE_M", 0.01):
                raise ValueError(f"native absolute pose accumulated unexpectedly: {error}")
            if r.camera_owned:
                raise ValueError("manual input failed to take camera ownership")
        physical_unchanged()
        positive_only = globals().get("observatory_validation_positive_only", False)
        if not positive_only:
            previous = r.focus
            rejected = r.dispatch("focus", source="validation", target="Sun", preset="invalid-preset-for-validation")
            if rejected["status"] != "error" or r.focus != previous:
                raise ValueError("invalid focus preset changed the selected body")
        r.dispatch("focus", source="validation", target="Saturn")
        await settled()
        report = {
            "session": r.session,
            "status": "passed",
            "scope": check_scope(),
            "source": source,
            "focus_checks": rows,
            "manual_pose_accumulation": "passed",
            "physical_state_unchanged": True,
            "inspector_packet_preserved": True,
            "expected_failure_cases": "not requested" if positive_only else "passed",
            "limits": "native scroll was separately exercised; surface clearance, origin rebasing after long manual travel, complete tour and radiometry remain separate acceptance gates",
        }
        atomic_json(directory / "result.json", report)
        r.activity.emit("validation.camera.completed", path=str(directory / "result.json"))
    except Exception as exc:
        atomic_json(
            directory / "result.json", {"session": r.session, "status": "failed", "scope": check_scope(), "source": source, "checks": rows, "error": str(exc)}
        )
        raise


scope = check_scope()
validation_task = Runtime.active_instance.track_task(
    inspector_checks() if scope == "inspectors" else checks(), "native_inspector_validation" if scope == "inspectors" else "native_camera_validation"
)
if scope == "inspectors":
    Runtime.active_instance.native_inspector_validation_task = validation_task
