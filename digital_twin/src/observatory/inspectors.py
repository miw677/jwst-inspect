"""Open installed inspection facilities through their owning extensions and record applicability."""

import asyncio
import time
import uuid
from collections import Counter
from dataclasses import dataclass

from .common import atomic_json, knob, utc


@dataclass(frozen=True)
class InspectorSpec:
    extension: str
    title: str
    action: tuple | None = None
    prefix: bool = False


INSPECTORS = {
    "physics": InspectorSpec("omni.physx.ui", "Physics Debug", ("omni.physxuicommon.windowmenuitem", "WindowMenuItemAction_PhysicsDebug")),
    "physics_inspector": InspectorSpec("omni.physx.supportui", "Physics Inspector: ", ("omni.physx.supportui", "show_physics_inspector"), True),
    "semantics": InspectorSpec("semantics.schema.editor", "Semantics Schema Editor", ("semantics.schema.editor", "toggle window visibility")),
    "recorder": InspectorSpec("isaacsim.replicator.synthetic_recorder", "Synthetic Data Recorder"),
}
PLACEMENT_SETTINGS = ("/persistent/physics/placementModeEnabled", "/physics/placementModeEnabled")


PHYSICS_INSPECTOR_ENABLED = "/physics/supportUiPhysicsInspector/enabled"
AUTHORING_PHYSICAL_ACTIONS = frozenset(
    (
        "play",
        "step",
        "seek",
        "year",
        "mode",
        "reseed",
        "reset",
        "provider_handoff",
        "provider_publish",
        "provider_release",
        "encounter",
        "encounter_abort",
        "encounter_recover",
        "load_targets",
        "capture",
    )
)


def physics_authoring_status(runtime=None, services=None):
    services = services or NativeInspectionServices()
    enabled = services.settings.get_as_bool(PHYSICS_INSPECTOR_ENABLED)
    windows = [window for window in services.workspace.get_windows() if window.title.startswith(INSPECTORS["physics_inspector"].title)]
    live = [window for window in windows if getattr(window, "_model_inspector", None) is not None]
    owners = {id(window._inspector): window._inspector for window in windows if getattr(window, "_inspector", None) is not None}
    simulations = [owner._inspector_simulation for owner in owners.values() if getattr(owner, "_inspector_simulation", None) is not None]
    owners_active = bool(simulations or any(getattr(owner, "_inspector_overlays", None) is not None for owner in owners.values()))
    dirty = any(bool(getattr(getattr(simulation, "simulation_dirty", None), "as_bool", False)) for simulation in simulations)
    running = any(getattr(simulation, "_sub_async_sim_run", None) is not None for simulation in simulations)
    task = getattr(runtime, "physics_inspector_task", None)
    opening = task is not None and not task.done()
    phase = (
        "opening" if opening else "open" if enabled and live else "confirmation_or_opening" if enabled else "closing" if live or owners_active else "inactive"
    )
    blocked = phase != "inactive"
    reason = (
        "Finish and close Physics Inspector, resolve any authoring confirmation, and wait for its owner cleanup before physical playback, state changes or scientific capture."
        if blocked
        else ""
    )
    return {
        "phase": phase,
        "blocked": blocked,
        "reason": reason,
        "enabled_setting": enabled,
        "live_models": len(live),
        "visible_windows": sum(bool(window.visible) for window in live),
        "owner_active": owners_active,
        "authoring_dirty": dirty,
        "authoring_running": running,
        "opening_pending": opening,
        "scope": "installed PhysX authoring lifecycle; no orbital solver or tensor-client validity claim",
    }


def physics_inspector_open_reason(runtime, services=None):
    if not getattr(runtime, "first_frame", False):
        return "Wait for the requested startup epoch and first rendered frame before opening Physics Inspector."
    if (
        getattr(runtime, "playing", False)
        or getattr(getattr(runtime, "physics", None), "future", None)
        or getattr(getattr(runtime, "encounter", None), "busy", False)
    ):
        return "Pause and settle world and encounter propagation before opening Physics Inspector."
    if (
        getattr(runtime, "capture_hold", None)
        or getattr(getattr(runtime, "recorder", None), "busy", False)
        or getattr(getattr(runtime, "recording", None), "active", False)
    ):
        return "Finish scientific capture and stop its recording sequence before opening Physics Inspector."
    if any(getattr(runtime, name, None) for name in ("transition", "tour", "flyover")):
        return "Settle guided camera navigation before opening Physics Inspector."
    for name in ("provider_transition", "reset_task", "calendar_task", "encounter_recovery_task"):
        task = getattr(runtime, name, None)
        if task is not None and not task.done():
            return f"Wait for {name} to finish before opening Physics Inspector."
    task = getattr(runtime, "physics_inspector_task", None)
    try:
        current = asyncio.current_task()
    except RuntimeError:
        current = None
    if task is not None and not task.done() and task is not current:
        return "Wait for the current Physics Inspector opening action to finish."
    state = physics_authoring_status(None, services)
    if state["phase"] in ("closing", "confirmation_or_opening"):
        return state["reason"]
    return ""


def authoring_action_reason(action, params, status):
    guarded = (
        action in AUTHORING_PHYSICAL_ACTIONS
        or action in ("record_sequence", "tour")
        and params.get("running", True)
        or action == "inspector_geometry"
        and params.get("restore", False)
    )
    return status.get("reason", "") if guarded and status.get("blocked", False) else ""


def inspection_prerequisites(runtime, services=None):
    services = services or NativeInspectionServices()
    return {"physics_authoring": physics_authoring_status(runtime, services), "physics_inspector_open": physics_inspector_open_reason(runtime, services)}


CONSOLE_LEVELS = ("info", "warn", "error")


def enable_console_activity(level="info"):
    """Set the Console's minimum displayed level; warnings and errors stay visible at every allowed level."""
    import carb.logging
    import carb.settings
    import omni.ui

    if level not in CONSOLE_LEVELS:
        raise ValueError(f"Console minimum level must be one of {CONSOLE_LEVELS}; found {level!r}")
    value = {"info": carb.logging.LEVEL_INFO, "warn": carb.logging.LEVEL_WARN, "error": carb.logging.LEVEL_ERROR}[level]
    settings = carb.settings.get_settings()
    settings.set("/persistent/app/extensions/console/filterLevel", value)
    window = omni.ui.Workspace.get_window("Console")
    if window is not None and window._toolbar is not None:
        window._toolbar._set_log_level(value)
    return {"minimum_display_level": level, "warnings_and_errors_visible": level != "error", "history_cleared": False, "window_moved": False}


class NativeInspectionServices:
    def __init__(self):
        import carb.settings
        import omni.kit.actions.core
        import omni.kit.app
        import omni.ui

        self.app = omni.kit.app.get_app()
        self.manager = self.app.get_extension_manager()
        self.workspace = omni.ui.Workspace
        self.registry = omni.kit.actions.core.get_action_registry()
        self.settings = carb.settings.get_settings()

    async def next_update(self):
        await self.app.next_update_async()


def inspector_capabilities(services=None):
    services = services or NativeInspectionServices()
    installed = {item["name"] for item in services.manager.get_extensions()}
    placement = any(services.settings.get_as_bool(key) for key in PLACEMENT_SETTINGS)
    result = {}
    for tool, spec in INSPECTORS.items():
        reason = ""
        if spec.extension not in installed:
            reason = f"The pinned runtime does not contain {spec.extension}."
        elif tool == "physics_inspector" and placement:
            reason = "Disable the Zero-G placement authoring tool before opening Physics Inspector; orbital zero gravity is independent."
        result[tool] = {
            "available": not reason,
            "reason": reason,
            "extension": spec.extension,
            "enabled": services.manager.is_extension_enabled(spec.extension),
        }
    return result


def stage_inspection(stage):
    if stage is None:
        return {"stage_loaded": False, "prim_count": 0, "physics_prim_count": 0, "physics_schemas": {}, "semantic_prim_count": 0, "semantic_attributes": {}}
    physics = Counter()
    semantics = Counter()
    prim_count = physics_prims = semantic_prims = 0
    for prim in stage.Traverse():
        prim_count += 1
        schemas = [str(schema) for schema in prim.GetAppliedSchemas() if str(schema).startswith(("Physics", "Physx"))]
        attributes = [
            str(attribute.GetName())
            for attribute in prim.GetAttributes()
            if str(attribute.GetName()).startswith(("semantic:", "semantics:", "primvars:semantics:"))
        ]
        physics.update(schemas)
        semantics.update(attributes)
        physics_prims += bool(schemas)
        semantic_prims += bool(attributes)
    return {
        "stage_loaded": True,
        "prim_count": prim_count,
        "physics_prim_count": physics_prims,
        "physics_schemas": dict(sorted(physics.items())),
        "semantic_prim_count": semantic_prims,
        "semantic_attributes": dict(sorted(semantics.items())),
    }


def find_window(workspace, spec):
    if not spec.prefix:
        window = workspace.get_window(spec.title)
        if spec.extension == "isaacsim.replicator.synthetic_recorder" and window is not None and getattr(window, "_recorder", None) is None:
            return None
        return window
    for window in workspace.get_windows():
        if not window.title.startswith(spec.title):
            continue
        if spec.extension == "omni.physx.supportui" and getattr(window, "_model_inspector", window) is None:
            continue
        return window
    return None


async def open_inspector(runtime, tool, services=None, clock=time.monotonic):
    if tool not in INSPECTORS:
        raise ValueError(f"unknown installed inspector {tool}")
    services = services or NativeInspectionServices()
    spec = INSPECTORS[tool]
    capability = inspector_capabilities(services)[tool]
    if not capability["available"]:
        raise RuntimeError(capability["reason"])
    if tool == "physics_inspector":
        reason = physics_inspector_open_reason(runtime, services)
        if reason:
            raise RuntimeError(reason)
    runtime.activity.emit("inspector.opening", tool=tool, extension=spec.extension)
    enabled_before = services.manager.is_extension_enabled(spec.extension)
    if not enabled_before:
        enabled = services.manager.set_extension_enabled_immediate(spec.extension, True)
        if not enabled or not services.manager.is_extension_enabled(spec.extension):
            raise RuntimeError(f"{spec.extension} could not be enabled; inspect its Isaac console startup errors")
        runtime.activity.emit("inspector.extension_enabled", tool=tool, extension=spec.extension)
    started = clock()
    stall = knob("OBS_INSPECTOR_WINDOW_STALL_S", 30.0)
    settling = knob("OBS_INSPECTOR_WINDOW_SETTLE_FRAMES", 2)
    if stall <= 0 or settling < 1:
        raise ValueError("inspector window stall and settling frames must be positive")
    window = find_window(services.workspace, spec)
    if tool == "recorder" and window is not None and not window.visible:
        retiring = window
        while getattr(retiring, "_recorder", None) is not None:
            if clock() - started >= stall:
                raise RuntimeError(f"{spec.title} hidden owner did not finish window cleanup within its window-readiness stall interval of {stall}s")
            await services.next_update()
        window = find_window(services.workspace, spec)
    reused = window is not None
    if window is None:
        if spec.action:
            if not services.registry.get_action(*spec.action):
                raise RuntimeError(f"{spec.extension} is enabled but did not register action {spec.action[1]}")
            services.registry.execute_action(*spec.action)
        else:
            services.workspace.show_window(spec.title, True)
    candidate = None
    stable = 0
    visibility_requested = False
    while stable < settling:
        if clock() - started >= stall:
            raise RuntimeError(
                f"{spec.title} did not become stably visible within its window-readiness stall interval of {stall}s; inspect the owning extension console errors"
            )
        window = find_window(services.workspace, spec)
        if window is not None:
            if not visibility_requested:
                if tool != "recorder":
                    window.visible = True
                visibility_requested = True
            if window.visible:
                stable = stable + 1 if window is candidate else 0
                candidate = window
            else:
                stable = 0
                candidate = None
        else:
            stable = 0
            candidate = None
        if stable < settling:
            await services.next_update()
    observed = stage_inspection(runtime.stage)
    warnings = []
    if tool in ("physics", "physics_inspector"):
        warnings.append(
            "PhysX tools inspect local rigid bodies, joints and contacts; float64 orbital propagation and radiation-pressure telemetry are reported separately."
        )
        if not observed["physics_prim_count"]:
            warnings.append("The loaded stage contains no applied PhysX or USD Physics APIs; there are no local physics mechanisms to inspect.")
    if tool == "semantics" and not observed["semantic_prim_count"]:
        warnings.append("The loaded stage has no semantic label attributes.")
    if tool == "recorder":
        warnings.append(
            "Opening the recorder does not start recording. Director Capture RGB + data and Record sequence provide synchronized physical-state and sky sidecars."
        )
    extension_id = services.manager.get_enabled_extension_id(spec.extension)
    report = {
        "utc": utc(),
        "tool": tool,
        "window": window.title,
        "visible": bool(window.visible),
        "reused_window": reused,
        "extension": spec.extension,
        "extension_id": extension_id,
        "extension_path": services.manager.get_extension_path(extension_id),
        "enabled_before": enabled_before,
        "orbital_solver_in_physx": False,
        "simulation_controls_invoked": False,
        "window_settle_frames": settling,
        "visibility_verified": True,
        "stage": observed,
        "warnings": warnings,
    }
    path = runtime.root / "outputs/inspectors" / tool / f"{uuid.uuid4().hex}.json"
    atomic_json(path, report)
    for warning in warnings:
        runtime.activity.emit("inspector.warning", tool=tool, message=warning)
    runtime.activity.emit("inspector.ready", tool=tool, path=str(path), **{key: value for key, value in report.items() if key not in ("tool", "utc")})
    return {"path": str(path), **report}
