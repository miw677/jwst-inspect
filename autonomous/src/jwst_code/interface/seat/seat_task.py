"""Run one Dashboard flight inside an already-running Omniverse seat.

The seat MCP extension loads this file. The shared Isaac adapter runs the autonomous inspection loop;
this module prepares the resident process and leaves the application running after the flight ends.
"""
from __future__ import annotations

import asyncio
import builtins
from contextlib import contextmanager
import json
import os
from pathlib import Path
import site
import sys
import time
import traceback


_TASK_NAME = "_jwst_dashboard_seat_task"
_TERMINAL_RUN_STATES = frozenset({"completed", "stopped", "failed", "cancelled", "interrupted"})


# PUBLIC ENTRY AND FLIGHT LIFECYCLE

def schedule(specification: dict) -> dict:
    """Validate and schedule one flight; reject an active task and return the scheduled identity."""
    specification = _validate_specification(specification)
    current = getattr(builtins, _TASK_NAME, None)
    if current is not None and not current.done():
        raise RuntimeError("This team seat already has an active Dashboard runtime")
    marker = Path(specification["output"]) / "seat_runtime.json"
    _write_runtime_json(marker, {"state": "scheduled", "seat": specification["seat"], "at": time.time()})
    task = asyncio.ensure_future(_run_flight(specification))
    setattr(builtins, _TASK_NAME, task)
    return {"state": "scheduled", "seat": specification["seat"], "run_id": specification["run_id"]}


async def _run_flight(specification: dict) -> None:
    """Run the shared simulator in the resident app, record its outcome and release local task ownership."""
    marker = Path(specification["output"]) / "seat_runtime.json"
    previous_directory = Path.cwd()
    try:
        import omni.kit.app

        await omni.kit.app.get_app().next_update_async()
        _write_runtime_json(marker, {"state": "running", "seat": specification["seat"], "at": time.time()})
        os.chdir(specification["project"])
        args = _build_runtime_arguments(specification)
        _prepare_gpu_physics()
        from interface.isaac.isaac_simulation_adapter import run_isaac_simulation_async

        with _suspend_preloaded_domes(), _adapt_warp_launch():
            result = await run_isaac_simulation_async(args)
        state = str(result.get("state") or "completed") if isinstance(result, dict) else "completed"
        _write_runtime_json(marker, {"state": state, "seat": specification["seat"], "at": time.time()})
    except BaseException as exc:
        _record_runtime_failure(specification, marker, exc)
    finally:
        # Always clear task ownership, including when the previous working directory cannot be restored.
        try:
            os.chdir(previous_directory)
        finally:
            setattr(builtins, _TASK_NAME, None)


def _record_runtime_failure(specification: dict, marker: Path, exc: BaseException) -> None:
    """Record the runtime error while preserving saved rows and any already-terminal flight status."""
    failure = {
        "state": "failed", "seat": specification.get("seat"), "at": time.time(),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }
    _write_runtime_json(marker, failure)
    status = Path(specification["output"]) / "status.json"
    try:
        current = json.loads(status.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        current = {"saved_rows": 0, "latest": None, "summaries": []}
    if current.get("state") not in _TERMINAL_RUN_STATES:
        current.update(state="failed", error=failure["error"])
        _write_runtime_json(status, current)


# SPECIFICATION AND SHARED LAUNCHER ARGUMENTS

def _validate_specification(specification: dict) -> dict:
    """Normalize the task specification and enforce prepared source, configuration, output and image paths."""
    if not isinstance(specification, dict):
        raise ValueError("Seat specification must be an object")
    required = {"project", "config", "output", "run_id", "seat"}
    missing = sorted(required - specification.keys())
    if missing:
        raise ValueError(f"Seat specification is missing: {', '.join(missing)}")
    result = dict(specification)
    for key in ("project", "config", "output"):
        path = Path(result[key])
        if not path.is_absolute() or path.is_symlink():
            raise ValueError(f"Seat {key} must be an absolute, non-linked path")
        result[key] = str(path.resolve())
    project = Path(result["project"])
    config = Path(result["config"])
    output = Path(result["output"])
    workspace = project.parent
    if workspace not in config.parents or project not in Path(__file__).resolve().parents:
        raise ValueError("Seat source and configuration do not share the prepared workspace")
    if output.parent != workspace:
        raise ValueError("Seat output is outside the prepared workspace")
    image_paths = {
        "group2_storage_root": workspace / "group2_capture", "group2_retention_root": workspace.parent,
    }
    if any(key in result for key in image_paths):
        for key, expected in image_paths.items():
            path = Path(result.get(key, ""))
            if not path.is_absolute() or path.is_symlink() or path != expected or path.resolve() != expected:
                raise ValueError(f"Seat image path {key} does not match the prepared workspace")
            result[key] = str(path)
    if not config.is_file():
        raise ValueError(f"Seat configuration is unreadable: {config}")
    if not str(result["run_id"]).replace("_", "").isalnum():
        raise ValueError("Invalid seat run identity")
    if not str(result["seat"]).replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid seat name")
    return result


def _build_runtime_arguments(specification: dict):
    """Use the shared launcher parser and existing output defaults, then select the resident GPU backend."""
    project = Path(specification["project"])
    output = Path(specification["output"])
    _add_runtime_paths(project)
    from launchers.run_autonomous import build_parser

    args = build_parser().parse_args(
        [
            "--run-config", specification["config"],
            "--out-dir", str(output),
            "--run-id", specification["run_id"],
            "--group2-storage-root", specification.get("group2_storage_root", str(output / "group2_capture")),
            "--group2-retention-root", specification.get("group2_retention_root", str(output.parent)),
        ]
    )
    args.device = "cuda:0"
    args.backend = "isaac_physx_seat"
    return args


def _add_runtime_paths(project: Path) -> None:
    """Load the prepared source first and add the workstation Isaac Lab site packages in sorted order."""
    sys.path.insert(0, str(project))
    root = Path(os.environ.get("ISAACLAB_ROOT", "/data/shared/env/IsaacLab"))
    for candidate in sorted((root / "env_isaaclab" / "lib").glob("python*/site-packages")):
        site.addsitedir(str(candidate))


# RESIDENT ISAAC PREPARATION AND TEMPORARY ADAPTATIONS

def _prepare_gpu_physics() -> None:
    """Replace the MCP-created CPU tensor view with the seat GPU and connect Lab settings to live Kit.

    SeatClient has already stopped the timeline. Invalidate its stale view before Lab constructs a context.
    A resident seat skips AppLauncher, so settings must explicitly reach Carb for pause/capture refresh.
    """
    from isaacsim.core.simulation_manager import SimulationManager

    SimulationManager.invalidate_physics()
    SimulationManager.setup_simulation(device="cuda:0")

    from isaaclab.app.settings_manager import initialize_carb_settings

    initialize_carb_settings()


@contextmanager
def _suspend_preloaded_domes():
    """Temporarily disable preloaded domes through session opinions; restore them without altering new scene lights."""
    import omni.usd
    from pxr import Sdf, UsdLux

    stage = omni.usd.get_context().get_stage()
    layer = stage.GetSessionLayer()
    changes = []
    try:
        # Snapshot before loading our scene, so its StarDome is never included.
        for prim in list(stage.Traverse()):
            if prim.IsA(UsdLux.DomeLight):
                spec = Sdf.CreatePrimInLayer(layer, prim.GetPath())
                previous = spec.GetInfo("active") if spec.HasInfo("active") else None
                changes.append((spec, previous))
                spec.SetInfo("active", False)
        yield
    finally:
        # Session opinions avoid changing assets or the live UI's edit target.
        for spec, previous in reversed(changes):
            # Isaac Lab can clear the session layer on close; deleted opinions need no restoration.
            if not spec:
                continue
            if previous is None:
                spec.ClearInfo("active")
            else:
                spec.SetInfo("active", previous)


@contextmanager
def _adapt_warp_launch():
    """Unwrap Lab ProxyArray arguments for the resident Warp launch function, restoring it on exit.

    The seat imports Kit Warp before Lab; that launch function may reject ProxyArray for structured types.
    Forward the underlying Warp arrays while preserving positional/keyword arguments and kernel results.
    """
    import warp as wp
    from isaaclab.utils.warp import ProxyArray

    original_launch = wp.launch

    def unwrap_proxy_arrays(values):
        """Replace proxy entries with their Warp arrays, retaining ordinary entries and None."""
        if values is None:
            return None
        return [value.warp if isinstance(value, ProxyArray) else value for value in values]

    def launch_with_unwrapped_arrays(*args, **kwargs):
        """Adapt the four array argument groups and forward all other launch arguments unchanged."""
        args = list(args)
        for index in range(2, min(6, len(args))):
            args[index] = unwrap_proxy_arrays(args[index])
        for name in ("inputs", "outputs", "adj_inputs", "adj_outputs"):
            if name in kwargs:
                kwargs[name] = unwrap_proxy_arrays(kwargs[name])
        return original_launch(*args, **kwargs)

    wp.launch = launch_with_unwrapped_arrays
    try:
        yield
    finally:
        wp.launch = original_launch


# STATUS FILE WRITING AND MCP SCRIPT ENTRY

def _write_runtime_json(path: Path, value: dict) -> None:
    """Atomically replace a runtime/status JSON file using the existing temporary-file and serialization format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, path)


# The MCP loader executes this module directly, so a __main__ guard would miss its pending specification.
_pending_specification = getattr(builtins, "_jwst_dashboard_pending_spec", None)
if _pending_specification is not None:
    delattr(builtins, "_jwst_dashboard_pending_spec")
    print(json.dumps(schedule(_pending_specification)), flush=True)
