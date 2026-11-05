#!/usr/bin/env python
"""Start Isaac Sim headless from a declared application contract and prove the start matched the declaration.

Imported by every container program so each one measures through the same verified application. Nothing here
decides anything about the asset; it decides whether the application about to be measured started as declared.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from programs import nvtxranges

# Samples per iteration is an eight-bit field on this build: a launch at or above the wrap accumulates nothing
# and every annotator returns zeros while the settings readback still reports the count that was asked for.
# Totals above the ceiling are reached by repeating iterations, never by raising this number.
SPP_WRAP = int(os.environ.get("DT_KIT_SPP_WRAP", "256"))
SPP_PER_ITERATION = int(os.environ.get("DT_KIT_SPP_PER_ITERATION", "128"))

CONTRACT_ENV = "DT_KIT_CONTRACT"
# Selects Kit's internal carb profiler backend; nvtx makes material compile and denoise phases visible to Nsight.
PROFILER_BACKEND = os.environ.get("DT_KIT_PROFILER_BACKEND", "")


class KitStartError(RuntimeError):
    """Raised when the application did not start as the contract declared."""


def load_contract(path: Path | None = None) -> dict[str, Any]:
    """Read the application contract this step must start against."""
    resolved = path if path is not None else Path(os.environ[CONTRACT_ENV])
    return json.loads(resolved.read_text(encoding="utf-8"))


def _differs(held: Any, declared: Any) -> bool:
    """Compare a settings readback against its declared value by kind rather than by text."""
    if isinstance(declared, bool) or isinstance(held, bool):
        return bool(held) != bool(declared)
    if isinstance(declared, int | float) and isinstance(held, int | float):
        return abs(float(held) - float(declared)) > 1e-9
    return str(held) != str(declared)


def start(contract: dict[str, Any], tag: str, *, require_extra: tuple[str, ...] = (), optional_extra: tuple[str, ...] = ()) -> tuple[Any, dict[str, Any]]:
    """Start the application for one step and return the app handle with its startup report."""
    from isaacsim import SimulationApp

    folders = list(contract.get("extension_folders", []))
    missing_folders = [folder for folder in folders if not Path(folder).is_dir()]
    if missing_folders:
        raise KitStartError(f"extension folders absent in this container: {', '.join(missing_folders)}; Kit reports this as a missing extension instead")

    spp_requested = int(contract.get("samples_per_pixel_per_frame", SPP_PER_ITERATION))
    if SPP_PER_ITERATION >= SPP_WRAP:
        raise KitStartError(f"samples_per_iteration={SPP_PER_ITERATION} is at or above the wrap at {SPP_WRAP}, which renders black frames while reporting the requested count")

    # The renderer and sample count must arrive through the launch config: opening a stage re-applies the
    # /rtx-defaults branch over /rtx, so a render mode written after startup is discarded without a diagnostic.
    launch: dict[str, Any] = {"headless": True}
    launch.update(contract.get("launch", {}))
    launch["samples_per_pixel_per_frame"] = min(spp_requested, SPP_PER_ITERATION)
    if PROFILER_BACKEND:
        launch["extra_args"] = [*launch.get("extra_args", []), f"--/app/profilerBackend={PROFILER_BACKEND}"]
        print(f"[KIT profiler] backend={PROFILER_BACKEND} note=Kit-internal phases become NVTX ranges for an attached profiler", flush=True)

    started = time.perf_counter()
    with nvtxranges.annotate("kit_startup"):
        app = SimulationApp(launch, experience=contract["experience"])
    startup_s = time.perf_counter() - started

    import carb.settings
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()

    def enabled(extension: str) -> bool:
        return bool(manager.is_extension_enabled(extension)) or bool(manager.set_extension_enabled_immediate(extension, True))

    required = list(dict.fromkeys([*contract.get("required_extensions", []), *require_extra]))
    optional = [e for e in dict.fromkeys([*contract.get("optional_extensions", []), *optional_extra]) if e not in required]
    required_missing = [e for e in required if not enabled(e)]
    optional_missing = [e for e in optional if not enabled(e)]

    settings = carb.settings.get_settings()
    readback: dict[str, Any] = {}
    drift: list[str] = []
    for expected in contract.get("settings_expected", []):
        held = settings.get(expected["path"])
        readback[expected["path"]] = held
        if _differs(held, expected["value"]):
            drift.append(f"{expected['path']} holds {held!r} against the declared {expected['value']!r}")

    # The tonemap, auto-exposure, denoiser and render mode are read back whether or not the contract declares them,
    # so a report from an older contract still shows what the renderer exposed with.
    from programs.exposure import DENOISER_ENABLED_PATH, HISTOGRAM_ENABLED_PATH, TONEMAP_PREFIX, render_settings_readback

    render_settings = render_settings_readback()

    report = {
        "tag": tag,
        "experience": contract["experience"],
        "startup_s": round(startup_s, 3),
        "samples_per_iteration_requested": spp_requested,
        "samples_per_iteration": launch["samples_per_pixel_per_frame"],
        "spp_wrap": SPP_WRAP,
        "required": required,
        "required_missing": required_missing,
        "optional_missing": optional_missing,
        "settings_readback": readback,
        "settings_drift": drift,
        "render_settings_readback": render_settings,
        "launch_extra_args": list(launch.get("extra_args", [])),
        "launch_denoiser": launch.get("denoiser"),
        "profiler_backend": PROFILER_BACKEND or None,
    }
    print(f"[KIT start] tag={tag} startup_s={startup_s:,.2f} spp_per_iteration={launch['samples_per_pixel_per_frame']} required={len(required)} settings={len(readback)} tonemap_op={render_settings.get(f'{TONEMAP_PREFIX}/op')!r} histogram={render_settings.get(HISTOGRAM_ENABLED_PATH)!r} denoiser={render_settings.get(DENOISER_ENABLED_PATH)!r}", flush=True)

    if required_missing:
        raise KitStartError(f"required extensions not enabled: {', '.join(required_missing)}; this step measures through them")
    if drift:
        raise KitStartError("declared settings are not the settings Kit holds after startup: " + "; ".join(drift))
    if optional_missing:
        print(f"[KIT note] optional extensions unavailable={len(optional_missing)} names={','.join(optional_missing)}", flush=True)
    return app, report


def render_iterations_for(total_spp: int) -> int:
    """Return how many iterations reach a sample total without crossing the eight-bit wrap."""
    if total_spp <= 0:
        raise ValueError(f"total_spp must be positive, got {total_spp}")
    return -(-total_spp // SPP_PER_ITERATION)


def shutdown(app: Any, *, timeout_s: float | None = None) -> None:
    """Close Kit after every artifact is on disk; a shutdown that outlives the close window is killed by a guard process, because a hung close holds the GIL and no in-process watchdog can fire."""
    limit = float(os.environ.get("DT_KIT_CLOSE_TIMEOUT_S", "45")) if timeout_s is None else float(timeout_s)
    started = time.perf_counter()
    pid = os.getpid()
    print(f"[KIT close] start pid={pid} limit_s={limit:,.0f} note=artifacts are written before close; a close that outlives the limit is killed and the written report stays the verdict", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    guard = subprocess.Popen(
        ["/bin/sh", "-c", f"sleep {limit}; kill -KILL {pid}"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        app.close()
    finally:
        guard.kill()
    print(f"[KIT close] status=CLOSED elapsed_s={time.perf_counter() - started:,.1f} limit_s={limit:,.0f}", flush=True)


def warm_up(step_fn: Any, read_rgb: Any, *, minimum_steps: int, tag: str) -> dict[str, Any]:
    """Step the renderer with the camera still unposed: the colour pass starts only after the camera transform changes once the render product exists, so the first real pose after warm-up is what wakes it, and the warm-up frames are expected to be black."""
    started = time.perf_counter()
    steps = 0
    with nvtxranges.annotate("shader_warmup"):
        for _ in range(int(minimum_steps)):
            step_fn()
            steps += 1
        frame = read_rgb()
    if frame.size == 0:
        raise RuntimeError(f"{tag}: the rgb annotator returned an empty buffer after {steps} warm-up steps; the render product is not producing frames")
    result = {"steps": steps, "frame_shape": list(frame.shape), "elapsed_s": round(time.perf_counter() - started, 3)}
    print(f"[{tag} warmup] steps={steps} frame_shape={list(frame.shape)} elapsed_s={result['elapsed_s']:,.1f} note=the camera is posed after warm-up because the colour pass wakes on the first transform change", flush=True)
    return result
