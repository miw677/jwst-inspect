"""Record one sample per application frame, after the runtime's own update: loop time, the displayed epoch and whether a new world state landed, the owner work in flight, the phase walls and the projected screen positions of VERITAS H and the telescopes."""

import asyncio
import time

import numpy as np
import omni.kit.app

from observatory.common import atomic_json, utc
from observatory.orbit_context import marker_projection
from observatory.runtime import Runtime

# the run_native prefix sets frame_probe = {"seconds": ..., "output": ..., "label": ...}
probe = dict(globals().get("frame_probe", {}))
runtime = Runtime.active_instance
TARGETS = ("JWST", "Roman", "Earth")
# the renderer and frame-budget settings every window ran under
SETTINGS = (
    "/rtx/rendermode",
    "/rtx/post/aa/op",
    "/rtx/post/dlss/execMode",
    "/rtx-transient/hydra/geometrystreaming/active",
    "/app/asyncRendering",
    "/app/asyncRenderingLowLatency",
    "/exts/isaacsim.core.throttling/enable_async",
    "/app/player/playSimulations",
    "/app/vsync",
    "/app/runLoops/main/rateLimitEnabled",
    "/app/runLoops/main/rateLimitFrequency",
    "/rtx/post/motionblur/enabled",
)


def screen(position, eye, rotation, fov, aspect, resolution):
    """Pixel position of a point in the rendered frame, or None when it is behind the camera or off the frame."""
    relative = (np.asarray(position, dtype=float) - eye) @ rotation
    if relative[2] >= 0:
        return None
    xy, _ = marker_projection(position, eye, rotation, fov, aspect, 1e-9, 1.0)
    if np.max(np.abs(xy)) >= 1.0:
        return None
    return [float((xy[0] + 1) / 2 * resolution[0]), float((1 - xy[1]) / 2 * resolution[1])]


def sample(r, previous_et, started, sky=None):
    width, height = r.view.resolution
    aspect = width / max(1, height)
    fov = 2 * np.arctan(r.camera.GetHorizontalApertureAttr().Get() / r.camera.GetFocalLengthAttr().Get() / 2 / aspect)
    # the camera the viewport drew this frame, which the display clock carries from the accepted camera
    drawn = getattr(r, "drawn_camera", None) or {"eye": r.eye, "rotation": r.rotation}
    eye, rotation = np.asarray(drawn["eye"], dtype=float), np.asarray(drawn["rotation"], dtype=float)
    # the accepted physical state, and the state the viewport draws (the display clock may place it between accepted states)
    accepted = r.snapshot
    encounter = getattr(r, "encounter", None)
    snapshot = r.shown_world() if hasattr(r, "shown_world") else accepted
    packet = r.shown_packet() if hasattr(r, "shown_packet") else getattr(encounter, "packet", None)
    row = {
        "t_s": time.perf_counter() - started,
        "wall": time.time(),
        "et": float(accepted["et"]),
        "shown_et": float(snapshot["et"]),
        "committed": previous_et is not None and float(accepted["et"]) != previous_et,
        "playing": bool(r.playing),
        "rate": float(getattr(r, "rate", 0.0)),
        "render_fps": float(r.view.fps),
        "transition": r.transition is not None,
        "curtain": getattr(r, "curtain_plan", None) is not None,
        "physics_pending": r.physics.future is not None,
        "encounter_pending": getattr(encounter, "future", None) is not None,
        "phase_wall_s": dict(getattr(r, "latest_phase_wall_s", {}) or {}),
        "focus": r.focus,
        "preset": getattr(r, "preset", None),
        "origin_rebased": bool(getattr(r, "camera_rebased", False)),
    }
    if packet is not None and packet.get("body_state") is not None:
        veritas = np.asarray(packet["body_state"][:3], dtype=float)
        row["veritas_px"] = screen(veritas, eye, rotation, fov, aspect, (width, height))
        row["veritas_range_m"] = float(np.linalg.norm(veritas - eye))
        row["veritas_packet_et"] = float(packet["et"])
    for name in TARGETS:
        index = r.ref.indices.get(name)
        if index is not None and bool(snapshot["active"][index]):
            point = np.asarray(snapshot["states"][index, :3], dtype=float)
            # a telescope's geometry center, carried by its attitude, is what the inspection views frame; its body origin can sit off a close narrow view
            geometry = r.telescope_geometry(name) if name in ("JWST", "Roman") and hasattr(r, "telescope_geometry") else None
            if geometry and name in snapshot.get("orientations", {}):
                point = point + np.asarray(snapshot["orientations"][name]) @ ((np.asarray(geometry["minimum_m"]) + np.asarray(geometry["maximum_m"])) / 2)
            row[name + "_px"] = screen(point, eye, rotation, fov, aspect, (width, height))
    if sky is not None:
        # a fixed direction at infinity: the star field's motion on screen, which only the camera's turning moves
        row["sky_px"] = screen(eye + np.asarray(sky) * 1e15, eye, rotation, fov, aspect, (width, height))
    return row


async def record():
    r = runtime
    seconds = float(probe.get("seconds", 20.0))
    rows = []
    state = {"previous_et": None, "started": time.perf_counter(), "failure": None, "sky": None, "update_started": None, "gc_s": 0.0, "gc_generation": None, "gc_began": None}

    def before_update(_event):
        state["update_started"] = time.perf_counter()

    def on_gc(phase, info):
        # collector pauses stop every Python thread, the frame loop's included
        if phase == "start":
            state["gc_began"] = time.perf_counter()
        elif state["gc_began"] is not None:
            state["gc_s"] += time.perf_counter() - state["gc_began"]
            state["gc_generation"] = max(info.get("generation", 0), state["gc_generation"] or 0)
            state["gc_began"] = None

    def on_update(_event):
        try:
            if state["sky"] is None:
                drawn = getattr(r, "drawn_camera", None) or {"rotation": r.rotation}
                # the direction the camera faces when the window opens, a little off centre so a camera that turns about its boresight still moves it
                forward, up = -np.asarray(drawn["rotation"])[:, 2], np.asarray(drawn["rotation"])[:, 1]
                state["sky"] = (forward + 0.2 * up) / np.linalg.norm(forward + 0.2 * up)
            row = sample(r, state["previous_et"], state["started"], state["sky"])
            # the update subscriptions between the early hook and this one, the observatory runtime's among them; the rest of the frame is Kit, rendering and other work
            row["update_ms"] = None if state["update_started"] is None else (time.perf_counter() - state["update_started"]) * 1e3
            row["gc_ms"], row["gc_generation"] = state["gc_s"] * 1e3, state["gc_generation"]
            # the runtime's human-rate refresh (state export, labels, render enforcement) runs after the timed phases
            refreshed = getattr(r, "last_ui_refresh", None)
            row["ui_refreshed"] = refreshed is not None and refreshed != state.get("ui_refresh")
            state["ui_refresh"] = refreshed
            state["gc_s"], state["gc_generation"] = 0.0, None
            state["previous_et"] = row["et"]
            rows.append(row)
        except Exception as exc:
            state["failure"] = f"{type(exc).__name__}: {exc}"

    import gc

    stream = omni.kit.app.get_app().get_update_event_stream()
    # an early order runs before the observatory runtime's update and a later one after it, in the same frame
    early = stream.create_subscription_to_pop(before_update, order=-1000, name="observatory frame probe start")
    subscription = stream.create_subscription_to_pop(on_update, order=1000, name="observatory frame probe")
    gc.callbacks.append(on_gc)
    try:
        while time.perf_counter() - state["started"] < seconds and state["failure"] is None:
            await asyncio.sleep(0.25)
    finally:
        subscription = early = None
        gc.callbacks.remove(on_gc)
    import carb.settings

    settings = carb.settings.get_settings()
    output = probe["output"]
    atomic_json(
        output,
        {
            "schema": "observatory-frame-probe-v1",
            "utc": utc(),
            "session": r.session,
            "label": probe.get("label"),
            "seconds": seconds,
            "resolution": list(r.view.resolution),
            "settings": {key: settings.get(key) for key in SETTINGS},
            "failure": state["failure"],
            "frames": rows,
        },
    )
    print(f"Frame probe written path={output} frames={len(rows)} failure={state['failure']}", flush=True)


validation_task = asyncio.ensure_future(record())
runtime.track_task(validation_task, "frame_probe")
