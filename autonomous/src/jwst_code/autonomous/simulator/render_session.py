"""Wait for rendered frames while protecting physical time and display state."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import time

import numpy as np


SETTINGS = (
    "/rtx/rendermode", "/renderer/multiGpu/enabled",
    "/rtx/pathtracing/optixDenoiser/enabled", "/rtx/pathtracing/spp",
    "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/maxBounces",
    "/app/renderer/resolution/width", "/app/renderer/resolution/height",
)


def _assert_frozen(before: dict, after: dict):
    if before.keys() != after.keys() or any(
        not np.array_equal(np.asarray(value), np.asarray(after[key]))
        for key, value in before.items()
    ):
        raise RuntimeError("Group 2 capture changed physical state/time; refusing the next control action")


def _refresh_fabric_after_resume(viewport, settings):
    """Rebind render transforms after a timeline pause, without stepping PhysX."""
    if not settings.get("/isaaclab/fabric_enabled"):
        return
    from omni.physxfabric import get_physx_fabric_interface
    from pxr import UsdUtils

    stage_id = UsdUtils.StageCache.Get().GetId(viewport.stage).ToLongInt()
    if stage_id <= 0:
        raise RuntimeError("Cannot resume Inspector rendering without its cached USD stage")
    fabric = get_physx_fabric_interface()
    # PhysX Fabric can keep its pre-pause transforms when raw timeline.play()
    # resumes. Reattach as the Isaac Lab physics manager does on resume.
    fabric.detach_stage()
    fabric.attach_stage(stage_id)
    getattr(fabric, "force_update", fabric.update)(0.0, 0.0)


@contextmanager
def frozen_capture(*, timeline, viewport, settings, snapshot, render_update,
                   hold_overview=True):
    """Restore display settings even on failure; never rewind or teleport bodies."""
    before = snapshot()
    current_time = timeline.get_current_time()
    playing, automatic = timeline.is_playing(), timeline.is_auto_updating()
    camera = viewport.camera_path
    product = viewport.render_product_path
    resolution = tuple(viewport.get_texture_resolution())
    updates, freeze = viewport.updates_enabled, viewport.freeze_frame
    saved = {key: settings.get(key) for key in SETTINGS}
    timeline.pause()
    timeline.set_auto_update(False)
    timeline.commit_silently()
    succeeded = False
    try:
        if hold_overview:
            viewport.freeze_frame = True
            viewport.updates_enabled = False
        yield before
        succeeded = True
    finally:
        # Pausing (never stopping) preserves the PhysX simulation view.
        timeline.pause()
        timeline.set_auto_update(False)
        timeline.commit_silently()
        if viewport.render_product_path != product:
            viewport.render_product_path = product
        if viewport.camera_path != camera:
            viewport.camera_path = camera
        if tuple(viewport.get_texture_resolution()) != resolution:
            viewport.set_texture_resolution(resolution)
        for key, value in saved.items():
            if value is None:
                settings.destroy_item(key)
            else:
                settings.set(key, value)
        # Keep old overview pixels while renderer/guide visibility is restored.
        # The caller exits clean_sensor_view before this finally block runs.
        try:
            render_update()
        finally:
            viewport.updates_enabled = updates
            viewport.freeze_frame = freeze
        _assert_frozen(before, snapshot())
        if timeline.get_current_time() != current_time:
            raise RuntimeError("Group 2 capture advanced the timeline; refusing to resume")
        # On errors leave physics paused for teardown, not another action.
        if succeeded:
            try:
                if playing:
                    timeline.play()
                    timeline.commit_silently()
                    _refresh_fabric_after_resume(viewport, settings)
                _assert_frozen(before, snapshot())
                if timeline.get_current_time() != current_time:
                    raise RuntimeError("Render synchronization advanced the timeline")
            except BaseException:
                timeline.pause()
                timeline.commit_silently()
                raise
            timeline.set_auto_update(automatic)
            timeline.commit_silently()


@contextmanager
def live_pause(viewport, snapshot):
    """Keep Kit/WebRTC responsive during pause without advancing PhysX or time."""
    import carb
    import omni.kit.app
    import omni.timeline

    update = omni.kit.app.get_app().update
    with frozen_capture(timeline=omni.timeline.get_timeline_interface(), viewport=viewport,
                        settings=carb.settings.get_settings(), snapshot=snapshot,
                        render_update=update, hold_overview=False):
        yield update


def wait_for_viewport_frames(viewport, render_update, *, frames=3,
                             timeout_s=600.0, keep_waiting=None):
    """Wait for delivered renderer frames, not just a selected USD camera.

    Three notifications include the SDK's immediate subscription callback and
    at least two newly delivered frames. The caller must freeze physical time.
    """
    future = asyncio.ensure_future(viewport.wait_for_rendered_frames(frames))
    deadline = time.monotonic() + timeout_s
    try:
        while not future.done():
            if keep_waiting is not None and not keep_waiting():
                return False
            if time.monotonic() >= deadline:
                raise TimeoutError("Viewport did not deliver rendered frames during warm-up")
            render_update()
        future.result()
        return True
    finally:
        if not future.done():
            future.cancel()
