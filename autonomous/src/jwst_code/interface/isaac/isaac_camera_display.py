"""Isaac overview/capture cameras, flight guides and display synchronization.

The core owns camera/flight mathematics. This adapter authors USD cameras and guides, waits for rendered frames,
and preserves physics while capture or UI updates run. Native Isaac/USD imports stay inside runtime operations.
"""
from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from interface.isaac.isaac_scene_loader import OVERVIEW_CAMERA_PRIM


# ========================================================================================================
# DISPLAY PATHS, COLORS AND RENDER OPTIONS
# ========================================================================================================
VISUALIZATION_SCOPE = "/World/FlightVisuals"
INSPECTOR_TRAIL_PATH = f"{VISUALIZATION_SCOPE}/InspectorTrail"
CAMERA_RAY_PATH = f"{VISUALIZATION_SCOPE}/CameraRay"

TRAIL_COLOR = (0.10, 0.55, 1.00)
CAMERA_ALIGNED_COLOR = (0.20, 1.00, 0.25)
CAMERA_MISALIGNED_COLOR = (1.00, 0.55, 0.05)

OVERVIEW_CAMERA_DIRECTION = (1.0, 1.0, 0.65)
OVERVIEW_CAMERA_DISTANCE_SCALE = 5.0
OVERVIEW_CAMERA_MIN_DISTANCE_M = 100.0

RENDER_SETTINGS_TO_RESTORE = (
    "/rtx/rendermode", "/renderer/multiGpu/enabled",
    "/rtx/pathtracing/optixDenoiser/enabled", "/rtx/pathtracing/spp",
    "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/maxBounces",
    "/app/renderer/resolution/width", "/app/renderer/resolution/height",
)


def _validate_vector3(value: Iterable[float], *, name: str) -> tuple[float, float, float]:
    """Validate a finite 3D position or direction and return a tuple of three floats.

    value is an iterable of three numbers. name identifies the input in validation errors; units and coordinate axes
    come from the caller.
    """

    point = tuple(float(component) for component in value)
    if len(point) != 3 or not all(math.isfinite(component) for component in point):
        raise ValueError(f"{name} must contain three finite values")
    return point


# ========================================================================================================
# OVERVIEW CAMERA SETUP, WARM-UP AND DIAGNOSTIC FRAME
# ========================================================================================================
def select_overview_camera(scene_metadata: dict[str, Any]) -> Any | None:
    """Frame and select the scene's overview camera, returning the active viewport or None.

    scene_metadata supplies the world-space visual target center in metres, outer range in metres and optional
    overview prim path. Missing viewports or setup errors are logged and return None so physics-only runs can
    continue.
    """

    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            camera_prim = str(scene_metadata.get("overview_camera_prim", OVERVIEW_CAMERA_PRIM))
            eye, target = configure_overview_camera(
                camera_prim,
                target_center_world_m=scene_metadata["visual_target_center_m"],
                outer_range_m=float(scene_metadata["outer_range_m"]),
            )
            viewport.set_active_camera(camera_prim)
            print(f"VIEWPORT SELECTED camera={camera_prim} eye={eye} target={target}", flush=True)
            return viewport
        print("Viewport camera selection skipped: no active viewport", flush=True)
    except Exception as exc:  # Viewport setup must not invalidate physics runs.
        print(f"Viewport camera selection skipped: {exc}", flush=True)
    return None


def configure_overview_camera(
    camera_prim_path: str, *, target_center_world_m: Iterable[float], outer_range_m: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Move a USD camera to the shared overview and return its (eye, target) positions.

    camera_prim_path is an absolute USD prim path. The target center and outer range use world-space metres;
    returned positions each contain three coordinates. This writes the camera view but does not select the active
    viewport.
    """

    if not str(camera_prim_path).startswith("/"):
        raise ValueError("camera_prim_path must be an absolute USD prim path")
    eye, target = overview_camera_view(target_center_world_m, outer_range_m)

    # Keep native imports at the runtime boundary; this changes only the authored viewport camera transform.
    from isaacsim.core.rendering_manager import ViewportManager

    ViewportManager.set_camera_view(str(camera_prim_path), eye=list(eye), target=list(target))
    return eye, target


def overview_camera_view(
    target_center_world_m: Iterable[float], outer_range_m: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute an oblique (eye, target) pair that frames the scene's outer range.

    The center has three world-space coordinates in metres; outer_range_m must be positive and finite. Returns two
    three-float tuples without modifying the stage or task state.
    """

    target = _validate_vector3(target_center_world_m, name="target_center_world_m")
    radius = float(outer_range_m)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("outer_range_m must be positive and finite")

    direction_norm = math.sqrt(sum(component**2 for component in OVERVIEW_CAMERA_DIRECTION))
    unit_direction = tuple(component / direction_norm for component in OVERVIEW_CAMERA_DIRECTION)
    distance = max(OVERVIEW_CAMERA_MIN_DISTANCE_M, OVERVIEW_CAMERA_DISTANCE_SCALE * radius)
    eye = tuple(target[index] + unit_direction[index] * distance for index in range(3))
    return eye, target


def warmup_overview_steps(viewport, snapshot, *, keep_waiting=None):
    """Yield app-update requests until overview frames arrive while physics remains paused.

    snapshot reads the current physical state. The generator returns True when ready or no viewport exists, and
    False when keep_waiting requests cancellation. Frame-wait errors propagate through the pause/restore guard.
    """

    if viewport is None:
        return True
    import carb
    import omni.timeline
    with pause_physics_for_rendering(
        timeline=omni.timeline.get_timeline_interface(), viewport=viewport,
        settings=carb.settings.get_settings(), snapshot=snapshot, hold_overview=False,
    ):
        return (yield from wait_for_viewport_frames_steps(viewport, keep_waiting=keep_waiting))


def capture_viewport_frame(viewport: Any, output_path: str) -> None:
    """Request one diagnostic PNG from the current viewport.

    output_path is a filesystem path; its parent directories are created if needed. Missing viewport/path is a no-
    op. Returns None after scheduling capture; this function does not wait for PNG completion or validate the file.
    """

    if viewport is None or not output_path:
        return
    from omni.kit.viewport.utility import capture_viewport_to_file

    frame_path = Path(output_path).expanduser().resolve()
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    capture_viewport_to_file(viewport, str(frame_path))
    print(f"Viewport frame requested: {frame_path}", flush=True)


# ========================================================================================================
# FLIGHT TRAIL AND CAMERA BORESIGHT DISPLAY
# ========================================================================================================
class IsaacFlightVisualization:
    """Own the runtime USD curves used to inspect one visible flight."""

    # ====================================================================================================
    # DISPLAY INITIALIZATION
    # ====================================================================================================
    def __init__(
        self, stage: Any, *, trail_max_points: int = 1600, trail_min_spacing_m: float = 0.05,
    ) -> None:
        """Create the Inspector trail and camera-ray curves in the supplied USD stage.

        trail_max_points bounds the stored history; trail_min_spacing_m controls the minimum distance between
        recorded points. Keep writable curve attributes for later reset/update calls.
        """

        if trail_max_points < 2:
            raise ValueError("trail_max_points must be at least 2")
        if trail_min_spacing_m <= 0:
            raise ValueError("trail_min_spacing_m must be positive")

        from pxr import UsdGeom

        self._trail_points: deque[tuple[float, float, float]] = deque(maxlen=trail_max_points)
        self._trail_min_spacing_m = float(trail_min_spacing_m)

        UsdGeom.Scope.Define(stage, VISUALIZATION_SCOPE)
        self._trail_counts, self._trail_positions, _ = self._define_curve(
            stage, INSPECTOR_TRAIL_PATH, width=0.09, color=TRAIL_COLOR,
        )
        ray_counts, self._ray_positions, self._ray_color = self._define_curve(
            stage, CAMERA_RAY_PATH, width=0.06, color=CAMERA_MISALIGNED_COLOR,
        )
        ray_counts.Set([2])
        self._ray_positions.Set([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])

    # ====================================================================================================
    # EPISODE TRAIL AND PER-FRAME DISPLAY
    # ====================================================================================================
    def reset(self, position_world_m: Iterable[float]) -> None:
        """Clear the previous episode's trail and write its initial world-space position.

        position_world_m contains three coordinates in metres. A one-point trail is displayed with two identical
        vertices to keep the USD curve valid until the Inspector moves.
        """

        self._trail_points.clear()
        self._trail_points.append(_validate_vector3(position_world_m, name="position_world_m"))
        self._write_trail()

    def update(
        self, *, position_world_m: Iterable[float],
        camera_boresight_world: Iterable[float],
        visual_target_world_m: Iterable[float],
        camera_aligned: bool,
    ) -> None:
        """Update the visible trail and actual camera-boresight ray for one frame.

        Position/target use world-space metres; the nonzero boresight is normalized here. The core-supplied
        camera_aligned flag selects the ray color. Writes display geometry only; it does not calculate coverage or
        flight commands.
        """

        start = _validate_vector3(position_world_m, name="position_world_m")
        boresight = _validate_vector3(camera_boresight_world, name="camera_boresight_world")
        target = _validate_vector3(visual_target_world_m, name="visual_target_world_m")
        boresight_norm = math.sqrt(sum(component**2 for component in boresight))
        if boresight_norm <= 1e-12:
            raise ValueError("camera_boresight_world must be nonzero")
        boresight = tuple(component / boresight_norm for component in boresight)

        self._append_trail(start)
        ray_length = math.dist(start, target)
        ray_end = tuple(start[index] + boresight[index] * ray_length for index in range(3))
        self._ray_positions.Set([start, ray_end])
        self._ray_color.Set([CAMERA_ALIGNED_COLOR if camera_aligned else CAMERA_MISALIGNED_COLOR])

    # ====================================================================================================
    # PRIVATE USD CURVE HELPERS
    # ====================================================================================================
    def _append_trail(self, point: tuple[float, float, float]) -> None:
        """Append a world-space point when spacing permits and refresh the USD trail.

        point is a three-float position in metres. Nearby points are ignored; the deque automatically discards its
        oldest point when its configured capacity is reached.
        """

        if self._trail_points and math.dist(point, self._trail_points[-1]) < self._trail_min_spacing_m:
            return
        self._trail_points.append(point)
        self._write_trail()

    def _write_trail(self) -> None:
        """Write stored trail points and vertex counts into the USD curve attributes.

        An empty history clears the curve; a single point is duplicated for display. The stored trail history itself
        is not changed.
        """

        count = len(self._trail_points)
        if count == 0:
            self._trail_counts.Set([])
            self._trail_positions.Set([])
            return
        if count == 1:
            # Linear nonperiodic BasisCurves need two vertices; duplicate the reset point until motion begins.
            point = self._trail_points[0]
            self._trail_counts.Set([2])
            self._trail_positions.Set([point, point])
            return
        self._trail_counts.Set([count])
        self._trail_positions.Set(list(self._trail_points))

    @staticmethod
    def _define_curve(
        stage: Any, path: str, *, width: float, color: tuple[float, float, float],
    ) -> tuple[Any, Any, Any]:
        """Create a linear USD curve and return its count, position and color attributes.

        path identifies the curve in stage; width uses stage length units and color is an RGB triple. The returned
        attributes are retained for subsequent display updates.
        """

        from pxr import UsdGeom

        curve = UsdGeom.BasisCurves.Define(stage, path)
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curve.CreateWidthsAttr([width])
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        color_attr = curve.CreateDisplayColorAttr([color])
        counts_attr = curve.CreateCurveVertexCountsAttr([])
        points_attr = curve.CreatePointsAttr([])
        return counts_attr, points_attr, color_attr


# ========================================================================================================
# CAPTURE CAMERA AND TEMPORARY GUIDE VISIBILITY
# ========================================================================================================
class CaptureCamera:
    """Clone intrinsics/extrinsics, never the body's stale authored world pose."""

    # ====================================================================================================
    # SENSOR CREATION AND CALIBRATION
    # ====================================================================================================
    def __init__(self, stage, scene):
        """Create an independent capture camera from the Inspector's authored calibration.

        scene supplies the inspection_camera_prim and inspector_prim paths. Copy camera intrinsics and the fixed
        body mount into a temporary session-layer camera; do not move the body or change the live stage's edit
        target.
        """

        from pxr import Usd, UsdGeom

        self.stage = stage
        # Read the authored sensor calibration and its fixed mount under the Inspector.
        self.source_path = scene["inspection_camera_prim"]
        source_camera = UsdGeom.Camera(stage.GetPrimAtPath(self.source_path))
        body_prim = stage.GetPrimAtPath(scene["inspector_prim"])
        if not source_camera or not body_prim or not source_camera.GetPath().HasPrefix(body_prim.GetPath()):
            raise ValueError("Inspection camera must be mounted under the Inspector body")
        self.camera_in_body, resets_transform_stack = UsdGeom.XformCache().ComputeRelativeTransform(
            source_camera.GetPrim(), body_prim,
        )
        if resets_transform_stack:
            raise ValueError("Inspection camera must inherit its fixed body mount")
        # A root-level, reset-stack camera is unaffected by USD/Fabric body updates.
        self.path = f"/Group2CaptureCamera_{uuid.uuid4().hex}"
        self.layer = stage.GetSessionLayer()
        # Author into the same session layer through a separate stage handle.
        # The live UI's edit target stays unchanged during sensor operations.
        session_stage = Usd.Stage.Open(self.layer)
        session_camera = UsdGeom.Camera.Define(session_stage, self.path)
        for name in UsdGeom.Camera.GetSchemaAttributeNames(includeInherited=False):
            value = source_camera.GetPrim().GetAttribute(name).Get()
            if value is not None:
                session_camera.GetPrim().GetAttribute(name).Set(value)
        session_camera.AddTransformOp()
        session_camera.SetResetXformStack(True)
        self.camera = UsdGeom.Camera(stage.GetPrimAtPath(self.path))
        self.transform = self.camera.GetOrderedXformOps()[0]

    # ====================================================================================================
    # POSE SYNCHRONIZATION AND VIEW VALIDATION
    # ====================================================================================================
    def sync_from_body_pose(self, body_pose_xyzw):
        """Write and verify the capture camera's world transform from the current body pose.

        body_pose_xyzw contains [x, y, z, qx, qy, qz, qw], with world position in metres. Returns the composed 4x4
        USD row-vector matrix as nested lists; raises if the authored camera fails to match the expected pose.
        """

        from pxr import UsdGeom

        expected_world_matrix = build_usd_camera_world_matrix(body_pose_xyzw, self.camera_in_body)
        self.layer.GetAttributeAtPath(self.transform.GetAttr().GetPath()).default = expected_world_matrix
        actual_world_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(self.camera.GetPrim())
        if not np.allclose(
            np.asarray(actual_world_matrix), np.asarray(expected_world_matrix), atol=1e-9, rtol=0,
        ):
            raise RuntimeError("Capture camera failed to follow the true PhysX pose")
        return [list(row) for row in actual_world_matrix]

    def validate_rendered_view(self, viewport):
        """Check the viewport's reported camera path and transform against the capture camera.

        viewport must identify this sensor and report its current world transform. Returns None on agreement and
        raises RuntimeError for a different camera or stale view; no physical state is changed.
        """

        expected_world_matrix = np.asarray(self.transform.Get())
        if str(viewport.camera_path) != self.path or not np.allclose(
            np.asarray(viewport.transform), expected_world_matrix, atol=1e-4, rtol=0,
        ):
            raise RuntimeError("Rendered sensor view does not match the current PhysX camera pose")

    # ====================================================================================================
    # TEMPORARY SENSOR CLEANUP
    # ====================================================================================================
    def close(self):
        """Remove this temporary camera from the session layer if it still exists.

        Leaves the source camera, Inspector body and other session prims untouched; returns None.
        """

        name = self.path.rsplit("/", 1)[-1]
        if name in self.layer.rootPrims:
            del self.layer.rootPrims[name]


def build_usd_camera_world_matrix(body_pose_xyzw, camera_in_body):
    """Compose the camera world transform through core math and return a Gf.Matrix4d.

    body_pose_xyzw is a seven-value world pose in metres and XYZW order. camera_in_body is a 4x4 USD row-vector
    mount transform. Convert to core column vectors for composition, then back to USD row vectors for the result.
    """

    from pxr import Gf

    from autonomous.environment.flight_math import camera_world_transform
    camera_mount_columns = np.asarray(camera_in_body).T
    camera_world_columns = camera_world_transform(body_pose_xyzw, camera_mount_columns)
    camera_world_rows = camera_world_columns.T
    return Gf.Matrix4d(*camera_world_rows.reshape(-1).tolist())


@contextmanager
def hide_flight_guides(stage):
    """Temporarily hide the Group 3 flight guides while capture runs inside the context.

    Yields no value. On exit, including errors, restore the prior session visibility default or remove the newly
    authored property. A missing guide prim is a no-op; scene geometry remains visible.
    """

    from pxr import Sdf, UsdGeom

    prim = stage.GetPrimAtPath(VISUALIZATION_SCOPE)
    if not prim:
        yield
        return
    layer = stage.GetSessionLayer()
    attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
    authored = layer.GetAttributeAtPath(attr.GetPath())
    had_opinion = authored is not None
    previous = authored.default if had_opinion else None
    if authored is None:
        spec = Sdf.CreatePrimInLayer(layer, prim.GetPath())
        authored = Sdf.AttributeSpec(spec, "visibility", Sdf.ValueTypeNames.Token)
    authored.default = UsdGeom.Tokens.invisible
    try:
        yield
    finally:
        if not had_opinion:
            authored.owner.RemoveProperty(authored)
        elif previous is None:
            authored.ClearDefaultValue()
        else:
            authored.default = previous


# ========================================================================================================
# SAVED DISPLAY STATE: ONE RESTORATION OWNER FOR SUCCESS AND FAILURE
# ========================================================================================================
class PausedRenderState:
    """Keep the pre-operation physical snapshot and display settings while the outer guard owns physics/time."""

    def __init__(self, viewport, settings, physical_snapshot: dict[str, Any]):
        """Save camera/product/resolution and renderer values before capture, warm-up or a user pause."""
        self.physical_snapshot = physical_snapshot
        self._viewport, self._settings = viewport, settings
        self._camera_path = viewport.camera_path
        self._render_product = viewport.render_product_path
        self._resolution = tuple(viewport.get_texture_resolution())
        self._render_settings = {key: settings.get(key) for key in RENDER_SETTINGS_TO_RESTORE}

    def restore_display(self) -> None:
        """Restore changed display values only; safe to recheck during unconditional guard cleanup.

        The guard retains ownership of update/freeze flags and the timeline. Rechecking here also repairs changes
        made after a successful frame wait, without writing unchanged settings or selecting another RT renderer.
        """
        viewport, settings = self._viewport, self._settings
        if viewport.render_product_path != self._render_product:
            viewport.render_product_path = self._render_product
        if viewport.camera_path != self._camera_path:
            viewport.camera_path = self._camera_path
        if tuple(viewport.get_texture_resolution()) != self._resolution:
            viewport.set_texture_resolution(self._resolution)
        for key, value in self._render_settings.items():
            if settings.get(key) == value:
                continue
            if value is None:
                settings.destroy_item(key)
            else:
                settings.set(key, value)

    def refresh_overview_steps(self):
        """Restore all display settings, then yield until overview frames arrive with physics still paused.

        Both execution drivers use this wait. Its default includes the initial notification and two new frames;
        restoring these settings does not guarantee uninterrupted video across a native renderer transition.
        """
        self.restore_display()
        viewport = self._viewport
        previous_updates, previous_freeze = viewport.updates_enabled, viewport.freeze_frame
        try:
            viewport.updates_enabled = True
            viewport.freeze_frame = False
            yield from wait_for_viewport_frames_steps(viewport, timeout_s=30.0)
        finally:
            viewport.updates_enabled = previous_updates
            viewport.freeze_frame = previous_freeze


# ========================================================================================================
# PHYSICS PAUSE, VERIFIED RESUME AND RENDER-ONLY UPDATES
# ========================================================================================================
@contextmanager
def pause_physics_for_rendering(
    *, timeline, viewport, settings, snapshot, render_update=None, hold_overview=True,
):
    """Pause physics for capture, warm-up or user pause, yielding the saved PausedRenderState.

    snapshot returns comparable physical-state fields and counters. hold_overview suspends overview updates; it
    does not retain a separate image. render_update optionally services the app before releasing display flags.

    Resume only after successful work and unchanged physics/time checks. Failures keep physics paused for teardown;
    the guard never rewinds time or teleports the body to hide a mismatch.
    """

    # 1. Save physical, timeline and display state before changing any setting.
    physics_before = snapshot()
    original_time_s = timeline.get_current_time()
    was_playing, was_auto_updating = timeline.is_playing(), timeline.is_auto_updating()
    original_updates_enabled, original_freeze_frame = viewport.updates_enabled, viewport.freeze_frame
    render_state = PausedRenderState(viewport, settings, physics_before)

    # 2. Pause physics and its clock; optionally suspend overview updates during sensor rendering.
    timeline.pause()
    timeline.set_auto_update(False)
    timeline.commit_silently()
    operation_succeeded = False
    try:
        if hold_overview:
            viewport.freeze_frame = True
            viewport.updates_enabled = False
        # 3. Run capture, warm-up or a user pause under the same physical-state guard.
        yield render_state
        operation_succeeded = True
    finally:
        # 4. Restore display while still paused; stopping would invalidate the PhysX simulation view.
        timeline.pause()
        timeline.set_auto_update(False)
        timeline.commit_silently()
        try:
            # Capture has restored its guides. Use the same display owner on success, errors and cancellation.
            render_state.restore_display()
            if render_update is not None:
                render_update()
        finally:
            viewport.updates_enabled = original_updates_enabled
            viewport.freeze_frame = original_freeze_frame

        # 5. Reject any physical/time drift before attempting to resume.
        _assert_physics_unchanged(physics_before, snapshot())
        if timeline.get_current_time() != original_time_s:
            raise RuntimeError("Group 2 capture advanced the timeline; refusing to resume")
        # 6. Resume only after success, then verify the Fabric refresh did not advance physics or time.
        # On errors leave physics paused for teardown, not another action.
        if operation_succeeded:
            try:
                if was_playing:
                    timeline.play()
                    timeline.commit_silently()
                    _refresh_fabric_after_resume(viewport, settings)
                _assert_physics_unchanged(physics_before, snapshot())
                if timeline.get_current_time() != original_time_s:
                    raise RuntimeError("Render synchronization advanced the timeline")
            except BaseException:
                timeline.pause()
                timeline.commit_silently()
                raise
            timeline.set_auto_update(was_auto_updating)
            timeline.commit_silently()


@contextmanager
def render_only_update(simulation):
    """Allow application rendering inside the context without an additional physics step.

    simulation.forward() synchronizes state for rendering while the app's physics gate and automatic timeline are
    disabled. Yields no value; restores both original settings on exit, including update errors.
    """

    import carb
    import omni.timeline

    settings = carb.settings.get_settings()
    timeline = omni.timeline.get_timeline_interface()
    key = "/app/player/playSimulations"
    play_simulations = settings.get(key)
    automatic = timeline.is_auto_updating()
    try:
        # Same physics gate as Isaac Lab's KitVisualizer.step(). Also hold the
        # timeline clock while our explicit control-step loop owns simulation.
        settings.set(key, False)
        timeline.set_auto_update(False)
        timeline.commit_silently()
        simulation.forward()
        yield
    finally:
        if play_simulations is None:
            settings.destroy_item(key)
        else:
            settings.set(key, play_simulations)
        timeline.set_auto_update(automatic)
        timeline.commit_silently()


@contextmanager
def live_pause(viewport, snapshot, *, cooperative=False):
    """Keep the application responsive during a user pause while guarding physics and time.

    Yields the synchronous app-update callable to the pause controller. cooperative selects resident-loop behavior
    and omits a synchronous refresh during restoration; the outer caller drives resident updates asynchronously.
    """

    import carb
    import omni.kit.app
    import omni.timeline

    update = omni.kit.app.get_app().update
    with pause_physics_for_rendering(
        timeline=omni.timeline.get_timeline_interface(), viewport=viewport,
        settings=carb.settings.get_settings(), snapshot=snapshot,
        render_update=None if cooperative else update, hold_overview=False,
    ):
        yield update


def _assert_physics_unchanged(before: dict, after: dict):
    """Compare physical snapshots exactly and reject changed fields, values or counters.

    before and after are dictionaries of array-compatible values. Returns None for equality; raises RuntimeError on
    drift without restoring or rewriting physical state.
    """

    if before.keys() != after.keys() or any(
        not np.array_equal(np.asarray(value), np.asarray(after[key]))
        for key, value in before.items()
    ):
        raise RuntimeError("Group 2 capture changed physical state/time; refusing the next control action")


def _refresh_fabric_after_resume(viewport, settings):
    """Refresh Fabric's render transforms after resume using the viewport's cached USD stage.

    When Fabric is enabled, detach/rebind the cached stage and request a zero-time update. Returns None; a missing
    cached stage raises RuntimeError. The caller verifies physical state/time after this refresh.
    """

    if not settings.get("/isaaclab/fabric_enabled"):
        return
    from omni.physxfabric import get_physx_fabric_interface
    from pxr import UsdUtils

    stage_id = UsdUtils.StageCache.Get().GetId(viewport.stage).ToLongInt()
    if stage_id <= 0:
        raise RuntimeError("Cannot resume Inspector rendering without its cached USD stage")
    fabric = get_physx_fabric_interface()
    # Raw timeline.play() can leave pre-pause Fabric transforms; reattach as the physics manager does.
    fabric.detach_stage()
    fabric.attach_stage(stage_id)
    getattr(fabric, "force_update", fabric.update)(0.0, 0.0)


# ========================================================================================================
# RENDERED FRAME WAITING AND SYNCHRONOUS / ASYNCHRONOUS DRIVERS
# ========================================================================================================
def wait_for_viewport_frames_steps(viewport, *, frames=3, timeout_s=600.0, keep_waiting=None):
    """Yield app-update requests until delivered frames satisfy the viewport wait.

    frames defaults to three notifications, accounting for the SDK's initial callback and two new frames. timeout_s
    is wall-clock seconds. The generator returns True when ready or False on keep_waiting cancellation; unfinished
    waits are cancelled on exit.

    The caller must freeze physical time and drive app updates. Frame errors and timeouts propagate rather than
    reporting readiness.
    """

    future = asyncio.ensure_future(viewport.wait_for_rendered_frames(frames))
    deadline = time.monotonic() + timeout_s
    try:
        while not future.done():
            if keep_waiting is not None and not keep_waiting():
                return False
            if time.monotonic() >= deadline:
                raise TimeoutError("Viewport did not deliver rendered frames during warm-up")
            yield
        future.result()
        return True
    finally:
        if not future.done():
            future.cancel()


def drive_updates(steps, update):
    """Drive a shared work generator with synchronous application updates and return its result.

    Each yield from steps requests one call to update. Send update errors back into the generator so its exception
    handlers and guards can unwind; return the generator's StopIteration.value when complete.
    """

    pending = None
    while True:
        try:
            steps.throw(pending) if pending is not None else next(steps)
        except StopIteration as done:
            return done.value
        try:
            update()
            pending = None
        except BaseException as exc:
            pending = exc


async def drive_updates_async(steps, next_update):
    """Drive the same work generator with awaited application updates and return its result.

    next_update supplies the resident Kit loop's awaitable. Preserve synchronous error delivery and generator
    cleanup while avoiding nested app.update() calls.
    """

    pending = None
    while True:
        try:
            steps.throw(pending) if pending is not None else next(steps)
        except StopIteration as done:
            return done.value
        try:
            await next_update()
            pending = None
        except BaseException as exc:
            pending = exc
