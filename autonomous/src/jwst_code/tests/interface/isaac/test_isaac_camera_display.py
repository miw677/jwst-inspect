"""Tests corresponding to interface/isaac/test_isaac_camera_display.py."""

from collections import deque
from interface.isaac.isaac_camera_display import CAMERA_ALIGNED_COLOR
from interface.isaac.isaac_camera_display import CaptureCamera
from interface.isaac.isaac_camera_display import IsaacFlightVisualization
from interface.isaac.isaac_camera_display import OVERVIEW_CAMERA_DISTANCE_SCALE
from interface.isaac.isaac_camera_display import build_usd_camera_world_matrix
from interface.isaac.isaac_camera_display import hide_flight_guides
from interface.isaac.isaac_camera_display import pause_physics_for_rendering
from interface.isaac.isaac_camera_display import overview_camera_view
from interface.isaac.isaac_camera_display import wait_for_viewport_frames_steps
from interface.isaac.isaac_camera_display import drive_updates
from tests.helpers import Settings
from tests.helpers import Timeline
from tests.helpers import Viewport
from types import SimpleNamespace
import asyncio
import math
import numpy as np
import pytest


class TrackedSettings(Settings):
    """Record settings writes so a repeated cleanup check cannot hide redundant renderer switches."""

    def __init__(self, values=()):
        """Initialize the original values without treating them as runtime writes."""
        super().__init__(values)
        self.writes = []

    def set(self, key, value):
        """Record one renderer mutation before applying it."""
        self.writes.append((key, value))
        super().set(key, value)

    def destroy_item(self, key):
        """Record removal of a setting that did not exist before capture."""
        self.writes.append((key, None))
        super().destroy_item(key)


@pytest.mark.parametrize("cooperative", [False, True])
@pytest.mark.parametrize("failure", [None, "frame", "cancelled"])
def test_overview_wait_renders_fresh_frames_before_resuming_physics(cooperative, failure):
    """Actual frame waits must run with updates enabled, guides restored and physical time held."""
    from interface.isaac.isaac_camera_display import drive_updates_async
    timeline, viewport = Timeline(), Viewport()
    settings = TrackedSettings({"/rtx/rendermode": "RaytracedLighting", "/renderer/multiGpu/enabled": True})
    original_settings = dict(settings)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    rendered = []

    async def frames(count):
        """Only report a frame after the restored renderer has permission to produce it."""
        # The first notification can describe the existing frame; require two additional frames.
        for _ in range(count - 1):
            assert viewport.updates_enabled and not viewport.freeze_frame
            assert not timeline.playing and not timeline.automatic
            assert settings == original_settings
            assert viewport.camera_path == "/Overview" and viewport.render_product_path == "/OverviewRender"
            assert viewport.get_texture_resolution() == (800, 600)
            await asyncio.sleep(0)
            if failure == "cancelled":
                raise asyncio.CancelledError()
            if failure == "frame":
                raise RuntimeError("frame failed")
            rendered.append(1)

    viewport.wait_for_rendered_frames = frames

    def operation():
        """Restore complete settings before frame production, then let guard cleanup recheck them."""
        with pause_physics_for_rendering(timeline=timeline, viewport=viewport, settings=settings,
                                        snapshot=lambda: {"pose": [1, 2, 3]}) as paused:
            settings.set("/rtx/rendermode", "PathTracing")
            settings.set("/renderer/multiGpu/enabled", False)
            settings.set("/rtx/pathtracing/spp", 128)
            viewport.camera_path, viewport.render_product_path = "/OtherCamera", "/OtherProduct"
            viewport.set_texture_resolution((1920, 1080))
            yield from paused.refresh_overview_steps()

    def run():
        """Drive the same operation through either supported execution route."""
        if cooperative:
            return loop.run_until_complete(drive_updates_async(operation(), lambda: asyncio.sleep(0)))
        return drive_updates(operation(), lambda: loop.run_until_complete(asyncio.sleep(0)))

    try:
        if failure:
            expected_error = asyncio.CancelledError if failure == "cancelled" else RuntimeError
            with pytest.raises(expected_error):
                run()
            assert not timeline.playing
        else:
            run()
            assert len(rendered) >= 2 and timeline.playing
        assert viewport.updates_enabled and not viewport.freeze_frame
        assert settings == original_settings
        assert settings.writes.count(("/rtx/rendermode", "RaytracedLighting")) == 1
        assert settings.writes.count(("/rtx/pathtracing/spp", None)) == 1
        assert timeline.time == 12.3
    finally:
        loop.close()
        asyncio.set_event_loop(None)


@pytest.mark.parametrize("playing,automatic", [(True, True), (False, False)])
def test_freeze_restores_overview_settings_and_original_timeline(playing, automatic):
    timeline, viewport = Timeline(playing, automatic), Viewport()
    settings = Settings({"/rtx/rendermode": "RaytracedLighting"})
    before = dict(settings)
    def update():
        assert not timeline.playing and not timeline.automatic
        assert viewport.camera_path == "/Overview"
    with pause_physics_for_rendering(timeline=timeline, viewport=viewport, settings=settings,
                        snapshot=lambda: {"pose": [1, 2, 3]}, render_update=update):
        assert not timeline.playing and not timeline.automatic
        viewport.camera_path, viewport.render_product_path = "/InspectorCamera", "/FactoryRender"
        viewport.set_texture_resolution((1920, 1080))
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", 128)
    assert settings == before
    assert viewport.render_product_path == "/OverviewRender"
    assert viewport.get_texture_resolution() == (800, 600)
    assert timeline.playing == playing and timeline.automatic == automatic

@pytest.mark.parametrize("failure", ["exception", "pose", "time"])
def test_capture_failure_restores_display_but_never_resumes(failure):
    timeline, viewport, settings = Timeline(), Viewport(), Settings()
    physical = [35.0]
    with pytest.raises(RuntimeError):
        with pause_physics_for_rendering(timeline=timeline, viewport=viewport, settings=settings,
                            snapshot=lambda: {"pose": list(physical)}, render_update=lambda: None):
            viewport.camera_path = "/InspectorCamera"
            if failure == "exception": raise RuntimeError("bad PNG")
            if failure == "pose": physical[0] = 34.0
            if failure == "time": timeline.time += .02
    assert viewport.camera_path == "/Overview"
    assert not timeline.playing
    if failure == "pose": assert physical[0] == 34.0  # No hidden teleport/rewind.


@pytest.fixture
def usd_scene():
    pytest.importorskip("pxr", reason="USD is required to validate actual camera composition")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/World")
    parent.AddTranslateOp().Set((100, 200, 300))
    body = UsdGeom.Xform.Define(stage, "/World/Inspector")
    body.AddTranslateOp().Set((36, 0, 0))
    camera = UsdGeom.Camera.Define(stage, "/World/Inspector/Camera")
    camera.AddTranslateOp().Set((.85, 0, .08))
    camera.AddRotateYOp().Set(90)
    camera.GetFocalLengthAttr().Set(24)
    camera.GetHorizontalApertureAttr().Set(20.955)
    UsdGeom.Scope.Define(stage, "/World/FlightVisuals")
    UsdGeom.BasisCurves.Define(stage, "/World/FlightVisuals/InspectorTrail")
    UsdGeom.BasisCurves.Define(stage, "/World/FlightVisuals/CameraRay")
    return stage, body, camera

def test_camera_follows_translation_and_rotation_without_writing_body(usd_scene):
    from pxr import UsdGeom
    stage, body, source = usd_scene
    scene = {"inspection_camera_prim": str(source.GetPath()), "inspector_prim": str(body.GetPath())}
    before = stage.GetRootLayer().ExportToString()
    capture = CaptureCamera(stage, scene)
    first = np.asarray(capture.sync_from_body_pose([10, 20, 30, 0, 0, 0, 1]))
    rotated = np.asarray(capture.sync_from_body_pose([-20, 5, 8, 0, 0, np.sqrt(.5), np.sqrt(.5)]))
    np.testing.assert_allclose(first[3, :3], [10.85, 20, 30.08], atol=1e-6)
    np.testing.assert_allclose(rotated[3, :3], [-20, 5.85, 8.08], atol=1e-6)
    # Camera -Z looks along body -X, which turns toward world -Y here.
    np.testing.assert_allclose(np.array([0, 0, -1]) @ rotated[:3, :3], [0, -1, 0], atol=1e-6)
    assert capture.camera.GetFocalLengthAttr().Get() == source.GetFocalLengthAttr().Get()
    assert capture.camera.GetHorizontalApertureAttr().Get() == source.GetHorizontalApertureAttr().Get()
    assert stage.GetRootLayer().ExportToString() == before
    np.testing.assert_allclose(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(body.GetPrim()))[3,:3], [136, 200, 300])
    capture.validate_rendered_view(SimpleNamespace(camera_path=capture.path, transform=rotated))
    with pytest.raises(RuntimeError, match="Rendered sensor view"):
        capture.validate_rendered_view(SimpleNamespace(camera_path=capture.path, transform=first))
    path = capture.path
    capture.close()
    assert not stage.GetPrimAtPath(path)
    assert stage.GetRootLayer().ExportToString() == before

def test_capture_does_not_switch_live_authoring_layer(usd_scene):
    from pxr import Tf, Usd
    stage, body, source = usd_scene
    changes = []
    listener = Tf.Notice.Register(Usd.Notice.StageEditTargetChanged,
                                 lambda notice, sender: changes.append(sender), stage)
    target = stage.GetEditTarget()
    root = stage.GetRootLayer().ExportToString()
    try:
        capture = CaptureCamera(stage, {"inspection_camera_prim": str(source.GetPath()),
                                        "inspector_prim": str(body.GetPath())})
        for x in (10, 20):
            capture.sync_from_body_pose([x, 2, 3, 0, 0, 0, 1])
            with hide_flight_guides(stage):
                assert stage.GetEditTarget() == target
        capture.close()
        assert changes == []
        assert stage.GetRootLayer().ExportToString() == root
    finally:
        listener.Revoke()

@pytest.mark.parametrize("bad", [[0]*7, [1]*6, [1,2,3,0,0,float('nan'),1]])
def test_camera_rejects_invalid_physx_pose(usd_scene, bad):
    from pxr import Gf
    with pytest.raises(ValueError): build_usd_camera_world_matrix(bad, Gf.Matrix4d(1))

@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("initial", [None, "inherited", "invisible"])
def test_training_images_hide_guides_and_restore_exact_stage(usd_scene, initial, fail):
    from pxr import Usd, UsdGeom
    stage, body, source = usd_scene
    guides = UsdGeom.Imageable(stage.GetPrimAtPath("/World/FlightVisuals"))
    if initial:
        with Usd.EditContext(stage, stage.GetSessionLayer()): guides.GetVisibilityAttr().Set(initial)
    root_before = stage.GetRootLayer().ExportToString()
    old = guides.GetVisibilityAttr().Get()
    def pair():
        with hide_flight_guides(stage):
            for path in ("/World/FlightVisuals/InspectorTrail", "/World/FlightVisuals/CameraRay"):
                assert UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility() == "invisible"
            assert UsdGeom.Imageable(body.GetPrim()).ComputeVisibility() == "inherited"
            if fail: raise RuntimeError("writer failed")
    if fail:
        with pytest.raises(RuntimeError, match="writer failed"): pair()
    else: pair()
    assert guides.GetVisibilityAttr().Get() == old
    assert stage.GetRootLayer().ExportToString() == root_before
    spec = stage.GetSessionLayer().GetAttributeAtPath(guides.GetVisibilityAttr().GetPath())
    assert (spec is not None) == (initial is not None)

def test_only_delivered_frames_release_readiness_and_cancel_is_respected():
    loop = asyncio.new_event_loop();asyncio.set_event_loop(loop)
    callbacks=[]
    class View:
        async def wait_for_rendered_frames(self, count):
            future = loop.create_future();callbacks.append(lambda: future.set_result(True))
            return await future
    updates=[]
    def update():
        loop.run_until_complete(asyncio.sleep(0));updates.append(1)
        if len(updates) == 4: callbacks.pop()()
    try:
        assert drive_updates(wait_for_viewport_frames_steps(View()), update)
        assert len(updates) >= 4
        assert drive_updates(wait_for_viewport_frames_steps(View(), keep_waiting=lambda: False), update) is False
        loop.run_until_complete(asyncio.sleep(0))
    finally: loop.close();asyncio.set_event_loop(None)

def test_overview_suspends_updates_and_restores_camera_during_capture_failure():
    """Validate update flags and camera restoration without claiming a mock proves retained video pixels."""
    from tests.helpers import Timeline, Viewport, Settings
    timeline, overview, settings = Timeline(), Viewport(), Settings()
    before = (overview.camera_path, overview.render_product_path, overview.get_texture_resolution())
    updates=[]
    def render():
        updates.append((overview.camera_path, overview.updates_enabled, timeline.is_playing()))
    with pytest.raises(RuntimeError, match="writer"):
        with pause_physics_for_rendering(timeline=timeline, viewport=overview, settings=settings,
                            snapshot=lambda:{"pose":np.array([1,2,3])}, render_update=render):
            assert not overview.updates_enabled and overview.freeze_frame
            settings.set('/rtx/rendermode','PathTracing')
            render()
            raise RuntimeError('writer')
    assert before == (overview.camera_path, overview.render_product_path, overview.get_texture_resolution())
    assert overview.updates_enabled and not overview.freeze_frame
    assert not timeline.is_playing()
    assert settings.get('/rtx/rendermode') is None
    assert all(camera == before[0] and not enabled and not playing for camera,enabled,playing in updates)


@pytest.mark.parametrize("initial_mode", [None, "PathTracing", "RaytracedLighting"])
@pytest.mark.parametrize("failure", [None, "capture", "closed"])
def test_display_restore_preserves_original_mode_on_all_exits(initial_mode, failure):
    """Restore absent/non-RT/original settings on success, renderer error or generator cancellation."""
    timeline, viewport = Timeline(), Viewport()
    settings = TrackedSettings({} if initial_mode is None else {"/rtx/rendermode": initial_mode})
    before = dict(settings)

    def operation():
        """Suspend midway through capture so close() exercises unconditional guard cleanup."""
        with pause_physics_for_rendering(timeline=timeline, viewport=viewport, settings=settings,
                                        snapshot=lambda: {"pose": [1, 2, 3]}) as paused:
            assert paused.physical_snapshot == {"pose": [1, 2, 3]}
            settings.set("/rtx/rendermode", "CaptureRenderer")
            settings.set("/rtx/pathtracing/totalSpp", 128)
            yield
            if failure == "capture":
                raise RuntimeError("capture failed")
            paused.restore_display()

    steps = operation()
    next(steps)
    if failure == "closed":
        steps.close()
    elif failure == "capture":
        with pytest.raises(RuntimeError, match="capture failed"):
            next(steps)
    else:
        with pytest.raises(StopIteration):
            next(steps)
    assert settings == before
    assert settings.writes.count(("/rtx/rendermode", initial_mode)) == 1
    assert settings.writes.count(("/rtx/pathtracing/totalSpp", None)) == 1
    assert viewport.updates_enabled and not viewport.freeze_frame
    assert timeline.playing == (failure is None)
    assert timeline.time == 12.3


def test_cleanup_repairs_changes_after_early_restoration():
    """The shared restore entry rechecks actual values, rather than skipping cleanup with a restored flag."""
    timeline, viewport = Timeline(), Viewport()
    settings = TrackedSettings({"/rtx/rendermode": "RaytracedLighting"})
    with pause_physics_for_rendering(timeline=timeline, viewport=viewport, settings=settings,
                                    snapshot=lambda: {"pose": [1, 2, 3]}) as paused:
        settings.set("/rtx/rendermode", "PathTracing")
        paused.restore_display()
        settings.set("/rtx/rendermode", "ChangedAfterWait")
    assert settings == {"/rtx/rendermode": "RaytracedLighting"}
    assert settings.writes.count(("/rtx/rendermode", "RaytracedLighting")) == 2


def test_failed_display_restore_releases_flags_but_keeps_physics_paused(monkeypatch):
    """A failed settings write must not resume physics or leave the viewport update flags captured."""
    timeline, viewport, settings = Timeline(), Viewport(), Settings()

    def fail_restore(key):
        """Simulate an engine refusing to remove a capture-only render setting."""
        raise RuntimeError("restore failed")

    with pytest.raises(RuntimeError, match="restore failed"):
        with pause_physics_for_rendering(timeline=timeline, viewport=viewport, settings=settings,
                                        snapshot=lambda: {"pose": [1, 2, 3]}):
            settings.set("/rtx/rendermode", "PathTracing")
            monkeypatch.setattr(settings, "destroy_item", fail_restore)
    assert not timeline.playing and not timeline.automatic
    assert viewport.updates_enabled and not viewport.freeze_frame

@pytest.mark.parametrize('failure', [None, 'exception', 'pose', 'time'])
def test_resume_refresh_is_frozen_and_fails_closed(monkeypatch, failure):
    from tests.helpers import Timeline, Viewport, Settings
    from interface.isaac import isaac_camera_display as render_session
    timeline, viewport, settings = Timeline(), Viewport(), Settings()
    physical = {'pose': [1, 2, 3]}
    calls = []
    def refresh(view, setting):
        assert timeline.is_playing() and not timeline.is_auto_updating()
        calls.append(1)
        if failure == 'exception': raise RuntimeError('sync failed')
        if failure == 'pose': physical['pose'] = [9, 2, 3]
        if failure == 'time': timeline.time += 1
    monkeypatch.setattr(render_session, '_refresh_fabric_after_resume', refresh)
    def cycle():
        with pause_physics_for_rendering(timeline=timeline, viewport=viewport, settings=settings,
                            snapshot=lambda:dict(physical), render_update=lambda:None):
            pass
    if failure:
        with pytest.raises(RuntimeError): cycle()
        assert not timeline.is_playing() and not timeline.is_auto_updating()
    else:
        cycle()
        assert timeline.is_playing() and timeline.is_auto_updating()
    assert calls == [1]


class _FakeUsdAttribute:
    def __init__(self):
        self.value = None

    def Set(self, value):
        self.value = value

def test_runtime_trail_keeps_a_valid_two_vertex_curve_after_reset():
    visualization = object.__new__(IsaacFlightVisualization)
    visualization._trail_points = deque([(1.0, 2.0, 3.0)])
    visualization._trail_counts = _FakeUsdAttribute()
    visualization._trail_positions = _FakeUsdAttribute()

    visualization._write_trail()

    assert visualization._trail_counts.value == [2]
    assert visualization._trail_positions.value == [
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0),
    ]

def test_runtime_camera_ray_uses_world_geometry_from_either_scene():
    visualization = object.__new__(IsaacFlightVisualization)
    visualization._trail_points = deque(maxlen=10)
    visualization._trail_min_spacing_m = 0.05
    visualization._trail_counts = _FakeUsdAttribute()
    visualization._trail_positions = _FakeUsdAttribute()
    visualization._ray_positions = _FakeUsdAttribute()
    visualization._ray_color = _FakeUsdAttribute()

    visualization.update(
        position_world_m=(10.0, 0.0, 0.0),
        camera_boresight_world=(-1.0, 0.0, 0.0),
        visual_target_world_m=(0.0, 0.0, 0.0),
        camera_aligned=True,
    )

    assert visualization._ray_positions.value == [
        (10.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    ]
    assert visualization._ray_color.value == [CAMERA_ALIGNED_COLOR]

def test_overview_camera_frames_the_complete_outer_sphere():
    center = (8.0, -3.0, 2.0)
    outer_range_m = 50.0

    eye, target = overview_camera_view(center, outer_range_m)

    assert target == center
    assert math.isclose(
        math.dist(eye, target),
        OVERVIEW_CAMERA_DISTANCE_SCALE * outer_range_m,
    )
    assert eye[0] > target[0]
    assert eye[1] > target[1]
    assert eye[2] > target[2]
