"""Real USD transform tests plus renderer boundaries; no GPU is needed."""
import asyncio
from contextlib import contextmanager
import json
from types import SimpleNamespace

import numpy as np
import pytest

from interface_group2.group2_camera import CaptureCamera, clean_sensor_view, camera_world_matrix
from autonomous.simulator.render_session import frozen_capture, wait_for_viewport_frames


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
    first = np.asarray(capture.sync([10, 20, 30, 0, 0, 0, 1]))
    rotated = np.asarray(capture.sync([-20, 5, 8, 0, 0, np.sqrt(.5), np.sqrt(.5)]))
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
            capture.sync([x, 2, 3, 0, 0, 0, 1])
            with clean_sensor_view(stage):
                assert stage.GetEditTarget() == target
        capture.close()
        assert changes == []
        assert stage.GetRootLayer().ExportToString() == root
    finally:
        listener.Revoke()


@pytest.mark.parametrize("bad", [[0]*7, [1]*6, [1,2,3,0,0,float('nan'),1]])
def test_camera_rejects_invalid_physx_pose(usd_scene, bad):
    from pxr import Gf
    with pytest.raises(ValueError): camera_world_matrix(bad, Gf.Matrix4d(1))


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
        with clean_sensor_view(stage):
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
        assert wait_for_viewport_frames(View(),update)
        assert len(updates) >= 4
        assert wait_for_viewport_frames(View(),update,keep_waiting=lambda:False) is False
        loop.run_until_complete(asyncio.sleep(0))
    finally: loop.close();asyncio.set_event_loop(None)


def test_overview_holds_its_camera_and_pixels_during_capture_failure():
    from test_group2_live import Timeline, Viewport, Settings
    timeline, overview, settings = Timeline(), Viewport(), Settings()
    before = (overview.camera_path, overview.render_product_path, overview.get_texture_resolution())
    updates=[]
    def render():
        updates.append((overview.camera_path, overview.updates_enabled, timeline.is_playing()))
    with pytest.raises(RuntimeError, match="writer"):
        with frozen_capture(timeline=timeline, viewport=overview, settings=settings,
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


@pytest.mark.parametrize('failure', [None, 'exception', 'pose', 'time'])
def test_resume_refresh_is_frozen_and_fails_closed(monkeypatch, failure):
    from test_group2_live import Timeline, Viewport, Settings
    from autonomous.simulator import render_session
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
        with frozen_capture(timeline=timeline, viewport=viewport, settings=settings,
                            snapshot=lambda:dict(physical), render_update=lambda:None):
            pass
    if failure:
        with pytest.raises(RuntimeError): cycle()
        assert not timeline.is_playing() and not timeline.is_auto_updating()
    else:
        cycle()
        assert timeline.is_playing() and timeline.is_auto_updating()
    assert calls == [1]


@pytest.mark.parametrize('cancel', [False,True])
def test_runner_warmup_freezes_physics_and_publishes_readiness(monkeypatch,cancel):
    import sys
    from types import ModuleType
    from test_group2_live import Timeline, Viewport, Settings
    from autonomous.run_autonomous import _warmup_overview
    # Overview readiness must work without loading the optional Factory adapter.
    monkeypatch.setitem(sys.modules, 'interface_group2.group2_capture', None)
    loop=asyncio.new_event_loop();asyncio.set_event_loop(loop)
    timeline,view,settings=Timeline(),Viewport(),Settings()
    updates=[]
    def update():
        assert not timeline.is_playing() and not timeline.is_auto_updating()
        assert view.updates_enabled
        updates.append(1);loop.run_until_complete(asyncio.sleep(0))
    modules={name:ModuleType(name) for name in ('omni','omni.kit','omni.kit.app','omni.timeline','carb')}
    modules['omni'].kit=modules['omni.kit'];modules['omni.kit'].app=modules['omni.kit.app']
    modules['omni'].timeline=modules['omni.timeline']
    modules['omni.kit.app'].get_app=lambda:SimpleNamespace(update=update)
    modules['omni.timeline'].get_timeline_interface=lambda:timeline
    modules['carb'].settings=SimpleNamespace(get_settings=lambda:settings)
    for name,module in modules.items():monkeypatch.setitem(sys.modules,name,module)
    states=[]
    environment=SimpleNamespace(get_capture_snapshot=lambda:{'pose':[1,2,3],'physics_step':7})
    recorder=SimpleNamespace(update_runtime=lambda **kw:states.append(kw))
    control=SimpleNamespace(command=lambda:'stop' if cancel else 'pause')
    try:
        assert _warmup_overview(view,environment,recorder,control) is not cancel
        assert states[0]['viewport_ready'] is False
        assert states[-1]['viewport_ready'] is not cancel
        assert states[-1]['viewport_state'] == ('stopped' if cancel else 'ready')
        assert timeline.is_playing() and timeline.is_auto_updating()
        loop.run_until_complete(asyncio.sleep(0))
    finally:loop.close();asyncio.set_event_loop(None)
