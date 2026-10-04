"""Camera navigation and projection contracts; USD math is real, Kit widgets are doubles."""
import math
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pxr.Usd")
from pxr import Gf, Usd, UsdGeom

from interface.isaac.isaac_solar_overview import OVERVIEW_LIGHT_PATH, SolarOverview, project_label
from interface.isaac.isaac_camera_display import hide_flight_guides


@pytest.mark.parametrize("point, expected", [([0, 0, -10], (.5, .5)), ([0, 0, 1], None), ([100, 0, -1], None)])
def test_label_projection(point, expected):
    result = project_label(point, np.eye(4), horizontal_fov_rad=math.pi / 2, aspect=16 / 9)
    assert result == expected


@pytest.fixture
def overview(monkeypatch):
    stage = Usd.Stage.CreateInMemory()
    camera = UsdGeom.Camera.Define(stage, "/World/Overview")
    camera.CreateHorizontalApertureAttr(20.955)
    camera.CreateVerticalApertureAttr(15.29)
    camera.CreateFocalLengthAttr(22)
    view = SolarOverview.__new__(SolarOverview)
    view.camera, view.camera_path = camera, str(camera.GetPath())
    view.near_distance = 88
    view._closed = view._syncing_slider = False
    view._view_signature = None
    view._labels, view._frame, view._subscription = {}, None, None
    view._zoom = SimpleNamespace(set_value=lambda value: None)
    view._status = SimpleNamespace(text="")
    view._light = None
    view.scene = SimpleNamespace(
        stage=stage, target_center=np.zeros(3), solar_radius_m=8e11, local_to_inertial=Gf.Matrix4d(1),
        positions={"Sun": np.array([0., 0., -1.5e11]), "JWST": np.zeros(3)}, time_code=6913.,
        simulation_seconds=0., epoch_tdb="2026-09-19 00:00:00", update_guides=lambda *args, **kwargs: set(),
    )
    view.viewport = SimpleNamespace(camera_path=view.camera_path, updates_enabled=True,
                                    get_texture_resolution=lambda: (1920, 1080), set_active_camera=lambda path: None)
    omni, ui = ModuleType("omni"), ModuleType("omni.ui")
    omni.ui = ui
    ui.Percent = lambda value: value
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.ui", ui)
    view._create_view_light()
    return view


def test_near_far_presets_fit_orbits_and_zoom_around_pivot(overview):
    view = overview
    view.set_view("jwst")
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(view.camera.GetPrim())
    assert np.linalg.norm(matrix.ExtractTranslation()) == pytest.approx(88)
    assert str(view.camera.GetPrim().GetAttribute("omni:kit:centerOfInterest").GetTypeName()) == "vector3d"
    assert project_label([0, 0, 0], matrix, horizontal_fov_rad=.9, aspect=16 / 9) == pytest.approx((.5, .5))
    view.set_view("solar")
    view._on_frame(None)
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(view.camera.GetPrim())
    sun = view.scene.positions["Sun"]
    radius = view.scene.solar_radius_m
    hfov = 2 * math.atan(view.camera.GetHorizontalApertureAttr().Get() / (2 * view.camera.GetFocalLengthAttr().Get()))
    for direction in np.vstack((np.eye(3), -np.eye(3))):
        assert project_label(sun + direction * radius, matrix, horizontal_fov_rad=hfov, aspect=16 / 9) is not None
    view._zoom_changed(SimpleNamespace(get_value_as_float=lambda: math.log10(4e12)))
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(view.camera.GetPrim())
    assert np.linalg.norm(np.asarray(matrix.ExtractTranslation()) - sun) == pytest.approx(4e12)
    with pytest.raises(ValueError):
        view.set_view("invalid")


def test_solar_view_follows_sun_without_advancing_time_and_capture_camera_is_untouched(overview):
    view = overview
    view.set_view("solar")
    before = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(view.camera.GetPrim()))
    view.scene.positions["Sun"] += np.array([1000., -2000., 3000.])
    view._on_frame(None)
    after = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(view.camera.GetPrim()))
    np.testing.assert_allclose(after[3, :3] - before[3, :3], [1000, -2000, 3000])
    np.testing.assert_array_equal(after[:3, :3], before[:3, :3])
    assert view.scene.simulation_seconds == 0
    view.viewport.camera_path = "/Capture"
    view.scene.positions["Sun"] += 1000
    view._on_frame(None)
    np.testing.assert_array_equal(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(view.camera.GetPrim())), after)
    closed = []
    view._subscription = SimpleNamespace(unsubscribe=lambda: closed.append("subscription"))
    view._frame = SimpleNamespace(clear=lambda: closed.append("overlay"))
    view.close()
    view.close()
    assert closed == ["subscription", "overlay"]


def test_partial_overview_setup_clears_its_overlay(overview, monkeypatch):
    closed = []

    class Widget:
        def __init__(self, *args, **kwargs):
            self.model = SimpleNamespace(set_value=lambda value: None, add_value_changed_fn=lambda fn: None)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def clear(self): closed.append("overlay")

    ui = sys.modules['omni.ui']
    for name in ('ZStack', 'Placer', 'Label', 'VStack', 'HStack', 'Button', 'FloatSlider', 'Spacer', 'Rectangle'):
        setattr(ui, name, Widget)
    modules = {name: ModuleType(name) for name in ('omni.kit', 'omni.kit.app', 'omni.kit.viewport', 'omni.kit.viewport.utility')}
    sys.modules['omni'].kit = modules['omni.kit']
    modules['omni.kit'].app = modules['omni.kit.app']
    modules['omni.kit'].viewport = modules['omni.kit.viewport']
    modules['omni.kit.viewport'].utility = modules['omni.kit.viewport.utility']
    modules['omni.kit.viewport.utility'].get_active_viewport_window = lambda: SimpleNamespace(get_frame=lambda name: Widget())

    def fail(*args, **kwargs):
        raise RuntimeError('subscription failed')

    modules['omni.kit.app'].get_app = lambda: SimpleNamespace(
        get_update_event_stream=lambda: SimpleNamespace(create_subscription_to_pop=fail))
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(RuntimeError, match='subscription failed'):
        SolarOverview(overview.viewport, overview.scene, {'overview_camera_prim': overview.camera_path, 'standoff_m': 27.5})
    assert closed == ['overlay']
    assert not overview.scene.stage.GetPrimAtPath(OVERVIEW_LIGHT_PATH)


def test_native_fill_follows_view_and_is_hidden_from_capture_even_on_error(overview):
    view = overview
    stage = view.scene.stage
    sensor = UsdGeom.Camera.Define(stage, '/World/Inspector/InspectionCamera')
    sensor.CreateExposureAttr(-1.)
    view.set_view('jwst')
    view._on_frame(None)
    light_image = UsdGeom.Imageable(view._light)
    np.testing.assert_allclose(
        UsdGeom.XformCache().GetLocalToWorldTransform(view._light.GetPrim()),
        UsdGeom.XformCache().GetLocalToWorldTransform(view.camera.GetPrim()),
    )
    assert light_image.ComputeVisibility() == UsdGeom.Tokens.inherited
    with pytest.raises(RuntimeError, match='capture failed'):
        with hide_flight_guides(stage):
            assert light_image.ComputeVisibility() == UsdGeom.Tokens.invisible
            raise RuntimeError('capture failed')
    assert light_image.ComputeVisibility() == UsdGeom.Tokens.inherited
    assert sensor.GetExposureAttr().Get() == -1
    # Native edits survive ordinary updates; the view only owns the fill's direction and visibility.
    view._light.GetIntensityAttr().Set(12345)
    view.viewport.camera_path = str(sensor.GetPath())
    view._on_frame(None)
    assert light_image.ComputeVisibility() == UsdGeom.Tokens.invisible
    view.viewport.camera_path = view.camera_path
    view._on_frame(None)
    assert light_image.ComputeVisibility() == UsdGeom.Tokens.inherited
    assert view._light.GetIntensityAttr().Get() == 12345
