"""Native USD coordinate/visibility checks; no Isaac renderer or workstation assets are required."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pxr.Usd")
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from interface.group1.group1_solar_system import BODY_PATHS, SOLAR_GUIDES_PATH, SolarSystemScene
from interface.isaac.isaac_camera_display import hide_flight_guides
from tests.interface.group1.test_solar_reference_paths import make_reference


SCENES = Path(__file__).resolve().parents[3] / "interface/group1/group1_scene"


@pytest.fixture
def solar(tmp_path):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/FlightVisuals")
    background = UsdGeom.Xform.Define(stage, "/World/Group1/SpaceBackground")
    background.GetPrim().GetReferences().AddReference(str(SCENES / "solar_system.usda"))
    manifest, _ = make_reference(tmp_path)
    return SolarSystemScene(stage, str(background.GetPath()), target_center_m=[0, 0, 0], manifest_path=manifest)


def test_v3_paths_do_not_import_another_simulator_or_controller(solar):
    assert len(solar._curves) == 12
    for prim in solar.stage.Traverse():
        assert not prim.IsA(UsdPhysics.Scene) and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    # The main stage gets only the current sample; Isaac's frames cannot run the ephemeris 21600x faster.
    assert not any(a.GetNumTimeSamples() for p in solar.stage.Traverse() for a in p.GetAttributes())


def test_epoch_matches_verified_background_and_keeps_physical_sizes(solar):
    # Independent source-space distance survives the fixed rigid coordinate transform.
    expected = np.linalg.norm(solar.reference.position('Earth', solar.epoch_et)
                              - solar.reference.position('JWST', solar.epoch_et))
    assert np.linalg.norm(solar.positions['Earth']) == pytest.approx(expected)
    assert solar.positions['Sun'][2] < 0
    assert solar.metadata()["body_names"] == list(BODY_PATHS)
    assert solar.stage.GetPrimAtPath(solar.background_path + "/Bodies/Earth").GetAttribute("radius").Get() == 6371000


def test_orbital_time_changes_translation_but_not_local_axes_or_physics(solar):
    inspector = UsdGeom.Xform.Define(solar.stage, "/World/Inspector")
    UsdPhysics.RigidBodyAPI.Apply(inspector.GetPrim())
    inspector.AddTranslateOp().Set((35, 2, 3))
    target = UsdGeom.Xform.Define(solar.stage, "/World/JWST")
    target.AddRotateXYZOp().Set((0, 0, 0))
    before = [UsdGeom.XformCache().GetLocalToWorldTransform(p.GetPrim()) for p in (inspector, target)]
    axes = np.asarray(solar.local_to_inertial)[:3, :3].copy()
    origin = np.asarray(solar.local_to_inertial.ExtractTranslation()).copy()
    solar.update(800)
    assert solar.time_code == pytest.approx(solar.epoch_et + 800)
    assert np.linalg.norm(np.asarray(solar.local_to_inertial.ExtractTranslation()) - origin) > 1_000
    solar.update(86400)
    np.testing.assert_array_equal(np.asarray(solar.local_to_inertial)[:3, :3], axes)
    np.testing.assert_array_equal(solar.positions["JWST"], [0, 0, 0])
    assert [UsdGeom.XformCache().GetLocalToWorldTransform(p.GetPrim()) for p in (inspector, target)] == before
    solar.update(0)
    np.testing.assert_allclose(solar.local_to_inertial.ExtractTranslation(), origin)
    for time in (-1, float("nan"), float("inf"), 1e12):
        with pytest.raises(ValueError, match="ephemeris"):
            solar.update(time)


def test_orbit_guides_hide_near_jwst_and_stay_out_of_capture(solar):
    root = UsdGeom.Imageable(solar.stage.GetPrimAtPath(SOLAR_GUIDES_PATH))
    assert solar.update_guides([60, 0, 0], vertical_fov_rad=.5, height_px=1080) == set()
    assert root.ComputeVisibility() == UsdGeom.Tokens.invisible
    eye = [0, 0, 4e12]
    assert "JWST" in solar.update_guides(eye, vertical_fov_rad=.5, height_px=1080)
    assert root.ComputeVisibility() == UsdGeom.Tokens.inherited
    with hide_flight_guides(solar.stage):
        solar.update_guides(eye, vertical_fov_rad=.5, height_px=1080)
        assert root.ComputeVisibility() == UsdGeom.Tokens.invisible
    assert root.ComputeVisibility() == UsdGeom.Tokens.inherited
    marker = solar.stage.GetPrimAtPath(SOLAR_GUIDES_PATH + "/Markers/JWST")
    assert not marker.HasAPI(UsdPhysics.CollisionAPI)


def test_overview_brightness_is_separate_from_inspection_exposure():
    stage = Usd.Stage.Open(str(SCENES / "solar_scene.usda"), load=Usd.Stage.LoadNone)
    for path, exposure in (("/World/OverviewCamera", 1), ("/World/Inspector/InspectionCamera", -1)):
        camera = UsdGeom.Camera(stage.GetPrimAtPath(path))
        assert camera.GetExposureAttr().Get() == exposure
        assert camera.GetPrim().GetAttribute("exposure:time").Get() == pytest.approx(.005 if "Inspector" in path else .004)
        assert camera.GetPrim().GetAttribute("exposure:fStop").Get() == 8
