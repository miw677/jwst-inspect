"""Tests corresponding to interface/isaac/test_isaac_scene_loader.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from interface.isaac.isaac_scene_loader import LoadedScene
from launchers.run_autonomous import DEFAULT_SCENE_USD
from pathlib import Path
import importlib.util
import pytest


ROOT = Path(__file__).resolve().parents[3]

def test_one_static_scene_contains_physx_inspector_contract():
    scene_files = sorted((ROOT / "autonomous" / "scenes").glob("*.usd*"))
    assert scene_files == [DEFAULT_SCENE_USD]

    assert DEFAULT_SCENE_USD.suffix == ".usd"
    assert DEFAULT_SCENE_USD.read_bytes()[:8] == b"PXR-USDC"

    if importlib.util.find_spec("pxr") is None:
        return

    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(DEFAULT_SCENE_USD))
    assert stage is not None
    assert str(stage.GetDefaultPrim().GetPath()) == "/Scene"
    inspector = stage.GetPrimAtPath("/Scene/Inspector")
    assert inspector.HasAPI(UsdPhysics.RigidBodyAPI)
    assert inspector.HasAPI(UsdPhysics.MassAPI)
    target_core = stage.GetPrimAtPath("/Scene/Target/Core")
    assert target_core.HasAPI(UsdPhysics.CollisionAPI)
    assert not stage.GetPrimAtPath(
        "/Scene/FlightGuides/KeepOutRing"
    ).IsValid()
    assert not stage.GetPrimAtPath(
        "/Scene/FlightGuides/StandoffRing"
    ).IsValid()
    for name in ("KeepOutSphere", "StandoffSphere"):
        guide = stage.GetPrimAtPath(f"/Scene/FlightGuides/{name}")
        assert guide.IsValid()
        assert guide.GetTypeName() == "BasisCurves"
        assert list(guide.GetAttribute("curveVertexCounts").Get()) == [64, 64, 64]
    assert all(
        attribute.GetNumTimeSamples() == 0
        for prim in stage.TraverseAll()
        for attribute in prim.GetAttributes()
    )

def test_loaded_scene_exposes_one_common_provenance_contract():
    loaded = LoadedScene(
        scene_source="simple",
        source_usd=str(DEFAULT_SCENE_USD),
        mission=FreeFlyerConfig(),
        mission_origin_m=(0.0, 0.0, 0.0),
        visual_target_center_m=(0.0, 0.0, 0.0),
    )

    metadata = loaded.as_metadata()
    assert metadata["scene_source"] == "simple"
    assert metadata["inspection_camera_prim"].endswith(
        "/Inspector/InspectionCamera"
    )
    assert metadata["mission_origin_m"] == [0.0, 0.0, 0.0]
    assert metadata["visual_target_center_m"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("mode", ["jwst", "jwst_eval", "roman", "solar"])
@pytest.mark.parametrize("regional_enabled", [False, True])
def test_group1_does_not_read_simple_scene(tmp_path, monkeypatch, mode, regional_enabled):
    """A valid Group 1 selection must not depend on a missing Simple file."""
    from interface.group1.group1_adapter import Group1SceneSpec
    from interface.isaac import isaac_scene_loader as loader

    expected = Group1SceneSpec("solar_scene.usda", loader.MOUNT_PRIM, (0., 0., 0.), 20., 30., 45., 25., 25.)
    calls = []

    def mount(stage, *, source_usd_path, scene_mode):
        calls.append((source_usd_path, scene_mode))
        return expected

    monkeypatch.setattr(loader, "mount_group1_scene", mount)
    monkeypatch.setattr(loader, "configure_inspector", lambda *args: None)
    from interface.group1 import group1_survey
    from types import SimpleNamespace
    survey_calls = []
    def survey(stage, mount, origin, *, scene_mode, inspection_mode="total_nbv",
               enable_region_inspection=False, standoff_m=None):
        assert scene_mode == mode
        assert inspection_mode == "total_nbv"
        survey_calls.append(enable_region_inspection)
        if enable_region_inspection:
            assert standoff_m == 30.0  # Mounted scene radius, not the incoming mission default of 25 m.
        else:
            assert standoff_m is None
        return SimpleNamespace(provenance={"target": "roman" if mode == "roman" else "jwst"})
    monkeypatch.setattr(group1_survey, "read_surface_survey", survey)
    result = loader.load_scene(object(), scene_source="group1", simple_scene_usd_path=tmp_path / "absent.usd",
                               group1_scene_usd_path="solar_scene.usda", target_usd_path=None,
                               mission=FreeFlyerConfig(), group1_scene_mode=mode,
                               enable_region_inspection=regional_enabled)
    assert calls == [("solar_scene.usda", mode)]
    assert result.inspector_prim == loader.INSPECTOR_PRIM
    assert result.mission.standoff_m == 30.0
    assert result.as_metadata()["group1_scene_mode"] == mode
    assert survey_calls == [False]  # Loading Total never builds the exterior sample population.
    if regional_enabled and mode != "roman":
        assert result.regional_geometry_factory() is not None
        assert survey_calls == [False, True]
    else:
        assert result.regional_geometry_factory is None


@pytest.mark.parametrize("mode", ["jwst", "jwst_eval", "roman", "solar"])
def test_only_published_compositions_record_their_pins(monkeypatch, mode):
    """The evaluation mode records the published version it reads in place; snapshot modes keep their metadata keys."""
    from types import SimpleNamespace
    from interface.group1 import group1_survey
    from interface.group1.group1_adapter import GROUP1_SCENE_FILES, Group1SceneSpec
    from interface.isaac import isaac_scene_loader as loader
    from interface.runtime_assets import published_assets_metadata, runtime_assets_metadata

    entry = str(GROUP1_SCENE_FILES[mode])
    spec = Group1SceneSpec(entry, loader.MOUNT_PRIM, (0., 0., 0.), 20., 30., 45., 25., 25.)
    monkeypatch.setattr(loader, "mount_group1_scene", lambda stage, *, source_usd_path, scene_mode: spec)
    monkeypatch.setattr(loader, "configure_inspector", lambda *args: None)
    monkeypatch.setattr(group1_survey, "read_surface_survey", lambda *args, **kwargs: SimpleNamespace(provenance={}))
    result = loader.load_scene(object(), scene_source="group1", simple_scene_usd_path="absent.usd",
                               group1_scene_usd_path="", target_usd_path=None, mission=FreeFlyerConfig(),
                               group1_scene_mode=mode)
    contract = result.as_metadata()["source_contract"]
    assert contract["runtime_assets"] == runtime_assets_metadata()
    if mode == "jwst_eval":
        assert list(contract)[-2:] == ["runtime_assets", "published_assets"]
        assert contract["published_assets"] == published_assets_metadata(("jwst_v3",))
    else:
        assert list(contract)[-3:] == ["inspector", "surface_survey", "runtime_assets"]


@pytest.mark.parametrize("pins", ["missing", "malformed"])
def test_snapshot_modes_never_read_the_published_pins(monkeypatch, tmp_path, pins):
    """jwst, roman and solar import, name no published version and record their source contract with the pin document missing or broken; jwst_eval refuses."""
    import importlib
    from types import SimpleNamespace
    from interface import runtime_assets
    from interface.group1 import asset_baseline, group1_survey
    from interface.group1.group1_adapter import GROUP1_SCENE_FILES, Group1SceneSpec
    from interface.isaac import isaac_scene_loader as loader

    broken = tmp_path / "published_assets.json"
    if pins == "malformed":
        broken.write_text('{"schema": "jwst-published-assets-v1", "entries": {}}', encoding="utf-8")
    monkeypatch.setattr(runtime_assets, "PUBLISHED_PATH", broken)
    try:
        importlib.reload(group1_survey)
        monkeypatch.setattr(loader, "configure_inspector", lambda *args: None)
        monkeypatch.setattr(group1_survey, "read_surface_survey", lambda *args, **kwargs: SimpleNamespace(provenance={}))
        for mode in ("jwst", "roman", "solar"):
            assert asset_baseline.published_scene_assets(GROUP1_SCENE_FILES[mode]) == ()
            spec = Group1SceneSpec(str(GROUP1_SCENE_FILES[mode]), loader.MOUNT_PRIM, (0., 0., 0.), 20., 30., 45., 25., 25.)
            monkeypatch.setattr(loader, "mount_group1_scene", lambda stage, *, source_usd_path, scene_mode, spec=spec: spec)
            result = loader.load_scene(object(), scene_source="group1", simple_scene_usd_path="absent.usd",
                                       group1_scene_usd_path="", target_usd_path=None, mission=FreeFlyerConfig(),
                                       group1_scene_mode=mode)
            contract = result.as_metadata()["source_contract"]
            assert "published_assets" not in contract and contract["runtime_assets"] == runtime_assets.runtime_assets_metadata()
            registry = group1_survey.ROMAN_REGISTRY if mode == "roman" else group1_survey.REGION_REGISTRY
            if Path(registry).is_file():
                assert group1_survey._read_region_contract(mode)[1]["asset"] == (group1_survey.ROMAN_ASSET if mode == "roman" else group1_survey.JWST_ASSET)
        with pytest.raises((FileNotFoundError, ValueError)):
            asset_baseline.published_scene_assets(GROUP1_SCENE_FILES["jwst_eval"])
    finally:
        monkeypatch.undo()
        importlib.reload(group1_survey)


def test_group1_wrappers_preserve_single_body_and_solar_background():
    """Inspect real USD composition without requiring the workstation's published JWST dependency."""
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from interface.group1.group1_adapter import DEFAULT_GROUP1_SCENE_USD

    # Remove only the unavailable external target reference in this in-memory test layer.
    source_layer = Sdf.Layer.FindOrOpen(str(DEFAULT_GROUP1_SCENE_USD))
    layer = Sdf.Layer.CreateAnonymous("group1_test.usda")
    layer.TransferContent(source_layer)
    world = layer.GetPrimAtPath("/World")
    world.referenceList.ClearEdits()
    for path, asset_name in [("/World/Inspector", "inspector.usda"),
                             ("/World/SpaceBackground", "solar_system.usda")]:
        spec = layer.GetPrimAtPath(path)
        refs = spec.referenceList.GetAddedOrExplicitItems()
        spec.referenceList.explicitItems = [Sdf.Reference(str(DEFAULT_GROUP1_SCENE_USD.parent / asset_name), refs[0].primPath)]
    scene = Usd.Stage.Open(layer)
    inspector = scene.GetPrimAtPath("/World/Inspector")
    visual = scene.GetPrimAtPath("/World/Inspector/Visual")
    assert inspector.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(inspector).GetMassAttr().Get() == 0.0  # Runtime profile owns the mass.
    assert sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in scene.Traverse()) == 1
    assert not scene.GetPrimAtPath("/World/Environment").IsActive()
    assert not scene.GetPrimAtPath("/World/Inspector/Visual/PhysicsJoints").IsActive()
    assert not scene.GetPrimAtPath("/World/Inspector/Visual/Studio")

    radii = {"Sun": 695700000., "Earth": 6371000., "Moon": 1737400., "Mercury": 2439700.,
             "Venus": 6051800., "Mars": 3389500., "Jupiter": 69911000.}
    for name, radius in radii.items():
        sphere = UsdGeom.Sphere(scene.GetPrimAtPath(f"/World/SpaceBackground/Bodies/{name}"))
        assert sphere.GetRadiusAttr().Get() == radius
        assert not sphere.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert not any(a.GetNumTimeSamples() for p in scene.Traverse() for a in p.GetAttributes())


@pytest.mark.parametrize("source_units, source_axis, stage_units, stage_axis", [
    (0.01, "Z", 1.0, "Z"), (1.0, "Y", 1.0, "Z"),
    (1.0, "Z", 0.01, "Z"), (1.0, "Z", 1.0, "Y"),
])
def test_group1_rejects_incompatible_coordinates_before_mount(
    tmp_path, source_units, source_axis, stage_units, stage_axis,
):
    """Prevent metre/centimetre or axis mismatches from silently changing the flight scene."""
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom
    from interface.group1.group1_adapter import mount_group1_scene

    source = tmp_path / "scene.usda"
    source.write_text(f'#usda 1.0\n( metersPerUnit = {source_units}\n upAxis = "{source_axis}" )\n')
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, stage_units)
    UsdGeom.SetStageUpAxis(stage, stage_axis)
    with pytest.raises(ValueError, match="metres|metersPerUnit"):
        mount_group1_scene(stage, source_usd_path=source)
    assert not stage.GetPrimAtPath("/World/envs/env_0")
