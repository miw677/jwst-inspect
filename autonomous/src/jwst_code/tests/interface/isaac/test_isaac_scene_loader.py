"""Tests corresponding to interface/isaac/test_isaac_scene_loader.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from interface.isaac.isaac_scene_loader import LoadedScene
from launchers.run_autonomous import DEFAULT_SCENE_USD
from pathlib import Path
import importlib.util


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
