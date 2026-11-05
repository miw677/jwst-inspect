"""The candidate builder's asset resolution check."""

from __future__ import annotations

from pxr import Sdf, Usd, UsdShade

from dtlib import candidate


def test_a_missing_texture_is_reported_and_a_core_mdl_module_is_not(tmp_path):
    (tmp_path / "textures").mkdir()
    (tmp_path / "textures" / "present.png").write_bytes(b"\x89PNG")
    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    shader = UsdShade.Shader.Define(stage, "/World/Looks/M/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    gltf = UsdShade.Shader.Define(stage, "/World/Looks/G/Shader")
    gltf.SetSourceAsset(Sdf.AssetPath("gltf/pbr.mdl"), "mdl")
    local = UsdShade.Shader.Define(stage, "/World/Looks/L/Shader")
    local.SetSourceAsset(Sdf.AssetPath("./materials/missing_local.mdl"), "mdl")
    shader.CreateInput("present", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/present.png"))
    shader.CreateInput("absent", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/absent_normal.png"))
    stage.GetRootLayer().Save()
    missing = candidate.unresolved_assets(tmp_path / "scene.usda")
    assert missing == sorted([str(tmp_path / "materials" / "missing_local.mdl"), str(tmp_path / "textures" / "absent_normal.png")])
