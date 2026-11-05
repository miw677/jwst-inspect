"""The rasterized arm's scene reading behaves as UsdGeom, UsdShade and UsdUVTexture declare on stages and images with known answers."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from programs import nvdiffrast_capture as nvdr


def _preview(stage: Usd.Stage, path: str, rgb: tuple[float, float, float]) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _stage(tmp_path: Path, *, rotate_deg: float = 0.0, scale: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[Usd.Stage, UsdGeom.Mesh]:
    """A tilted two-face strip under one distant light, its authored normals perpendicular to its faces in local space."""
    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    xform = UsdGeom.Xform.Define(stage, "/World/Part")
    xform.AddRotateZOp().Set(rotate_deg)
    xform.AddScaleOp().Set(Gf.Vec3f(*scale))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Part/Geom")
    # a strip tilted out of the xy plane, so its normal has a component the non-uniform scale distorts
    points = [(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 1), (2, 0, 0), (2, 1, 1)]
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([4, 4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 5, 2])
    local = np.cross(np.subtract(points[1], points[0]), np.subtract(points[3], points[0])).astype(float)
    local /= np.linalg.norm(local)
    mesh.CreateNormalsAttr([Gf.Vec3f(*local)] * 6)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr().Set(1.0)
    return stage, mesh


def test_authored_normals_follow_the_transformed_surface(tmp_path: Path) -> None:
    stage, _ = _stage(tmp_path, rotate_deg=35.0, scale=(1.0, 3.0, 0.5))
    stage.GetRootLayer().Save()
    scene = nvdr.extract(Path(stage.GetRootLayer().realPath))
    corners = scene["positions"].astype(np.float64)
    geometric = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    geometric /= np.linalg.norm(geometric, axis=1, keepdims=True)
    authored = scene["normals"].astype(np.float64)[:, 0]
    authored /= np.linalg.norm(authored, axis=1, keepdims=True)
    assert np.degrees(np.arccos(np.clip(np.abs((authored * geometric).sum(1)), 0, 1))).max() < 1e-3
    # the v1 product, inv(L) instead of inv(L) transposed, leaves the same normals far off the faces
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Part/Geom")), dtype=np.float64)
    local = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/World/Part/Geom")).GetNormalsAttr().Get()[0], dtype=np.float64)
    v1 = local @ np.linalg.inv(matrix[:3, :3])
    v1 /= np.linalg.norm(v1)
    assert math.degrees(math.acos(abs(float(v1 @ geometric[0])))) > 10.0


def test_geom_subset_material_shades_its_faces(tmp_path: Path) -> None:
    stage, mesh = _stage(tmp_path)
    base, panel = _preview(stage, "/World/Looks/Base", (0.2, 0.2, 0.2)), _preview(stage, "/World/Looks/Panel", (0.9, 0.6, 0.2))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(base)
    subset = UsdShade.MaterialBindingAPI(mesh.GetPrim()).CreateMaterialBindSubset("panel", [1], UsdGeom.Tokens.face)
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(panel)
    stage.GetRootLayer().Save()
    scene = nvdr.extract(Path(stage.GetRootLayer().realPath))
    by_path = {m["path"]: i for i, m in enumerate(scene["materials"])}
    assert scene["material_ids"].tolist() == [by_path["/World/Looks/Base"]] * 2 + [by_path["/World/Looks/Panel"]] * 2
    assert scene["instances"][0]["subset_materials"] == [{"subset": "/World/Part/Geom/panel", "material": "/World/Looks/Panel", "triangles": 2}]
    assert scene["materials"][by_path["/World/Looks/Panel"]]["diffuseColor"] == pytest.approx((0.9, 0.6, 0.2))


def test_material_without_preview_surface_is_refused_unless_recorded(tmp_path: Path) -> None:
    stage, mesh = _stage(tmp_path)
    material = UsdShade.Material.Define(stage, "/World/Looks/MdlOnly")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/MdlOnly/MdlSurface")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    scene = nvdr.extract(Path(stage.GetRootLayer().realPath))
    assert scene["materials"][0]["source"].startswith("fallback")
    with pytest.raises(RuntimeError, match="select the preview variant before flattening"):
        nvdr.fallback_materials(scene, "refuse")
    assert nvdr.fallback_materials(scene, "record") == {"/World/Looks/MdlOnly": 4}


def test_unbound_display_colour_is_not_a_fallback(tmp_path: Path) -> None:
    stage, _ = _stage(tmp_path)
    stage.GetRootLayer().Save()
    scene = nvdr.extract(Path(stage.GetRootLayer().realPath))
    assert scene["materials"][0]["source"] == "displayColor: no bound material"
    assert nvdr.fallback_materials(scene, "refuse") == {}


def _png(path: Path, mode: str) -> str:
    Image.new(mode, (4, 4), 128 if mode == "L" else (128,) * len(mode)).save(path, pnginfo=PngImagePlugin.PngInfo())
    return str(path)


def test_source_colour_space_follows_the_usduvtexture_rule(tmp_path: Path) -> None:
    rgb, rgba, grey = _png(tmp_path / "rgb.png", "RGB"), _png(tmp_path / "rgba.png", "RGBA"), _png(tmp_path / "grey.png", "L")
    assert nvdr.source_is_srgb("auto", rgb)[0] and nvdr.source_is_srgb("auto", rgba)[0] and nvdr.source_is_srgb(None, rgb)[0]
    assert not nvdr.source_is_srgb("auto", grey)[0]
    assert not nvdr.source_is_srgb("raw", rgb)[0] and nvdr.source_is_srgb("sRGB", grey)[0]
    assert not nvdr.source_is_srgb("auto", str(tmp_path / "missing.exr"))[0]
    linear = tmp_path / "linear.png"
    meta = PngImagePlugin.PngInfo()
    # gAMA holds the file gamma times 100000; 1.0 declares linear data
    meta.add(b"gAMA", struct.pack(">I", 100000))
    Image.new("RGB", (4, 4), (128, 128, 255)).save(linear, pnginfo=meta)
    assert nvdr.source_is_srgb("auto", str(linear)) == (False, "auto: gamma 1")


@pytest.mark.parametrize(("kind", "attrs", "area"), [
    ("Cube", {"size": 2.0}, 24.0),
    ("Sphere", {"radius": 1.5}, 4 * math.pi * 1.5**2),
    ("Cylinder", {"radius": 0.5, "height": 2.0, "axis": "Y"}, 2 * math.pi * 0.5 * 2.0 + 2 * math.pi * 0.25),
    ("Cone", {"radius": 1.0, "height": 2.0, "axis": "X"}, math.pi * 1.0 * math.sqrt(5.0) + math.pi),
    ("Capsule", {"radius": 0.5, "height": 1.0, "axis": "Z"}, 2 * math.pi * 0.5 * 1.0 + 4 * math.pi * 0.25),
    ("Plane", {"width": 2.0, "length": 3.0, "axis": "Y"}, 6.0),
])
def test_implicit_surfaces_tessellate_outward_with_their_area(tmp_path: Path, kind: str, attrs: dict, area: float) -> None:
    stage = Usd.Stage.CreateNew(str(tmp_path / "implicit.usda"))
    prim = stage.DefinePrim("/Shape", kind)
    for name, value in attrs.items():
        prim.GetAttribute(name).Set(value)
    points, counts, indices, normals = nvdr.implicit_surface(prim, 128)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    tris = np.asarray([(indices[s], indices[s + k], indices[s + k + 1]) for s, c in zip(offsets, counts, strict=True) for k in range(1, c - 1)])
    corners = points[tris]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert 0.5 * np.linalg.norm(cross, axis=1).sum() == pytest.approx(area, rel=2e-3)
    usable = np.linalg.norm(cross, axis=1) > 1e-12
    assert ((cross[usable] * normals[tris[usable]].sum(1)).sum(1) > 0).all()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)


def test_implicit_prims_reach_the_scene(tmp_path: Path) -> None:
    stage, _ = _stage(tmp_path)
    barrel = UsdGeom.Cylinder.Define(stage, "/World/Part/Barrel")
    barrel.CreateRadiusAttr(0.1)
    barrel.CreateHeightAttr(0.3)
    stage.GetRootLayer().Save()
    scene = nvdr.extract(Path(stage.GetRootLayer().realPath))
    assert scene["implicit"] == {"Cylinder": 1}
    assert [i["prim"] for i in scene["instances"]] == ["/World/Part/Geom", "/World/Part/Barrel"]


def test_corner_tangents_follow_st_and_flip_on_a_mirrored_chart() -> None:
    positions = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]], dtype=np.float64)
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), positions.shape)
    vertices = np.array([[0, 1, 2], [0, 2, 3]])
    straight = nvdr.corner_tangents(positions, normals, positions[..., :2], vertices)
    assert np.allclose(straight[..., :3], [1, 0, 0]) and np.allclose(straight[..., 3], 1.0)
    mirrored = nvdr.corner_tangents(positions, normals, np.stack([1 - positions[..., 0], positions[..., 1]], -1), vertices)
    assert np.allclose(mirrored[..., :3], [-1, 0, 0]) and np.allclose(mirrored[..., 3], -1.0)
    degenerate = nvdr.corner_tangents(positions, normals, np.zeros(positions.shape[:2] + (2,)), vertices)
    assert np.allclose(degenerate, 0.0)


def test_perturbed_normal_reads_the_tangent_frame() -> None:
    torch = pytest.importorskip("torch")
    normal = torch.tensor([[0.0, 0.0, 1.0]] * 3)
    tangent = torch.tensor([[1.0, 0.0, 0.0]] * 3)
    texel = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    out = nvdr.perturb_normal(normal, tangent, torch.tensor([1.0, 1.0, -1.0]), texel)
    assert torch.allclose(out, torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))
    assert torch.allclose(nvdr.perturb_normal(normal, torch.zeros(3, 3), torch.zeros(3), texel), normal)


def _device() -> object:
    torch = pytest.importorskip("torch")
    pytest.importorskip("nvdiffrast")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device inside a Slurm grant")
    return torch.device("cuda", 0)


def test_shadow_texel_off_the_map_occludes_nothing(tmp_path: Path) -> None:
    device = _device()
    import torch

    stage, mesh = _stage(tmp_path)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_preview(stage, "/World/Looks/Base", (0.5, 0.5, 0.5)))
    stage.GetRootLayer().Save()
    renderer = nvdr.Renderer(nvdr.extract(Path(stage.GetRootLayer().realPath)), device)
    # a map an occluder covers edge to edge, so a tap clamped back onto it would read shadowed
    shadow = {**renderer.shadow[0], "depth": torch.zeros_like(renderer.shadow[0]["depth"])}
    size = float(nvdr.SHADOW_MAP_PX)
    fx = torch.tensor([-3.0, size + 2.0, size / 2, size / 2], device=device)
    fy = torch.tensor([size / 2, size / 2, -5.0, size / 2], device=device)
    assert renderer._compare(shadow, fx, fy, torch.full_like(fx, 0.5)).tolist() == [1.0, 1.0, 1.0, 0.0]
