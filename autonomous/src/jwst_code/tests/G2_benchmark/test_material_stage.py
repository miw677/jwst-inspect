"""Material recovery on a tiny synthetic capture: Group 1-style preview variants and Inspector MDL-only materials.

The target asset authors materialModel = {mdl, preview} in a sublayer. Like Group 1's membrane and MLI materials,
two declare a detail normal map that their MDL applies: the membrane through OmniSurface geometry_normal_image, the
tape (bound only through a per-face GeomSubset) through OmniPBR normalmap_texture at half strength. The Inspector
asset has OmniPBR/OmniSurface shaders without variants. The capture scene references both and is flattened, which
bakes only the 'mdl' variant, exactly as the real source_scene.usdc export did.
"""
import dataclasses
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

from G2_benchmark.capture import material_stage  # noqa: E402
from G2_benchmark.capture.material_stage import (  # noqa: E402
    DETAIL_NORMAL_TILING, RECEIPT_FILE, SCHEMA, STAGE_FILE, TEMPORARY_STAGE_PATTERN, _nonmaterial_sha256, _value,
    detail_normal_plan, main, mdl_preview_plan, recover_preview_materials, stage_receipt, tangent_normal_decode,
)
from G2_benchmark.capture.source_index import LIGHTING_CONDITION, SOURCE_SCHEMA, file_sha256  # noqa: E402
from G2_benchmark.raster import nvdiffrast_capture as arm  # noqa: E402


ENV = "/World/envs/env_0"
MEASURED = "/World/Looks/MeasuredMaterials"
GOLD = f"{ENV}/Looks/MeasuredMaterials/gold_overcoated"
KAPTON = f"{ENV}/Looks/MeasuredMaterials/aluminised_kapton_membrane"
TAPE = f"{ENV}/Looks/MeasuredMaterials/black_kapton_tape"
CRIMSON = f"{ENV}/Inspector/Visual/Looks/Crimson"
FLOOD_GLASS = f"{ENV}/Inspector/Visual/Looks/FloodGlass"
GOLD_PREVIEW = {"diffuseColor": (1.0, 0.6557217, 0.22186607), "metallic": 1.0, "roughness": 0.08}
KAPTON_PREVIEW = {"diffuseColor": (0.906, 0.916, 0.922), "metallic": 1.0, "roughness": 0.25}
TAPE_PREVIEW = {"diffuseColor": (0.03, 0.03, 0.03), "metallic": 0.0, "roughness": 0.6}
KAPTON_NORMAL = "./textures/kapton_detail_normal.png"
TAPE_NORMAL = "./textures/tape_detail_normal.png"
# Group 1's membrane MDL: OmniSurface with its wrinkle map at unit strength and no texture-coordinate inputs.
KAPTON_MDL = {
    "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*KAPTON_PREVIEW["diffuseColor"])),
    "metalness": (Sdf.ValueTypeNames.Float, 1.0),
    "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.25),
    "geometry_normal_image": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(KAPTON_NORMAL)),
    "geometry_normal_strength": (Sdf.ValueTypeNames.Float, 1.0),
    "thin_walled": (Sdf.ValueTypeNames.Bool, True),
}
CRIMSON_MDL = {
    "diffuse_color_constant": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.6, 0.05, 0.08)),
    "metallic_constant": (Sdf.ValueTypeNames.Float, 0.0),
    "reflection_roughness_constant": (Sdf.ValueTypeNames.Float, 0.4),
    "normalmap_texture": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath("./textures/crimson_normal.png")),
    "bump_factor": (Sdf.ValueTypeNames.Float, 1.0),
    "enable_emission": (Sdf.ValueTypeNames.Bool, False),
}
FLOOD_GLASS_MDL = {
    "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.8, 0.9, 1.0)),
    "diffuse_reflection_weight": (Sdf.ValueTypeNames.Float, 0.5),
    "metalness": (Sdf.ValueTypeNames.Float, 0.0),
    "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.1),
    "specular_reflection_ior": (Sdf.ValueTypeNames.Float, 1.5),
    "transmission_weight": (Sdf.ValueTypeNames.Float, 1.0),
}


# ========================================================================================================
# SYNTHETIC ASSETS, FLATTENED CAPTURE SCENE AND SOURCE MANIFEST
# ========================================================================================================
def mdl_shader(stage, material, identifier, inputs):
    """Author an Omni MDL surface shader with explicit inputs on outputs:mdl:surface."""
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("MdlShader"))
    shader.SetSourceAsset(Sdf.AssetPath(f"{identifier}.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier(identifier, "mdl")
    for name, (kind, value) in inputs.items():
        shader.CreateInput(name, kind).Set(value)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")


def omnipbr_inputs(preview):
    """OmniPBR core inputs carrying the same constants as a preview."""
    return {"diffuse_color_constant": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*preview["diffuseColor"])),
            "metallic_constant": (Sdf.ValueTypeNames.Float, preview["metallic"]),
            "reflection_roughness_constant": (Sdf.ValueTypeNames.Float, preview["roughness"])}


def preview_shader(stage, material, values):
    """Author a constant UsdPreviewSurface on the universal outputs:surface."""
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("PreviewSurface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*values["diffuseColor"]))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(values["metallic"])
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(values["roughness"])
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")


def variant_material(stage, path, preview, *, detail_normal=None, mdl=None):
    """Author a Group 1-style material: variant set materialModel {mdl, preview}, 'mdl' selected.

    mdl is (identifier, inputs); the default is an OmniPBR with the preview's constants.
    """
    material = UsdShade.Material.Define(stage, path)
    if detail_normal is not None:
        material.GetPrim().CreateAttribute("material:detailNormalMap", Sdf.ValueTypeNames.String).Set(detail_normal)
    variant_set = material.GetPrim().GetVariantSets().AddVariantSet("materialModel")
    for name in ("preview", "mdl"):
        variant_set.AddVariant(name)
        variant_set.SetVariantSelection(name)
        with variant_set.GetVariantEditContext():
            if name == "preview":
                preview_shader(stage, material, preview)
            else:
                mdl_shader(stage, material, *(mdl or ("OmniPBR", omnipbr_inputs(preview))))
    return material


def triangle(stage, path, material):
    """Define a one-triangle mesh bound to the given material."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def taped_panel(stage, path, panel, tape):
    """Two-triangle mesh bound to panel whose second face alone is bound to tape through a GeomSubset."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 1, 3, 2])
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(panel)
    subset = binding.CreateMaterialBindSubset("TapeFace", Vt.IntArray([1]), UsdGeom.Tokens.face)
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(tape)


def write_target_asset(root, *, edit=None):
    """Target asset: materials with preview variants in a sublayer, meshes and bindings in the root layer."""
    sublayer_path = root / "layers" / "measured_materials.usda"
    (root / "layers" / "textures").mkdir(parents=True)
    (root / "layers" / "textures" / "kapton_detail_normal.png").write_bytes(b"detail normal")
    (root / "layers" / "textures" / "tape_detail_normal.png").write_bytes(b"tape crinkle normal")
    materials = Usd.Stage.CreateNew(str(sublayer_path))
    UsdGeom.Scope.Define(materials, "/World/Looks")
    UsdGeom.Scope.Define(materials, MEASURED)
    variant_material(materials, f"{MEASURED}/gold_overcoated", GOLD_PREVIEW, detail_normal="")
    variant_material(materials, f"{MEASURED}/aluminised_kapton_membrane", KAPTON_PREVIEW,
                     detail_normal=KAPTON_NORMAL, mdl=("OmniSurface", KAPTON_MDL))
    tape_mdl = {**omnipbr_inputs(TAPE_PREVIEW),
                "normalmap_texture": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(TAPE_NORMAL)),
                "bump_factor": (Sdf.ValueTypeNames.Float, 0.5)}
    variant_material(materials, f"{MEASURED}/black_kapton_tape", TAPE_PREVIEW, detail_normal=TAPE_NORMAL,
                     mdl=("OmniPBR", tape_mdl))
    materials.GetRootLayer().Save()
    asset_path = root / "jwst_inspect_scene.usda"
    asset = Usd.Stage.CreateNew(str(asset_path))
    asset.GetRootLayer().subLayerPaths.append("./layers/measured_materials.usda")
    UsdGeom.SetStageMetersPerUnit(asset, 1.0)
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/World").GetPrim())
    gold, kapton, tape = (UsdShade.Material(asset.GetPrimAtPath(f"{MEASURED}/{name}"))
                          for name in ("gold_overcoated", "aluminised_kapton_membrane", "black_kapton_tape"))
    triangle(asset, "/World/Structure/GoldPanel", gold)
    triangle(asset, "/World/Structure/KaptonPanel", kapton)
    taped_panel(asset, "/World/Structure/TapedPanel", gold, tape)
    if edit:
        edit(asset)
    asset.GetRootLayer().Save()
    return asset_path, sublayer_path


def write_inspector_asset(root):
    """Inspector asset: OmniPBR and OmniSurface materials without variants (MDL only)."""
    (root / "textures").mkdir(parents=True)
    (root / "textures" / "crimson_normal.png").write_bytes(b"inspector normal")
    asset_path = root / "inspector_microsat.usda"
    asset = Usd.Stage.CreateNew(str(asset_path))
    asset.SetDefaultPrim(UsdGeom.Xform.Define(asset, "/World").GetPrim())
    UsdGeom.Xform.Define(asset, "/World/VeritasH")
    for name, identifier, inputs, mesh in (("Crimson", "OmniPBR", CRIMSON_MDL, "Body"),
                                           ("FloodGlass", "OmniSurface", FLOOD_GLASS_MDL, "Lens")):
        material = UsdShade.Material.Define(asset, f"/World/VeritasH/Looks/{name}")
        mdl_shader(asset, material, identifier, inputs)
        triangle(asset, f"/World/VeritasH/{mesh}", material)
    asset.GetRootLayer().Save()
    return asset_path


def build_capture(root, *, capture_edit=None, asset_edit=None):
    """Write the two assets, a flattened capture scene that references them, and its source manifest."""
    target, sublayer = write_target_asset(root / "assets" / "jwst", edit=asset_edit)
    inspector = write_inspector_asset(root / "assets" / "inspector")
    live = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(live, 1.0)
    live.SetDefaultPrim(UsdGeom.Xform.Define(live, "/World").GetPrim())
    UsdGeom.Xform.Define(live, ENV).GetPrim().GetReferences().AddReference(str(target))
    UsdGeom.Xform.Define(live, f"{ENV}/Inspector").AddTranslateOp().Set(Gf.Vec3d(37.5, 0, 0))
    UsdGeom.Xform.Define(live, f"{ENV}/Inspector/Visual").GetPrim().GetReferences().AddReference(
        str(inspector), "/World/VeritasH")
    UsdLux.DistantLight.Define(live, "/World/Environment/Sun").CreateIntensityAttr(66050.0)
    UsdGeom.Camera.Define(live, "/Group2CaptureCamera").CreateFocalLengthAttr(16.0)
    if capture_edit:
        capture_edit(live)
    source = root / "sources" / "capture_test0001"
    source.mkdir(parents=True)
    scene = source / "source_scene.usdc"
    live.Flatten().Export(str(scene))
    layers = [{"identifier": path.name, "path": str(path), "sha256": file_sha256(path)}
              for path in (target, sublayer, inspector)]
    manifest = {
        "schema": SOURCE_SCHEMA, "lighting_condition": LIGHTING_CONDITION, "capture_run_id": "capture_test0001",
        "scene_file": "source_scene.usdc", "scene_sha256": file_sha256(scene),
        "scene": {"source_contract": {"surface_survey": {"asset": str(target)},
                                      "inspector": {"asset_usd": str(inspector)}}},
        "source_layers": [*layers, {"identifier": "anon:World0.usd", "path": None, "sha256": None}],
    }
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (source / "frames.jsonl").write_text(json.dumps({"frame": {"frame_id": 0}}) + "\n", encoding="utf-8")
    return SimpleNamespace(source=source, scene=scene, output=root / "raster" / "capture_test0001",
                           target=target, sublayer=sublayer, inspector=inspector, manifest=manifest)


def rewrite_manifest(capture, **fields):
    """Replace top-level fields of the capture source manifest."""
    (capture.source / "manifest.json").write_text(json.dumps({**capture.manifest, **fields}), encoding="utf-8")


def tree_hashes(root):
    """SHA-256 of every file below root, keyed by relative path."""
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def surface(stage, path):
    """The universal surface shader a material resolves to on the stage."""
    return UsdShade.Material(stage.GetPrimAtPath(path)).ComputeSurfaceSource()[0]


# ========================================================================================================
# RECOVERY RESULT
# ========================================================================================================
@pytest.fixture
def capture(tmp_path):
    return build_capture(tmp_path)


def test_every_bound_material_resolves_to_preview_surface_and_keeps_mdl(capture):
    # The fixture reproduces the loss: flattening kept only the selected 'mdl' variant and no universal surface.
    flattened = Usd.Stage.Open(str(capture.scene))
    assert not surface(flattened, GOLD) and not flattened.GetPrimAtPath(GOLD).GetVariantSets().GetNames()
    receipt = recover_preview_materials(capture.source, capture.output)
    assert sorted(path.name for path in capture.output.iterdir()) == sorted([RECEIPT_FILE, STAGE_FILE])
    assert json.loads((capture.output / RECEIPT_FILE).read_text()) == receipt
    stage = Usd.Stage.Open(str(capture.output / STAGE_FILE))
    # TAPE is bound only through a face subset and must be recovered all the same.
    for path in (GOLD, KAPTON, TAPE, CRIMSON, FLOOD_GLASS):
        assert surface(stage, path).GetIdAttr().Get() == "UsdPreviewSurface"
        # The MDL network stays in place for RTX; Raster reads the universal output only.
        mdl = UsdShade.Material(stage.GetPrimAtPath(path)).ComputeSurfaceSource("mdl")[0]
        assert mdl.GetPath().name == "MdlShader"
    gold = surface(stage, GOLD)
    assert gold.GetPath() == Sdf.Path(GOLD).AppendChild("PreviewSurface")
    assert tuple(gold.GetInput("diffuseColor").Get()) == pytest.approx(GOLD_PREVIEW["diffuseColor"])
    assert gold.GetInput("roughness").Get() == pytest.approx(0.08)
    assert surface(stage, TAPE).GetInput("roughness").Get() == pytest.approx(0.6)
    crimson = surface(stage, CRIMSON)
    assert tuple(crimson.GetInput("diffuseColor").Get()) == pytest.approx((0.6, 0.05, 0.08))
    assert crimson.GetInput("roughness").Get() == pytest.approx(0.4)
    glass = surface(stage, FLOOD_GLASS)
    assert tuple(glass.GetInput("diffuseColor").Get()) == pytest.approx((0.4, 0.45, 0.5))
    assert glass.GetInput("ior").Get() == pytest.approx(1.5)

    assert receipt["schema"] == SCHEMA and receipt["count"] == 5 and receipt["normal_maps"] is False
    assert receipt["source_capture_run_id"] == "capture_test0001"
    rows = {row["destination"]: row for row in receipt["materials"]}
    assert list(rows) == sorted([GOLD, KAPTON, TAPE, CRIMSON, FLOOD_GLASS])
    assert rows[GOLD]["mdl_approximation"] is None and rows[GOLD]["source_asset"] == str(capture.target.resolve())
    assert rows[GOLD]["source_material"] == f"{MEASURED}/gold_overcoated"
    assert rows[CRIMSON]["source_material"] == "/World/VeritasH/Looks/Crimson"
    assert rows[CRIMSON]["mdl_approximation"]["equivalent_to_mdl"] is False
    assert "enable_emission" in rows[CRIMSON]["mdl_approximation"]["omitted_inputs"]
    assert "transmission_weight" in rows[FLOOD_GLASS]["mdl_approximation"]["omitted_inputs"]
    assert all("declared_normal" not in row for row in receipt["materials"])
    assert receipt["private_stage_sha256"] == file_sha256(capture.output / STAGE_FILE)
    assert stage_receipt(capture.output / STAGE_FILE) == receipt


def test_recovery_changes_no_scene_content_outside_materials_and_no_source_bytes(capture):
    before = {"source": tree_hashes(capture.source), "assets": tree_hashes(capture.target.parents[1])}
    receipt = recover_preview_materials(capture.source, capture.output)
    assert {"source": tree_hashes(capture.source), "assets": tree_hashes(capture.target.parents[1])} == before
    assert receipt["nonmaterial_sha256_before"] == receipt["nonmaterial_sha256_after"]
    recovered = _nonmaterial_sha256(Usd.Stage.Open(str(capture.output / STAGE_FILE)))
    assert recovered == _nonmaterial_sha256(Usd.Stage.Open(str(capture.scene)))
    stage = Usd.Stage.Open(str(capture.output / STAGE_FILE))
    binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(f"{ENV}/Structure/GoldPanel"))
    assert binding.ComputeBoundMaterial()[0].GetPath() == Sdf.Path(GOLD)
    subset = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(f"{ENV}/Structure/TapedPanel/TapeFace"))
    assert subset.ComputeBoundMaterial()[0].GetPath() == Sdf.Path(TAPE)


# ========================================================================================================
# NORMAL MAPS
# ========================================================================================================
def connected_normals(stage):
    """Paths of every UsdPreviewSurface whose normal input is connected."""
    return [str(prim.GetPath()) for prim in stage.Traverse()
            if prim.IsA(UsdShade.Shader) and UsdShade.Shader(prim).GetIdAttr().Get() == "UsdPreviewSurface"
            and UsdShade.Shader(prim).GetInput("normal")
            and UsdShade.Shader(prim).GetInput("normal").HasConnectedSource()]


def test_normal_maps_off_wires_no_normal_input(capture):
    receipt = recover_preview_materials(capture.source, capture.output, normal_maps=False)
    stage = Usd.Stage.Open(str(capture.output / STAGE_FILE))
    assert connected_normals(stage) == []
    assert not any("Normal" in prim.GetName() or prim.GetName() == "RasterAuthored_normal"
                   for prim in stage.Traverse())
    # The Group 1 declaration stays as authored metadata; it is never turned into a texture.
    kapton = stage.GetPrimAtPath(KAPTON).GetAttribute("material:detailNormalMap")
    assert kapton.Get() == "./textures/kapton_detail_normal.png"
    crimson = {row["destination"]: row for row in receipt["materials"]}[CRIMSON]
    assert crimson["textures"] == [] and crimson["mdl_approximation"]["textures"] == {}
    assert {"normalmap_texture", "bump_factor"} <= set(crimson["mdl_approximation"]["omitted_inputs"])
    assert all(row["detail_normal"] is None and row["textures"] == [] for row in receipt["materials"])
    assert receipt["normal_map_scope"] is None


def normal_network(stage, path):
    """The UsdUVTexture a material's preview normal reads (and its output) and the shader that feeds its st."""
    source, channel, _ = surface(stage, path).GetInput("normal").GetConnectedSource()
    texture = UsdShade.Shader(source.GetPrim())
    st_source, st_channel, _ = texture.GetInput("st").GetConnectedSource()
    return texture, str(channel), UsdShade.Shader(st_source.GetPrim()), str(st_channel)


def test_normal_maps_on_wire_the_inspector_texture_and_each_target_mdl_detail_map(capture):
    receipt = recover_preview_materials(capture.source, capture.output, normal_maps=True)
    stage = Usd.Stage.Open(str(capture.output / STAGE_FILE))
    assert sorted(connected_normals(stage)) == sorted([str(Sdf.Path(CRIMSON).AppendChild("RasterAuthoredPreview")),
                                                       str(Sdf.Path(KAPTON).AppendChild("PreviewSurface")),
                                                       str(Sdf.Path(TAPE).AppendChild("PreviewSurface"))])
    rows = {row["destination"]: row for row in receipt["materials"]}
    # The Inspector's OmniPBR normal keeps its handling; the Inspector gets no detail record.
    texture, channel, _, _ = normal_network(stage, CRIMSON)
    assert texture.GetIdAttr().Get() == "UsdUVTexture" and channel == "rgb"
    assert tuple(texture.GetInput("scale").Get()) == (2., -2., 2., 1.)
    assert tuple(texture.GetInput("bias").Get()) == (-1., 1., -1., 0.)
    normal_png = capture.inspector.parent / "textures" / "crimson_normal.png"
    assert rows[CRIMSON]["textures"] == [{"path": str(normal_png.resolve()), "sha256": file_sha256(normal_png)}]
    assert rows[CRIMSON]["detail_normal"] is None and rows[GOLD]["detail_normal"] is None

    # The membrane's OmniSurface map at unit strength: green toward -v, at the mesh st, repeating, and decoded as
    # sRGB because its image carries no colorSpace metadata (how RTX reads it).
    kapton_png = (capture.sublayer.parent / KAPTON_NORMAL).resolve()
    texture, channel, reader, st_channel = normal_network(stage, KAPTON)
    assert channel == "rgb" and st_channel == "result"
    assert reader.GetIdAttr().Get() == "UsdPrimvarReader_float2" and reader.GetInput("varname").Get() == "st"
    assert texture.GetInput("file").Get().resolvedPath == str(kapton_png)
    assert texture.GetInput("sourceColorSpace").Get() == "sRGB"
    assert (texture.GetInput("wrapS").Get(), texture.GetInput("wrapT").Get()) == ("repeat", "repeat")
    assert tuple(texture.GetInput("scale").Get()) == (2., -2., 2., 1.)
    assert tuple(texture.GetInput("bias").Get()) == (-1., 1., -1., 0.)
    assert rows[KAPTON]["detail_normal"] == {
        "path": str(kapton_png), "sha256": file_sha256(kapton_png), "mdl_identifier": "OmniSurface",
        "mdl_input": "geometry_normal_image", "strength": 1.0, "strength_input": "geometry_normal_strength",
        "strength_model": "omnisurface", "scale": [2.0, -2.0, 2.0, 1.0], "bias": [-1.0, 1.0, -1.0, 0.0],
        "convention": material_stage.DETAIL_NORMAL_CONVENTION, "tiling": DETAIL_NORMAL_TILING,
        "authored_defaults": {}, "color_space": "auto", "source_color_space": "sRGB",
        "normal_roughness_strength": {"input": "geometry_normal_roughness_strength", "authored": False, "value": 1.0,
                                      "modelled_by_raster": False},
        "declared": str(kapton_png)}
    assert DETAIL_NORMAL_TILING == {"coordinates": "mesh primvar st (MDL uv set 0)", "scale": [1.0, 1.0],
                                    "offset": [0.0, 0.0], "rotation_deg": 0.0, "wrap": "repeat"}
    assert rows[KAPTON]["textures"] == [{"path": str(kapton_png), "sha256": file_sha256(kapton_png)}]

    # The face-subset tape's OmniPBR map at bump_factor 0.5 scales x and y only.
    texture, _, _, _ = normal_network(stage, TAPE)
    assert tuple(texture.GetInput("scale").Get()) == (1., -1., 2., 1.)
    assert tuple(texture.GetInput("bias").Get()) == (-.5, .5, -1., 0.)
    tape = rows[TAPE]["detail_normal"]
    assert (tape["mdl_identifier"], tape["mdl_input"], tape["strength"]) == ("OmniPBR", "normalmap_texture", 0.5)
    assert tape["path"] == str((capture.sublayer.parent / TAPE_NORMAL).resolve())
    # The MDL network stays for RTX, and the stage holds no other change.
    assert UsdShade.Material(stage.GetPrimAtPath(KAPTON)).ComputeSurfaceSource("mdl")[0].GetPath().name == "MdlShader"
    assert receipt["normal_maps"] is True and receipt["normal_map_scope"] == material_stage.NORMAL_MAP_SCOPE
    assert receipt["nonmaterial_sha256_before"] == receipt["nonmaterial_sha256_after"]
    assert stage_receipt(capture.output / STAGE_FILE) == receipt

    # End to end: the Raster's extract() reads each wired map back as an sRGB rgb texture with the receipt's decode.
    torch = pytest.importorskip("torch")
    from PIL import Image

    scene = arm.extract(capture.output / STAGE_FILE, tangents=True)
    textures = {material["path"]: material["textures"] for material in scene["materials"]}
    for path in (KAPTON, TAPE):
        ref, detail = textures[path]["normal"], rows[path]["detail_normal"]
        assert (list(ref.scale), list(ref.bias), ref.srgb, ref.output) == (detail["scale"], detail["bias"], True,
                                                                           "rgb")
        assert detail["source_color_space"] == "sRGB"
        assert ref.path == detail["path"]
    assert list(textures[TAPE]["normal"].scale) == [1.0, -1.0, 2.0, 1.0]
    assert list(textures[CRIMSON]["normal"].bias) == [-1.0, 1.0, -1.0, 0.0] and "normal" not in textures[GOLD]
    # The fixture's maps are placeholder bytes; a real 8-bit RGB map at the same reference loads with its mip chain.
    png = capture.output.parent / "real_detail_normal.png"
    Image.fromarray(np.full((8, 4, 3), (128, 128, 255), dtype=np.uint8)).save(png)
    renderer = arm.Renderer.__new__(arm.Renderer)
    renderer.torch, renderer.device = torch, torch.device("cpu")
    loaded = renderer._normal_texture(dataclasses.replace(textures[KAPTON]["normal"], path=str(png)))
    assert tuple(loaded["tex"].shape) == (1, 8, 4, 3) and loaded["size"] == [4, 8] and len(loaded["mip"]) == 3


def edit_kapton_mdl(**inputs):
    """Asset edit: author inputs on the membrane's MDL shader inside its 'mdl' variant."""
    def edit(asset):
        material = asset.GetPrimAtPath(f"{MEASURED}/aluminised_kapton_membrane")
        variant_set = material.GetVariantSets().GetVariantSet("materialModel")
        with variant_set.GetVariantEditContext():
            shader = UsdShade.Shader(asset.GetPrimAtPath(material.GetPath().AppendChild("MdlShader")))
            for name, (kind, value) in inputs.items():
                shader.CreateInput(name, kind).Set(value)
    return edit


def kapton_image_color_space(space):
    """Asset edit: colorSpace metadata on the membrane MDL's normal image inside its 'mdl' variant."""
    def edit(asset):
        material = asset.GetPrimAtPath(f"{MEASURED}/aluminised_kapton_membrane")
        with material.GetVariantSets().GetVariantSet("materialModel").GetVariantEditContext():
            shader = UsdShade.Shader(asset.GetPrimAtPath(material.GetPath().AppendChild("MdlShader")))
            shader.GetInput("geometry_normal_image").GetAttr().SetColorSpace(space)
    return edit


def both(*edits):
    """Asset edit: several edits in order."""
    def edit(asset):
        for one in edits:
            one(asset)
    return edit


def declare(material_name, declared):
    """Asset edit: a root-layer material:detailNormalMap declaration (resolved against the root layer)."""
    def edit(asset):
        asset.GetPrimAtPath(f"{MEASURED}/{material_name}").GetAttribute("material:detailNormalMap").Set(declared)
    return edit


def test_detail_map_tiling_at_its_mdl_defaults_is_reproduced_and_recorded(tmp_path):
    defaults = edit_kapton_mdl(uvw_s_scale=(Sdf.ValueTypeNames.Float, 1.0),
                               uvw_t_offset=(Sdf.ValueTypeNames.Float, 0.0),
                               uvw_swap_st=(Sdf.ValueTypeNames.Bool, False),
                               geometry_normal_roughness_strength=(Sdf.ValueTypeNames.Float, 0.5))
    capture = build_capture(tmp_path, asset_edit=both(defaults, kapton_image_color_space("raw")))
    receipt = recover_preview_materials(capture.source, capture.output, normal_maps=True)
    kapton = {row["destination"]: row for row in receipt["materials"]}[KAPTON]["detail_normal"]
    assert kapton["authored_defaults"] == {"uvw_s_scale": 1.0, "uvw_t_offset": 0.0, "uvw_swap_st": False}
    assert kapton["tiling"] == DETAIL_NORMAL_TILING
    # An authored raw colour space is read as such; the normal-induced roughness is recorded, never modelled.
    assert (kapton["color_space"], kapton["source_color_space"]) == ("raw", "raw")
    assert kapton["normal_roughness_strength"] == {"input": "geometry_normal_roughness_strength", "authored": True,
                                                   "value": 0.5, "modelled_by_raster": False}
    # st goes straight from the mesh primvar to the texture: no transform node in between
    stage = Usd.Stage.Open(str(capture.output / STAGE_FILE))
    texture, _, reader, _ = normal_network(stage, KAPTON)
    assert reader.GetIdAttr().Get() == "UsdPrimvarReader_float2" and reader.GetInput("varname").Get() == "st"
    assert texture.GetInput("sourceColorSpace").Get() == "raw"


@pytest.mark.parametrize("asset_edit, message", [
    (edit_kapton_mdl(uvw_s_scale=(Sdf.ValueTypeNames.Float, 4.0)), "uvw_s_scale=4.0 changes how"),
    (edit_kapton_mdl(uvw_s_wrap=(Sdf.ValueTypeNames.Int, 2)), "uvw_s_wrap=2 changes how"),
    (edit_kapton_mdl(geometry_normal_strength=(Sdf.ValueTypeNames.Float, 0.0)), "must be a finite number > 0"),
    (kapton_image_color_space("lin_rec709"), "colorSpace 'lin_rec709'; a normal image is read as"),
    (declare("aluminised_kapton_membrane", "./layers/textures/tape_detail_normal.png"), "but its MDL reads"),
    (declare("gold_overcoated", "./layers/textures/kapton_detail_normal.png"), "applies no normal image"),
    (lambda asset: wire_preview_normal(asset, "aluminised_kapton_membrane"), "already wires a normal"),
])
def test_a_detail_map_the_raster_cannot_read_as_the_mdl_does_is_refused(tmp_path, asset_edit, message):
    capture = build_capture(tmp_path, asset_edit=asset_edit)
    with pytest.raises(ValueError, match=message):
        recover_preview_materials(capture.source, capture.output, normal_maps=True)
    assert not capture.output.exists()


def test_detail_normal_plan_folds_each_mdl_strength_into_the_decode():
    image = Sdf.AssetPath("wrinkles.png")
    texel = np.array([0.8, 0.3, 0.9])
    r, g, b, f = (*texel, 0.5)

    def decoded(plan):
        return texel * np.asarray(plan["scale"][:3]) + np.asarray(plan["bias"][:3])

    surface_plan = detail_normal_plan("OmniSurface", {"geometry_normal_image": image, "geometry_normal_strength": f})
    # OmniImage.mdl: green inverted unless flipped, every axis times f, z plus 1 - f
    assert decoded(surface_plan) == pytest.approx([f * (2 * r - 1), f * (1 - 2 * g), f * (2 * b - 1) + 1 - f])
    pbr = detail_normal_plan("OmniPBR", {"normalmap_texture": image, "bump_factor": f, "flip_tangent_v": True,
                                         "texture_scale": Gf.Vec2f(1.0, 1.0)})
    # OmniPBRBase.mdl: flip_tangent_v negates the v tangent, bump_factor scales x and y only
    assert decoded(pbr) == pytest.approx([f * (2 * r - 1), -f * (2 * g - 1), 2 * b - 1])
    assert pbr["authored_defaults"] == {"flip_tangent_v": True, "texture_scale": [1.0, 1.0]}
    assert detail_normal_plan("OmniSurface", {"geometry_normal_image": image})["strength"] == 1.0
    # colorSpace metadata: unauthored, auto or sRGB decodes sRGB (as RTX reads an 8-bit image), raw reads the texels
    # as data; anything else is refused.
    for space, recorded, source in (("", "auto", "sRGB"), ("auto", "auto", "sRGB"), ("sRGB", "sRGB", "sRGB"),
                                    ("raw", "raw", "raw"), ("RAW", "RAW", "raw")):
        plan = detail_normal_plan("OmniPBR", {"normalmap_texture": image}, color_spaces={"normalmap_texture": space})
        assert (plan["color_space"], plan["source_color_space"]) == (recorded, source)
    with pytest.raises(ValueError, match="colorSpace 'lin_rec709'"):
        detail_normal_plan("OmniPBR", {"normalmap_texture": image}, color_spaces={"normalmap_texture": "lin_rec709"})
    assert detail_normal_plan("OmniPBR", {"normalmap_texture": image},
                              color_spaces={"diffuse_texture": "sRGB"})["color_space"] == "auto"
    assert pbr["normal_roughness_strength"]["value"] == 1.0 and not pbr["normal_roughness_strength"]["authored"]
    assert tangent_normal_decode("omnisurface", 1.0) == tangent_normal_decode("omnipbr", 1.0) == (
        (2.0, -2.0, 2.0, 1.0), (-1.0, 1.0, -1.0, 0.0))
    # No image, an empty one, or a surface without a normal input: nothing to wire.
    assert detail_normal_plan("OmniSurface", {"geometry_normal_strength": 1.0}) is None
    assert detail_normal_plan("OmniPBR", {"normalmap_texture": Sdf.AssetPath("")}) is None
    assert detail_normal_plan("OmniGlass", {"glass_color": (1.0, 1.0, 1.0)}) is None
    for identifier, inputs, connected, message in (
            ("OmniPBR", {"flip_tangent_v": False}, (), "flip_tangent_v=False"),
            ("OmniPBR", {"texture_rotate": 90.0}, (), "texture_rotate=90.0"),
            ("OmniPBR", {"detail_normalmap_texture": Sdf.AssetPath("more.png")}, (), "detail_normalmap_texture"),
            ("OmniPBR", {"bump_factor": float("nan")}, (), "finite number > 0"),
            ("OmniPBR", {}, ("bump_factor",), "connected"),
            ("OmniSurface", {"geometry_tangent_bitangent_mapping": 1}, (), "geometry_tangent_bitangent_mapping")):
        image_input = "normalmap_texture" if identifier == "OmniPBR" else "geometry_normal_image"
        with pytest.raises(ValueError, match=message):
            detail_normal_plan(identifier, {image_input: image, **inputs}, connected)
    # An image fed by a connection is refused even though its own value is empty; with no image, nothing to wire.
    with pytest.raises(ValueError, match="connected"):
        detail_normal_plan("OmniSurface", {}, ("geometry_normal_image",))
    assert detail_normal_plan("OmniSurface", {}, ("uvw_s_scale",)) is None
    with pytest.raises(ValueError, match="No explicit detail-normal mapping for OmniHair"):
        detail_normal_plan("OmniHair", {"normal_map_texture": image})
    with pytest.raises(ValueError, match="Unknown normal-map strength model"):
        tangent_normal_decode("omnihair", 1.0)


# ========================================================================================================
# REFUSALS: CHANGED SOURCE OR ASSETS, MATERIALS THAT CANNOT BE RECOVERED EXACTLY
# ========================================================================================================
@pytest.mark.parametrize("change, message", [
    ("scene_bytes", "differs from the manifest"), ("scene_outside", "outside its capture source"),
    ("edited_layer", "changed"), ("unbound_layer", "not a bound"),
])
def test_changed_source_scene_or_asset_layer_is_refused(capture, change, message):
    if change == "scene_bytes":
        with capture.scene.open("ab") as stream:
            stream.write(b"\0")
    elif change == "scene_outside":
        outside = capture.source.parent / "outside_scene.usdc"
        outside.write_bytes(capture.scene.read_bytes())
        rewrite_manifest(capture, scene_file="../outside_scene.usdc")
    elif change == "edited_layer":
        with capture.sublayer.open("a", encoding="utf-8") as stream:
            stream.write("\n# edited after the flight\n")
    else:
        rewrite_manifest(capture, source_layers=[row for row in capture.manifest["source_layers"]
                                                 if row["path"] != str(capture.sublayer)])
    with pytest.raises(ValueError, match=message):
        recover_preview_materials(capture.source, capture.output)
    assert not capture.output.exists()


def raise_gold_roughness(live):
    """Captured-scene edit: the flight's gold MDL value differs from its locked asset."""
    UsdShade.Shader(live.GetPrimAtPath(f"{GOLD}/MdlShader")).GetInput("reflection_roughness_constant").Set(0.5)


def wire_preview_normal(asset, name="gold_overcoated"):
    """Asset edit: a material's (by default gold's) authored preview network connects a normal texture."""
    material = asset.GetPrimAtPath(f"{MEASURED}/{name}")
    variant_set = material.GetVariantSets().GetVariantSet("materialModel")
    variant_set.SetVariantSelection("preview")
    with variant_set.GetVariantEditContext():
        reader = UsdShade.Shader.Define(asset, material.GetPath().AppendChild("St"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(asset, material.GetPath().AppendChild("DetailNormal"))
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("./layers/textures/kapton_detail_normal.png"))
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        preview = UsdShade.Shader(asset.GetPrimAtPath(material.GetPath().AppendChild("PreviewSurface")))
        preview.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    variant_set.SetVariantSelection("mdl")


def bare_mdl_material(asset):
    """Asset edit: a bound target material that authors only an MDL surface, with no preview variant."""
    material = UsdShade.Material.Define(asset, f"{MEASURED}/bare_mdl")
    mdl_shader(asset, material, "OmniPBR", omnipbr_inputs(GOLD_PREVIEW))
    triangle(asset, "/World/Structure/BarePanel", material)


@pytest.mark.parametrize("edits, message", [
    ({"capture_edit": raise_gold_roughness}, "differs from its exact original source"),
    ({"asset_edit": wire_preview_normal}, "wires a normal map while normal maps are off"),
    ({"asset_edit": bare_mdl_material}, "Target material has no authored PreviewSurface"),
])
def test_material_that_cannot_be_recovered_exactly_is_refused(tmp_path, edits, message):
    capture = build_capture(tmp_path, **edits)
    with pytest.raises(ValueError, match=message):
        recover_preview_materials(capture.source, capture.output)
    assert not capture.output.exists()


def test_unsupported_value_type_is_a_value_error():
    with pytest.raises(ValueError, match="Unsupported value type"):
        _value(object())


# ========================================================================================================
# OUTPUT FILES: COMPLETED OUTPUT, INTERRUPTED RUNS AND THE COMMAND LINE
# ========================================================================================================
def test_completed_output_and_output_inside_the_source_are_refused(capture, capsys, monkeypatch):
    assert main(["--source", str(capture.source), "--output", str(capture.output)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 5
    first = tree_hashes(capture.output)
    with pytest.raises(SystemExit) as stopped:
        main(["--source", str(capture.source), "--output", str(capture.output)])
    assert stopped.value.code == 1 and "already exists" in capsys.readouterr().err
    with pytest.raises(FileExistsError):
        recover_preview_materials(capture.source, capture.output, normal_maps=True)
    assert tree_hashes(capture.output) == first
    with pytest.raises(ValueError, match="immutable source"):
        recover_preview_materials(capture.source, capture.source / "raster")

    def usd_failure(*args, **kwargs):
        raise RuntimeError("Tf error: cannot open layer")  # pxr.Tf.ErrorException is a RuntimeError

    monkeypatch.setattr(material_stage, "recover_preview_materials", usd_failure)
    with pytest.raises(SystemExit) as stopped:
        main(["--source", str(capture.source), "--output", str(capture.output)])
    assert stopped.value.code == 1 and capsys.readouterr().err == "Material recovery: Tf error: cannot open layer\n"


def test_interrupted_run_is_rebuilt_and_only_the_receipt_marks_completion(capture, monkeypatch):
    stage_path = capture.output / STAGE_FILE

    def preempted(*args, **kwargs):
        raise OSError("simulated preemption")

    # Killed before the move: the temporary export is removed and no stage appears.
    monkeypatch.setattr(material_stage.os, "replace", preempted)
    with pytest.raises(OSError, match="preemption"):
        recover_preview_materials(capture.source, capture.output)
    monkeypatch.undo()
    assert list(capture.output.iterdir()) == []
    # Killed after the move but before the receipt: the stage is left, yet it is not a completed recovery.
    monkeypatch.setattr(material_stage, "atomic_json", preempted)
    with pytest.raises(OSError, match="preemption"):
        recover_preview_materials(capture.source, capture.output)
    monkeypatch.undo()
    assert [path.name for path in capture.output.iterdir()] == [STAGE_FILE]
    with pytest.raises(FileNotFoundError, match="no completion receipt"):
        stage_receipt(stage_path)
    # The requeued run discards a truncated stage and a stray export from a kill mid-export, then completes.
    stage_path.write_bytes(stage_path.read_bytes()[:100])
    (capture.output / TEMPORARY_STAGE_PATTERN.format(token="0" * 32)).write_bytes(b"partial export")
    receipt = recover_preview_materials(capture.source, capture.output)
    assert sorted(path.name for path in capture.output.iterdir()) == sorted([RECEIPT_FILE, STAGE_FILE])
    assert stage_receipt(stage_path) == receipt and receipt["count"] == 5
    stage_path.write_bytes(stage_path.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="differ from its receipt"):
        stage_receipt(stage_path)


# ========================================================================================================
# MDL-TO-PREVIEW MAPPING
# ========================================================================================================
def test_mdl_preview_plan_maps_only_explicit_inputs():
    texture = Sdf.AssetPath("normal.png")
    omnipbr = {"diffuse_color_constant": [0.2, 0.3, 0.4], "metallic_constant": 1.0,
               "reflection_roughness_constant": 0.3, "normalmap_texture": texture, "bump_factor": 1.0,
               "enable_emission": False}
    off = mdl_preview_plan("OmniPBR", omnipbr, normal_maps=False)
    assert off["constants"] == {"diffuseColor": [0.2, 0.3, 0.4], "metallic": 1.0, "roughness": 0.3}
    assert off["textures"] == {} and off["normal_convention"] is None
    assert set(off["omitted_inputs"]) == {"normalmap_texture", "bump_factor", "enable_emission"}
    on = mdl_preview_plan("OmniPBR_ClearCoat", omnipbr, normal_maps=True)
    assert on["textures"] == {"normal": texture} and set(on["omitted_inputs"]) == {"enable_emission"}
    with pytest.raises(ValueError, match="normal-map strength"):
        mdl_preview_plan("OmniPBR", {**omnipbr, "bump_factor": 0.5}, normal_maps=True)
    with pytest.raises(ValueError, match="texture influence"):
        mdl_preview_plan("OmniPBR", {**omnipbr, "metallic_texture": texture, "metallic_texture_influence": 0.5},
                         normal_maps=False)

    surface_inputs = {"diffuse_reflection_color": [0.8, 0.6, 0.4], "diffuse_reflection_weight": 0.5,
                      "metalness": 0.0, "specular_reflection_roughness": 0.1, "specular_reflection_ior": 1.5}
    glass = mdl_preview_plan("OmniSurface", surface_inputs, normal_maps=True)
    assert glass["constants"]["diffuseColor"] == pytest.approx([0.4, 0.3, 0.2])
    assert glass["constants"]["ior"] == 1.5 and glass["omitted_inputs"] == {}
    with pytest.raises(ValueError, match="No explicit authored MDL-to-preview mapping"):
        mdl_preview_plan("OmniGlass", surface_inputs, normal_maps=False)
    with pytest.raises(ValueError, match="Missing authored core material parameters"):
        mdl_preview_plan("OmniPBR", {"metallic_constant": 1.0}, normal_maps=False)


# ========================================================================================================
# SCENE VERSIONS: GROUP 1'S LATER CHANGES APPLIED BEFORE RECOVERY
# ========================================================================================================
def write_derivations(folder):
    """v3 and v4 DERIVATION.json records in the publications' format, naming this fixture's prims: v3 tags the
    membrane's normal image raw, v4 rebinds the gold panel to the black Kapton tape."""
    (folder / "v3").mkdir(parents=True)
    (folder / "v4").mkdir(parents=True)
    (folder / "v3" / "DERIVATION.json").write_text(json.dumps({"tagged_inputs": [{
        "path": "/World/Looks/MeasuredMaterials/aluminised_kapton_membrane{materialModel=mdl}MdlShader"
                ".inputs:geometry_normal_image", "input": "geometry_normal_image"}]}), encoding="utf-8")
    (folder / "v4" / "DERIVATION.json").write_text(json.dumps({"corrections": [{
        "prim": "/World/Structure/GoldPanel", "from": "/World/Looks/MeasuredMaterials/gold_overcoated",
        "to": "/World/Looks/MeasuredMaterials/black_kapton_tape"}]}), encoding="utf-8")
    return folder


def bound_material(stage, path):
    material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()
    return str(material.GetPath())


def test_a_scene_version_rebinds_and_retags_before_recovery_and_records_it(capture, tmp_path):
    scenes = write_derivations(tmp_path / "versions")
    receipt = recover_preview_materials(capture.source, capture.output, normal_maps=True, scene_version="v4",
                                        scenes=scenes)
    stage = Usd.Stage.Open(str(capture.output / STAGE_FILE))
    assert bound_material(stage, f"{ENV}/Structure/GoldPanel") == TAPE        # v4: the panel wears the tape
    assert bound_material(stage, f"{ENV}/Structure/TapedPanel") == GOLD       # gold stays where v4 leaves it
    assert surface(stage, TAPE).GetInput("diffuseColor").Get() == Gf.Vec3f(*TAPE_PREVIEW["diffuseColor"])
    texture, _, _, _ = normal_network(stage, KAPTON)                         # v3: the image is read raw, as RTX does
    assert texture.GetInput("sourceColorSpace").Get() == "raw"
    rows = {row["destination"]: row for row in receipt["materials"]}
    assert (rows[KAPTON]["detail_normal"]["color_space"], rows[KAPTON]["detail_normal"]["source_color_space"]) == (
        "raw", "raw")
    assert receipt["scene_version"] == "v4"
    assert [(c["kind"], c["prim"]) for c in receipt["scene_changes"]] == [
        ("tag raw", f"{KAPTON}/MdlShader"), ("rebind", f"{ENV}/Structure/GoldPanel")]
    assert receipt["scene_changes"][1]["from"] == [GOLD] and receipt["scene_changes"][1]["to"] == TAPE
    assert [d["version"] for d in receipt["scene_derivations"]] == ["v3", "v4"]
    assert receipt["nonmaterial_sha256_before"] == receipt["nonmaterial_sha256_after"]   # recovery adds no change
    assert stage_receipt(capture.output / STAGE_FILE) == receipt
    # The capture's own scene: nothing applied, the panel keeps its gold, the image is read as sRGB.
    plain = recover_preview_materials(capture.source, tmp_path / "plain", normal_maps=True)
    assert plain["scene_version"] is None and plain["scene_changes"] == [] and plain["scene_derivations"] == []
    stage = Usd.Stage.Open(str(tmp_path / "plain" / STAGE_FILE))
    assert bound_material(stage, f"{ENV}/Structure/GoldPanel") == GOLD
    assert normal_network(stage, KAPTON)[0].GetInput("sourceColorSpace").Get() == "sRGB"


def test_a_scene_version_that_does_not_match_the_capture_is_refused(capture, tmp_path):
    scenes = write_derivations(tmp_path / "versions")
    record = json.loads((scenes / "v4" / "DERIVATION.json").read_text(encoding="utf-8"))
    record["corrections"][0]["from"] = "/World/Looks/MeasuredMaterials/aluminised_kapton_membrane"   # not its own
    (scenes / "v4" / "DERIVATION.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="bound to"):
        recover_preview_materials(capture.source, capture.output, scene_version="v4", scenes=scenes)
    assert not (capture.output / material_stage.RECEIPT_FILE).exists()
    with pytest.raises(ValueError, match="Unknown scene version"):
        recover_preview_materials(capture.source, tmp_path / "other", scene_version="v9", scenes=scenes)
