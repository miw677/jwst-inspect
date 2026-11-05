"""Author a wrapper stage over a pinned release that selects one materialModel variant on every material carrying the set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pxr import Sdf, Usd, UsdGeom, UsdShade

from dtlib.materials import VARIANT_SET


class VariantError(RuntimeError):
    """Raised when the release does not carry the variant a lane asks for."""


def variant_prims(stage: Usd.Stage, variant_set: str = VARIANT_SET) -> dict[str, list[str]]:
    """Every prim carrying the variant set, with the selections it offers."""
    found: dict[str, list[str]] = {}
    for prim in stage.Traverse():
        sets = prim.GetVariantSets()
        if sets.HasVariantSet(variant_set):
            found[str(prim.GetPath())] = list(sets.GetVariantSet(variant_set).GetVariantNames())
    return found


DETAIL_NORMAL_ATTR = "material:detailNormalMap"
DETAIL_UV_PRIMVAR = "st"


def detail_normal_maps(stage: Usd.Stage) -> list[dict[str, str]]:
    """Every material declaring a detail normal map, with the map resolved against the layer that authors it."""
    found = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        attr = prim.GetAttribute(DETAIL_NORMAL_ATTR)
        value = attr.Get() if attr else None
        if not value:
            continue
        layer = attr.GetPropertyStack()[0].layer
        path = Path(layer.ComputeAbsolutePath(str(value)))
        if not path.is_file():
            raise VariantError(f"{prim.GetPath()} declares {DETAIL_NORMAL_ATTR}={value!r}, which resolves to the missing file {path}")
        found.append({"material": str(prim.GetPath()), "texture": str(path)})
    return found


def _wire_detail_normals(stage: Usd.Stage, maps: list[dict[str, str]]) -> list[dict[str, str]]:
    """Connect each declared detail normal map, as a raw tangent-space texture read at st, to its material's UsdPreviewSurface normal input."""
    wired = []
    for entry in maps:
        material = UsdShade.Material(stage.GetPrimAtPath(entry["material"]))
        surface = material.ComputeSurfaceSource()[0]
        if not surface or surface.GetIdAttr().Get() != "UsdPreviewSurface":
            raise VariantError(f"{entry['material']} has no UsdPreviewSurface under the selected variant to carry its detail normal map")
        base = material.GetPath()
        reader = UsdShade.Shader.Define(stage, base.AppendChild("DetailNormalSt"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(DETAIL_UV_PRIMVAR)
        texture = UsdShade.Shader.Define(stage, base.AppendChild("DetailNormalTexture"))
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(entry["texture"]))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2.0, 2.0, 2.0, 1.0))
        texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1.0, -1.0, -1.0, 0.0))
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float2)
        surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(), "rgb", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
        wired.append({"shader": str(surface.GetPath()), "texture": entry["texture"]})
    return wired


def author_wrapper(release_stage: Path, out_usda: Path, *, selection: str, variant_set: str = VARIANT_SET, drop_normal_inputs: bool = False, detail_normals: bool = False) -> dict[str, Any]:
    """Write a stage that sublayers the release and overrides the variant selection on every carrying prim, carrying the release's units and up axis."""
    release = Usd.Stage.Open(str(release_stage))
    if release is None:
        raise VariantError(f"release stage did not open: {release_stage}")
    prims = variant_prims(release, variant_set)
    if not prims:
        raise VariantError(f"{release_stage} carries no {variant_set!r} variant set on any prim")
    refused = sorted(path for path, names in prims.items() if selection not in names)
    if refused:
        raise VariantError(f"{len(refused)} prims do not offer {variant_set}={selection!r}: {refused[:5]}")
    out_usda.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(out_usda))
    layer.subLayerPaths.append(str(release_stage))
    root = release.GetRootLayer()
    layer.defaultPrim = root.defaultPrim
    # a wrapper that declares no units is read in centimetres whatever its sublayers say, so the release's travel with it
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, UsdGeom.GetStageMetersPerUnit(release))
    layer.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, UsdGeom.GetStageUpAxis(release))
    for path in sorted(prims):
        spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(path))
        spec.specifier = Sdf.SpecifierOver
        spec.variantSelections[variant_set] = selection
    layer.customLayerData = {"dt:wrapper": {"release": str(release_stage), "variantSet": variant_set, "selection": selection, "prims": len(prims)}}
    layer.Save()
    check = Usd.Stage.Open(str(out_usda))
    held = {path: check.GetPrimAtPath(path).GetVariantSets().GetVariantSet(variant_set).GetVariantSelection() for path in prims}
    wrong = sorted(path for path, value in held.items() if value != selection)
    if wrong:
        raise VariantError(f"the wrapper did not hold {variant_set}={selection!r} on {wrong[:5]}")
    if UsdGeom.GetStageMetersPerUnit(check) != UsdGeom.GetStageMetersPerUnit(release) or UsdGeom.GetStageUpAxis(check) != UsdGeom.GetStageUpAxis(release):
        raise VariantError("the wrapper's units or up axis differ from the release's after reopening")
    dropped = []
    if drop_normal_inputs:
        # an explicit empty connection list in the wrapper outranks the variant's, so every renderer reads the default normal
        check.SetEditTarget(check.GetRootLayer())
        for shader, texture in connected_normal_inputs(check):
            UsdShade.Shader(check.GetPrimAtPath(shader)).GetInput("normal").GetAttr().SetConnections([])
            dropped.append({"shader": shader, "texture": texture})
        check.GetRootLayer().customLayerData = {"dt:wrapper": {**layer.customLayerData["dt:wrapper"], "normalInputsDropped": len(dropped)}}
        check.GetRootLayer().Save()
        remaining = connected_normal_inputs(Usd.Stage.Open(str(out_usda)))
        if remaining:
            raise VariantError(f"the wrapper still connects {len(remaining)} UsdPreviewSurface normal inputs after dropping them: {remaining[:3]}")
    wired = []
    if detail_normals:
        if drop_normal_inputs:
            raise VariantError("a wrapper either drops the preview normal inputs or wires the detail normal maps into them, not both")
        maps = detail_normal_maps(check)
        if not maps:
            raise VariantError(f"{release_stage} declares no {DETAIL_NORMAL_ATTR} on any material, so there is no detail to wire")
        check.SetEditTarget(check.GetRootLayer())
        wired = _wire_detail_normals(check, maps)
        check.GetRootLayer().customLayerData = {"dt:wrapper": {**check.GetRootLayer().customLayerData["dt:wrapper"], "detailNormalsWired": len(wired)}}
        check.GetRootLayer().Save()
        held_detail = dict(connected_normal_inputs(Usd.Stage.Open(str(out_usda))))
        missing = [w for w in wired if held_detail.get(w["shader"]) != w["texture"]]
        if missing:
            raise VariantError(f"the wrapper does not hold {len(missing)} of {len(wired)} detail normal connections after reopening: {missing[:3]}")
    normal_inputs = {"dropped": drop_normal_inputs, "count": len(dropped), "textures": sorted({d["texture"] for d in dropped}), "shaders": [d["shader"] for d in dropped], "detail": detail_normals, "detail_count": len(wired), "detail_textures": sorted({w["texture"] for w in wired}), "detail_shaders": [w["shader"] for w in wired]}
    return {"path": str(out_usda), "release": str(release_stage), "variant_set": variant_set, "selection": selection, "prims": sorted(prims), "meters_per_unit": UsdGeom.GetStageMetersPerUnit(check), "up_axis": str(UsdGeom.GetStageUpAxis(check)), "normal_inputs": normal_inputs}


def connected_normal_inputs(stage: Usd.Stage) -> list[tuple[str, str]]:
    """Every UsdPreviewSurface whose normal input is connected, with the file its source texture reads."""
    found = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader":
            continue
        shader = UsdShade.Shader(prim)
        if shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        normal = shader.GetInput("normal")
        if not normal or not normal.HasConnectedSource():
            continue
        source = normal.GetConnectedSources()[0][0].source
        file_input = UsdShade.Shader(source.GetPrim()).GetInput("file")
        asset = file_input.Get() if file_input else None
        found.append((str(prim.GetPath()), str(asset.path) if asset is not None else str(source.GetPath())))
    return found
