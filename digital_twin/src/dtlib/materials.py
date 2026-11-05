"""Measured-material authoring mechanics: one Material prim carrying an MDL surface and a UsdPreviewSurface interchange fallback under a materialModel variant set."""

from __future__ import annotations

from pxr import Sdf, Usd, UsdShade  # material, shader and variant authoring

VARIANT_SET = "materialModel"
MDL_VARIANT = "mdl"
PREVIEW_VARIANT = "preview"
# MDL inputs that read a tangent-space normal map; untagged, RTX decodes an 8-bit map as sRGB and bends every normal
NORMAL_MAP_INPUTS = ("normalmap_texture", "geometry_normal_image")


def author_material(
    stage: Usd.Stage,
    path: str,
    *,
    mdl_module: str,
    mdl_identifier: str,
    mdl_inputs: list[tuple[str, Sdf.ValueTypeName, object]],
    preview_color: tuple[float, float, float],
    preview_roughness: float,
    preview_metallic: float,
) -> UsdShade.Material:
    """Define a material whose mdl variant carries the physically grounded shader and whose preview variant carries the interchange fallback."""
    material = UsdShade.Material.Define(stage, path)
    prim = material.GetPrim()
    variant_set = prim.GetVariantSets().AddVariantSet(VARIANT_SET)
    variant_set.AddVariant(MDL_VARIANT)
    variant_set.AddVariant(PREVIEW_VARIANT)

    variant_set.SetVariantSelection(MDL_VARIANT)
    with variant_set.GetVariantEditContext():
        shader = UsdShade.Shader.Define(stage, f"{path}/MdlSurface")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        # A bare module name resolves through the renderer's MDL search path inside the pinned container, never the filesystem.
        shader.SetSourceAsset(Sdf.AssetPath(mdl_module), "mdl")
        shader.SetSourceAssetSubIdentifier(mdl_identifier, "mdl")
        for name, type_name, value in mdl_inputs:
            held = shader.CreateInput(name, type_name)
            held.Set(value)
            if name in NORMAL_MAP_INPUTS and type_name == Sdf.ValueTypeNames.Asset:
                held.GetAttr().SetColorSpace("raw")
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")

    variant_set.SetVariantSelection(PREVIEW_VARIANT)
    with variant_set.GetVariantEditContext():
        preview = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
        preview.CreateIdAttr("UsdPreviewSurface")
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(tuple(float(v) for v in preview_color))
        preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(preview_roughness))
        preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(preview_metallic))
        material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")

    variant_set.SetVariantSelection(MDL_VARIANT)
    surface, _, _ = material.ComputeSurfaceSource("mdl")
    if not surface:
        raise RuntimeError(f"material {path} did not resolve an mdl surface source after authoring")
    return material
