"""Recover the authored preview materials that a flattened capture scene lost, for the Raster renderer only.

A capture source keeps source_scene.usdc flattened with every Group 1 material's 'mdl' variant baked in, so Raster
finds no UsdPreviewSurface and renders grey. This step re-references each bound material from the exact locked asset
the flight used (every layer checked against the manifest's source_layers SHA-256), selects its authored 'preview'
variant, and gives the Inspector's MDL-only materials an explicit, recorded UsdPreviewSurface approximation.
Geometry, bindings (whole-mesh and per-face GeomSubset), lights and cameras are proven unchanged, and the source
directory is never written. The source manifest is read through source_index.load_source, the one owner of the
capture-source schema and lighting checks. With --normal-maps the Inspector's OmniPBR normal textures are kept and
each target material's MDL normal image (Group 1's membrane wrinkle and MLI crinkle detail maps) is wired into its
preview normal exactly as the MDL reads it (detail_normal_plan); the Inspector's OmniSurface normal image stays
omitted (NORMAL_MAP_SCOPE, in the receipt). Without it no preview normal is connected.
With --scene-version v3 or v4 the capture's v2 scene first takes that Group 1 version's changes (capture.scene_versions:
v3 reads the detail normal images raw, v4 also rebinds the silver-MLI parts to black Kapton), so the later version's
appearance renders from the v2 captures; the receipt records every change and the derivation files.

Writes <output>/raster_material_stage.usdc, then material_recovery.json last: the receipt is the only completion
marker. A stage without a receipt is an interrupted attempt and is rebuilt, so a requeued job simply reruns; an output
that already holds a receipt is refused. Renderers open a stage through stage_receipt(), which re-checks the stage
bytes, and take the normal-map choice from the receipt's normal_maps, never from a switch of their own.
One writer per output directory (render jobs hold a lock). CPU only, from the package root:
    python -m G2_benchmark.capture.material_stage --source <captures>/sources/capture_<id> --output <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import uuid

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture import scene_versions
from G2_benchmark.capture.source_index import file_sha256, load_source


# ========================================================================================================
# OUTPUT CONTRACT AND SHADER RULES
# ========================================================================================================
SCHEMA = "g3-raster-material-recovery-v1"
STAGE_FILE = "raster_material_stage.usdc"
RECEIPT_FILE = "material_recovery.json"
# A stage export in progress. USD picks its writer from the extension, so the token sits before '.usdc'.
TEMPORARY_STAGE_PATTERN = "raster_material_stage.{token}.tmp.usdc"
# atomic_json's own temporary receipt, left behind only when a process is killed while writing it.
TEMPORARY_RECEIPT_GLOB = RECEIPT_FILE + ".*.tmp"
MATERIAL_VARIANT_SET = "materialModel"
PREVIEW_VARIANT = "preview"
# The only shader nodes the Raster arm evaluates; any other node in an authored preview network is refused.
RASTER_SHADER_IDS = ("UsdPreviewSurface", "UsdUVTexture", "UsdPrimvarReader_float2")
SHADING_PRIM_TYPES = ("Material", "Shader", "NodeGraph", "Scope")
TEXTURE_SHA_SCOPE = "first_observed_recovery_bytes_not_original_capture_texture_hashes"
# How each MDL surface reads its tangent-space normal image (Isaac Sim's OmniSurface.mdl with OmniImage.mdl, and
# OmniPBR.mdl with OmniPBRBase.mdl): the image and strength inputs, the strength model, and the texture-coordinate
# and tangent-convention inputs with the defaults under which the map is read at the mesh st (uv set 0, no offset,
# scale, rotation or flip, repeating). None marks an enum input that must stay unauthored.
_OMNIPBR_DETAIL = {
    "image": "normalmap_texture", "strength": "bump_factor", "model": "omnipbr",
    "defaults": {"flip_tangent_u": False, "flip_tangent_v": True, "project_uvw": False, "uv_space_index": 0,
                 "texture_translate": (0.0, 0.0), "texture_rotate": 0.0, "texture_scale": (1.0, 1.0),
                 "detail_normalmap_texture": None}}
DETAIL_NORMAL_INPUTS = {
    "OmniSurface": {
        "image": "geometry_normal_image", "strength": "geometry_normal_strength", "model": "omnisurface",
        "defaults": {"geometry_normal_image_flip_r_channel": False, "geometry_normal_image_flip_g_channel": False,
                     "geometry_normal_image_flip_b_channel": False, "geometry_tangent_bitangent_mapping": None,
                     "uvw_texture_coordinate_system": None, "uvw_uv_set": 0, "uvw_use_uv_coords": False,
                     "uvw_s_offset": 0.0, "uvw_t_offset": 0.0, "uvw_s_scale": 1.0, "uvw_t_scale": 1.0,
                     "uvw_s_flip": False, "uvw_t_flip": False, "uvw_swap_st": False, "uvw_s_wrap": None,
                     "uvw_t_wrap": None}},
    "OmniPBR": _OMNIPBR_DETAIL, "OmniPBR_ClearCoat": _OMNIPBR_DETAIL,
}
DETAIL_NORMAL_TILING = {"coordinates": "mesh primvar st (MDL uv set 0)", "scale": [1.0, 1.0], "offset": [0.0, 0.0],
                        "rotation_deg": 0.0, "wrap": "repeat"}
DETAIL_NORMAL_CONVENTION = ("tangent-space RGB with green toward -v (OmniSurface flip_g_channel false, OmniPBR "
                            "flip_tangent_v true); MDL strength folded into the UsdUVTexture scale and bias")
# How RTX reads an 8-bit MDL normal image by its colorSpace metadata (lower case), as the preview texture's
# sourceColorSpace. Unauthored or 'auto' decodes sRGB despite the inputs' anno::usage("normal"): measured on
# 2026-10-23 against RTX single-light renders, where only sRGB-decoded membrane maps reproduced the sunshield's
# highlights; 'raw' (as the Inspector's maps author it) reads the texels as data. Any other space is refused.
NORMAL_IMAGE_SOURCE_COLOR_SPACES = {"": "sRGB", "auto": "sRGB", "srgb": "sRGB", "raw": "raw"}
# Every Omni surface also widens its specular lobe by the normal map's own roughness (OmniImage's
# tangent_space_normal_roughness_lookup, for textures Kit packs with per-mip roughness), scaled by this input; the
# Raster does not model it, so it is only recorded.
NORMAL_ROUGHNESS_INPUT, NORMAL_ROUGHNESS_DEFAULT = "geometry_normal_roughness_strength", 1.0
# What normal_maps=True wires, recorded in the receipt: the Inspector's OmniSurface keeps its earlier handling.
NORMAL_MAP_SCOPE = ("target materials: each MDL normal image as materials[].detail_normal; Inspector MDL "
                    "approximations: OmniPBR normalmap_texture only, an OmniSurface geometry_normal_image stays in "
                    "its mdl_approximation omitted_inputs")


# ========================================================================================================
# ENTRY POINTS: RECOVER ONE CAPTURE SOURCE, OPEN A COMPLETED STAGE AND COMMAND LINE
# ========================================================================================================
def recover_preview_materials(source_dir, output_dir, *, normal_maps: bool = False, scene_version: str | None = None,
                              scenes=scene_versions.SCENES) -> dict:
    """Write the Raster material stage, then its receipt, for one capture source; return the receipt.

    scene_version (v3 or v4) applies that Group 1 version's changes to the capture's v2 scene first
    (capture.scene_versions, read from scenes; the RTX scene-version check applies the same), so the materials
    recovered are those version's bindings and normal-image colour spaces; the receipt records every change.

    normal_maps keeps the Inspector's authored OmniPBR normal textures and wires each target material's MDL normal
    image into its preview normal (recorded per material as 'detail_normal'); off, no preview normal is connected
    and Group 1's material:detailNormalMap declarations stay metadata only.
    """
    from pxr import Sdf, Usd

    source_dir, output_dir = Path(source_dir).resolve(strict=True), Path(output_dir).resolve()
    stage_path, receipt_path = output_dir / STAGE_FILE, output_dir / RECEIPT_FILE
    if output_dir.is_relative_to(source_dir):
        raise ValueError(f"Material recovery must not write inside its immutable source: {output_dir}")
    if receipt_path.exists():
        raise FileExistsError(f"Material recovery receipt already exists (completed run): {receipt_path}")
    _discard_incomplete_attempt(output_dir)
    manifest, scene_path = _source_scene(source_dir)
    assets, bindings = source_assets(manifest)
    asset_stages, candidates = _material_candidates(assets, bindings)

    # Edits go to an anonymous session layer: the on-disk source scene is never an edit target.
    session = Sdf.Layer.CreateAnonymous("raster_material_session.usda")
    stage = Usd.Stage.Open(Sdf.Layer.FindOrOpen(str(scene_path)), session)
    stage.SetEditTarget(session)
    changes = scene_versions.corrections(scene_version, scenes) if scene_version else None
    applied = scene_versions.apply(stage, changes) if changes else []
    before = _nonmaterial_sha256(stage)
    recovered = [_recover_material(stage, destination, material, candidates, inspector_asset=assets[1],
                                   bindings=bindings, normal_maps=normal_maps)
                 for destination, material in _bound_materials(stage)]
    # Variant selections and references may load further layers, so bind the completed dependency closure. The
    # source scene is part of it, which also proves its bytes are unchanged.
    allowed = {**bindings, scene_path: manifest["scene_sha256"]}
    for checked in (*asset_stages, stage):
        _require_bound_layers(checked, allowed)
    after = _nonmaterial_sha256(stage)
    if after != before:
        raise ValueError("Material recovery altered geometry, bindings, cameras, lights or other scene state")

    stage_sha256 = _publish_stage(stage, stage_path)
    receipt = {
        "schema": SCHEMA, "source_scene_modified": False, "original_pair_modified": False,
        "source_scene_sha256": manifest["scene_sha256"], "source_capture_run_id": manifest["capture_run_id"],
        "requires_visual_qualification": True, "appearance_equivalent_to_mdl": False,
        "normal_maps": bool(normal_maps), "normal_map_scope": NORMAL_MAP_SCOPE if normal_maps else None,
        "scene_version": scene_version, "scene_changes": applied,
        "scene_derivations": changes["derivations"] if changes else [],
        "nonmaterial_sha256_before": before, "nonmaterial_sha256_after": after,
        "materials": recovered, "count": len(recovered),
        "private_stage": str(stage_path), "private_stage_sha256": stage_sha256,
        "model_invoked": False, "texture_sha_scope": TEXTURE_SHA_SCOPE,
        "implementation": {"path": str(Path(__file__).resolve()), "sha256": file_sha256(__file__)},
        "source_assets": [{"path": str(path), "sha256": bindings[path]} for path in assets],
    }
    atomic_json(receipt_path, receipt, nonfinite="error")
    return receipt


def stage_receipt(stage_path) -> dict:
    """Return the receipt of a completed material stage; refuse a stage without one or whose bytes changed."""
    stage_path = Path(stage_path).resolve(strict=True)
    receipt_path = stage_path.parent / RECEIPT_FILE
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Material stage has no completion receipt (interrupted recovery?): {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != SCHEMA:
        raise ValueError(f"Not a {SCHEMA} receipt: {receipt_path}")
    if file_sha256(stage_path) != receipt["private_stage_sha256"]:
        raise ValueError(f"Material stage bytes differ from its receipt: {stage_path}")
    return receipt


def main(argv=None) -> int:
    """Recover one capture source's Raster material stage; a completed output is never overwritten."""
    parser = argparse.ArgumentParser(description="Recover authored preview materials for one capture source")
    parser.add_argument("--source", type=Path, required=True, help="capture source directory (sources/capture_<id>)")
    parser.add_argument("--output", type=Path, required=True,
                        help="output directory; refused if it already holds a completed recovery (receipt)")
    parser.add_argument("--normal-maps", action="store_true",
                        help="keep the Inspector's normal textures and wire the targets' MDL detail normal maps "
                             "(default: off)")
    parser.add_argument("--scene-version", choices=sorted(set(scene_versions.DERIVATIONS) - {"v2"}),
                        help="apply this Group 1 scene version's changes to the capture's v2 scene first "
                             "(default: the capture's own scene)")
    parser.add_argument("--scenes", type=Path, default=scene_versions.SCENES,
                        help="Group 1's scene versions folder (each holds DERIVATION.json)")
    args = parser.parse_args(argv)
    try:
        receipt = recover_preview_materials(args.source, args.output, normal_maps=args.normal_maps,
                                            scene_version=args.scene_version, scenes=args.scenes)
    except (OSError, ValueError, KeyError, RuntimeError) as error:  # pxr Tf.ErrorException is a RuntimeError.
        parser.exit(1, f"Material recovery: {error}\n")
    print(json.dumps({key: receipt[key] for key in ("private_stage", "private_stage_sha256", "count")}))
    return 0


# ========================================================================================================
# SOURCE ASSET BINDING: SOURCE SCENE, LOCKED LAYERS, ASSET STAGES AND MATERIAL CANDIDATES
# ========================================================================================================
def _source_scene(source_dir: Path) -> tuple[dict, Path]:
    """Return the source manifest and its scene path, refusing a scene outside the source or with other bytes."""
    manifest, _ = load_source(source_dir, verify=False)
    scene_path = (source_dir / manifest["scene_file"]).resolve(strict=True)
    if not scene_path.is_relative_to(source_dir):
        raise ValueError(f"Source scene is outside its capture source: {scene_path}")
    if file_sha256(scene_path) != manifest["scene_sha256"]:
        raise ValueError(f"Source scene differs from the manifest SHA-256: {scene_path}")
    return manifest, scene_path


def source_assets(manifest: dict) -> tuple[list[Path], dict[Path, str]]:
    """Return the target and Inspector assets plus {layer path: SHA-256}, re-hashing every bound source layer."""
    contract = manifest["scene"]["source_contract"]
    paths = [contract["surface_survey"]["asset"], contract["inspector"]["asset_usd"]]
    bindings = {}
    for row in manifest["source_layers"]:
        if not row.get("path"):
            continue  # Anonymous runtime layers have no file to bind.
        path = Path(row["path"]).resolve(strict=True)
        if path in bindings and bindings[path] != row["sha256"]:
            raise ValueError(f"Conflicting original asset SHA: {path}")
        bindings[path] = row["sha256"]
    for path, expected in bindings.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Original asset dependency changed: {path}")
    selected = [Path(value).resolve(strict=True) for value in paths]
    if len(set(selected)) != len(selected) or any(path not in bindings for path in selected):
        raise ValueError("Target and Inspector assets require distinct original source-layer bindings")
    return selected, bindings


def _material_candidates(assets, bindings):
    """Open each bound asset and list the Material prims of its Looks subtrees, keyed by path suffix."""
    from pxr import Usd, UsdShade

    stages, candidates = [], []
    for asset in assets:
        source = Usd.Stage.Open(str(asset))
        if not source or not source.GetDefaultPrim():
            raise ValueError(f"Original asset has no usable default prim: {asset}")
        _require_bound_layers(source, bindings)
        # Preview selections on an asset only verify the expected network; they stay in its anonymous session.
        source.SetEditTarget(source.GetSessionLayer())
        root = str(source.GetDefaultPrim().GetPath())
        for prim in source.Traverse():
            if not prim.IsA(UsdShade.Material):
                continue
            path = str(prim.GetPath())
            if not path.startswith(root + "/"):
                raise ValueError(f"Material is outside its source default prim: {path}")
            # The Inspector mounts /World/VeritasH under Inspector/Visual while the target mounts /World, so the
            # authored Looks subtree is the shared namespace contract; names alone never match.
            parts = path.split("/")
            if "Looks" not in parts:
                continue  # Physics and debug materials are not renderer material candidates.
            suffix = "/" + "/".join(parts[parts.index("Looks"):])
            candidates.append({"asset": str(asset), "path": path, "suffix": suffix,
                               "material": UsdShade.Material(prim), "original_signature": None})
        stages.append(source)
    return stages, candidates


def _require_bound_layers(stage, allowed):
    """Refuse a stage that composes any file layer outside {path: SHA-256} or whose bytes changed."""
    for layer in stage.GetUsedLayers():
        if layer.realPath:
            path = Path(layer.realPath).resolve(strict=True)
            if path not in allowed or file_sha256(path) != allowed[path]:
                raise ValueError(f"USD layer is not a bound, unchanged source layer: {path}")


def material_candidate(destination: str, candidates: list[dict]) -> dict:
    """Match an exact material suffix below the asset default prim, never a colour or label guess."""
    matches = [row for row in candidates if destination.endswith(row["suffix"])]
    if len(matches) != 1:
        raise ValueError(f"Require one original material for {destination}; found {len(matches)}")
    return matches[0]


# ========================================================================================================
# MATERIAL CHECKS: SUBTREE SAFETY, SIGNATURES AND THE NON-MATERIAL INVARIANT
# ========================================================================================================
def _safe_material_subtree(material):
    """Reject hidden geometry, lights or external relationships before a material reference is admitted."""
    from pxr import Usd

    base = material.GetPath()
    for prim in Usd.PrimRange(material.GetPrim()):
        if prim.GetTypeName() not in SHADING_PRIM_TYPES:
            raise ValueError(f"Non-shading prim inside a material subtree: {prim.GetPath()}")
        for attr in prim.GetAttributes():
            if any(not path.HasPrefix(base) for path in attr.GetConnections()):
                raise ValueError(f"Material connection escapes its subtree: {attr.GetPath()}")
        for relation in prim.GetRelationships():
            if any(not path.HasPrefix(base) for path in relation.GetTargets()):
                raise ValueError(f"Material relationship escapes its subtree: {relation.GetPath()}")


def _value(value):
    """Normalize scalar, vector and asset values for a lossless JSON comparison; refuse any other type."""
    if hasattr(value, "resolvedPath") and hasattr(value, "path"):
        return {"asset": value.resolvedPath or value.path}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    try:
        items = list(value)
    except TypeError:
        raise ValueError(f"Unsupported value type in a material comparison: {type(value).__name__}") from None
    return [_value(item) for item in items]


def _material_signature(material):
    """Describe the material:* metadata and the MDL surface shader, relative to the material path."""
    base = material.GetPath()
    shader = material.ComputeSurfaceSource("mdl")[0] or material.ComputeSurfaceSource()[0]
    if not shader:
        raise ValueError(f"Original material has no surface source: {base}")
    values = {}
    for prim in (material.GetPrim(), shader.GetPrim()):
        for attr in prim.GetAttributes():
            if prim == material.GetPrim() and not attr.GetName().startswith("material:"):
                continue
            values[str(attr.GetPath().MakeRelativePath(base))] = {
                "type": str(attr.GetTypeName()), "value": _value(attr.Get()),
                "connections": [str(path.MakeRelativePath(base)) for path in attr.GetConnections()],
            }
    return json.dumps(values, sort_keys=True, allow_nan=False)


def _preview_signature(material):
    """Describe the composed preview network and hash its textures; refuse nodes the Raster arm cannot evaluate."""
    from pxr import UsdShade

    base = material.GetPath()
    pending = [material.ComputeSurfaceSource()[0]]
    result, textures = {}, []
    while pending:
        shader = pending.pop()
        if not shader or not shader.GetPath().HasPrefix(base):
            raise ValueError(f"Preview network escapes its original material subtree: {base}")
        key = str(shader.GetPath().MakeRelativePath(base))
        if key in result:
            continue
        shader_id = shader.GetIdAttr().Get()
        if shader_id not in RASTER_SHADER_IDS:
            raise ValueError(f"Raster cannot evaluate this authored shader: {shader.GetPath()} {shader_id}")
        inputs = {}
        for item in shader.GetInputs():
            inputs[item.GetBaseName()] = {"type": str(item.GetTypeName()), "value": _value(item.Get()),
                                         "connections": [str(path.MakeRelativePath(base))
                                                         for path in item.GetAttr().GetConnections()]}
            if item.HasConnectedSource():
                source, channel, _ = item.GetConnectedSource()
                connected = UsdShade.Shader(source.GetPrim())
                connected_id = connected.GetIdAttr().Get()
                if shader_id == "UsdPreviewSurface":
                    if connected_id != "UsdUVTexture" or str(channel) not in ("rgb", "r", "g", "b", "a"):
                        raise ValueError("Raster requires direct PreviewSurface-to-UsdUVTexture inputs")
                elif shader_id == "UsdUVTexture":
                    if (item.GetBaseName() != "st" or connected_id != "UsdPrimvarReader_float2"
                            or str(channel) != "result"):
                        raise ValueError("Raster requires direct texture st primvar coordinates")
                else:
                    raise ValueError("Raster does not evaluate connected primvar names")
                pending.append(connected)
        result[key] = {"id": shader_id, "inputs": inputs}
        if shader_id == "UsdUVTexture":
            for name in ("wrapS", "wrapT"):
                wrapping = shader.GetInput(name)
                if wrapping and wrapping.Get() != "repeat":
                    raise ValueError("Raster supports repeating texture coordinates only")
            asset = shader.GetInput("file").Get() if shader.GetInput("file") else None
            if not asset or not asset.resolvedPath:
                raise ValueError(f"Authored preview texture is unresolved: {shader.GetPath()}")
            path = Path(asset.resolvedPath).resolve(strict=True)
            textures.append({"path": str(path), "sha256": file_sha256(path)})
        elif shader_id == "UsdPrimvarReader_float2":
            if not shader.GetInput("varname") or shader.GetInput("varname").Get() != "st":
                raise ValueError("Raster only reads the mesh st primvar")
    return json.dumps(result, sort_keys=True, allow_nan=False), textures


def _nonmaterial_sha256(stage):
    """Hash all composed scene content outside Material prims, including mesh bindings, lights and cameras."""
    from pxr import Usd, UsdShade

    layer = stage.Flatten(addSourceFileComment=False)
    copy = Usd.Stage.Open(layer)
    for path in [prim.GetPath() for prim in copy.Traverse() if prim.IsA(UsdShade.Material)]:
        copy.RemovePrim(path)
    return hashlib.sha256(layer.ExportToString().encode()).hexdigest()


# ========================================================================================================
# PREVIEW RECOVERY: BOUND MATERIALS, ASSET REFERENCES AND INSPECTOR MDL APPROXIMATION
# ========================================================================================================
def _bound_materials(stage):
    """Return sorted (path, material) pairs bound to visible default/render-purpose meshes or their face subsets."""
    from pxr import Usd, UsdGeom, UsdShade

    bound = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if (imageable.ComputeVisibility() == UsdGeom.Tokens.invisible
                or imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)):
            continue
        # A materialBind GeomSubset can bind a material that no whole mesh binds; it shares its mesh's filter.
        subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
        for target in (prim, *(subset.GetPrim() for subset in subsets)):
            material, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()
            if material:
                bound[str(material.GetPath())] = material
    if not bound:
        raise ValueError("Captured source contains no bound materials")
    return sorted(bound.items())


def _recover_material(stage, destination, material, candidates, *, inspector_asset, bindings, normal_maps):
    """Restore one bound material's preview by asset reference or by MDL approximation; return its record."""
    from pxr import Sdf

    row = material_candidate(destination, candidates)
    source_material = row["material"]
    _safe_material_subtree(material)
    _safe_material_subtree(source_material)
    if row["original_signature"] is None:
        row["original_signature"] = _material_signature(source_material)
    if _material_signature(material) != row["original_signature"]:
        raise ValueError(f"Captured material differs from its exact original source: {destination}")
    variants = source_material.GetPrim().GetVariantSets()
    has_preview_variant = variants.HasVariantSet(MATERIAL_VARIANT_SET)
    conversion = None
    if has_preview_variant:
        if PREVIEW_VARIANT not in variants.GetVariantSet(MATERIAL_VARIANT_SET).GetVariantNames():
            raise ValueError(f"Original material lacks an authored preview variant: {row['path']}")
        variants.GetVariantSet(MATERIAL_VARIANT_SET).SetVariantSelection(PREVIEW_VARIANT)
        _safe_material_subtree(source_material)
    else:
        source_preview = source_material.ComputeSurfaceSource()[0]
        if not source_preview or source_preview.GetIdAttr().Get() != "UsdPreviewSurface":
            if Path(row["asset"]) != inspector_asset:
                raise ValueError(f"Target material has no authored PreviewSurface: {row['path']}")
            conversion = _author_mdl_preview(stage, material, source_material, normal_maps=normal_maps)
    if conversion is None:
        # The flattened MDL opinions stay for RTX; the reference adds the asset's own preview network.
        material.GetPrim().GetReferences().AddReference(row["asset"], Sdf.Path(row["path"]))
        if has_preview_variant:
            material.GetPrim().GetVariantSets().GetVariantSet(MATERIAL_VARIANT_SET).SetVariantSelection(
                PREVIEW_VARIANT)

    surface = material.ComputeSurfaceSource()[0]
    if not surface or surface.GetIdAttr().Get() != "UsdPreviewSurface":
        raise ValueError(f"Restored material does not resolve a PreviewSurface: {destination}")
    if conversion is None and _preview_signature(material)[0] != _preview_signature(source_material)[0]:
        raise ValueError(f"A stronger captured opinion changed the authored preview network: {destination}")
    normal = surface.GetInput("normal")
    if not normal_maps and normal and normal.HasConnectedSource():
        raise ValueError(f"Authored preview wires a normal map while normal maps are off: {destination}")
    # The Inspector's approximation already carries its OmniPBR normal; a referenced preview gets the MDL's map.
    detail_normal = None
    if normal_maps and conversion is None:
        detail_normal = _wire_detail_normal(stage, material, surface, source_material, bindings)
    _safe_material_subtree(material)
    _, textures = _preview_signature(material)
    return {"destination": destination, "source_asset": row["asset"], "source_material": row["path"],
            "source_asset_sha256": bindings[Path(row["asset"])], "surface": str(surface.GetPath()),
            "textures": textures, "mdl_approximation": conversion, "detail_normal": detail_normal}


def mdl_preview_plan(identifier: str, inputs: dict, *, normal_maps: bool) -> dict:
    """Map only explicit opaque MDL inputs to preview inputs; every other authored input is listed as omitted."""
    if identifier in ("OmniPBR", "OmniPBR_ClearCoat"):
        names = {"diffuseColor": "diffuse_color_constant", "metallic": "metallic_constant",
                 "roughness": "reflection_roughness_constant"}
        texture_names = {"diffuseColor": "diffuse_texture", "metallic": "metallic_texture",
                         "roughness": "reflectionroughness_texture"}
        if normal_maps:
            texture_names["normal"] = "normalmap_texture"
    elif identifier == "OmniSurface":
        names = {"diffuseColor": "diffuse_reflection_color", "metallic": "metalness",
                 "roughness": "specular_reflection_roughness"}
        # OmniSurface image alpha/normal-strength semantics differ from OmniPBR: keep its authored constants and
        # report its image inputs as omitted.
        texture_names = {}
    else:
        raise ValueError(f"No explicit authored MDL-to-preview mapping for {identifier}")
    if any(name not in inputs for name in names.values()):
        raise ValueError(f"Missing authored core material parameters for {identifier}")
    constants = {target: inputs[source] for target, source in names.items()}
    consumed = set(names.values())
    textures = {}
    for target, source in texture_names.items():
        if source not in inputs or not inputs[source]:
            continue
        if target in ("metallic", "roughness"):
            influence_name = ("metallic_texture_influence" if target == "metallic"
                              else "reflection_roughness_texture_influence")
            if inputs.get(influence_name) != 1.:
                raise ValueError(f"Only an explicitly full authored texture influence is supported: {source}")
            consumed.add(influence_name)
        if target == "normal" and inputs.get("bump_factor") != 1.:
            raise ValueError("Only explicit unit OmniPBR normal-map strength is supported")
        if target == "normal" and (inputs.get("flip_tangent_u", False) or not inputs.get("flip_tangent_v", True)):
            raise ValueError("An authored nondefault normal-map convention needs an explicit mapping")
        textures[target] = inputs[source]
        consumed.add(source)
        if target == "normal":
            consumed.add("bump_factor")
    if identifier == "OmniSurface" and "diffuse_reflection_weight" in inputs:
        constants["diffuseColor"] = [float(v) * float(inputs["diffuse_reflection_weight"])
                                     for v in constants["diffuseColor"]]
        consumed.add("diffuse_reflection_weight")
    if "specular_reflection_ior" in inputs:
        constants["ior"] = inputs["specular_reflection_ior"]
        consumed.add("specular_reflection_ior")
    return {"identifier": identifier, "constants": constants, "textures": textures, "source_parameters": names,
            "omitted_inputs": {name: _value(value) for name, value in inputs.items() if name not in consumed},
            "equivalent_to_mdl": False,
            "normal_convention": ("OmniPBR documented DirectX default; tangent V inverted for Raster"
                                  if "normal" in textures else None)}


def _author_mdl_preview(stage, material, source_material, *, normal_maps):
    """Author a limited UsdPreviewSurface from the real MDL inputs, with no invented component colours."""
    from pxr import Gf, Sdf, UsdShade

    shader = source_material.ComputeSurfaceSource("mdl")[0]
    if not shader:
        raise ValueError(f"Material has no original MDL shader: {source_material.GetPath()}")
    identifier = shader.GetSourceAssetSubIdentifier("mdl")
    inputs = {}
    for item in shader.GetInputs():
        if item.HasConnectedSource():
            raise ValueError(f"MDL network conversion requires explicit inputs: {item.GetFullName()}")
        inputs[item.GetBaseName()] = item.Get()
    plan = mdl_preview_plan(identifier, inputs, normal_maps=normal_maps)
    preview = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("RasterAuthoredPreview"))
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    for name, value in plan["constants"].items():
        kind = Sdf.ValueTypeNames.Color3f if name == "diffuseColor" else Sdf.ValueTypeNames.Float
        preview.CreateInput(name, kind).Set(Gf.Vec3f(*value) if name == "diffuseColor" else float(value))
    if plan["textures"]:
        reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("RasterAuthoredSt"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for name, asset in plan["textures"].items():
        if not isinstance(asset, Sdf.AssetPath) or not asset.resolvedPath:
            raise ValueError(f"Real MDL texture is unresolved: {source_material.GetPath()} {name}")
        path = Path(asset.resolvedPath).resolve(strict=True)
        texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("RasterAuthored_" + name))
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(
            "sRGB" if name == "diffuseColor" else "raw")
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        channel = "rgb" if name in ("normal", "diffuseColor") else "r"
        texture.CreateOutput(channel, Sdf.ValueTypeNames.Float3 if channel == "rgb" else Sdf.ValueTypeNames.Float)
        if name == "normal":
            # OmniPBR follows the DirectX tangent convention: invert V for the Raster (OpenGL) frame.
            scale, bias = tangent_normal_decode("omnipbr", 1.0)
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(scale)
            texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(bias)
        kind = (Sdf.ValueTypeNames.Normal3f if name == "normal" else
                Sdf.ValueTypeNames.Color3f if name == "diffuseColor" else Sdf.ValueTypeNames.Float)
        preview.CreateInput(name, kind).ConnectToSource(texture.ConnectableAPI(), channel)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
    return {**plan, "constants": {name: _value(value) for name, value in plan["constants"].items()},
            "textures": {name: _value(value) for name, value in plan["textures"].items()}}


# ========================================================================================================
# DETAIL NORMAL MAPS: HOW THE MDL READS ITS NORMAL IMAGE, THE MATCHING DECODE AND THE PREVIEW WIRING
# ========================================================================================================
def detail_normal_plan(identifier: str | None, inputs: dict, connected=(), color_spaces=None) -> dict | None:
    """How an MDL surface applies its tangent-space normal image, as a UsdUVTexture decode; None without an image.

    The Raster turns texel x scale + bias into world space with its tangent frame and renormalises, which is what
    both surfaces do once their strength is folded into scale and bias (tangent_normal_decode). Only the mesh st
    read as in DETAIL_NORMAL_INPUTS is reproduced: another authored texture-coordinate or convention input, a
    connected input, a non-positive strength or an image colorSpace (color_spaces: authored metadata by input name)
    outside NORMAL_IMAGE_SOURCE_COLOR_SPACES is refused, never approximated; the texels are decoded as that table
    says RTX reads them. The normal-induced roughness strength is recorded, not reproduced. An unknown surface is
    refused when it authors any normal image.
    """
    spec = DETAIL_NORMAL_INPUTS.get(identifier)
    if spec is None:
        named = sorted(name for name, value in inputs.items() if "normal" in name and _asset_set(value))
        if named:
            raise ValueError(f"No explicit detail-normal mapping for {identifier} inputs {named}")
        return None
    wired = sorted({spec["image"], spec["strength"], *spec["defaults"]} & set(connected))
    if wired and (spec["image"] in wired or _asset_set(inputs.get(spec["image"]))):
        raise ValueError(f"{identifier} detail normal needs explicit inputs; connected: {wired}")
    if not _asset_set(inputs.get(spec["image"])):
        return None
    strength = inputs.get(spec["strength"], 1.0)
    if (isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength)
            or strength <= 0):
        raise ValueError(f"{identifier} {spec['strength']} must be a finite number > 0, not {strength!r}")
    authored = {}
    for name, default in spec["defaults"].items():
        value = inputs.get(name)
        if value is None or (hasattr(value, "path") and not _asset_set(value)):
            continue
        if default is None or _value(value) != _value(default):
            raise ValueError(f"{identifier} {name}={_value(value)!r} changes how the detail normal map is read; "
                             "it needs an explicit mapping")
        authored[name] = _value(value)
    space = str((color_spaces or {}).get(spec["image"]) or "")
    source_color_space = NORMAL_IMAGE_SOURCE_COLOR_SPACES.get(space.lower())
    if source_color_space is None:
        raise ValueError(f"{identifier} {spec['image']} has colorSpace {space!r}; a normal image is read as "
                         f"{sorted(set(NORMAL_IMAGE_SOURCE_COLOR_SPACES.values()))} only")
    roughness = inputs.get(NORMAL_ROUGHNESS_INPUT)
    scale, bias = tangent_normal_decode(spec["model"], float(strength))
    return {"identifier": identifier, "image_input": spec["image"], "image": inputs[spec["image"]],
            "strength_input": spec["strength"], "strength": float(strength), "strength_model": spec["model"],
            "scale": scale, "bias": bias, "convention": DETAIL_NORMAL_CONVENTION, "tiling": dict(DETAIL_NORMAL_TILING),
            "authored_defaults": authored, "color_space": space or "auto", "source_color_space": source_color_space,
            "normal_roughness_strength": {"input": NORMAL_ROUGHNESS_INPUT, "authored": roughness is not None,
                                          "value": NORMAL_ROUGHNESS_DEFAULT if roughness is None else _value(roughness),
                                          "modelled_by_raster": False}}


def tangent_normal_decode(model: str, strength: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """UsdUVTexture (scale, bias) that turn a texel t into the MDL's tangent-space vector before normalisation.

    Both surfaces read green toward -v. OmniSurface scales all three axes by the strength f and adds 1 - f to z:
    (f (2r - 1), f (1 - 2g), f (2b - 1) + 1 - f). OmniPBR scales x and y by its bump_factor f only:
    (f (2r - 1), f (1 - 2g), 2b - 1). At f = 1 both are scale (2, -2, 2, 1), bias (-1, 1, -1, 0).
    """
    f = float(strength)
    if model == "omnisurface":
        return (2 * f, -2 * f, 2 * f, 1.0), (-f, f, 1.0 - 2 * f, 0.0)
    if model == "omnipbr":
        return (2 * f, -2 * f, 2.0, 1.0), (-f, f, -1.0, 0.0)
    raise ValueError(f"Unknown normal-map strength model: {model}")


def _wire_detail_normal(stage, material, surface, source_material, bindings):
    """Connect the material's MDL normal image to its preview normal as the MDL reads it; return the receipt record,
    or None when the MDL applies no normal image.

    The image is read from the captured MDL shader, proven equal to the locked asset's by the material signature,
    and must be the file Group 1's material:detailNormalMap names when that declaration is set.
    """
    from pxr import Sdf, UsdShade

    shader = material.ComputeSurfaceSource("mdl")[0]
    plan = None
    if shader:
        inputs = {item.GetBaseName(): item.Get() for item in shader.GetInputs()}
        connected = [item.GetBaseName() for item in shader.GetInputs() if item.HasConnectedSource()]
        color_spaces = {item.GetBaseName(): str(item.GetAttr().GetColorSpace()) for item in shader.GetInputs()
                        if item.GetAttr().HasColorSpace()}
        plan = detail_normal_plan(shader.GetSourceAssetSubIdentifier("mdl"), inputs, connected, color_spaces)
    declared = _declared_detail_normal(source_material, bindings)
    if plan is None:
        if declared is not None:
            raise ValueError(f"{material.GetPath()} declares the detail normal map {declared}, but its MDL surface "
                             "applies no normal image")
        return None
    if not plan["image"].resolvedPath:
        raise ValueError(f"MDL detail normal image is unresolved: {material.GetPath()} {plan['image_input']}")
    path = Path(plan["image"].resolvedPath).resolve(strict=True)
    if declared is not None and declared != path:
        raise ValueError(f"{material.GetPath()} declares the detail normal map {declared}, but its MDL reads {path}")
    existing = surface.GetInput("normal")
    if existing and existing.HasConnectedSource():
        raise ValueError(f"Authored preview already wires a normal; the MDL detail normal map would replace it: "
                         f"{material.GetPath()}")
    reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("RasterDetailNormalSt"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("RasterDetailNormal"))
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(plan["source_color_space"])
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(plan["scale"])
    texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(plan["bias"])
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    return {"path": str(path), "sha256": file_sha256(path), "mdl_identifier": plan["identifier"],
            "mdl_input": plan["image_input"], "strength": plan["strength"], "strength_input": plan["strength_input"],
            "strength_model": plan["strength_model"], "scale": list(plan["scale"]), "bias": list(plan["bias"]),
            "convention": plan["convention"], "tiling": plan["tiling"], "authored_defaults": plan["authored_defaults"],
            "color_space": plan["color_space"], "source_color_space": plan["source_color_space"],
            "normal_roughness_strength": plan["normal_roughness_strength"],
            "declared": None if declared is None else str(declared)}


def _declared_detail_normal(source_material, bindings) -> Path | None:
    """The file the locked asset's material:detailNormalMap names, resolved against the bound layer that authored
    it (the declaration is a string, not an asset path); None when it is unset."""
    from pxr import Sdf

    attr = source_material.GetPrim().GetAttribute("material:detailNormalMap")
    declared = attr.Get() if attr else None
    if not declared:
        return None
    stack = attr.GetPropertyStack()
    layer = stack[0].layer if stack else None
    if not layer or not layer.realPath or Path(layer.realPath).resolve(strict=True) not in bindings:
        raise ValueError(f"Detail normal declaration has no bound authoring layer: {attr.GetPath()}")
    return Path(Sdf.ComputeAssetPathRelativeToLayer(layer, str(declared))).resolve(strict=True)


def _asset_set(value) -> bool:
    """Whether a value is an asset path that names a file (an empty @@ input means no texture)."""
    return hasattr(value, "path") and bool(value.path)


# ========================================================================================================
# OUTPUT FILES: INTERRUPTED ATTEMPTS AND ATOMIC STAGE PUBLICATION
# ========================================================================================================
def _discard_incomplete_attempt(output_dir: Path) -> None:
    """Remove what an interrupted attempt left: a stage without its receipt and temporary exports or receipts."""
    if not output_dir.is_dir():
        return
    leftovers = [output_dir / STAGE_FILE, *output_dir.glob(TEMPORARY_STAGE_PATTERN.format(token="*")),
                 *output_dir.glob(TEMPORARY_RECEIPT_GLOB)]
    for path in leftovers:
        if path.is_file():
            print(f"Material recovery: discarding incomplete earlier output (no receipt): {path}",
                  file=sys.stderr, flush=True)
            path.unlink()


def _publish_stage(stage, stage_path: Path) -> str:
    """Export the flattened stage to a temporary sibling, hash it and move it into place; return its SHA-256."""
    stage_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = stage_path.with_name(TEMPORARY_STAGE_PATTERN.format(token=uuid.uuid4().hex))
    try:
        if not stage.Flatten(addSourceFileComment=False).Export(str(temporary)):
            raise OSError(f"USD could not export the material stage: {temporary}")
        digest = file_sha256(temporary)
        os.replace(temporary, stage_path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


if __name__ == "__main__":
    sys.exit(main())
