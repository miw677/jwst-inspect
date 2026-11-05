"""Measured optics v2: coated mirror colours, physical-scale surface-detail textures, an override layer over the published release, and a composed stage whose overrides are read back before anything renders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from dtlib import surface_detail as sd
from dtlib import thinfilm

BASES = ("measured", "public_source", "design_assumption", "derived")


def load_spec(path: Path) -> dict[str, Any]:
    """Load a target's v2 specification and refuse any parameter without a value and a recognised basis."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if spec.get("schema") != "measured_optics_v2":
        raise ValueError(f"{path} is not a measured_optics_v2 specification")
    for family, body in spec["families"].items():
        for key, entry in body.items():
            if isinstance(entry, dict):
                if "value" not in entry or entry.get("basis") not in BASES:
                    raise ValueError(f"{path}: {family}.{key} needs a value and a basis in {BASES}, got {entry}")
                if entry["basis"] in ("measured", "public_source") and not entry.get("source"):
                    raise ValueError(f"{path}: {family}.{key} is {entry['basis']} but names no source")
    return spec


def value(body: dict[str, Any], key: str) -> Any:
    return body[key]["value"]


def parameter_rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per parameter with its basis and source, the provenance table the run displays and writes."""
    rows = []
    for family, body in spec["families"].items():
        for key, entry in body.items():
            if isinstance(entry, dict):
                rows.append({"target": spec["target"], "family": family, "parameter": key, "value": entry["value"], "basis": entry["basis"], "source": entry.get("source", ""), "note": entry.get("note", "")})
    return rows


def coating_colours(metal_index: dict[str, Any], film_index: dict[str, Any], thicknesses_nm: list[float], grid: np.ndarray, cmf: Any, illuminant: Any, *, device: bool) -> list[dict[str, Any]]:
    """The linear Rec. 709 colour and luminous reflectance of a metal under the film at each thickness, bare metal first."""
    metal, metal_outside = thinfilm.complex_index(metal_index, grid)
    film, film_outside = thinfilm.complex_index(film_index, grid)
    rows = []
    for thickness in thicknesses_nm:
        reflect = thinfilm.overcoated_reflectance(metal, film, float(thickness), grid, device=device)
        colour = thinfilm.curve_to_linear_rgb(grid, reflect, cmf, illuminant)
        rows.append({"overcoat_nm": float(thickness), "r": colour["rgb_linear"][0], "g": colour["rgb_linear"][1], "b": colour["rgb_linear"][2], "luminous_reflectance": colour["luminous_reflectance"], "clipped_high": colour["clipped_high"], "metal_outside_fraction": metal_outside, "film_outside_fraction": film_outside})
    return rows


@dataclass
class Override:
    """One shader input the v2 layer authors, with the colour space an asset input carries."""

    shader: str
    name: str
    type_name: Sdf.ValueTypeName
    value: Any
    color_space: str | None = None


@dataclass
class FamilyBuild:
    """What one family's v2 detail produced."""

    family: str
    detail: str
    overrides: list[Override] = field(default_factory=list)
    textures: list[Path] = field(default_factory=list)
    measurements: dict[str, Any] = field(default_factory=dict)


def seam_family(stage: Usd.Stage, family: str, body: dict[str, Any], texture_dir: Path, size: int, *, device: bool) -> FamilyBuild:
    """Panel seams or a rip-stop grid at a physical period, optionally composed over the family's existing wrinkle map."""
    scale = sd.metres_per_uv(stage, body["material"], device=device)
    period = sd.tile_period(value(body, "seam_period_m"), scale["median_m"], size)
    width = sd.period_px(value(body, "seam_width_m"), scale["median_m"], size)
    detail = sd.height_to_normal(sd.seam_height(size, period["period_px"], max(width, 1.0), device=device), float(value(body, "seam_strength")))
    if "base_normal_map" in body:
        base = np.asarray(Image.open(value(body, "base_normal_map")).convert("RGB"))
        if base.shape[:2] != (size, size):
            base = np.asarray(Image.fromarray(base).resize((size, size), Image.BICUBIC))
        detail = sd.blend_normals(base, detail)
    path = sd.write_png(texture_dir / f"{family}_normal_v2.png", detail)
    shader = f"{body['material']}/MdlSurface"
    if body["shader_model"] == "OmniSurface":
        overrides = [Override(shader, "geometry_normal_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(str(path)), "raw")]
    else:
        overrides = [Override(shader, "normalmap_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(str(path)), "raw"), Override(shader, "bump_factor", Sdf.ValueTypeNames.Float, 1.0)]
    return FamilyBuild(family, body["detail"], overrides, [path], {"uv_scale": scale, "seam_period": period, "width_px": width})


def crinkle_family(stage: Usd.Stage, family: str, body: dict[str, Any], texture_dir: Path, size: int, seed: int, v1_roughness: float, *, device: bool) -> FamilyBuild:
    """Crinkle relief plus stitch lines as one normal map, and a lognormal roughness map preserving the v1 mean."""
    scale = sd.metres_per_uv(stage, body["material"], device=device)
    crinkle_px = sd.period_px(value(body, "crinkle_correlation_m"), scale["median_m"], size)
    stitch = sd.tile_period(value(body, "stitch_period_m"), scale["median_m"], size)
    stitch_width_px = sd.period_px(value(body, "stitch_width_m"), scale["median_m"], size)
    crinkle = sd.height_to_normal(sd.crinkle_height(size, max(crinkle_px, 0.5), seed, device=device), float(value(body, "crinkle_strength")))
    stitches = sd.height_to_normal(sd.seam_height(size, stitch["period_px"], max(stitch_width_px, 1.0), device=device), float(value(body, "stitch_strength")))
    normal_path = sd.write_png(texture_dir / f"{family}_normal_v2.png", sd.blend_normals(crinkle, stitches))
    rough_px = sd.period_px(value(body, "roughness_correlation_m"), scale["median_m"], size)
    rough = sd.roughness_field(size, v1_roughness, float(value(body, "roughness_log_sigma")), max(rough_px, 0.5), seed + 1, device=device)
    rough_path = sd.write_png(texture_dir / f"{family}_roughness_v2.png", rough)
    shader = f"{body['material']}/MdlSurface"
    overrides = [
        Override(shader, "normalmap_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(str(normal_path)), "raw"),
        Override(shader, "bump_factor", Sdf.ValueTypeNames.Float, 1.0),
        Override(shader, "reflectionroughness_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(str(rough_path)), "raw"),
        Override(shader, "reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float, 1.0),
    ]
    return FamilyBuild(family, body["detail"], overrides, [normal_path, rough_path], {"uv_scale": scale, "crinkle_px": crinkle_px, "stitch_period": stitch, "roughness_px": rough_px, "roughness_map_mean": float(rough.mean() / 255.0)})


def colour_family(body: dict[str, Any], family: str, rgb: tuple[float, float, float], measurements: dict[str, Any]) -> FamilyBuild:
    """The coated mirror as a new F0 colour on the metallic shader."""
    shader = f"{body['material']}/MdlSurface"
    return FamilyBuild(family, body["detail"], [Override(shader, "diffuse_color_constant", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*rgb))], [], measurements)


def roughness_override(material: str, roughness: float) -> Override:
    """A constant roughness on a family's shader, for the sensitivity arms."""
    return Override(f"{material}/MdlSurface", "reflection_roughness_constant", Sdf.ValueTypeNames.Float, float(roughness))


def author_layer(path: Path, overrides: list[Override], *, documentation: str) -> Path:
    """Write an anonymous-free override layer holding only `over` opinions on the named shader inputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().documentation = documentation
    for item in overrides:
        prim = stage.OverridePrim(item.shader)
        attr = prim.CreateAttribute(f"inputs:{item.name}", item.type_name)
        attr.Set(item.value)
        if item.color_space:
            attr.SetColorSpace(item.color_space)
    stage.GetRootLayer().Save()
    return path


def compose_stage(path: Path, release_stage: Path, layers: list[Path]) -> Path:
    """A stage whose strongest sublayers are the given override layers over the untouched release."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    release = Usd.Stage.Open(str(release_stage))
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [str(Path(layer).resolve()) for layer in layers] + [str(Path(release_stage).resolve())]
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(release))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(release))
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()
    return path


GEOMETRY_TYPES = ("Mesh", "GeomSubset", "Cube", "Sphere", "Cylinder", "Cone", "Capsule")


def prim_class(prim: Usd.Prim, class_attr: str) -> str | None:
    """The semantic class a prim carries or inherits from its nearest labelled ancestor."""
    while prim and not prim.IsPseudoRoot():
        attr = prim.GetAttribute(class_attr)
        if attr and attr.HasAuthoredValue():
            return str(attr.Get())
        prim = prim.GetParent()
    return None


def family_targets(stage_path: Path, spec: dict[str, Any], *, class_attr: str = "semantic:class") -> dict[tuple[str, str], list[str]]:
    """Every bound geometry prim of each family's class, grouped by the release material it is bound to; a class bound to a material the family does not map is an error."""
    stage = Usd.Stage.Open(str(stage_path))
    by_class = {body["applies_to_class"]: (family, {m["material"] for m in body["maps_to"]}) for family, body in spec["families"].items()}
    groups: dict[tuple[str, str], list[str]] = {}
    unmapped: dict[str, set[str]] = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() not in GEOMETRY_TYPES:
            continue
        cls = prim_class(prim, class_attr)
        if cls not in by_class:
            continue
        material, relationship = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            continue
        if prim.IsInstanceProxy() or relationship.GetPrim() != prim or UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(relationship) == UsdShade.Tokens.strongerThanDescendants:
            raise RuntimeError(f"{prim.GetPath()} is bound through an instance proxy, an ancestor or a stronger-than-descendants binding; a per-prim rebinding cannot carry the family map onto it")
        family, mapped = by_class[cls]
        name = material.GetPath().name
        if name not in mapped:
            unmapped.setdefault(f"{family}:{cls}", set()).add(name)
            continue
        groups.setdefault((family, name), []).append(str(prim.GetPath()))
    if unmapped:
        raise RuntimeError(f"family classes bind release materials the map does not name: { {k: sorted(v) for k, v in unmapped.items()} }")
    return groups


def author_map_layer(path: Path, groups: dict[tuple[str, str], list[str]], source_scope: str, copy_scope: str, *, documentation: str) -> tuple[Path, dict[tuple[str, str], str]]:
    """One class-specific copy of each mapped release material by internal reference, and every mapped prim rebound to its copy, so one family's detail never reaches another class sharing the material."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    layer.documentation = documentation
    copies = {}
    for (family, material), prims in sorted(groups.items()):
        copy = Sdf.Path(f"{copy_scope}/{family}__{material}")
        spec = Sdf.CreatePrimInLayer(layer, copy)
        spec.specifier = Sdf.SpecifierDef
        spec.typeName = "Material"
        spec.referenceList.Prepend(Sdf.Reference(primPath=Sdf.Path(f"{source_scope}/{material}")))
        copies[(family, material)] = str(copy)
        for prim_path in prims:
            prim_spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(prim_path))
            prim_spec.specifier = Sdf.SpecifierOver
            rel = prim_spec.relationships.get("material:binding") or Sdf.RelationshipSpec(prim_spec, "material:binding", custom=False)
            rel.targetPathList.explicitItems = [copy]
    # the copy scope is new to the release, so it is defined here; an over alone would leave its copies undefined
    scope = layer.GetPrimAtPath(Sdf.Path(copy_scope))
    scope.specifier = Sdf.SpecifierDef
    scope.typeName = "Scope"
    layer.Save()
    return path, copies


def verify_map(stage_path: Path, groups: dict[tuple[str, str], list[str]], copies: dict[tuple[str, str], str]) -> list[dict[str, Any]]:
    """Every mapped prim resolves to its copy through composition, and every copy composes its source's surface shader; anything else is an error."""
    stage = Usd.Stage.Open(str(stage_path))
    rows, problems = [], []
    for key, prims in sorted(groups.items()):
        copy = stage.GetPrimAtPath(copies[key])
        shader = stage.GetPrimAtPath(f"{copies[key]}/MdlSurface")
        surface = UsdShade.Material(copy).ComputeSurfaceSource("mdl")[0] if copy and copy.IsValid() else None
        bound = [str(UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(p)).ComputeBoundMaterial()[0].GetPath()) for p in prims]
        wrong = [p for p, b in zip(prims, bound, strict=True) if b != copies[key]]
        ok = bool(copy and copy.IsValid() and shader and shader.IsValid() and surface and surface.GetPrim() == shader and not wrong)
        rows.append({"family": key[0], "release_material": key[1], "copy": copies[key], "prims": len(prims), "rebound": len(prims) - len(wrong), "surface_shader": str(surface.GetPath()) if surface else "", "resolved": ok})
        if not ok:
            problems.append(f"{key}: copy_valid={bool(copy and copy.IsValid())} shader={bool(shader and shader.IsValid())} wrong_binding={wrong[:3]}")
    if problems:
        raise RuntimeError(f"{len(problems)} family-map groups did not resolve through composition: {problems}")
    return rows


def verify(stage_path: Path, overrides: list[Override]) -> list[dict[str, Any]]:
    """Read every override back through composition and check each asset exists; an input that does not resolve is an error."""
    stage = Usd.Stage.Open(str(stage_path))
    rows, problems = [], []
    for item in overrides:
        prim = stage.GetPrimAtPath(item.shader)
        attr = prim.GetAttribute(f"inputs:{item.name}") if prim else None
        got = attr.Get() if attr else None
        ok = prim.IsValid() and prim.GetTypeName() == "Shader" and got is not None
        if ok and item.type_name == Sdf.ValueTypeNames.Asset:
            resolved = Path(got.resolvedPath or got.path)
            ok = resolved.is_file()
        elif ok and item.type_name == Sdf.ValueTypeNames.Color3f:
            ok = np.allclose(np.asarray(got), np.asarray(item.value), atol=1e-6)
        elif ok:
            ok = abs(float(got) - float(item.value)) <= 1e-6
        rows.append({"shader": item.shader, "input": item.name, "value": str(got), "resolved": bool(ok)})
        if not ok:
            problems.append(f"{item.shader}.inputs:{item.name} -> {got!r}")
    if problems:
        raise RuntimeError(f"{len(problems)} v2 overrides did not resolve through composition: {problems}")
    return rows
