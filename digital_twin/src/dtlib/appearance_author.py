"""Author the families of a schema-2 appearance specification into their layer slots: colours from the resolved optics, detail normal maps from height fields, and the (class, source material) tokens scene composition binds by."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdShade

from dtlib import appearance_spec, materials
from dtlib import surface_detail as sd

APPLIES_TO = "material:appliesTo"
OMNIPBR = ("OmniPBR.mdl", "OmniPBR")
OMNISURFACE = ("OmniSurface.mdl", "OmniSurface")
PRIMARY_TABLE = ("metal_table", "film_table")


@dataclass
class DetailMap:
    """One family's generated tangent-space normal map and what it measures."""

    family: str
    kind: str
    path: Path
    size: int
    tilt_p50_deg: float
    tilt_p99_deg: float
    parameters: dict[str, Any] = field(default_factory=dict)


def invert_groups(group_of: dict[str, str]) -> dict[str, list[str]]:
    """Shading group to the stage material leaves that bind it, from the leaf-to-group lookup the rebuild uses."""
    leaves: dict[str, list[str]] = {}
    for leaf, group in group_of.items():
        leaves.setdefault(group, []).append(leaf)
    return {group: sorted(names) for group, names in leaves.items()}


def applies_to(spec: dict[str, Any], family: str, leaves_of: dict[str, list[str]]) -> list[str]:
    """The class|source-material tokens a family dresses: a recovered group expands to its stage leaves, '*' stays the class default, and any other name (an unbound leaf or an authored subset) is its own token."""
    tokens: set[str] = set()
    for row in spec["bindings"]:
        if row["family"] != family:
            continue
        for group in row["groups"]:
            if group == appearance_spec.WILDCARD:
                tokens.add(f"{row['class']}|{appearance_spec.WILDCARD}")
            elif group in leaves_of:
                tokens.update(f"{row['class']}|{leaf}" for leaf in leaves_of[group])
            else:
                tokens.add(f"{row['class']}|{group}")
    return sorted(tokens)


def tilt_percentiles(rgb: np.ndarray) -> tuple[float, float]:
    """Median and 99th-percentile angle between the encoded normals and the surface normal, in degrees."""
    tilt = np.degrees(np.arccos(np.clip(sd.decode_normal(rgb)[..., 2], -1.0, 1.0)))
    return float(np.percentile(tilt, 50)), float(np.percentile(tilt, 99))


def detail_map(family: appearance_spec.ResolvedFamily, *, height_dir: Path, out_dir: Path, size: int, metres_per_texture_unit: float, seed: int, device: bool = False) -> DetailMap | None:
    """Generate a family's normal map from its declared detail: a published height map converted by its gradient, or crinkle relief with stitch lines at physical scale on the rebuilt UVs."""
    detail = family.detail
    if not detail or detail["kind"] == "cell_grid":
        return None
    kind = detail["kind"]
    if kind == "height_map":
        source = Path(height_dir) / str(detail["map"])
        if not source.is_file():
            raise FileNotFoundError(f"family {family.name} names height map {source}, which was not published")
        height = np.asarray(Image.open(source).convert("L"), dtype=np.float64) / 255.0
        gy, gx = np.gradient(height)
        slope_p99 = float(np.percentile(np.hypot(gx, gy), 99))
        if slope_p99 <= 0.0:
            raise ValueError(f"height map {source} has no relief")
        strength = float(np.tan(np.radians(float(detail["p99_tilt_deg"]))) / slope_p99)
        rgb = sd.height_to_normal(height, strength)
        parameters = {"height_map": source.name, "p99_tilt_deg": float(detail["p99_tilt_deg"]), "strength": strength, "source_size": list(height.shape)}
    elif kind in ("crinkle", "seam"):
        if metres_per_texture_unit <= 0.0:
            raise ValueError(f"family {family.name} needs a positive texture scale, got {metres_per_texture_unit}")
        # heights in metres become pixel heights, so the relief tilts as the physical surface would
        metres_per_px = metres_per_texture_unit / size
        parameters = {"metres_per_texture_unit": metres_per_texture_unit, "metres_per_px": metres_per_px}
        layers = []
        if kind == "crinkle":
            crinkle_px = sd.period_px(float(detail["crinkle_correlation_m"]), metres_per_texture_unit, size)
            layers.append(sd.height_to_normal(sd.crinkle_height(size, max(crinkle_px, 0.5), seed, device=device), float(detail["crinkle_rms_height_m"]) / metres_per_px))
            parameters["crinkle_px"] = crinkle_px
        prefix = "stitch" if kind == "crinkle" else "seam"
        if f"{prefix}_period_m" in detail:
            period = sd.tile_period(float(detail[f"{prefix}_period_m"]), metres_per_texture_unit, size)
            width_px = sd.period_px(float(detail[f"{prefix}_width_m"]), metres_per_texture_unit, size)
            layers.append(sd.height_to_normal(sd.seam_height(size, period["period_px"], max(width_px, 1.0), device=device), float(detail[f"{prefix}_depth_m"]) / metres_per_px))
            parameters[f"{prefix}_period"] = period
            parameters[f"{prefix}_width_px"] = width_px
        if not layers:
            raise ValueError(f"family {family.name} declares {kind} detail with nothing to generate")
        rgb = layers[0] if len(layers) == 1 else sd.blend_normals(layers[0], layers[1])
    else:
        raise ValueError(f"family {family.name} declares detail kind {kind}, not one of {appearance_spec.DETAIL_KINDS}")
    path = sd.write_png(Path(out_dir) / f"{family.name}_detail_normal.png", rgb)
    p50, p99 = tilt_percentiles(rgb)
    return DetailMap(family.name, kind, path, int(rgb.shape[0]), p50, p99, parameters)


@dataclass
class ColourMap:
    """A generated colour map with the linear mean a preview renders with and the tiling it resolved to."""

    family: str
    path: Path
    size: int
    mean_linear: tuple[float, float, float]
    parameters: dict[str, Any]


def grid_colour_map(family: appearance_spec.ResolvedFamily, *, out_dir: Path, size: int, metres_per_texture_unit: float, device: bool = False) -> ColourMap | None:
    """A cell-grid family's colour map at physical scale on the rebuilt UVs: the pitch rounded to a whole number of cells per tile, the measured gaps kept and the cell size absorbing the rounding."""
    detail = family.detail
    if detail.get("kind") != "cell_grid":
        return None
    if metres_per_texture_unit <= 0.0:
        raise ValueError(f"family {family.name} needs a positive texture scale, got {metres_per_texture_unit}")
    cells = [float(v) for v in detail["cell_size_m"]]
    gaps = [float(v) for v in detail["gap_m"]]
    counts = []
    for axis, (cell, gap) in enumerate(zip(cells, gaps, strict=True)):
        exact = metres_per_texture_unit / (cell + gap)
        # the cropped side alternates row to row along u, so a tile must hold an even number of rows to wrap without a seam
        step = 2 if axis == 0 else 1
        options = [c for c in (step * int(exact // step), step * int(exact // step) + step) if c >= step and metres_per_texture_unit / c > gap]
        if not options:
            raise ValueError(f"family {family.name}: a {metres_per_texture_unit} m tile cannot hold a {cell + gap} m pitch with its gap")
        counts.append(min(options, key=lambda c: abs(c - exact)))
    pitches = [metres_per_texture_unit / count for count in counts]
    effective_cells = [pitch - gap for pitch, gap in zip(pitches, gaps, strict=True)]
    metres_per_px = metres_per_texture_unit / size
    rgb = sd.cell_grid_colour(
        size, pitch_px=(pitches[0] / metres_per_px, pitches[1] / metres_per_px), cell_px=(effective_cells[0] / metres_per_px, effective_cells[1] / metres_per_px),
        clip_px=float(detail["corner_clip_m"]) / metres_per_px, cell_rgb=tuple(family.parameters["colour"]), gap_rgb=tuple(detail["gap_colour"]), device=device,
    )
    path = sd.write_png(Path(out_dir) / f"{family.name}_cell_grid_colour.png", rgb)
    parameters = {
        "metres_per_texture_unit": metres_per_texture_unit, "metres_per_px": metres_per_px, "configured_cell_m": cells, "gap_m": gaps,
        "cells_per_tile": counts, "effective_pitch_m": pitches, "effective_cell_m": effective_cells,
        "cell_change_fraction": [effective / configured - 1.0 for effective, configured in zip(effective_cells, cells, strict=True)],
        "corner_clip_m": float(detail["corner_clip_m"]),
    }
    return ColourMap(family.name, path, int(rgb.shape[0]), colour_map_mean(path), parameters)


def colour_map_mean(path: Path) -> tuple[float, float, float]:
    """Linear mean colour of an sRGB colour map, the constant the preview fallback carries."""
    srgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in linear.reshape(-1, 3).mean(axis=0))


def mdl_inputs(family: appearance_spec.ResolvedFamily, rgb: tuple[float, float, float], *, normal_asset: str = "", colour_asset: str = "") -> tuple[tuple[str, str], list[tuple[str, Sdf.ValueTypeName, object]]]:
    """The MDL module and inputs a family renders with: OmniSurface for a thin-walled film, OmniPBR otherwise."""
    if family.thin_walled:
        inputs: list[tuple[str, Sdf.ValueTypeName, object]] = [
            ("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f, rgb),
            ("metalness", Sdf.ValueTypeNames.Float, family.metallic),
            ("specular_reflection_roughness", Sdf.ValueTypeNames.Float, family.roughness),
            ("thin_walled", Sdf.ValueTypeNames.Bool, True),
        ]
        if normal_asset:
            inputs += [("geometry_normal_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(normal_asset)), ("geometry_normal_strength", Sdf.ValueTypeNames.Float, 1.0)]
        if colour_asset:
            inputs.append(("diffuse_reflection_color_image", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(colour_asset)))
        return OMNISURFACE, inputs
    inputs = [
        ("diffuse_color_constant", Sdf.ValueTypeNames.Color3f, rgb),
        ("metallic_constant", Sdf.ValueTypeNames.Float, family.metallic),
        ("reflection_roughness_constant", Sdf.ValueTypeNames.Float, family.roughness),
    ]
    if normal_asset:
        inputs += [("normalmap_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(normal_asset)), ("bump_factor", Sdf.ValueTypeNames.Float, 1.0)]
    if colour_asset:
        inputs.append(("diffuse_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(colour_asset)))
    return OMNIPBR, inputs


def parameter_bases(spec: dict[str, Any], family: str) -> dict[str, dict[str, Any]]:
    """Every parameter of a family with its basis, source and range, as the provenance the authored prim carries."""
    body = spec["families"][family]
    bases = {key: {k: entry[k] for k in ("basis", "source", "range", "knob") if k in entry} for key, entry in body.items() if isinstance(entry, dict) and "basis" in entry}
    for key, entry in (body.get("detail") or {}).items():
        if isinstance(entry, dict) and "basis" in entry:
            bases[f"detail.{key}"] = {k: entry[k] for k in ("basis", "source", "range", "knob") if k in entry}
    return bases


def author_family(
    stage: Usd.Stage,
    root: str,
    family: appearance_spec.ResolvedFamily,
    spec: dict[str, Any],
    colour: dict[str, Any],
    *,
    tokens: list[str],
    normal_asset: str = "",
    colour_asset: str = "",
    preview_colour: tuple[float, float, float] | None = None,
    illuminant: str = "",
) -> UsdShade.Material:
    """Author one family's material with its derivation on the prim: optics, parameter bases, evidence and the tokens that bind it."""
    rgb = colour["rgb_linear"] if colour["rgb_linear"] is not None else preview_colour
    if rgb is None:
        raise ValueError(f"family {family.name} has neither a derived colour nor a colour-map mean")
    rgb = tuple(float(v) for v in rgb)
    (module, identifier), inputs = mdl_inputs(family, rgb, normal_asset=normal_asset, colour_asset=colour_asset)
    material = materials.author_material(stage, f"{root}/{family.name}", mdl_module=module, mdl_identifier=identifier, mdl_inputs=inputs, preview_color=rgb, preview_roughness=family.roughness, preview_metallic=family.metallic)
    prim = material.GetPrim()
    table = next((str(family.parameters[k]) for k in PRIMARY_TABLE if k in family.parameters), "")
    classes = sorted({token.split("|", 1)[0] for token in tokens})
    attributes: list[tuple[str, Sdf.ValueTypeName, object]] = [
        ("material:family", Sdf.ValueTypeNames.String, family.name),
        ("material:optics", Sdf.ValueTypeNames.String, family.optics),
        ("material:appearanceSource", Sdf.ValueTypeNames.String, json.dumps(parameter_bases(spec, family.name), sort_keys=True)),
        ("material:evidence", Sdf.ValueTypeNames.StringArray, list(family.evidence)),
        ("material:opticalConstantsTable", Sdf.ValueTypeNames.String, table),
        ("material:appliesToClass", Sdf.ValueTypeNames.String, ",".join(classes)),
        (APPLIES_TO, Sdf.ValueTypeNames.StringArray, list(tokens)),
        ("material:cieLinearRgb", Sdf.ValueTypeNames.Color3f, rgb),
        ("material:configuredRoughness", Sdf.ValueTypeNames.Float, family.roughness),
        ("material:configuredMetallic", Sdf.ValueTypeNames.Float, family.metallic),
        ("material:mdlModule", Sdf.ValueTypeNames.String, module),
        ("material:thinWalled", Sdf.ValueTypeNames.Bool, family.thin_walled),
        ("material:detailKind", Sdf.ValueTypeNames.String, family.detail.get("kind", "")),
        ("material:detailNormalMap", Sdf.ValueTypeNames.String, normal_asset),
    ]
    if colour.get("luminous_reflectance") is not None:
        attributes.append(("material:derivedReflectance", Sdf.ValueTypeNames.Float, float(colour["luminous_reflectance"])))
        attributes.append(("material:tableOutsideFraction", Sdf.ValueTypeNames.Float, float(colour["outside_fraction"])))
    if illuminant:
        attributes.append(("material:cieIlluminant", Sdf.ValueTypeNames.String, illuminant))
    for name, type_name, value in attributes:
        prim.CreateAttribute(name, type_name).Set(value)
    return material
