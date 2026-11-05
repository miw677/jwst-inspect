"""Schema-2 appearance specification: physical material families with a basis for every parameter, and the (class, shading group) bindings that assign them, loaded, validated and resolved to colours."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dtlib import thinfilm

BASES = ("measured", "public_source", "design_assumption", "derived")
OPTICS_PARAMETERS = {
    "metal_table": ("metal_table",),
    "overcoated_metal": ("metal_table", "film_table", "film_thickness_nm"),
    "covered_metal": ("metal_table", "cover_table", "cover_thickness_um"),
    "film_on_substrate": ("film_table", "substrate_index", "film_thickness_nm"),
    "tinted_metal": ("metal_table", "tint"),
    "declared_grey": ("reflectance",),
    "declared_colour": ("colour",),
    "colour_map": ("colour_map",),
}
FAMILY_REQUIRED = ("layer", "optics", "metallic", "roughness", "evidence")
DETAIL_KINDS = ("height_map", "crinkle", "seam", "cell_grid")
# a cell grid is a colour map, the family's own colour on the cells and gap_colour between them, at physical scale on the rebuilt UVs; sizes and gaps are pairs along u (the long side) and v
CELL_GRID_KEYS = ("gap_colour", "cell_size_m", "gap_m", "corner_clip_m")
WILDCARD = "*"


@dataclass
class ResolvedFamily:
    """One family with every parameter resolved through its knob, ready to author."""

    name: str
    layer: str
    optics: str
    parameters: dict[str, Any]
    metallic: float
    roughness: float
    thin_walled: bool
    detail: dict[str, Any]
    evidence: list[str]


def _parameters(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {key: entry for key, entry in body.items() if isinstance(entry, dict) and "value" in entry}


def load(path: Path) -> dict[str, Any]:
    """Load a target's appearance specification and refuse anything without a basis, a source where one is claimed, or a resolvable reference."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    problems = validate(spec, path)
    if problems:
        raise ValueError(f"{path} fails {len(problems)} appearance-spec checks: " + "; ".join(problems))
    return spec


def validate(spec: dict[str, Any], path: Path | str = "spec") -> list[str]:
    """Every rule the specification must satisfy, as a list of problems (empty when valid)."""
    problems: list[str] = []
    if int(spec.get("schema", 0)) != 2:
        return [f"{path} declares schema {spec.get('schema')}, the appearance spec is schema 2"]
    sources = spec.get("sources", {})
    layers = spec.get("layers", {})
    families = spec.get("families", {})
    for key, source in sources.items():
        local = source.get("path")
        if local and not Path(local).exists():
            problems.append(f"source {key} names {local}, which does not exist")
        if not local and not source.get("url"):
            problems.append(f"source {key} names neither a path nor a url")
    for name, body in families.items():
        for field in FAMILY_REQUIRED:
            if field not in body:
                problems.append(f"family {name} lacks {field}")
        if body.get("layer") not in layers:
            problems.append(f"family {name} names layer {body.get('layer')}, not one of {sorted(layers)}")
        optics = body.get("optics")
        if optics not in OPTICS_PARAMETERS:
            problems.append(f"family {name} has optics {optics}, not one of {sorted(OPTICS_PARAMETERS)}")
        else:
            for parameter in OPTICS_PARAMETERS[optics]:
                if parameter not in body:
                    problems.append(f"family {name} ({optics}) lacks {parameter}")
        for key, entry in _parameters(body).items():
            if entry.get("basis") not in BASES:
                problems.append(f"family {name}.{key} has basis {entry.get('basis')}, not one of {BASES}")
            if entry.get("basis") in ("measured", "public_source") and not entry.get("source"):
                problems.append(f"family {name}.{key} is {entry.get('basis')} but names no source")
            if entry.get("basis") == "measured" and entry.get("source") and entry["source"].startswith("/") and not Path(entry["source"]).exists():
                problems.append(f"family {name}.{key} cites {entry['source']}, which does not exist")
            bounds = entry.get("range")
            if bounds is not None and not (len(bounds) == 2 and float(bounds[0]) <= float(entry["value"]) <= float(bounds[1])):
                problems.append(f"family {name}.{key} value {entry['value']} lies outside its range {bounds}")
        detail = body.get("detail")
        if detail is not None:
            if detail.get("kind") not in DETAIL_KINDS:
                problems.append(f"family {name} detail kind {detail.get('kind')} is not one of {DETAIL_KINDS}")
            if detail.get("kind") == "cell_grid":
                if optics != "declared_colour":
                    problems.append(f"family {name} carries a cell grid, which colours cells with a declared_colour, not {optics}")
                problems += [f"family {name} cell grid lacks {key}" for key in CELL_GRID_KEYS if key not in detail]
                for key in ("cell_size_m", "gap_m"):
                    value = (detail.get(key) or {}).get("value")
                    if value is not None and not (isinstance(value, list) and len(value) == 2):
                        problems.append(f"family {name} cell grid {key} must be a pair along u and v, got {value}")
            for key, entry in _parameters(detail).items():
                if entry.get("basis") not in BASES:
                    problems.append(f"family {name}.detail.{key} has basis {entry.get('basis')}")
        for key in body.get("evidence", []):
            if key not in sources:
                problems.append(f"family {name} cites evidence {key}, not a declared source")
    seen: dict[tuple[str, str], str] = {}
    for index, row in enumerate(spec.get("bindings", [])):
        if row.get("family") not in families:
            problems.append(f"binding {index} names family {row.get('family')}, not declared")
        for group in row.get("groups", []):
            key = (str(row.get("class")), str(group))
            if key in seen:
                problems.append(f"binding {key} is assigned twice: {seen[key]} and {row.get('family')}")
            seen[key] = str(row.get("family"))
    return problems


def bindings(spec: dict[str, Any]) -> dict[tuple[str, str], str]:
    """(class, shading group or '*') to family name."""
    return {(str(row["class"]), str(group)): str(row["family"]) for row in spec["bindings"] for group in row["groups"]}


def family_for(lookup: dict[tuple[str, str], str], semantic_class: str, group: str) -> str:
    """The family a class and source group resolve to, the group first and then the class default."""
    return lookup.get((semantic_class, group)) or lookup.get((semantic_class, WILDCARD), "")


def verdicts(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Every binding row that records why its family was chosen."""
    return [{"class": row["class"], "groups": ",".join(row["groups"]), "family": row["family"], "verdict": row["verdict"]} for row in spec["bindings"] if row.get("verdict")]


def resolve(spec: dict[str, Any], knob: Callable[..., Any]) -> list[ResolvedFamily]:
    """Resolve every family's parameters through the caller's knob registry, the value in the spec being the documented default."""
    seen: dict[str, tuple[Any, Any]] = {}

    def once(entry: dict[str, Any]) -> Any:
        """Resolve a knob once however many families share it; one knob with two documented defaults is an error."""
        name, default = entry["knob"], entry["value"]
        if name in seen:
            if seen[name][0] != default:
                raise ValueError(f"knob {name} is documented with two defaults, {seen[name][0]!r} and {default!r}")
            return seen[name][1]
        if isinstance(default, list):
            raw = knob(name, ",".join(str(v) for v in default))
            value = [float(v) for v in (raw if isinstance(raw, list) else str(raw).split(","))]
        else:
            value = knob(name, default, type(default))
        seen[name] = (default, value)
        return value

    resolved = []
    for name, body in spec["families"].items():
        values = {key: (once(entry) if entry.get("knob") else entry["value"]) for key, entry in _parameters(body).items()}
        detail = {}
        if body.get("detail"):
            detail = {"kind": body["detail"]["kind"], **{key: (once(entry) if entry.get("knob") else entry["value"]) for key, entry in _parameters(body["detail"]).items()}}
        resolved.append(ResolvedFamily(
            name=name,
            layer=body["layer"],
            optics=body["optics"],
            parameters={k: v for k, v in values.items() if k not in ("metallic", "roughness")},
            metallic=float(values["metallic"]),
            roughness=float(values["roughness"]),
            thin_walled=bool(body.get("thin_walled", False)),
            detail=detail,
            evidence=list(body.get("evidence", [])),
        ))
    return resolved


def reflectance_curve(family: ResolvedFamily, grid: np.ndarray, optical_constants_dir: Path, *, device: bool = False) -> tuple[np.ndarray | None, float]:
    """Normal-incidence reflectance of the family on the grid and the fraction of the grid outside its tables, or None for a colour-map family."""
    def index(table: str) -> tuple[np.ndarray, float]:
        return thinfilm.complex_index(thinfilm.read_index(Path(optical_constants_dir) / f"{table}.yml"), grid)

    p = family.parameters
    if family.optics == "metal_table":
        metal, outside = index(p["metal_table"])
        return thinfilm.overcoated_reflectance(metal, np.ones_like(metal), 0.0, grid, device=device), outside
    if family.optics == "overcoated_metal":
        metal, metal_outside = index(p["metal_table"])
        film, film_outside = index(p["film_table"])
        return thinfilm.overcoated_reflectance(metal, film, float(p["film_thickness_nm"]), grid, device=device), max(metal_outside, film_outside)
    if family.optics == "covered_metal":
        metal, metal_outside = index(p["metal_table"])
        cover, cover_outside = index(p["cover_table"])
        return thinfilm.covered_reflectance(metal, cover, float(p["cover_thickness_um"]), grid), max(metal_outside, cover_outside)
    if family.optics == "film_on_substrate":
        film, outside = index(p["film_table"])
        substrate = np.full_like(film, complex(float(p["substrate_index"]), 0.0))
        return thinfilm.overcoated_reflectance(substrate, film, float(p["film_thickness_nm"]), grid, device=device), outside
    if family.optics == "tinted_metal":
        metal, outside = index(p["metal_table"])
        return thinfilm.overcoated_reflectance(metal, np.ones_like(metal), 0.0, grid, device=device), outside
    if family.optics == "declared_grey":
        return np.full_like(grid, float(p["reflectance"]), dtype=float), 0.0
    if family.optics == "declared_colour":
        return np.full_like(grid, float(np.mean(p["colour"])), dtype=float), 0.0
    return None, 0.0


def family_colour(family: ResolvedFamily, grid: np.ndarray, optical_constants_dir: Path, cmf: Any, illuminant: Any, *, device: bool = False) -> dict[str, Any]:
    """The linear Rec. 709 colour a family renders with, integrated from its reflectance under the reference illuminant."""
    curve, outside = reflectance_curve(family, grid, optical_constants_dir, device=device)
    if curve is None:
        return {"rgb_linear": None, "luminous_reflectance": None, "outside_fraction": 0.0, "curve": None}
    colour = thinfilm.curve_to_linear_rgb(grid, curve, cmf, illuminant)
    rgb = colour["rgb_linear"]
    if family.optics == "tinted_metal":
        rgb = tuple(float(np.clip(c * t, 0.0, 1.0)) for c, t in zip(rgb, family.parameters["tint"], strict=True))
    if family.optics == "declared_colour":
        rgb = tuple(float(v) for v in family.parameters["colour"])
    return {"rgb_linear": tuple(float(v) for v in rgb), "luminous_reflectance": colour["luminous_reflectance"], "outside_fraction": float(outside), "curve": curve}
