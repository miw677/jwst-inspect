"""Appearance integrity audit of a composed telescope stage: what every evaluable mesh renders with, whether that material is physically grounded, and the reconstruction artifacts that would teach an inspector a false appearance."""

from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade

from dtlib.thinfilm import array_module

COLOUR_INPUTS = ("diffuse_color_constant", "diffuse_reflection_color", "diffuseColor")
SPECULAR_INPUTS = ("specularColor",)
METALLIC_INPUTS = ("metallic_constant", "metalness", "metallic")
ROUGHNESS_INPUTS = ("reflection_roughness_constant", "specular_reflection_roughness", "roughness")
NORMAL_ASSET_INPUTS = ("normalmap_texture", "geometry_normal_image")
COLOUR_ASSET_INPUTS = ("diffuse_texture", "diffuse_reflection_color_image")
GROUNDING_ATTRIBUTES = ("material:appearanceSource", "material:opticalConstantsTable")
FINDING_KINDS = (
    "unbound",
    "unlabelled",
    "placeholder_material",
    "spec_mismatch",
    "invalid_normal_map",
    "uv_missing",
    "uv_blowup",
    "coincident_optical_surface",
    "unsupported_tint",
    "faceted_optical_face",
)


@dataclass
class Thresholds:
    """Every limit the audit applies, passed in from the caller's configuration layer."""

    grayscale_spread_max: float
    below_surface_fraction_max: float
    uv_abs_max: float
    coincident_tolerance_m: float
    footprint_iou_min: float
    tint_hue_low_deg: float
    tint_hue_high_deg: float
    tint_saturation_min: float
    faceted_fraction_max: float
    faceted_angle_deg: float
    faceted_crease_deg: float


@dataclass
class AuditResult:
    """Per-prim rows, per-material rows, overlapping pairs, findings and a summary for one stage."""

    prims: pd.DataFrame
    materials: pd.DataFrame
    pairs: pd.DataFrame
    findings: pd.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)


def _first_value(shader: UsdShade.Shader, names: tuple[str, ...]) -> Any:
    for name in names:
        value = shader.GetInput(name)
        if value and value.Get() is not None:
            return value.Get()
    return None


def _connected_texture(shader_input: UsdShade.Input) -> str:
    """The resolved file of a UsdUVTexture feeding the input, or the empty string."""
    if not shader_input or not shader_input.HasConnectedSource():
        return ""
    source, _, _ = shader_input.GetConnectedSource()
    reader = UsdShade.Shader(source.GetPrim())
    file_input = reader.GetInput("file") if reader else None
    asset = file_input.Get() if file_input else None
    if not asset:
        return ""
    return asset.resolvedPath or str(asset.path)


def material_record(material: UsdShade.Material, *, measured_root: str, library_root: str) -> dict[str, Any]:
    """Colour, metallic, roughness, texture maps and grounding of one bound material as it composes."""
    prim = material.GetPrim()
    path = str(prim.GetPath())
    surface, _, _ = material.ComputeSurfaceSource("mdl")
    if not surface:
        surface, _, _ = material.ComputeSurfaceSource()
    colour = specular = metallic = roughness = None
    normal_maps: list[str] = []
    colour_maps: list[str] = []
    shader_id = ""
    if surface:
        shader_id = str(surface.GetShaderId() or surface.GetSourceAssetSubIdentifier("mdl") or "")
        colour = _first_value(surface, COLOUR_INPUTS)
        specular = _first_value(surface, SPECULAR_INPUTS)
        metallic = _first_value(surface, METALLIC_INPUTS)
        roughness = _first_value(surface, ROUGHNESS_INPUTS)
        for name in NORMAL_ASSET_INPUTS:
            value = surface.GetInput(name)
            asset = value.Get() if value else None
            if asset:
                normal_maps.append(asset.resolvedPath or str(asset.path))
        for name in COLOUR_ASSET_INPUTS:
            value = surface.GetInput(name)
            asset = value.Get() if value else None
            if asset:
                colour_maps.append(asset.resolvedPath or str(asset.path))
        texture = _connected_texture(surface.GetInput("normal"))
        if texture:
            normal_maps.append(texture)
        texture = _connected_texture(surface.GetInput("diffuseColor"))
        if texture:
            colour_maps.append(texture)
    grounding = {name: prim.GetAttribute(name).Get() for name in GROUNDING_ATTRIBUTES if prim.GetAttribute(name) and prim.GetAttribute(name).Get()}
    if Sdf.Path(path).HasPrefix(Sdf.Path(measured_root)):
        root = "measured"
    elif Sdf.Path(path).HasPrefix(Sdf.Path(library_root)):
        root = "library"
    else:
        root = "source"
    return {
        "material": path,
        "name": prim.GetName(),
        "root": root,
        "shader": shader_id,
        "grounded": bool(grounding) and root == "measured",
        "grounding": json.dumps(grounding, default=str, sort_keys=True),
        "family": str(prim.GetAttribute("material:family").Get() or prim.GetName()) if prim.GetAttribute("material:family") else prim.GetName(),
        "colour": tuple(float(v) for v in colour) if colour is not None else None,
        "specular_colour": tuple(float(v) for v in specular) if specular is not None else None,
        "metallic": float(metallic) if metallic is not None else None,
        "roughness": float(roughness) if roughness is not None and not isinstance(roughness, Sdf.AssetPath) else None,
        "normal_maps": normal_maps,
        "colour_maps": colour_maps,
    }


def normal_map_check(path: str, *, thresholds: Thresholds, device: bool = False) -> dict[str, Any]:
    """Decode a map as a tangent-space normal map and report whether it is a grayscale height map and how much of it points below the surface."""
    file = Path(path)
    if not file.is_file():
        return {"map": path, "exists": False, "grayscale": None, "below_surface_fraction": None, "valid": False}
    xp = array_module(device)
    with Image.open(file) as image:
        rgb = xp.asarray(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    spread = rgb.max(axis=2) - rgb.min(axis=2)
    median_spread = float(xp.median(spread))
    z = 2.0 * rgb[..., 2] - 1.0
    below = float((z < 0.0).mean())
    grayscale = median_spread <= thresholds.grayscale_spread_max
    return {
        "map": path,
        "exists": True,
        "grayscale": bool(grayscale),
        "median_channel_spread": round(median_spread, 5),
        "below_surface_fraction": round(below, 5),
        "valid": (not grayscale) and below <= thresholds.below_surface_fraction_max,
    }


def colour_hue(colour: tuple[float, float, float] | None) -> tuple[float, float]:
    """Hue in degrees and saturation of a linear colour after display encoding."""
    if colour is None:
        return float("nan"), 0.0
    encoded = [max(float(v), 1e-6) ** (1.0 / 2.2) for v in colour[:3]]
    hue, _, saturation = colorsys.rgb_to_hls(*encoded)
    return hue * 360.0, saturation


def _faceted_fraction(mesh: UsdGeom.Mesh, angle_deg: float, crease_deg: float) -> float:
    """Fraction of corners on smoothly curved regions whose authored normal departs from the vertex's area-weighted normal, i.e. faceting where the surface is smooth."""
    points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    normals = mesh.GetNormalsAttr().Get()
    if len(points) == 0 or len(counts) == 0 or normals is None or len(normals) != len(indices):
        return 0.0
    corner_normals = np.asarray(normals, dtype=np.float64)
    face_of_corner = np.repeat(np.arange(len(counts)), counts)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    a, b, c = points[indices[starts]], points[indices[starts + 1]], points[indices[starts + 2]]
    face_normals = np.cross(b - a, c - a)
    vertex_normals = np.zeros_like(points)
    np.add.at(vertex_normals, indices, face_normals[face_of_corner])
    unit = lambda v: v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)  # noqa: E731
    face_unit, vertex_unit, authored = unit(face_normals)[face_of_corner], unit(vertex_normals)[indices], unit(corner_normals)
    smooth = np.einsum("ij,ij->i", face_unit, vertex_unit) >= np.cos(np.radians(crease_deg))
    departs = np.einsum("ij,ij->i", authored, vertex_unit) < np.cos(np.radians(angle_deg))
    return float((smooth & departs).sum() / max(int(smooth.sum()), 1))


def _class_of(prim: Usd.Prim, label_attribute: str) -> str:
    probe = prim
    while probe and probe.GetPath() != Sdf.Path.absoluteRootPath:
        attribute = probe.GetAttribute(label_attribute)
        if attribute and attribute.Get():
            return str(attribute.Get())
        probe = probe.GetParent()
    return ""


def _reference_arc(prim: Usd.Prim) -> tuple[str, str]:
    """The layer and prim path the nearest referencing ancestor of a rebuilt mesh points at, read from its composition arcs."""
    probe = prim
    for _ in range(3):
        if not probe or not probe.IsValid():
            break
        for arc in Usd.PrimCompositionQuery.GetDirectReferences(probe).GetCompositionArcs():
            layer = arc.GetTargetLayer()
            if layer is not None and not layer.anonymous:
                target = arc.GetTargetPrimPath()
                if probe != prim:
                    target = target.AppendPath(prim.GetPath().MakeRelativePath(probe.GetPath()))
                return layer.identifier, str(target)
        probe = probe.GetParent()
    return "", ""


class _SourceStages:
    """Opened source stages by layer identifier, so each referenced file opens once per audit."""

    def __init__(self) -> None:
        self._stages: dict[str, Usd.Stage | None] = {}

    def get(self, identifier: str) -> Usd.Stage | None:
        if identifier not in self._stages:
            self._stages[identifier] = Usd.Stage.Open(identifier) if identifier else None
        return self._stages[identifier]


def source_groups(sources: _SourceStages, prim: Usd.Prim, subset_name: str, group_of: dict[str, str]) -> tuple[str, str]:
    """The source material leaf and its recovered shading group for a rebuilt mesh or one of its subsets, through the mesh's own reference; a leaf outside the network is its own group."""
    identifier, target = _reference_arc(prim)
    if not identifier:
        # an authored part (no reference into a source) carries its appearance group on the prim it binds
        holder = prim.GetChild(subset_name) if subset_name else prim
        attribute = holder.GetAttribute("appearance:group") if holder else None
        return "", str(attribute.Get()) if attribute and attribute.Get() else (subset_name or "")
    stage = sources.get(identifier)
    if stage is None or not target:
        return "", ""
    source = stage.GetPrimAtPath(target)
    if not source or not source.IsValid():
        return "", ""
    if subset_name:
        source = source.GetChild(subset_name)
        if not source or not source.IsValid():
            # a subset the rebuild authored (not one the export carried) names its own group
            return "", subset_name
    bound = UsdShade.MaterialBindingAPI(source).GetDirectBinding().GetMaterialPath()
    leaf = "" if bound.isEmpty else bound.name
    return leaf, group_of.get(leaf, leaf)


def _world_points(mesh: UsdGeom.Mesh) -> np.ndarray:
    points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
    if len(points) == 0:
        return points.reshape(0, 3)
    matrix = np.asarray(UsdGeom.Xformable(mesh.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
    return (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]


def coincident_pairs(boxes: pd.DataFrame, *, optical_classes: set[str], thresholds: Thresholds) -> pd.DataFrame:
    """Pairs of meshes, at least one optical, whose footprints overlap and whose faces share a plane along their thin axis."""
    if boxes.empty:
        return pd.DataFrame(columns=["a", "b", "class_a", "class_b", "axis", "plane_gap_m", "footprint_iou"])
    low = boxes[["x0", "y0", "z0"]].to_numpy()
    high = boxes[["x1", "y1", "z1"]].to_numpy()
    optical = boxes["class"].isin(optical_classes).to_numpy()
    rows = []
    for i in np.nonzero(optical)[0]:
        overlap = np.minimum(high[i], high) - np.maximum(low[i], low)
        touching = np.all(overlap >= -thresholds.coincident_tolerance_m, axis=1)
        touching[i] = False
        for j in np.nonzero(touching)[0]:
            if optical[j] and j < i:
                continue
            size_i, size_j = high[i] - low[i], high[j] - low[j]
            smaller = size_i if np.prod(np.sort(size_i)[1:]) <= np.prod(np.sort(size_j)[1:]) else size_j
            axis = int(np.argmin(smaller))
            others = [k for k in range(3) if k != axis]
            inter = np.prod(np.clip(overlap[j][others], 0.0, None))
            union = np.prod(size_i[others]) + np.prod(size_j[others]) - inter
            iou = float(inter / union) if union > 0 else 0.0
            gap = float(min(abs(high[i][axis] - high[j][axis]), abs(low[i][axis] - low[j][axis])))
            if iou >= thresholds.footprint_iou_min and gap <= thresholds.coincident_tolerance_m:
                rows.append({"a": boxes.iloc[i]["prim"], "b": boxes.iloc[j]["prim"], "class_a": boxes.iloc[i]["class"], "class_b": boxes.iloc[j]["class"], "axis": "xyz"[axis], "plane_gap_m": round(gap, 6), "footprint_iou": round(iou, 4)})
    return pd.DataFrame(rows, columns=["a", "b", "class_a", "class_b", "axis", "plane_gap_m", "footprint_iou"])


def audit(
    stage_path: Path,
    *,
    evaluable_classes: set[str],
    optical_classes: set[str],
    label_attribute: str,
    measured_root: str,
    library_root: str,
    thresholds: Thresholds,
    shading_network: Path | None = None,
    spec_bindings: dict[tuple[str, str], str] | None = None,
    coated_families: set[str] | None = None,
    faceting_classes: set[str] | None = None,
    device: bool = False,
) -> AuditResult:
    """Audit every renderable mesh and material subset of a composed stage against the appearance integrity rules."""
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    sources = _SourceStages()
    group_of: dict[str, str] = {}
    if shading_network is not None:
        payload = json.loads(Path(shading_network).read_text(encoding="utf-8"))
        group_of = {record["usd_material_name"]: record["shading_group"] for record in payload["records"]}
    coated = set(coated_families or set())
    faceting_classes = set(faceting_classes or set())
    materials: dict[str, dict[str, Any]] = {}
    normal_checks: dict[str, dict[str, Any]] = {}
    prim_rows, box_rows = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.inherited:
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        mesh = UsdGeom.Mesh(prim)
        label = _class_of(prim, label_attribute)
        subsets = [s for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)) if s.GetFamilyNameAttr().Get() == "materialBind"]
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        st_values = np.asarray(st.Get() if st and st.HasValue() else [], dtype=np.float64)
        uv_abs = float(np.abs(st_values).max()) if st_values.size else float("nan")
        faceted = _faceted_fraction(mesh, thresholds.faceted_angle_deg, thresholds.faceted_crease_deg) if label in faceting_classes else 0.0
        world = _world_points(mesh)
        if len(world):
            box_rows.append({"prim": str(prim.GetPath()), "class": label, "x0": world[:, 0].min(), "y0": world[:, 1].min(), "z0": world[:, 2].min(), "x1": world[:, 0].max(), "y1": world[:, 1].max(), "z1": world[:, 2].max()})
        targets = [(str(prim.GetPath()), "", prim)] if not subsets else [(str(s.GetPrim().GetPath()), s.GetPrim().GetName(), s.GetPrim()) for s in subsets]
        for target_path, subset_name, target in targets:
            bound, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()
            material_path = str(bound.GetPath()) if bound else ""
            if bound and material_path not in materials:
                materials[material_path] = material_record(bound, measured_root=measured_root, library_root=library_root)
                for texture in materials[material_path]["normal_maps"]:
                    if texture not in normal_checks:
                        normal_checks[texture] = normal_map_check(texture, thresholds=thresholds, device=device)
            record = materials.get(material_path, {})
            leaf, group = source_groups(sources, prim, subset_name, group_of)
            expected = ""
            if spec_bindings is not None and label:
                expected = spec_bindings.get((label, group), spec_bindings.get((label, "*"), ""))
            prim_rows.append({
                "prim": target_path,
                "mesh": str(prim.GetPath()),
                "subset": subset_name,
                "semantic_class": label,
                "evaluable": label in evaluable_classes,
                "source_material": leaf,
                "shading_group": group,
                "material": material_path,
                "family": record.get("family", ""),
                "root": record.get("root", "none"),
                "grounded": bool(record.get("grounded", False)),
                "expected_family": expected,
                "has_textures": bool(record.get("normal_maps") or record.get("colour_maps")),
                "st_present": bool(st_values.size),
                "st_abs_max": uv_abs,
                "faceted_fraction": round(faceted, 4),
            })
    prims = pd.DataFrame(prim_rows)
    material_frame = pd.DataFrame(list(materials.values()))
    if not material_frame.empty:
        hues = material_frame.apply(lambda r: colour_hue(r["specular_colour"] if r["specular_colour"] is not None else r["colour"]), axis=1)
        material_frame["hue_deg"] = [round(h, 1) for h, _ in hues]
        material_frame["saturation"] = [round(s, 3) for _, s in hues]
        material_frame["normal_maps_valid"] = material_frame["normal_maps"].apply(lambda maps: all(normal_checks[m]["valid"] for m in maps) if maps else True)
    pairs = coincident_pairs(pd.DataFrame(box_rows), optical_classes=optical_classes, thresholds=thresholds)
    findings = _findings(prims, material_frame, pairs, normal_checks, thresholds=thresholds, coated=coated, spec_given=spec_bindings is not None, faceting_classes=faceting_classes)
    counts = findings.groupby("kind").size().to_dict() if not findings.empty else {}
    evaluable = prims[prims["evaluable"]] if not prims.empty else prims
    summary = {
        "stage": str(stage_path),
        "meshes": int(prims["mesh"].nunique()) if not prims.empty else 0,
        "bindings_checked": int(len(prims)),
        "evaluable_bindings": int(len(evaluable)),
        "grounded_evaluable": int(evaluable["grounded"].sum()) if not evaluable.empty else 0,
        "materials": int(len(material_frame)),
        "normal_maps_checked": len(normal_checks),
        "normal_maps_invalid": sum(1 for check in normal_checks.values() if not check["valid"]),
        "coincident_pairs": int(len(pairs)),
        "findings_total": int(len(findings)),
        "findings_by_kind": {kind: int(counts.get(kind, 0)) for kind in FINDING_KINDS},
        "normal_map_checks": list(normal_checks.values()),
    }
    return AuditResult(prims=prims, materials=material_frame, pairs=pairs, findings=findings, summary=summary)


def _findings(prims: pd.DataFrame, materials: pd.DataFrame, pairs: pd.DataFrame, normal_checks: dict[str, dict[str, Any]], *, thresholds: Thresholds, coated: set[str], spec_given: bool, faceting_classes: set[str]) -> pd.DataFrame:
    rows = []
    by_material = materials.set_index("material").to_dict(orient="index") if not materials.empty else {}
    for row in prims.itertuples(index=False):
        if not row.semantic_class:
            rows.append({"kind": "unlabelled", "prim": row.prim, "class": "", "material": row.material, "detail": "renderable mesh with no semantic class"})
        if not row.evaluable:
            continue
        record = by_material.get(row.material, {})
        if not row.material:
            rows.append({"kind": "unbound", "prim": row.prim, "class": row.semantic_class, "material": "", "detail": "no material bound"})
            continue
        if not row.grounded:
            rows.append({"kind": "placeholder_material", "prim": row.prim, "class": row.semantic_class, "material": row.material, "detail": f"{row.root} material {row.material.rsplit('/', 1)[-1]} carries no physical provenance (source group {row.shading_group or 'unknown'})"})
        if spec_given and row.expected_family and row.family != row.expected_family:
            rows.append({"kind": "spec_mismatch", "prim": row.prim, "class": row.semantic_class, "material": row.material, "detail": f"bound family {row.family or 'none'} where the appearance spec requires {row.expected_family} for {row.semantic_class}/{row.shading_group or '*'}"})
        for texture in record.get("normal_maps", []) or []:
            check = normal_checks.get(texture, {})
            if not check.get("valid", True):
                rows.append({"kind": "invalid_normal_map", "prim": row.prim, "class": row.semantic_class, "material": row.material, "detail": f"{Path(texture).name}: grayscale={check.get('grayscale')} below_surface={check.get('below_surface_fraction')}"})
        if row.has_textures and not row.st_present:
            rows.append({"kind": "uv_missing", "prim": row.prim, "class": row.semantic_class, "material": row.material, "detail": "textured material on a mesh with no st primvar"})
        elif row.has_textures and row.st_abs_max > thresholds.uv_abs_max:
            rows.append({"kind": "uv_blowup", "prim": row.prim, "class": row.semantic_class, "material": row.material, "detail": f"st reaches {row.st_abs_max:.3g} against a limit of {thresholds.uv_abs_max}"})
        hue, saturation = colour_hue(record.get("specular_colour") or record.get("colour"))
        if record and not np.isnan(hue) and thresholds.tint_hue_low_deg <= hue <= thresholds.tint_hue_high_deg and saturation >= thresholds.tint_saturation_min and record.get("family") not in coated:
            rows.append({"kind": "unsupported_tint", "prim": row.prim, "class": row.semantic_class, "material": row.material, "detail": f"hue {hue:.0f} deg saturation {saturation:.2f} without a declared coating"})
        if row.semantic_class in faceting_classes and row.faceted_fraction > thresholds.faceted_fraction_max:
            rows.append({"kind": "faceted_optical_face", "prim": row.prim, "class": row.semantic_class, "material": row.material, "detail": f"{row.faceted_fraction:.1%} of smooth-region corners carry faceted normals"})
    for pair in pairs.itertuples(index=False):
        rows.append({"kind": "coincident_optical_surface", "prim": pair.a, "class": pair.class_a, "material": "", "detail": f"shares a plane with {pair.b} ({pair.class_b}) along {pair.axis}: gap {pair.plane_gap_m} m, footprint IoU {pair.footprint_iou}"})
    return pd.DataFrame(rows, columns=["kind", "prim", "class", "material", "detail"])


def render_attribution(render_dir: Path, findings: pd.DataFrame) -> pd.DataFrame:
    """Pixels each flagged prim occupies in every retained view, read from the capture label files."""
    flagged = set(findings["prim"]) | {path.rsplit("/", 1)[0] for path in findings["prim"]}
    rows = []
    for labels_path in sorted(Path(render_dir).glob("*.labels.json")):
        payload = json.loads(labels_path.read_text(encoding="utf-8"))
        instance = payload.get("annotators", {}).get("instance_segmentation", {})
        id_to_prim = instance.get("idToLabels", {})
        pixels = instance.get("pixels_per_id", {})
        total = float(sum(pixels.values())) or 1.0
        for instance_id, prim in id_to_prim.items():
            if prim in flagged:
                rows.append({"view": payload.get("view", labels_path.stem), "prim": prim, "instance_id": int(instance_id), "pixels": int(pixels.get(instance_id, 0)), "fraction": round(pixels.get(instance_id, 0) / total, 5)})
    return pd.DataFrame(rows, columns=["view", "prim", "instance_id", "pixels", "fraction"])


def finding_mask(render_dir: Path, view: str, prims: set[str]) -> np.ndarray:
    """Boolean mask of the pixels of the given prims in one retained view's instance buffer."""
    payload = json.loads((Path(render_dir) / f"{view}.labels.json").read_text(encoding="utf-8"))
    id_to_prim = payload["annotators"]["instance_segmentation"]["idToLabels"]
    ids = [int(i) for i, prim in id_to_prim.items() if prim in prims or prim.rsplit("/", 1)[0] in prims]
    instance = np.load(Path(render_dir) / f"{view}__instance_segmentation.npy")
    return np.isin(instance, ids)


def write_gate_config(path: Path, *, spec: Path, thresholds: Thresholds, optical_classes: set[str], faceting_classes: set[str], coated_families: set[str], shading_network: Path | None, label_attribute: str, measured_root: str, library_root: str) -> Path:
    """The appearance-integrity settings the release gate's acceptance report reads, written once from resolved knobs."""
    payload = {
        "spec": str(spec),
        "thresholds": thresholds.__dict__,
        "optical_classes": sorted(optical_classes),
        "faceting_classes": sorted(faceting_classes),
        "coated_families": sorted(coated_families),
        "shading_network": str(shading_network) if shading_network else "",
        "label_attribute": label_attribute,
        "measured_root": measured_root,
        "library_root": library_root,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
