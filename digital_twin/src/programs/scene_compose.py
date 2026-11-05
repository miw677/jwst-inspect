#!/usr/bin/env python
"""Compose the rebuilt hierarchy onto the source scene: one overlay that retires the source copies and binds and labels the rebuilt meshes.

A rebuilt `Geom` references a mesh deep inside the source file, so the mesh's own material binding points outside the
reference scope and USD elides it; the source copy of the same mesh stays active under the target prim. This program
reads what the rebuild overlays claim, deactivates every claimed source copy and every declared export artifact at its
composed path, binds each rebuilt mesh explicitly (measured-by-class, then the textured library by source material
name, then the source material) and authors the semantic label three ways from one value. It then verifies its own
overlay on a copy of the scene and fails on any floor it misses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pxr import Sdf, Tf, Usd, UsdGeom, UsdSemantics, UsdShade, UsdUtils

from programs import semantics

SCHEMA = "scene_compose_v1"
BIND_KINDS = ("measured", "library", "source", "unbound")


@dataclass
class Claim:
    """One rebuilt mesh: where it lives now, the wrapper that placed it, the source mesh it references, and its class."""

    geom_path: str
    wrapper_path: str
    source_path: str
    label: str
    overlay: str
    retired: bool = False


RETIRED_ATTRIBUTE = "component:retired"


@dataclass
class Binding:
    """Which material a rebuilt prim was bound to and by which rule."""

    prim_path: str
    kind: str
    material_path: str
    source_material: str
    subset: str = ""


@dataclass
class Claims:
    """Everything the overlays declare: claims, labelled group prims, and the overlays they came from."""

    claims: list[Claim] = field(default_factory=list)
    groups: list[tuple[str, str, str]] = field(default_factory=list)
    overlays: list[str] = field(default_factory=list)


def _walk(spec: Sdf.PrimSpec):
    yield spec
    for child in spec.nameChildren:
        yield from _walk(child)


def _attr_default(spec: Sdf.PrimSpec, name: str) -> Any:
    attribute = spec.attributes.get(name)
    return attribute.default if attribute is not None else None


def read_claims(overlays: list[Path], source_path_attrs: list[str], *, label_attribute: str, geom_name: str = "Geom") -> Claims:
    """Read the claims and labelled group prims from the overlay layers themselves, so no run-directory JSON is a dependency."""
    found = Claims()
    by_source: dict[str, str] = {}
    by_wrapper: dict[str, str] = {}
    for overlay in overlays:
        layer = Sdf.Layer.FindOrOpen(str(overlay))
        if layer is None:
            raise RuntimeError(f"overlay did not open: {overlay}")
        found.overlays.append(str(overlay))
        wrappers: set[str] = set()
        labelled: list[tuple[str, str]] = []
        for spec in (s for root in layer.rootPrims for s in _walk(root)):
            path = str(spec.path)
            source = next((_attr_default(spec, name) for name in source_path_attrs if _attr_default(spec, name)), None)
            label = _attr_default(spec, label_attribute)
            if label is not None:
                labelled.append((path, str(label)))
            if source is None:
                continue
            if label is None:
                raise RuntimeError(f"claim without a label: {path} in {overlay} carries a source path but no {label_attribute}")
            geom = spec.nameChildren.get(geom_name)
            if geom is None:
                raise RuntimeError(f"claim without geometry: {path} in {overlay} has no child {geom_name}")
            if str(source) in by_source:
                raise RuntimeError(f"duplicate claim on source {source}: {by_source[str(source)]} and {path}")
            if path in by_wrapper:
                raise RuntimeError(f"duplicate wrapper path {path}: {by_wrapper[path]} and {overlay}")
            by_source[str(source)] = path
            by_wrapper[path] = str(overlay)
            wrappers.add(path)
            found.claims.append(Claim(str(geom.path), path, str(source), str(label), str(overlay), bool(_attr_default(spec, RETIRED_ATTRIBUTE))))
        for path, label in labelled:
            parent = str(Sdf.Path(path).GetParentPath())
            if path not in wrappers and parent not in wrappers:
                found.groups.append((path, label, str(overlay)))
    return found


def composed_path(source_path: str, source_root: str, target_prim: str) -> str:
    """Map a path inside the source file to where it composes under the target prim."""
    root = Sdf.Path(source_root)
    path = Sdf.Path(source_path)
    if path == root:
        return target_prim
    if not path.HasPrefix(root):
        raise ValueError(f"source path {source_path} is not under the source root {source_root}")
    return str(path.ReplacePrefix(root, Sdf.Path(target_prim)))


def source_material_name(source_stage: Usd.Stage, source_path: str) -> tuple[str, list[tuple[str, str]]]:
    """Return the source mesh's direct material path and the (subset name, material path) pairs of its bound GeomSubsets."""
    prim = source_stage.GetPrimAtPath(source_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"source prim missing: {source_path}")
    direct = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
    subsets = []
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
        bound = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding().GetMaterialPath()
        if not bound.isEmpty:
            subsets.append((subset.GetPrim().GetName(), str(bound)))
    return ("" if direct.isEmpty else str(direct)), subsets


def covering_subset_materials(prim: Usd.Prim) -> list[str]:
    """The bound materials of a mesh's material-bind subsets when those subsets cover every face, else an empty list; a multi-primitive glTF mesh converts this way, with no binding on the mesh itself."""
    mesh = UsdGeom.Mesh(prim)
    counts = mesh.GetFaceVertexCountsAttr().Get() if mesh else None
    if not counts:
        return []
    covered, materials = set(), []
    for subset in UsdGeom.Subset.GetGeomSubsets(UsdGeom.Imageable(prim), elementType=UsdGeom.Tokens.face, familyName=UsdShade.Tokens.materialBind):
        bound, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
        if not bound:
            return []
        materials.append(str(bound.GetPath()))
        covered.update(int(i) for i in (subset.GetIndicesAttr().Get() or []))
    return materials if materials and covered == set(range(len(counts))) else []


APPLIES_TO = "material:appliesTo"
WILDCARD = "*"


def class_materials(measured_layers: list[Path], *, applies_attribute: str = "material:appliesToClass") -> dict[tuple[str, str], str]:
    """Map (semantic class, source material leaf or '*') to the measured material that declares it, reading the layer wherever the materials sit.

    A material declares its reach either as one class (the legacy class-wide attribute, which covers every source material of
    that class) or as a token list of class|source-material pairs, so one class can carry several physical families. When a
    material carries tokens they are its whole reach, and its class-wide attribute is descriptive only.
    """
    mapping: dict[tuple[str, str], str] = {}

    def claim(key: tuple[str, str], path: str, layer_path: Path) -> None:
        if key in mapping:
            raise RuntimeError(f"{key[0]}|{key[1]} declared by two measured materials: {mapping[key]} and {path} (in {layer_path})")
        mapping[key] = path

    for layer_path in measured_layers:
        layer = Sdf.Layer.FindOrOpen(str(layer_path))
        if layer is None:
            raise RuntimeError(f"measured material layer did not open: {layer_path}")
        for spec in (s for root in layer.rootPrims for s in _walk(root)):
            applies = _attr_default(spec, applies_attribute)
            tokens = _attr_default(spec, APPLIES_TO)
            if applies is None and tokens is None:
                continue
            if spec.typeName != "Material":
                raise RuntimeError(f"{applies_attribute} or {APPLIES_TO} on a non-material prim: {spec.path} in {layer_path}")
            if applies is not None and tokens is None:
                claim((str(applies), WILDCARD), str(spec.path), layer_path)
            for token in tokens or []:
                semantic_class, _, source = str(token).partition("|")
                claim((semantic_class, source or WILDCARD), str(spec.path), layer_path)
    return mapping


def library_materials(composed: Usd.Stage, library_root: str) -> tuple[dict[str, str], bool]:
    """Return name -> path for the materials under the library root, and whether the root exists in this scene."""
    root = composed.GetPrimAtPath(library_root)
    if not root or not root.IsValid():
        return {}, False
    return {p.GetName(): str(p.GetPath()) for p in root.GetChildren() if UsdShade.Material(p)}, True


def library_lookup(library: dict[str, str], name: str) -> str:
    """Exact name first, then the sanitised spelling the library author may have used."""
    if not name:
        return ""
    return library.get(name) or library.get(name.replace("-", "_")) or ""


def _bind(out: Usd.Stage, composed: Usd.Stage, prim_path: str, target_path: str) -> None:
    over = out.OverridePrim(prim_path)
    material = UsdShade.Material(composed.GetPrimAtPath(target_path))
    if not material:
        raise RuntimeError(f"binding target is not a material in the composed scene: {target_path}")
    if not UsdShade.MaterialBindingAPI.Apply(over).Bind(material):
        raise RuntimeError(f"bind failed: {prim_path} -> {target_path}")


def _label(out: Usd.Stage, prim_path: str, label: str, *, label_attribute: str, label_instance: str, group2_attribute: str) -> None:
    semantics.author_labels(out.OverridePrim(prim_path), label, label_attribute=label_attribute, label_instance=label_instance, group2_attribute=group2_attribute)


def resolve_binding(
    *,
    label: str,
    source_material: str,
    measured: dict[tuple[str, str], str],
    library: dict[str, str],
    source_root: str,
    target_prim: str,
    composed: Usd.Stage,
) -> tuple[str, str]:
    """Return (kind, composed material path) by the rule measured-by-class-and-source, measured-by-class, then library, then source, else unbound."""
    name = Sdf.Path(source_material).name if source_material else ""
    if (label, name) in measured:
        return "measured", measured[(label, name)]
    if (label, WILDCARD) in measured:
        return "measured", measured[(label, WILDCARD)]
    in_library = library_lookup(library, name)
    if in_library:
        return "library", in_library
    if source_material:
        composed_material = composed_path(source_material, source_root, target_prim)
        prim = composed.GetPrimAtPath(composed_material)
        if prim and prim.IsValid():
            return "source", composed_material
    return "unbound", ""


def author(
    *,
    scene: Path,
    source: Path,
    out: Path,
    claims: Claims,
    target_prim: str,
    source_root: str,
    label_attribute: str,
    label_instance: str,
    group2_attribute: str,
    material_library_root: str,
    measured_layers: list[Path],
    source_material_root: str,
    exclude_source_paths: list[str],
) -> dict[str, Any]:
    """Write the composition overlay and return what it authored."""
    composed = Usd.Stage.Open(str(scene))
    if composed is None:
        raise RuntimeError(f"scene did not open: {scene}")
    source_stage = Usd.Stage.Open(str(source))
    if source_stage is None:
        raise RuntimeError(f"source did not open: {source}")

    measured = class_materials(measured_layers)
    for (cls, source), path in measured.items():
        if not UsdShade.Material(composed.GetPrimAtPath(path)):
            raise RuntimeError(f"measured material for {cls}|{source} at {path} is not composed in {scene}")
    library, library_present = library_materials(composed, material_library_root)
    print(f"[COMPOSE step] measured_classes={len(measured)} library_root={material_library_root} present={library_present} library_materials={len(library)}", flush=True)

    excluded_set = set(exclude_source_paths)
    offending = [c for c in claims.claims if c.source_path in excluded_set or any(Sdf.Path(c.source_path).HasPrefix(Sdf.Path(e)) for e in excluded_set)]
    if offending:
        raise RuntimeError(f"{len(offending)} claims reference excluded source paths, first {offending[0].wrapper_path} -> {offending[0].source_path}; regenerate the overlay with the same exclusions")

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp.usda")
    if temporary.exists():
        temporary.unlink()
    overlay = Usd.Stage.CreateNew(str(temporary))
    UsdGeom.SetStageUpAxis(overlay, UsdGeom.GetStageUpAxis(composed))
    UsdGeom.SetStageMetersPerUnit(overlay, UsdGeom.GetStageMetersPerUnit(composed))

    deactivated = []
    for claim in claims.claims:
        copy = composed_path(claim.source_path, source_root, target_prim)
        if not composed.GetPrimAtPath(copy).IsValid():
            raise RuntimeError(f"claimed source copy missing in the composed scene: {copy} (claimed by {claim.wrapper_path})")
        overlay.OverridePrim(copy).SetActive(False)
        deactivated.append(copy)
    excluded_composed = []
    for source_path in exclude_source_paths:
        copy = composed_path(source_path, source_root, target_prim)
        if not composed.GetPrimAtPath(copy).IsValid():
            raise RuntimeError(f"excluded source path missing in the composed scene: {source_path} -> {copy}")
        overlay.OverridePrim(copy).SetActive(False)
        excluded_composed.append(copy)

    bindings: list[Binding] = []
    counts: Counter[str] = Counter()
    subsets_rebound = 0
    started = time.perf_counter()
    # a retired claim (a part the flight geometry replaces) keeps its source copy off and goes inactive itself
    retired = [claim.wrapper_path for claim in claims.claims if claim.retired]
    for path in retired:
        overlay.OverridePrim(path).SetActive(False)
    for index, claim in enumerate(claims.claims, start=1):
        if claim.retired:
            continue
        source_material, subsets = source_material_name(source_stage, claim.source_path)
        kind, material_path = resolve_binding(
            label=claim.label, source_material=source_material, measured=measured, library=library,
            source_root=source_root, target_prim=target_prim, composed=composed,
        )
        if kind != "unbound":
            _bind(overlay, composed, claim.geom_path, material_path)
        geom_row = len(bindings)
        bindings.append(Binding(claim.geom_path, kind, material_path, source_material))
        subset_kinds = []
        for subset_name, subset_material in subsets:
            subset_kind, subset_target = resolve_binding(
                label=claim.label, source_material=subset_material, measured=measured, library=library,
                source_root=source_root, target_prim=target_prim, composed=composed,
            )
            if subset_kind != "unbound":
                _bind(overlay, composed, f"{claim.geom_path}/{subset_name}", subset_target)
                subsets_rebound += 1
            subset_kinds.append(subset_kind)
            bindings.append(Binding(f"{claim.geom_path}/{subset_name}", subset_kind, subset_target, subset_material, subset=subset_name))
        # a mesh bound only through subsets that cover all its faces renders bound; it takes its subsets' kind when they agree
        if kind == "unbound" and subset_kinds and "unbound" not in subset_kinds and covering_subset_materials(source_stage.GetPrimAtPath(claim.source_path)):
            kind = subset_kinds[0] if len(set(subset_kinds)) == 1 else "source"
            bindings[geom_row] = Binding(claim.geom_path, kind, "", source_material)
        counts[kind] += 1
        _label(overlay, claim.geom_path, claim.label, label_attribute=label_attribute, label_instance=label_instance, group2_attribute=group2_attribute)
        _label(overlay, claim.wrapper_path, claim.label, label_attribute=label_attribute, label_instance=label_instance, group2_attribute=group2_attribute)
        if index % 200 == 0 or index == len(claims.claims):
            print(f"[COMPOSE step] claims={index}/{len(claims.claims)} bound={dict(counts)} subsets_rebound={subsets_rebound} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    for path, label, _ in claims.groups:
        _label(overlay, path, label, label_attribute=label_attribute, label_instance=label_instance, group2_attribute=group2_attribute)

    # meshes of the delivered source no subtree claimed stay under the target with the class the semantics stage gave them;
    # they take the measured family their class and source material resolve to, and otherwise keep the source material
    residual: list[Binding] = []
    retired_paths = {*deactivated, *excluded_composed}
    target = composed.GetPrimAtPath(target_prim)
    if target and target.IsValid():
        walk = iter(Usd.PrimRange(target))
        for prim in walk:
            if str(prim.GetPath()) in retired_paths:
                walk.PruneChildren()
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            label = semantics.read_label(prim, label_attribute=label_attribute, label_instance=label_instance)
            if not label:
                continue
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            source_material = str(bound.GetPath()) if bound else ""
            name = Sdf.Path(source_material).name if source_material else ""
            # the residual mesh already binds its composed source material, so only the measured and library rules can replace it
            if (label, name) in measured or (label, WILDCARD) in measured:
                kind, material_path = "measured", measured.get((label, name)) or measured[(label, WILDCARD)]
            elif library_lookup(library, name):
                kind, material_path = "library", library_lookup(library, name)
            else:
                kind, material_path = ("source", source_material) if source_material else ("unbound", "")
            if kind in ("measured", "library"):
                _bind(overlay, composed, str(prim.GetPath()), material_path)
            residual.append(Binding(str(prim.GetPath()), kind, material_path, source_material))
    print(f"[COMPOSE step] residual_meshes={len(residual)} bound={dict(Counter(b.kind for b in residual))}", flush=True)

    overlay.GetRootLayer().Save()
    del overlay
    temporary.replace(out)
    # A layer registry entry from an earlier open of the same path would otherwise serve the previous content.
    cached = Sdf.Layer.Find(str(out)) or Sdf.Layer.Find(str(out.resolve()))
    if cached is not None:
        cached.Reload()

    total = len(claims.claims) - len(retired)
    return {
        "out": str(out),
        "claims": total,
        "retired_claims": retired,
        "groups": len(claims.groups),
        "deactivated_source_copies": len(deactivated),
        "excluded_composed_paths": excluded_composed,
        "measured_materials": {f"{cls}|{source}": path for (cls, source), path in measured.items()},
        "library_root_present": library_present,
        "library_materials": len(library),
        "source_material_root": source_material_root,
        "bindings": {kind: counts.get(kind, 0) for kind in BIND_KINDS},
        "subsets_rebound": subsets_rebound,
        "bound_fraction": (total - counts.get("unbound", 0)) / total if total else 0.0,
        "unbound_paths": [b.prim_path for b in bindings if b.kind == "unbound" and not b.subset],
        "binding_rows": [b.__dict__ for b in bindings],
        "classes": dict(Counter(c.label for c in claims.claims).most_common()),
        "residual_bindings": {kind: sum(1 for b in residual if b.kind == kind) for kind in BIND_KINDS},
        "residual_rows": [b.__dict__ for b in residual],
    }


def _verification_stage(scene: Path, overlay: Path) -> Usd.Stage:
    """Open a copy of the scene whose root layer carries the new overlay as its strongest sublayer, leaving the scene file untouched."""
    root = Sdf.Layer.FindOrOpen(str(scene))
    if root is None:
        raise RuntimeError(f"scene did not open for verification: {scene}")
    anonymous = Sdf.Layer.CreateAnonymous(f"verify_{scene.stem}.usda")
    anonymous.TransferContent(root)
    overlay_identifier = str(overlay.resolve())
    resolved = []
    for sublayer in anonymous.subLayerPaths:
        if Sdf.Layer.IsAnonymousLayerIdentifier(sublayer) or Path(sublayer).is_absolute():
            resolved.append(sublayer)
        else:
            resolved.append(str((scene.parent / sublayer).resolve()))
    # A scene that already sublayers an earlier output of this program is re-verified with the new overlay in front, once.
    anonymous.subLayerPaths = [overlay_identifier, *(s for s in resolved if s != overlay_identifier)]
    return Usd.Stage.Open(anonymous)


def binding_diagnostics(prim: Usd.Prim) -> int:
    """Count the unresolved-target warnings USD emits when the binding relationship's targets are computed, the validator's own signal."""
    relationship = prim.GetRelationship(UsdShade.Tokens.materialBinding)
    if not relationship:
        return 0
    delegate = UsdUtils.CoalescingDiagnosticDelegate()
    relationship.GetTargets()
    diagnostics = delegate.TakeUncoalescedDiagnostics()
    return sum(
        1
        for d in diagnostics
        if d.diagnosticCode == Tf.TF_DIAGNOSTIC_WARNING_TYPE and "_ReportErrors" in d.sourceFunction and str(relationship.GetPath()) in d.commentary
    )


def verify(
    *,
    scene: Path,
    overlay: Path,
    claims: Claims,
    authored: dict[str, Any],
    target_prim: str,
    source_root: str,
    label_attribute: str,
    label_instance: str,
    group2_attribute: str,
    material_library_root: str,
    min_bound_fraction: float,
) -> dict[str, Any]:
    """Re-read the scene with the overlay in place and measure what a consumer would see."""
    stage = _verification_stage(scene, overlay)
    active_meshes = [p for p in stage.Traverse() if UsdGeom.Mesh(p)]
    measured_paths = set(authored["measured_materials"].values())
    rebuilt_active = 0
    by_kind: Counter[str] = Counter()
    labels_missing: list[str] = []
    diagnostics = 0
    per_class: Counter[str] = Counter()
    live = [claim for claim in claims.claims if not claim.retired]
    for claim in live:
        prim = stage.GetPrimAtPath(claim.geom_path)
        if not prim or not prim.IsActive() or not UsdGeom.Mesh(prim):
            labels_missing.append(f"not an active mesh: {claim.geom_path}")
            continue
        rebuilt_active += 1
        per_class[claim.label] += 1
        diagnostics += binding_diagnostics(prim)
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        bound_path = str(bound.GetPath()) if bound else ""
        if not bound_path:
            # a mesh with no binding of its own counts as bound when its material-bind subsets cover every face
            covering = covering_subset_materials(prim)
            bound_path = covering[0] if covering else ""
        if not bound_path:
            by_kind["unbound"] += 1
        elif bound_path in measured_paths:
            by_kind["measured"] += 1
        elif Sdf.Path(bound_path).HasPrefix(Sdf.Path(material_library_root)):
            by_kind["library"] += 1
        elif Sdf.Path(bound_path).HasPrefix(Sdf.Path(target_prim)):
            by_kind["source"] += 1
        else:
            by_kind["other"] += 1
        for path in (claim.geom_path, claim.wrapper_path):
            labels_missing.extend(_label_problems(stage.GetPrimAtPath(path), claim.label, label_attribute, label_instance, group2_attribute))
    for path, label, _ in claims.groups:
        labels_missing.extend(_label_problems(stage.GetPrimAtPath(path), label, label_attribute, label_instance, group2_attribute))

    copies_active = [p for p in (composed_path(c.source_path, source_root, target_prim) for c in claims.claims) if _is_active(stage, p)]
    excluded_active = [p for p in authored["excluded_composed_paths"] if _is_active(stage, p)]
    retired_active = [c.wrapper_path for c in claims.claims if c.retired and _is_active(stage, c.wrapper_path)]
    total = len(live)
    bound_fraction = (rebuilt_active - by_kind.get("unbound", 0)) / total if total else 0.0
    failures = []
    if bound_fraction < min_bound_fraction:
        failures.append(f"bound_fraction {bound_fraction:.4f} below floor {min_bound_fraction:.4f} ({by_kind.get('unbound', 0)} unbound)")
    if copies_active:
        failures.append(f"{len(copies_active)} claimed source copies still active, first {copies_active[0]}")
    if excluded_active:
        failures.append(f"{len(excluded_active)} excluded artifacts still active, first {excluded_active[0]}")
    if labels_missing:
        failures.append(f"{len(labels_missing)} label problems, first: {labels_missing[0]}")
    if diagnostics:
        failures.append(f"{diagnostics} unresolved binding target diagnostics on rebuilt meshes")
    if rebuilt_active != total:
        failures.append(f"rebuilt meshes active {rebuilt_active} of {total} claimed")
    if retired_active:
        failures.append(f"{len(retired_active)} retired claims still active, first {retired_active[0]}")
    return {
        "meshes_active": len(active_meshes),
        "rebuilt_geoms_active": rebuilt_active,
        "unclaimed_active_meshes": len(active_meshes) - rebuilt_active,
        "source_copies_active": len(copies_active),
        "retired_claims": len(claims.claims) - len(live),
        "excluded_active": len(excluded_active),
        "bound_by_kind": {kind: by_kind.get(kind, 0) for kind in (*BIND_KINDS, "other")},
        "bound_fraction": bound_fraction,
        "min_bound_fraction": min_bound_fraction,
        "labels_missing": len(labels_missing),
        "label_problems": labels_missing,
        "binding_diagnostics": diagnostics,
        "per_class": dict(per_class.most_common()),
        "failures": failures,
        "passed": not failures,
    }


def _is_active(stage: Usd.Stage, path: str) -> bool:
    prim = stage.GetPrimAtPath(path)
    return bool(prim) and prim.IsActive()


def _label_problems(prim: Usd.Prim, label: str, label_attribute: str, label_instance: str, group2_attribute: str) -> list[str]:
    if not prim or not prim.IsValid():
        return [f"prim missing: {prim.GetPath() if prim else 'invalid'}"]
    problems = []
    path = str(prim.GetPath())
    if prim.GetAttribute(label_attribute).Get() != label:
        problems.append(f"{label_attribute} != {label} on {path}")
    if not prim.HasAPI(UsdSemantics.LabelsAPI, label_instance):
        problems.append(f"LabelsAPI:{label_instance} not applied on {path}")
    else:
        labels = UsdSemantics.LabelsAPI(prim, label_instance).GetLabelsAttr().Get()
        if labels is None or list(labels) != [label]:
            problems.append(f"labels {list(labels) if labels is not None else None} != [{label}] on {path}")
    if prim.GetAttribute(group2_attribute).Get() != label:
        problems.append(f"{group2_attribute} != {label} on {path}")
    return problems


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="the composed root layer the overlay is verified against")
    parser.add_argument("--source", type=Path, required=True, help="the source file the target prim references")
    parser.add_argument("--target-prim", default="/World/Target")
    parser.add_argument("--source-root", default="/root")
    parser.add_argument("--overlay", type=Path, action="append", default=[], help="rebuild overlay carrying source-path claims, repeatable")
    parser.add_argument("--source-path-attrs", default="segment:sourcePath,component:sourcePath")
    parser.add_argument("--label-attribute", default="semantic:class")
    parser.add_argument("--label-instance", default="class")
    parser.add_argument("--group2-attribute", default="semanticClass")
    parser.add_argument("--material-library-root", default="/World/Looks/MaterialLibrary")
    parser.add_argument("--measured-material-layer", type=Path, action="append", default=[], help="layer whose materials declare material:appliesToClass, repeatable")
    parser.add_argument("--source-material-root", default="/root/_materials")
    parser.add_argument("--exclude-source-paths", default="", help="comma-separated source paths deactivated at composition")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--min-bound-fraction", type=float, default=1.0)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    attrs = [part.strip() for part in args.source_path_attrs.split(",") if part.strip()]
    excluded = [part.strip() for part in args.exclude_source_paths.split(",") if part.strip()]
    if not args.overlay:
        raise RuntimeError("at least one --overlay is required")
    print(
        f"[COMPOSE start] scene={args.scene} source={args.source} overlays={len(args.overlay)} measured_layers={len(args.measured_material_layer)} "
        f"library_root={args.material_library_root} excluded={len(excluded)} min_bound_fraction={args.min_bound_fraction} out={args.out}",
        flush=True,
    )
    claims = read_claims(args.overlay, attrs, label_attribute=args.label_attribute)
    print(f"[COMPOSE step] claims={len(claims.claims)} groups={len(claims.groups)} classes={len({c.label for c in claims.claims})} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)

    authored = author(
        scene=args.scene, source=args.source, out=args.out, claims=claims, target_prim=args.target_prim, source_root=args.source_root,
        label_attribute=args.label_attribute, label_instance=args.label_instance, group2_attribute=args.group2_attribute,
        material_library_root=args.material_library_root, measured_layers=args.measured_material_layer,
        source_material_root=args.source_material_root, exclude_source_paths=excluded,
    )
    print(f"[COMPOSE step] authored={args.out} bindings={authored['bindings']} subsets_rebound={authored['subsets_rebound']} bytes={args.out.stat().st_size:,} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)

    verification = verify(
        scene=args.scene, overlay=args.out, claims=claims, authored=authored, target_prim=args.target_prim, source_root=args.source_root,
        label_attribute=args.label_attribute, label_instance=args.label_instance, group2_attribute=args.group2_attribute,
        material_library_root=args.material_library_root, min_bound_fraction=args.min_bound_fraction,
    )
    print(
        f"[COMPOSE step] verified meshes_active={verification['meshes_active']:,} rebuilt_active={verification['rebuilt_geoms_active']:,} "
        f"source_copies_active={verification['source_copies_active']} bound={verification['bound_by_kind']} diagnostics={verification['binding_diagnostics']} "
        f"labels_missing={verification['labels_missing']}",
        flush=True,
    )

    payload = {
        "schema": SCHEMA,
        "scene": str(args.scene),
        "source": str(args.source),
        "target_prim": args.target_prim,
        "source_root": args.source_root,
        "overlays": claims.overlays,
        "source_path_attrs": attrs,
        "label_attribute": args.label_attribute,
        "label_instance": args.label_instance,
        "group2_attribute": args.group2_attribute,
        "material_library_root": args.material_library_root,
        "measured_material_layers": [str(p) for p in args.measured_material_layer],
        "exclude_source_paths": excluded,
        **{k: v for k, v in authored.items() if k != "binding_rows"},
        "binding_rows": authored["binding_rows"],
        "out_sha256": _sha256(args.out),
        "verification": verification,
        "passed": verification["passed"],
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)

    status = "MEASURED" if verification["passed"] else "FAILED"
    print(
        f"[COMPOSE done] status={status} claims={len(claims.claims):,} bound_fraction={verification['bound_fraction']:.4f} "
        f"failures={len(verification['failures'])} out={args.out} report={args.report} elapsed_s={payload['elapsed_s']:,.1f}",
        flush=True,
    )
    for failure in verification["failures"]:
        print(f"[COMPOSE fail] {failure}", flush=True)
    return 0 if verification["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
