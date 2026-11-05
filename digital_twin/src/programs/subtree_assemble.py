#!/usr/bin/env python
"""Assemble the remaining component subtrees as named, labelled prims from a declared selection specification.

The export gives no subtree identity, so each component is selected by two evidence channels: membership in a
recovered Maya shading group, which is authoring-time component identity, and measurable geometric properties
in the observatory frame. The specification is data, so adding a component or retargeting the pipeline to
another spacecraft is an edit to a YAML file rather than to this program. A rule that names shading groups
requires the recovered network JSON; running without it is an error rather than a silent geometric fallback.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pxr import Sdf, Usd, UsdGeom, UsdShade

from programs import semantics


@dataclass
class Measured:
    """One mesh with the frame-relative measurements a selector can test."""

    path: str
    name: str
    centre: np.ndarray
    span: np.ndarray
    radius_xy: float
    height_z: float
    longest: float
    thinness: float
    faces: int
    source_material: str = ""


def is_excluded(path: str, excluded: list[str]) -> bool:
    """True when the path is one of the excluded source paths or sits below one."""
    return any(Sdf.Path(path).HasPrefix(Sdf.Path(root)) for root in excluded)


def measure_all(stage: Usd.Stage, *, exclude_source_paths: list[str] | None = None) -> tuple[list[Measured], int]:
    """Measure every mesh once, skipping excluded subtrees, so a specification with many rules costs one traversal; return rows and the excluded count."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    excluded = list(exclude_source_paths or [])
    rows: list[Measured] = []
    skipped = 0
    for prim in stage.Traverse():
        mesh = UsdGeom.Mesh(prim)
        if not mesh:
            continue
        if is_excluded(str(prim.GetPath()), excluded):
            skipped += 1
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        low = np.array(box.GetMin(), dtype=float)
        high = np.array(box.GetMax(), dtype=float)
        centre = (high + low) / 2
        span = high - low
        ordered = np.sort(span)
        material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
        rows.append(
            Measured(
                path=str(prim.GetPath()),
                name=prim.GetName(),
                centre=centre,
                span=span,
                radius_xy=float(math.hypot(centre[0], centre[1])),
                height_z=float(centre[2]),
                longest=float(ordered[-1]),
                thinness=float(ordered[0] / ordered[-1]) if ordered[-1] > 0 else 1.0,
                faces=len(mesh.GetFaceVertexCountsAttr().Get() or []),
                source_material="" if material.isEmpty else str(material),
            )
        )
    return rows, skipped


def load_group_lookup(shading_network: Path) -> dict[str, str]:
    """Map each stage material leaf name to its recovered Maya shading group."""
    payload = json.loads(shading_network.read_text(encoding="utf-8"))
    lookup = {record["usd_material_name"]: record["shading_group"] for record in payload["records"]}
    if not lookup:
        raise RuntimeError(f"shading network carries no records: {shading_network}")
    return lookup


def matches(candidate: Measured, rule: dict[str, Any], group_of: dict[str, str] | None = None) -> bool:
    """Test one mesh against one component rule; an absent bound is not a constraint."""
    pattern = rule.get("name_pattern")
    if pattern is not None and not re.search(str(pattern), candidate.name):
        return False
    if rule.get("network_unbound"):
        if group_of is None:
            raise RuntimeError("rule declares network_unbound but no shading network was provided")
        if candidate.source_material.rsplit("/", 1)[-1] in group_of:
            return False
    groups = rule.get("shading_groups")
    if groups is not None:
        if group_of is None:
            raise RuntimeError("rule declares shading_groups but no shading network was provided")
        leaf = candidate.source_material.rsplit("/", 1)[-1]
        if group_of.get(leaf) not in set(groups):
            return False
    tests = (
        ("min_radius_xy_m", candidate.radius_xy, "ge"),
        ("max_radius_xy_m", candidate.radius_xy, "le"),
        ("min_height_z_m", candidate.height_z, "ge"),
        ("max_height_z_m", candidate.height_z, "le"),
        ("min_longest_m", candidate.longest, "ge"),
        ("max_longest_m", candidate.longest, "le"),
        ("max_thinness", candidate.thinness, "le"),
        ("min_faces", float(candidate.faces), "ge"),
        ("max_faces", float(candidate.faces), "le"),
    )
    for key, value, direction in tests:
        bound = rule.get(key)
        if bound is None:
            continue
        if direction == "ge" and value < float(bound):
            return False
        if direction == "le" and value > float(bound):
            return False
    return True


def assemble(
    source: Path,
    destination: Path,
    specification: dict[str, Any],
    *,
    label_attribute: str,
    up_axis: str,
    meters_per_unit: float,
    taken: set[str] | None = None,
    exclude_source_paths: list[str] | None = None,
    label_instance: str = semantics.LABEL_INSTANCE,
    group2_attribute: str = semantics.GROUP2_ATTRIBUTE,
    group_of: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Write an overlay grouping each specified component's meshes under a named prim labelled three ways."""
    stage = Usd.Stage.Open(str(source))
    if stage is None:
        raise RuntimeError(f"source stage did not open: {source}")
    excluded = list(exclude_source_paths or [])
    measured, excluded_meshes = measure_all(stage, exclude_source_paths=excluded)
    labels = {"label_attribute": label_attribute, "label_instance": label_instance, "group2_attribute": group2_attribute}

    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Usd.Stage.CreateNew(str(destination))
    UsdGeom.SetStageUpAxis(out, up_axis)
    UsdGeom.SetStageMetersPerUnit(out, meters_per_unit)
    world = UsdGeom.Xform.Define(out, "/World")
    out.SetDefaultPrim(world.GetPrim())

    claimed: set[str] = set(taken or set())
    results = []
    for component, rule in specification.items():
        # Each mesh belongs to at most one component, so an earlier rule's claim removes it from later rules.
        selected = [c for c in measured if c.path not in claimed and matches(c, rule, group_of)]
        limit = int(rule.get("limit", 0))
        if limit > 0:
            selected = sorted(selected, key=lambda c: -c.longest)[:limit]

        group_path = rule["prim"]
        group = UsdGeom.Xform.Define(out, group_path)
        semantics.author_labels(group.GetPrim(), rule["semantic_class"], **labels)
        group.GetPrim().CreateAttribute("component:selectionRule", Sdf.ValueTypeNames.String).Set(json.dumps({k: v for k, v in rule.items() if k not in ("prim", "semantic_class")}))

        members = []
        for index, candidate in enumerate(sorted(selected, key=lambda c: c.path)):
            child_name = f"{rule.get('member_prefix', 'Part')}_{index:03d}"
            child = UsdGeom.Xform.Define(out, f"{group_path}/{child_name}")
            # Geometry under the transform rather than on it: referencing onto a prim already declared as an
            # Xform keeps that type, which leaves the mesh composed but neither renderable nor bounded.
            geometry = out.DefinePrim(f"{group_path}/{child_name}/Geom")
            geometry.GetReferences().AddReference(str(source), Sdf.Path(candidate.path))
            semantics.author_labels(geometry, rule["semantic_class"], **labels)
            source_prim = stage.GetPrimAtPath(candidate.path)
            child.ClearXformOpOrder()
            child.AddTransformOp().Set(UsdGeom.Xformable(source_prim).ComputeParentToWorldTransform(Usd.TimeCode.Default()))
            semantics.author_labels(child.GetPrim(), rule["semantic_class"], **labels)
            child.GetPrim().CreateAttribute("component:sourcePath", Sdf.ValueTypeNames.String).Set(candidate.path)
            # The source copy is retired at its composed path by scene_compose; this layer only knows the source file.
            claimed.add(candidate.path)
            leaf = candidate.source_material.rsplit("/", 1)[-1]
            members.append({
                "prim": f"{group_path}/{child_name}", "source_path": candidate.path, "source_material": candidate.source_material,
                "shading_group": (group_of or {}).get(leaf, ""),
                "longest_m": candidate.longest, "faces": candidate.faces, "radius_xy_m": candidate.radius_xy,
            })

        entry = {
            "component": component,
            "prim": group_path,
            "semantic_class": rule["semantic_class"],
            "required": int(rule.get("required", 0)),
            "selected": len(members),
            "fraction": round(len(members) / len(measured), 4) if measured else 0.0,
            "members": members,
        }
        if "max_fraction" in rule:
            entry["max_fraction"] = float(rule["max_fraction"])
        results.append(entry)

    out.GetRootLayer().Save()
    return {
        "source": str(source), "overlay": str(destination), "meshes_measured": len(measured), "excluded_meshes": excluded_meshes,
        "exclude_source_paths": excluded, "components": results, "claimed": len(claimed), "labels_api": True,
        "shading_groups_known": len(group_of or {}), **labels,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True, help="YAML component selection specification")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--exclude-paths", type=Path, default=None, help="optional JSON list of source paths already claimed by another overlay")
    parser.add_argument("--label-attribute", default=semantics.LABEL_ATTRIBUTE)
    parser.add_argument("--label-instance", default=semantics.LABEL_INSTANCE, help="UsdSemantics LabelsAPI instance name")
    parser.add_argument("--group2-attribute", default=semantics.GROUP2_ATTRIBUTE, help="token attribute the Group 2 generator bridge reads")
    parser.add_argument("--exclude-source-paths", default=None, help="comma-separated source paths never claimed; defaults to the spec's exclude_source_paths entries")
    parser.add_argument("--shading-network", type=Path, default=None, help="recovered shading network JSON mapping stage materials to Maya shading groups; required when any rule declares shading_groups")
    parser.add_argument("--up-axis", default="Z")
    parser.add_argument("--meters-per-unit", type=float, default=1.0)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    spec_payload = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    specification = spec_payload["components"]
    if args.exclude_source_paths is None:
        excluded = [str(entry["path"]) for entry in spec_payload.get("exclude_source_paths", [])]
    else:
        excluded = [part.strip() for part in args.exclude_source_paths.split(",") if part.strip()]
    taken = set(json.loads(args.exclude_paths.read_text(encoding="utf-8"))) if args.exclude_paths and args.exclude_paths.exists() else set()

    group_of: dict[str, str] | None = None
    declared_groups = {name for rule in specification.values() for name in rule.get("shading_groups", [])}
    if args.shading_network is not None:
        group_of = load_group_lookup(args.shading_network)
        unknown = sorted(declared_groups - set(group_of.values()))
        if unknown:
            raise RuntimeError(f"spec names shading groups absent from {args.shading_network}: {','.join(unknown)}")
    elif declared_groups:
        raise RuntimeError(f"spec declares {len(declared_groups)} shading groups but --shading-network was not given")
    print(
        f"[SUBTREES start] stage={args.stage} components={len(specification)} already_claimed={len(taken)} "
        f"excluded_paths={len(excluded)} shading_groups={len(declared_groups)} network={args.shading_network or 'none'}",
        flush=True,
    )

    result = assemble(
        args.stage,
        args.out,
        specification,
        label_attribute=args.label_attribute,
        up_axis=args.up_axis,
        meters_per_unit=args.meters_per_unit,
        taken=taken,
        exclude_source_paths=excluded,
        label_instance=args.label_instance,
        group2_attribute=args.group2_attribute,
        group_of=group_of,
    )
    result["elapsed_s"] = round(time.perf_counter() - started, 3)

    shortfalls = []
    for component in result["components"]:
        at_bar = component["selected"] >= component["required"]
        ceiling = component.get("max_fraction")
        if ceiling is not None and component["fraction"] > ceiling:
            at_bar = False
        if not at_bar:
            shortfalls.append(component["component"])
        print(
            f"[SUBTREES step] component={component['component']} prim={component['prim']} "
            f"selected={component['selected']} required={component['required']} fraction={component['fraction']:.4f}"
            f"{f' ceiling={ceiling:.4f}' if ceiling is not None else ''} at_bar={at_bar}",
            flush=True,
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)

    print(
        f"[SUBTREES done] status={'MEASURED' if not shortfalls else 'FAILED'} components={len(result['components'])} "
        f"meshes_claimed={result['claimed']:,} excluded_meshes={result['excluded_meshes']} shortfalls={','.join(shortfalls) or 'none'} overlay={args.out} elapsed_s={result['elapsed_s']:,.1f}",
        flush=True,
    )
    return 0 if not shortfalls else 1


if __name__ == "__main__":
    sys.exit(main())
