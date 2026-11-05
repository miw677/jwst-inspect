#!/usr/bin/env python
"""Extract the primary mirror segments as individually named, individually posable prims.

The delivered export carries Blender-mangled names with no segment identity, so selection is geometric rather
than by name: a segment is a thin planar plate whose point-to-point span matches the published flat-to-flat
dimension for a hexagon, and the modal face count among those plates separates the real segments from other
plate-shaped parts. Every threshold is a parameter, so the same rule finds the segments of a different telescope.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade

from programs import semantics

# A regular hexagon's point-to-point distance is 2/sqrt(3) times its flat-to-flat distance.
HEX_POINT_TO_FLAT = 2.0 / math.sqrt(3.0)


@dataclass
class Candidate:
    """One mesh that matches the plate signature, with the measurements that qualified it."""

    path: str
    name: str
    centroid: tuple[float, float, float]
    span: tuple[float, float, float]
    point_to_point_m: float
    thinness: float
    faces: int
    source_material: str = ""


def is_excluded(path: str, excluded: list[str]) -> bool:
    """True when the path is one of the excluded source paths or sits below one."""
    return any(Sdf.Path(path).HasPrefix(Sdf.Path(root)) for root in excluded)


def measure(stage: Usd.Stage, *, exclude_source_paths: list[str] | None = None) -> tuple[list[Candidate], int]:
    """Measure every mesh's world bound, centroid, face count and source material, skipping excluded subtrees; return the rows and the excluded count."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    excluded = list(exclude_source_paths or [])
    measured: list[Candidate] = []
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
        span = high - low
        centroid = (high + low) / 2
        ordered = np.sort(span)
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
        measured.append(
            Candidate(
                path=str(prim.GetPath()),
                name=prim.GetName(),
                centroid=tuple(float(v) for v in centroid),
                span=tuple(float(v) for v in span),
                point_to_point_m=float(ordered[-1]),
                thinness=float(ordered[0] / ordered[-1]) if ordered[-1] > 0 else 1.0,
                faces=len(counts),
                source_material="" if material.isEmpty else str(material),
            )
        )
    return measured, skipped


def select_segments(
    measured: list[Candidate],
    *,
    flat_to_flat_m: float,
    span_tolerance: float,
    max_thinness: float,
    expected: int,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Select the segment plates by geometric signature and return them with the evidence for the selection."""
    target_span = flat_to_flat_m * HEX_POINT_TO_FLAT
    low = target_span * (1 - span_tolerance)
    high = target_span * (1 + span_tolerance)

    plates = [c for c in measured if low <= c.point_to_point_m <= high and c.thinness <= max_thinness]
    face_histogram = Counter(c.faces for c in plates)
    # The modal face count among plates is the segment topology; other plate-shaped parts differ in topology.
    modal_faces = face_histogram.most_common(1)[0][0] if face_histogram else 0
    segments = [c for c in plates if c.faces == modal_faces]

    evidence = {
        "target_point_to_point_m": target_span,
        "accepted_span_m": [low, high],
        "max_thinness": max_thinness,
        "plates_matching_span": len(plates),
        "face_histogram": dict(face_histogram.most_common()),
        "modal_faces": modal_faces,
        "selected": len(segments),
        "expected": expected,
    }
    return segments, evidence


def ring_order(segments: list[Candidate]) -> list[Candidate]:
    """Order segments by ring then by angle, so names are stable across runs and readable on a diagram."""
    radii = np.array([math.hypot(c.centroid[0], c.centroid[1]) for c in segments])
    # Two rings by the median radius, which is a property of the layout rather than a chosen boundary.
    boundary = float(np.median(radii))
    ordered: list[Candidate] = []
    for ring in (0, 1):
        members = [c for c, r in zip(segments, radii, strict=True) if (r <= boundary) == (ring == 0)]
        members.sort(key=lambda c: math.atan2(c.centroid[1], c.centroid[0]))
        ordered.extend(members)
    return ordered


def author(
    destination: Path,
    segments: list[Candidate],
    *,
    source: Path,
    label_attribute: str,
    semantic_class: str,
    label_instance: str = semantics.LABEL_INSTANCE,
    group2_attribute: str = semantics.GROUP2_ATTRIBUTE,
) -> dict[str, Any]:
    """Write an overlay naming each segment prim and carrying its label three ways and its source path."""
    labels = {"label_attribute": label_attribute, "label_instance": label_instance, "group2_attribute": group2_attribute}
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Usd.Stage.CreateNew(str(destination))
    source_stage = Usd.Stage.Open(str(source))
    UsdGeom.SetStageUpAxis(out, UsdGeom.GetStageUpAxis(source_stage))
    UsdGeom.SetStageMetersPerUnit(out, UsdGeom.GetStageMetersPerUnit(source_stage))

    world = UsdGeom.Xform.Define(out, "/World")
    out.SetDefaultPrim(world.GetPrim())
    group = UsdGeom.Xform.Define(out, "/World/PrimaryMirror")
    semantics.author_labels(group.GetPrim(), semantic_class, **labels)

    rows = []
    for index, candidate in enumerate(ring_order(segments)):
        path = f"/World/PrimaryMirror/Segment_{index:02d}"
        prim = UsdGeom.Xform.Define(out, path)
        # The geometry hangs under the transform rather than on it: a reference onto a prim already declared as
        # an Xform keeps that type, which leaves the mesh composed but not renderable and not bounded.
        geometry = out.DefinePrim(f"{path}/Geom")
        geometry.GetReferences().AddReference(str(source), Sdf.Path(candidate.path))
        semantics.author_labels(geometry, semantic_class, **labels)
        # The wrapper carries where the source sat, so a segment lands in its own place and stays posable there.
        source_prim = source_stage.GetPrimAtPath(candidate.path)
        parent_to_world = UsdGeom.Xformable(source_prim).ComputeParentToWorldTransform(Usd.TimeCode.Default())
        prim.ClearXformOpOrder()
        prim.AddTransformOp().Set(parent_to_world)
        semantics.author_labels(prim.GetPrim(), semantic_class, **labels)
        prim.GetPrim().CreateAttribute("segment:sourcePath", Sdf.ValueTypeNames.String).Set(candidate.path)
        prim.GetPrim().CreateAttribute("segment:pointToPointMeters", Sdf.ValueTypeNames.Float).Set(candidate.point_to_point_m)
        # The source copy is retired at its composed path by scene_compose; this layer only knows the source file, so an over here would dangle.
        rows.append({
            "prim": path, "source_path": candidate.path, "source_name": candidate.name, "source_material": candidate.source_material,
            "centroid": list(candidate.centroid), "point_to_point_m": candidate.point_to_point_m, "faces": candidate.faces,
        })
    out.GetRootLayer().Save()
    return {"overlay": str(destination), "segments": rows, "labels_api": True, **labels}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the segment overlay layer to write")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--flat-to-flat-m", type=float, required=True, help="published segment flat-to-flat dimension")
    parser.add_argument("--span-tolerance", type=float, default=0.05, help="fractional tolerance on the derived point-to-point span")
    parser.add_argument("--max-thinness", type=float, default=0.35, help="thinnest axis over longest axis, above which a part is not a plate")
    parser.add_argument("--expected", type=int, required=True, help="how many segments the hierarchy floor requires")
    parser.add_argument("--label-attribute", default=semantics.LABEL_ATTRIBUTE)
    parser.add_argument("--label-instance", default=semantics.LABEL_INSTANCE, help="UsdSemantics LabelsAPI instance name")
    parser.add_argument("--group2-attribute", default=semantics.GROUP2_ATTRIBUTE, help="token attribute the Group 2 generator bridge reads")
    parser.add_argument("--semantic-class", default="primary_mirror_segment")
    parser.add_argument("--exclude-source-paths", default="", help="comma-separated source paths whose subtrees are never candidates")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    excluded = [part.strip() for part in args.exclude_source_paths.split(",") if part.strip()]
    print(f"[SEGMENTS start] stage={args.stage} flat_to_flat_m={args.flat_to_flat_m} tolerance={args.span_tolerance} expected={args.expected} excluded_paths={len(excluded)}", flush=True)

    stage = Usd.Stage.Open(str(args.stage))
    if stage is None:
        raise RuntimeError(f"stage did not open: {args.stage}")
    measured, excluded_meshes = measure(stage, exclude_source_paths=excluded)
    print(f"[SEGMENTS step] meshes_measured={len(measured):,} excluded_meshes={excluded_meshes} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)

    segments, evidence = select_segments(
        measured,
        flat_to_flat_m=args.flat_to_flat_m,
        span_tolerance=args.span_tolerance,
        max_thinness=args.max_thinness,
        expected=args.expected,
    )
    print(
        f"[SEGMENTS step] plates_matching_span={evidence['plates_matching_span']} modal_faces={evidence['modal_faces']} "
        f"selected={evidence['selected']} expected={args.expected}",
        flush=True,
    )

    authored = author(
        args.out, segments, source=args.stage, label_attribute=args.label_attribute, semantic_class=args.semantic_class,
        label_instance=args.label_instance, group2_attribute=args.group2_attribute,
    )
    payload = {
        "stage": str(args.stage), "meshes_measured": len(measured), "excluded_meshes": excluded_meshes, "exclude_source_paths": excluded,
        **evidence, **authored, "elapsed_s": round(time.perf_counter() - started, 3),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)

    at_bar = evidence["selected"] == args.expected
    print(
        f"[SEGMENTS done] status={'MEASURED' if at_bar else 'FAILED'} selected={evidence['selected']}/{args.expected} "
        f"overlay={args.out} report={args.report} elapsed_s={payload['elapsed_s']:,.1f}",
        flush=True,
    )
    return 0 if at_bar else 1


if __name__ == "__main__":
    sys.exit(main())
