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


SPAN_SHAPE_FACTORS = {"hexagon": None, "circular": 1.0}


def select_segments(
    measured: list[Candidate],
    *,
    flat_to_flat_m: float,
    span_tolerance: float,
    max_thinness: float,
    expected: int,
    span_shape: str = "hexagon",
    claim_materials: list[str] | None = None,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Select the segment plates by geometric signature and return them with the evidence for the selection."""
    if span_shape not in SPAN_SHAPE_FACTORS:
        raise ValueError(f"span_shape must be one of {sorted(SPAN_SHAPE_FACTORS)}, got {span_shape!r}")
    if claim_materials:
        # a model whose components are identified by authoring-time materials claims the mirror by that identity,
        # the same evidence channel the subtree rules use, instead of a geometric needle search over anonymous plates
        wanted = set(claim_materials)
        segments = [c for c in measured if c.source_material.rsplit("/", 1)[-1] in wanted]
        evidence = {
            "selection_mode": "claim_materials",
            "claim_materials": sorted(wanted),
            "plates_matching_span": len(segments),
            "face_histogram": {str(c.faces): 1 for c in segments},
            "modal_faces": segments[0].faces if segments else 0,
            "selected": len(segments),
            "expected": expected,
        }
        return segments, evidence
    # a hexagonal plate's point-to-point span exceeds its flat-to-flat by 2/sqrt(3); a circular one's span is its diameter
    target_span = flat_to_flat_m * (HEX_POINT_TO_FLAT if span_shape == "hexagon" else SPAN_SHAPE_FACTORS[span_shape])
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


def facing(stage: Usd.Stage, path: str, direction: np.ndarray) -> tuple[float, float]:
    """Area-weighted mean of the world face normals' components along a direction, with the mesh's total area."""
    prim = stage.GetPrimAtPath(path)
    mesh = UsdGeom.Mesh(prim)
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    to_world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
    points = points @ to_world[:3, :3] + to_world[3, :3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    weighted = np.zeros(3)
    area = 0.0
    offset = 0
    for count in counts:
        face = points[indices[offset:offset + count]]
        offset += count
        # half the fan of cross products is the polygon's area vector, whose length is its area
        vector = 0.5 * np.cross(face[1:-1] - face[0], face[2:] - face[0]).sum(axis=0)
        weighted += vector
        area += float(np.linalg.norm(vector))
    return (float(np.dot(weighted, direction) / area) if area > 0 else 0.0), area


def centre_of_curvature(points: np.ndarray) -> tuple[np.ndarray, float]:
    """The centre and radius of the least-squares sphere through points on a curved surface."""
    points = np.asarray(points, dtype=np.float64)
    system = np.c_[2.0 * points, np.ones(len(points))]
    solution, _residuals, rank, _values = np.linalg.lstsq(system, (points ** 2).sum(axis=1), rcond=None)
    if rank < 4:
        raise ValueError(f"the {len(points)} segment centroids do not span a curved surface (rank {rank}); a flat array has no centre of curvature to face")
    centre = solution[:3]
    return centre, float(np.sqrt(solution[3] + centre @ centre))


def resolve_optical_faces(stage: Usd.Stage, segments: list[Candidate], measured: list[Candidate], *, stack_radius_m: float, span_tolerance: float) -> tuple[list[Candidate], dict[str, Any]]:
    """Replace each selected plate with the member of its coincident stack whose faces look toward the mirror's centre of curvature.

    A segment modelled as an optical face over a substrate shell carries two plates of one footprint; the geometric
    signature can pick either. The optical face is the one a camera in front of the mirror sees, which is the one
    whose faces point toward the centre of curvature the segment centroids share.
    """
    centre, radius = centre_of_curvature(np.array([c.centroid for c in segments]))
    chosen_paths: set[str] = set()
    resolved, pairs = [], []
    for selected in segments:
        toward = centre - np.asarray(selected.centroid)
        toward = toward / np.linalg.norm(toward)
        stack = [selected]
        for other in measured:
            if other.path == selected.path or other.source_material != selected.source_material:
                continue
            if abs(other.point_to_point_m - selected.point_to_point_m) > span_tolerance * selected.point_to_point_m:
                continue
            offset = np.asarray(other.centroid) - np.asarray(selected.centroid)
            if np.linalg.norm(offset - np.dot(offset, toward) * toward) <= stack_radius_m:
                stack.append(other)
        scored = [(facing(stage, member.path, toward)[0], member) for member in stack]
        best_score, best = max(scored, key=lambda item: item[0])
        if best.path in chosen_paths:
            raise ValueError(f"{best.path} is the optical face of two selected segments; the stack radius {stack_radius_m} m spans neighbouring segments")
        chosen_paths.add(best.path)
        resolved.append(best)
        pairs.append({"selected": selected.path, "chosen": best.path, "replaced": best.path != selected.path, "stack": len(stack), "facing": {member.path: round(score, 4) for score, member in scored}})
    evidence = {
        "centre_of_curvature_m": [round(float(v), 4) for v in centre], "radius_of_curvature_m": round(radius, 4), "stack_radius_m": stack_radius_m,
        "replaced": sum(1 for p in pairs if p["replaced"]), "pairs": pairs,
    }
    return resolved, evidence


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
    parser.add_argument("--span-shape", default="hexagon", choices=sorted(SPAN_SHAPE_FACTORS), help="the segment's plan shape, deciding how the span target derives from the published dimension")
    parser.add_argument("--claim-materials", default="", help="comma-separated bound-material leaf names that identify the segments directly, replacing the geometric span search")
    parser.add_argument("--expected", type=int, required=True, help="how many segments the hierarchy floor requires")
    parser.add_argument("--label-attribute", default=semantics.LABEL_ATTRIBUTE)
    parser.add_argument("--label-instance", default=semantics.LABEL_INSTANCE, help="UsdSemantics LabelsAPI instance name")
    parser.add_argument("--group2-attribute", default=semantics.GROUP2_ATTRIBUTE, help="token attribute the Group 2 generator bridge reads")
    parser.add_argument("--semantic-class", default="primary_mirror_segment")
    parser.add_argument("--exclude-source-paths", default="", help="comma-separated source paths whose subtrees are never candidates")
    parser.add_argument("--resolve-optical-face", action="store_true", help="replace each selected plate with the member of its coincident stack whose faces look toward the mirror's centre of curvature")
    parser.add_argument("--stack-radius-fraction", type=float, default=0.25, help="lateral distance, as a fraction of the flat-to-flat dimension, within which plates of one material count as one segment's stack")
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
        span_shape=args.span_shape,
        claim_materials=[n for n in args.claim_materials.split(",") if n],
    )
    print(
        f"[SEGMENTS step] plates_matching_span={evidence['plates_matching_span']} modal_faces={evidence['modal_faces']} "
        f"selected={evidence['selected']} expected={args.expected}",
        flush=True,
    )
    if args.resolve_optical_face and segments:
        segments, resolution = resolve_optical_faces(stage, segments, measured, stack_radius_m=args.stack_radius_fraction * args.flat_to_flat_m, span_tolerance=args.span_tolerance)
        evidence["optical_face_resolution"] = resolution
        print(
            f"[SEGMENTS step] optical_face_resolution replaced={resolution['replaced']}/{len(segments)} radius_of_curvature_m={resolution['radius_of_curvature_m']} "
            f"centre_m={resolution['centre_of_curvature_m']} stack_radius_m={resolution['stack_radius_m']:.3f}",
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
