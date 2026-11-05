#!/usr/bin/env python
"""Generate level-of-detail candidates as overlays over the composed scene: quadric-edge-collapse decimation that keeps prim identity, UV seams, primvars and materials.

A candidate is an overlay of `over` prims at the composed mesh paths carrying decimated topology, plus a root layer that
sublayers the overlay above the composed scene, so the candidate renders with the real transforms, materials and
lighting and differs from the reference in geometry alone. Decimation is pymeshlab quadric edge collapse: the
wedge-texcoord variant when a mesh carries a faceVarying texture coordinate primvar, so UV seams survive, and the plain
variant otherwise. The non-negotiable structures stay untouched at every level and every required prefix must protect
at least one mesh, counted independently, or the program fails. Runs on the host without a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymeshlab
from pxr import Sdf, Usd, UsdGeom, Vt
from scipy.spatial import cKDTree

SCHEMA = "lod_overlay_v2"
DEFAULT_PROTECT = "/World/PrimaryMirror,/World/Sunshield,/World/SecondarySupport"
# a valid 1x1 png registered as the mesh texture, because the wedge-texcoord decimation filter refuses a mesh whose faces carry no texture id
DUMMY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000a49444154789c63000100000500010d0a2db4000000"
    "0049454e44ae426082"
)


@dataclass
class Decimation:
    """What quadric edge collapse did to one mesh: the new topology and the geometric maps a primvar needs to follow it."""

    points: np.ndarray
    counts: np.ndarray
    indices: np.ndarray
    st: np.ndarray | None
    vertex_normals: np.ndarray
    nearest_vertex: np.ndarray
    nearest_face: np.ndarray


@dataclass
class MeshRecord:
    """One active mesh in the composed scene and what the candidate did to it."""

    path: str
    protected: bool
    protected_prefix: str
    points_before: int
    faces_before: int
    points_after: int
    faces_after: int
    tris_before: int
    tris_after: int
    digest: str
    decimated: bool = False
    primvars_remapped: int = 0
    primvars_resampled: int = 0
    failures: list[str] = field(default_factory=list)


def triangulate(counts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fan-triangulate a polygon soup, returning the triangle array and the source face of every triangle."""
    if len(counts) and counts.min() < 3:
        raise ValueError(f"a face with fewer than 3 vertices cannot be triangulated, minimum count {counts.min()}")
    if len(counts) == 0 or (counts == 3).all():
        return indices.reshape(-1, 3).astype(np.int64), np.arange(len(counts), dtype=np.int64)
    triangles: list[list[int]] = []
    tri_face: list[int] = []
    cursor = 0
    for face_number, count in enumerate(counts):
        face = indices[cursor : cursor + count]
        for corner in range(1, count - 1):
            triangles.append([int(face[0]), int(face[corner]), int(face[corner + 1])])
            tri_face.append(face_number)
        cursor += count
    return np.array(triangles, dtype=np.int64), np.array(tri_face, dtype=np.int64)


def quadric_decimate(
    points: np.ndarray, counts: np.ndarray, indices: np.ndarray, ratio: float, *, st: np.ndarray | None = None, min_faces: int
) -> Decimation | None:
    """Collapse edges toward ratio times the triangle count, preserving UV seams when a wedge st is given; None when the mesh is already at or below the floor."""
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"target face ratio must be inside (0, 1), got {ratio}")
    triangles, tri_face = triangulate(counts, indices)
    target = max(min_faces, int(round(ratio * len(triangles))))
    if len(triangles) <= target:
        return None

    mesh_set = pymeshlab.MeshSet()
    if st is not None:
        # wedge texcoords only survive the texture-aware filter, which requires per-face texture ids that only the OBJ importer assigns
        with tempfile.TemporaryDirectory(prefix="lod_decimate_") as scratch_name:
            scratch = Path(scratch_name)
            (scratch / "dummy.png").write_bytes(DUMMY_PNG)
            (scratch / "mesh.mtl").write_text("newmtl m0\nmap_Kd dummy.png\n", encoding="utf-8")
            corner = 0
            wedge_rows: list[str] = []
            face_rows: list[str] = []
            offsets = np.concatenate([[0], np.cumsum(counts)])
            for face_number, count in enumerate(counts):
                base = offsets[face_number]
                for local in range(1, count - 1):
                    trio = (base, base + local, base + local + 1)
                    for slot in trio:
                        wedge_rows.append(f"vt {st[slot, 0]:.9g} {st[slot, 1]:.9g}")
                    face_rows.append(f"f {indices[trio[0]] + 1}/{corner + 1} {indices[trio[1]] + 1}/{corner + 2} {indices[trio[2]] + 1}/{corner + 3}")
                    corner += 3
            vertex_rows = [f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}" for p in points]
            (scratch / "mesh.obj").write_text("\n".join(["mtllib mesh.mtl", "usemtl m0", *vertex_rows, *wedge_rows, *face_rows]) + "\n", encoding="utf-8")
            mesh_set.load_new_mesh(str(scratch / "mesh.obj"))
            mesh_set.apply_filter(
                "meshing_decimation_quadric_edge_collapse_with_texture",
                targetfacenum=target, preserveboundary=True, preservenormal=True, planarquadric=True,
            )
    else:
        mesh_set.add_mesh(pymeshlab.Mesh(vertex_matrix=points, face_matrix=triangles.astype(np.int32)))
        mesh_set.apply_filter(
            "meshing_decimation_quadric_edge_collapse",
            targetfacenum=target, preserveboundary=True, preservenormal=True, planarquadric=True, autoclean=True,
        )
    out = mesh_set.current_mesh()
    if out.face_number() == 0 or out.vertex_number() == 0:
        raise RuntimeError(f"quadric collapse to {target} faces emptied the mesh ({out.vertex_number()} vertices, {out.face_number()} faces)")
    new_points = np.asarray(out.vertex_matrix(), dtype=np.float64)
    new_triangles = np.asarray(out.face_matrix(), dtype=np.int64)
    new_st = np.asarray(out.wedge_tex_coord_matrix(), dtype=np.float64) if st is not None else None
    normals = np.asarray(out.vertex_normal_matrix(), dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)

    nearest_vertex = cKDTree(points).query(new_points)[1].astype(np.int64)
    source_centroids = points[triangles].mean(axis=1)
    new_centroids = new_points[new_triangles].mean(axis=1)
    nearest_face = tri_face[cKDTree(source_centroids).query(new_centroids)[1]].astype(np.int64)
    return Decimation(
        points=new_points,
        counts=np.full(len(new_triangles), 3, dtype=np.int32),
        indices=new_triangles.reshape(-1).astype(np.int32),
        st=new_st,
        vertex_normals=normals,
        nearest_vertex=nearest_vertex,
        nearest_face=nearest_face,
    )


def remap_values(values: Any, selector: np.ndarray, element_size: int = 1) -> Any:
    """Select elements of a Vt array by index, honouring a primvar element size, and return the same Vt type."""
    array_type = type(values)
    if hasattr(array_type, "FromNumpy"):
        array = np.asarray(values)
        if element_size > 1:
            array = array.reshape(-1, element_size, *array.shape[1:])
        picked = array[selector]
        if element_size > 1:
            picked = picked.reshape(-1, *picked.shape[2:])
        return array_type.FromNumpy(np.ascontiguousarray(picked))
    items = list(values)
    if element_size > 1:
        grouped = [items[i * element_size : (i + 1) * element_size] for i in range(len(items) // element_size)]
        return array_type([v for i in selector for v in grouped[int(i)]])
    return array_type([items[int(i)] for i in selector])


def expected_length(interpolation: str, points_before: int, faces_before: int, face_vertices_before: int) -> int:
    """Return how many elements a value array with this interpolation must carry on the source topology."""
    if interpolation == UsdGeom.Tokens.uniform:
        return faces_before
    if interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        return points_before
    if interpolation == UsdGeom.Tokens.faceVarying:
        return face_vertices_before
    raise ValueError(f"unknown interpolation {interpolation!r}")


def first_corner_of_vertex(indices: np.ndarray, n_points: int) -> np.ndarray:
    """Return, for every source vertex, the first face-vertex slot that references it, or -1 for an unreferenced vertex."""
    corners = np.full(n_points, -1, dtype=np.int64)
    seen, first = np.unique(indices, return_index=True)
    corners[seen] = first
    return corners


def points_digest(points: Any) -> str:
    """Return a digest of a point array as stored, so an untouched mesh re-reads to the same digest."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(points)).tobytes()).hexdigest()[:16]


def protected_prefix_for(path: Sdf.Path, protect: list[str]) -> str:
    """Return the protected prefix a composed path sits under, or an empty string."""
    return next((prefix for prefix in protect if path.HasPrefix(Sdf.Path(prefix))), "")


def decimate_mesh(mesh: UsdGeom.Mesh, ratio: float, record: MeshRecord, *, st_name: str, min_faces: int) -> None:
    """Author the decimated topology, extent, primvars and recomputed normals of one mesh into the stage's current edit target."""
    prim = mesh.GetPrim()
    points_value = mesh.GetPointsAttr().Get()
    counts_value = mesh.GetFaceVertexCountsAttr().Get()
    indices_value = mesh.GetFaceVertexIndicesAttr().Get()
    points = np.asarray(points_value if points_value is not None else [], dtype=np.float64).reshape(-1, 3)
    counts = np.asarray(counts_value if counts_value is not None else [], dtype=np.int64)
    indices = np.asarray(indices_value if indices_value is not None else [], dtype=np.int64)
    face_vertices_before = int(counts.sum()) if len(counts) else 0

    api = UsdGeom.PrimvarsAPI(prim)
    st_primvar = api.GetPrimvar(st_name)
    st = None
    if st_primvar and st_primvar.HasValue() and st_primvar.GetInterpolation() == UsdGeom.Tokens.faceVarying:
        st_values = st_primvar.ComputeFlattened() if st_primvar.IsIndexed() else st_primvar.Get()
        st = np.asarray(st_values, dtype=np.float64).reshape(-1, 2) if st_values is not None else None
        if st is not None and len(st) != face_vertices_before:
            record.failures.append(f"primvars:{st_name}: {len(st)} values for faceVarying interpolation, topology needs {face_vertices_before} on {prim.GetPath()}")
            return

    try:
        decimation = quadric_decimate(points, counts, indices, ratio, st=st, min_faces=min_faces)
    except (ValueError, RuntimeError, pymeshlab.PyMeshLabException) as error:
        record.failures.append(f"decimation: {error} on {prim.GetPath()}")
        return
    if decimation is None:
        return

    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(decimation.points.astype(np.float32))))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(decimation.counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(decimation.indices))
    extent = UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get())
    if extent is None:
        raise RuntimeError(f"extent could not be computed for {prim.GetPath()}")
    mesh.GetExtentAttr().Set(extent)
    record.points_after = len(decimation.points)
    record.faces_after = len(decimation.counts)
    record.tris_after = len(decimation.counts)
    record.decimated = True

    corner_of_vertex = first_corner_of_vertex(indices, len(points))
    facevarying_selector = corner_of_vertex[decimation.nearest_vertex[decimation.indices]]
    for primvar in api.GetPrimvarsWithValues():
        interpolation = primvar.GetInterpolation()
        if interpolation == UsdGeom.Tokens.constant:
            continue
        if primvar.GetName() == f"primvars:{st_name}" and decimation.st is not None:
            if primvar.IsIndexed():
                primvar.BlockIndices()
            primvar.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(decimation.st.astype(np.float32))))
            primvar.SetInterpolation(UsdGeom.Tokens.faceVarying)
            record.primvars_remapped += 1
            continue
        element_size = max(int(primvar.GetElementSize()), 1)
        values = primvar.ComputeFlattened() if primvar.IsIndexed() else primvar.Get()
        if values is None:
            record.failures.append(f"{primvar.GetName()}: no value on {prim.GetPath()}")
            continue
        needed = expected_length(interpolation, len(points), len(counts), face_vertices_before) * element_size
        if len(values) != needed:
            record.failures.append(f"{primvar.GetName()}: {len(values)} values for {interpolation} interpolation, topology needs {needed} on {prim.GetPath()}")
            continue
        if interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
            selector = decimation.nearest_vertex
        elif interpolation == UsdGeom.Tokens.uniform:
            selector = decimation.nearest_face
        else:
            if (facevarying_selector < 0).any():
                record.failures.append(f"{primvar.GetName()}: a decimated vertex maps to an unreferenced source vertex on {prim.GetPath()}")
                continue
            selector = facevarying_selector
            record.primvars_resampled += 1
        if primvar.IsIndexed():
            primvar.BlockIndices()
        primvar.Set(remap_values(values, selector, element_size))
        primvar.SetInterpolation(interpolation)
        record.primvars_remapped += 1

    # collapse moves vertices, so the source normals no longer describe the surface; author the recomputed ones
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(decimation.vertex_normals.astype(np.float32))))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)


def author_candidate(
    scene: Path,
    overlay_path: Path,
    candidate_scene: Path,
    *,
    ratio: float,
    protect: list[str],
    st_name: str,
    min_faces: int,
) -> tuple[list[MeshRecord], dict[str, Any]]:
    """Write one candidate overlay and its root layer, returning the per-mesh records and the stage metadata copied."""
    stage = Usd.Stage.Open(str(scene))
    if stage is None:
        raise RuntimeError(f"scene did not open: {scene}")
    temporary = overlay_path.with_name(overlay_path.name + ".tmp.usda")
    if temporary.exists():
        temporary.unlink()
    overlay = Sdf.Layer.CreateNew(str(temporary))
    stage.GetSessionLayer().subLayerPaths.append(overlay.identifier)
    stage.SetEditTarget(Usd.EditTarget(overlay))

    records: list[MeshRecord] = []
    meshes = [prim for prim in stage.Traverse() if UsdGeom.Mesh(prim)]
    started = time.perf_counter()
    for index, prim in enumerate(meshes, start=1):
        mesh = UsdGeom.Mesh(prim)
        points_value = mesh.GetPointsAttr().Get()
        counts_value = mesh.GetFaceVertexCountsAttr().Get()
        counts_array = np.asarray(counts_value if counts_value is not None else [], dtype=np.int64)
        # fan triangulation yields count-2 triangles per polygon, the unit every candidate is measured in
        tris = int(np.clip(counts_array - 2, 0, None).sum()) if len(counts_array) else 0
        prefix = protected_prefix_for(prim.GetPath(), protect)
        record = MeshRecord(
            path=str(prim.GetPath()),
            protected=bool(prefix),
            protected_prefix=prefix,
            points_before=len(points_value) if points_value is not None else 0,
            faces_before=len(counts_value) if counts_value is not None else 0,
            points_after=len(points_value) if points_value is not None else 0,
            faces_after=len(counts_value) if counts_value is not None else 0,
            tris_before=tris,
            tris_after=tris,
            digest=points_digest(points_value if points_value is not None else []),
        )
        if not record.protected and record.points_before > 0:
            decimate_mesh(mesh, ratio, record, st_name=st_name, min_faces=min_faces)
        records.append(record)
        if index % 250 == 0 or index == len(meshes):
            print(f"[LOD step] ratio={ratio} meshes={index}/{len(meshes)} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)

    overlay.Save()
    stage.GetSessionLayer().subLayerPaths.remove(overlay.identifier)
    del overlay
    temporary.replace(overlay_path)
    cached = Sdf.Layer.Find(str(overlay_path)) or Sdf.Layer.Find(str(overlay_path.resolve()))
    if cached is not None:
        cached.Reload()

    metadata = {"up_axis": str(UsdGeom.GetStageUpAxis(stage)), "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage))}
    candidate_temporary = candidate_scene.with_name(candidate_scene.name + ".tmp.usda")
    candidate = Sdf.Layer.CreateNew(str(candidate_temporary))
    candidate.subLayerPaths = [f"./{overlay_path.name}", str(scene.resolve())]
    candidate.defaultPrim = "World"
    candidate.pseudoRoot.SetInfo(UsdGeom.Tokens.upAxis, metadata["up_axis"])
    candidate.pseudoRoot.SetInfo(UsdGeom.Tokens.metersPerUnit, metadata["meters_per_unit"])
    candidate.Save()
    del candidate
    candidate_temporary.replace(candidate_scene)
    cached_scene = Sdf.Layer.Find(str(candidate_scene)) or Sdf.Layer.Find(str(candidate_scene.resolve()))
    if cached_scene is not None:
        cached_scene.Reload()
    return records, metadata


def verify_candidate(candidate_scene: Path, records: list[MeshRecord]) -> dict[str, Any]:
    """Re-open the candidate and prove the protected meshes are untouched and the decimated ones carry the authored topology."""
    stage = Usd.Stage.Open(str(candidate_scene))
    if stage is None:
        raise RuntimeError(f"candidate scene did not open: {candidate_scene}")
    protected_touched: list[str] = []
    mismatched: list[str] = []
    active = sum(1 for prim in stage.Traverse() if UsdGeom.Mesh(prim))
    for record in records:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(record.path))
        if not mesh:
            mismatched.append(f"missing or not a mesh: {record.path}")
            continue
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        point_count = len(points) if points is not None else 0
        face_count = len(counts) if counts is not None else 0
        if record.protected:
            if point_count != record.points_before or points_digest(points if points is not None else []) != record.digest:
                protected_touched.append(record.path)
        elif point_count != record.points_after or face_count != record.faces_after:
            mismatched.append(f"{record.path}: points {point_count} vs {record.points_after}, faces {face_count} vs {record.faces_after}")
    return {"meshes_active": active, "protected_touched": protected_touched, "decimated_mismatched": mismatched}


def required_protected_counts(records: list[MeshRecord], required: list[str]) -> dict[str, int]:
    """Count the protected meshes under every required prefix independently, so a broad protect pattern cannot mask a specific requirement."""
    return {prefix: sum(1 for r in records if r.protected and Sdf.Path(r.path).HasPrefix(Sdf.Path(prefix))) for prefix in required}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="the composed root layer the candidates overlay")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-ratios", required=True, help="comma-separated target face ratios in (0,1), coarse to fine")
    parser.add_argument("--min-faces", type=int, default=8, help="the face floor below which a mesh is left at full resolution")
    parser.add_argument("--protect", default=DEFAULT_PROTECT, help="comma-separated composed path prefixes kept at full resolution")
    parser.add_argument("--require-protected", default="", help="comma-separated prefixes that must each protect at least one mesh, counted independently")
    parser.add_argument("--label-attribute", default="semantic:class", help="recorded for the report; labels live in the composed scene and are untouched")
    parser.add_argument("--st-primvar", default="st", help="the faceVarying texture coordinate primvar preserved through the wedge-texcoord collapse")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    ratios = [float(part) for part in args.target_ratios.split(",") if part.strip()]
    protect = [part.strip() for part in args.protect.split(",") if part.strip()]
    required = [part.strip() for part in args.require_protected.split(",") if part.strip()]
    if not ratios:
        raise RuntimeError("no target ratios given")
    print(f"[LOD start] scene={args.scene} candidates={len(ratios)} target_ratios={ratios} min_faces={args.min_faces} protect={protect} require_protected={required} out_dir={args.out_dir}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    failures = 0
    for index, ratio in enumerate(ratios, start=1):
        level = f"lod_r{int(round(ratio * 1000)):04d}"
        overlay_path = args.out_dir / f"{level}.usda"
        candidate_scene = args.out_dir / f"{level}_scene.usda"
        records, metadata = author_candidate(args.scene, overlay_path, candidate_scene, ratio=ratio, protect=protect, st_name=args.st_primvar, min_faces=args.min_faces)
        verification = verify_candidate(candidate_scene, records)
        protected_by_prefix = {prefix: sum(1 for r in records if r.protected_prefix == prefix) for prefix in protect}
        required_counts = required_protected_counts(records, required)
        missing_required = [prefix for prefix, count in required_counts.items() if count == 0]
        uv_failures = [f for r in records for f in r.failures if f.startswith(f"primvars:{args.st_primvar}:")]
        other_failures = [f for r in records for f in r.failures if f not in uv_failures]
        points_before = sum(r.points_before for r in records)
        points_after = sum(r.points_after for r in records)
        # faces are counted as triangles on both sides, because the collapse emits triangles and a quad-vs-triangle ratio would misreport retention
        faces_before = sum(r.tris_before for r in records)
        faces_after = sum(r.tris_after for r in records)
        payload = {
            "level": level, "target_ratio": ratio, "min_faces": args.min_faces, "overlay": str(overlay_path), "scene": str(candidate_scene), "source_scene": str(args.scene),
            "up_axis": metadata["up_axis"], "meters_per_unit": metadata["meters_per_unit"],
            "meshes_active": len(records), "meshes_decimated": sum(1 for r in records if r.decimated),
            "meshes_at_floor": sum(1 for r in records if not r.protected and r.points_before > 0 and not r.decimated and not r.failures),
            "protected_meshes": sum(1 for r in records if r.protected), "protected_by_prefix": protected_by_prefix,
            "required_protected_counts": required_counts, "required_protected_missing": missing_required,
            "points_before": points_before, "points_after": points_after, "faces_before": faces_before, "faces_after": faces_after,
            "point_ratio": points_after / points_before if points_before else 1.0, "face_ratio": faces_after / faces_before if faces_before else 1.0,
            "bytes": overlay_path.stat().st_size, "scene_bytes": candidate_scene.stat().st_size,
            "primvars_remapped": sum(r.primvars_remapped for r in records), "primvars_resampled": sum(r.primvars_resampled for r in records),
            "uv_failures": uv_failures, "other_failures": other_failures,
            "protected_touched": verification["protected_touched"], "decimated_mismatched": verification["decimated_mismatched"],
            "meshes_active_in_candidate": verification["meshes_active"],
        }
        candidates.append(payload)
        failures += len(uv_failures) + len(other_failures) + len(missing_required) + len(verification["protected_touched"]) + len(verification["decimated_mismatched"])
        print(
            f"[LOD step] candidate={index}/{len(ratios)} target_ratio={ratio} faces={faces_after:,}/{faces_before:,} ({payload['face_ratio']:.3f}) points={points_after:,} "
            f"protected={payload['protected_meshes']} required={required_counts} bytes={payload['bytes']:,} protected_touched={len(verification['protected_touched'])} "
            f"failures={len(uv_failures) + len(other_failures)} elapsed_s={time.perf_counter() - started:,.1f}",
            flush=True,
        )

    report = {
        "schema": SCHEMA, "scene": str(args.scene), "target_ratios": ratios, "min_faces": args.min_faces, "protect": protect, "require_protected": required,
        "label_attribute": args.label_attribute, "st_primvar": args.st_primvar, "candidates": candidates,
        "failures": failures, "elapsed_s": round(time.perf_counter() - started, 3),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)

    print(f"[LOD done] status={'MEASURED' if failures == 0 else 'FAILED'} candidates={len(candidates)} failures={failures} report={args.report} elapsed_s={report['elapsed_s']:,.1f}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
