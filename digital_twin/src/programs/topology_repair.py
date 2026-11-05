#!/usr/bin/env python
"""Author a geometry repair overlay that drives the release candidate's topology findings to zero.

The finding classes the NVIDIA Asset Validator raises against the delivered export are repaired rather than
allowlisted: zero-area faces are removed with every face-indexed attribute following, weldable duplicate points
(identical position and identical vertex attributes, the exact predicate the WeldChecker tests) are merged, non-unit or
non-finite normals are renormalised or recomputed from the face geometry, primvars in the IndexedPrimvarChecker's scope
with repeated values are deduplicated and indexed, and indexed values left unreferenced by a face removal are
compacted. Welding is constrained by the ManifoldChecker's own predicates: a duplicate group whose merge would put more
than two faces on an edge, pair faces with the same winding, or split a vertex fan is kept apart as an intentional seam
and reported per mesh, because those duplicates are how the export keeps touching sheets separate. The output is a
binary overlay of `over` prims at the composed mesh paths, so the repair composes over the untouched source layers,
plus a report carrying per-mesh evidence and the world-space defect regions a render can frame. Runs on the host.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt
from tqdm import tqdm

SCHEMA = "topology_repair_v1"
# the validator's NormalsValidChecker unit-length tolerance, mirrored so the repair bar equals the finding bar
VALIDATOR_NORMAL_TOLERANCE = 1e-3


@dataclass
class PrimvarData:
    """One authored primvar lifted into numpy: values, optional indices, and the interpolation that scopes them."""

    name: str
    interpolation: str
    type_name: Sdf.ValueTypeName
    values: np.ndarray
    indices: np.ndarray | None
    element_size: int


@dataclass
class MeshRepair:
    """What the repair did to one mesh, with the defect evidence that decided it."""

    path: str
    faces_removed: int = 0
    points_welded: int = 0
    points_orphaned: int = 0
    seams_kept: int = 0
    seam_points: int = 0
    manifold_reverted: int = 0
    manifold_inherent: int = 0
    normals_renormalised: int = 0
    normals_recomputed: int = 0
    primvars_indexed: int = 0
    primvars_compacted: int = 0
    defect_centroids: list[list[float]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.faces_removed or self.points_welded or self.points_orphaned or self.normals_renormalised or self.normals_recomputed or self.primvars_indexed or self.primvars_compacted)

    @property
    def defects(self) -> int:
        return self.faces_removed + self.points_welded + self.normals_renormalised + self.normals_recomputed + self.primvars_indexed


def face_areas(points: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-face Newell normals and signed areas in float64, the exact arithmetic of the validator's zero-area check."""
    normals = np.zeros((len(counts), 3), dtype=np.float64)
    areas = np.zeros(len(counts), dtype=np.float64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    for size in np.unique(counts):
        rows = np.nonzero(counts == size)[0]
        slots = offsets[rows][:, None] + np.arange(size)[None, :]
        face_points = points[indices[slots]].astype(np.float64)
        deltas = face_points[:, 1:, :] - face_points[:, :1, :]
        products = np.cross(deltas[:, :-1, :], deltas[:, 1:, :])
        normal = products.sum(axis=1)
        length = np.linalg.norm(normal, axis=1)
        safe = length > 0.0
        unit = np.zeros_like(normal)
        unit[safe] = normal[safe] / length[safe][:, None]
        normals[rows] = unit
        areas[rows] = 0.5 * np.einsum("fkc,fc->f", products, unit)
    return normals, areas


def indexable(pv: PrimvarData) -> bool:
    """Mirror the validator's IndexedPrimvarChecker scope: element size one, non-integer values, outside the skel namespace."""
    return pv.element_size == 1 and len(pv.values) > 0 and pv.values.dtype.kind not in "iub" and not pv.name.startswith("skel:")


def as_array(values: Any) -> np.ndarray:
    """Lift a Vt array into numpy with a stable shape, scalars becoming (n,) and vectors (n, d)."""
    array = np.asarray(values)
    if array.dtype == object:
        raise TypeError(f"primvar values of dtype object cannot be repaired: {type(values)}")
    return array


def group_duplicates(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Group identical rows by exact bytes, returning first-occurrence order, the old-to-new map, and the group count with repeats."""
    flat = np.ascontiguousarray(rows.reshape(len(rows), -1))
    view = flat.view([("", flat.dtype)] * flat.shape[1]).ravel()
    _, first, inverse, counts = np.unique(view, return_index=True, return_inverse=True, return_counts=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return first[order], rank[inverse], int((counts > 1).sum())


def manifold_violation_vertices(num_vertices: int, counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Return vertex ids implicated in the ManifoldChecker's three predicates: over-shared edges, same-winding pairs, split vertex fans."""
    from scipy.sparse import coo_matrix  # sparse incidence graph for the per-vertex fan test
    from scipy.sparse.csgraph import connected_components  # fan connectivity, the DisjointSet the validator runs

    face_ids = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    nxt = np.arange(len(indices), dtype=np.int64) + 1
    nxt[offsets[1:] - 1] = offsets[:-1]
    starts, ends = indices, indices[nxt]
    emin, emax = np.minimum(starts, ends), np.maximum(starts, ends)
    keys = emin * np.int64(num_vertices) + emax
    order = np.argsort(keys, kind="stable")
    boundary = np.concatenate([[True], keys[order][1:] != keys[order][:-1]])
    edge_group = np.cumsum(boundary) - 1
    uses = np.bincount(edge_group)
    forward = np.bincount(edge_group, weights=(starts < ends)[order].astype(np.float64))
    bad_edges = (uses > 2) | ((uses == 2) & ((forward == 0) | (forward == 2)))
    first_use = order[np.nonzero(boundary)[0]]
    bad_vertex_ids = np.unique(np.concatenate([emin[first_use[bad_edges]], emax[first_use[bad_edges]]]))

    # fan test: corners of one vertex must connect through edges shared by exactly two faces, mirroring the validator's union
    corner_key = indices * np.int64(len(counts)) + face_ids
    corner_order = np.argsort(corner_key, kind="stable")
    sorted_corner_key = corner_key[corner_order]
    if np.any(sorted_corner_key[1:] == sorted_corner_key[:-1]):
        raise ValueError("a face repeats a vertex, which the fan test cannot attribute to a single corner")
    pair_edges = np.nonzero(uses == 2)[0]
    starts_of = np.nonzero(boundary)[0][pair_edges]
    faces_a = face_ids[order[starts_of]]
    faces_b = face_ids[order[starts_of + 1]]
    verts_p = emin[order[starts_of]]
    verts_q = emax[order[starts_of]]

    def corner_slot(vertex: np.ndarray, face: np.ndarray) -> np.ndarray:
        return corner_order[np.searchsorted(sorted_corner_key, vertex * np.int64(len(counts)) + face)]

    links_a = np.concatenate([corner_slot(verts_p, faces_a), corner_slot(verts_q, faces_a)])
    links_b = np.concatenate([corner_slot(verts_p, faces_b), corner_slot(verts_q, faces_b)])
    graph = coo_matrix((np.ones(len(links_a)), (links_a, links_b)), shape=(len(indices), len(indices)))
    _, labels = connected_components(graph, directed=False)
    vertex_label = indices * np.int64(len(indices) + 1) + labels
    per_vertex = np.unique(np.unique(vertex_label) // np.int64(len(indices) + 1), return_counts=True)
    fan_split = per_vertex[0][per_vertex[1] > 1]
    return np.unique(np.concatenate([bad_vertex_ids, fan_split])).astype(np.int64)


def read_primvars(mesh: UsdGeom.Mesh) -> list[PrimvarData]:
    """Read every authored primvar on a mesh into numpy, failing loudly on time-varying values."""
    out: list[PrimvarData] = []
    for primvar in UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvarsWithAuthoredValues():
        if primvar.ValueMightBeTimeVarying():
            raise ValueError(f"primvar {primvar.GetName()} on {mesh.GetPath()} is time-varying, which this repair does not author")
        values = primvar.Get(Usd.TimeCode.EarliestTime())
        if values is None:
            continue
        indices = np.asarray(primvar.GetIndices(Usd.TimeCode.EarliestTime()), dtype=np.int64) if primvar.IsIndexed() else None
        out.append(PrimvarData(primvar.GetPrimvarName(), primvar.GetInterpolation(), primvar.GetTypeName(), as_array(values), indices, int(primvar.GetElementSize())))
    return out


def repair_mesh(mesh: UsdGeom.Mesh, *, normal_tolerance: float, world: Gf.Matrix4d) -> tuple[MeshRepair, dict[str, Any] | None]:
    """Repair one mesh in memory, returning the evidence record and the arrays to author when anything changed."""
    record = MeshRepair(str(mesh.GetPath()))
    points = as_array(mesh.GetPointsAttr().Get(Usd.TimeCode.EarliestTime())).astype(np.float32)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.EarliestTime()), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.EarliestTime()), dtype=np.int64)
    primvars = read_primvars(mesh)
    normals_attr = mesh.GetNormalsAttr()
    normals = as_array(normals_attr.Get(Usd.TimeCode.EarliestTime())).astype(np.float32) if normals_attr.HasAuthoredValue() else None
    normals_interp = mesh.GetNormalsInterpolation() if normals is not None else ""
    subsets = [(subset.GetPath(), np.asarray(subset.GetIndicesAttr().Get(Usd.TimeCode.EarliestTime()), dtype=np.int64), subset.GetElementTypeAttr().Get()) for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh)]
    if any(element != UsdGeom.Tokens.face for _, _, element in subsets):
        raise ValueError(f"a non-face GeomSubset on {mesh.GetPath()} cannot follow a face repair")

    # remove zero-area faces first, so welding cannot manufacture a degenerate face afterwards
    _, areas = face_areas(points, counts, indices)
    keep_faces = np.abs(areas) > 0.0
    record.faces_removed = int((~keep_faces).sum())
    if record.faces_removed:
        offsets = np.concatenate([[0], np.cumsum(counts)])
        for row in np.nonzero(~keep_faces)[0]:
            centroid = points[indices[offsets[row] : offsets[row] + counts[row]]].mean(axis=0)
            record.defect_centroids.append(list(world.Transform(Gf.Vec3d(*[float(c) for c in centroid]))))
        slot_keep = np.repeat(keep_faces, counts)
        face_map = np.cumsum(keep_faces) - 1
        indices = indices[slot_keep]
        counts = counts[keep_faces]
        if normals is not None and normals_interp == UsdGeom.Tokens.faceVarying:
            normals = normals[slot_keep]
        elif normals is not None and normals_interp == UsdGeom.Tokens.uniform:
            normals = normals[keep_faces]
        for pv in primvars:
            if pv.interpolation == UsdGeom.Tokens.faceVarying:
                if pv.indices is not None:
                    pv.indices = pv.indices[slot_keep]
                else:
                    pv.values = pv.values[slot_keep]
            elif pv.interpolation == UsdGeom.Tokens.uniform:
                if pv.indices is not None:
                    pv.indices = pv.indices[keep_faces]
                else:
                    pv.values = pv.values[keep_faces]
        subsets = [(path, face_map[members[keep_faces[members]]], element) for path, members, element in subsets]

    # weld points that duplicate both position and every vertex attribute, the WeldChecker predicate, keeping seams
    used = np.zeros(len(points), dtype=bool)
    used[indices] = True
    record.points_orphaned = int((~used).sum())
    if any(pv.element_size != 1 for pv in primvars if pv.interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying)):
        raise ValueError(f"a vertex primvar with elementSize above 1 on {mesh.GetPath()} cannot follow a point weld")
    vertex_primvars = [pv for pv in primvars if pv.interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and pv.indices is None]
    motion = {name: as_array(attr.Get(Usd.TimeCode.EarliestTime())).astype(np.float32) for name, attr in (("velocities", mesh.GetVelocitiesAttr()), ("accelerations", mesh.GetAccelerationsAttr())) if attr.HasAuthoredValue()}
    key_columns = [points.reshape(len(points), -1)]
    for array in motion.values():
        key_columns.append(array.reshape(len(points), -1).astype(np.float64))
    for pv in vertex_primvars:
        key_columns.append(pv.values.reshape(len(points), -1).astype(np.float64))
    for pv in primvars:
        if pv.interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and pv.indices is not None:
            key_columns.append(pv.values[pv.indices].reshape(len(points), -1).astype(np.float64))
    if normals is not None and normals_interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        key_columns.append(normals.reshape(len(points), -1).astype(np.float64))
    key = np.concatenate([column.astype(np.float64) for column in key_columns], axis=1)
    _, _, position_groups = group_duplicates(points.reshape(len(points), -1)[used])
    old_rows = np.nonzero(used)[0]

    # constrain the weld so it never authors what the ManifoldChecker flags: groups whose merge would over-share an
    # edge, flip winding, or split a vertex fan are reverted and counted as intentional seams instead of welds
    tiebreak = np.zeros((int(used.sum()), 1), dtype=np.float64)
    while True:
        first_rows, weld_map, weldable_groups = group_duplicates(np.concatenate([key[used], tiebreak], axis=1))
        full_map = np.full(len(points), -1, dtype=np.int64)
        full_map[old_rows] = weld_map
        bad_vertices = manifold_violation_vertices(len(first_rows), counts, full_map[indices])
        merged = np.bincount(weld_map, minlength=len(first_rows)) > 1
        revert = bad_vertices[merged[bad_vertices]]
        if revert.size == 0:
            record.manifold_inherent = int(bad_vertices.size)
            break
        rows = np.nonzero(np.isin(weld_map, revert))[0]
        tiebreak[rows, 0] = rows.astype(np.float64) + 1.0
        record.manifold_reverted += int(revert.size)
    record.seams_kept = position_groups - weldable_groups
    kept_rows = old_rows[first_rows]
    record.points_welded = int(used.sum()) - len(kept_rows)
    if record.points_welded or record.points_orphaned:
        if record.points_welded:
            welded_at = old_rows[np.setdiff1d(np.arange(len(old_rows)), first_rows, assume_unique=False)]
            for row in welded_at[: max(1, len(welded_at) // 50)]:
                record.defect_centroids.append(list(world.Transform(Gf.Vec3d(*[float(c) for c in points[row]]))))
        points = points[kept_rows]
        indices = full_map[indices]
        motion = {name: array[kept_rows] for name, array in motion.items()}
        for pv in vertex_primvars:
            pv.values = pv.values[kept_rows]
        for pv in primvars:
            if pv.interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and pv not in vertex_primvars:
                pv.values = pv.values[kept_rows] if pv.indices is None else pv.values
                pv.indices = pv.indices[kept_rows] if pv.indices is not None else None
        if normals is not None and normals_interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
            normals = normals[kept_rows]
    seam_first, _, _ = group_duplicates(points.reshape(len(points), -1))
    record.seam_points = len(points) - len(seam_first)

    # repair normals against the validator's unit-length bar: renormalise where finite and nonzero, recompute otherwise
    if normals is not None:
        face_normals, _ = face_areas(points, counts, indices)
        lengths = np.linalg.norm(normals.astype(np.float64), axis=1)
        finite = np.isfinite(normals).all(axis=1)
        bad = ~finite | (np.abs(lengths - 1.0) > normal_tolerance)
        renormalisable = bad & finite & (lengths > 0.0)
        recompute = bad & ~renormalisable
        record.normals_renormalised = int(renormalisable.sum())
        record.normals_recomputed = int(recompute.sum())
        if record.normals_renormalised:
            normals[renormalisable] = (normals[renormalisable].astype(np.float64) / lengths[renormalisable][:, None]).astype(np.float32)
        if record.normals_recomputed:
            if normals_interp == UsdGeom.Tokens.faceVarying:
                slot_face = np.repeat(np.arange(len(counts)), counts)
                normals[recompute] = face_normals[slot_face[recompute]]
            elif normals_interp == UsdGeom.Tokens.uniform:
                normals[recompute] = face_normals[recompute]
            elif normals_interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
                accumulated = np.zeros((len(points), 3), dtype=np.float64)
                slot_face = np.repeat(np.arange(len(counts)), counts)
                np.add.at(accumulated, indices, face_normals[slot_face])
                lengths_acc = np.linalg.norm(accumulated, axis=1)
                accumulated[lengths_acc > 0] /= lengths_acc[lengths_acc > 0][:, None]
                normals[recompute] = accumulated[recompute].astype(np.float32)
            else:
                raise ValueError(f"normals with interpolation {normals_interp} on {mesh.GetPath()} cannot be recomputed from face geometry")
        if record.normals_renormalised or record.normals_recomputed:
            offsets = np.concatenate([[0], np.cumsum(counts)])
            slot_face = np.repeat(np.arange(len(counts)), counts)
            for slot in np.nonzero(bad)[0][: max(1, int(bad.sum()) // 50)]:
                anchor = indices[slot] if normals_interp == UsdGeom.Tokens.faceVarying else (slot if normals_interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) else indices[offsets[min(slot, len(counts) - 1)]])
                record.defect_centroids.append(list(world.Transform(Gf.Vec3d(*[float(c) for c in points[min(anchor, len(points) - 1)]]))))

    # deduplicate and index every primvar in the IndexedPrimvarChecker's scope whose values array carries repeats
    for pv in primvars:
        if not indexable(pv):
            continue
        rows = pv.values.reshape(len(pv.values), -1)
        first_rows, dedupe_map, repeated = group_duplicates(rows)
        if repeated == 0:
            continue
        pv.values = pv.values[first_rows]
        pv.indices = dedupe_map[pv.indices] if pv.indices is not None else dedupe_map
        record.primvars_indexed += 1

    # compact values the indices no longer reference, the UnusedPrimvarChecker predicate a face removal can trip
    for pv in primvars:
        if pv.indices is None:
            continue
        referenced = np.unique(pv.indices)
        if len(referenced) == len(pv.values):
            continue
        remap = np.full(len(pv.values), -1, dtype=np.int64)
        remap[referenced] = np.arange(len(referenced))
        pv.values = pv.values[referenced]
        pv.indices = remap[pv.indices]
        record.primvars_compacted += 1

    if not record.changed:
        return record, None
    payload = {
        "points": points, "counts": counts, "indices": indices,
        "normals": normals, "normals_interp": normals_interp,
        "motion": motion, "primvars": primvars, "subsets": subsets,
    }
    return record, payload


def post_check(payload: dict[str, Any], *, normal_tolerance: float) -> dict[str, int]:
    """Re-run the four validator predicates on repaired arrays, so the report proves the finding classes are at zero."""
    _, areas = face_areas(payload["points"], payload["counts"], payload["indices"])
    zero_faces = int((np.abs(areas) <= 0.0).sum())
    bad_normals = 0
    if payload["normals"] is not None:
        lengths = np.linalg.norm(payload["normals"].astype(np.float64), axis=1)
        bad_normals = int((~np.isfinite(payload["normals"]).all(axis=1) | (np.abs(lengths - 1.0) > normal_tolerance)).sum())
    key_columns = [payload["points"].reshape(len(payload["points"]), -1).astype(np.float64)]
    for array in payload["motion"].values():
        key_columns.append(array.reshape(len(payload["points"]), -1).astype(np.float64))
    for pv in payload["primvars"]:
        if pv.interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and pv.indices is None:
            key_columns.append(pv.values.reshape(len(payload["points"]), -1).astype(np.float64))
        elif pv.interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
            key_columns.append(pv.values[pv.indices].reshape(len(payload["points"]), -1).astype(np.float64))
    if payload["normals"] is not None and payload["normals_interp"] in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        key_columns.append(payload["normals"].reshape(len(payload["points"]), -1).astype(np.float64))
    _, _, seam_groups = group_duplicates(np.concatenate(key_columns, axis=1))
    unindexed = 0
    unreferenced = 0
    for pv in payload["primvars"]:
        if pv.indices is not None and len(np.unique(pv.indices)) < len(pv.values):
            unreferenced += 1
        if not indexable(pv):
            continue
        _, _, repeated = group_duplicates(pv.values.reshape(len(pv.values), -1))
        unindexed += int(repeated > 0)
    manifold = int(manifold_violation_vertices(len(payload["points"]), payload["counts"], payload["indices"]).size)
    return {"zero_area_faces": zero_faces, "invalid_normals": bad_normals, "seam_groups": seam_groups, "unindexed_primvars": unindexed, "unreferenced_values": unreferenced, "manifold_vertices": manifold}


def author_override(stage: Usd.Stage, path: str, payload: dict[str, Any]) -> None:
    """Author the repaired arrays as an over at the composed mesh path, with the extent recomputed from the new points."""
    mesh = UsdGeom.Mesh(stage.OverridePrim(path))
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(payload["points"].astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(payload["counts"].astype(np.int32)))
    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(payload["indices"].astype(np.int32)))
    low, high = payload["points"].min(axis=0), payload["points"].max(axis=0)
    mesh.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[float(c) for c in low]), Gf.Vec3f(*[float(c) for c in high])]))
    if payload["normals"] is not None:
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(payload["normals"].astype(np.float32)))
        mesh.SetNormalsInterpolation(payload["normals_interp"])
    if "velocities" in payload["motion"]:
        mesh.CreateVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(payload["motion"]["velocities"].astype(np.float32)))
    if "accelerations" in payload["motion"]:
        mesh.CreateAccelerationsAttr().Set(Vt.Vec3fArray.FromNumpy(payload["motion"]["accelerations"].astype(np.float32)))
    api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    for pv in payload["primvars"]:
        primvar = api.CreatePrimvar(pv.name, pv.type_name, pv.interpolation, pv.element_size)
        primvar.Set(pv.type_name.type.pythonClass.FromNumpy(pv.values) if hasattr(pv.type_name.type.pythonClass, "FromNumpy") else pv.values)
        if pv.indices is not None:
            primvar.SetIndices(Vt.IntArray.FromNumpy(pv.indices.astype(np.int32)))
        else:
            primvar.BlockIndices()
    for subset_path, members, _ in payload["subsets"]:
        subset = UsdGeom.Subset(stage.OverridePrim(subset_path))
        subset.CreateIndicesAttr().Set(Vt.IntArray.FromNumpy(members.astype(np.int32)))


def defect_regions(records: list[MeshRepair], *, keep: int) -> list[dict[str, Any]]:
    """Rank repaired meshes by defect count and return world-space regions a camera can frame."""
    regions = []
    for record in sorted((r for r in records if r.defects and r.defect_centroids), key=lambda r: r.defects, reverse=True)[:keep]:
        centroids = np.asarray(record.defect_centroids, dtype=np.float64)
        centre = centroids.mean(axis=0)
        radius = float(np.linalg.norm(centroids - centre, axis=1).max()) if len(centroids) > 1 else 0.0
        regions.append({"path": record.path, "defects": record.defects, "centre_m": [float(c) for c in centre], "radius_m": radius, "faces_removed": record.faces_removed, "points_welded": record.points_welded, "normals_repaired": record.normals_renormalised + record.normals_recomputed, "primvars_indexed": record.primvars_indexed})
    return regions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="the composed pre-repair candidate to measure and repair")
    parser.add_argument("--out", required=True, type=Path, help="the repair overlay layer to author, a binary crate")
    parser.add_argument("--report", required=True, type=Path, help="the JSON evidence report")
    parser.add_argument("--normal-tolerance", type=float, default=VALIDATOR_NORMAL_TOLERANCE, help="unit-length tolerance, mirroring the validator's NormalsValidChecker")
    parser.add_argument("--defect-regions", type=int, default=3, help="how many worst regions to keep for defect renders")
    args = parser.parse_args(argv)
    started = time.perf_counter()

    stage = Usd.Stage.Open(str(args.stage))
    if stage is None:
        print(f"[topology_repair] cannot open stage {args.stage}", flush=True)
        return 1
    meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.default_]
    print(f"[topology_repair] stage={args.stage.name} meshes={len(meshes)} normal_tolerance={args.normal_tolerance:g}", flush=True)

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()
    overlay = Usd.Stage.CreateNew(str(args.out))
    UsdGeom.SetStageUpAxis(overlay, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(overlay, UsdGeom.GetStageMetersPerUnit(stage))

    records: list[MeshRepair] = []
    post_totals = {"zero_area_faces": 0, "invalid_normals": 0, "seam_groups": 0, "unindexed_primvars": 0, "unreferenced_values": 0, "manifold_vertices": 0}
    repaired = 0
    for index, mesh in enumerate(tqdm(meshes, desc="topology repair", unit="mesh"), start=1):
        record, payload = repair_mesh(mesh, normal_tolerance=args.normal_tolerance, world=xform_cache.GetLocalToWorldTransform(mesh.GetPrim()))
        records.append(record)
        if payload is not None:
            author_override(overlay, record.path, payload)
            for kind, count in post_check(payload, normal_tolerance=args.normal_tolerance).items():
                post_totals[kind] += count
            repaired += 1
        if index % 200 == 0 or index == len(meshes):
            print(f"[topology_repair] {index}/{len(meshes)} meshes, repaired={repaired}, faces_removed={sum(r.faces_removed for r in records)}, points_welded={sum(r.points_welded for r in records)}", flush=True)
    overlay.GetRootLayer().Save()

    report = {
        "schema": SCHEMA,
        "stage": str(args.stage),
        "overlay": str(args.out),
        "normal_tolerance": args.normal_tolerance,
        "meshes": len(meshes),
        "meshes_repaired": repaired,
        "before": {
            "faces_removed": sum(r.faces_removed for r in records),
            "points_welded": sum(r.points_welded for r in records),
            "points_orphaned": sum(r.points_orphaned for r in records),
            "seams_kept": sum(r.seams_kept for r in records),
            "manifold_reverted_groups": sum(r.manifold_reverted for r in records),
            "normals_renormalised": sum(r.normals_renormalised for r in records),
            "normals_recomputed": sum(r.normals_recomputed for r in records),
            "primvars_indexed": sum(r.primvars_indexed for r in records),
            "primvars_compacted": sum(r.primvars_compacted for r in records),
        },
        "post": post_totals,
        "manifold_inherent_vertices": sum(r.manifold_inherent for r in records),
        "defect_regions": defect_regions(records, keep=args.defect_regions),
        "repaired_meshes": [{"path": r.path, "faces_removed": r.faces_removed, "points_welded": r.points_welded, "points_orphaned": r.points_orphaned, "seams_kept": r.seams_kept, "seam_points": r.seam_points, "manifold_reverted": r.manifold_reverted, "manifold_inherent": r.manifold_inherent, "normals_renormalised": r.normals_renormalised, "normals_recomputed": r.normals_recomputed, "primvars_indexed": r.primvars_indexed, "primvars_compacted": r.primvars_compacted} for r in records if r.changed],
        "seam_meshes": [{"path": r.path, "seam_points": r.seam_points, "seams_kept": r.seams_kept, "manifold_reverted": r.manifold_reverted} for r in records if r.seam_points],
        "manifold_meshes": [{"path": r.path, "manifold_inherent": r.manifold_inherent, "faces_removed": r.faces_removed} for r in records if r.manifold_inherent],
        "failures": [{"path": r.path, "failures": r.failures} for r in records if r.failures],
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    # seams the manifold constraint kept are intentional and reported, not failures; every other class must be zero
    clean = all(post_totals[k] == 0 for k in ("zero_area_faces", "invalid_normals", "unindexed_primvars", "unreferenced_values")) and post_totals["manifold_vertices"] == report["manifold_inherent_vertices"] and not report["failures"]
    print(f"[topology_repair] done meshes={len(meshes)} repaired={repaired} post={post_totals} inherent_manifold={report['manifold_inherent_vertices']} seam_meshes={len(report['seam_meshes'])} clean={clean} overlay={args.out.name} elapsed_s={report['elapsed_s']}", flush=True)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
