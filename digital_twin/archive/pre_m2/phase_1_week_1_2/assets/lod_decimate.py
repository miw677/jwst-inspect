"""Uniform-grid vertex-cluster decimation of a composed USD stage into an override layer.

The operator is Rossignac and Borrel's vertex clustering: the world is cut into cubes of one side
length, every vertex falling in a cube collapses onto that cube's centroid, and a triangle survives
only if its three corners land in three different cubes. It is the coarsest of the standard level of
detail operators and it is chosen here for exactly that reason. This module builds the candidate the
noise-floor pilot renders, whose question is whether the render instrument can resolve an LOD change
at all; a quadric edge collapse preserving UVs is what G1-17 measures fidelity with in weeks 3 to 5,
and an instrument that cannot see the crude operator will not see the careful one either.

Three properties make the output a drop-in override rather than a new asset:

  * The grid is global and world-space, so one cube side means the same size on every prim whatever
    its local scale, and a small part is not decimated as hard as a large one.
  * Every surviving triangle descends from exactly one source triangle, so faceVarying primvars
    (`st` and `normals` on this asset) carry across by gathering the source corners. Nothing is
    interpolated and no UV seam moves.
  * GeomSubsets, which is how 109 material bindings on this asset name their faces, are remapped
    onto the surviving triangle indices rather than left pointing at faces that no longer exist.

Clustering runs on the GPU through CuPy. The whole asset is clustered in one pass so that the cube
lattice is shared across prims; the per-prim split afterwards is bookkeeping.
"""

from __future__ import annotations

import cupy as cp
import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt


def _mesh_world_points(mesh, xform_cache):
    """One mesh's points in world space, plus the transform that takes them back to local."""
    local_to_world = xform_cache.GetLocalToWorldTransform(mesh.GetPrim())
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    world = homogeneous @ np.asarray(local_to_world, dtype=np.float64)
    return world[:, :3] / world[:, 3:4], np.asarray(local_to_world.GetInverse(), dtype=np.float64)


def collect_meshes(stage, require_triangles=True):
    """Every active, renderable mesh on the composed stage, with its topology already flattened.

    Reading from the composed stage rather than from the source asset is deliberate: prims the run
    deactivates (the origin cube, the authoring camera and lights) are not traversed, so they cannot
    reach the candidate through the back door.
    """
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    collected = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
        if counts.size == 0 or indices.size == 0:
            continue
        if require_triangles and not bool((counts == 3).all()):
            raise ValueError(f"{prim.GetPath()} carries {sorted(set(counts.tolist()))}-sided faces; this decimator "
                             "takes triangles, and the caller is expected to have asserted the asset is triangulated")
        world_points, world_to_local = _mesh_world_points(mesh, xform_cache)
        collected.append({"prim_path": str(prim.GetPath()), "mesh": mesh,
                          "points_world": world_points, "world_to_local": world_to_local,
                          "faces": indices.reshape(-1, 3)})
    return collected


def _cluster(points_world_gpu, cell_size, origin):
    """Cube index of every vertex, compacted to a dense cluster id, and each cluster's centroid."""
    lattice = cp.floor((points_world_gpu - origin) / cell_size).astype(cp.int64)
    span = lattice.max(axis=0) - lattice.min(axis=0) + 1
    base = lattice - lattice.min(axis=0)
    key = base[:, 0] + span[0] * (base[:, 1] + span[1] * base[:, 2])
    _, cluster_of_vertex = cp.unique(key, return_inverse=True)
    cluster_count = int(cluster_of_vertex.max()) + 1
    members = cp.bincount(cluster_of_vertex, minlength=cluster_count).astype(cp.float64)
    centroid = cp.stack([cp.bincount(cluster_of_vertex, weights=points_world_gpu[:, axis], minlength=cluster_count) / members
                         for axis in range(3)], axis=1)
    return cluster_of_vertex, centroid


def _survivors(cluster_of_vertex, faces_gpu):
    """Triangles whose three corners landed in three different cubes; the rest collapsed to nothing."""
    corners = cluster_of_vertex[faces_gpu]
    keep = (corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 0] != corners[:, 2])
    return keep, corners


def _geometric_mid(low, high):
    """Midpoint in log space, because the bracket spans four orders of magnitude of cube size."""
    return float(np.sqrt(low * high))


def solve_cell_size(points_world, faces, target_ratio, tolerance=0.02, max_iterations=24):
    """The cube side that leaves the requested share of triangles standing, found by bisection.

    Naming the candidate by the fraction of triangles it keeps rather than by a cube size in metres
    is what makes the pilot's result quotable: "half the triangles" is a statement about the level of
    detail, while "0.14 m cubes" is a statement about this asset's dimensions.
    """
    points_gpu, faces_gpu = cp.asarray(points_world), cp.asarray(faces)
    origin = points_gpu.min(axis=0)
    diagonal = float(cp.linalg.norm(points_gpu.max(axis=0) - origin))
    low, high = diagonal * 1e-5, diagonal * 0.5
    history, mid, ratio = [], _geometric_mid(diagonal * 1e-5, diagonal * 0.5), 1.0
    for _ in range(max_iterations):
        mid = _geometric_mid(low, high)
        cluster_of_vertex, _ = _cluster(points_gpu, mid, origin)
        keep, _ = _survivors(cluster_of_vertex, faces_gpu)
        ratio = float(keep.mean())
        history.append({"cell_size": mid, "kept_ratio": round(ratio, 5)})
        if abs(ratio - target_ratio) <= tolerance:
            break
        # A larger cube swallows more vertices and kills more triangles, so kept ratio falls as the
        # cube grows; the bracket therefore moves the opposite way from the usual bisection reflex.
        if ratio > target_ratio:
            low = mid
        else:
            high = mid
    return mid, ratio, history, diagonal, origin


def decimate_stage(stage, target_ratio, output_path, base_layer_identifier, tolerance=0.02):
    """Author an override layer holding the decimated topology of every mesh on `stage`.

    The layer sublayers the stage it decimates, so materials, transforms, lights, cameras, semantics
    and the run's own deactivations all still come from the governed scene. Only `points`,
    `faceVertexIndices`, `faceVertexCounts`, the two faceVarying primvars and the GeomSubset face
    indices are overridden.
    """
    meshes = collect_meshes(stage)
    assert meshes, "the composed stage presents no active mesh, so there is nothing to decimate"

    offsets, all_points, all_faces, mesh_of_face = [], [], [], []
    running = 0
    for index, entry in enumerate(meshes):
        offsets.append(running)
        all_points.append(entry["points_world"])
        all_faces.append(entry["faces"] + running)
        mesh_of_face.append(np.full(len(entry["faces"]), index, dtype=np.int64))
        running += len(entry["points_world"])
    points_world = np.concatenate(all_points, axis=0)
    faces = np.concatenate(all_faces, axis=0)
    mesh_of_face = np.concatenate(mesh_of_face, axis=0)

    cell_size, achieved, history, diagonal, origin = solve_cell_size(points_world, faces, target_ratio, tolerance)
    points_gpu, faces_gpu = cp.asarray(points_world), cp.asarray(faces)
    cluster_of_vertex, centroid = _cluster(points_gpu, cell_size, cp.asarray(origin) if isinstance(origin, np.ndarray) else origin)
    keep, corners = _survivors(cluster_of_vertex, faces_gpu)
    keep_host, corners_host, centroid_host = cp.asnumpy(keep), cp.asnumpy(corners), cp.asnumpy(centroid)

    layer = Sdf.Layer.CreateNew(str(output_path))
    layer.subLayerPaths = [base_layer_identifier]
    candidate = Usd.Stage.Open(layer)
    candidate.SetEditTarget(Usd.EditTarget(layer))

    rows, source_triangles, kept_triangles = [], 0, 0
    for index, entry in enumerate(meshes):
        selector = mesh_of_face == index
        mesh_keep = keep_host[selector]
        source_triangles += int(selector.sum())
        source_mesh = entry["mesh"]
        if not mesh_keep.any():
            # Every triangle of this prim collapsed. Emptying it would delete a labelled assembly
            # from the shot, so the prim keeps its original geometry and the row says so; a level of
            # detail that silently drops parts is a different asset, which is the trap G1-17 exists
            # to avoid falling into.
            rows.append({"prim_path": entry["prim_path"], "source_triangles": int(selector.sum()),
                         "kept_triangles": int(selector.sum()), "collapsed": True})
            kept_triangles += int(selector.sum())
            continue
        surviving = np.flatnonzero(mesh_keep)
        mesh_corners = corners_host[selector][surviving]
        used_clusters, remapped = np.unique(mesh_corners, return_inverse=True)
        local_points = np.concatenate([centroid_host[used_clusters], np.ones((len(used_clusters), 1))], axis=1) @ entry["world_to_local"]
        local_points = local_points[:, :3] / local_points[:, 3:4]

        override = candidate.OverridePrim(entry["prim_path"])
        override_mesh = UsdGeom.Mesh(override)
        override_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local_points.astype(np.float32)))
        override_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(remapped.reshape(-1).astype(np.int32)))
        override_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(surviving), 3, dtype=np.int32)))
        extent = np.stack([local_points.min(axis=0), local_points.max(axis=0)]).astype(np.float32)
        override_mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(extent))

        # Corner-indexed data follows its source triangle's corners unchanged.
        corner_gather = (surviving[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
        normals = source_mesh.GetNormalsAttr().Get()
        source_corners = int(len(entry["faces"]) * 3)
        if (normals is not None and source_mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
                and len(normals) == source_corners):
            override_mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)[corner_gather]))
            override_mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        elif normals is not None:
            # Vertex-interpolated normals would need averaging over each cube, and an averaged normal
            # on a collapsed corner is a guess. Blocking the attribute makes the renderer derive
            # normals from the decimated topology, which is what the decimated surface actually is.
            override.CreateAttribute("normals", Sdf.ValueTypeNames.Normal3fArray).Block()
        for primvar in UsdGeom.PrimvarsAPI(source_mesh.GetPrim()).GetPrimvars():
            if primvar.GetInterpolation() != UsdGeom.Tokens.faceVarying:
                continue  # constant and uniform primvars are unaffected by a change of topology
            # Flattened first, because a faceVarying primvar on this asset is usually indexed: the
            # values array holds the unique corner values and a parallel index array names one per
            # corner, so gathering corners out of the values array would read the wrong UVs.
            values = primvar.ComputeFlattened()
            if values is None or len(values) != source_corners:
                continue
            gathered = np.asarray(values)[corner_gather]
            target = UsdGeom.PrimvarsAPI(override).CreatePrimvar(primvar.GetName(), primvar.GetTypeName(), UsdGeom.Tokens.faceVarying)
            target.Set(type(values).FromNumpy(gathered) if hasattr(type(values), "FromNumpy") else gathered.tolist())
            # The override holds one value per corner, so the source's index array has to be blocked
            # rather than left to compose: it names positions in the asset's compressed value array
            # and would index this flattened one out of bounds on every prim that shares a UV.
            if primvar.IsIndexed():
                target.BlockIndices()

        # Material bindings on this asset name their faces through GeomSubsets, so a subset that
        # still pointed at source face numbers would bind the wrong material to the wrong triangles.
        source_face_of_surviving = surviving
        position_of_source = {int(face): position for position, face in enumerate(source_face_of_surviving)}
        for subset in UsdGeom.Subset.GetAllGeomSubsets(source_mesh):
            subset_faces = np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64)
            remapped_faces = [position_of_source[int(f)] for f in subset_faces if int(f) in position_of_source]
            subset_override = candidate.OverridePrim(subset.GetPrim().GetPath())
            UsdGeom.Subset(subset_override).CreateIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(remapped_faces, dtype=np.int32)))

        rows.append({"prim_path": entry["prim_path"], "source_triangles": int(selector.sum()),
                     "kept_triangles": int(len(surviving)), "collapsed": False})
        kept_triangles += int(len(surviving))

    layer.Save()
    return {
        "output": str(output_path), "base_layer": base_layer_identifier,
        "operator": "uniform-grid vertex clustering (Rossignac and Borrel), corner data gathered from the surviving source triangle",
        "target_kept_ratio": target_ratio, "achieved_kept_ratio": round(kept_triangles / max(source_triangles, 1), 5),
        "clustering_kept_ratio": round(achieved, 5), "cell_size": round(cell_size, 6),
        "cell_size_frac_of_diagonal": round(cell_size / diagonal, 8), "world_bbox_diagonal": round(diagonal, 4),
        "source_triangles": source_triangles, "kept_triangles": kept_triangles,
        "meshes": len(meshes), "meshes_fully_collapsed": sum(1 for r in rows if r["collapsed"]),
        "bisection": history, "per_mesh": rows,
    }
