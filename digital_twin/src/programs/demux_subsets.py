"""Split a mono-mesh stage's material GeomSubsets into real Mesh prims so plate selection and claiming see components.

A converter that merges a model into one mesh carries its component identity in material GeomSubsets. This
program authors a working layer that sublayers the source stage, adds one world-space Mesh per subset with the
subset's faces, its bound material and the source's authored normals and texture coordinates, adds a remainder mesh for faces no subset
claims, and deactivates the source mesh, so every downstream consumer sees the same multi-mesh shape a delivered
multi-mesh model has.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt


def face_vertex_slices(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-face start offsets and ends into the faceVertexIndices array."""
    ends = np.cumsum(counts)
    starts = ends - counts
    return starts, ends


def submesh(points: np.ndarray, counts: np.ndarray, indices: np.ndarray, faces: np.ndarray) -> dict:
    """Extract the faces' geometry with points reindexed to the used subset."""
    starts, ends = face_vertex_slices(counts)
    gathered = np.concatenate([indices[starts[f]:ends[f]] for f in faces]) if len(faces) else np.array([], dtype=indices.dtype)
    used, inverse = np.unique(gathered, return_inverse=True)
    return {"points": points[used], "counts": counts[faces], "indices": inverse.astype(np.int64), "used": used}


def gather_face_values(values: np.ndarray, counts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return the value rows covering the faces' face-vertex slots, for faceVarying data."""
    starts, ends = face_vertex_slices(counts)
    return np.concatenate([values[starts[f]:ends[f]] for f in faces]) if len(faces) else values[:0]


def part_normals(normals: np.ndarray, interp: str, counts: np.ndarray, faces: np.ndarray, used: np.ndarray, normal_matrix: np.ndarray) -> np.ndarray:
    """Return the part's world-space unit normals gathered under the source interpolation."""
    if interp in ("vertex", "varying"):
        gathered = normals[used]
    elif interp == "uniform":
        gathered = normals[faces]
    else:
        gathered = gather_face_values(normals, counts, faces)
    rotated = gathered @ normal_matrix
    lengths = np.linalg.norm(rotated, axis=1, keepdims=True)
    return rotated / np.where(lengths == 0, 1.0, lengths)


def part_values(values: np.ndarray, interp: str, counts: np.ndarray, faces: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Return a primvar's rows for the part's faces under the source interpolation, with constant data carried whole."""
    if interp in ("vertex", "varying"):
        return values[used]
    if interp == "uniform":
        return values[faces]
    if interp == "faceVarying":
        return gather_face_values(values, counts, faces)
    return values


def demux(stage_path: Path, out_path: Path, report_path: Path, *, texcoord_primvar: str = "st") -> int:
    """Author the demuxed working layer and its report; a stage with no mono-mesh subsets passes through unchanged."""
    started = time.perf_counter()
    source = Usd.Stage.Open(str(stage_path))
    if source is None:
        raise FileNotFoundError(f"stage failed to open: {stage_path}")
    meshes = [prim for prim in source.Traverse() if prim.GetTypeName() == "Mesh" and prim.IsActive()]
    # only a converter-merged model demuxes: one active mesh carrying the component identity in its subsets;
    # a multi-mesh model with the odd multi-material mesh keeps its shape and claims by material downstream
    targets = [m for m in meshes if len([c for c in m.GetChildren() if c.GetTypeName() == "GeomSubset"]) > 1] if len(meshes) == 1 else []
    print(f"[DEMUX start] stage={stage_path.name} meshes={len(meshes)} mono_mesh_targets={len(targets)}", flush=True)

    out_path.unlink(missing_ok=True)
    work = Usd.Stage.CreateNew(str(out_path))
    work.GetRootLayer().subLayerPaths = [str(stage_path)]
    UsdGeom.SetStageUpAxis(work, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(work, UsdGeom.GetStageMetersPerUnit(source))
    default_prim = source.GetDefaultPrim()
    if default_prim:
        work.GetRootLayer().defaultPrim = default_prim.GetName()

    xform_cache = UsdGeom.XformCache()
    rows = []
    for mesh_prim in targets:
        mesh = UsdGeom.Mesh(mesh_prim)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        world = np.array(xform_cache.GetLocalToWorldTransform(mesh_prim))
        points_world = points @ world[:3, :3] + world[3, :3]
        # normals rotate by the inverse-transpose so a scaled transform still yields unit surface directions
        normal_matrix = np.linalg.inv(world[:3, :3]).T
        source_normals = mesh.GetNormalsAttr().Get()
        normals_world = np.array(source_normals, dtype=np.float64) if source_normals else None
        normals_interp = mesh.GetNormalsInterpolation()
        # texture coordinates are flattened through their indices so each part carries plain per-slot values
        texcoords = UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvar(texcoord_primvar)
        texcoord_values = np.array(texcoords.ComputeFlattened(), dtype=np.float64) if texcoords and texcoords.HasValue() else None
        texcoord_interp = texcoords.GetInterpolation() if texcoord_values is not None else ""
        subsets = [c for c in mesh_prim.GetChildren() if c.GetTypeName() == "GeomSubset"]
        claimed = np.zeros(len(counts), dtype=bool)
        root_prim = source.GetDefaultPrim()
        root_path = root_prim.GetPath() if root_prim else mesh_prim.GetPath().GetParentPath()
        scope = UsdGeom.Scope.Define(work, root_path.AppendChild(f"Demux_{mesh_prim.GetName()}"))
        parts = [(s.GetName(), np.array(UsdGeom.Subset(s).GetIndicesAttr().Get(), dtype=np.int64), s) for s in subsets]
        for _name, faces, _subset in parts:
            claimed[faces] = True
        if not bool(claimed.all()):
            parts.append(("unassigned_remainder", np.nonzero(~claimed)[0], None))
        for name, faces, subset_prim in parts:
            piece = submesh(points_world, counts, indices, faces)
            piece_path = scope.GetPath().AppendChild(Tf.MakeValidIdentifier(name))
            piece_mesh = UsdGeom.Mesh.Define(work, piece_path)
            piece_mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in piece["points"]])
            piece_mesh.CreateFaceVertexCountsAttr([int(c) for c in piece["counts"]])
            piece_mesh.CreateFaceVertexIndicesAttr([int(i) for i in piece["indices"]])
            piece_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            piece_mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(piece_mesh.GetPointsAttr().Get()))
            if normals_world is not None:
                piece_normals = part_normals(normals_world, normals_interp, counts, faces, piece["used"], normal_matrix)
                piece_mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in piece_normals])
                piece_mesh.SetNormalsInterpolation(normals_interp)
            if texcoord_values is not None:
                piece_st = part_values(texcoord_values, texcoord_interp, counts, faces, piece["used"])
                primvar = UsdGeom.PrimvarsAPI(piece_mesh.GetPrim()).CreatePrimvar(texcoord_primvar, Sdf.ValueTypeNames.TexCoord2fArray, texcoord_interp)
                primvar.Set(Vt.Vec2fArray.FromNumpy(piece_st.astype(np.float32)))
            if subset_prim is not None:
                bound = UsdShade.MaterialBindingAPI(subset_prim).ComputeBoundMaterial()[0]
                if bound:
                    UsdShade.MaterialBindingAPI.Apply(piece_mesh.GetPrim()).Bind(bound)
            rows.append({"source_mesh": str(mesh_prim.GetPath()), "subset": name, "prim": str(piece_path), "faces": int(len(faces)), "points": int(len(piece["points"])), "normals_carried": normals_world is not None, "texcoords_carried": texcoord_values is not None})
            print(f"[DEMUX part] mesh={mesh_prim.GetName()} subset={name} faces={len(faces):,} points={len(piece['points']):,} normals={normals_interp if normals_world is not None else 'absent'} st={texcoord_interp or 'absent'}", flush=True)
        work.OverridePrim(mesh_prim.GetPath()).SetActive(False)

    work.GetRootLayer().Save()
    payload = {
        "schema": "demux_subsets_report_v1",
        "source": str(stage_path),
        "out": str(out_path),
        "meshes_in_source": len(meshes),
        "meshes_demuxed": len(targets),
        "parts_authored": len(rows),
        "parts": rows,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    print(f"[DEMUX done] demuxed={len(targets)} parts={len(rows)} out={out_path.name} elapsed_s={payload['elapsed_s']}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--texcoord-primvar", default="st", help="the texture-coordinate primvar each part carries")
    args = parser.parse_args(argv)
    return demux(args.stage, args.out, args.report, texcoord_primvar=args.texcoord_primvar)


if __name__ == "__main__":
    sys.exit(main())
