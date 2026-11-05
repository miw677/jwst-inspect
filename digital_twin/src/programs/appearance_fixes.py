"""Author the appearance-fixes overlay on a composed candidate: separate coincident optical surfaces, split a disc into its optical and mount faces, smooth faceted mirror normals, and rebuild metric UVs where a detail map needs them."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from dtlib import appearance_audit, appearance_spec
from programs import subtree_assemble

TRANSLATE_OP = "xformOp:translate:appearanceFix"
MATERIAL_BIND = "materialBind"


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.clip(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12, None)


def mesh_arrays(mesh: UsdGeom.Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, face vertex counts and face vertex indices of a mesh as it composes."""
    points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
    return points, counts, indices


def face_normals(points: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Area-weighted face normals from each face's fan about its first corner."""
    face_of_corner = np.repeat(np.arange(len(counts)), counts)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    first = points[indices[starts]][face_of_corner]
    corner = points[indices]
    nxt = np.roll(corner, -1, axis=0)
    last_of_face = np.r_[starts[1:], len(indices)] - 1
    nxt[last_of_face] = corner[starts]
    fan = np.cross(corner - first, nxt - first)
    normals = np.zeros((len(counts), 3))
    np.add.at(normals, face_of_corner, fan)
    return normals


def smooth_corner_normals(points: np.ndarray, counts: np.ndarray, indices: np.ndarray, crease_deg: float) -> np.ndarray:
    """Face-varying normals: the area-weighted vertex normal on smooth corners and the face normal across a crease."""
    faces = face_normals(points, counts, indices)
    face_of_corner = np.repeat(np.arange(len(counts)), counts)
    vertex = np.zeros_like(points)
    np.add.at(vertex, indices, faces[face_of_corner])
    face_unit = _unit(faces)[face_of_corner]
    vertex_unit = _unit(vertex)[indices]
    smooth = np.einsum("ij,ij->i", face_unit, vertex_unit) >= np.cos(np.radians(crease_deg))
    return np.where(smooth[:, None], vertex_unit, face_unit)


def set_indexed(primvar: UsdGeom.Primvar, values: np.ndarray) -> int:
    """Author a primvar as unique values plus per-element indices, so repeated coordinates are stored once; returns the unique count."""
    unique, inverse = np.unique(np.asarray(values, dtype=np.float32), axis=0, return_inverse=True)
    primvar.Set(Vt.Vec2fArray.FromNumpy(unique))
    primvar.SetIndices(Vt.IntArray.FromNumpy(inverse.reshape(-1).astype(np.int32)))
    return int(len(unique))


def box_uvs(world_points: np.ndarray, counts: np.ndarray, indices: np.ndarray, tile_m: float) -> np.ndarray:
    """Face-varying UVs by box projection: each face projects onto the world plane its normal faces most, one texture tile per tile_m metres."""
    faces = _unit(face_normals(world_points, counts, indices))
    dominant = np.argmax(np.abs(faces), axis=1)
    face_of_corner = np.repeat(np.arange(len(counts)), counts)
    plane = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    axes = np.array([plane[int(k)] for k in dominant[face_of_corner]])
    corner = world_points[indices]
    return np.stack([corner[np.arange(len(corner)), axes[:, 0]], corner[np.arange(len(corner)), axes[:, 1]]], axis=1) / tile_m


def facing_split(world_points: np.ndarray, counts: np.ndarray, indices: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Face indices whose normal points toward a target point, and the rest."""
    faces = face_normals(world_points, counts, indices)
    face_of_corner = np.repeat(np.arange(len(counts)), counts)
    centres = np.zeros((len(counts), 3))
    np.add.at(centres, face_of_corner, world_points[indices])
    centres /= counts[:, None]
    toward = np.einsum("ij,ij->i", faces, target[None, :] - centres) > 0.0
    return np.nonzero(toward)[0], np.nonzero(~toward)[0]


def _world(mesh: UsdGeom.Mesh, points: np.ndarray) -> np.ndarray:
    matrix = np.asarray(UsdGeom.Xformable(mesh.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
    return (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]


def inventory(stage: Usd.Stage, settings: dict[str, Any], spec: dict[str, Any], group_of: dict[str, str]) -> pd.DataFrame:
    """Every active mesh with its class, expected family and world bounds."""
    lookup = appearance_spec.bindings(spec)
    sources = appearance_audit._SourceStages()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rows = []
    for prim in stage.Traverse():
        mesh = UsdGeom.Mesh(prim)
        if not mesh:
            continue
        semantic_class = appearance_audit._class_of(prim, settings["label_attribute"])
        if not semantic_class:
            continue
        _, group = appearance_audit.source_groups(sources, prim, "", group_of)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        low, high = np.array(box.GetMin()), np.array(box.GetMax())
        rows.append({"prim": str(prim.GetPath()), "class": semantic_class, "group": group, "family": appearance_spec.family_for(lookup, semantic_class, group), "x0": low[0], "y0": low[1], "z0": low[2], "x1": high[0], "y1": high[1], "z1": high[2]})
    return pd.DataFrame(rows)


def separations(boxes: pd.DataFrame, pairs: pd.DataFrame, settings: dict[str, Any]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """World offsets that separate every coincident pair: a non-optical member recedes behind the shared plane; of two optical members, the one a separation rule names moves along its direction."""
    by_prim = boxes.set_index("prim")
    optical = set(settings["optical_classes"])
    offsets: dict[str, np.ndarray] = {}
    records = []
    for pair in pairs.itertuples(index=False):
        axis = "xyz".index(pair.axis)
        a, b = by_prim.loc[pair.a], by_prim.loc[pair.b]
        a_optical, b_optical = a["class"] in optical, b["class"] in optical
        moved, offset, rule = "", np.zeros(3), ""
        if a_optical != b_optical:
            mover, anchor = (pair.b, pair.a) if a_optical else (pair.a, pair.b)
            # the shared plane is the optical member's high or low face, which points out of its body; the other member recedes against that face
            optic, other = by_prim.loc[anchor], by_prim.loc[mover]
            bound = "xyz"[axis]
            high_gap, low_gap = abs(optic[f"{bound}1"] - other[f"{bound}1"]), abs(optic[f"{bound}0"] - other[f"{bound}0"])
            if high_gap == low_gap:
                raise RuntimeError(f"coincident pair {pair.a} and {pair.b} share both faces along {pair.axis}; which face is optical is undefined")
            moved, rule = mover, "recess"
            offset[axis] = (-1.0 if high_gap < low_gap else 1.0) * float(settings["recess_m"])
        else:
            for separation in settings.get("separations", []):
                named = [p for p, row in ((pair.a, a), (pair.b, b)) if row["family"] in set(separation["families"])]
                if len(named) == 1:
                    moved, rule = named[0], "separation:" + ",".join(separation["families"])
                    offset = np.asarray(separation["direction"], dtype=float) * float(separation["distance_m"])
                    break
        if moved and moved not in offsets:
            offsets[moved] = offset
        records.append({"a": pair.a, "b": pair.b, "axis": pair.axis, "moved": moved, "rule": rule or "unresolved", "offset_m": offset.round(6).tolist()})
    return offsets, records


def author(candidate: Path, destination: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Write the overlay and return what it changed."""
    stage = Usd.Stage.Open(str(candidate))
    if stage is None:
        raise RuntimeError(f"candidate did not open: {candidate}")
    spec = appearance_spec.load(Path(settings["spec"]))
    group_of = subtree_assemble.load_group_lookup(Path(settings["shading_network"])) if settings.get("shading_network") else {}
    thresholds = appearance_audit.Thresholds(**settings["thresholds"])
    boxes = inventory(stage, settings, spec, group_of)
    pairs = appearance_audit.coincident_pairs(boxes, optical_classes=set(settings["optical_classes"]), thresholds=thresholds)
    offsets, pair_records = separations(boxes, pairs, settings)
    details = {name: (body.get("detail") or {}).get("kind", "") for name, body in spec["families"].items()}

    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Usd.Stage.CreateNew(str(destination))
    UsdGeom.SetStageUpAxis(out, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(out, UsdGeom.GetStageMetersPerUnit(stage))
    default = stage.GetDefaultPrim()
    if default:
        out.OverridePrim(default.GetPath())
        out.SetDefaultPrim(out.GetPrimAtPath(default.GetPath()))

    moved_rows = []
    for path, offset in offsets.items():
        prim = stage.GetPrimAtPath(path)
        parent = np.asarray(UsdGeom.Xformable(prim).ComputeParentToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        local = np.linalg.solve(parent[:3, :3].T, offset)
        over = out.OverridePrim(path)
        existing = list(UsdGeom.Xformable(prim).GetXformOpOrderAttr().Get() or [])
        over.CreateAttribute(TRANSLATE_OP, Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*local.tolist()))
        over.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(Vt.TokenArray([TRANSLATE_OP, *[op for op in existing if op != TRANSLATE_OP]]))
        moved_rows.append({"prim": path, "world_offset_m": offset.round(6).tolist()})

    split_rows = []
    for rule in settings.get("face_splits", []):
        targets = boxes.loc[boxes["class"] == rule["toward_class"]]
        if targets.empty:
            raise RuntimeError(f"face split toward {rule['toward_class']} finds no such prims")
        target = np.array([(targets[f"{a}0"].mean() + targets[f"{a}1"].mean()) / 2 for a in "xyz"])
        lookup = appearance_spec.bindings(spec)
        for path in boxes.loc[boxes["class"] == rule["class"], "prim"]:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
            points, counts, indices = mesh_arrays(mesh)
            facing, other = facing_split(_world(mesh, points), counts, indices, target)
            over = out.OverridePrim(path)
            UsdGeom.Subset.SetFamilyType(UsdGeom.Imageable(over), MATERIAL_BIND, UsdGeom.Tokens.partition)
            for name, faces in ((rule["facing_subset"], facing), (rule["other_subset"], other)):
                family = appearance_spec.family_for(lookup, rule["class"], name)
                if not family:
                    raise RuntimeError(f"no appearance binding resolves {rule['class']}/{name}")
                subset = UsdGeom.Subset.Define(out, f"{path}/{name}")
                subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
                subset.CreateFamilyNameAttr(MATERIAL_BIND)
                subset.CreateIndicesAttr(Vt.IntArray(faces.tolist()))
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
                subset.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(f"{settings['measured_root']}/{family}")])
                split_rows.append({"prim": path, "subset": name, "faces": int(len(faces)), "family": family})

    smooth_rows = []
    smooth_classes = set(settings.get("smooth_classes", []))
    for path in boxes.loc[boxes["class"].isin(smooth_classes), "prim"]:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        before = appearance_audit._faceted_fraction(mesh, thresholds.faceted_angle_deg, thresholds.faceted_crease_deg)
        points, counts, indices = mesh_arrays(mesh)
        normals = smooth_corner_normals(points, counts, indices, float(settings["crease_deg"]))
        over = UsdGeom.Mesh(out.OverridePrim(path))
        over.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        over.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if stage.GetPrimAtPath(path).HasAttribute("primvars:normals"):
            primvar = UsdGeom.PrimvarsAPI(over.GetPrim()).CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
            primvar.Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
            primvar.BlockIndices()
        smooth_rows.append({"prim": path, "corners": int(len(indices)), "faceted_before": round(before, 4)})

    uv_rows = []
    kinds = set(settings.get("uv_detail_kinds", []))
    for row in boxes.itertuples(index=False):
        if details.get(row.family, "") not in kinds:
            continue
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(row.prim))
        points, counts, indices = mesh_arrays(mesh)
        if len(counts) == 0:
            continue
        st = box_uvs(_world(mesh, points), counts, indices, float(settings["uv_tile_m"]))
        primvar = UsdGeom.PrimvarsAPI(out.OverridePrim(row.prim)).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        set_indexed(primvar, st)
        uv_rows.append({"prim": row.prim, "family": row.family, "corners": int(len(indices)), "st_abs_max": round(float(np.abs(st).max()), 3)})

    out.GetRootLayer().Save()
    unresolved = [r for r in pair_records if r["rule"] == "unresolved"]
    return {
        "candidate": str(candidate), "overlay": str(destination), "meshes": len(boxes),
        "pairs": pair_records, "pairs_total": len(pair_records), "pairs_unresolved": len(unresolved),
        "moved": moved_rows, "splits": split_rows, "smoothed": smooth_rows, "uv_rebuilt": uv_rows,
        "counts": {"moved": len(moved_rows), "subsets": len(split_rows), "smoothed": len(smooth_rows), "uv_rebuilt": len(uv_rows)},
    }


def resolve_settings(config: dict[str, Any], knob: Any, *, spec: Path, shading_network: Path | None, thresholds: appearance_audit.Thresholds, optical_classes: set[str], smooth_classes: set[str], label_attribute: str, measured_root: str, uv_tile_m: float) -> dict[str, Any]:
    """Resolve a target's fixes config through the caller's knob registry into the settings the program reads."""
    def value(entry: dict[str, Any]) -> float:
        return float(knob(entry["knob"], float(entry["value"]), float))

    if int(config.get("schema", 0)) != 1:
        raise ValueError(f"appearance fixes config declares schema {config.get('schema')}, expected 1")
    return {
        "spec": str(spec), "shading_network": str(shading_network) if shading_network else "", "thresholds": thresholds.__dict__,
        "optical_classes": sorted(optical_classes), "smooth_classes": sorted(smooth_classes), "label_attribute": label_attribute, "measured_root": measured_root,
        "recess_m": value(config["recess_m"]), "crease_deg": value(config["crease_deg"]), "uv_tile_m": float(uv_tile_m), "uv_detail_kinds": list(config.get("uv_detail_kinds", [])),
        "separations": [{"families": list(s["families"]), "direction": [float(v) for v in s["direction"]], "distance_m": value(s["distance_m"])} for s in config.get("separations", [])],
        "face_splits": [{k: rule[k] for k in ("class", "toward_class", "facing_subset", "other_subset")} for rule in config.get("face_splits", [])],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="composed candidate the fixes are measured on")
    parser.add_argument("--settings", type=Path, required=True, help="resolved appearance-fixes settings JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    print(f"[APPEARANCE FIXES start] stage={args.stage} recess_m={settings['recess_m']} separations={len(settings.get('separations', []))} splits={len(settings.get('face_splits', []))} smooth_classes={','.join(settings.get('smooth_classes', []))} uv_kinds={','.join(settings.get('uv_detail_kinds', []))} tile_m={settings['uv_tile_m']}", flush=True)
    result = author(args.stage, args.out, settings)
    result["elapsed_s"] = round(time.perf_counter() - started, 3)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[APPEARANCE FIXES done] meshes={result['meshes']} pairs={result['pairs_total']} unresolved={result['pairs_unresolved']} moved={result['counts']['moved']} subsets={result['counts']['subsets']} smoothed={result['counts']['smoothed']} uv_rebuilt={result['counts']['uv_rebuilt']} elapsed_s={result['elapsed_s']} overlay={args.out}", flush=True)
    return 0 if result["pairs_unresolved"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
