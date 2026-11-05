"""Author a target's flight-geometry parts into the component-subtree overlay: split claimed meshes into their connected pieces, rescale components to published dimensions about their mounts, retire parts the flight design replaces, and add parametric parts with their labels and appearance bindings.

The program measures the rebuilt hierarchy as consumers compose it (source reference plus the segment and subtree
overlays) and writes its opinions into the subtree overlay itself, so every downstream stage that composes that
overlay sees the same flight geometry without a new layer to thread through. Every value it applies comes from the
target's parametric_parts config, which gives each number a basis, and every authored prim records the rule that
produced it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from dtlib import appearance_spec, scene
from programs import appearance_fixes, scene_compose, semantics

RULE_ATTRIBUTE = "parametric:rule"
SOURCE_PATH_ATTRIBUTES = ("segment:sourcePath", "component:sourcePath")
GROUP_ATTRIBUTE = "appearance:group"
RETIRED_ATTRIBUTE = "component:retired"
PIVOT_OP = "xformOp:translate:flightPivot"
SCALE_OP = "xformOp:scale:flight"
FIT_OP = "xformOp:translate:crossFit"
TARGET_PRIM = "/World/Target"


def under(path: str, prefixes: tuple[str, ...] | set[str]) -> bool:
    """True when path is one of the prefixes or lies beneath one."""
    return any(path == prefix or path.startswith(prefix + "/") for prefix in prefixes)


def pieces(points: np.ndarray, counts: np.ndarray, indices: np.ndarray, weld_m: float) -> np.ndarray:
    """Connected-piece label per face, with points closer than the weld distance joined."""
    key, inverse = np.unique(np.round(points / weld_m).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    face_of_corner = np.repeat(np.arange(len(counts)), counts)
    corner = inverse[indices]
    nxt = np.roll(corner, -1)
    last = np.r_[starts[1:], len(indices)] - 1
    nxt[last] = corner[starts]
    graph = coo_matrix((np.ones(len(corner)), (corner, nxt)), shape=(len(key), len(key)))
    _, labels = connected_components(graph, directed=False)
    face_label = np.full(len(counts), -1)
    face_label[face_of_corner] = labels[corner]
    return face_label


def piece_stats(world: np.ndarray, counts: np.ndarray, indices: np.ndarray, labels: np.ndarray) -> list[dict[str, Any]]:
    """Faces, bounds, volume and flatness of every connected piece."""
    face_of_corner = np.repeat(np.arange(len(counts)), counts)
    rows = []
    for label in np.unique(labels):
        corners = indices[np.isin(face_of_corner, np.nonzero(labels == label)[0])]
        box = world[np.unique(corners)]
        low, high = box.min(axis=0), box.max(axis=0)
        span = high - low
        ordered = np.sort(span)
        rows.append({"label": int(label), "faces": int((labels == label).sum()), "centre": ((low + high) / 2).tolist(), "span": span.tolist(), "volume": float(np.prod(span)), "flatness": float(ordered[0] / max(ordered[-1], 1e-12))})
    return rows


def choose(stats: list[dict[str, Any]], pick: str, taken: set[int], kept: dict[str, Any] | None) -> dict[str, Any]:
    """The piece a pick rule names among the pieces not yet taken."""
    free = [row for row in stats if row["label"] not in taken]
    if not free:
        raise RuntimeError(f"pick {pick} finds no piece left")
    if pick == "largest":
        return max(free, key=lambda row: row["faces"])
    if pick == "largest_volume":
        return max(free, key=lambda row: row["volume"])
    if pick == "flattest":
        return min(free, key=lambda row: row["flatness"])
    if pick == "farthest_from_kept":
        if kept is None:
            raise RuntimeError("farthest_from_kept needs a kept piece")
        return max(free, key=lambda row: float(np.linalg.norm(np.subtract(row["centre"], kept["centre"]))))
    raise ValueError(f"unknown pick rule {pick}")


def subset_topology(counts: np.ndarray, indices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face counts, face-vertex indices and face-varying slots of the chosen faces, in their original order."""
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    slots = np.concatenate([np.arange(starts[f], starts[f] + counts[f]) for f in faces]) if len(faces) else np.zeros(0, dtype=np.int64)
    return counts[faces], indices[slots], slots


def primvar_payload(prim: Usd.Prim, name: str) -> tuple[np.ndarray, str] | None:
    """A primvar's flattened values and interpolation, or None when absent."""
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(name)
    if not primvar or not primvar.HasValue():
        return None
    return np.asarray(primvar.ComputeFlattened(), dtype=np.float64), primvar.GetInterpolation()


def box_mesh(size: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """A box centred on the origin with its six faces as named face groups."""
    hx, hy, hz = (0.5 * s for s in size)
    points = np.array([(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], dtype=np.float64)
    faces = {"-x": (0, 1, 3, 2), "+x": (4, 6, 7, 5), "-y": (0, 4, 5, 1), "+y": (2, 3, 7, 6), "-z": (0, 2, 6, 4), "+z": (1, 5, 7, 3)}
    counts = np.full(6, 4)
    indices = np.array([i for quad in faces.values() for i in quad])
    return points, counts, indices, {name: np.array([k]) for k, name in enumerate(faces)}


def disc_mesh(radius: float, thickness: float, segments: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """A closed thin disc about +Z with its two faces and rim as face groups."""
    angles = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    top = np.c_[ring, np.full(segments, thickness / 2)]
    bottom = np.c_[ring, np.full(segments, -thickness / 2)]
    points = np.vstack([top, bottom, [(0, 0, thickness / 2), (0, 0, -thickness / 2)]])
    ct, cb = 2 * segments, 2 * segments + 1
    faces, groups = [], {"+z": [], "-z": [], "rim": []}
    for k in range(segments):
        n = (k + 1) % segments
        groups["+z"].append(len(faces))
        faces.append((ct, k, n))
        groups["-z"].append(len(faces))
        faces.append((cb, segments + n, segments + k))
        groups["rim"].append(len(faces))
        faces.append((k, segments + k, segments + n, n))
    counts = np.array([len(f) for f in faces])
    return points, counts, np.array([i for f in faces for i in f]), {k: np.array(v) for k, v in groups.items()}


def cross_field(world: np.ndarray, *, axis: int, sign: float, interface: float, centre: np.ndarray, factor: float, taper: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A radial scale about the length axis: identity on the interface side, easing over the taper to the factor beyond it; returns the moved points, the scale and its axial derivative per point."""
    cross = [i for i in range(3) if i != axis]
    u = sign * (world[:, axis] - interface)
    t = np.clip(u / taper, 0.0, 1.0) if taper > 0 else (u > 0).astype(float)
    ease = t * t * (3.0 - 2.0 * t)
    scale = 1.0 + (factor - 1.0) * ease
    slope = np.where((u > 0) & (u < taper), (factor - 1.0) * 6.0 * t * (1.0 - t) / taper, 0.0) * sign if taper > 0 else np.zeros(len(world))
    moved = world.copy()
    for index, c in enumerate(cross):
        moved[:, c] = centre[index] + scale * (world[:, c] - centre[index])
    return moved, scale, slope


def cross_field_normals(normals: np.ndarray, world: np.ndarray, scale: np.ndarray, slope: np.ndarray, *, axis: int, centre: np.ndarray) -> np.ndarray:
    """World normals carried through the field by its inverse Jacobian, one row per normal with the field sampled at that normal's point."""
    cross = [i for i in range(3) if i != axis]
    out = normals.copy()
    gradients = [slope * (world[:, c] - centre[index]) for index, c in enumerate(cross)]
    out[:, axis] = normals[:, axis] - sum(g * normals[:, c] for g, c in zip(gradients, cross, strict=True)) / scale
    for c in cross:
        out[:, c] = normals[:, c] / scale
    return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)


def frame_matrix(origin: np.ndarray, x_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    """A 4x4 row-vector transform whose local X and Z map to the given world directions."""
    z = z_axis / np.linalg.norm(z_axis)
    x = x_axis - np.dot(x_axis, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    matrix = np.eye(4)
    matrix[0, :3], matrix[1, :3], matrix[2, :3], matrix[3, :3] = x, y, z, origin
    return matrix


class Builder:
    """The composed measurement stage and the overlay layer the rules write into."""

    def __init__(self, root: Path, overlay: Path, config: dict[str, Any], spec: dict[str, Any], *, source: Path, label_attribute: str, label_instance: str, group2_attribute: str, measured_root: str, uv_tile_m: float) -> None:
        self.stage = Usd.Stage.Open(str(root))
        if self.stage is None:
            raise RuntimeError(f"measurement stage did not open: {root}")
        self.source = Usd.Stage.Open(str(source))
        if self.source is None:
            raise RuntimeError(f"source stage did not open: {source}")
        self.layer = Sdf.Layer.FindOrOpen(str(overlay))
        if self.layer is None:
            raise RuntimeError(f"subtree overlay did not open: {overlay}")
        self.out = Usd.Stage.Open(self.layer)
        self.out.SetEditTarget(Usd.EditTarget(self.layer))
        self.config, self.spec, self.lookup = config, spec, appearance_spec.bindings(spec)
        self.labels = {"label_attribute": label_attribute, "label_instance": label_instance, "group2_attribute": group2_attribute}
        self.measured_root, self.uv_tile_m = measured_root, uv_tile_m
        self.cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        self.rows: list[dict[str, Any]] = []

    def world_box(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        # the rules edit the layer this stage composes, so a cached bound can predate a split or rescale
        self.cache.Clear()
        box = self.cache.ComputeWorldBound(self.stage.GetPrimAtPath(path)).ComputeAlignedRange()
        if box.IsEmpty():
            raise RuntimeError(f"no bounds at {path}")
        return np.array(box.GetMin()), np.array(box.GetMax())

    def members(self, material: str) -> list[Usd.Prim]:
        """Claimed Geom prims whose source mesh binds the named material leaf, read through the wrapper's recorded source path as composition reads it."""
        found = []
        for prim in self.stage.Traverse():
            if prim.GetName() != "Geom" or not UsdGeom.Mesh(prim):
                continue
            wrapper = prim.GetParent()
            source_path = next((wrapper.GetAttribute(name).Get() for name in SOURCE_PATH_ATTRIBUTES if wrapper.GetAttribute(name) and wrapper.GetAttribute(name).Get()), None)
            if not source_path:
                continue
            bound = UsdShade.MaterialBindingAPI(self.source.GetPrimAtPath(source_path)).GetDirectBinding().GetMaterialPath()
            if not bound.isEmpty and bound.name == material:
                found.append(prim)
        return found

    def bind(self, prim: Usd.Prim, semantic_class: str, group: str) -> str:
        family = appearance_spec.family_for(self.lookup, semantic_class, group)
        if not family:
            raise RuntimeError(f"no appearance binding resolves {semantic_class}/{group}")
        UsdShade.MaterialBindingAPI.Apply(prim)
        prim.CreateRelationship("material:binding").SetTargets([Sdf.Path(f"{self.measured_root}/{family}")])
        prim.CreateAttribute(GROUP_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(group)
        return family

    def group(self, path: str, semantic_class: str) -> Usd.Prim:
        prim = self.out.GetPrimAtPath(path)
        if not prim or not prim.IsDefined():
            prim = UsdGeom.Xform.Define(self.out, path).GetPrim()
            semantics.author_labels(prim, semantic_class, **self.labels)
        return prim

    def mesh(self, path: str, semantic_class: str, rule: str, world_points: np.ndarray, counts: np.ndarray, indices: np.ndarray, *, normals: np.ndarray | None = None, st: tuple[np.ndarray, str] | None = None, group: str = "*", face_groups: dict[str, tuple[np.ndarray, str]] | None = None) -> dict[str, Any]:
        """Define an authored mesh in world space under a group with identity transform, labelled, bound and recorded."""
        mesh = UsdGeom.Mesh.Define(self.out, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(world_points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts.astype(np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get()))
        corner_normals = normals if normals is not None else appearance_fixes.smooth_corner_normals(world_points, counts, indices, float(self.config.get("crease_deg", {}).get("value", 30.0)))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(corner_normals.astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        values, interpolation = st if st is not None else (appearance_fixes.box_uvs(world_points, counts, indices, self.uv_tile_m), UsdGeom.Tokens.faceVarying)
        appearance_fixes.set_indexed(UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation), values)
        semantics.author_labels(mesh.GetPrim(), semantic_class, **self.labels)
        mesh.GetPrim().CreateAttribute(RULE_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(rule)
        families = {"*": self.bind(mesh.GetPrim(), semantic_class, group)}
        if face_groups:
            UsdGeom.Subset.SetFamilyType(mesh, "materialBind", UsdGeom.Tokens.partition)
            for name, (faces, subset_group) in face_groups.items():
                subset = UsdGeom.Subset.Define(self.out, f"{path}/{name}")
                subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
                subset.CreateFamilyNameAttr("materialBind")
                subset.CreateIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32)))
                families[name] = self.bind(subset.GetPrim(), semantic_class, subset_group)
        low, high = world_points.min(axis=0), world_points.max(axis=0)
        row = {"prim": path, "class": semantic_class, "rule": rule, "faces": int(len(counts)), "extent_m": (high - low).round(4).tolist(), "centre_m": ((low + high) / 2).round(4).tolist(), "families": families}
        self.rows.append(row)
        return row

    def world_of(self, prim: Usd.Prim) -> np.ndarray:
        mesh = UsdGeom.Mesh(prim)
        points, _, _ = appearance_fixes.mesh_arrays(mesh)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        return (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]

    def relabel(self, geom: Usd.Prim, semantic_class: str) -> None:
        for prim in (self.out.GetPrimAtPath(geom.GetPath()), self.out.GetPrimAtPath(geom.GetPath().GetParentPath())):
            semantics.author_labels(prim, semantic_class, **self.labels)

    def split(self, rule: dict[str, Any]) -> None:
        members = self.members(rule["material"])
        if len(members) != 1:
            raise RuntimeError(f"split on {rule['material']} expects one claimed member, found {len(members)}")
        geom = members[0]
        mesh = UsdGeom.Mesh(geom)
        points, counts, indices = appearance_fixes.mesh_arrays(mesh)
        world = self.world_of(geom)
        labels = pieces(world, counts, indices, float(rule.get("weld_m", 1e-4)))
        stats = piece_stats(world, counts, indices, labels)
        taken: set[int] = set()
        kept = choose(stats, rule["keep"], taken, None)
        taken.add(kept["label"])
        for index, piece in enumerate(rule["pieces"]):
            chosen = [row for row in stats if row["label"] not in taken] if piece["pick"] == "rest" else [choose(stats, piece["pick"], taken, kept)]
            faces = np.nonzero(np.isin(labels, [row["label"] for row in chosen]))[0]
            taken.update(row["label"] for row in chosen)
            self.group(piece["group"], piece["class"])
            self.piece_mesh(geom, world, counts, indices, faces, f"{piece['group']}/{piece['prefix']}_{index:03d}", piece["class"], f"split:{rule['material']}:{piece['pick']}", piece.get("appearance_group", "*"))
        # with keep_rest the claim keeps every piece no rule assigned, not only the one it was ranked by
        assigned = taken - {kept["label"]}
        keep_faces = np.nonzero(~np.isin(labels, list(assigned)))[0] if rule.get("keep_rest") else np.nonzero(labels == kept["label"])[0]
        self.keep_only(geom, points, counts, indices, keep_faces, f"split:{rule['material']}:keep:{rule['keep']}")
        if rule.get("keep_class"):
            self.relabel(geom, rule["keep_class"])
        self.rows.append({"prim": str(geom.GetPath()), "class": rule.get("keep_class", ""), "rule": f"split:{rule['material']}:keep", "faces": int(len(keep_faces)), "pieces": stats})

    def piece_mesh(self, geom: Usd.Prim, world: np.ndarray, counts: np.ndarray, indices: np.ndarray, faces: np.ndarray, path: str, semantic_class: str, rule: str, appearance_group: str) -> dict[str, Any]:
        """Author the chosen faces of a claimed mesh as their own world-space mesh, carrying their normals and UVs."""
        mesh = UsdGeom.Mesh(geom)
        normals = np.asarray(mesh.GetNormalsAttr().Get() or [], dtype=np.float64)
        st = primvar_payload(geom, "st")
        matrix = np.asarray(UsdGeom.Xformable(geom).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        normal_matrix = np.linalg.inv(matrix[:3, :3]).T
        sub_counts, sub_indices, slots = subset_topology(counts, indices, faces)
        used, remapped = np.unique(sub_indices, return_inverse=True)
        piece_normals = None
        if len(normals) == len(indices) and mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            rotated = normals[slots] @ normal_matrix
            piece_normals = rotated / np.clip(np.linalg.norm(rotated, axis=1, keepdims=True), 1e-12, None)
        piece_st = (st[0][slots], st[1]) if st is not None and st[1] == UsdGeom.Tokens.faceVarying else None
        return self.mesh(path, semantic_class, rule, world[used], sub_counts, remapped.ravel(), normals=piece_normals, st=piece_st, group=appearance_group)

    def keep_only(self, geom: Usd.Prim, points: np.ndarray, counts: np.ndarray, indices: np.ndarray, keep_faces: np.ndarray, rule: str) -> None:
        """Override a claimed mesh to the faces it keeps, with its extent, normals and UVs following them."""
        mesh = UsdGeom.Mesh(geom)
        normals = np.asarray(mesh.GetNormalsAttr().Get() or [], dtype=np.float64)
        st = primvar_payload(geom, "st")
        keep_counts, keep_indices, keep_slots = subset_topology(counts, indices, keep_faces)
        over = UsdGeom.Mesh(self.out.OverridePrim(geom.GetPath()))
        over.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(keep_counts.astype(np.int32)))
        over.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(keep_indices.astype(np.int32)))
        # the source's authored extent still spans the pieces split away; bounds read it, so it follows the kept faces
        over.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray.FromNumpy(points[np.unique(keep_indices)].astype(np.float32))))
        if len(normals) == len(indices):
            over.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals[keep_slots].astype(np.float32)))
        if st is not None and st[1] == UsdGeom.Tokens.faceVarying:
            primvar = UsdGeom.PrimvarsAPI(over.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            appearance_fixes.set_indexed(primvar, st[0][keep_slots])
        over.GetPrim().CreateAttribute(RULE_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(rule)

    def region_split(self, rule: dict[str, Any]) -> list[str]:
        """Move every connected piece of the named materials whose centre lies inside a region to a new group and class, retiring a claim left with no piece."""
        region = rule["region"]
        axis = int(region["axis"])
        others = [a for a in range(3) if a != axis]
        low, high = self.world_box(region["bounds_of"])
        axial_low = float(low[axis])
        axial_high = float(self.world_box(region["axial_to"])[0][axis]) if region.get("axial_to") else float(high[axis])
        centre = ((low + high) / 2)[others]
        breadth = float(np.min((high - low)[others]))
        radius = 0.5 * breadth * float(region.get("radius_fraction", 1.0))
        # a piece's width across the axis, as a fraction of the region's own, separates hardware on the axis from rings at the wall
        across_low, across_high = (float(v) for v in region.get("across_fraction", [0.0, float("inf")]))
        retired: list[str] = []
        moved = 0
        for material in rule["materials"]:
            for geom in self.members(material):
                points, counts, indices = appearance_fixes.mesh_arrays(UsdGeom.Mesh(geom))
                world = self.world_of(geom)
                labels = pieces(world, counts, indices, float(rule.get("weld_m", 1e-4)))
                stats = piece_stats(world, counts, indices, labels)
                inside = [
                    row for row in stats
                    if axial_low <= row["centre"][axis] <= axial_high and float(np.linalg.norm(np.asarray(row["centre"])[others] - centre)) <= radius
                    and across_low * breadth <= float(np.max(np.asarray(row["span"])[others])) <= across_high * breadth
                ]
                row = {"prim": str(geom.GetPath()), "class": rule["class"], "rule": f"region:{material}:keep", "pieces": len(stats), "pieces_inside": len(inside), "region": {"axis": axis, "axial_m": [round(axial_low, 4), round(axial_high, 4)], "centre_m": centre.round(4).tolist(), "radius_m": round(radius, 4), "across_m": [round(across_low * breadth, 4), round(min(across_high * breadth, 1e9), 4)]}}
                if inside:
                    faces = np.nonzero(np.isin(labels, [piece["label"] for piece in inside]))[0]
                    self.group(rule["group"], rule["class"])
                    self.piece_mesh(geom, world, counts, indices, faces, f"{rule['group']}/{rule['prefix']}_{moved:03d}", rule["class"], f"region:{material}", rule.get("appearance_group", "*"))
                    moved += 1
                    keep_faces = np.nonzero(~np.isin(labels, [piece["label"] for piece in inside]))[0]
                    if len(keep_faces):
                        self.keep_only(geom, points, counts, indices, keep_faces, f"region:{material}:keep")
                    else:
                        # every piece left the claim, so the wrapper retires as a replaced part does
                        wrapper = self.out.OverridePrim(geom.GetPath().GetParentPath())
                        wrapper.CreateAttribute(RETIRED_ATTRIBUTE, Sdf.ValueTypeNames.Bool).Set(True)
                        wrapper.CreateAttribute(RULE_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(f"retired:region:{material}")
                        retired.append(str(wrapper.GetPath()))
                    row["faces_kept"] = int(len(keep_faces))
                self.rows.append(row)
        if not moved:
            raise RuntimeError(f"region split to {rule['class']} moved no piece of {rule['materials']}; the region or the materials are wrong")
        return retired

    def pivot(self, spec: dict[str, Any]) -> np.ndarray:
        low, high = self.world_box(spec["prim"])
        if spec["point"] == "centre":
            return (low + high) / 2
        if spec["point"] == "nearest_to":
            other_low, other_high = self.world_box(spec["of"])
            target = (other_low + other_high) / 2
            return np.clip(target, low, high)
        raise ValueError(f"unknown pivot point {spec['point']}")

    def rescale(self, rule: dict[str, Any], target_m: float) -> None:
        low, high = self.world_box(rule["measure"]["prim"])
        measured = float(np.sort(high - low)[::-1][int(rule["measure"]["axis_rank"])])
        factor = target_m / measured
        pivot = self.pivot(rule["pivot"])
        for path in rule["prims"]:
            prim = self.out.OverridePrim(path)
            existing = [op for op in (UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).GetXformOpOrderAttr().Get() or []) if op not in (PIVOT_OP, SCALE_OP, f"!invert!{PIVOT_OP}")]
            prim.CreateAttribute(PIVOT_OP, Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*pivot.tolist()))
            prim.CreateAttribute(SCALE_OP, Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(factor, factor, factor))
            prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(Vt.TokenArray([PIVOT_OP, SCALE_OP, f"!invert!{PIVOT_OP}", *existing]))
            prim.CreateAttribute(RULE_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(f"rescale:{rule['measure']['prim']}:{target_m}")
        self.rows.append({"prim": ",".join(rule["prims"]), "rule": "rescale", "measured_m": round(measured, 4), "target_m": target_m, "factor": round(factor, 6), "pivot_m": pivot.round(4).tolist()})

    def live_meshes(self, root: str, skip: tuple[str, ...]) -> list[tuple[Usd.Prim, np.ndarray]]:
        """Meshes the final composition keeps active, in world space: scene_compose deactivates every claimed source copy and every retired wrapper, so neither is measured or moved here."""
        source_root = str(self.source.GetDefaultPrim().GetPath())
        claimed: set[str] = set()
        retired: list[str] = []
        for prim in self.stage.Traverse():
            for name in SOURCE_PATH_ATTRIBUTES:
                attribute = prim.GetAttribute(name)
                if attribute and attribute.Get():
                    claimed.add(scene_compose.composed_path(str(attribute.Get()), source_root, TARGET_PRIM))
            flag = prim.GetAttribute(RETIRED_ATTRIBUTE)
            if flag and flag.Get():
                retired.append(str(prim.GetPath()))
        left_out = (*skip, *retired)
        meshes = []
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(root)):
            path = str(prim.GetPath())
            if not UsdGeom.Mesh(prim) or under(path, left_out) or under(path, claimed):
                continue
            world = self.world_of(prim)
            if len(world):
                meshes.append((prim, world))
        return meshes

    def cross_fit(self, rule: dict[str, Any], target_m: float) -> None:
        """Bring the cross-section beyond a mount interface to a published width with a continuous radial field, carrying normals and extents, and move rigid parts with the field at their centre."""
        axis, sign = int(rule["axis"]), float(rule["interface"]["side"])
        cross = [i for i in range(3) if i != axis]
        low, high = self.world_box(rule["interface"]["prim"])
        interface = float(high[axis] if sign > 0 else low[axis])
        centre = ((low + high) / 2)[cross]
        meshes = self.live_meshes(rule["root"], tuple(rule.get("exclude", [])) + tuple(rule.get("rigid", [])))
        half = target_m / 2.0
        beyond = np.concatenate([world[sign * (world[:, axis] - interface) > 0] for _, world in meshes])
        radial = np.max(np.abs(beyond[:, cross] - centre), axis=1) if len(beyond) else np.zeros(0)
        before = float(radial.max()) if len(radial) else 0.0
        row = {"prim": rule["root"], "rule": f"fit:{rule['name']}", "target_m": target_m, "interface_m": round(interface, 4), "centre_m": centre.round(4).tolist(), "half_before_m": round(before, 4)}
        if before <= half:
            self.rows.append({**row, "factor": 1.0, "meshes": 0, "note": "the cross-section beyond the interface already fits"})
            return
        factor = half / before
        taper = float(np.min(sign * (beyond[radial > half][:, axis] - interface)))
        moved_vertices, largest = 0, 0.0
        for prim, world in meshes:
            moved, scale, slope = cross_field(world, axis=axis, sign=sign, interface=interface, centre=centre, factor=factor, taper=taper)
            shift = np.linalg.norm(moved - world, axis=1)
            if not (shift > 0).any():
                continue
            mesh = UsdGeom.Mesh(prim)
            matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
            local = (np.c_[moved, np.ones(len(moved))] @ np.linalg.inv(matrix))[:, :3]
            over = UsdGeom.Mesh(self.out.OverridePrim(prim.GetPath()))
            over.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
            over.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(over.GetPointsAttr().Get()))
            normals = np.asarray(mesh.GetNormalsAttr().Get() or [], dtype=np.float64)
            if len(normals):
                _, _, indices = appearance_fixes.mesh_arrays(mesh)
                vertex_of = indices if mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying else np.arange(len(world))
                if len(vertex_of) != len(normals):
                    raise RuntimeError(f"{prim.GetPath()} has {len(normals)} normals for {len(vertex_of)} {mesh.GetNormalsInterpolation()} slots")
                linear = matrix[:3, :3]
                world_normals = normals @ np.linalg.inv(linear).T
                carried = cross_field_normals(world_normals, world[vertex_of], scale[vertex_of], slope[vertex_of], axis=axis, centre=centre)
                over.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((carried @ linear.T).astype(np.float32)))
                over.SetNormalsInterpolation(mesh.GetNormalsInterpolation())
            over.GetPrim().CreateAttribute(RULE_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(f"fit:{rule['name']}")
            moved_vertices += int((shift > 0).sum())
            largest = max(largest, float(shift.max()))
        rigid = []
        for path in rule.get("rigid", []):
            box_low, box_high = self.world_box(path)
            point = ((box_low + box_high) / 2)[None, :]
            moved, _, _ = cross_field(point, axis=axis, sign=sign, interface=interface, centre=centre, factor=factor, taper=taper)
            prim = self.stage.GetPrimAtPath(path)
            parent = np.asarray(UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64) if prim.GetParent().IsA(UsdGeom.Xformable) else np.eye(4)
            delta = (moved - point)[0] @ np.linalg.inv(parent[:3, :3])
            over = self.out.OverridePrim(path)
            existing = [op for op in (UsdGeom.Xformable(prim).GetXformOpOrderAttr().Get() or []) if op != FIT_OP]
            over.CreateAttribute(FIT_OP, Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*delta.tolist()))
            over.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(Vt.TokenArray([FIT_OP, *existing]))
            over.CreateAttribute(RULE_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(f"fit:{rule['name']}:rigid")
            rigid.append({"prim": path, "moved_m": delta.round(4).tolist()})
        self.rows.append({**row, "factor": round(factor, 6), "taper_m": round(taper, 4), "half_after_m": round(before * factor, 4), "meshes": len(meshes), "vertices_moved": moved_vertices, "max_displacement_m": round(largest, 4), "rigid": rigid})

    def retire(self, semantic_class: str, reason: str) -> list[str]:
        retired = []
        for prim in self.stage.Traverse():
            label = prim.GetAttribute(self.labels["label_attribute"])
            if prim.GetName() == "Geom" and label and label.Get() == semantic_class and not prim.GetAttribute(RULE_ATTRIBUTE):
                wrapper = self.out.OverridePrim(prim.GetPath().GetParentPath())
                wrapper.CreateAttribute(RETIRED_ATTRIBUTE, Sdf.ValueTypeNames.Bool).Set(True)
                wrapper.CreateAttribute(RULE_ATTRIBUTE, Sdf.ValueTypeNames.String).Set(f"retired:{reason}")
                retired.append(str(wrapper.GetPath()))
        return retired


def author(root: Path, overlay: Path, settings: dict[str, Any], *, source: Path) -> dict[str, Any]:
    """Apply every rule of the resolved settings and return what was authored."""
    config = settings["config"]
    builder = Builder(root, overlay, config, appearance_spec.load(Path(settings["spec"])), source=source, label_attribute=settings["label_attribute"], label_instance=settings["label_instance"], group2_attribute=settings["group2_attribute"], measured_root=settings["measured_root"], uv_tile_m=settings["uv_tile_m"])
    for rule in config.get("splits", []):
        builder.split(rule)
    retired: list[str] = []
    for rule in config.get("region_splits", []):
        retired += builder.region_split(rule)
    for rule in config.get("replacements", []):
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for prim in builder.stage.Traverse():
            label = prim.GetAttribute(settings["label_attribute"])
            if prim.GetName() == "Geom" and label and label.Get() == rule["retire_class"]:
                box_low, box_high = builder.world_box(str(prim.GetPath()))
                low, high = np.minimum(low, box_low), np.maximum(high, box_high)
        if not np.isfinite(low).all():
            raise RuntimeError(f"replacement finds no {rule['retire_class']} prims to replace")
        retired += builder.retire(rule["retire_class"], rule["note"])
        span = high - low
        normal_axis, width_axis = int(rule["normal_axis"]), int(rule["width_axis"])
        height_axis = 3 - normal_axis - width_axis
        width = settings["values"][rule["width_m"]["knob"]]
        panels = int(rule["panels"])
        thickness = settings["values"][rule["thickness_m"]["knob"]]
        panel_width = width / panels
        centre = (low + high) / 2
        builder.group(rule["group"], rule["class"])
        sun = np.zeros(3)
        sun[normal_axis] = float(rule["sun_side_sign"])
        for index in range(panels):
            size = np.zeros(3)
            size[normal_axis], size[height_axis], size[width_axis] = thickness, span[height_axis], panel_width - settings["values"][rule["gap_m"]["knob"]]
            points, counts, indices, groups = box_mesh(tuple(size))
            offset = centre.copy()
            offset[width_axis] += (index - (panels - 1) / 2) * panel_width
            sun_face = f"{'+' if sun[normal_axis] > 0 else '-'}{'xyz'[normal_axis]}"
            back_face = f"{'-' if sun[normal_axis] > 0 else '+'}{'xyz'[normal_axis]}"
            edges = np.concatenate([faces for name, faces in groups.items() if name not in (sun_face, back_face)])
            fixed = abs(index - (panels - 1) / 2) < int(rule["fixed"]) / 2
            builder.mesh(f"{rule['group']}/{rule['prefix']}_{index:03d}", rule["class"], f"replace:{rule['retire_class']}:{'fixed' if fixed else 'deployed'}", points + offset, counts, indices, group="*",
                         face_groups={"cells": (groups[sun_face], "*"), "panel_back": (groups[back_face], "panel_back"), "panel_frame": (edges, "panel_frame")})
    # the fit runs before the parts so a part anchored on a fitted face lands on it
    for rule in config.get("cross_section_fits", []):
        builder.cross_fit(rule, settings["values"][rule["target_m"]["knob"]])
    for part in config.get("parts", []):
        anchor_low, anchor_high = builder.world_box(part["anchor"]["prim"])
        axis = int(part["anchor"]["axis"])
        sign = float(part["anchor"]["side"])
        position = (anchor_low + anchor_high) / 2
        position[axis] = anchor_high[axis] if sign > 0 else anchor_low[axis]
        position = position + np.asarray(part.get("offset_m", [0.0, 0.0, 0.0]), dtype=float)
        builder.group(part["group"], part["class"])
        if part["shape"] == "disc":
            radius = settings["values"][part["radius_m"]["knob"]] if isinstance(part["radius_m"], dict) and "knob" in part["radius_m"] else 0.5 * float(np.sort(anchor_high - anchor_low)[int(part["radius_m"]["from_anchor_rank"])]) * float(part["radius_m"].get("fraction", 1.0))
            points, counts, indices, _ = disc_mesh(radius, settings["values"][part["thickness_m"]["knob"]], int(part.get("segments", 48)))
            hinge = np.zeros(3)
            hinge[axis] = sign
            open_deg = settings["values"][part["open_deg"]["knob"]]
            lateral = np.zeros(3)
            lateral[int(part["hinge_axis"])] = 1.0
            rotation = np.asarray(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*lateral), open_deg)).ExtractRotationMatrix())
            frame = frame_matrix(np.zeros(3), lateral, hinge)
            local = points @ frame[:3, :3]
            hinge_edge = np.zeros(3)
            hinge_edge[int(part["hinge_side_axis"])] = radius * float(part["hinge_side_sign"])
            world_points = (local - hinge_edge) @ rotation + hinge_edge + position
            builder.mesh(f"{part['group']}/{part['prefix']}_000", part["class"], f"part:{part['name']}", world_points, counts, indices, group=part.get("appearance_group", "*"))
        elif part["shape"] == "box_array":
            size = tuple(settings["values"][k["knob"]] for k in part["size_m"])
            for index, local_offset in enumerate(part["offsets_m"]):
                points, counts, indices, _ = box_mesh(size)
                builder.mesh(f"{part['group']}/{part['prefix']}_{index:03d}", part["class"], f"part:{part['name']}", points + position + np.asarray(local_offset, dtype=float), counts, indices, group=part.get("appearance_group", "*"))
        else:
            raise ValueError(f"unknown part shape {part['shape']}")
    for rule in config.get("rescales", []):
        builder.rescale(rule, settings["values"][rule["target_m"]["knob"]])
    builder.layer.Save()
    return {"overlay": str(overlay), "authored": builder.rows, "retired": retired, "counts": {"authored_meshes": sum(1 for r in builder.rows if r["rule"].startswith(("split:", "replace:", "part:", "region:")) and not r["rule"].endswith(":keep")), "retired": len(retired), "rescales": sum(1 for r in builder.rows if r["rule"] == "rescale"), "fits": sum(1 for r in builder.rows if r["rule"].startswith("fit:"))}}


def resolve_settings(config: dict[str, Any], knob: Any, *, spec: Path, label_attribute: str, label_instance: str, group2_attribute: str, measured_root: str, uv_tile_m: float) -> dict[str, Any]:
    """Resolve every knobbed value in a target's parametric_parts config through the caller's registry."""
    if int(config.get("schema", 0)) != 1:
        raise ValueError(f"parametric_parts config declares schema {config.get('schema')}, expected 1")
    values: dict[str, float] = {}
    defaults: dict[str, set[float]] = {}

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if "knob" in node and "value" in node:
                # a knob shared by several rules is registered once and must declare one default
                defaults.setdefault(node["knob"], set()).add(float(node["value"]))
                if len(defaults[node["knob"]]) > 1:
                    raise ValueError(f"knob {node['knob']} declares different defaults {sorted(defaults[node['knob']])} in the parametric_parts config")
                if node["knob"] not in values:
                    values[node["knob"]] = float(knob(node["knob"], float(node["value"]), float))
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(config)
    return {"config": config, "values": values, "spec": str(spec), "label_attribute": label_attribute, "label_instance": label_instance, "group2_attribute": group2_attribute, "measured_root": measured_root, "uv_tile_m": float(uv_tile_m)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="the reference stage the overlays compose over")
    parser.add_argument("--overlay", type=Path, action="append", required=True, help="overlays as consumers compose them, strongest first; the last named --edit is written")
    parser.add_argument("--edit", type=Path, required=True, help="the subtree overlay the parts are written into")
    parser.add_argument("--settings", type=Path, required=True, help="resolved parametric_parts settings JSON")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--up-axis", default="Z")
    parser.add_argument("--meters-per-unit", type=float, default=1.0)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    config = settings["config"]
    print(f"[PARAMETRIC start] edit={args.edit} splits={len(config.get('splits', []))} replacements={len(config.get('replacements', []))} fits={len(config.get('cross_section_fits', []))} parts={len(config.get('parts', []))} rescales={len(config.get('rescales', []))}", flush=True)
    root = args.report.with_name("parametric_measure_root.usda")
    scene.compose_root(root, source=args.source, sublayers=list(args.overlay), up_axis=args.up_axis, meters_per_unit=args.meters_per_unit)
    result = author(root, args.edit, settings, source=args.source)
    result["elapsed_s"] = round(time.perf_counter() - started, 3)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(f"[PARAMETRIC done] authored={result['counts']['authored_meshes']} retired={result['counts']['retired']} fits={result['counts']['fits']} rescales={result['counts']['rescales']} elapsed_s={result['elapsed_s']} report={args.report}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
