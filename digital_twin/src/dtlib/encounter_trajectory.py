"""The inspector's body-origin trajectory in a release target frame, read from the interval records of a recorded observatory encounter, with the checks that tie every frame in the chain back to what the solver recorded."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

INTERVAL_SCHEMA = "observatory-encounter-interval-v1"


def rotation(matrix: Any, what: str, tol: float = 1e-9) -> np.ndarray:
    """A proper orthonormal 3x3 rotation, refused otherwise."""
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (3, 3) or not np.isfinite(value).all() or not np.allclose(value.T @ value, np.eye(3), rtol=0, atol=tol) or abs(np.linalg.det(value) - 1) > tol:
        raise ValueError(f"{what} is not a proper orthonormal rotation")
    return value


def interval_files(directory: Path) -> list[Path]:
    """Every interval record of one encounter, without checkpoints or composition receipts."""
    files = sorted(p for p in Path(directory).glob("*.json") if not p.name.endswith(".checkpoint.json") and p.name != "native_composition.json")
    if not files:
        raise ValueError(f"no interval records under {directory}")
    return files


def read_interval(path: Path) -> dict[str, Any] | None:
    """One interval record reduced to the arrays the trajectory needs, with the digest of its bytes; None for a record of another schema."""
    raw = Path(path).read_bytes()
    record = json.loads(raw)
    if record.get("schema") != INTERVAL_SCHEMA:
        return None
    environment, state = record["environment"], record["state"]
    steps = record.get("physics_steps") or []
    geometry = environment["provenance"]["target_geometry"]
    return {
        "file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
        "branch": state["branch"], "environment_branch": state["environment_branch"], "session": environment["provenance"]["environment_provider"]["session"],
        "target_to_inertial": np.asarray(environment["target"]["body_to_inertial"], dtype=np.float64),
        "target_bounds_body_m": np.asarray(environment["target"]["bounds_body_m"], dtype=np.float64),
        "alignment": np.asarray(geometry["alignment_matrix"], dtype=np.float64),
        "geometry_bounds_m": np.asarray([geometry["minimum_m"], geometry["maximum_m"]], dtype=np.float64),
        "inspector_com_body_m": np.asarray(state["center_of_mass_body_m"], dtype=np.float64),
        "inspector_radius_about_com_m": float(state["enclosing_radius_about_com_m"]),
        "inspector_bounds_body_m": np.asarray(state["body_bounds_m"], dtype=np.float64),
        "qualification": state.get("qualification", ""), "policy_access": state.get("policy_access", ""),
        "et": np.asarray([s["et"] for s in steps], dtype=np.float64),
        "step_id": np.asarray([s["step_id"] for s in steps], dtype=np.int64),
        "phase": [s["phase"] for s in steps],
        "relative_com_m": np.asarray([s["relative_com_state"][:3] for s in steps], dtype=np.float64).reshape(-1, 3),
        "inspector_to_inertial": np.asarray([s["body_to_inertial"] for s in steps], dtype=np.float64).reshape(-1, 3, 3),
        "recorded_clearance_m": np.asarray([s["safety"]["surface_clearance_bound_m"] for s in steps], dtype=np.float64),
    }


def read_intervals(directory: Path, workers: int) -> list[dict[str, Any]]:
    """Every interval record of an encounter, parsed in parallel; the records of other schemas are left out and counted."""
    files = interval_files(directory)
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
        rows = list(pool.map(read_interval, files, chunksize=max(1, len(files) // (8 * max(1, int(workers))))))
    return [row for row in rows if row is not None]


def assemble(intervals: list[dict[str, Any]], branch: str | None = None) -> dict[str, Any]:
    """One time-ordered step table for one solver branch, each step carrying the environment of the interval that integrated it."""
    branches = sorted({row["branch"] for row in intervals})
    if branch is None:
        if len(branches) != 1:
            raise ValueError(f"the records carry {len(branches)} solver branches {branches}; name the one to read")
        branch = branches[0]
    chosen = [row for row in intervals if row["branch"] == branch]
    if not chosen:
        raise ValueError(f"no interval of branch {branch}")
    for key in ("alignment", "target_bounds_body_m", "geometry_bounds_m"):
        first = chosen[0][key]
        if any(not np.array_equal(row[key], first) for row in chosen):
            raise ValueError(f"the target {key} changes between intervals of one branch")
    counts = [len(row["et"]) for row in chosen]
    index = np.repeat(np.arange(len(chosen)), counts)
    table = {
        "et": np.concatenate([row["et"] for row in chosen]),
        "step_id": np.concatenate([row["step_id"] for row in chosen]),
        "phase": np.asarray([phase for row in chosen for phase in row["phase"]]),
        "relative_com_m": np.concatenate([row["relative_com_m"] for row in chosen]),
        "inspector_to_inertial": np.concatenate([row["inspector_to_inertial"] for row in chosen]),
        "recorded_clearance_m": np.concatenate([row["recorded_clearance_m"] for row in chosen]),
        "target_to_inertial": np.stack([row["target_to_inertial"] for row in chosen])[index],
        "inspector_com_body_m": np.stack([row["inspector_com_body_m"] for row in chosen])[index],
        "inspector_radius_about_com_m": np.asarray([row["inspector_radius_about_com_m"] for row in chosen])[index],
    }
    order = np.lexsort((table["step_id"], table["et"]))
    table = {key: value[order] for key, value in table.items()}
    keep = np.ones(len(order), dtype=bool)
    same = np.flatnonzero(np.diff(table["et"]) == 0) + 1
    for i in same:
        if not np.array_equal(table["relative_com_m"][i], table["relative_com_m"][i - 1]):
            raise ValueError(f"two records give different positions at et {table['et'][i]}")
        keep[i] = False
    table = {key: value[keep] for key, value in table.items()}
    return {"branch": branch, "branches": branches, "intervals": chosen, "steps": table, "duplicates_dropped": int((~keep).sum())}


def solver_clearance(steps: dict[str, np.ndarray], target_bounds_body_m: np.ndarray, xp: Any = np) -> Any:
    """The solver's own conservative surface clearance bound per step: distance from the target box centre less both enclosing radii."""
    box = xp.asarray(target_bounds_body_m)
    center_body = box.mean(axis=0)
    target_radius = xp.linalg.norm((box[1] - box[0]) / 2)
    center = xp.einsum("nij,j->ni", xp.asarray(steps["target_to_inertial"]), center_body)
    return xp.linalg.norm(xp.asarray(steps["relative_com_m"]) - center, axis=1) - target_radius - xp.asarray(steps["inspector_radius_about_com_m"])


def body_origin_in_release_frame(steps: dict[str, np.ndarray], alignment: np.ndarray, xp: Any = np) -> Any:
    """The inspector body origin in the release target frame: remove the centre-of-mass offset, rotate into the target body frame, then undo the release-to-body alignment (USD row-vector convention, body = release @ R + t)."""
    align = np.asarray(alignment, dtype=np.float64)
    turn = rotation(align[:3, :3], "the release-to-body alignment")
    shift = xp.asarray(align[3, :3])
    offset = xp.einsum("nij,nj->ni", xp.asarray(steps["inspector_to_inertial"]), xp.asarray(steps["inspector_com_body_m"]))
    origin_inertial = xp.asarray(steps["relative_com_m"]) - offset
    origin_body = xp.einsum("nji,nj->ni", xp.asarray(steps["target_to_inertial"]), origin_inertial)
    return (origin_body - shift) @ xp.asarray(turn).T


def release_bounds_through_alignment(scene: Path, alignment: np.ndarray) -> dict[str, Any]:
    """The release scene's visible default and render mesh bounds carried into the target body frame the way the observatory describes its adapted asset: each mesh's local point box, its corners through the prim transforms and the alignment."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(scene))
    if stage is None:
        raise ValueError(f"release scene failed to open: {scene}")
    root = stage.GetDefaultPrim()
    scale = float(UsdGeom.GetStageMetersPerUnit(stage))
    cache = UsdGeom.XformCache()
    to_root = cache.GetLocalToWorldTransform(root).GetInverse()
    align = np.asarray(alignment, dtype=np.float64)
    lows, highs, meshes = [], [], 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible or imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        if not points.size:
            continue
        corners = np.asarray(list(product(*zip(points.min(axis=0), points.max(axis=0), strict=True))))
        local = np.asarray(cache.GetLocalToWorldTransform(prim) * to_root)
        in_root = (corners @ local[:3, :3] + local[3, :3]) * scale
        in_body = in_root @ align[:3, :3] + align[3, :3]
        lows.append(in_body.min(axis=0))
        highs.append(in_body.max(axis=0))
        meshes += 1
    if not meshes:
        raise ValueError(f"release scene has no visible mesh under {root.GetPath()}")
    return {"meshes": meshes, "bounds_body_m": np.asarray([np.min(lows, axis=0), np.max(highs, axis=0)]), "target_prim": str(root.GetPath()), "meters_per_unit": scale}


def gprim_local_points(prim) -> np.ndarray:
    """Points enclosing a geometry prim in its own frame: a mesh's vertices, or the corners of any other shape's computed extent."""
    from pxr import Usd, UsdGeom

    if not prim.IsA(UsdGeom.Gprim):
        raise ValueError(f"{prim.GetPath()} is {prim.GetTypeName() or 'typeless'}, not geometry")
    # a moving shape needs a deployment envelope, which a single extent cannot stand in for
    moving = [attr.GetName() for attr in prim.GetAttributes() if attr.HasAuthoredValue() and attr.ValueMightBeTimeVarying()]
    if moving:
        raise ValueError(f"{prim.GetPath()} varies in time ({', '.join(moving)}); geometry that deploys requires a deployment envelope")
    if prim.IsA(UsdGeom.Mesh):
        return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], dtype=np.float64).reshape(-1, 3)
    extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
    if extent is None or len(extent) != 2:
        raise ValueError(f"{prim.GetPath()} ({prim.GetTypeName()}) has no computable extent")
    return np.asarray(list(product(*zip(extent[0], extent[1], strict=True))), dtype=np.float64)


def inspector_geometry(scene: Path, body_prim: str) -> dict[str, Any]:
    """The published inspector's geometry bounds and enclosing radius about its body origin, in metres, over meshes and analytic shapes."""
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.Open(str(scene))
    if stage is None:
        raise ValueError(f"inspector scene failed to open: {scene}")
    body = stage.GetPrimAtPath(body_prim)
    if not body:
        raise ValueError(f"inspector body prim {body_prim} is missing from {scene}")
    scale = float(UsdGeom.GetStageMetersPerUnit(stage))
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(body).GetInverse()
    low, high, radius, meshes, shapes = np.full(3, np.inf), np.full(3, -np.inf), 0.0, 0, 0
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        # a lamp's emitter is not body geometry the solver's box must hold
        if not prim.IsActive() or not prim.IsA(UsdGeom.Boundable) or prim.IsA(UsdLux.BoundableLightBase):
            continue
        if not prim.IsA(UsdGeom.Gprim):
            raise ValueError(f"inspector geometry {prim.GetPath()} is a {prim.GetTypeName()}; convert it to meshes or shapes before bounding")
        points = gprim_local_points(prim)
        if not points.size:
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        local = (points @ matrix[:3, :3] + matrix[3, :3]) * scale
        low, high = np.minimum(low, local.min(axis=0)), np.maximum(high, local.max(axis=0))
        radius = max(radius, float(np.linalg.norm(local, axis=1).max()))
        if prim.IsA(UsdGeom.Mesh):
            meshes += 1
        else:
            shapes += 1
    if not meshes + shapes:
        raise ValueError(f"inspector body {body_prim} carries no geometry")
    return {"meshes": meshes, "shapes": shapes, "bounds_body_m": np.asarray([low, high]), "radius_about_origin_m": radius}


def contained(inner: np.ndarray, outer: np.ndarray, tol: float) -> bool:
    """Whether one axis-aligned box lies inside another within a tolerance."""
    return bool(np.all(inner[0] >= outer[0] - tol) and np.all(inner[1] <= outer[1] + tol))
