#!/usr/bin/env python
"""Author a UsdPhysics overlay on the composed scene: per-class colliders chosen by measured fidelity, cited masses, and a recorded device decision.

Every active mesh is measured in world space: the volume of its convex hull, its axis-aligned box and its bounding
sphere against a reference volume, the signed mesh volume when the mesh is closed and the hull when it is not. A class
accepts the coarsest approximation whose excess over the reference stays inside the class's limit, or whose excess
spread over the hull area is thinner than a padding floor; levels whose geometry is identical are one level under
two names and are counted once. Mass comes from a cited budget file whose groups map published element masses onto
semantic classes; a group's mass spreads across its meshes by convex-hull-volume share, and each group's centre of
mass and principal inertia are integrated from the world-space hulls, so no per-part number is invented. Colliders
are authored as overs at the composed mesh paths, so they reach the scene a consumer actually loads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull, QhullError

from programs import semantics

SCHEMA = "physics_overlay_v2"
BUDGET_SCHEMA = 1
APPROXIMATIONS = ("none", "convexHull", "convexDecomposition", "boundingCube", "boundingSphere", "meshSimplification")
LEVELS = ("convexHull", "boundingCube", "boundingSphere")
UNLABELLED = "unlabelled"


@dataclass
class MeshMeasure:
    """World-space volumes of one mesh and the digests that identify each collider level's geometry."""

    path: str
    component_class: str
    points: int
    faces: int
    watertight: bool
    mesh_volume: float
    hull_volume: float
    hull_area: float
    aabb_volume: float
    sphere_volume: float
    reference_kind: str
    reference_volume: float
    digests: dict[str, str] = field(default_factory=dict)
    level_volumes: dict[str, float] = field(default_factory=dict)
    hull_failed: str = ""
    hull_com: np.ndarray | None = None
    hull_unit_inertia: np.ndarray | None = None
    centroid: np.ndarray | None = None


@dataclass
class ClassVerdict:
    """What the measurements say about one class and which approximation its colliders carry."""

    component_class: str
    meshes: int
    limit: float
    limit_configured: bool
    reference_volume: float
    hull_area: float
    levels: list[dict[str, Any]]
    levels_measured: int
    levels_after_dedup: int
    chosen: str
    chosen_by: str
    passed: bool
    reasons: list[str]


def world_points(mesh: UsdGeom.Mesh, xform_cache: UsdGeom.XformCache) -> np.ndarray:
    """Return the mesh's points in world space using the row-vector convention USD matrices follow."""
    local = mesh.GetPointsAttr().Get()
    if local is None or len(local) == 0:
        return np.empty((0, 3), dtype=np.float64)
    matrix = np.asarray(xform_cache.GetLocalToWorldTransform(mesh.GetPrim()), dtype=np.float64)
    homogeneous = np.hstack([np.asarray(local, dtype=np.float64), np.ones((len(local), 1))])
    transformed = homogeneous @ matrix
    return transformed[:, :3] / transformed[:, 3:4]


def is_watertight(counts: np.ndarray, indices: np.ndarray) -> bool:
    """True when every directed edge appears exactly once and its reverse exactly once: closed, manifold and consistently oriented."""
    if len(counts) == 0:
        return False
    edges: Counter[tuple[int, int]] = Counter()
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        cursor += count
        for k in range(count):
            edges[(int(face[k]), int(face[(k + 1) % count]))] += 1
    if any(n != 1 for n in edges.values()):
        return False
    return all((b, a) in edges for a, b in edges)


def signed_mesh_volume(points: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> float:
    """Return the absolute enclosed volume of a closed polygon mesh by fan triangulation and the divergence theorem."""
    total = 0.0
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        cursor += count
        a = points[face[0]]
        for k in range(1, count - 1):
            b = points[face[k]]
            c = points[face[k + 1]]
            total += float(np.dot(a, np.cross(b, c)))
    return abs(total) / 6.0


def digest_of(array: np.ndarray, decimals: int) -> str:
    """Digest the sorted, rounded vertex set of a shape, so two levels with the same shape read as one level whatever produced them."""
    rounded = np.round(np.asarray(array, dtype=np.float64), decimals).reshape(-1, 3)
    return hashlib.sha256(np.ascontiguousarray(np.unique(rounded, axis=0)).tobytes()).hexdigest()[:16]


def hull_mass_properties(points: np.ndarray, hull: ConvexHull) -> tuple[float, np.ndarray, np.ndarray]:
    """Integrate a convex hull's volume, centroid and unit-density inertia about that centroid by tetrahedron decomposition."""
    # Orient every hull facet outward from the interior point, so the signed tetrahedra sum to a positive volume.
    interior = points[hull.vertices].mean(axis=0)
    volume = 0.0
    weighted_centroid = np.zeros(3, dtype=np.float64)
    covariance = np.zeros((3, 3), dtype=np.float64)
    # Covariance of the canonical tetrahedron (origin plus rows of the simplex matrix) at unit density.
    canonical = np.array([[1 / 60, 1 / 120, 1 / 120], [1 / 120, 1 / 60, 1 / 120], [1 / 120, 1 / 120, 1 / 60]], dtype=np.float64)
    for simplex in hull.simplices:
        a, b, c = (points[simplex[k]] - interior for k in range(3))
        if np.dot(np.cross(a, b), c) < 0.0:
            b, c = c, b
        matrix = np.array([a, b, c], dtype=np.float64)
        det = float(np.linalg.det(matrix))
        tet_volume = det / 6.0
        volume += tet_volume
        weighted_centroid += tet_volume * (a + b + c) / 4.0
        covariance += det * (matrix.T @ canonical @ matrix)
    if volume <= 0.0:
        raise ValueError(f"hull integration produced non-positive volume {volume:.3e}")
    centroid_local = weighted_centroid / volume
    # Shift the covariance from the interior point to the centroid, then convert covariance to the inertia tensor.
    covariance -= volume * np.outer(centroid_local, centroid_local)
    inertia = np.trace(covariance) * np.eye(3) - covariance
    return volume, interior + centroid_local, inertia


def combine_mass_properties(entries: list[tuple[float, np.ndarray, np.ndarray, float]]) -> tuple[float, np.ndarray, np.ndarray]:
    """Aggregate (mass, centre, unit-density hull inertia, hull volume) rows into one rigid body about the joint centre of mass."""
    total_mass = float(sum(entry[0] for entry in entries))
    if total_mass <= 0.0:
        return 0.0, np.zeros(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
    com = np.sum([mass * centre for mass, centre, _, _ in entries], axis=0) / total_mass
    inertia = np.zeros((3, 3), dtype=np.float64)
    for mass, centre, unit_inertia, hull_volume in entries:
        inertia += (mass / hull_volume) * unit_inertia
        offset = centre - com
        inertia += mass * (float(np.dot(offset, offset)) * np.eye(3) - np.outer(offset, offset))
    return total_mass, com, inertia


def principal_axes(inertia: np.ndarray) -> tuple[np.ndarray, Gf.Quatd]:
    """Diagonalize an inertia tensor into ascending principal moments and the quaternion carrying world axes onto the principal axes."""
    moments, vectors = np.linalg.eigh(np.asarray(inertia, dtype=np.float64))
    rotation = vectors.T
    if float(np.linalg.det(rotation)) < 0.0:
        rotation[2] = -rotation[2]
    # Row-vector convention: row i of the matrix is where world axis i lands, matching how USD matrices act on points.
    matrix = Gf.Matrix4d(
        float(rotation[0][0]), float(rotation[0][1]), float(rotation[0][2]), 0.0,
        float(rotation[1][0]), float(rotation[1][1]), float(rotation[1][2]), 0.0,
        float(rotation[2][0]), float(rotation[2][1]), float(rotation[2][2]), 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    return moments, matrix.ExtractRotationQuat()


def load_mass_budget(path: Path) -> dict[str, Any]:
    """Load and validate the cited mass budget: schema, required fields, unique class ownership, and group sums against the total."""
    budget = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(budget, dict) or int(budget.get("schema", -1)) != BUDGET_SCHEMA:
        raise ValueError(f"mass budget {path} must declare schema: {BUDGET_SCHEMA}")
    for key in ("total_mass_kg", "total_citation", "tolerance_kg", "groups"):
        if key not in budget:
            raise ValueError(f"mass budget {path} is missing required key {key}")
    owners: dict[str, str] = {}
    for name, group in budget["groups"].items():
        for key in ("mass_kg", "citation", "classes"):
            if key not in group:
                raise ValueError(f"mass budget group {name} is missing required key {key}")
        for component_class in group["classes"]:
            if component_class in owners:
                raise ValueError(f"class {component_class} is claimed by both {owners[component_class]} and {name}")
            owners[component_class] = name
    drift = abs(sum(float(group["mass_kg"]) for group in budget["groups"].values()) - float(budget["total_mass_kg"]))
    if drift > float(budget["tolerance_kg"]):
        raise ValueError(f"group masses drift {drift:.3f} kg from the cited total {budget['total_mass_kg']} kg, beyond tolerance {budget['tolerance_kg']} kg")
    return budget


def class_owners(budget: dict[str, Any]) -> dict[str, str]:
    """Map every semantic class in the budget to the group that owns its mass."""
    return {component_class: name for name, group in budget["groups"].items() for component_class in group["classes"]}


def measure_mesh(prim: Usd.Prim, component_class: str, xform_cache: UsdGeom.XformCache, *, qhull_options: str, digest_decimals: int) -> MeshMeasure:
    """Measure one mesh's collider levels in world space against its reference volume."""
    mesh = UsdGeom.Mesh(prim)
    points = world_points(mesh, xform_cache)
    counts_value = mesh.GetFaceVertexCountsAttr().Get()
    indices_value = mesh.GetFaceVertexIndicesAttr().Get()
    counts = np.asarray(counts_value if counts_value is not None else [], dtype=np.int64)
    indices = np.asarray(indices_value if indices_value is not None else [], dtype=np.int64)
    measure = MeshMeasure(
        path=str(prim.GetPath()), component_class=component_class, points=len(points), faces=len(counts),
        watertight=False, mesh_volume=0.0, hull_volume=0.0, hull_area=0.0, aabb_volume=0.0, sphere_volume=0.0,
        reference_kind="none", reference_volume=0.0,
    )
    if len(points) == 0:
        return measure
    measure.centroid = points.mean(axis=0)
    low = points.min(axis=0)
    high = points.max(axis=0)
    measure.aabb_volume = float(np.prod(high - low))
    centre = (low + high) / 2.0
    radius = float(np.sqrt(((points - centre) ** 2).sum(axis=1).max()))
    measure.sphere_volume = 4.0 / 3.0 * math.pi * radius**3
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    measure.digests["boundingCube"] = digest_of(corners, digest_decimals)
    # A sphere is identified by its centre and radius, kept as one row so it can never collide with a vertex-set digest.
    measure.digests["boundingSphere"] = hashlib.sha256(np.round(np.append(centre, radius), digest_decimals).tobytes()).hexdigest()[:16]
    try:
        hull = ConvexHull(points, qhull_options=qhull_options)
        measure.hull_volume = float(hull.volume)
        measure.hull_area = float(hull.area)
        measure.digests["convexHull"] = digest_of(points[hull.vertices], digest_decimals)
        _, measure.hull_com, measure.hull_unit_inertia = hull_mass_properties(points, hull)
    except (QhullError, ValueError) as exc:
        measure.hull_failed = str(exc).splitlines()[0]
        measure.digests["convexHull"] = digest_of(points, digest_decimals)
    measure.watertight = is_watertight(counts, indices) if len(counts) else False
    if measure.watertight:
        measure.mesh_volume = signed_mesh_volume(points, counts, indices)
        measure.reference_kind = "mesh"
        measure.reference_volume = measure.mesh_volume
    else:
        measure.reference_kind = "hull"
        measure.reference_volume = measure.hull_volume
    measure.level_volumes = {"convexHull": measure.hull_volume, "boundingCube": measure.aabb_volume, "boundingSphere": measure.sphere_volume}
    return measure


def judge_class(
    component_class: str,
    measures: list[MeshMeasure],
    *,
    levels: tuple[str, ...],
    limit: float,
    limit_configured: bool,
    floor_m: float,
    min_levels: int,
    default_approximation: str,
) -> ClassVerdict:
    """Aggregate a class's measurements per level, de-duplicate identical levels, and choose the coarsest passing approximation."""
    reference = sum(m.reference_volume for m in measures)
    area = sum(m.hull_area for m in measures)
    rows = []
    seen_digests: dict[str, str] = {}
    for level in levels:
        if level not in LEVELS:
            raise ValueError(f"unknown collider level {level!r}; known levels are {LEVELS}")
        volume = sum(m.level_volumes.get(level, 0.0) for m in measures)
        digest = hashlib.sha256("".join(m.digests.get(level, "") for m in measures).encode("utf-8")).hexdigest()[:16]
        excess = (volume - reference) / reference if reference > 0 else math.inf
        padding = (volume - reference) / area if area > 0 else math.inf
        duplicate_of = seen_digests.get(digest, "")
        if not duplicate_of:
            seen_digests[digest] = level
        rows.append({
            "level": level, "volume_m3": volume, "excess_fraction": excess, "padding_m": padding, "digest": digest,
            "duplicate_of": duplicate_of, "passes": bool(excess <= limit or padding <= floor_m),
        })
    distinct = [r for r in rows if not r["duplicate_of"]]
    reasons = []
    if len(distinct) < min_levels:
        reasons.append(f"levels_after_dedup {len(distinct)} below floor {min_levels}")
    passing = [r for r in reversed(rows) if r["passes"]]
    if passing:
        chosen, chosen_by = passing[0]["level"], "coarsest_passing_level"
    else:
        chosen, chosen_by = default_approximation, "default_no_level_passed"
        reasons.append(f"no level within excess {limit:.4f} or padding {floor_m:.4f} m")
    return ClassVerdict(
        component_class=component_class, meshes=len(measures), limit=limit, limit_configured=limit_configured,
        reference_volume=reference, hull_area=area, levels=rows, levels_measured=len(rows), levels_after_dedup=len(distinct),
        chosen=chosen, chosen_by=chosen_by, passed=not reasons, reasons=reasons,
    )


def author(
    scene: Path,
    destination: Path,
    *,
    levels: tuple[str, ...],
    default_approximation: str,
    class_approximations: dict[str, str],
    class_fidelity_limits: dict[str, float],
    default_fidelity_limit: float,
    fidelity_floor_m: float,
    min_levels: int,
    mass_budget: dict[str, Any],
    mass_budget_path: str,
    physics_device: str,
    label_attribute: str,
    label_instance: str,
    require_labelled: bool,
    qhull_options: str,
    digest_decimals: int,
) -> dict[str, Any]:
    """Measure the composed scene, write the physics overlay and return what it authored and why."""
    composed = Usd.Stage.Open(str(scene))
    if composed is None:
        raise RuntimeError(f"scene did not open: {scene}")
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes = [prim for prim in composed.Traverse() if UsdGeom.Mesh(prim)]
    started = time.perf_counter()
    measures: list[MeshMeasure] = []
    for index, prim in enumerate(meshes, start=1):
        component_class = semantics.read_label(prim, label_attribute=label_attribute, label_instance=label_instance) or UNLABELLED
        measures.append(measure_mesh(prim, component_class, xform_cache, qhull_options=qhull_options, digest_decimals=digest_decimals))
        if index % 250 == 0 or index == len(meshes):
            print(f"[PHYSICS step] measured={index}/{len(meshes)} watertight={sum(1 for m in measures if m.watertight)} hull_failed={sum(1 for m in measures if m.hull_failed)} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)

    by_class: dict[str, list[MeshMeasure]] = {}
    for measure in measures:
        by_class.setdefault(measure.component_class, []).append(measure)
    unlabelled = len(by_class.get(UNLABELLED, []))
    if require_labelled and unlabelled:
        raise RuntimeError(f"{unlabelled} active meshes carry no class and --require-labelled is set, first {by_class[UNLABELLED][0].path}")

    verdicts: dict[str, ClassVerdict] = {}
    for component_class, rows in sorted(by_class.items()):
        configured = component_class in class_fidelity_limits
        verdicts[component_class] = judge_class(
            component_class, rows, levels=levels, limit=class_fidelity_limits.get(component_class, default_fidelity_limit),
            limit_configured=configured, floor_m=fidelity_floor_m, min_levels=min_levels, default_approximation=default_approximation,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp.usda")
    if temporary.exists():
        temporary.unlink()
    out = Usd.Stage.CreateNew(str(temporary))
    UsdGeom.SetStageUpAxis(out, UsdGeom.GetStageUpAxis(composed))
    UsdGeom.SetStageMetersPerUnit(out, UsdGeom.GetStageMetersPerUnit(composed))
    out.OverridePrim("/World")
    physics_scene = UsdPhysics.Scene.Define(out, "/World/PhysicsScene")
    # Zero gravity is the regime under study, so it is authored rather than left to a default that may change.
    physics_scene.CreateGravityMagnitudeAttr().Set(0.0)
    physics_scene.GetPrim().CreateAttribute("physics:deviceDecision", Sdf.ValueTypeNames.String).Set(physics_device)
    physics_scene.GetPrim().CreateAttribute("physics:massCitation", Sdf.ValueTypeNames.String).Set(str(mass_budget["total_citation"]))
    physics_scene.GetPrim().CreateAttribute("physics:massBudgetPath", Sdf.ValueTypeNames.String).Set(mass_budget_path)
    physics_scene.GetPrim().CreateAttribute("physics:sourceScene", Sdf.ValueTypeNames.String).Set(str(scene))

    # Every class must have a cited owner group; a class the budget does not know is an error, never a silent default.
    owners = class_owners(mass_budget)
    missing = sorted(set(by_class) - set(owners))
    if missing:
        raise RuntimeError(f"classes present in the scene but absent from the mass budget: {', '.join(missing)}")
    group_measures: dict[str, list[MeshMeasure]] = {name: [] for name in mass_budget["groups"]}
    for measure in measures:
        group_measures[owners[measure.component_class]].append(measure)

    # A group's cited mass spreads across its meshes by hull-volume share, the stated method rather than an invented per-part number.
    mesh_mass: dict[str, float] = {}
    for name, group in mass_budget["groups"].items():
        rows = group_measures[name]
        group_hull = sum(m.hull_volume for m in rows)
        if rows and group_hull <= 0.0:
            raise RuntimeError(f"mass group {name} has {len(rows)} meshes but zero total hull volume, so its {group['mass_kg']} kg cannot be distributed")
        for m in rows:
            mesh_mass[m.path] = float(group["mass_kg"]) * m.hull_volume / group_hull if group_hull > 0 else 0.0

    colliders = 0
    for measure in measures:
        verdict = verdicts[measure.component_class]
        approximation = class_approximations.get(measure.component_class, verdict.chosen)
        target = out.OverridePrim(measure.path)
        UsdPhysics.CollisionAPI.Apply(target).CreateCollisionEnabledAttr().Set(True)
        UsdPhysics.MeshCollisionAPI.Apply(target).CreateApproximationAttr().Set(approximation)
        UsdPhysics.MassAPI.Apply(target).CreateMassAttr().Set(mesh_mass.get(measure.path, 0.0))
        chosen_row = next((r for r in verdict.levels if r["level"] == approximation), None)
        target.CreateAttribute("physics:componentClass", Sdf.ValueTypeNames.String).Set(measure.component_class)
        target.CreateAttribute("physics:massGroup", Sdf.ValueTypeNames.String).Set(owners[measure.component_class])
        target.CreateAttribute("physics:referenceKind", Sdf.ValueTypeNames.String).Set(measure.reference_kind)
        target.CreateAttribute("physics:fidelityExcessFraction", Sdf.ValueTypeNames.Float).Set(float(chosen_row["excess_fraction"]) if chosen_row else float("nan"))
        target.CreateAttribute("physics:fidelityPaddingMeters", Sdf.ValueTypeNames.Float).Set(float(chosen_row["padding_m"]) if chosen_row else float("nan"))
        target.CreateAttribute("physics:massMethod", Sdf.ValueTypeNames.String).Set(f"cited {owners[measure.component_class]} group mass distributed by convex-hull-volume share within the group")
        colliders += 1

    # Group aggregates: mass, centre of mass and principal inertia integrated from the world-space hulls of the members.
    group_rows = []
    UsdGeom.Scope.Define(out, "/World/MassByGroup")
    for name, group in mass_budget["groups"].items():
        rows = group_measures[name]
        entries = []
        point_mass_prims = 0
        for m in rows:
            mass = mesh_mass.get(m.path, 0.0)
            if mass <= 0.0:
                continue
            if m.hull_com is not None:
                entries.append((mass, m.hull_com, m.hull_unit_inertia, m.hull_volume))
            else:
                # Degenerate hull (flat geometry): the cited mass still enters the aggregate as a point mass at the vertex centroid, counted below.
                entries.append((mass, np.asarray(m.centroid, dtype=np.float64), np.zeros((3, 3), dtype=np.float64), 1.0))
                point_mass_prims += 1
        group_mass, group_com, group_inertia = combine_mass_properties(entries)
        moments, quat = principal_axes(group_inertia)
        holder = UsdGeom.Scope.Define(out, f"/World/MassByGroup/{name}").GetPrim()
        holder.CreateAttribute("physics:groupMassKilograms", Sdf.ValueTypeNames.Double).Set(float(group["mass_kg"]))
        holder.CreateAttribute("physics:massUncertaintyKilograms", Sdf.ValueTypeNames.Double).Set(float(group.get("uncertainty_kg", 0.0)))
        holder.CreateAttribute("physics:massCitation", Sdf.ValueTypeNames.String).Set(str(group["citation"]))
        holder.CreateAttribute("physics:massMethod", Sdf.ValueTypeNames.String).Set(str(group.get("method", "")))
        holder.CreateAttribute("physics:memberClasses", Sdf.ValueTypeNames.String).Set(",".join(group["classes"]))
        holder.CreateAttribute("physics:memberPrims", Sdf.ValueTypeNames.Int).Set(len(rows))
        holder.CreateAttribute("physics:pointMassPrims", Sdf.ValueTypeNames.Int).Set(point_mass_prims)
        holder.CreateAttribute("physics:centerOfMassMeters", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(v) for v in group_com]))
        holder.CreateAttribute("physics:principalInertiaKgM2", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(v) for v in moments]))
        holder.CreateAttribute("physics:principalAxes", Sdf.ValueTypeNames.Quatd).Set(quat)
        group_rows.append({
            "group": name, "classes": list(group["classes"]), "prims": len(rows), "massless_prims": sum(1 for m in rows if mesh_mass.get(m.path, 0.0) <= 0.0),
            "point_mass_prims": point_mass_prims,
            "hull_volume_m3": float(sum(m.hull_volume for m in rows)), "mass_kg": float(group["mass_kg"]), "uncertainty_kg": float(group.get("uncertainty_kg", 0.0)),
            "citation": str(group["citation"]), "distributed_mass_kg": float(group_mass), "com_m": [float(v) for v in group_com],
            "principal_inertia_kg_m2": [float(v) for v in moments], "principal_axes_quat_wxyz": [float(quat.GetReal()), *[float(v) for v in quat.GetImaginary()]],
        })

    # Per-class rows stay for the notebook's coverage view, now carrying the budget-derived mass and the owning group.
    mass_rows = []
    UsdGeom.Scope.Define(out, "/World/MassByClass")
    for component_class, rows in sorted(by_class.items()):
        class_mass = sum(mesh_mass.get(m.path, 0.0) for m in rows)
        group_name = owners[component_class]
        group_mass_kg = float(mass_budget["groups"][group_name]["mass_kg"])
        holder = UsdGeom.Scope.Define(out, f"/World/MassByClass/{component_class.replace(':', '_')}").GetPrim()
        holder.CreateAttribute("physics:classMassKilograms", Sdf.ValueTypeNames.Double).Set(float(class_mass))
        holder.CreateAttribute("physics:massGroup", Sdf.ValueTypeNames.String).Set(group_name)
        holder.CreateAttribute("physics:massMethod", Sdf.ValueTypeNames.String).Set("cited group mass distributed by convex-hull-volume share within the group, carried per collider as physics:mass")
        holder.CreateAttribute("physics:componentClass", Sdf.ValueTypeNames.String).Set(component_class)
        mass_rows.append({
            "component_class": component_class, "group": group_name, "prims": len(rows),
            "hull_volume_m3": float(sum(m.hull_volume for m in rows)), "mass_kg": float(class_mass),
            "group_share": float(class_mass / group_mass_kg) if group_mass_kg > 0 else 0.0,
        })
    out.GetRootLayer().Save()
    del out
    temporary.replace(destination)
    cached = Sdf.Layer.Find(str(destination)) or Sdf.Layer.Find(str(destination.resolve()))
    if cached is not None:
        cached.Reload()

    coverage = colliders / len(meshes) if meshes else 0.0
    classes_failed = [v.component_class for v in verdicts.values() if not v.passed]
    return {
        "scene": str(scene),
        "overlay": str(destination),
        "meshes_active": len(meshes),
        "colliders": colliders,
        "collider_coverage": coverage,
        "watertight_meshes": sum(1 for m in measures if m.watertight),
        "hull_failed_meshes": sum(1 for m in measures if m.hull_failed),
        "empty_meshes": sum(1 for m in measures if m.points == 0),
        "unlabelled_meshes": unlabelled,
        "classes": len(by_class),
        "classes_failed": classes_failed,
        "classes_failed_configured_limit": [c for c in classes_failed if verdicts[c].limit_configured],
        "authored_approximations": {name: class_approximations.get(name, verdict.chosen) for name, verdict in verdicts.items()},
        "class_approximations_forced": class_approximations,
        "levels": list(levels),
        "physics_device": physics_device,
        "total_mass_kg": float(mass_budget["total_mass_kg"]),
        "mass_tolerance_kg": float(mass_budget["tolerance_kg"]),
        "mass_citation": str(mass_budget["total_citation"]),
        "mass_budget_path": mass_budget_path,
        "mass_by_group": group_rows,
        "mass_by_class": mass_rows,
        "massless_meshes": sum(1 for m in measures if mesh_mass.get(m.path, 0.0) <= 0.0),
        "class_verdicts": [v.__dict__ for v in verdicts.values()],
        "class_fidelity_limits": class_fidelity_limits,
        "default_fidelity_limit": default_fidelity_limit,
        "fidelity_floor_m": fidelity_floor_m,
        "min_levels": min_levels,
        "qhull_options": qhull_options,
        "digest_decimals": digest_decimals,
        "mesh_measures": [
            {k: v for k, v in m.__dict__.items() if k not in ("digests", "level_volumes", "hull_com", "hull_unit_inertia")}
            | {"level_volumes": m.level_volumes, "mass_kg": mesh_mass.get(m.path, 0.0)}
            for m in measures
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="the composed root layer whose active meshes receive colliders")
    parser.add_argument("--out", type=Path, required=True, help="the physics overlay layer to write")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--levels", default=",".join(LEVELS), help="comma-separated collider levels, finest to coarsest")
    parser.add_argument("--default-approximation", default="convexHull", choices=APPROXIMATIONS)
    parser.add_argument("--class-approximation", action="append", default=[], help="class=approximation forced for a class, repeatable")
    parser.add_argument("--class-fidelity-limit", action="append", default=[], help="class=fraction, repeatable")
    parser.add_argument("--default-fidelity-limit", type=float, default=0.1, help="excess-volume fraction a class without its own limit must stay within")
    parser.add_argument("--fidelity-floor-m", type=float, default=0.25, help="padding thickness below which an excess is accepted regardless of fraction")
    parser.add_argument("--min-levels", type=int, default=2, help="distinct collider levels a class must measure after de-duplication")
    parser.add_argument("--gate-classes", default="configured", choices=("configured", "all"), help="which failing classes fail the stage")
    parser.add_argument("--mass-budget", type=Path, required=True, help="the cited mass budget yaml mapping semantic classes to published element masses")
    parser.add_argument("--physics-device", required=True, help="the asserted device decision, recorded on the physics scene")
    parser.add_argument("--label-attribute", default=semantics.LABEL_ATTRIBUTE)
    parser.add_argument("--label-instance", default=semantics.LABEL_INSTANCE)
    parser.add_argument("--require-labelled", action="store_true", help="fail when any active mesh carries no class")
    parser.add_argument("--hull-qhull-options", default="QJ")
    parser.add_argument("--digest-decimals", type=int, default=4, help="rounding applied to geometry before level digests are compared")
    parser.add_argument("--min-coverage", type=float, default=1.0, help="floor on colliders per active mesh")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    levels = tuple(part.strip() for part in args.levels.split(",") if part.strip())
    class_approximations = dict(pair.split("=", 1) for pair in args.class_approximation)
    fidelity_limits = {k: float(v) for k, v in (pair.split("=", 1) for pair in args.class_fidelity_limit)}
    for approximation in class_approximations.values():
        if approximation not in APPROXIMATIONS:
            raise ValueError(f"unknown approximation {approximation!r}; known approximations are {APPROXIMATIONS}")
    mass_budget = load_mass_budget(args.mass_budget)
    print(
        f"[PHYSICS start] scene={args.scene} levels={levels} default={args.default_approximation} per_class_limits={len(fidelity_limits)} "
        f"default_limit={args.default_fidelity_limit} floor_m={args.fidelity_floor_m} min_levels={args.min_levels} "
        f"budget={args.mass_budget} groups={len(mass_budget['groups'])} total_kg={float(mass_budget['total_mass_kg']):,.0f} device={args.physics_device}",
        flush=True,
    )

    result = author(
        args.scene, args.out, levels=levels, default_approximation=args.default_approximation, class_approximations=class_approximations,
        class_fidelity_limits=fidelity_limits, default_fidelity_limit=args.default_fidelity_limit, fidelity_floor_m=args.fidelity_floor_m,
        min_levels=args.min_levels, mass_budget=mass_budget, mass_budget_path=str(args.mass_budget), physics_device=args.physics_device,
        label_attribute=args.label_attribute, label_instance=args.label_instance, require_labelled=args.require_labelled,
        qhull_options=args.hull_qhull_options, digest_decimals=args.digest_decimals,
    )
    result["schema"] = SCHEMA
    result["gate_classes"] = args.gate_classes
    result["min_coverage"] = args.min_coverage
    result["elapsed_s"] = round(time.perf_counter() - started, 3)

    for verdict in result["class_verdicts"]:
        level_text = " ".join(f"{r['level']}:excess={r['excess_fraction']:.3f},pad_m={r['padding_m']:.3f}{',dup' if r['duplicate_of'] else ''}" for r in verdict["levels"])
        print(
            f"[PHYSICS step] class={verdict['component_class']} meshes={verdict['meshes']} limit={verdict['limit']:.3f}{'*' if verdict['limit_configured'] else ''} "
            f"levels_after_dedup={verdict['levels_after_dedup']}/{verdict['levels_measured']} chosen={verdict['chosen']} ({verdict['chosen_by']}) passed={verdict['passed']} {level_text}",
            flush=True,
        )
    for row in result["mass_by_group"]:
        inertia_text = " ".join(f"{v:,.0f}" for v in row["principal_inertia_kg_m2"])
        print(
            f"[PHYSICS step] mass group={row['group']} prims={row['prims']} mass_kg={row['mass_kg']:,.1f}+-{row['uncertainty_kg']:.1f} "
            f"com_m=({row['com_m'][0]:.2f},{row['com_m'][1]:.2f},{row['com_m'][2]:.2f}) principal_inertia_kg_m2=({inertia_text}) "
            f"massless={row['massless_prims']} point_mass={row['point_mass_prims']}",
            flush=True,
        )
    for row in result["mass_by_class"]:
        print(f"[PHYSICS step] mass class={row['component_class']} group={row['group']} prims={row['prims']} group_share={row['group_share']:.4f} mass_kg={row['mass_kg']:,.1f}", flush=True)

    gated = result["classes_failed"] if args.gate_classes == "all" else result["classes_failed_configured_limit"]
    failures = []
    if result["collider_coverage"] < args.min_coverage:
        failures.append(f"collider_coverage {result['collider_coverage']:.4f} below {args.min_coverage:.4f}")
    if gated:
        failures.append(f"classes failed fidelity: {','.join(gated)}")
    result["failures"] = failures
    result["passed"] = not failures

    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(args.report)

    print(
        f"[PHYSICS done] status={'MEASURED' if not failures else 'FAILED'} colliders={result['colliders']:,}/{result['meshes_active']:,} coverage={result['collider_coverage']:.4f} "
        f"classes={result['classes']} classes_failed={len(result['classes_failed'])} gated_failures={len(gated)} unlabelled={result['unlabelled_meshes']} "
        f"overlay={args.out} report={args.report} elapsed_s={result['elapsed_s']:,.1f}",
        flush=True,
    )
    for failure in failures:
        print(f"[PHYSICS fail] {failure}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
