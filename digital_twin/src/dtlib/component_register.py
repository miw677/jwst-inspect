"""The component register: one row per component and source shading group, carrying everything a realistic twin must get right.

For each binding unit the appearance specification assigns (semantic class and source shading group), the register
states the material family bound and the one specified, the optics model and the basis of every parameter that sets
its colour, the detail texture and whether the mesh can carry it, roughness and metallic response, the photographs
that evidence it and what look-dev measured against them, what the component can move through, how it collides and
what it weighs, and every audit finding against it, and from those a status.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from pxr import Usd, UsdGeom, UsdPhysics

from dtlib.appearance_audit import AuditResult

REGISTER_COLUMNS = (
    "component", "shading_group", "meshes", "family", "expected_family", "material_type", "colour_basis", "texture", "uv_ready",
    "roughness", "metallic", "evidence", "photo_verdict", "motion", "solidity", "mass_kg", "defects", "status",
)


def physics_rows(stage_path: Path) -> pd.DataFrame:
    """Per mesh, the collision approximation and mass the physics overlay authored."""
    stage = Usd.Stage.Open(str(stage_path))
    rows = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None
        mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
        rows.append({"mesh": str(prim.GetPath()), "collider": str(approximation) if approximation else ("collider" if prim.HasAPI(UsdPhysics.CollisionAPI) else "none"), "mass_kg": float(mass) if mass is not None else float("nan")})
    return pd.DataFrame(rows, columns=["mesh", "collider", "mass_kg"])


def joint_rows(stage_path: Path) -> pd.DataFrame:
    """Every physics joint on the stage with its bodies, type, axis and limits."""
    stage = Usd.Stage.Open(str(stage_path))
    rows = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        bodies = [str(t) for t in joint.GetBody0Rel().GetTargets()] + [str(t) for t in joint.GetBody1Rel().GetTargets()]
        axis = prim.GetAttribute("physics:axis").Get() if prim.HasAttribute("physics:axis") else ""
        lower = prim.GetAttribute("physics:lowerLimit").Get() if prim.HasAttribute("physics:lowerLimit") else None
        upper = prim.GetAttribute("physics:upperLimit").Get() if prim.HasAttribute("physics:upperLimit") else None
        rows.append({"joint": str(prim.GetPath()), "type": prim.GetTypeName(), "bodies": bodies, "axis": str(axis), "lower": lower, "upper": upper})
    return pd.DataFrame(rows, columns=["joint", "type", "bodies", "axis", "lower", "upper"])


def _bases(family: dict[str, Any]) -> str:
    """Each colour-setting parameter of a family with the basis it rests on."""
    parts = []
    for key, entry in family.items():
        if key in ("roughness", "metallic", "detail", "evidence", "layer", "optics", "thin_walled"):
            continue
        if isinstance(entry, dict) and "basis" in entry:
            parts.append(f"{key}={entry.get('value')} ({entry['basis']})")
    return "; ".join(parts) or "none"


def _value(entry: Any) -> str:
    """A spec parameter's value and basis as one string."""
    if isinstance(entry, dict):
        return f"{entry.get('value')} ({entry.get('basis', 'no basis')})"
    return "unspecified" if entry is None else str(entry)


def build(result: AuditResult, spec: dict[str, Any], *, physics: pd.DataFrame, joints: pd.DataFrame, evidence: pd.DataFrame | None = None) -> pd.DataFrame:
    """One register row per (component, shading group) the audit bound, joined with the specification, physics, joints, findings and look-dev evidence."""
    prims = result.prims[result.prims["evaluable"]] if "evaluable" in result.prims else result.prims
    families = spec.get("families", {}) if spec else {}
    findings = result.findings
    physics_by_mesh = physics.set_index("mesh") if len(physics) else physics
    rows = []
    for (component, group), block in prims.groupby(["semantic_class", "shading_group"], dropna=False):
        meshes = sorted(set(block["mesh"]))
        bound = Counter(block["family"].fillna("")).most_common(1)[0][0]
        expected = Counter(block["expected_family"].fillna("")).most_common(1)[0][0]
        family = families.get(bound, {})
        detail = family.get("detail") or {}
        kinds = Counter(findings[findings["prim"].isin(set(block["prim"]))]["kind"]) if len(findings) else Counter()
        verdicts = evidence[evidence["family"] == bound] if evidence is not None and len(evidence) and bound else pd.DataFrame()
        moving = joints[joints["bodies"].map(lambda bodies: any(any(body == mesh or mesh.startswith(body + "/") for mesh in meshes) for body in bodies))] if len(joints) else joints
        colliders = physics_by_mesh.loc[[m for m in meshes if m in physics_by_mesh.index]] if len(physics) else physics
        # a crop marked non-gating is shown beside its family but decides nothing, here as in look-dev
        gates = verdicts["gating"].map(lambda value: str(value).strip().lower() in ("true", "1")) if len(verdicts) and "gating" in verdicts else pd.Series(True, index=verdicts.index)
        gating = verdicts[gates] if len(verdicts) else verdicts
        photo = "; ".join(f"{r.crop}: {r.verdict}{'' if gate else ' (shown only)'}" for r, gate in zip(verdicts.itertuples(), gates, strict=True)) if len(verdicts) else "not measured"
        defects = dict(kinds)
        if bound != expected:
            defects["family_differs_from_spec"] = len(meshes)
        if len(gating) and (gating["verdict"] == "inconsistent").any():
            defects["colour_inconsistent_with_photograph"] = int((gating["verdict"] == "inconsistent").sum())
        design_only = "design_assumption" in _bases(family) and not len(gating)
        status = "defect" if defects else ("unevidenced" if design_only or not family.get("evidence") else "ok")
        rows.append({
            "component": component, "shading_group": group or "", "meshes": len(meshes), "family": bound or "none", "expected_family": expected or "none",
            "material_type": family.get("optics", "unspecified"), "colour_basis": _bases(family),
            "texture": detail.get("kind", "none"), "uv_ready": f"{block['st_present'].mean():.0%}" if "st_present" in block else "unknown",
            "roughness": _value(family.get("roughness")), "metallic": _value(family.get("metallic")), "evidence": ", ".join(family.get("evidence", [])) or "none",
            "photo_verdict": photo, "motion": "; ".join(f"{r.type} {Path(r.joint).name} axis {r.axis} [{r.lower}, {r.upper}]" for r in moving.itertuples()) if len(moving) else "fixed",
            "solidity": ", ".join(f"{k} x{v}" for k, v in Counter(colliders["collider"]).items()) if len(colliders) else "none",
            "mass_kg": float(colliders["mass_kg"].sum()) if len(colliders) else 0.0,
            "defects": "; ".join(f"{k} x{v}" for k, v in defects.items()) or "none", "status": status,
        })
    return pd.DataFrame(rows, columns=list(REGISTER_COLUMNS)).sort_values(["status", "component", "shading_group"]).reset_index(drop=True)
