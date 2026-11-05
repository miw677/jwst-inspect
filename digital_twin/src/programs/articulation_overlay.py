#!/usr/bin/env python
"""Author a target's declared mechanisms as disabled physics joints in an optional articulation layer.

The release models the deployed observatory as one rigid target. The mechanisms a published source gives axes and
travel for are declared in the target's articulation config; this program resolves each declaration against the
composed stage (the bodies it names, the parent they move against, the axis rule) and writes one prismatic or revolute
joint per body into a layer that composes beside the release rather than inside it, disabled until a consumer enables
it, with the source of every limit carried on the joint.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from programs.segment_extract import centre_of_curvature

JOINT_TYPES = {"prismatic": UsdPhysics.PrismaticJoint, "revolute": UsdPhysics.RevoluteJoint}


def matched_bodies(stage: Usd.Stage, pattern: str) -> list[Usd.Prim]:
    """The prims whose path matches the declaration's glob, in path order."""
    parent = stage.GetPrimAtPath(pattern.rsplit("/", 1)[0])
    if not parent:
        raise ValueError(f"the parent of body pattern {pattern} is not on the stage")
    bodies = [child for child in parent.GetChildren() if fnmatch.fnmatch(str(child.GetPath()), pattern)]
    if not bodies:
        raise ValueError(f"body pattern {pattern} matches no prim")
    return sorted(bodies, key=lambda prim: str(prim.GetPath()))


def world_centroid(prim: Usd.Prim, cache: UsdGeom.BBoxCache) -> np.ndarray:
    """The centre of a prim's world-space bound."""
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return 0.5 * (np.array(box.GetMin(), dtype=np.float64) + np.array(box.GetMax(), dtype=np.float64))


def local_frame(prim: Usd.Prim, point: np.ndarray, direction: np.ndarray, xforms: UsdGeom.XformCache) -> tuple[Gf.Vec3f, Gf.Quatf]:
    """A joint frame in a prim's local space at a world point, with its X axis along a world direction."""
    to_world = xforms.GetLocalToWorldTransform(prim)
    to_local = to_world.GetInverse()
    position = to_local.Transform(Gf.Vec3d(*map(float, point)))
    axis = to_local.TransformDir(Gf.Vec3d(*map(float, direction))).GetNormalized()
    rotation = Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), axis).GetQuat()
    return Gf.Vec3f(position), Gf.Quatf(rotation)


def value_of(entry: Any) -> float:
    """A limit's value whether declared bare or with its basis."""
    return float(entry["value"] if isinstance(entry, dict) else entry)


def author(stage_path: Path, config: dict[str, Any], out: Path, *, root: str = "/World/Articulation") -> dict[str, Any]:
    """Write the articulation layer and return what it declared, joint by joint."""
    stage = Usd.Stage.Open(str(stage_path))
    layer = Sdf.Layer.CreateNew(str(out)) if not out.exists() else Sdf.Layer.FindOrOpen(str(out))
    layer.Clear()
    overlay = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(overlay, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(overlay, UsdGeom.GetStageMetersPerUnit(stage))
    UsdGeom.Scope.Define(overlay, root)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    xforms = UsdGeom.XformCache()
    rows = []
    for declaration in config.get("joints", []):
        if declaration["type"] not in JOINT_TYPES:
            raise ValueError(f"joint {declaration['name']} has type {declaration['type']}, not one of {sorted(JOINT_TYPES)}")
        parent = stage.GetPrimAtPath(declaration["parent"])
        if not parent:
            raise ValueError(f"joint {declaration['name']} names parent {declaration['parent']}, which is not on the stage")
        bodies = matched_bodies(stage, declaration["bodies"])
        centroids = np.array([world_centroid(body, bounds) for body in bodies])
        if declaration["axis"] == "toward_centre_of_curvature":
            centre, radius = centre_of_curvature(centroids)
            directions = [(centre - c) / np.linalg.norm(centre - c) for c in centroids]
        else:
            fixed = np.asarray(declaration["axis"], dtype=np.float64)
            directions, radius = [fixed / np.linalg.norm(fixed)] * len(bodies), float("nan")
        for body, centroid, direction in zip(bodies, centroids, directions, strict=True):
            path = f"{root}/{declaration['name']}_{body.GetName()}"
            joint = JOINT_TYPES[declaration["type"]].Define(overlay, path)
            joint.CreateBody0Rel().SetTargets([parent.GetPath()])
            joint.CreateBody1Rel().SetTargets([body.GetPath()])
            joint.CreateAxisAttr("X")
            joint.CreateLowerLimitAttr(value_of(declaration["lower_m"]))
            joint.CreateUpperLimitAttr(value_of(declaration["upper_m"]))
            joint.CreateJointEnabledAttr(False)
            for side, prim in ((0, parent), (1, body)):
                position, rotation = local_frame(prim, centroid, direction, xforms)
                getattr(joint, f"CreateLocalPos{side}Attr")(position)
                getattr(joint, f"CreateLocalRot{side}Attr")(rotation)
            joint.GetPrim().CreateAttribute("articulation:source", Sdf.ValueTypeNames.String).Set(json.dumps({"lower": declaration["lower_m"], "upper": declaration["upper_m"]}, sort_keys=True))
            rows.append({"joint": path, "declaration": declaration["name"], "type": declaration["type"], "body": str(body.GetPath()), "parent": str(parent.GetPath()), "axis_world": [round(float(v), 6) for v in direction], "lower_m": value_of(declaration["lower_m"]), "upper_m": value_of(declaration["upper_m"]), "radius_of_curvature_m": round(float(radius), 4)})
    overlay.SetDefaultPrim(overlay.GetPrimAtPath("/World"))
    layer.Save()
    return {"stage": str(stage_path), "layer": str(out), "joints": rows, "unmodelled": config.get("unmodelled", [])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", type=Path, required=True, help="the composed stage the declarations resolve against")
    parser.add_argument("--config", type=Path, required=True, help="the target's articulation config")
    parser.add_argument("--out", type=Path, required=True, help="the articulation layer to write")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(f"[ARTICULATION start] stage={args.stage} config={args.config} declarations={len(config.get('joints', []))} unmodelled={len(config.get('unmodelled', []))}", flush=True)
    result = author(args.stage, config, args.out)
    result["elapsed_s"] = round(time.perf_counter() - started, 3)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[ARTICULATION done] joints={len(result['joints'])} unmodelled={len(result['unmodelled'])} layer={args.out} report={args.report} elapsed_s={result['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
