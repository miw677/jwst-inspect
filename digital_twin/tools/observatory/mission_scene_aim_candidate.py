"""Write the mission-scene aim candidate: a layer over a published mission scene that adds an inspector_pose variant set on /World/Inspector, one variant per selected survey pose, each placing the inspector with its navigation camera on the target point and every floodlight gimbal aimed at it. The published scene is not edited; the candidate sublayers it."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from observatory import inspector_aim as ia  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402

INSPECTOR = "/World/Inspector"
ORIENT_OP = "xformOp:orient:aim"
DEFAULT_VARIANT = os.environ.get("OBS_AIM_DEFAULT_VARIANT", "as_published")
TOLERANCE_DEG = float(os.environ.get("OBS_AIM_TOLERANCE_DEG", "0.01"))
LAMP_SET = "lamps"
UP_HINT = [float(v) for v in os.environ.get("OBS_AIM_UP_HINT", "0,0,1").split(",")]


def author_group3_l0(stage: Usd.Stage, scene: Path, profile: Path, lighting: Path, gimbals: list) -> dict:
    """Group 3's L0 state copied from its own files: a lighting_state variant on /World/Environment (published, or its six fills scaled by its session defaults with its Sun and StarDome overrides), and a group3_l0 variant of the lamps set carrying its lamp power; scoped so switching either recomposes only its own subtree."""
    source = Sdf.Layer.FindOrOpen(str(scene))
    tree = ast.parse(lighting.read_text(encoding="utf-8"))
    defaults = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "FILL_LIGHT_DEFAULTS" for t in node.targets))
    lamp_power = float(json.loads(profile.read_text(encoding="utf-8"))["lamps"][0]["inputs"]["photometric:power"])
    environment_prim = stage.OverridePrim("/World/Environment")
    state = environment_prim.GetVariantSets().AddVariantSet("lighting_state")
    state.AddVariant("published")
    state.AddVariant("group3_l0")
    state.SetVariantSelection("group3_l0")
    fills = {}
    with state.GetVariantEditContext():
        environment = source.GetPrimAtPath("/World/Environment")
        for name, spec in environment.nameChildren.items():
            if name.startswith("InspectionFill"):
                direction = name.replace("InspectionFill", "")
                key = ("positive_" if direction.startswith("Positive") else "negative_") + direction[-1].lower()
                path = f"/World/Environment/{name}"
                prim = stage.DefinePrim(path, spec.typeName)
                for attr_name, attr in spec.attributes.items():
                    value = attr.default
                    if attr_name == "inputs:intensity":
                        value = float(value) * float(defaults[key])
                    prim.CreateAttribute(attr_name, attr.typeName, variability=attr.variability).Set(value)
                fills[name] = float(prim.GetAttribute("inputs:intensity").Get())
            elif spec.specifier == Sdf.SpecifierOver:
                prim = stage.OverridePrim(f"/World/Environment/{name}")
                for attr_name, attr in spec.attributes.items():
                    prim.CreateAttribute(attr_name, attr.typeName).Set(attr.default)
    state.SetVariantSelection("published")
    inspector = stage.GetPrimAtPath(INSPECTOR)
    lamps = inspector.GetVariantSets().GetVariantSet(LAMP_SET)
    lamps.AddVariant("group3_l0")
    lamps.SetVariantSelection("group3_l0")
    with lamps.GetVariantEditContext():
        for gimbal in gimbals:
            stage.OverridePrim(gimbal["light"]).CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(lamp_power)
    lamps.SetVariantSelection("on")
    return {"scene": str(scene), "profile": str(profile), "lighting": str(lighting), "fill_defaults": defaults, "fills": fills, "lamp_power_lm": lamp_power}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission-scene", type=Path, required=True)
    parser.add_argument("--engineering", type=Path, required=True, help="the inspector package's engineering.json, for the camera mounts")
    parser.add_argument("--camera-mount", default=os.environ.get("OBS_AIM_CAMERA_MOUNT", "PortNavigation"))
    parser.add_argument("--poses", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--inspector-asset", type=Path, default=None, help="an inspector asset whose /World/VeritasH is prepended over the published reference, such as the v3 build")
    parser.add_argument("--scenario", action="append", default=[], help="NAME=USD: a target scenario variant on /World referencing USD</World>, for a scenario the published scene does not compose, such as a newer anomaly scene version")
    parser.add_argument("--group3-scene", type=Path, default=None, help="Group 3's scene layer whose fill lights and Sun override form the group3_l0 lighting state")
    parser.add_argument("--group3-profile", type=Path, default=None, help="Group 3's inspector profile carrying its lamp power")
    parser.add_argument("--group3-lighting", type=Path, default=None, help="Group 3's isaac_lighting.py, whose FILL_LIGHT_DEFAULTS scale the fills")
    args = parser.parse_args()
    started = time.perf_counter()
    engineering = json.loads(args.engineering.read_text(encoding="utf-8"))
    mounts = {m["name"]: m for m in engineering["camera"]["mounts"]}
    mounts.update({c["name"]: c for c in engineering.get("payload_v3", {}).get("cameras", [])})
    mount = mounts[args.camera_mount]
    poses = [row for path in args.poses for row in csv.DictReader(path.open(encoding="utf-8"))]
    print(f"[AIM before] mission_scene={args.mission_scene} asset={args.inspector_asset} poses={len(poses)} mount={mount['name']} offset_body={mount['position_body_m']} tolerance_deg={TOLERANCE_DEG} up_hint={UP_HINT} group3={args.group3_scene is not None}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(args.out.with_suffix(".tmp.usda")))
    layer.subLayerPaths = [str(args.mission_scene)]
    layer.defaultPrim = "World"
    layer.documentation = f"mission-scene aim candidate over {args.mission_scene}: inspector_pose variants place the inspector with camera {mount['name']} on the target point and the floodlights aimed at it; written by tools/observatory/mission_scene_aim_candidate.py"
    stage = Usd.Stage.Open(layer)
    stage.SetMetadata("metersPerUnit", 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    prim = stage.OverridePrim(INSPECTOR)
    if args.inspector_asset is not None:
        prim.GetReferences().AddReference(str(args.inspector_asset), "/World/VeritasH", position=Usd.ListPositionFrontOfPrependList)
    scenarios = {}
    if args.scenario:
        world = stage.OverridePrim("/World")
        scenario_set = world.GetVariantSets().AddVariantSet("scenario")
        for item in args.scenario:
            name, path = item.split("=", 1)
            scenario_set.AddVariant(name)
            scenario_set.SetVariantSelection(name)
            with scenario_set.GetVariantEditContext():
                world.GetReferences().AddReference(path, "/World")
            scenarios[name] = path
        scenario_set.ClearVariantSelection()
    gimbals = ia.lamp_gimbals(stage, INSPECTOR)
    spot_lights = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(INSPECTOR)) if p.GetAttribute("inspector:spot")]
    print(f"[AIM gimbals] lamps={[g['lamp'] for g in gimbals]} spots={len(spot_lights)} pan_limits_deg={[round(np.degrees(g['pan_limits_rad'][1]), 1) for g in gimbals]} tilt_limits_deg={[round(np.degrees(g['tilt_limits_rad'][1]), 1) for g in gimbals]}", flush=True)
    prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform).Set(["xformOp:translate", ORIENT_OP])
    variants = prim.GetVariantSets().AddVariantSet("inspector_pose")
    variants.AddVariant(DEFAULT_VARIANT)
    variants.SetVariantSelection(DEFAULT_VARIANT)
    with variants.GetVariantEditContext():
        prim.CreateAttribute(ORIENT_OP, Sdf.ValueTypeNames.Quatd).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
    solved = []
    for row in poses:
        position = np.array([float(row["x_m"]), float(row["y_m"]), float(row["z_m"])])
        target = np.array([float(row["look_x_m"]), float(row["look_y_m"]), float(row["look_z_m"])])
        rotation = ia.camera_on_target(position, np.asarray(mount["position_body_m"]), target, np.asarray(UP_HINT))
        aims = ia.aim_solution(gimbals, position, rotation, target)
        variants.AddVariant(row["pose"])
        variants.SetVariantSelection(row["pose"])
        with variants.GetVariantEditContext():
            ia.author_pose(stage, INSPECTOR, position, rotation, aims, orient_op=ORIENT_OP)
        solved.append({"row": row, "position": position, "target": target, "rotation": rotation, "aims": aims})
    variants.SetVariantSelection(DEFAULT_VARIANT)
    # lamps on leaves the published lights untouched; lamps off makes every floodlight invisible, which both renderers honour
    lamps = prim.GetVariantSets().AddVariantSet(LAMP_SET)
    lamps.AddVariant("on")
    lamps.AddVariant("off")
    lamps.SetVariantSelection("off")
    with lamps.GetVariantEditContext():
        for gimbal in gimbals:
            stage.OverridePrim(gimbal["light"]).CreateAttribute("visibility", Sdf.ValueTypeNames.Token, variability=Sdf.VariabilityVarying).Set(UsdGeom.Tokens.invisible)
    lamps.SetVariantSelection("on")
    if spot_lights:
        spots = prim.GetVariantSets().AddVariantSet("spots")
        spots.AddVariant("on")
        spots.AddVariant("off")
        spots.SetVariantSelection("off")
        with spots.GetVariantEditContext():
            for path in spot_lights:
                stage.OverridePrim(path).CreateAttribute("visibility", Sdf.ValueTypeNames.Token, variability=Sdf.VariabilityVarying).Set(UsdGeom.Tokens.invisible)
        spots.SetVariantSelection("on")
    group3 = None
    if args.group3_scene is not None:
        group3 = author_group3_l0(stage, args.group3_scene, args.group3_profile, args.group3_lighting, gimbals)
    layer.Save()
    os.replace(args.out.with_suffix(".tmp.usda"), args.out)
    print(f"[AIM authored] variants={len(solved) + 1} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    check = Usd.Stage.Open(str(args.out))
    records, worst = [], 0.0
    for item in solved:
        row = item["row"]
        check.GetPrimAtPath("/World").GetVariantSet("target").SetVariantSelection(row["target"])
        check.GetPrimAtPath(INSPECTOR).GetVariantSet("inspector_pose").SetVariantSelection(row["pose"])
        lamps = ia.verify_aim(check, item["aims"], item["target"])
        camera = ia.verify_camera(check, INSPECTOR, mount, item["target"])
        errors = [r["error_deg"] for r in lamps] + [camera["boresight_error_deg"]]
        inspector = check.GetPrimAtPath(INSPECTOR)
        inspector.GetVariantSet(LAMP_SET).SetVariantSelection("off")
        hidden = [UsdGeom.Imageable(check.GetPrimAtPath(a["light"])).ComputeVisibility() == UsdGeom.Tokens.invisible for a in item["aims"]]
        inspector.GetVariantSet(LAMP_SET).SetVariantSelection("on")
        shown = [UsdGeom.Imageable(check.GetPrimAtPath(a["light"])).ComputeVisibility() != UsdGeom.Tokens.invisible for a in item["aims"]]
        if not (all(hidden) and all(shown)):
            raise SystemExit(f"{row['pose']}: the lamps variant does not switch every floodlight (off hidden {hidden}, on shown {shown})")
        worst = max(worst, max(errors))
        records.append({"pose": row["pose"], "target": row["target"], "preset": row["preset"], "position": item["position"].tolist(), "look_at": item["target"].tolist(), "orient_wxyz": [ia.quat_from_rotation(item["rotation"]).GetReal(), *ia.quat_from_rotation(item["rotation"]).GetImaginary()], "camera": camera, "lamps": lamps})
        print(f"[AIM verify] {row['pose']} target={row['target']} camera_error_deg={camera['boresight_error_deg']:.2e} lamp_error_max_deg={max(r['error_deg'] for r in lamps):.2e} lamps_switch=ok pans_deg={[round(r['pan_deg'], 2) for r in lamps]} tilts_deg={[round(r['tilt_deg'], 2) for r in lamps]} range_m={camera['range_m']:.2f}", flush=True)
    if worst > TOLERANCE_DEG:
        raise SystemExit(f"composed aim error {worst:.4f} deg exceeds the tolerance {TOLERANCE_DEG} deg")
    receipt = {
        "schema": "dt-mission-scene-aim-candidate-v1", "written_at_utc": datetime.now(timezone.utc).isoformat(), "candidate": str(args.out), "candidate_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "mission_scene": str(args.mission_scene), "mission_scene_sha256": hashlib.sha256(args.mission_scene.read_bytes()).hexdigest(), "engineering": str(args.engineering), "camera_mount": mount,
        "poses": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.poses], "orient_op": ORIENT_OP, "default_variant": DEFAULT_VARIANT, "inspector_asset": str(args.inspector_asset) if args.inspector_asset else None, "scenarios": scenarios, "spot_lights": spot_lights, "group3_l0": group3, "lamp_variant_set": {"name": LAMP_SET, "variants": ["on", "off"] + (["group3_l0"] if group3 else []), "default": "on", "off": "every floodlight invisible", "group3_l0": "floods on at Group 3's lamp power"},
        "tolerance_deg": TOLERANCE_DEG, "worst_error_deg": worst, "up_hint": UP_HINT, "records": records,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[AIM after] verified={len(records)} worst_error_deg={worst:.2e} receipt={args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
