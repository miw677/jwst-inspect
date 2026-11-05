#!/usr/bin/env python
"""Assemble the mission scene: pinned target releases as variants, drawn damage scenes as scenarios, the inspector on the standoff shell, and a check of every combination."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import pandas as pd
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom

from dtlib import normal_maps


def select_scenarios(spec: dict) -> list[dict]:
    """One single scene per drawn family (its largest drawn damage) plus the combined scene with the most drawn damages."""
    release = Path(spec["release"])
    table = pd.read_csv(release / spec["table"])
    drawn = table[table["drawn"].astype(str) == "True"]
    picks: list[str] = []
    singles = drawn[drawn["scene_kind"] == "single"].sort_values(["family_class", "characteristic_size_m", "scene"], ascending=[True, False, True])
    picks += singles.groupby("family_class", sort=True).head(1)["scene"].tolist()
    combined = drawn[drawn["scene_kind"] == "combined"].groupby("scene").size().sort_values(ascending=False, kind="stable")
    picks += combined.head(1).index.tolist()
    scenes = pd.read_csv(release / "SCENES.csv").set_index("scene")
    out = []
    for scene in dict.fromkeys(picks):
        folder = release / scenes.loc[scene, "path"]
        roots = sorted(folder.glob(spec["labeled_root_glob"]))
        if not roots:
            raise FileNotFoundError(f"{folder} holds no root matching {spec['labeled_root_glob']}")
        families = sorted(set(drawn.loc[drawn["scene"] == scene, "family_class"]))
        for root in roots:
            state = root.stem.removeprefix("anomaly_scene").removesuffix("_labeled").strip("_")
            name = scene if len(roots) == 1 else f"{scene}__{state}"
            out.append({"variant": name, "scene": scene, "kind": scenes.loc[scene, "kind"], "root": str(root), "families": ";".join(families), "drawn": int((drawn["scene"] == scene).sum())})
    return out


def placement(root: Path, shell_path: str, toward_path: str) -> dict:
    """Put the inspector on the standoff shell along the line from the shell centre to the surveyed component's bound centre."""
    stage = Usd.Stage.Open(str(root))
    shell = stage.GetPrimAtPath(shell_path)
    if not shell:
        raise KeyError(f"{root} has no {shell_path}")
    radius = float(shell.GetAttribute("radius").Get())
    centre = shell_xf = UsdGeom.Xformable(shell).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    toward = cache.ComputeWorldBound(stage.GetPrimAtPath(toward_path)).ComputeAlignedRange().GetMidpoint()
    direction = Gf.Vec3d(toward) - Gf.Vec3d(centre)
    if direction.GetLength() == 0.0:
        raise ValueError(f"{toward_path} bound centre coincides with the shell centre in {root}")
    position = Gf.Vec3d(centre) + direction.GetNormalized() * radius
    keep_out = stage.GetPrimAtPath(shell_path.rsplit("/", 1)[0] + "/KeepOutShell")
    return {
        "shell_centre": list(shell_xf),
        "shell_radius_m": radius,
        "toward_centre": list(toward),
        "position": list(position),
        "keep_out_radius_m": float(keep_out.GetAttribute("radius").Get()) if keep_out else None,
    }


def author(config: dict, scenarios: list[dict], placements: dict[str, dict], out: Path, source: Path) -> Path:
    """Write the root layer: target variants by reference on /World, scenarios nested under their target, the inspector beside them."""
    # Anomaly roots carry no defaultPrim, so every reference names the prim it composes.
    root_path = out / config["root_name"]
    layer = Sdf.Layer.CreateNew(str(root_path))
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world)
    layer.documentation = f"{config['deliverable']} {config['version']}: assembled by tools/assemble_mission_scene_v2.py from {source.as_posix()}"
    inspector = stage.DefinePrim("/World/Inspector", "Xform")
    spec = config["inspector"]
    inspector.GetReferences().AddReference(str(Path(spec["release"]) / spec["root"]), Sdf.Path(spec["prim"]))
    translate = UsdGeom.Xformable(inspector).AddTranslateOp()
    target_set = world.GetVariantSets().AddVariantSet("target")
    scenario_target = config["scenarios"]["target"]
    for name, target in config["targets"].items():
        target_set.AddVariant(name)
        target_set.SetVariantSelection(name)
        with target_set.GetVariantEditContext():
            translate.Set(Gf.Vec3d(*placements[name]["position"]))
            release_root = str(Path(target["release"]) / target["root"])
            if name != scenario_target:
                world.GetReferences().AddReference(release_root, Sdf.Path("/World"))
                continue
            scenario_set = world.GetVariantSets().AddVariantSet("scenario")
            for row in [{"variant": "healthy", "root": release_root}, *scenarios]:
                scenario_set.AddVariant(row["variant"])
                scenario_set.SetVariantSelection(row["variant"])
                with scenario_set.GetVariantEditContext():
                    world.GetReferences().AddReference(row["root"], Sdf.Path("/World"))
            scenario_set.SetVariantSelection("healthy")
    target_set.SetVariantSelection(config["default_target"])
    layer.Save()
    return root_path


def check(root: Path, config: dict, scenarios: list[dict], placements: dict[str, dict]) -> list[dict]:
    """Open every target and scenario combination and record composition, single-target, inspector, lighting and normal-map verdicts."""
    combos = [(name, None) for name in config["targets"] if name != config["scenarios"]["target"]]
    combos += [(config["scenarios"]["target"], v) for v in ["healthy", *[s["variant"] for s in scenarios]]]
    rows = []
    for target, scenario in combos:
        start = time.perf_counter()
        stage = Usd.Stage.Open(str(root), Usd.Stage.LoadAll)
        world = stage.GetPrimAtPath("/World")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            world.GetVariantSets().GetVariantSet("target").SetVariantSelection(target)
            if scenario:
                world.GetVariantSets().GetVariantSet("scenario").SetVariantSelection(scenario)
        errors = [str(e) for e in stage.GetCompositionErrors()] if hasattr(stage, "GetCompositionErrors") else []
        mirrors = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == "PrimaryMirror" and str(p.GetPath()).count("/") == 2]
        inspector = stage.GetPrimAtPath("/World/Inspector")
        position = UsdGeom.Xformable(inspector).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        place = placements[target]
        distance = (Gf.Vec3d(position) - Gf.Vec3d(*place["shell_centre"])).GetLength()
        env = stage.GetPrimAtPath(config["lighting"]["prim"])
        presets = env.GetVariantSets().GetVariantSet(config["lighting"]["variant_set"]).GetVariantNames() if env else []
        normals = normal_maps.audit(stage)
        used = [layer.realPath for layer in stage.GetUsedLayers() if layer.realPath]
        scene_dir = str(Path(next(s["root"] for s in scenarios if s["variant"] == scenario)).parent) if scenario and scenario != "healthy" else None
        row = {
            "target": target,
            "scenario": scenario or "",
            "composition_errors": len(errors),
            "inspector_children": len(inspector.GetChildren()),
            "primary_mirror_roots": len(mirrors),
            "inspector_to_shell_centre_m": round(distance, 6),
            "standoff_shell_radius_m": place["shell_radius_m"],
            "keep_out_radius_m": place["keep_out_radius_m"],
            "lighting_presets": ";".join(presets),
            "normal_inputs": len(normals),
            "normal_defects": len(normal_maps.defects(normals)),
            "scenario_layers_used": sum(1 for p in used if scene_dir and p.startswith(scene_dir)),
            "prims": sum(1 for _ in stage.Traverse()),
            "open_s": round(time.perf_counter() - start, 2),
        }
        row["passed"] = bool(
            row["composition_errors"] == 0
            and row["inspector_children"] > 0
            and row["primary_mirror_roots"] == 1
            and math.isclose(distance, place["shell_radius_m"], rel_tol=1e-6)
            and (place["keep_out_radius_m"] is None or distance > place["keep_out_radius_m"])
            and presets
            and row["normal_defects"] == 0
            and (scene_dir is None or row["scenario_layers_used"] > 0)
        )
        print(f"[CHECK] target={target} scenario={scenario or '-'} passed={row['passed']} errors={row['composition_errors']} mirror_roots={row['primary_mirror_roots']} inspector_m={distance:.3f} shell_m={place['shell_radius_m']:.3f} normals={row['normal_inputs']}/{row['normal_defects']} prims={row['prims']} open_s={row['open_s']}", flush=True)
        rows.append(row)
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/releases/mission_scene_v3.yaml"), help="the release configuration, relative to the package root")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print(f"[MISSION start] config={args.config} out={args.out} targets={list(config['targets'])}", flush=True)
    scenarios = select_scenarios(config["scenarios"])
    print(f"[MISSION scenarios] count={len(scenarios)} variants={[s['variant'] for s in scenarios]}", flush=True)
    placements = {name: placement(Path(t["release"]) / t["root"], config["inspector"]["placement"]["shell"], config["inspector"]["placement"]["toward"]) for name, t in config["targets"].items()}
    for name, p in placements.items():
        print(f"[MISSION placement] target={name} position={[round(v, 4) for v in p['position']]} shell_radius_m={p['shell_radius_m']:.4f} keep_out_m={p['keep_out_radius_m']}", flush=True)
    root = author(config, scenarios, placements, args.out, args.config)
    rows = check(root, config, scenarios, placements)
    with (args.out / "SCENARIOS.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(scenarios[0]))
        writer.writeheader()
        writer.writerows(scenarios)
    with (args.out / "CHECKS.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "deliverable": config["deliverable"],
        "version": config["version"],
        "root": root.name,
        "root_sha256": sha256(root),
        "inputs": {**{n: t["release"] for n, t in config["targets"].items()}, "inspector": config["inspector"]["release"], "scenarios": config["scenarios"]["release"]},
        "placements": placements,
        "combinations": len(rows),
        "passed": all(r["passed"] for r in rows),
        "elapsed_s": round(time.perf_counter() - start, 1),
    }
    (args.out / "CHECKS.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[MISSION done] combinations={len(rows)} passed={report['passed']} root_sha={report['root_sha256'][:12]} elapsed_s={report['elapsed_s']}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
