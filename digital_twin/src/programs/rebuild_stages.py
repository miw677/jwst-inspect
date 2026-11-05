#!/usr/bin/env python
"""Author the rebuildStage variant set: one root layer per reconstruction stage plus a variant layer switching between them.

Each stage in the config JSON names a cumulative subset of the published layer stack: an optional source USD
referenced under /World/Target plus an ordered sublayer list, strongest first. The program authors one root
layer per stage, authors a variant layer whose rebuildStage variant set references each stage root, verifies
every stage composes on the host by counting active meshes and measuring the geometry envelope, and proves
the variant set actually switches by recomposing each selection and comparing the mesh counts.
"""

from __future__ import annotations

import argparse  # command line surface
import json  # config and report payloads
import sys  # exit codes
import time  # elapsed reporting
from pathlib import Path  # artifact paths
from typing import Any  # payload typing

from pxr import Sdf, Usd, UsdGeom  # stage authoring and host-side verification

from dtlib import scene  # measured envelope per stage

SCHEMA = "rebuild_stages_v1"
CONFIG_KEYS_REQUIRED = ("schema", "variant_set", "default_variant", "stages")
STAGE_KEYS_REQUIRED = ("name", "sublayers", "note")


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the stage config: unique names, existing files, and a default variant that names a stage."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in CONFIG_KEYS_REQUIRED if key not in payload]
    if missing:
        raise ValueError(f"stage config {path} missing keys {missing}")
    if payload["schema"] != SCHEMA:
        raise ValueError(f"stage config {path} schema={payload['schema']!r}, this program authors {SCHEMA!r}")
    stages = payload["stages"]
    if not isinstance(stages, list) or len(stages) < 2:
        raise ValueError(f"stage config {path} needs at least two stages to show a rebuild, got {len(stages) if isinstance(stages, list) else type(stages).__name__}")
    names: set[str] = set()
    for item in stages:
        missing = [key for key in STAGE_KEYS_REQUIRED if key not in item]
        if missing:
            raise ValueError(f"stage {item.get('name', '?')} missing keys {missing}")
        if item["name"] in names:
            raise ValueError(f"stage name {item['name']} duplicated")
        names.add(item["name"])
        if not item["sublayers"] and not item.get("source"):
            raise ValueError(f"stage {item['name']} has neither a source nor sublayers; it would compose nothing")
        for entry in [item.get("source"), *item["sublayers"]]:
            if entry and not Path(entry).exists():
                raise FileNotFoundError(f"stage {item['name']} names {entry} which does not exist")
    if payload["default_variant"] not in names:
        raise ValueError(f"default_variant {payload['default_variant']!r} is not one of the stages {sorted(names)}")
    return payload


def fresh_layer(path: Path) -> Sdf.Layer:
    """A cleared Sdf layer at path, reusing any registry entry so in-kernel re-runs do not collide."""
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.Find(str(path)) or (Sdf.Layer.FindOrOpen(str(path)) if path.exists() else None)
    if layer is None:
        layer = Sdf.Layer.CreateNew(str(path))
    else:
        layer.Clear()
    return layer


def author_stage_root(path: Path, *, source: str | None, sublayers: list[str], up_axis: str, meters_per_unit: float) -> Path:
    """Write one stage root: /World default prim, the optional source referenced under /World/Target, sublayers strongest first."""
    stage = Usd.Stage.Open(fresh_layer(path))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, float(meters_per_unit))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    if source:
        stage.DefinePrim("/World/Target", "Xform").GetReferences().AddReference(str(source))
    stage.GetRootLayer().subLayerPaths = [str(p) for p in sublayers]
    stage.GetRootLayer().Save()
    return path


def author_variant_layer(path: Path, *, roots: dict[str, Path], variant_set: str, default_variant: str, up_axis: str, meters_per_unit: float) -> Path:
    """Write the variant layer: a rebuildStage variant per stage, each referencing that stage's root, default selected."""
    stage = Usd.Stage.Open(fresh_layer(path))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, float(meters_per_unit))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    variants = world.GetPrim().GetVariantSets().AddVariantSet(variant_set)
    for name, root in roots.items():
        if root.parent != path.parent:
            raise ValueError(f"stage root {root} is not beside the variant layer {path}; the package must relocate as one directory")
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            # anchor the reference to the layer so the published package relocates as one directory
            world.GetPrim().GetReferences().AddReference(f"./{root.name}")
    variants.SetVariantSelection(default_variant)
    stage.GetRootLayer().Save()
    return path


def measure_stage(path: Path, selection: tuple[str, str] | None = None) -> dict[str, Any]:
    """Open a layer, optionally select a rebuild variant, and report active mesh count plus the measured envelope."""
    opened = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    if opened is None:
        raise RuntimeError(f"stage {path} did not open")
    if selection is not None:
        variant_set, name = selection
        # select in the session layer so measurement never dirties the authored file
        opened.SetEditTarget(opened.GetSessionLayer())
        if not opened.GetPrimAtPath("/World").GetVariantSet(variant_set).SetVariantSelection(name):
            raise RuntimeError(f"variant {variant_set}={name} did not select on {path}")
    meshes = sum(1 for prim in opened.Traverse() if prim.IsA(UsdGeom.Mesh))
    env = scene.envelope(opened)
    return {"meshes_active": meshes, "centre": [round(float(v), 4) for v in env["centre"]], "extent": [round(float(v), 4) for v in env["extent"]], "radius_m": round(float(env["radius_m"]), 4)}


def main(argv: list[str] | None = None) -> int:
    """Author the per-stage roots and the variant layer, verify every composition, and report the evidence."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="stage config JSON this program composes from")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory receiving the stage roots and the variant layer")
    parser.add_argument("--variant-layer", default="rebuild_stages.usda", help="filename of the variant layer inside out-dir")
    parser.add_argument("--up-axis", default="Z", choices=("X", "Y", "Z"))
    parser.add_argument("--meters-per-unit", type=float, default=1.0)
    parser.add_argument("--report", type=Path, required=True, help="verification report JSON")
    args = parser.parse_args(argv)
    started = time.time()
    config = load_config(args.config)
    stages = config["stages"]
    print(f"[REBUILD start] config={args.config} stages={len(stages)} variant_set={config['variant_set']} default={config['default_variant']} out={args.out_dir}")
    roots: dict[str, Path] = {}
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(stages, start=1):
        root = author_stage_root(args.out_dir / f"rebuild_stage_{item['name']}.usda", source=item.get("source"), sublayers=item["sublayers"], up_axis=args.up_axis, meters_per_unit=args.meters_per_unit)
        measured = measure_stage(root)
        roots[item["name"]] = root
        rows.append({"stage": item["name"], "root": root.name, "source": item.get("source"), "sublayers": [Path(p).name for p in item["sublayers"]], "note": item["note"], **measured})
        print(f"[REBUILD stage] {index}/{len(stages)} name={item['name']} sublayers={len(item['sublayers'])} meshes={measured['meshes_active']} radius_m={measured['radius_m']}")
    variant_layer = author_variant_layer(args.out_dir / args.variant_layer, roots=roots, variant_set=config["variant_set"], default_variant=config["default_variant"], up_axis=args.up_axis, meters_per_unit=args.meters_per_unit)
    checks: list[dict[str, Any]] = []
    for item in stages:
        via_variant = measure_stage(variant_layer, selection=(config["variant_set"], item["name"]))
        expected = next(r for r in rows if r["stage"] == item["name"])
        matches = via_variant["meshes_active"] == expected["meshes_active"]
        checks.append({"stage": item["name"], "meshes_via_variant": via_variant["meshes_active"], "meshes_direct": expected["meshes_active"], "matches": matches})
        print(f"[REBUILD variant] name={item['name']} via_variant={via_variant['meshes_active']} direct={expected['meshes_active']} matches={matches}")
    passed = all(check["matches"] for check in checks)
    payload = {
        "schema": SCHEMA,
        "config": str(args.config),
        "variant_layer": str(variant_layer),
        "variant_set": config["variant_set"],
        "default_variant": config["default_variant"],
        "stages": rows,
        "variant_checks": checks,
        "passed": passed,
        "elapsed_s": round(time.time() - started, 3),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(args.report)
    print(f"[REBUILD done] stages={len(rows)} variant_layer={variant_layer} passed={passed} report={args.report} elapsed_s={payload['elapsed_s']}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
