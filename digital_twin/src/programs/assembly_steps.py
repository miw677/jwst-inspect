#!/usr/bin/env python
"""Author cumulative assembly overlays: one deactivation layer per semantic class step.

The composed scene carries a semantic class on every active mesh. Given an ordered class list, step N
enables the first N classes by deactivating every mesh whose class comes later in the order. Each overlay
is one sublayer that a rebuild-stage root composes over the unshaded geometry base, so the same variant
machinery that shows the reconstruction filmstrip can show the observatory assembling component by component.
"""

from __future__ import annotations

import argparse  # command line surface
import json  # report payload
import sys  # exit codes
import time  # elapsed reporting
from pathlib import Path  # artifact paths
from typing import Any  # payload typing

from pxr import Sdf, Usd, UsdGeom  # stage reading and overlay authoring

from programs import semantics  # the one label reader every consumer shares

SCHEMA = "assembly_steps_v1"


def class_paths(scene: Path, *, label_attribute: str, label_instance: str) -> dict[str, list[str]]:
    """Every active mesh path on the composed scene grouped by its semantic class; an unlabelled mesh is an error."""
    stage = Usd.Stage.Open(str(scene))
    if stage is None:
        raise FileNotFoundError(f"scene did not open: {scene}")
    grouped: dict[str, list[str]] = {}
    unlabelled: list[str] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        label = semantics.read_label(prim, label_attribute=label_attribute, label_instance=label_instance)
        if not label:
            unlabelled.append(prim.GetPath().pathString)
            continue
        grouped.setdefault(label, []).append(prim.GetPath().pathString)
    if unlabelled:
        raise ValueError(f"{len(unlabelled)} active meshes carry no semantic class, first {unlabelled[0]}; assembly order needs every mesh classified")
    if not grouped:
        raise ValueError(f"no labelled mesh found on {scene}")
    return grouped


def step_order(grouped: dict[str, list[str]], requested: list[str]) -> list[str]:
    """The requested classes that exist in the scene, in order, then every remaining scene class sorted."""
    missing = [name for name in requested if name not in grouped]
    if missing:
        raise ValueError(f"ordered classes {missing} are absent from the scene; present classes are {sorted(grouped)}")
    return [*requested, *sorted(name for name in grouped if name not in requested)]


def author_overlay(path: Path, deactivate: list[str]) -> Path:
    """One overlay layer deactivating the given mesh paths; an empty list authors an empty but valid layer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.Find(str(path)) or (Sdf.Layer.FindOrOpen(str(path)) if path.exists() else None)
    if layer is None:
        layer = Sdf.Layer.CreateNew(str(path))
    else:
        layer.Clear()
    stage = Usd.Stage.Open(layer)
    for target in deactivate:
        stage.OverridePrim(target).SetActive(False)
    layer.Save()
    return path


def main(argv: list[str] | None = None) -> int:
    """Group the scene's meshes by class, author one cumulative overlay per step, and report the evidence."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, required=True, help="composed stage carrying semantic classes on every active mesh")
    parser.add_argument("--order", required=True, help="comma-separated class names enabled first, in order; remaining scene classes append sorted")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory receiving the step overlays")
    parser.add_argument("--report", type=Path, required=True, help="report JSON path")
    parser.add_argument("--label-attribute", default=semantics.LABEL_ATTRIBUTE)
    parser.add_argument("--label-instance", default=semantics.LABEL_INSTANCE)
    args = parser.parse_args(argv)
    started = time.time()
    requested = [name.strip() for name in args.order.split(",") if name.strip()]
    print(f"[ASSEMBLY start] scene={args.scene} requested_order={len(requested)} out={args.out_dir}")
    grouped = class_paths(args.scene, label_attribute=args.label_attribute, label_instance=args.label_instance)
    order = step_order(grouped, requested)
    total = sum(len(paths) for paths in grouped.values())
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(order):
        deactivate = sorted(path for later in order[index + 1 :] for path in grouped[later])
        overlay = author_overlay(args.out_dir / f"assembly_off_{index:02d}_{name}.usda", deactivate)
        enabled = total - len(deactivate)
        rows.append({"step": index, "class": name, "class_meshes": len(grouped[name]), "meshes_enabled": enabled, "meshes_deactivated": len(deactivate), "overlay": overlay.name})
        print(f"[ASSEMBLY step] {index + 1}/{len(order)} class={name} class_meshes={len(grouped[name])} enabled={enabled}/{total} overlay={overlay.name}")
    payload = {
        "schema": SCHEMA,
        "scene": str(args.scene),
        "order": order,
        "classes": {name: len(paths) for name, paths in sorted(grouped.items())},
        "total_meshes": total,
        "steps": rows,
        "elapsed_s": round(time.time() - started, 3),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(args.report)
    print(f"[ASSEMBLY done] steps={len(rows)} classes={len(grouped)} meshes={total} report={args.report} elapsed_s={payload['elapsed_s']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
