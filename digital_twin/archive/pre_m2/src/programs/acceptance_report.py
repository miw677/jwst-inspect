#!/usr/bin/env python
"""Score a release candidate on the eight acceptance dimensions and emit the report a publish is gated on.

Headless and CPU-only, so a release can be judged without competing for the GPU. The structural dimensions are
delegated to the scene contract, which is the artifact that already phrases them as pass/fail; this adds the
three the contract does not cover, and rolls every verdict up into the eight dimensions the plan ratified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pxr import Sdf, Usd, UsdGeom, UsdShade

from programs import contract_rules

DIMENSIONS = ("load", "hierarchy", "labels", "frames", "safety_zones", "materials_resolve", "render_completes", "manifest_complete")
# What a render has to carry for a later reader to reproduce it without asking anyone how it was made.
SIDECAR_REQUIRED = ("view", "camera_to_world", "camera_params", "width", "height", "total_spp", "renderer", "stage", "exposure")


@dataclass
class Dimension:
    """One acceptance dimension, its verdict, and the measurement behind it."""

    name: str
    passed: bool
    measured: str
    detail: list[str] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        return {"dimension": self.name, "passed": self.passed, "measured": self.measured, "detail": self.detail, "detail_total": len(self.detail)}


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Return the sha256 of a file, read in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def roll_up(verdicts: list[Any], prefixes: tuple[str, ...]) -> tuple[bool, str, list[str]]:
    """Collapse the contract verdicts whose field starts with one of these prefixes into one dimension."""
    selected = [v for v in verdicts if str(v.field).startswith(prefixes)]
    failed = [v for v in selected if not v.passed]
    measured = f"{len(selected) - len(failed)}/{len(selected)} checks pass"
    return (bool(selected) and not failed), measured, [f"{v.field} expected={v.expected} measured={v.measured}" for v in failed]


def dangling_binding_targets(prim: Usd.Prim) -> list[str]:
    """Return the material binding targets authored on a prim whose prims do not exist in the stage."""
    stage = prim.GetStage()
    missing: list[str] = []
    for relationship in prim.GetRelationships():
        name = relationship.GetName()
        if name != UsdShade.Tokens.materialBinding and not name.startswith(UsdShade.Tokens.materialBinding + ":"):
            continue
        missing.extend(str(target) for target in relationship.GetTargets() if not stage.GetPrimAtPath(target.GetPrimPath()).IsValid())
    return missing


def subtree_of(path: Sdf.Path) -> str:
    """Return the top-level subtree a prim sits in, meaning its path two levels below the pseudo-root, or its own path when shallower."""
    prefixes = path.GetPrefixes()
    return str(prefixes[1]) if len(prefixes) >= 2 else str(path)


def check_materials(stage: Usd.Stage, minimum_bound: float) -> Dimension:
    """Every material resolves to a shader with a surface output, and every active mesh reaches a material that exists."""
    materials = [UsdShade.Material(p) for p in stage.Traverse() if UsdShade.Material(p)]
    # Measured materials expose their surface in the mdl render context; the universal context covers the preview library.
    unresolved = [str(m.GetPrim().GetPath()) for m in materials if not (m.ComputeSurfaceSource("mdl")[0] or m.ComputeSurfaceSource()[0])]

    meshes = [p for p in stage.Traverse() if UsdGeom.Mesh(p)]
    bound = 0
    dangling: list[str] = []
    unbound: list[str] = []
    per_subtree: dict[str, dict[str, int]] = {}
    for prim in meshes:
        tally = per_subtree.setdefault(subtree_of(prim.GetPath()), {"meshes": 0, "bound": 0, "dangling": 0, "unbound": 0})
        tally["meshes"] += 1
        missing = dangling_binding_targets(prim)
        target, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        # An unresolved target makes ComputeBoundMaterial look like no binding at all, so the authored targets are inspected as well.
        if missing or (target and not target.GetPrim().IsValid()):
            dangling.append(f"{prim.GetPath()} -> {','.join(missing) or 'unresolved'}")
            tally["dangling"] += 1
        elif target:
            bound += 1
            tally["bound"] += 1
        else:
            unbound.append(str(prim.GetPath()))
            tally["unbound"] += 1
    fraction = bound / len(meshes) if meshes else 0.0
    passed = bool(materials) and not unresolved and not dangling and fraction >= minimum_bound
    table = [f"subtree={name} meshes={row['meshes']} bound={row['bound']} dangling={row['dangling']} unbound={row['unbound']}" for name, row in sorted(per_subtree.items())]
    return Dimension(
        "materials_resolve",
        passed,
        f"{len(materials)} materials, {len(unresolved)} without a surface source, {bound}/{len(meshes)} active meshes bound ({fraction:.3f} against {minimum_bound:.3f}), {len(dangling)} dangling",
        [*(f"no surface source: {p}" for p in unresolved), *(f"binding does not resolve: {p}" for p in dangling), *(f"unbound: {p}" for p in unbound), *table],
    )


def check_renders(renders_dir: Path, minimum: int, required: tuple[str, ...]) -> Dimension:
    """A release carries at least the floor of renders and every one of them reproduces from its own sidecar."""
    sidecars = sorted(renders_dir.rglob("*.sidecar.json")) if renders_dir.is_dir() else []
    incomplete: list[str] = []
    for path in sidecars:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            incomplete.append(f"{path.name}: not readable as JSON ({exc.msg})")
            continue
        missing = [key for key in required if key not in payload or payload[key] in ("", None, {}, [])]
        if missing:
            incomplete.append(f"{path.name}: missing {','.join(missing)}")
    passed = len(sidecars) >= minimum and not incomplete
    return Dimension("render_completes", passed, f"{len(sidecars)} sidecar-complete renders against a floor of {minimum}, {len(incomplete)} incomplete", incomplete)


def check_manifest(manifest: Path, root: Path) -> Dimension:
    """Every file the manifest lists exists under the package root and still hashes to what was recorded."""
    if not manifest.is_file():
        return Dimension("manifest_complete", False, f"no manifest at {manifest}", [])
    rows = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()))
    problems: list[str] = []
    verified = 0
    for row in rows:
        relative = row.get("path", "")
        recorded = row.get("sha256", "")
        target = root / relative
        if not target.is_file():
            problems.append(f"listed but absent: {relative}")
            continue
        if recorded and sha256_file(target) != recorded:
            problems.append(f"content differs from the manifest: {relative}")
            continue
        verified += 1
    passed = bool(rows) and not problems
    return Dimension("manifest_complete", passed, f"{verified}/{len(rows)} manifest entries verified under {root}", problems)


def score(
    stage_path: Path,
    contract_path: Path,
    *,
    renders_dir: Path,
    manifest: Path,
    package_root: Path,
    frames_doc: Path,
    minimum_renders: int,
    minimum_bound_fraction: float,
    sidecar_required: tuple[str, ...],
) -> dict[str, Any]:
    """Score every dimension and return the report a publish reads."""
    contract_report = contract_rules.validate(stage_path, contract_path)
    verdicts = contract_report.verdicts

    load_ok, load_measured, load_detail = roll_up(verdicts, ("stage.opens", "references."))
    hierarchy_ok, hierarchy_measured, hierarchy_detail = roll_up(verdicts, ("component.",))
    labels_ok, labels_measured, labels_detail = roll_up(verdicts, ("labels.",))
    frames_ok, frames_measured, frames_detail = roll_up(verdicts, ("stage.up_axis", "stage.meters_per_unit", "stage.default_prim"))
    zones_ok, zones_measured, zones_detail = roll_up(verdicts, ("zone.",))

    # A frame convention nobody wrote down is not a frame convention, so the document is part of the dimension.
    if not frames_doc.is_file():
        frames_ok = False
        frames_detail = [*frames_detail, f"no coordinate frames document at {frames_doc}"]
    frames_measured = f"{frames_measured}, frames document {'present' if frames_doc.is_file() else 'absent'}"

    opened = Usd.Stage.Open(str(stage_path))
    materials = check_materials(opened, minimum_bound_fraction) if opened else Dimension("materials_resolve", False, "stage did not open", [])

    dimensions = [
        Dimension("load", load_ok, load_measured, load_detail),
        Dimension("hierarchy", hierarchy_ok, hierarchy_measured, hierarchy_detail),
        Dimension("labels", labels_ok, labels_measured, labels_detail),
        Dimension("frames", frames_ok, frames_measured, frames_detail),
        Dimension("safety_zones", zones_ok, zones_measured, zones_detail),
        materials,
        check_renders(renders_dir, minimum_renders, sidecar_required),
        check_manifest(manifest, package_root),
    ]

    for dimension in dimensions:
        mark = "pass" if dimension.passed else "FAIL"
        print(f"[ACCEPT {mark}] dimension={dimension.name} measured={dimension.measured}", flush=True)
        for line in dimension.detail[:5]:
            print(f"[ACCEPT detail] {dimension.name}: {line}", flush=True)

    green = all(d.passed for d in dimensions)
    return {
        "stage": str(stage_path),
        "contract": str(contract_path),
        "green": green,
        "dimensions_total": len(dimensions),
        "dimensions_passing": sum(1 for d in dimensions if d.passed),
        "dimensions": [d.payload() for d in dimensions],
        "contract_report": contract_report.payload(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True, help="directory holding one sidecar per validation render")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV of the package contents with a sha256 per row")
    parser.add_argument("--package-root", type=Path, required=True, help="root the manifest paths are relative to")
    parser.add_argument("--frames-doc", type=Path, required=True, help="the coordinate frames document the release ships")
    parser.add_argument("--min-renders", type=int, required=True, help="floor on sidecar-complete renders in a release")
    parser.add_argument("--min-bound-fraction", type=float, required=True, help="floor on the fraction of meshes reaching a material")
    parser.add_argument("--sidecar-required", default=",".join(SIDECAR_REQUIRED), help="comma-separated fields every render sidecar must carry")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when a dimension fails, for a dry run")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    print(f"[ACCEPT start] stage={args.stage} contract={args.contract} renders={args.renders} min_renders={args.min_renders} dimensions={len(DIMENSIONS)}", flush=True)

    report = score(
        args.stage,
        args.contract,
        renders_dir=args.renders,
        manifest=args.manifest,
        package_root=args.package_root,
        frames_doc=args.frames_doc,
        minimum_renders=args.min_renders,
        minimum_bound_fraction=args.min_bound_fraction,
        sidecar_required=tuple(part.strip() for part in args.sidecar_required.split(",") if part.strip()),
    )
    report["elapsed_s"] = round(time.perf_counter() - started, 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(args.out)

    status = "MEASURED" if report["green"] else "FAILED"
    print(
        f"[ACCEPT done] status={status} green={report['green']} dimensions={report['dimensions_passing']}/{report['dimensions_total']} "
        f"out={args.out} elapsed_s={report['elapsed_s']:,.1f}",
        flush=True,
    )
    return 0 if report["green"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
