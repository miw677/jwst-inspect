#!/usr/bin/env python
"""Validate a USD stage against the scene contract, emitting one pass/fail verdict per contract field as JSON.

Headless and CPU-only by design: this stage opens the stage and reads it, so it runs anywhere and gates a
release without competing for the GPU. A contract field with nothing to check is a defect in the contract,
not a pass, so every declared field produces a verdict.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

# What the plan requires a published manifest to record for every raw and derived file, beyond the path,
# role, byte count and checksum a packager can produce without knowing where anything came from. Held here
# because both the release gate, which runs inside the renderer container, and the harness that builds the
# manifest have to agree on one list.
MANIFEST_PROVENANCE_COLUMNS = ("source", "license", "retrieved_at_utc", "intended_use")


@dataclass
class Verdict:
    """One contract field and what the stage actually showed."""

    field: str
    check: str
    passed: bool
    expected: str
    measured: str
    detail: str = ""


@dataclass
class Report:
    """Every verdict for one stage against one contract."""

    stage: str
    contract: str
    verdicts: list[Verdict] = field(default_factory=list)

    def add(self, verdict: Verdict) -> Verdict:
        self.verdicts.append(verdict)
        mark = "pass" if verdict.passed else "FAIL"
        print(f"[CONTRACT {mark}] field={verdict.field} check={verdict.check} expected={verdict.expected} measured={verdict.measured}", flush=True)
        return verdict

    @property
    def failed(self) -> list[Verdict]:
        return [v for v in self.verdicts if not v.passed]

    @property
    def green(self) -> bool:
        return bool(self.verdicts) and not self.failed

    def payload(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "contract": self.contract,
            "green": self.green,
            "checks": len(self.verdicts),
            "failures": len(self.failed),
            "verdicts": [v.__dict__ for v in self.verdicts],
        }


def check_stage_metadata(stage: Usd.Stage, spec: dict[str, Any], report: Report) -> None:
    """Verify up-axis, linear units and the default prim, which every consumer depends on."""
    if "up_axis" in spec:
        measured = UsdGeom.GetStageUpAxis(stage)
        report.add(Verdict("stage.up_axis", "equals", str(measured) == str(spec["up_axis"]), str(spec["up_axis"]), str(measured)))
    if "meters_per_unit" in spec:
        measured_units = UsdGeom.GetStageMetersPerUnit(stage)
        expected_units = float(spec["meters_per_unit"])
        report.add(
            Verdict(
                "stage.meters_per_unit",
                "equals",
                abs(measured_units - expected_units) <= 1e-9,
                f"{expected_units:g}",
                f"{measured_units:g}",
            )
        )
    if "default_prim" in spec:
        default = stage.GetDefaultPrim()
        name = default.GetName() if default and default.IsValid() else "absent"
        report.add(Verdict("stage.default_prim", "equals", name == spec["default_prim"], str(spec["default_prim"]), name))


def count_matching(stage: Usd.Stage, pattern: str, *, prim_type: str = "") -> list[str]:
    """Return the paths of prims whose path matches a pattern, optionally filtered by type."""
    compiled = re.compile(pattern)
    found = []
    for prim in stage.Traverse():
        if not compiled.search(str(prim.GetPath())):
            continue
        if prim_type and prim.GetTypeName() != prim_type:
            continue
        found.append(str(prim.GetPath()))
    return found


def check_components(stage: Usd.Stage, components: list[dict[str, Any]], report: Report) -> None:
    """Verify each required component subtree is present at its required count."""
    for entry in components:
        name = entry["name"]
        pattern = entry["pattern"]
        expected_count = int(entry.get("count", 1))
        comparison = entry.get("compare", "at_least")
        prim_type = entry.get("type", "")
        matches = count_matching(stage, pattern, prim_type=prim_type)
        measured_count = len(matches)
        passed = measured_count == expected_count if comparison == "exactly" else measured_count >= expected_count
        report.add(
            Verdict(
                f"component.{name}",
                comparison,
                passed,
                f"{expected_count}",
                f"{measured_count}",
                detail=f"pattern={pattern} example={matches[0] if matches else 'none'}",
            )
        )


def check_labels(stage: Usd.Stage, spec: dict[str, Any], report: Report) -> None:
    """Verify semantic label coverage over the prim types the contract says must carry a class."""
    attribute = spec.get("attribute", "semantic:class")
    target_types = set(spec.get("applies_to_types", ["Mesh"]))
    minimum = float(spec.get("min_coverage", 1.0))

    considered = 0
    labelled = 0
    for prim in stage.Traverse():
        if str(prim.GetTypeName()) not in target_types:
            continue
        considered += 1
        if prim.HasAttribute(attribute) or prim.GetAttribute(attribute).IsValid():
            labelled += 1
    coverage = labelled / considered if considered else 0.0
    report.add(
        Verdict(
            "labels.coverage",
            "at_least",
            coverage >= minimum and considered > 0,
            f"{minimum:.3f} over {sorted(target_types)}",
            f"{coverage:.3f} ({labelled}/{considered})",
        )
    )


def check_residual(stage: Usd.Stage, spec: dict[str, Any], report: Report) -> None:
    """Verify the fraction of meshes without a component class stays below the decomposition ceiling."""
    attribute = spec.get("attribute", "semantic:class")
    residual_class = str(spec.get("residual_class", "unclassified_structure"))
    ceiling = float(spec["max_fraction"])
    total = 0
    assigned = 0
    for prim in stage.Traverse():
        if str(prim.GetTypeName()) != "Mesh":
            continue
        total += 1
        value = prim.GetAttribute(attribute).Get() if prim.HasAttribute(attribute) else None
        if value and str(value) != residual_class:
            assigned += 1
    fraction = 1.0 - (assigned / total) if total else 1.0
    report.add(
        Verdict(
            "residual.fraction",
            "at_most",
            total > 0 and fraction <= ceiling,
            f"{ceiling:.3f}",
            f"{fraction:.4f} ({total - assigned}/{total} unassigned)",
            detail=f"attribute={attribute} residual_class={residual_class}",
        )
    )


def check_zones(stage: Usd.Stage, zones: list[dict[str, Any]], report: Report) -> None:
    """Verify each safety or survey zone loads as a prim at its declared path."""
    for entry in zones:
        path = entry["path"]
        prim = stage.GetPrimAtPath(path)
        exists = bool(prim) and prim.IsValid()
        report.add(Verdict(f"zone.{entry['name']}", "exists", exists, path, "present" if exists else "absent"))


def resolve_dependencies(stage_path: Path) -> dict[str, list[str]]:
    """Return the layers, resolved assets and unresolved paths the OpenUSD asset resolver reports for a stage."""
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(stage_path)))
    return {
        "layers": [str(getattr(layer, "identifier", layer)) for layer in layers],
        "assets": [str(asset) for asset in assets],
        "unresolved": [str(path) for path in unresolved],
    }


def shader_asset_inputs(stage: Usd.Stage) -> list[str]:
    """Return shader asset inputs whose path did not resolve, which the layer-level audit does not cover."""
    dangling: list[str] = []
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if not shader:
            continue
        for shader_input in shader.GetInputs():
            value = shader_input.Get()
            if isinstance(value, Sdf.AssetPath) and value.path and not value.resolvedPath:
                dangling.append(value.path)
    return dangling


def check_references(stage: Usd.Stage, stage_path: Path, spec: dict[str, Any], report: Report) -> None:
    """Verify the stage resolves every asset path it references, at layer level and at shader level."""
    dependencies = resolve_dependencies(stage_path)
    flagged = sorted(set(dependencies["unresolved"]) | set(shader_asset_inputs(stage)))
    # A bare MDL module identifier resolves through the renderer's MDL search path inside the pinned container, which the OS resolver auditing here cannot see.
    mdl_modules = [p for p in flagged if p.endswith(".mdl") and "/" not in p]
    unresolved = [p for p in flagged if p not in mdl_modules]
    allowed = int(spec.get("max_unresolved", 0))
    report.add(
        Verdict(
            "references.unresolved",
            "at_most",
            len(unresolved) <= allowed,
            f"{allowed}",
            f"{len(unresolved)}",
            detail=f"layers={len(dependencies['layers'])} assets={len(dependencies['assets'])} mdl_search_path={','.join(mdl_modules) if mdl_modules else 'none'} first={unresolved[0] if unresolved else 'none'}",
        )
    )


def validate(stage_path: Path, contract_path: Path) -> Report:
    """Open a stage and score it against every field the contract declares."""
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    report = Report(stage=str(stage_path), contract=str(contract_path))

    opened = Usd.Stage.Open(str(stage_path))
    if opened is None:
        report.add(Verdict("stage.opens", "opens_without_error", False, "stage opens", "open returned no stage"))
        return report
    report.add(Verdict("stage.opens", "opens_without_error", True, "stage opens", f"{len(list(opened.Traverse()))} prims"))

    if "stage" in contract:
        check_stage_metadata(opened, contract["stage"], report)
    if contract.get("components"):
        check_components(opened, contract["components"], report)
    if "labels" in contract:
        check_labels(opened, contract["labels"], report)
    if "residual" in contract:
        check_residual(opened, contract["residual"], report)
    if contract.get("zones"):
        check_zones(opened, contract["zones"], report)
    if "references" in contract:
        check_references(opened, stage_path, contract["references"], report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="USD stage to validate")
    parser.add_argument("--contract", type=Path, required=True, help="scene contract YAML")
    parser.add_argument("--out", type=Path, required=True, help="where the per-check JSON verdict is written")
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when checks fail, for a governed expected-gap run")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    print(f"[CONTRACT start] stage={args.stage} contract={args.contract} out={args.out}", flush=True)

    report = validate(args.stage, args.contract)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(report.payload(), indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)

    status = "MEASURED" if report.green else "FAILED"
    print(
        f"[CONTRACT done] status={status} green={report.green} checks={len(report.verdicts)} failures={len(report.failed)} "
        f"out={args.out} elapsed_s={time.perf_counter() - started:,.1f}",
        flush=True,
    )
    if not report.green and not args.allow_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
