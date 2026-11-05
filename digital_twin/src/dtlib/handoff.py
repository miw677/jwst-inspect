"""Checks a telescope-package handoff applies to each received stage and to each receipt, kept apart from the notebook so every rule has a unit test."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any


def pairs(items: Iterable[str]) -> dict[str, str]:
    """name=value knob entries as a mapping."""
    return dict(item.split("=", 1) for item in items)


def declared_classes(labels: Mapping[str, Any]) -> set[str]:
    """Every class a package's published label file declares: its classes, its zone classes and, for the inspector schema, the vehicle root class."""
    classes = labels.get("classes")
    declared = set(classes) if isinstance(classes, dict | list) else set()
    declared |= set(labels.get("zone_classes") or {})
    if labels.get("root_label"):
        declared.add(labels["root_label"])
    return declared


URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def native_module(item: str, native_modules: set[str]) -> bool:
    """Whether an unresolved asset path equals a listed module path relative to the renderer's module search roots; any other directory, an absolute or anchored path, or a URI is never native."""
    return not URI_SCHEME.match(item) and not item.startswith(("/", "./", "../")) and item in native_modules


def stage_check(receipt: Mapping[str, Any], *, up_axis: str, meters_per_unit: float, default_prim: str, native_modules: set[str], declared: set[str] | None) -> dict[str, Any]:
    """One received stage against the scene contract, the dependency rule, the published-root rule and its package's label set."""
    real_misses = [item for item in receipt["unresolved"] if not native_module(item, native_modules)]
    sites = list(receipt.get("out_of_root_sites") or [])
    present = set(receipt["semantic_classes"])
    return {
        "units_axis_ok": receipt["up_axis"] == up_axis and receipt["meters_per_unit"] == meters_per_unit,
        "default_prim_ok": receipt["default_prim"] == f"/{default_prim}",
        "composition_ok": receipt["composition_errors"] == 0,
        "dependencies_ok": not real_misses,
        "published_roots_ok": not receipt.get("out_of_root"),
        "native_unresolved": len(receipt["unresolved"]) - len(real_misses),
        "real_misses": ";".join(real_misses),
        "out_of_root_sites": len(sites),
        "out_of_root_prims": ";".join(sorted({site["prim"] for site in sites if site["prim"]})),
        "out_of_root_targets": ";".join(sorted(receipt.get("out_of_root") or [])),
        "locked_dependencies": len(receipt.get("dependency_lock") or []),
        "classes_present": len(present),
        "classes_declared": len(declared or ()),
        "undeclared_classes": ";".join(sorted(present - declared)) if declared else "",
        "labels_ok": (present <= declared) if declared else None,
    }


STAGE_RULES = ("units_axis_ok", "default_prim_ok", "composition_ok", "dependencies_ok", "published_roots_ok")


def labels_failed(value: Any) -> bool:
    """True only for a label check that ran and failed; an unchecked stage carries None, or NaN once it has passed through a table."""
    return value is not None and value == value and not bool(value)


def stage_passes(row: Mapping[str, Any]) -> bool:
    """A stage passes when every contract rule holds and its labels are declared or unchecked."""
    return all(bool(row[rule]) for rule in STAGE_RULES) and not labels_failed(row["labels_ok"])


def stage_issues(stage: str, row: Mapping[str, Any]) -> list[str]:
    """What a failing stage tells its recipients, one line per failed rule."""
    issues = []
    if not row["published_roots_ok"]:
        prims = row["out_of_root_prims"].split(";") if row["out_of_root_prims"] else []
        issues.append(f"{stage}: {row['out_of_root_sites']} reference(s) resolve outside the published roots ({row['out_of_root_targets']}), so the geometry under {len(prims)} prim(s) does not load for a consumer: {', '.join(prims) or 'sublayers'}")
    if not row["composition_ok"]:
        issues.append(f"{stage}: composition errors under the consumer mount")
    if not row["dependencies_ok"]:
        issues.append(f"{stage}: unresolved references outside the renderer-native modules: {row['real_misses']}")
    if not (row["units_axis_ok"] and row["default_prim_ok"]):
        issues.append(f"{stage}: units, up axis or default prim differ from the scene contract")
    if labels_failed(row["labels_ok"]):
        issues.append(f"{stage}: label classes its package does not declare: {row['undeclared_classes']}")
    return issues


def receipt_result(stage_rows: Iterable[tuple[str, Mapping[str, Any]]], fixity_failures: int) -> tuple[str, list[str]]:
    """A handoff is accepted only when every file verifies and every stage passes; otherwise it carries result issues naming each failure."""
    issues = [f"{fixity_failures} files fail fixity"] if fixity_failures else []
    for stage, row in stage_rows:
        if not stage_passes(row):
            issues.extend(stage_issues(stage, row))
    return ("accepted" if not issues else "issues"), issues
