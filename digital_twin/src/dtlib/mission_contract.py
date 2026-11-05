"""Validate the G1-21 mission contract: every quantity equals the value at its cited source with units, frame and time context; every scenario names the epoch it lights at and either instantiates for a consumer, from files that exist and USD stages whose composition stays inside the published roots, or is declared pending, which a frozen contract refuses; every register row states its model, uncertainty, verification and consequence."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import yaml

CLASSIFICATIONS = ("real_reference", "engineering_assumption", "configuration", "randomized")
EPOCH_TIME_SCALES = ("UTC", "TDB")
FROZEN_STATUSES = ("frozen", "approved", "published")
# roots a consumer account can read; a composition arc leaving them loads for the publisher only
PUBLISHED_ROOTS = tuple(p for p in os.environ.get("DT_PUBLISHED_ROOTS", "/data/shared/assets,/data/shared/raw").split(",") if p)
USD_SUFFIXES = (".usd", ".usda", ".usdc")
ACCESS_LEVELS = ("policy_observable", "sensor_estimated", "truth_only", "cooperative_link")
QUANTITY_KEYS = ("id", "quantity", "value", "units", "frame", "time_context", "classification", "source")
REGISTER_KEYS = ("process", "model", "inputs", "uncertainty", "verification", "classification", "implication_if_omitted")
PATH_TOKEN = re.compile(r"(?:/data/|docs/|research/|config/|interface/)[A-Za-z0-9_./-]+")


def load(path: Path) -> dict[str, Any]:
    """Read a contract document."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def locate(reference: str, root: Path) -> Path:
    """The file a reference names, relative references resolving against the package root."""
    path = Path(reference.split("#", 1)[0].strip())
    return path if path.is_absolute() else Path(root) / path


def _dig(document: Any, dotted: str) -> Any:
    node = document
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise KeyError(dotted)
    return node


def resolve(reference: str, root: Path) -> Any:
    """The value a `path#key` reference names: a knob value in a layered config, else a dotted path in the document."""
    path = locate(reference, root)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    _, _, key = reference.partition("#")
    if not key:
        return path
    text = path.read_text(encoding="utf-8")
    document = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if isinstance(document, dict) and isinstance(document.get("knobs"), dict) and key in document["knobs"]:
        entry = document["knobs"][key]
        return entry.get("value") if isinstance(entry, dict) else entry
    return _dig(document, key)


def same(expected: Any, found: Any) -> bool:
    """Numeric agreement to a relative 1e-12, else agreement of the string forms."""
    try:
        a, b = float(expected), float(found)
    except (TypeError, ValueError):
        return str(expected).strip() == str(found).strip()
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)


def _under(path: Path, root: str) -> bool:
    return path == Path(root) or Path(root) in path.parents


def blocked_references(usd_file: Path, published_roots: tuple[str, ...] = PUBLISHED_ROOTS) -> list[str]:
    """Every sublayer, reference and payload reachable from a USD file that a consumer cannot follow: a target outside the published roots, whether or not this account can read it, or a published layer that does not open."""
    from pxr import Sdf

    found: list[str] = []
    seen: set[Path] = set()
    queue: list[tuple[str, Path]] = [("input", Path(os.path.normpath(Path(usd_file).absolute())))]
    while queue:
        parent, layer_path = queue.pop()
        if layer_path in seen:
            continue
        seen.add(layer_path)
        try:
            layer = Sdf.Layer.FindOrOpen(str(layer_path))
        except RuntimeError:
            layer = None
        if layer is None:
            found.append(f"{parent} -> {layer_path} (does not open)")
            continue
        for asset in sorted(layer.GetCompositionAssetDependencies()):
            target = Path(os.path.normpath(asset if Path(asset).is_absolute() else layer_path.parent / asset))
            if not any(_under(target, root) for root in published_roots):
                found.append(f"{layer_path} -> {target}")
            elif target.suffix in USD_SUFFIXES:
                queue.append((str(layer_path), target))
    return found


def path_tokens(text: str) -> list[str]:
    """Repository and shared paths named inside free text."""
    return [token.rstrip(".,;)") for token in PATH_TOKEN.findall(str(text))]


def validate(contract: dict[str, Any], root: Path, published_roots: tuple[str, ...] = PUBLISHED_ROOTS, *, sources: bool = True) -> dict[str, Any]:
    """Every problem the contract carries, with the per-quantity and per-scenario tables; a superseded contract passes sources=False, so a source that moved after it froze is recorded per quantity rather than as a problem."""
    problems: list[str] = []
    quantity_rows = []
    ids = set()
    time_contexts: dict[str, str] = {}
    for row in contract.get("quantities", []):
        missing = [key for key in QUANTITY_KEYS if key not in row or row[key] in (None, "")]
        if missing:
            problems.append(f"quantity {row.get('id')!r} lacks {missing}")
            continue
        if row["id"] in ids:
            problems.append(f"quantity id {row['id']!r} appears twice")
        ids.add(row["id"])
        time_contexts[row["id"]] = str(row["time_context"])
        if row["classification"] not in CLASSIFICATIONS:
            problems.append(f"quantity {row['id']!r} classification {row['classification']!r} is not one of {CLASSIFICATIONS}")
        try:
            found = resolve(row["source"], root)
            agrees = same(row["value"], found)
        except (FileNotFoundError, KeyError) as exc:
            found, agrees = f"unresolved: {exc}", False
        if not agrees and sources:
            problems.append(f"quantity {row['id']!r} value {row['value']!r} differs from its source {row['source']} ({found!r})")
        quantity_rows.append({"id": row["id"], "value": row["value"], "units": row["units"], "classification": row["classification"], "source": row["source"], "agrees": agrees})
    for name, entry in (contract.get("frames_and_time") or {}).items():
        if isinstance(entry, dict) and "source" in entry and not locate(entry["source"], root).is_file():
            problems.append(f"frames_and_time.{name} source {entry['source']} does not exist")
    for row in contract.get("fidelity_register", []):
        missing = [key for key in REGISTER_KEYS if not row.get(key)]
        if missing:
            problems.append(f"register row {row.get('process')!r} lacks {missing}")
        if row.get("classification") not in CLASSIFICATIONS:
            problems.append(f"register row {row.get('process')!r} classification {row.get('classification')!r} is not one of {CLASSIFICATIONS}")
        for token in path_tokens(row.get("verification", "")):
            if not locate(token, root).exists():
                problems.append(f"register row {row.get('process')!r} cites verification {token} that does not exist")
    scenario_rows = []
    frozen = str(contract.get("status", "")).lower() in FROZEN_STATUSES
    for scenario in contract.get("scenarios", []):
        missing_inputs = []
        blocked: list[str] = []
        for reference in scenario.get("inputs", []):
            try:
                resolve(reference, root)
            except (FileNotFoundError, KeyError):
                missing_inputs.append(reference)
                continue
            path = locate(reference, root)
            if path.suffix in USD_SUFFIXES:
                blocked.extend(blocked_references(path, published_roots))
        instantiable = not missing_inputs and not blocked
        pending = scenario.get("pending") or ""
        state = "pending" if pending else ("instantiable" if instantiable else "missing_inputs")
        epoch = scenario.get("epoch")
        scenario_rows.append({"id": scenario["id"], "inputs": len(scenario.get("inputs", [])), "instantiable": instantiable, "state": state, "pending": pending, "epoch": epoch, "epoch_time_scale": time_contexts.get(epoch, ""), "missing": missing_inputs, "blocked_references": blocked})
        if not scenario.get("inputs"):
            problems.append(f"scenario {scenario['id']!r} names no inputs")
        if epoch not in time_contexts or time_contexts[epoch] not in EPOCH_TIME_SCALES:
            problems.append(f"scenario {scenario['id']!r} epoch {epoch!r} is not a quantity with time context in {EPOCH_TIME_SCALES}")
        if state == "missing_inputs":
            problems.append(f"scenario {scenario['id']!r} cannot instantiate for a consumer and is not declared pending: missing {missing_inputs}, {len(blocked)} composition arcs a consumer cannot follow: {blocked[:3]}")
        elif state == "pending" and instantiable:
            problems.append(f"scenario {scenario['id']!r} instantiates but still declares pending ({pending}); remove the pending note")
        elif state == "pending" and frozen:
            problems.append(f"scenario {scenario['id']!r} is still pending ({pending}) in a {contract.get('status')} contract")
    access = contract.get("observation_access", {})
    for field, level in (access.get("fields") or {}).items():
        if level not in ACCESS_LEVELS:
            problems.append(f"observation field {field!r} level {level!r} is not one of {ACCESS_LEVELS}")
    for row in contract.get("exclusions", []):
        missing = [key for key in ("excluded", "reason", "limits_claims") if not row.get(key)]
        if missing:
            problems.append(f"exclusion {row.get('excluded')!r} lacks {missing}")
    verdict = {"scenarios": len(scenario_rows), "instantiable": sum(r["state"] == "instantiable" for r in scenario_rows), "pending": sum(r["state"] == "pending" for r in scenario_rows), "missing_inputs": sum(r["state"] == "missing_inputs" for r in scenario_rows), "frozen": frozen}
    return {"problems": problems, "quantities": quantity_rows, "scenarios": scenario_rows, "verdict": verdict}


def awaiting_approval(contract: dict[str, Any], report: dict[str, Any], published_roots: tuple[str, ...] = PUBLISHED_ROOTS) -> tuple[set[str], set[str]]:
    """Target releases the contract names under a published root before their approval lands, and the scenarios that miss nothing else."""
    awaiting = {entry["release"] for entry in ((contract.get("mission") or {}).get("targets") or {}).values() if entry.get("release") and any(_under(Path(entry["release"]), root) for root in published_roots) and not Path(entry["release"]).exists()}
    waiting = {row["id"] for row in report["scenarios"] if row["missing"] and set(row["missing"]) <= awaiting and not row["blocked_references"]}
    return awaiting, waiting


def problems_beyond_approval(report: dict[str, Any], waiting: set[str]) -> list[str]:
    """The validation problems that remain once scenarios waiting only on a release approval are set aside."""
    return [problem for problem in report["problems"] if not any(problem.startswith(f"scenario {name!r} ") for name in waiting)]

