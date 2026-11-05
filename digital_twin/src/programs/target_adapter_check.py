#!/usr/bin/env python
"""Judge one target layer against the newest frozen target adapter schema and the release it describes, as a separately named check of the release gate.

A target reaches every shared stage through its layer, so a release is only as described as its layer is: every
required key declared, no key the schema does not classify, every file it names present, its disclosure readable, and
its shape bars its own and the ones the release's scene contract was written with. Headless and CPU-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from dtlib import gaterows

CHECK = "target_adapter"
SCHEMA_GLOB = "target_adapter_schema_v*.yaml"
SCHEMA_PREFIX = "target_adapter_schema_v"
DIRECTORY_SUFFIX = "_DIR"


def row(name: str, expected: str, measured: str, threshold: str, passed: bool | None, detail: list[str] | None = None, *, blocked: bool = False) -> dict[str, Any]:
    """One line of this check."""
    return gaterows.row(CHECK, name, expected, measured, threshold, passed, detail, blocked=blocked)


def newest_schema(interface_dir: Path) -> Path:
    """The adapter schema with the highest version in an interface directory."""
    found = sorted(interface_dir.glob(SCHEMA_GLOB), key=lambda p: tuple(int(part) for part in p.stem.removeprefix(SCHEMA_PREFIX).split("_")))
    if not found:
        raise FileNotFoundError(f"no {SCHEMA_GLOB} in {interface_dir}")
    return found[-1]


def value(entry: Any) -> Any:
    """A knob's value, whether the layer wrote it bare or with a note beside it."""
    return entry.get("value") if isinstance(entry, dict) else entry


def located(text: str, root: Path) -> Path:
    """A path a layer names, resolved against the package root when relative, as the layer contract says."""
    path = Path(text)
    return path if path.is_absolute() else root / path


def shape_keys(schema: dict[str, Any], knobs: dict[str, Any], section: str) -> list[str]:
    """The required keys of the shape section that a layer states as a whole number: its shape bars."""
    return [key for key in schema["sections"][section].get("required") or [] if isinstance(value(knobs.get(key)), int) and not isinstance(value(knobs.get(key)), bool)]


def check_target(target: str, *, root: Path, contract: Path, layer_path: Path | None = None, schema_path: Path | None = None, shape_section: str = "geometry_and_shape") -> dict[str, Any]:
    """Judge one target; `layer_path` replaces the target's own layer, for a fixture derived from it."""
    schema_path = schema_path or newest_schema(root / "interface" / "v2")
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    layer_path = layer_path or root / schema["layer_contract"]["file"].replace("<target>", target)
    layer = yaml.safe_load(layer_path.read_text(encoding="utf-8")) or {}
    knobs = layer.get("knobs") or {}
    sections = schema["sections"]
    required = [key for section in sections.values() for key in section.get("required") or []]
    classified = set(required) | {key for section in sections.values() for key in section.get("target_specific") or []}
    rows = [row("schema", "the newest adapter schema is frozen", f"{schema_path.name} status {schema.get('status')}", "frozen", schema.get("status") == "frozen")]

    top = {"layer": layer.get("layer"), "target": layer.get("target")}
    rows.append(row("identity", f"layer 'target' for target {target!r}", f"layer {top['layer']!r} for target {top['target']!r}", "equal", top == {"layer": "target", "target": target}))

    missing = [key for key in required if key not in knobs]
    rows.append(row("required_keys", f"{len(required)} required keys declared", f"{len(required) - len(missing)} declared, {len(missing)} missing", "0 missing", not missing, missing))

    unclassified = sorted(set(knobs) - classified)
    rows.append(row("classified_keys", "every key of the layer is classified by the schema", f"{len(knobs) - len(unclassified)} classified, {len(unclassified)} not", "0 unclassified", not unclassified, unclassified))

    named = {key: str(value(knobs[key])) for key in required if key in knobs and isinstance(value(knobs[key]), str)}
    # a location has a directory in it; a bare name with a suffix is what a file will be called, not where one is
    files = {key: text for key, text in named.items() if not key.endswith(DIRECTORY_SUFFIX) and "/" in text and Path(text).suffix and "," not in text}
    absent = [f"{key}: {text}" for key, text in files.items() if not located(text, root).is_file()]
    rows.append(row("named_files", f"{len(files)} files the required keys name are present", f"{len(files) - len(absent)} present, {len(absent)} absent", "0 absent", not absent, absent))
    directories = {key: text for key, text in named.items() if key.endswith(DIRECTORY_SUFFIX)}
    gone = [f"{key}: {text}" for key, text in directories.items() if not located(text, root).is_dir()]
    # a target may truthfully ship no directory of some kind, so their presence is stated for the reader and not judged
    rows.append(row("named_directories", "reported, not judged", f"{len(directories) - len(gone)} present, {len(gone)} absent", "none", None, gone))

    card = (schema.get("discrepancy_disclosure") or {}).get("cards", {}).get(target)
    if not card:
        rows.append(row("disclosure", "a discrepancy disclosure for the target", "none named by the schema", "named", False))
    else:
        path = located(card["path"], root)
        heading = f"## {card['section']}" if card.get("section") else ""
        readable = path.is_file() and (not heading or heading in path.read_text(encoding="utf-8"))
        rows.append(row("disclosure", f"the disclosure resolves{' and carries ' + repr(heading) if heading else ''}", "resolves" if readable else f"does not resolve: {path}", "resolves", readable))

    bars = shape_keys(schema, knobs, shape_section)
    stated = [key for key in sections[shape_section].get("required") or [] if key in knobs]
    unstated = [key for key in stated if value(knobs[key]) is None]
    negative = [key for key in bars if value(knobs[key]) < 0]
    rows.append(row("shape_bars", "every shape bar is stated by the layer as a whole number, none left to a default", f"{len(bars)} stated, {len(unstated)} left blank, {len(negative)} negative", "0 blank, 0 negative", bool(bars) and not unstated and not negative, unstated + negative))

    if not contract.is_file():
        rows.append(row("contract_agreement", "the release's scene contract", "absent", "present", False, [f"no scene contract at {contract}"]))
    elif unstated or not bars:
        rows.append(row("contract_agreement", "shape bars compared with the release's scene contract", "shape bars unusable", "usable", False, blocked=True))
    else:
        components = {c["name"]: c for c in yaml.safe_load(contract.read_text(encoding="utf-8")).get("components") or []}
        disagreements = []
        for key in bars:
            stated_count, component = value(knobs[key]), components.get(key.lower())
            if component is None:
                if stated_count != 0:
                    disagreements.append(f"{key}={stated_count} but the contract has no component {key.lower()}")
            elif component.get("compare") != "exactly" or int(component.get("count", -1)) != stated_count:
                disagreements.append(f"{key}={stated_count} but the contract requires {component.get('compare')} {component.get('count')} of {key.lower()}")
        rows.append(row("contract_agreement", "each shape bar is the count the release's contract requires, or zero where the contract has no such component", f"{len(bars) - len(disagreements)} of {len(bars)} agree", "all agree", not disagreements, disagreements))
    return {"check": CHECK, "target": target, "schema": schema_path.name, "layer": str(layer_path), "contract": str(contract), "passed": gaterows.passed(rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True)
    parser.add_argument("--root", type=Path, required=True, help="the package root relative layer paths resolve against")
    parser.add_argument("--contract", type=Path, required=True, help="the scene contract the release ships")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when a row fails, for a dry run")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"[TARGET ADAPTER start] target={args.target} root={args.root} contract={args.contract}", flush=True)
    result = check_target(args.target, root=args.root, contract=args.contract)
    for line in result["rows"]:
        print(f"[TARGET ADAPTER {line['status']}] {line['check']} expected={line['expected']} measured={line['measured']} threshold={line['threshold']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[TARGET ADAPTER done] status={'MEASURED' if result['passed'] else 'FAILED'} passed={result['passed']} schema={result['schema']} rows={len(result['rows'])} failed={gaterows.failed(result['rows']) or 'none'} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if result["passed"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
