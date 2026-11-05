#!/usr/bin/env python3
"""Check the Group 1 claims registry (G1-30): its structure, and that every claim resolves to the sealed record, criterion or JSON value it names.

Structure is checked everywhere. Resolution reads the group records tree and the package's proof sets and documents; evidence marked `arrives_with` an open request is reported pending while its path is absent, and `--strict` makes pending a failure once that request has merged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "dt-claims-registry-v1"
HYPOTHESIS_STATUSES = {"supported", "supported_with_limits", "open", "refuted"}
CLAIM_KINDS = {"quantitative", "negative", "limitation", "qualitative"}
RECORD_EVIDENCE = {"acceptance", "value", "record_file"}
EVIDENCE_TYPES = RECORD_EVIDENCE | {"proof_set", "document"}
OPS = {"equals", "length", "max", "min"}


@dataclass(frozen=True)
class Finding:
    claim: str
    state: str
    detail: str


def roots() -> dict[str, Path]:
    """Records and package roots; each is an environment knob with a documented default."""
    return {
        "records": Path(os.environ.get("DT_RECORDS_ROOT", "/data/groups/digital_twin/records")),
        "package": Path(os.environ.get("DT_CLAIMS_PACKAGE_ROOT", str(PACKAGE_ROOT))),
    }


def load(path: Path) -> dict[str, Any]:
    """The registry as parsed YAML."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def structure_errors(registry: dict[str, Any], package_root: Path) -> list[str]:
    """Every structural defect: schema, unique ids, resolvable references, and evidence a claim's kind requires."""
    errors: list[str] = []
    if registry.get("schema") != SCHEMA:
        errors.append(f"schema {registry.get('schema')!r} is not {SCHEMA}")
    thresholds = {t["id"] for t in registry.get("thresholds", [])}
    hypotheses = {h["id"]: h for h in registry.get("hypotheses", [])}
    for section in ("thresholds", "hypotheses", "claims", "planned_runs"):
        ids = [entry["id"] for entry in registry.get(section, [])]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            errors.append(f"{section} repeat ids {duplicates}")
    for threshold in registry.get("thresholds", []):
        if not threshold.get("source"):
            errors.append(f"{threshold['id']} names no source")
    for hid, hypothesis in hypotheses.items():
        if hypothesis.get("status") not in HYPOTHESIS_STATUSES:
            errors.append(f"{hid} status {hypothesis.get('status')!r}")
        question = package_root / "research/questions" / f"{hypothesis.get('question')}.md"
        if not question.is_file():
            errors.append(f"{hid} question {hypothesis.get('question')!r} has no file")
        errors.extend(f"{hid} metric {m} is not a threshold" for m in hypothesis.get("metrics", []) if m not in thresholds)
    backed = dict.fromkeys(hypotheses, False)
    for claim in registry.get("claims", []):
        cid = claim["id"]
        if claim.get("hypothesis") not in hypotheses:
            errors.append(f"{cid} hypothesis {claim.get('hypothesis')!r} is not registered")
        else:
            backed[claim["hypothesis"]] = True
        if claim.get("kind") not in CLAIM_KINDS:
            errors.append(f"{cid} kind {claim.get('kind')!r}")
        evidence = claim.get("evidence") or []
        types = {e.get("type") for e in evidence}
        if not types <= EVIDENCE_TYPES:
            errors.append(f"{cid} evidence types {sorted(types - EVIDENCE_TYPES)}")
        if claim.get("kind") in {"quantitative", "limitation"} and not types & RECORD_EVIDENCE:
            errors.append(f"{cid} is {claim['kind']} and cites no sealed record")
        if not evidence:
            errors.append(f"{cid} cites no evidence")
        for item in evidence:
            if item.get("type") in RECORD_EVIDENCE and not str(item.get("record", "")).startswith("runs/"):
                errors.append(f"{cid} record {item.get('record')!r} is not under records/runs")
            for check in item.get("checks", []):
                if check.get("op") not in OPS:
                    errors.append(f"{cid} check op {check.get('op')!r}")
    for hid, hypothesis in hypotheses.items():
        if hypothesis.get("status") in {"supported", "supported_with_limits", "refuted"} and not backed[hid]:
            errors.append(f"{hid} is {hypothesis['status']} with no claim behind it")
    for run in registry.get("planned_runs", []):
        if run.get("hypothesis") not in hypotheses:
            errors.append(f"{run['id']} hypothesis {run.get('hypothesis')!r} is not registered")
        if run.get("threshold") not in thresholds:
            errors.append(f"{run['id']} threshold {run.get('threshold')!r} is not registered")
    return errors


def lookup(document: Any, key: str) -> Any:
    """The value at a dotted key; a missing step raises KeyError naming the key."""
    value = document
    for step in key.split("."):
        if not isinstance(value, dict) or step not in value:
            raise KeyError(key)
        value = value[step]
    return value


def check_value(actual: Any, op: str, expected: Any) -> bool:
    """Whether one recorded value meets one check."""
    if op == "equals":
        return actual == expected
    if op == "length":
        return len(actual) == expected
    if op == "max":
        return float(actual) <= float(expected)
    return float(actual) >= float(expected)


def acceptance_verdicts(document: dict[str, Any]) -> dict[str, str]:
    """Criterion verdicts from either acceptance layout: a criteria list, or the gate-count summary the clearance judge writes."""
    if "criteria" in document:
        return {c["id"]: c["verdict"] for c in document["criteria"]}
    whole = document.get("green") is True and document.get("verdict") == "PASS" and document.get("passed_gates") == document.get("gates")
    return {"gates": "PASS" if whole else "FAIL"}


def resolve_item(item: dict[str, Any], bases: dict[str, Path]) -> tuple[str, str]:
    """One evidence item as (state, detail), with state RESOLVED, PENDING or FAILED."""
    kind = item["type"]
    if kind in {"proof_set", "document"}:
        path = bases["package"] / item["path"]
        target = path / "manifest.json" if kind == "proof_set" else path
        if not target.is_file():
            if item.get("arrives_with"):
                return "PENDING", f"{item['path']} arrives with {item['arrives_with']}"
            return "FAILED", f"{item['path']} is absent"
        if kind == "document" and item["contains"] not in target.read_text(encoding="utf-8"):
            return "FAILED", f"{item['path']} does not state {item['contains']!r}"
        return "RESOLVED", item["path"]
    record = bases["records"] / item["record"]
    if not (record / "seal.json").is_file():
        return "FAILED", f"{item['record']} is not a sealed record"
    if kind == "record_file":
        return ("RESOLVED", f"{item['record']}/{item['file']}") if (record / item["file"]).is_file() else ("FAILED", f"{item['file']} is absent")
    if kind == "acceptance":
        path = record / "attempt/outputs/runs" / item["run"] / "reports/acceptance.json"
        verdicts = acceptance_verdicts(json.loads(path.read_text(encoding="utf-8")))
        wanted = list(verdicts) if item["criteria"] == "all" else item["criteria"]
        missing = [c for c in wanted if c not in verdicts]
        failed = [c for c in wanted if verdicts.get(c) != "PASS"]
        if missing or failed or not wanted:
            return "FAILED", f"{item['run']} missing {missing} not passing {failed}"
        return "RESOLVED", f"{item['run']} {len(wanted)} PASS"
    document = json.loads((record / item["file"]).read_text(encoding="utf-8"))
    for check in item["checks"]:
        try:
            actual = lookup(document, check["key"])
        except KeyError:
            return "FAILED", f"{item['file']} has no {check['key']}"
        if not check_value(actual, check["op"], check["value"]):
            return "FAILED", f"{check['key']} {check['op']} {check['value']!r} but recorded {actual!r}"
    return "RESOLVED", f"{item['file']} {len(item['checks'])} checks"


def resolve(registry: dict[str, Any], bases: dict[str, Path]) -> list[Finding]:
    """One finding per evidence item of every claim."""
    findings = []
    for claim in registry.get("claims", []):
        for item in claim.get("evidence", []):
            state, detail = resolve_item(item, bases)
            findings.append(Finding(claim["id"], state, detail))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registry", type=Path, default=PACKAGE_ROOT / "research/claims_registry_v1.yaml")
    parser.add_argument("--structure-only", action="store_true", help="check the registry's structure without reading records")
    parser.add_argument("--strict", action="store_true", help="count evidence pending an open request as a failure")
    args = parser.parse_args(argv)
    bases = roots()
    registry = load(args.registry)
    errors = structure_errors(registry, bases["package"])
    print(f"registry {args.registry} claims={len(registry.get('claims', []))} hypotheses={len(registry.get('hypotheses', []))} planned={len(registry.get('planned_runs', []))} structure_errors={len(errors)}")
    for error in errors:
        print(f"  STRUCTURE {error}")
    if args.structure_only:
        return 1 if errors else 0
    findings = resolve(registry, bases)
    for finding in findings:
        print(f"  {finding.state} {finding.claim} {finding.detail}")
    counts = {state: sum(f.state == state for f in findings) for state in ("RESOLVED", "PENDING", "FAILED")}
    print(f"evidence resolved={counts['RESOLVED']} pending={counts['PENDING']} failed={counts['FAILED']} records={bases['records']}")
    bad = errors or counts["FAILED"] or (args.strict and counts["PENDING"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
