#!/usr/bin/env python
"""Run the NVIDIA Asset Validator over a stage and summarise its issues by severity, category and rule.

This is the engine `omni.asset_validator` ships, running here as a host CPU-only stage so the validation lane
does not need the GPU. Warnings are reported and counted, never suppressed: the count is the number that tells
a later week whether the rebuild improved the asset.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# The plugin system logs its whole startup at INFO on import, which would bury the stage's own reporting.
logging.getLogger("usd_validation_nvidia").setLevel(logging.WARNING)
logging.getLogger("usd_validation_nvidia._plugins").setLevel(logging.WARNING)

from usd_validation_nvidia import IssueSeverity, ValidationEngine  # noqa: E402


def severity_name(issue: Any) -> str:
    """Return an issue's severity as a plain name."""
    raw = getattr(issue, "severity", None)
    if raw is None:
        return "UNKNOWN"
    return getattr(raw, "name", str(raw)).upper()


def rule_name(issue: Any) -> str:
    """Return the rule that raised an issue."""
    rule = getattr(issue, "rule", None)
    if rule is None:
        return "unknown_rule"
    return getattr(rule, "__name__", None) or type(rule).__name__


def issue_location(issue: Any) -> str:
    """Return where an issue points, as a path when the validator recorded one."""
    at = getattr(issue, "at", None)
    if at is None:
        return ""
    return str(getattr(at, "path", None) or at)


def issue_prim_path(issue: Any) -> str:
    """Return the prim path an issue attaches to, empty for stage-level findings."""
    at = getattr(issue, "at", None)
    prim_id = getattr(at, "prim_id", None)
    path = getattr(prim_id, "path", None)
    return str(path) if path is not None else ""


def summarise(issues: list[Any], *, sample: int = 25) -> dict[str, Any]:
    """Group issues by severity and by rule, with per-rule severities and a bounded sample of messages, so the totals are citable."""
    by_severity = Counter(severity_name(issue) for issue in issues)
    by_rule = Counter(rule_name(issue) for issue in issues)
    by_rule_severity: dict[str, Counter[str]] = {}
    samples: dict[str, list[str]] = {}
    for issue in issues:
        rule = rule_name(issue)
        by_rule_severity.setdefault(rule, Counter())[severity_name(issue)] += 1
        kept = samples.setdefault(rule, [])
        if len(kept) < sample:
            location = issue_location(issue)
            kept.append(f"{getattr(issue, 'message', '')} at={location}" if location else str(getattr(issue, "message", "")))
    return {
        "total": len(issues),
        "by_severity": dict(sorted(by_severity.items())),
        "by_rule": dict(by_rule.most_common()),
        "by_rule_severity": {rule: dict(sorted(counts.items())) for rule, counts in sorted(by_rule_severity.items())},
        "samples": samples,
        "sample_size": sample,
    }


def run(stage_path: Path, *, disable_rules: tuple[str, ...] = (), sample: int = 25) -> dict[str, Any]:
    """Validate one stage and return its issue summary plus a bounded sample of the issues themselves."""
    engine = ValidationEngine()
    for rule in disable_rules:
        engine.disable_rule(rule)

    results = engine.validate(str(stage_path))
    issues: list[Any] = []
    for result in results if isinstance(results, list) else [results]:
        issues.extend(list(getattr(result, "issues", []) or []))

    summary = summarise(issues, sample=sample)
    summary["stage"] = str(stage_path)
    summary["disabled_rules"] = list(disable_rules)
    summary["errors"] = summary["by_severity"].get(IssueSeverity.ERROR.name, 0) + summary["by_severity"].get(IssueSeverity.FAILURE.name, 0)
    summary["warnings"] = summary["by_severity"].get(IssueSeverity.WARNING.name, 0)
    summary["records"] = [{"rule": rule_name(i), "severity": severity_name(i), "path": issue_prim_path(i), "message": str(getattr(i, "message", ""))} for i in issues]
    return summary


def score_allowlist(records: list[dict[str, str]], allowlist: dict[str, Any], mesh_sets: dict[str, set[str]]) -> dict[str, Any]:
    """Match every finding against the mesh- and issue-specific allowlist; anything unmatched is unexplained and fails the bar."""
    entries: dict[str, dict[str, Any]] = allowlist.get("rules", {}) or {}
    for rule, entry in entries.items():
        named = entry.get("mesh_set")
        if named is not None and named not in mesh_sets:
            raise KeyError(f"allowlist rule {rule} names mesh_set {named!r} which the caller did not supply")
    allowed_by_rule: dict[str, int] = {}
    affected: dict[str, set[str]] = {}
    unexplained: list[dict[str, str]] = []
    for record in records:
        entry = entries.get(record["rule"])
        matches = entry is not None and record["severity"] == str(entry.get("severity", "")).upper()
        if matches and entry.get("mesh_set") is not None:
            matches = record["path"] in mesh_sets[entry["mesh_set"]]
        if matches and entry.get("message_patterns"):
            matches = any(pattern in record["message"] for pattern in entry["message_patterns"])
        if matches:
            allowed_by_rule[record["rule"]] = allowed_by_rule.get(record["rule"], 0) + 1
            affected.setdefault(record["rule"], set()).add(record["path"] or "<stage>")
        else:
            unexplained.append(record)
    return {
        "allowed": sum(allowed_by_rule.values()),
        "allowed_by_rule": dict(sorted(allowed_by_rule.items())),
        "affected_meshes": {rule: sorted(paths) for rule, paths in sorted(affected.items())},
        "unexplained": len(unexplained),
        "unexplained_errors": sum(1 for r in unexplained if r["severity"] in ("ERROR", "FAILURE")),
        "unexplained_records": unexplained,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="USD stage to validate")
    parser.add_argument("--out", type=Path, required=True, help="where the JSON summary is written")
    parser.add_argument("--sample", type=int, default=25, help="how many issue messages to keep in the summary")
    parser.add_argument("--disable-rule", action="append", default=[], help="rule name to disable, repeatable")
    parser.add_argument("--max-errors", type=int, default=0, help="error-severity issues tolerated before this stage fails")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    print(f"[VALIDATE start] stage={args.stage} engine=usd_validation_nvidia disabled_rules={len(args.disable_rule)} max_errors={args.max_errors}", flush=True)

    summary = run(args.stage, disable_rules=tuple(args.disable_rule), sample=args.sample)
    summary["elapsed_s"] = round(time.perf_counter() - started, 3)

    for severity, count in summary["by_severity"].items():
        print(f"[VALIDATE step] severity={severity} issues={count:,}", flush=True)
    for rule, count in summary["by_rule"].items():
        print(f"[VALIDATE step] rule={rule} issues={count:,}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(args.out)

    within_budget = summary["errors"] <= args.max_errors
    status = "MEASURED" if within_budget else "FAILED"
    print(
        f"[VALIDATE done] status={status} issues={summary['total']:,} errors={summary['errors']:,} warnings={summary['warnings']:,} "
        f"out={args.out} elapsed_s={summary['elapsed_s']:,.1f}",
        flush=True,
    )
    return 0 if within_budget else 1


if __name__ == "__main__":
    sys.exit(main())
