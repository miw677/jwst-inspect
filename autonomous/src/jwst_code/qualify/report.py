"""The status file every run writes, the verdict rule, the Markdown summary, and publication to the team folder."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from qualify.slurm import run_command

STATUS_SCHEMA = "g3-qualification-status-v1"
TEAM_ROOT = Path("/data/groups/autonomous/runs/qualify")
TEAM_GROUP = "jwst-autonomous"
SMALL_FILES = ("status.json", "gate.json", "episodes.csv", "manifest.json", "propellant_ledger.csv", "drift.json",
               "qualify_measure.json")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def verdict(status: dict[str, Any]) -> tuple[str, list[str]]:
    """RED if anything judged failed; INCOMPLETE if a level ran but did not finish; GREEN otherwise."""
    reasons: list[str] = []
    incomplete = False
    tests = status.get("levels", {}).get("tests")
    if tests:
        if tests.get("state") == "red":
            reasons.append(f"tests: {tests.get('failed')} failed")
        elif tests.get("state") == "incomplete":
            incomplete = True
    cli = status.get("levels", {}).get("cli")
    if cli and cli.get("state") == "red":
        reasons.append(f"cli: {cli.get('reason')}")
    for section in ("flights", "smokes"):
        block = status.get("levels", {}).get(section)
        if not block:
            continue
        for name, record in block.get("runs", {}).items():
            judgement = record.get("judgement", {})
            if judgement.get("green") is False:
                if record.get("summary", {}).get("state") in (None, "missing", "running"):
                    incomplete = True
                else:
                    reasons.append(f"{name}: " + "; ".join(judgement.get("reasons", [])))
    if reasons:
        return "RED", reasons
    if incomplete:
        return "INCOMPLETE", ["a level did not finish"]
    return "GREEN", []


def finalize(status: dict[str, Any]) -> dict[str, Any]:
    status["finished_at"] = utc_now()
    status["verdict"], status["reasons"] = verdict(status)
    return status


def render_summary(status: dict[str, Any]) -> str:
    """A short Markdown summary a merge request can link."""
    ident = status.get("identity", {})
    lines = [f"# Qualification of `{ident.get('head')}` ({status.get('branch', '?')}): **{status.get('verdict')}**", ""]
    if status.get("reasons"):
        lines += ["Reasons: " + "; ".join(status["reasons"]), ""]
    lines += [f"Tree `{ident.get('tree')}`, head `{ident.get('head')}`, modified files {ident.get('modified')}, "
              f"level {status.get('level')}{' (full)' if status.get('full') else ''}, started {status.get('started_at')}, "
              f"finished {status.get('finished_at')}. Baseline `{status.get('baseline', {}).get('tag')}` "
              f"(`{status.get('baseline', {}).get('main')}`).", ""]
    levels = status.get("levels", {})
    if "tests" in levels:
        t = levels["tests"]
        lines += [f"**Tests:** {t.get('state')}: {t.get('passed')} passed, {t.get('failed')} failed "
                  f"(job {t.get('job_id')}, log `{t.get('log')}`).", ""]
    if "cli" in levels:
        c = levels["cli"]
        lines += [f"**CLI:** {c.get('state')}: " + ", ".join(f"{x['name']} exit {x['returncode']}" for x in c.get("checks", [])), ""]
    def number(value, digits=3):
        try:
            return f"{float(value):.{digits}f}" if value not in (None, "", "nan") and float(value) == float(value) else "n/a"
        except (TypeError, ValueError):
            return str(value)
    for section, title, compared in (("flights", "Gate flights", True), ("smokes", "Capability smokes", False)):
        block = levels.get(section)
        if not block:
            continue
        head = "| Run | State | Steps | Coverage | 0.95 at (s) | MAE (m) | Closest (m) | Events | Gate app./green |"
        head += " Byte-identical | Reasons |" if compared else " Reasons |"
        lines += [f"**{title}:** {block.get('state')}", "", head, "| --- |" + " --- |" * (head.count("|") - 2)]
        for name, record in block.get("runs", {}).items():
            s = record.get("summary", {}); j = record.get("judgement", {})
            cells = [name, str(s.get("state")), str(s.get("steps")), number(s.get("coverage")), number(s.get("time_to_target_s"), 1),
                     number(s.get("standoff_mae_m"), 4), number(s.get("min_range_m"), 2), str(s.get("events")),
                     f"{s.get('gate_applicable')}/{s.get('gate_green')}"]
            if compared:
                cells.append(str(j.get("byte_identical")))
            cells.append("; ".join(j.get("reasons", [])))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [f"Outputs: `{status.get('output_root')}`; published: `{status.get('published', '')}`", ""]
    return "\n".join(lines)


def write_status(output_root: Path, status: dict[str, Any]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "latest.json"
    path.write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
    (output_root / "summary.md").write_text(render_summary(status), encoding="utf-8")
    return path


def publish(output_root: Path, destination: Path, *, execute: Callable | None = None) -> Path:
    """Copy the small files of every run plus latest.json and summary.md to the team folder, group-readable."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("latest.json", "summary.md"):
        if (output_root / name).is_file():
            shutil.copy2(output_root / name, destination / name)
    for run_dir in sorted(p for p in output_root.iterdir() if p.is_dir()):
        target = destination / run_dir.name
        copied = False
        for name in SMALL_FILES:
            if (run_dir / name).is_file():
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_dir / name, target / name)
                copied = True
        if not copied and run_dir.name == "logs":
            shutil.copytree(run_dir, target, dirs_exist_ok=True)
    for log in output_root.glob("*.log"):
        shutil.copy2(log, destination / log.name)
    run_command(["chgrp", "-R", TEAM_GROUP, str(destination)], execute=execute)
    run_command(["chmod", "-R", "g+rX,o-rwx", str(destination)], execute=execute)
    return destination
