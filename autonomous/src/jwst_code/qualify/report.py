"""The status file every run writes, the verdict rule, the Markdown summary, and publication to the team folder."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from qualify import runs
from qualify.slurm import run_command

STATUS_SCHEMA = "g3-qualification-status-v1"
TEAM_ROOT = Path("/data/groups/autonomous/runs/qualify")
TEAM_GROUP = "jwst-autonomous"
SMALL_FILES = ("status.json", "gate.json", "episodes.csv", "manifest.json", "propellant_ledger.csv", "drift.json",
               "qualify_measure.json", "inspection_tasks.json", "surface_samples.json", "surface_samples.npz", "capture.json",
               "perception_gate.jsonl")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def verdict(status: dict[str, Any]) -> tuple[str, list[str]]:
    """RED if anything judged failed; INCOMPLETE if a level ran but did not finish; GREEN otherwise.

    A campaign is a measurement, not a gate: it is MEASURED once every flight completed, whatever the numbers say.
    """
    reasons: list[str] = []
    incomplete = False
    if status.get("campaign"):
        flights = status.get("levels", {}).get("flights", {}).get("runs", {})
        missing = [n for n, r in flights.items() if r.get("summary", {}).get("state") != "completed"]
        if missing or not flights:
            return "INCOMPLETE", [f"{len(missing)} flight(s) not completed: {missing[:6]}"] if flights else ["no flights"]
        return "MEASURED", []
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
    capture = status.get("levels", {}).get("capture")
    if capture:
        judgement = capture.get("judgement")
        if judgement is None or (judgement.get("green") is False and judgement.get("incomplete")):
            incomplete = True
        elif judgement.get("green") is False:
            reasons.append("capture smoke: " + "; ".join(judgement.get("reasons", [])))
    export = status.get("u2_export")
    if export:
        reasons += [f"u2 export: {problem}" for problem in export.get("problems", [])]
        if "flights_included" not in export:
            incomplete = True
    if reasons:
        return "RED", reasons
    if incomplete:
        return "INCOMPLETE", ["a level did not finish"]
    return "GREEN", []


def finalize(status: dict[str, Any]) -> dict[str, Any]:
    status["finished_at"] = utc_now()
    status["verdict"], status["reasons"] = verdict(status)
    return status


def _number(value, digits=3):
    try:
        return f"{float(value):.{digits}f}" if value not in (None, "", "nan") and float(value) == float(value) else "n/a"
    except (TypeError, ValueError):
        return str(value)


def _flights_table(block: dict[str, Any], *, compared: bool) -> list[str]:
    head = "| Run | State | Steps | Coverage | 0.95 at (s) | MAE (m) | Closest (m) | Events | Gate app./green | Common / Total / Regional |"
    head += " Byte-identical | Original CSV fields identical | Reasons |" if compared else " Reasons |"
    lines = [head, "| --- |" + " --- |" * (head.count("|") - 2)]
    for name, record in block.get("runs", {}).items():
        s = record.get("summary", {}); j = record.get("judgement", {})
        cells = [name, str(s.get("state")), str(s.get("steps")), _number(s.get("coverage")), _number(s.get("time_to_target_s"), 1),
                 _number(s.get("standoff_mae_m"), 4), _number(s.get("min_range_m"), 2), str(s.get("events")),
                 f"{s.get('gate_applicable')}/{s.get('gate_green')}",
                 " / ".join(s.get("gate_sections", {}).get(section, {}).get("status", "legacy")
                            for section in ("common", "total", "regional"))]
        if compared:
            cells.append(str(j.get("byte_identical")))
            cells.append(str(j.get("legacy_fields_identical")))
        cells.append("; ".join(j.get("reasons", [])))
        lines.append("| " + " | ".join(cells) + " |")
    regional_runs = {name: record for name, record in block.get("runs", {}).items()
                     if record.get("summary", {}).get("inspection_tasks")}
    if regional_runs:
        lines += ["", "Regional visits (fresh coverage for each command):", "",
                  "| Run | Episode | Task | Visit | Region | Coverage | Target | Status |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, record in regional_runs.items():
            for task in record["summary"]["inspection_tasks"]:
                for visit in task.get("visits", []):
                    lines.append("| " + " | ".join(map(str, (
                        name, task.get("episode_id"), task.get("inspection_task_id"), visit.get("region_visit_id"),
                        visit.get("region"), _number(visit.get("coverage")), _number(task.get("segment_coverage_target")),
                        visit.get("status"),
                    ))) + " |")
    return lines


def campaign_comparison(campaign_rows: dict[str, dict[str, float]], reference_rows: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    """Per metric: means over the campaign and the reference, and the paired bootstrap difference where seeds match."""
    import math
    import numpy as np
    from autonomous.evaluation.metrics import bootstrap_gap_ci

    paired = sorted(set(campaign_rows) & set(reference_rows))
    rows = []
    for key, label, digits in (*runs.CAMPAIGN_METRICS, ("events", "safety events", 0), ("abort_success", "abort succeeded (fraction)", 2),
                               ("at_bar", "nominal flights at coverage >= 0.95 (fraction)", 2), *runs.LEDGER_METRICS):
        camp = np.array([m.get(key, math.nan) for m in campaign_rows.values()], dtype=float)
        ref = np.array([m.get(key, math.nan) for m in reference_rows.values()], dtype=float)
        row = {"key": key, "label": label, "digits": digits,
               "campaign_mean": float(np.nanmean(camp)) if np.isfinite(camp).any() else math.nan, "campaign_n": int(np.isfinite(camp).sum()),
               "reference_mean": float(np.nanmean(ref)) if np.isfinite(ref).any() else math.nan, "reference_n": int(np.isfinite(ref).sum()),
               "difference": math.nan, "ci_low": math.nan, "ci_high": math.nan, "pairs": 0}
        a = np.array([reference_rows[n].get(key, math.nan) for n in paired], dtype=float)
        b = np.array([campaign_rows[n].get(key, math.nan) for n in paired], dtype=float)
        keep = np.isfinite(a) & np.isfinite(b)
        row["pairs"] = int(keep.sum())
        if row["pairs"] >= 2:
            gap, low, high = bootstrap_gap_ci(a[keep], b[keep], paired=True, resamples=2000, seed=0)
            row.update(difference=float(gap), ci_low=float(low), ci_high=float(high))
        rows.append(row)
    return rows


def render_campaign(status: dict[str, Any]) -> str:
    """The campaign report: the capability's numbers beside the reference runs, then every flight."""
    ident = status.get("identity", {}); camp = status.get("campaign", {})
    lines = [f"# Campaign `{camp.get('name')}` on `{ident.get('head')}` ({status.get('branch', '?')}): **{status.get('verdict')}**", ""]
    if status.get("reasons"):
        lines += ["Reasons: " + "; ".join(status["reasons"]), ""]
    lines += [f"{camp.get('note', '')}. Scenes {', '.join(camp.get('scenes', []))}; launcher arguments "
              f"`{' '.join(camp.get('extra_args', [])) or '(none)'}`; survey mode `{camp.get('survey_mode')}`; "
              f"{len(status.get('levels', {}).get('flights', {}).get('runs', {}))} flights at the gate's seeds and abort schedule. "
              f"Tree `{ident.get('tree')}`, head `{ident.get('head')}`, started {status.get('started_at')}, finished {status.get('finished_at')}.", ""]
    comparison = camp.get("comparison") or []
    if comparison:
        lines += [f"**Against the reference runs** `{camp.get('reference')}` ({camp.get('reference_count', 0)} runs, byte-identical to "
                  f"`{status.get('baseline', {}).get('tag')}`). Difference is campaign minus reference, paired by scene and seed, "
                  "with a 95 % percentile bootstrap interval over the paired flights.", "",
                  "| Metric | Reference mean (n) | Campaign mean (n) | Difference | 95 % interval | Pairs |", "| --- | --- | --- | --- | --- | --- |"]
        for row in comparison:
            if row["campaign_n"] == 0 and row["reference_n"] == 0:
                continue   # a metric no flight recorded (regional columns on total flights, ledgers without a valve model)
            d = row["digits"]
            lines.append(f"| {row['label']} | {_number(row['reference_mean'], d)} ({row['reference_n']}) | {_number(row['campaign_mean'], d)} ({row['campaign_n']}) | "
                         f"{_number(row['difference'], d)} | {_number(row['ci_low'], d)} to {_number(row['ci_high'], d)} | {row['pairs']} |")
        lines.append("")
    else:
        lines += [f"No reference runs were readable at `{camp.get('reference')}`; campaign numbers only.", ""]
    block = status.get("levels", {}).get("flights")
    if block:
        lines += [f"**Flights:** {block.get('state')} (the gate's bar applied for information; a campaign does not fail on it)", ""]
        lines += _flights_table(block, compared=False); lines.append("")
    lines += [f"Outputs: `{status.get('output_root')}`; published: `{status.get('published', '')}`", ""]
    return "\n".join(lines)


def render_summary(status: dict[str, Any]) -> str:
    """A short Markdown summary a merge request can link."""
    if status.get("campaign"):
        return render_campaign(status)
    ident = status.get("identity", {})
    export = status.get("u2_export") or {}
    heading = f"U2 export `{export.get('scene')}` of" if export else "Qualification of"
    lines = [f"# {heading} `{ident.get('head')}` ({status.get('branch', '?')}): **{status.get('verdict')}**", ""]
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
    for section, title, compared in (("flights", "Gate flights", True), ("smokes", "Capability smokes", False)):
        block = levels.get(section)
        if not block:
            continue
        lines += [f"**{title}:** {block.get('state')}", ""] + _flights_table(block, compared=compared) + [""]
        lines += [line for record in block.get("runs", {}).values()
                  if (line := _gate_summary(record.get("judgement", {}).get("perception_gate")))]
    if levels.get("capture"):
        lines += [_capture_summary(levels["capture"]), ""]
    if status.get("retries"):
        lines += ["Re-flown once after an Isaac startup abort (launcher exit 134 before the first step): "
                  + ", ".join(f"{name} (first job {r.get('first_job')})" for name, r in status["retries"].items()), ""]
    if export:
        lines += [f"**Group 2 dataset:** `{export.get('dataset')}`: {export.get('flights_included', 0)} flights "
                  f"({export.get('nominal', 0)} nominal, {export.get('abort', 0)} with the injected abort), "
                  f"{(export.get('bytes') or 0) / 1e6:.0f} MB; excluded {len(export.get('excluded') or [])}; "
                  f"private paths in {len(export.get('private_path_hits') or {})} file(s); "
                  f"camera boresight (body) {export.get('camera_boresight_body')}."
                  + (" Problems: " + "; ".join(export["problems"]) if export.get("problems") else ""), ""]
    lines += [f"Outputs: `{status.get('output_root')}`; published: `{status.get('published', '')}`", ""]
    return "\n".join(lines)


def _gate_summary(gate: dict[str, Any] | None) -> str:
    """One line for the perception-gate smoke's reported numbers; empty for every other smoke."""
    if not gate:
        return ""
    decisions = ", ".join(f"{name} {count}" for name, count in sorted((gate.get("decisions") or {}).items())) or "none"
    agreement = gate.get("decision_agreement") or {}
    prefix = gate.get("prefix_vs_reference")
    reference = (f"telemetry prefix vs {Path(prefix['reference']).parent.name} {prefix['identical']}/{prefix['compared']} "
                 "rows identical" if prefix else "no headless flight of the same seed in this session")
    twin = gate.get("ungated_twin")
    twin_text = ("no ungated twin to compare with" if not twin else
                 f"telemetry and episodes byte-identical to {Path(twin['run']).name}" if not twin.get("differing") else
                 f"{', '.join(twin['differing'])} differ from {Path(twin['run']).name}")
    return (f"**Perception gate smoke:** {gate.get('captures', 0)} captures, decisions {decisions}"
            + (f" (acting and counterfactual agree on {agreement['agree']}/{agreement['compared']})" if agreement else "")
            + f", would-override rows {gate.get('would_override_rows')}, mean inference {gate.get('inference_s_mean')} s, "
            f"{twin_text}; {reference}.\n")


def _capture_summary(capture: dict[str, Any]) -> str:
    archive = capture.get("archive") or {}
    flight = capture.get("flight") or {}
    pairs = ", ".join(f"{name} {entry.get('pairs')}" for name, entry in archive.items()) or "none"
    validators = ", ".join(f"{name} FAIL {entry['counts']['fail']}" if entry.get("counts") else f"{name} no report"
                           for name, entry in (capture.get("validators") or {}).items()) or "none"
    timing = (archive.get("optionA") or {}).get("timing") or {}
    reasons = (capture.get("judgement") or {}).get("reasons") or []
    return (f"**Capture smoke:** {capture.get('state')}: flight {flight.get('state')} ({flight.get('steps')} steps), pairs {pairs}; "
            f"validators {validators}; per-pair non-render remainder first/last {timing.get('remainder_first_s')} / "
            f"{timing.get('remainder_last_s')} s, renders {timing.get('render_mean_s')} s per pair; run `{capture.get('run_id')}`."
            + (" Reasons: " + "; ".join(reasons) if reasons else ""))


def write_status(output_root: Path, status: dict[str, Any]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "latest.json"
    path.write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
    (output_root / "summary.md").write_text(render_summary(status), encoding="utf-8")
    return path


def publish(output_root: Path, destination: Path, *, execute: Callable | None = None) -> Path:
    """Copy the small files of every run plus latest.json and summary.md to the team folder, group-readable."""
    destination.mkdir(parents=True, exist_ok=True)
    # Preserve the team's flat published contract and accept earlier flat scratch results too.
    structured = (output_root / "reports/latest.json").is_file()
    reports = output_root / "reports" if structured else output_root
    runs = output_root / "runs" if structured else output_root
    for name in ("latest.json", "summary.md"):
        if (reports / name).is_file():
            shutil.copy2(reports / name, destination / name)
    for run_dir in sorted(p for p in runs.iterdir() if p.is_dir()):
        target = destination / run_dir.name
        copied = False
        for name in SMALL_FILES:
            if (run_dir / name).is_file():
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_dir / name, target / name)
                copied = True
        if not copied and run_dir.name == "logs":
            shutil.copytree(run_dir, target, dirs_exist_ok=True)
    logs = output_root / "logs" if structured else output_root
    for log in logs.glob("*.log"):
        shutil.copy2(log, destination / log.name)
    if structured and (logs / "cli").is_dir():
        shutil.copytree(logs / "cli", destination / "cli", dirs_exist_ok=True)
    run_command(["chgrp", "-R", TEAM_GROUP, str(destination)], execute=execute)
    run_command(["chmod", "-R", "g+rX,o-rwx", str(destination)], execute=execute)
    return destination
