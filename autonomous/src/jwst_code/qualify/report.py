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
               "qualify_measure.json")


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
        gate = status["campaign"].get("gate")
        if gate is not None:   # a campaign judged on the gate (recipe.Campaign.gate)
            return ("GREEN", []) if gate.get("green") else ("RED", list(gate.get("reasons") or ["gate not evaluated"]))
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
    for section in ("flights", "smokes", "matrix"):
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


def _number(value, digits=3):
    try:
        return f"{float(value):.{digits}f}" if value not in (None, "", "nan") and float(value) == float(value) else "n/a"
    except (TypeError, ValueError):
        return str(value)


def _flights_table(block: dict[str, Any], *, compared: bool) -> list[str]:
    head = "| Run | State | Steps | Coverage | 0.95 at (s) | MAE (m) | Closest (m) | Events | Gate app./green |"
    head += " Byte-identical | Reasons |" if compared else " Reasons |"
    lines = [head, "| --- |" + " --- |" * (head.count("|") - 2)]
    for name, record in block.get("runs", {}).items():
        s = record.get("summary", {}); j = record.get("judgement", {})
        cells = [name, str(s.get("state")), str(s.get("steps")), _number(s.get("coverage")), _number(s.get("time_to_target_s"), 1),
                 _number(s.get("standoff_mae_m"), 4), _number(s.get("min_range_m"), 2), str(s.get("events")),
                 f"{s.get('gate_applicable')}/{s.get('gate_green')}"]
        if compared:
            cells.append(str(j.get("byte_identical")))
        cells.append("; ".join(j.get("reasons", [])))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def campaign_comparison(campaign_rows: dict[str, dict[str, float]], reference_rows: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    """Per metric: means over the campaign and the reference, and the paired bootstrap difference where seeds match."""
    import math
    import numpy as np
    from autonomous.evaluation.metrics import bootstrap_gap_ci

    paired = sorted(set(campaign_rows) & set(reference_rows))
    rows = []
    for key, label, digits in (*runs.CAMPAIGN_METRICS, ("events", "safety events", 0), ("abort_success", "abort succeeded (fraction)", 2),
                               ("at_bar", "nominal flights at coverage >= 0.95 (fraction)", 2),
                               ("camera_coverage", "camera-aware coverage, labelled surface (fraction)", 3),
                               ("camera_reachable_coverage", "camera-aware coverage of the reachable surface (fraction)", 3),
                               ("camera_coverage_ceiling", "camera coverage ceiling: reachable share of the labelled surface", 3),
                               *runs.LEDGER_METRICS):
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
    for scene, block in (camp.get("gate") or {}).get("scenes", {}).items():
        lines += [f"**Gate over the campaign, {scene}: {'GREEN' if block['gate_green'] else 'RED'}** ({block['episodes']} episodes: "
                  f"{block['nominal_episode_count']} nominal, {block['abort_episode_count']} with an injected abort; mean standoff "
                  f"MAE {_number(block['mean_standoff_mae_m'], 3)} m)" + (f"; failed: {', '.join(block['failed_checks'])}" if block["failed_checks"] else "") + ".", ""]
    comparison = camp.get("comparison") or []
    if comparison:
        lines += [f"**Against the reference runs** `{camp.get('reference')}` ({camp.get('reference_count', 0)} runs, byte-identical to "
                  f"`{status.get('baseline', {}).get('tag')}`). Difference is campaign minus reference, paired by scene and seed, "
                  "with a 95 % percentile bootstrap interval over the paired flights.", "",
                  "| Metric | Reference mean (n) | Campaign mean (n) | Difference | 95 % interval | Pairs |", "| --- | --- | --- | --- | --- | --- |"]
        for row in comparison:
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


def render_matrix(status: dict[str, Any]) -> str:
    """The variation-matrix report: one row per combination and seed, with what each feature had to achieve."""
    ident = status.get("identity", {}); matrix = status.get("matrix", {})
    names = [f["name"] for f in matrix.get("features", [])]
    seeds = ", ".join(f"{s} (abort)" if a else str(s) for s, a in matrix.get("seeds", []))
    lines = [f"# Variation matrix on `{ident.get('head')}` ({status.get('branch', '?')}): **{status.get('verdict')}**", ""]
    if status.get("reasons"):
        lines += [f"{len(status['reasons'])} flight(s) not green; reasons per flight in the table.", ""]
    lines += [f"Every combination of {len(names)} optional features ({', '.join(names)}) on the {matrix.get('scene')} scene, "
              f"seeds {seeds}: {matrix.get('flights')} flights flown, each {matrix.get('max_steps'):,} steps on the ideal "
              f"8 N / 6 N m vehicle. Tree `{ident.get('tree')}`, head `{ident.get('head')}`, "
              f"started {status.get('started_at')}, finished {status.get('finished_at')}.", ""]
    reused = matrix.get("reused_from")
    if reused:
        lines += [f"{reused['flights']} flight(s) judged from the earlier run `{reused['root']}` (head "
                  f"`{(reused.get('identity') or {}).get('head')}`) and not flown again; every flight flown in both is "
                  f"marked byte-identical or DIFFERS in the log and in `latest.json`.", ""]
    for feature in matrix.get("features", []):
        switch = " ".join(feature["extra_args"]) or f"survey_mode={feature['survey_mode']}"
        lines.append(f"- `{feature['name']}`: {feature['note']} (`{switch}`)")
    block = status.get("levels", {}).get("matrix", {})
    records = block.get("runs", {})
    green = sum(1 for r in records.values() if r.get("judgement", {}).get("green"))
    lines += ["", f"**Flights:** {block.get('state')}, {green}/{len(records)} green", "",
              "| Features | Seed | Steps | Ended | Coverage | Abort ok | Close-up started/completed/timeout | Reserve fired "
              "| Propellant (kg) | Events | Reasons |", "| --- |" + " --- |" * 10]
    for record in records.values():
        s = record.get("summary", {}); j = record.get("judgement", {}); ev = s.get("step_events") or {}
        lines.append("| " + " | ".join([
            "+".join(record.get("features", [])) or "(none)", f"{record.get('seed')}{' abort' if record.get('abort') else ''}",
            str(s.get("steps")), str(s.get("termination_reason")), _number(s.get("coverage")),
            str(s.get("abort_success")) if record.get("abort") else "",
            f"{ev.get('close_up_started_event', '')}/{ev.get('close_up_completed_event', '')}/{ev.get('close_up_timeout_event', '')}",
            str(ev.get("propellant_reserve_event", "")), _number(s.get("propellant_used_kg"), 4), str(s.get("events")),
            "; ".join(j.get("reasons", []))]) + " |")
    lines += ["", f"Outputs: `{status.get('output_root')}`; published: `{status.get('published', '')}`", ""]
    return "\n".join(lines)


def render_summary(status: dict[str, Any]) -> str:
    """A short Markdown summary a merge request can link."""
    if status.get("campaign"):
        return render_campaign(status)
    if status.get("matrix"):
        return render_matrix(status)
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
    for section, title, compared in (("flights", "Gate flights", True), ("smokes", "Capability smokes", False)):
        block = levels.get(section)
        if not block:
            continue
        lines += [f"**{title}:** {block.get('state')}", ""] + _flights_table(block, compared=compared) + [""]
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
