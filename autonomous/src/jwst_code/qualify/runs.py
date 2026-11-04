"""Read one recorded flight and judge completion, applicable gate sections and explicit baseline equivalence.

Completion is read from ``status.json``, never from a job's exit code: a Slurm step can end with exit 0 before
the flight finishes (the launcher-step fault seen on 2026-09-30). Every number comes from the files the
recorder wrote; nothing here runs a policy or a simulator.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qualify import recipe
from qualify.baseline import HASHED_FILES, compare_additive_schema, expected_hashes, sha256_of
from autonomous.environment.segment_nbv_planner import SAMPLES_PER_REGION, SEGMENT_REGIONS, SEGMENT_TELEMETRY_DEFAULTS

EVENT_FIELDS = (
    "keepout_violation_count", "corridor_violation_count", "velocity_violation_count",
    "angular_velocity_violation_count", "outside_range_count", "collision_count",
)
EPISODE_FIELDS = (
    "steps", "final_coverage", "time_to_coverage_target_s", "standoff_mae_m", "min_range_m",
    "p95_pointing_error_deg", "max_speed_mps", "abort_injected", "abort_success", "abort_response_time_s",
    "episode_id", "termination_reason", "safety_failed", "hover_completed_count", "abort_completed_count",
    "path_length_m", "inspection_task_count", "completed_task_count", "region_visit_count",
    "completed_region_visit_count", *EVENT_FIELDS, *SEGMENT_TELEMETRY_DEFAULTS, "task_success", "duration_s",
)
MISSION_FIELDS = (
    "mass_kg", "max_thrust_n", "max_torque_nm", "velocity_limit_mps", "latency_steps", "survey_mode",
    "observation_delay_steps", "command_delay_steps", "relative_motion_model", "cw_mean_motion_radps",
    "close_up_trigger_step", "inspection_mode", "segment_regions", "segment_coverage_target", "stop_on_coverage_target",
)
# The only telemetry columns the stop step may change on its row: the recorder's end-of-episode rewrite.
STOP_ROW_FIELDS = ("episode_status", "termination_reason")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() == "true"


@dataclass
class RunReading:
    """Everything the judgement needs from one run directory."""

    name: str
    directory: Path
    state: str = "missing"
    error: str = ""
    episode: dict[str, Any] = field(default_factory=dict)
    gate_applicable: bool | None = None
    gate_green: bool | None = None
    failed_checks: list[str] = field(default_factory=list)
    mission: dict[str, Any] = field(default_factory=dict)
    thruster_model: bool = False
    scene_mode: str | None = None
    published_assets: dict[str, Any] | None = None
    u2_path: str | None = None
    u2_validation: dict[str, Any] | None = None
    source_table_entries: int = 0
    hashes: dict[str, str] = field(default_factory=dict)
    ledger: dict[str, Any] | None = None
    drift: dict[str, Any] | None = None
    gate_sections: dict[str, Any] = field(default_factory=dict)
    inspection_tasks: list[dict[str, Any]] = field(default_factory=list)
    surface_samples: dict[str, Any] | None = None
    surface_sample_count: int | None = None
    artifact_errors: list[str] = field(default_factory=list)

    @property
    def completed(self) -> bool:
        return self.state == "completed" and bool(self.episode)

    @property
    def events(self) -> int:
        return sum(int(value) for key in EVENT_FIELDS
                   if math.isfinite(value := _as_float(self.episode.get(key, 0))))


def validate_u2_package(package: Path) -> dict[str, Any]:
    """Run the receiver validator every U2 package ships (standard library only), the way Group 2 checks a handoff."""
    tool = package / "tools" / "u2_native_validation.py"
    if not tool.is_file():
        return {"ran": False, "passed": False, "counts": "", "failed": ["tools/u2_native_validation.py missing"]}
    try:
        result = subprocess.run([sys.executable, str(tool), str(package)], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ran": False, "passed": False, "counts": "", "failed": [f"validator did not run: {error}"]}
    lines = (result.stdout + result.stderr).splitlines()
    counts = next((line for line in lines if line.startswith("PASS=")), "")
    failed = [line.split()[1] for line in lines if line.startswith("FAIL ") and len(line.split()) > 1]
    return {"ran": True, "passed": result.returncode == 0, "counts": counts, "failed": failed}


def read_run(directory: Path) -> RunReading:
    """Read status, gate, the last episode row, the manifest's mission, hashes, the ledger and a drift check."""
    reading = RunReading(name=directory.name, directory=directory)
    status = _read_json(directory / "status.json")
    if status is None:
        return reading
    reading.state = str(status.get("state", "missing"))
    reading.error = str(status.get("error") or "")
    try:
        with (directory / "episodes.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            reading.episode = {k: rows[-1].get(k) for k in EPISODE_FIELDS}
    except OSError:
        pass
    gate = _read_json(directory / "gate.json")
    if gate is not None:
        reading.gate_applicable = gate.get("applicable")
        reading.gate_green = gate.get("gate_green")
        reading.failed_checks = [k for k, v in (gate.get("checks") or {}).items() if v is False]
        reading.gate_sections = gate.get("sections") or {}
    manifest = _read_json(directory / "manifest.json")
    if manifest is not None:
        mission = manifest.get("mission") or {}
        reading.mission = {k: mission.get(k) for k in MISSION_FIELDS}
        reading.thruster_model = mission.get("thruster_model") is not None
        reading.scene_mode = (manifest.get("scene") or {}).get("group1_scene_mode")
        reading.published_assets = ((manifest.get("scene") or {}).get("source_contract") or {}).get("published_assets")
        reading.u2_path = ((manifest.get("runtime") or {}).get("u2_handoff") or {}).get("path")
        if reading.u2_path:
            reading.u2_validation = validate_u2_package(Path(reading.u2_path))
        reading.source_table_entries = len(manifest.get("source_sha256") or {})
    _read_regional_artifacts(reading, manifest or {})
    for name in HASHED_FILES:
        if (directory / name).is_file():
            reading.hashes[name] = sha256_of(directory / name)
    ledger_path = directory / "propellant_ledger.csv"
    if ledger_path.is_file():
        try:
            with ledger_path.open(newline="", encoding="utf-8") as handle:
                ledger_rows = list(csv.DictReader(handle))
            reading.ledger = ledger_rows[-1] if ledger_rows else {}
        except OSError:
            reading.ledger = None
    reading.drift = _read_json(directory / "drift.json")
    return reading


def _read_regional_artifacts(reading: RunReading, manifest: dict[str, Any]) -> None:
    """Read published regional evidence without requiring the large telemetry stream to be copied."""
    from autonomous.evaluation.metrics import load_inspection_history

    directory = reading.directory
    if (directory / "inspection_tasks.json").is_file():
        try:
            histories = load_inspection_history(directory, run_id=manifest.get("run_id"))
            reading.inspection_tasks = [{"episode_id": episode, **task}
                                        for episode, tasks in histories.items() for task in tasks]
        except (OSError, ValueError, TypeError, KeyError) as error:
            reading.artifact_errors.append(f"inspection_tasks.json: {error}")
    path = directory / "surface_samples.json"
    if path.is_file():
        reading.surface_samples = _read_json(path)
        evidence = reading.surface_samples or {}
        if evidence.get("samples_file") != "surface_samples.npz":
            reading.artifact_errors.append("surface_samples.json: unsupported samples_file")
        elif not (directory / "surface_samples.npz").is_file():
            reading.artifact_errors.append("surface_samples.npz missing")
        elif sha256_of(directory / "surface_samples.npz") != evidence.get("samples_sha256"):
            reading.artifact_errors.append("surface_samples.npz hash does not match provenance")
        else:
            import numpy as np
            try:
                with np.load(directory / "surface_samples.npz", allow_pickle=False) as samples:
                    ids, regions = samples["sample_id"], samples["region_id"]
                    if (tuple(evidence.get("region_names", ())) != SEGMENT_REGIONS
                            or len(ids) != SAMPLES_PER_REGION * len(SEGMENT_REGIONS)
                            or not np.array_equal(ids, np.arange(len(ids)))
                            or regions.shape != ids.shape
                            or set(regions.tolist()) != set(range(len(SEGMENT_REGIONS)))
                            or any(np.count_nonzero(regions == index) != SAMPLES_PER_REGION
                                   for index in range(len(SEGMENT_REGIONS)))
                            or samples["position_m"].shape != (len(ids), 3)
                            or samples["normal"].shape != (len(ids), 3)
                            or not np.isfinite(samples["position_m"]).all()
                            or not np.isfinite(samples["normal"]).all()):
                        raise ValueError("invalid component sample IDs, families or geometry shape")
                    recorded_count = reading.episode.get("total_sample_count")
                    if recorded_count not in (None, "") and len(ids) != _as_float(recorded_count):
                        raise ValueError("sample population differs from episodes.csv")
                    reading.surface_sample_count = len(ids)
            except (OSError, ValueError, KeyError, TypeError) as error:
                reading.artifact_errors.append(f"surface_samples.npz: {error}")

def u2_reasons(reading: RunReading) -> list[str]:
    """Why a flight's U2 handoff package is not acceptable: it never started, or it fails the validator it ships."""
    if not reading.u2_path:
        return ["manifest runtime.u2_handoff.path missing (U2 export did not start)"]
    if not (reading.u2_validation or {}).get("passed"):
        failed = (reading.u2_validation or {}).get("failed") or ["unknown"]
        return ["U2 package fails its shipped validator: " + ", ".join(failed[:4])
                + (f" ({reading.u2_validation['counts']})" if (reading.u2_validation or {}).get("counts") else "")]
    return []


def published_pin_reasons(reading: RunReading) -> list[str]:
    """Why a scene read in place from a published version did not record this checkout's pin of every version its wrapper names."""
    from interface.group1.asset_baseline import published_scene_assets
    from interface.group1.group1_adapter import GROUP1_SCENE_FILES
    from interface.runtime_assets import published_assets_metadata

    if reading.scene_mode not in GROUP1_SCENE_FILES:
        return [f"manifest scene.group1_scene_mode = {reading.scene_mode!r} names no Group 1 wrapper"]
    names = published_scene_assets(GROUP1_SCENE_FILES[reading.scene_mode])
    if not names:
        return [f"the {reading.scene_mode} wrapper composes no pinned published version"]
    if not isinstance(reading.published_assets, dict):
        return ["manifest scene.source_contract.published_assets missing (the published version was not recorded)"]
    expected = published_assets_metadata(names)
    recorded = reading.published_assets.get("entries") or {}
    reasons = [f"manifest scene.source_contract.published_assets.entries.{name} = {recorded.get(name)!r}, expected {expected['entries'][name]!r}"
               for name in names if recorded.get(name) != expected["entries"][name]]
    if reading.published_assets.get("pins_sha256") != expected["pins_sha256"]:
        reasons.append(f"manifest scene.source_contract.published_assets.pins_sha256 = {reading.published_assets.get('pins_sha256')!r}, "
                       f"expected {expected['pins_sha256']!r}")
    return reasons


def judge_flight(reading: RunReading, flight: recipe.Flight, baseline: dict[str, Any] | None) -> dict[str, Any]:
    """Judge a gate flight at the recorded bar and report byte identity separately from additive-schema equality."""
    reasons: list[str] = []
    if not reading.completed:
        reasons.append(f"not completed (state {reading.state}{': ' + reading.error if reading.error else ''})")
        return {"green": False, "byte_identical": None, "reasons": reasons}
    episode = reading.episode
    if _as_float(episode.get("steps")) != recipe.MAX_STEPS:
        reasons.append(f"steps {episode.get('steps')} != {recipe.MAX_STEPS}")
    if reading.events:
        reasons.append(f"{reading.events} safety event(s): " + ", ".join(
            f"{k}={episode[k]}" for k in EVENT_FIELDS if _as_float(episode.get(k, 0)) > 0))
    if _as_bool(episode.get("safety_failed")):
        reasons.append("safety_failed")
    if flight.abort:
        if not _as_bool(episode.get("abort_injected")) or not _as_bool(episode.get("abort_success")):
            reasons.append("injected abort missing or not completed")
    else:
        regional = reading.gate_sections.get("regional", {}).get("applicable") is True
        total = reading.gate_sections.get("total", {}).get("applicable", not regional)
        if total and not _as_float(episode.get("final_coverage")) >= recipe.COVERAGE_TARGET:
            reasons.append(f"coverage {episode.get('final_coverage')} below {recipe.COVERAGE_TARGET}")
        if reading.gate_applicable is not True or reading.gate_green is not True:
            reasons.append(f"gate applicable={reading.gate_applicable} green={reading.gate_green} "
                           f"failed={reading.failed_checks}")
        if regional:
            reasons.extend(reading.artifact_errors)
            if not reading.inspection_tasks:
                reasons.append("inspection_tasks.json missing or contains no valid tasks")
            if not reading.surface_samples:
                reasons.append("surface_samples.json missing or invalid")
    if "--u2-handoff" in flight.extra_args:
        reasons += u2_reasons(reading)
    byte_identical: bool | None = None
    comparison = {"legacy_fields_identical": None, "comparison": None}
    if flight.compare_with_baseline and baseline is not None:
        expected = expected_hashes(baseline, flight.name)
        if expected is None:
            byte_identical = None
            reasons.append("no baseline run to compare with")
        else:
            differing = [f for f in HASHED_FILES if reading.hashes.get(f) != expected[f]]
            byte_identical = not differing
            if differing:
                comparison = compare_additive_schema(reading.directory, baseline, flight.name)
                if not comparison["legacy_fields_identical"]:
                    reasons.append("differs from the baseline: " + ", ".join(differing))
                    reasons.extend(comparison["reasons"])
            else:
                comparison["comparison"] = "byte_identical"
    return {**comparison, "green": not reasons, "byte_identical": byte_identical, "reasons": reasons,
            "gate_sections": reading.gate_sections}


def judge_smoke(reading: RunReading, flight: recipe.Flight, *, tree: Path | None = None,
                gate: dict[str, Any] | None = None, runs_root: Path | None = None) -> dict[str, Any]:
    """Judge a capability smoke: it completed, and the output records what the capability claims.

    ``tree``, ``gate`` and ``runs_root`` serve the perception-gate smoke: the qualified checkout, its preflight
    record and the session's runs folder (its ungated twin, judged byte for byte, and the reported jwst-050 prefix).
    ``runs_root`` also holds the stop-on-target smoke's reference flight.
    """
    reasons: list[str] = []
    if not reading.completed:
        reasons.append(f"not completed (state {reading.state}{': ' + reading.error if reading.error else ''})")
        return {"green": False, "reasons": reasons}
    expectation = recipe.SMOKE_EXPECTATIONS.get(flight.name, {})
    gated: dict[str, Any] = {}
    steps = flight.max_steps or recipe.MAX_STEPS
    if "stop_on_target" in expectation:
        # Ends before the budget by design; where it ends is judged against its unstopped reference flight.
        stop_reasons, gated["stop_on_target"] = stop_on_target_reasons(
            reading, steps, expectation["stop_on_target"]["reference"], runs_root)
        reasons += stop_reasons
    elif _as_float(reading.episode.get("steps")) != steps:
        reasons.append(f"steps {reading.episode.get('steps')} != {steps}")
    if reading.events:
        reasons.append(f"{reading.events} safety event(s)")
    if _as_bool(reading.episode.get("safety_failed")):
        reasons.append("safety_failed")
    for key, value in expectation.get("mission", {}).items():
        if key == "thruster_model":
            if not reading.thruster_model:
                reasons.append("manifest mission has no thruster_model")
        elif reading.mission.get(key) != value:
            reasons.append(f"manifest mission.{key} = {reading.mission.get(key)!r}, expected {value!r}")
    if expectation.get("ledger") == "propellant_used":
        used = _as_float((reading.ledger or {}).get("propellant_used_kg"))
        if not (used > 0):
            reasons.append("propellant ledger shows no propellant used")
    for key, value in expectation.get("episode", {}).items():
        if _as_float(reading.episode.get(key)) != float(value):
            reasons.append(f"episodes.csv {key} = {reading.episode.get(key)!r}, expected {value!r}")
    if expectation.get("abort_success") and not _as_bool(reading.episode.get("abort_success")):
        reasons.append("injected abort did not complete")
    if expectation.get("drift_class_met"):
        if reading.drift is None:
            reasons.append("drift.json missing (drift check not run)")
        elif not reading.drift.get("target_class_met"):
            reasons.append(f"drift class not met: final {reading.drift.get('final_drift_m')} m")
    if "coverage_at_least" in expectation and not (
            _as_float(reading.episode.get("final_coverage")) >= expectation["coverage_at_least"]):
        reasons.append(f"coverage {reading.episode.get('final_coverage')} below {expectation['coverage_at_least']}")
    if "scene_mode" in expectation and reading.scene_mode != expectation["scene_mode"]:
        reasons.append(f"manifest scene.group1_scene_mode = {reading.scene_mode!r}, expected {expectation['scene_mode']!r}")
    if expectation.get("regional_artifacts"):
        reasons.extend(reading.artifact_errors)
        if not reading.inspection_tasks:
            reasons.append("inspection_tasks.json missing or contains no valid tasks")
        if not reading.surface_samples:
            reasons.append("surface_samples.json missing or invalid")
        expected_count = expectation.get("surface_sample_count")
        if expected_count is not None and reading.surface_sample_count != expected_count:
            reasons.append(f"surface_samples.npz sample count = {reading.surface_sample_count!r}, expected {expected_count}")
        for name in ("common", "regional"):
            section = reading.gate_sections.get(name, {})
            if not section.get("applicable"):
                reasons.append(f"gate section {name} missing or not applicable")
            elif name == "common" and (section.get("safety_passed") is not True
                                        or section.get("status") in {"failed", "unavailable"}):
                reasons.append("common gate checks did not pass")
            elif name == "regional" and any(section.get("checks", {}).get(check) is not True for check in (
                    "authoritative_history_complete", "valid_visit_evidence")):
                reasons.append("regional gate has missing or invalid visit evidence")
    if expectation.get("u2_package"):
        reasons += u2_reasons(reading)
    if expectation.get("published_pins"):
        reasons += published_pin_reasons(reading)
    if "perception_gate" in expectation:
        # it reads the archive through qualify.capture, which imports this module
        from qualify import perception_gate_smoke

        gate_reasons, record = perception_gate_smoke.gate_reasons(
            reading, flight, expectation["perception_gate"], tree=tree, gate=gate, runs_root=runs_root)
        reasons += gate_reasons
        gated["perception_gate"] = record
    if "ungated_twin_of" in expectation:
        from qualify import perception_gate_smoke

        twin_reasons, record = perception_gate_smoke.twin_reasons(reading, flight)
        reasons += twin_reasons
        gated["ungated_twin"] = record
    return {"green": not reasons, "reasons": reasons,
            "regional_completion_passed": reading.gate_sections.get("regional", {}).get("passed"), **gated}


def _telemetry_lines(path: Path) -> list[str]:
    """A telemetry file's lines, header first; empty when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []


def _line_row(lines: list[str], index: int) -> dict[str, str]:
    """Telemetry line ``index`` (1 = the first step) by column name; empty when the file has no such line."""
    if not lines or index >= len(lines):
        return {}
    return dict(zip(next(csv.reader([lines[0]])), next(csv.reader([lines[index]]))))


def stop_on_target_reasons(reading: RunReading, max_steps: int, reference: str,
                           runs_root: Path | None) -> tuple[list[str], dict[str, Any]]:
    """Why the stop-on-target smoke did not end where its unstopped reference flight (same seed, same session) succeeds.

    The stopped flight ends as mission_success before the budget, with task_success and a time to the target equal to its
    duration (the stop falls on the crossing step). Its telemetry rows before the stop equal the reference's line for
    line, its last row differs only in STOP_ROW_FIELDS, and the reference reached the target at that same duration.
    """
    from qualify.perception_gate_smoke import _prefix   # it imports this module through qualify.capture

    episode = reading.episode
    steps, duration = _as_float(episode.get("steps")), _as_float(episode.get("duration_s"))
    record: dict[str, Any] = {"reference": reference, "stop_step": episode.get("steps"), "max_steps": max_steps}
    reasons: list[str] = []
    if episode.get("termination_reason") != "mission_success":
        reasons.append(f"termination_reason {episode.get('termination_reason')!r}, expected 'mission_success'")
    within = 1 <= steps < max_steps
    if not within:
        reasons.append(f"steps {episode.get('steps')} not below the {max_steps}-step budget")
    if not _as_bool(episode.get("task_success")):
        reasons.append(f"task_success {episode.get('task_success')!r}, expected True")
    if _as_float(episode.get("time_to_coverage_target_s")) != duration:
        reasons.append(f"time_to_coverage_target_s {episode.get('time_to_coverage_target_s')} != duration_s "
                       f"{episode.get('duration_s')}: the flight did not stop on the step it reached the target")
    other = Path(runs_root) / reference if runs_root is not None else None
    if other is None or not all((other / name).is_file() for name in HASHED_FILES):
        reasons.append(f"the reference flight {reference} left no {' and '.join(HASHED_FILES)} in this session; "
                       "the stop step is unjudged")
        return reasons, record
    with (other / "episodes.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    reached = rows[-1].get("time_to_coverage_target_s") if rows else None
    record["reference_time_to_coverage_target_s"] = reached
    if _as_float(reached) != duration:
        reasons.append(f"{reference} reached the target at {reached} s, the stop came at duration_s "
                       f"{episode.get('duration_s')}")
    if not within:
        return reasons, record
    stop = int(steps)
    ours, theirs = _telemetry_lines(reading.directory / "telemetry.csv"), _telemetry_lines(other / "telemetry.csv")
    if len(ours) - 1 != stop:
        reasons.append(f"telemetry.csv holds {len(ours) - 1} rows for a {stop}-step flight")
    prefix = _prefix(reading.directory / "telemetry.csv", other / "telemetry.csv", stop - 1)
    record["prefix"] = prefix
    if not prefix["header_equal"] or prefix["identical"] != stop - 1:
        first = prefix["first_difference"]
        where = f" (first at step {first['step']} in {first['columns']})" if first else ""
        reasons.append(f"telemetry rows 1..{stop - 1}: {prefix['identical']} equal {reference}'s{where}")
    mine, theirs_last = _line_row(ours, stop), _line_row(theirs, stop)
    differing = sorted(name for name in set(mine) | set(theirs_last)
                       if mine.get(name) != theirs_last.get(name) and name not in STOP_ROW_FIELDS)
    record["stop_row_differing"] = differing
    if not mine or not theirs_last or differing:
        reasons.append(f"telemetry row {stop} differs from {reference}'s beyond {', '.join(STOP_ROW_FIELDS)}: "
                       + (", ".join(differing[:12]) if differing else "a row is missing"))
    return reasons, record


# Metrics a campaign compares with the reference runs: (episodes.csv column, label, decimals).
CAMPAIGN_METRICS = (
    ("final_coverage", "coverage", 3), ("time_to_coverage_target_s", "0.95 reached at (s)", 1),
    ("standoff_mae_m", "standoff MAE (m)", 4), ("min_range_m", "closest approach (m)", 2),
    ("p95_pointing_error_deg", "pointing p95 (deg)", 2), ("max_speed_mps", "max speed (m/s)", 3),
    ("path_length_m", "path length (m)", 1),
    # Regional inspection (blank on total-mode flights; the report shows a metric only when a flight recorded it).
    ("inspection_task_count", "inspection tasks requested", 2), ("completed_task_count", "inspection tasks completed", 2),
    ("region_visit_count", "regional visits requested", 2), ("completed_region_visit_count", "regional visits completed", 2),
    ("region_visit_coverage", "last visit coverage", 3),
    *((f"{region}_sample_coverage", f"{region} sample coverage", 3)
      for region in ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")),
)
REGIONAL_METRIC_KEYS = tuple(key for key, _, _ in CAMPAIGN_METRICS if key in (
    "inspection_task_count", "completed_task_count", "region_visit_count", "completed_region_visit_count", "region_visit_coverage")
    or key.endswith("_sample_coverage"))
LEDGER_METRICS = (("propellant_used_kg", "propellant used (kg)", 4), ("delta_v_used_mps", "delta-v used (m/s)", 3),
                  ("thruster_impulse_ns", "thruster impulse (N s)", 1))


def campaign_metrics(reading: RunReading) -> dict[str, float]:
    """Per-flight numbers for the campaign comparison (NaN where a flight did not record a value)."""
    episode = reading.episode
    out = {key: _as_float(episode.get(key)) for key, _, _ in CAMPAIGN_METRICS}
    out["events"] = float(reading.events) if episode else math.nan
    injected = _as_bool(episode.get("abort_injected"))
    out["abort_success"] = (1.0 if _as_bool(episode.get("abort_success")) else 0.0) if injected else math.nan
    out["at_bar"] = math.nan if injected else (1.0 if out["final_coverage"] >= recipe.COVERAGE_TARGET else 0.0)
    for key, _, _ in LEDGER_METRICS:
        out[key] = _as_float((reading.ledger or {}).get(key))
    if episode.get("inspection_mode") != "segment_total_nbv":
        # A total-mode flight records zero tasks and visits; only a regional flight has regional metrics to compare.
        for key in REGIONAL_METRIC_KEYS:
            out[key] = math.nan
    return out


def summary_row(reading: RunReading) -> dict[str, Any]:
    """Compact numbers for the report."""
    e = reading.episode
    return {
        "state": reading.state, "steps": e.get("steps"), "coverage": e.get("final_coverage"),
        "time_to_target_s": e.get("time_to_coverage_target_s"), "standoff_mae_m": e.get("standoff_mae_m"),
        "min_range_m": e.get("min_range_m"), "events": reading.events if e else None,
        "abort_injected": e.get("abort_injected"), "abort_success": e.get("abort_success"),
        "gate_applicable": reading.gate_applicable, "gate_green": reading.gate_green,
        "gate_sections": reading.gate_sections,
        "inspection_tasks": reading.inspection_tasks,
        "surface_sample_count": reading.surface_sample_count,
        "artifact_errors": reading.artifact_errors,
        "path_length_m": e.get("path_length_m"), "inspection_mode": e.get("inspection_mode"),
        "region_visit_coverage": e.get("region_visit_coverage"), "active_region": e.get("active_region"),
        "telemetry_sha256": reading.hashes.get("telemetry.csv"), "episodes_sha256": reading.hashes.get("episodes.csv"),
        **({"u2_validation": reading.u2_validation["counts"]} if reading.u2_validation else {}),
    }
