"""Read one recorded flight and judge it: completed, at the bar, and (when it should be) byte-identical.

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
from qualify.baseline import HASHED_FILES, expected_hashes, sha256_of

EVENT_FIELDS = (
    "keepout_violation_count", "corridor_violation_count", "velocity_violation_count",
    "angular_velocity_violation_count", "outside_range_count", "collision_count",
)
EPISODE_FIELDS = (
    "steps", "final_coverage", "time_to_coverage_target_s", "standoff_mae_m", "min_range_m",
    "p95_pointing_error_deg", "max_speed_mps", "abort_injected", "abort_success", "abort_response_time_s",
    "termination_reason", "safety_failed", "hover_completed_count", "abort_completed_count", "return_to_inspect_count",
    "mirror_coverage_fraction", "sunshield_coverage_fraction",
    *EVENT_FIELDS,
)
MISSION_FIELDS = (
    "mass_kg", "max_thrust_n", "max_torque_nm", "velocity_limit_mps", "latency_steps", "survey_mode",
    "observation_delay_steps", "command_delay_steps", "relative_motion_model", "cw_mean_motion_radps",
    "close_up_trigger_step", "propellant_reserve_fraction",
)
SCRIPTED_FIELDS = ("pointing_rate_feedforward",)
# One-step markers counted from telemetry.jsonl for the variation matrix (telemetry.csv does not carry them).
STEP_EVENTS = ("close_up_started_event", "close_up_completed_event", "close_up_aborted_event", "close_up_refused_event",
               "close_up_fuel_refused_event", "close_up_timeout_event", "propellant_reserve_event")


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
    u2_path: str | None = None
    u2_validation: dict[str, Any] | None = None
    source_table_entries: int = 0
    hashes: dict[str, str] = field(default_factory=dict)
    ledger: dict[str, Any] | None = None
    drift: dict[str, Any] | None = None
    scripted: dict[str, Any] = field(default_factory=dict)
    step_events: dict[str, int] | None = None
    survey_area_m2: dict[str, float] = field(default_factory=dict)   # labelled surface areas (camera-aware coverage)
    camera: dict[str, Any] = field(default_factory=dict)   # the last camera_coverage.csv row, if the run has one

    @property
    def completed(self) -> bool:
        return self.state == "completed" and bool(self.episode)

    @property
    def events(self) -> int:
        return sum(int(_as_float(self.episode.get(k, 0)) or 0) for k in EVENT_FIELDS)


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


def count_step_events(path: Path) -> dict[str, int] | None:
    """Count the steps on which each STEP_EVENTS marker is true in a telemetry.jsonl, streaming; None when absent."""
    if not path.is_file():
        return None
    counts = dict.fromkeys(STEP_EVENTS, 0)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if '_event": true' not in line:      # most steps carry no marker; skip parsing them
                continue
            row = json.loads(line)
            for name in STEP_EVENTS:
                counts[name] += row.get(name) is True
    return counts


def read_run(directory: Path, *, step_events: bool = False) -> RunReading:
    """Read status, gate, the last episode row, the manifest's mission, hashes, the ledger and a drift check.

    ``step_events`` also counts the one-step markers of telemetry.jsonl (the variation matrix's close-up and
    reserve checks).
    """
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
    manifest = _read_json(directory / "manifest.json")
    if manifest is not None:
        mission = manifest.get("mission") or {}
        reading.mission = {k: mission.get(k) for k in MISSION_FIELDS}
        reading.scripted = {k: ((manifest.get("config") or {}).get("scripted") or {}).get(k) for k in SCRIPTED_FIELDS}
        reading.thruster_model = mission.get("thruster_model") is not None
        reading.scene_mode = (manifest.get("scene") or {}).get("group1_scene_mode")
        from autonomous.evaluation.coverage_reach import read_camera_coverage
        reading.camera = (read_camera_coverage(directory) or [{}])[-1]
        reading.survey_area_m2 = ((((manifest.get("scene") or {}).get("source_contract") or {}).get("surface_survey") or {})
                                  .get("area_m2") or {})
        reading.u2_path = ((manifest.get("runtime") or {}).get("u2_handoff") or {}).get("path")
        if reading.u2_path:
            reading.u2_validation = validate_u2_package(Path(reading.u2_path))
        reading.source_table_entries = len(manifest.get("source_sha256") or {})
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
    if step_events:
        reading.step_events = count_step_events(directory / "telemetry.jsonl")
    return reading


def judge_flight(reading: RunReading, flight: recipe.Flight, baseline: dict[str, Any] | None) -> dict[str, Any]:
    """Judge a gate flight: completed, at the recorded bar, and byte-identical to the baseline when expected."""
    reasons: list[str] = []
    if not reading.completed:
        reasons.append(f"not completed (state {reading.state}{': ' + reading.error if reading.error else ''})")
        return {"green": False, "byte_identical": None, "reasons": reasons}
    episode = reading.episode
    if int(_as_float(episode.get("steps"))) != flight.steps:
        reasons.append(f"steps {episode.get('steps')} != {flight.steps}")
    if reading.events:
        reasons.append(f"{reading.events} safety event(s): " + ", ".join(
            f"{k}={episode[k]}" for k in EVENT_FIELDS if _as_float(episode.get(k, 0)) > 0))
    if _as_bool(episode.get("safety_failed")):
        reasons.append("safety_failed")
    if flight.abort:
        if not _as_bool(episode.get("abort_injected")) or not _as_bool(episode.get("abort_success")):
            reasons.append("injected abort missing or not completed")
    else:
        if _as_float(episode.get("final_coverage")) < recipe.COVERAGE_TARGET:
            reasons.append(f"coverage {episode.get('final_coverage')} below {recipe.COVERAGE_TARGET}")
        if reading.gate_applicable is not True or reading.gate_green is not True:
            reasons.append(f"gate applicable={reading.gate_applicable} green={reading.gate_green} "
                           f"failed={reading.failed_checks}")
    byte_identical: bool | None = None
    if flight.compare_with_baseline and baseline is not None:
        expected = expected_hashes(baseline, flight.name)
        if expected is None:
            byte_identical = None
            reasons.append("no baseline run to compare with")
        else:
            differing = [f for f in HASHED_FILES if reading.hashes.get(f) != expected[f]]
            byte_identical = not differing
            if differing:
                reasons.append("differs from the baseline: " + ", ".join(differing))
    return {"green": not reasons, "byte_identical": byte_identical, "reasons": reasons}


def judge_smoke(reading: RunReading, flight: recipe.Flight) -> dict[str, Any]:
    """Judge a capability smoke: it completed, and the output records what the capability claims."""
    reasons: list[str] = []
    if not reading.completed:
        reasons.append(f"not completed (state {reading.state}{': ' + reading.error if reading.error else ''})")
        return {"green": False, "reasons": reasons}
    if int(_as_float(reading.episode.get("steps"))) != recipe.MAX_STEPS:
        reasons.append(f"steps {reading.episode.get('steps')} != {recipe.MAX_STEPS}")
    if reading.events:
        reasons.append(f"{reading.events} safety event(s)")
    expectation = recipe.SMOKE_EXPECTATIONS.get(flight.name, {})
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
    if "coverage_at_least" in expectation and _as_float(reading.episode.get("final_coverage")) < expectation["coverage_at_least"]:
        reasons.append(f"coverage {reading.episode.get('final_coverage')} below {expectation['coverage_at_least']}")
    if "scene_mode" in expectation and reading.scene_mode != expectation["scene_mode"]:
        reasons.append(f"manifest scene.group1_scene_mode = {reading.scene_mode!r}, expected {expectation['scene_mode']!r}")
    if expectation.get("u2_package"):
        if not reading.u2_path:
            reasons.append("manifest runtime.u2_handoff.path missing (U2 export did not start)")
        elif not (reading.u2_validation or {}).get("passed"):
            failed = (reading.u2_validation or {}).get("failed") or ["unknown"]
            reasons.append("U2 package fails its shipped validator: " + ", ".join(failed[:4])
                           + (f" ({reading.u2_validation['counts']})" if (reading.u2_validation or {}).get("counts") else ""))
    return {"green": not reasons, "reasons": reasons}


# What each matrix feature must leave in the manifest when it is on, and when it is off (no feature leaks into a
# flight that did not ask for it). Keys are ("mission"|"scripted"|"thruster", field).
MATRIX_RECORD = {
    # The valve model is not a matrix feature (the matrix flies the ideal vehicle); it must stay off in every flight.
    "valves": ({("thruster", "present"): True}, {("thruster", "present"): False}),
    "delays": ({("mission", "observation_delay_steps"): 2, ("mission", "command_delay_steps"): 5},
               {("mission", "observation_delay_steps"): 0, ("mission", "command_delay_steps"): 0}),
    "cw": ({("mission", "relative_motion_model"): "cw"}, {("mission", "relative_motion_model"): "none"}),
    "feedforward": ({("scripted", "pointing_rate_feedforward"): 1.0}, {("scripted", "pointing_rate_feedforward"): 0.0}),
    "close_up": ({("mission", "close_up_trigger_step"): 900}, {("mission", "close_up_trigger_step"): -1}),
    "regions": ({("mission", "survey_mode"): "regions"}, {("mission", "survey_mode"): "directional"}),
}
# Features whose purpose is pointing: with one on, pointing p95 must be no worse than the same flight without it.
POINTING_FEATURES = ("feedforward",)
# Every feature judged against its twin without it (the re-run mode flies those twins too).
TWIN_FEATURES = POINTING_FEATURES


def _recorded(reading: RunReading, where: str, key: str):
    if where == "thruster":
        return reading.thruster_model
    return (reading.mission if where == "mission" else reading.scripted).get(key)


def judge_matrix(readings: dict[str, RunReading], flights: list[recipe.Flight]) -> dict[str, dict[str, Any]]:
    """Judge every variation-matrix flight on what each of its features must achieve with the others on.

    Every flight: completed its budget (or stopped on the propellant reserve), zero safety events, each feature
    recorded on or off as requested. Injected abort: completed. Nominal without a close-up: the coverage target.
    Close-up, nominal: started once, held to completion, retreat completed. Reserve: if it fired, the run ended on it
    with the retreat completed. Pointing features: pointing p95 no worse than the same combination without them, on
    the same seed.
    """
    by_key = {(f.features, f.seed): f for f in flights}
    judged = {}
    for flight in flights:
        reading = readings[flight.name]
        reasons: list[str] = []
        if not reading.completed:
            judged[flight.name] = {"green": False, "reasons": [f"not completed (state {reading.state}"
                                                               f"{': ' + reading.error if reading.error else ''})"]}
            continue
        e = reading.episode
        stopped_on_reserve = e.get("termination_reason") == "propellant_reserve"
        if int(_as_float(e.get("steps"))) != flight.steps and not stopped_on_reserve:
            reasons.append(f"steps {e.get('steps')} != {flight.steps} (ended {e.get('termination_reason')!r})")
        if reading.events or _as_bool(e.get("safety_failed")):
            reasons.append(f"{reading.events} safety event(s): " + ", ".join(
                f"{k}={e[k]}" for k in EVENT_FIELDS if _as_float(e.get(k, 0)) > 0))
        for feature, (on, off) in MATRIX_RECORD.items():
            for (where, key), value in (on if feature in flight.features else off).items():
                got = _recorded(reading, where, key)
                if got != value:
                    reasons.append(f"{feature} {'on' if feature in flight.features else 'off'}: recorded {key}={got!r}, expected {value!r}")
        if flight.abort and not (_as_bool(e.get("abort_injected")) and _as_bool(e.get("abort_success"))):
            reasons.append("injected abort missing or not completed")
        events = reading.step_events or {}
        # Every nominal flight must finish its job: a close-up returns to inspection and still reaches the target.
        if not flight.abort and not stopped_on_reserve:
            if _as_float(e.get("final_coverage")) < recipe.COVERAGE_TARGET:
                reasons.append(f"coverage {_as_float(e.get('final_coverage')):.3f} below {recipe.COVERAGE_TARGET}")
        if not flight.abort and "close_up" in flight.features:
            if reading.step_events is None:
                reasons.append("telemetry.jsonl missing: close-up events not readable")
            elif events.get("close_up_started_event") != 1 or events.get("close_up_completed_event") != 1:
                reasons.append(f"close-up started {events.get('close_up_started_event')} / completed "
                               f"{events.get('close_up_completed_event')} (timeout {events.get('close_up_timeout_event')}, "
                               f"fuel refused {events.get('close_up_fuel_refused_event')}), expected 1 / 1")
            elif _as_float(e.get("abort_completed_count")) < 1:
                reasons.append("the close-up's retreat did not complete")
            elif _as_float(e.get("return_to_inspect_count")) < 1:
                reasons.append("the flight never returned to inspection after the close-up")
        if events.get("close_up_timeout_event"):
            reasons.append(f"close-up timed out {events['close_up_timeout_event']} time(s) (the hover never settled)")
        if events.get("propellant_reserve_event") and not (stopped_on_reserve and _as_bool(e.get("abort_success"))):
            reasons.append(f"the propellant reserve fired but the run ended {e.get('termination_reason')!r} "
                           f"with abort_success={e.get('abort_success')}")
        if _as_bool((reading.ledger or {}).get("propellant_exhausted")):
            reasons.append("propellant exhausted")
        for feature in POINTING_FEATURES:
            if feature not in flight.features:
                continue
            twin = by_key.get((tuple(f for f in flight.features if f != feature), flight.seed))
            if twin is None or not readings[twin.name].completed:
                reasons.append(f"{feature}: no completed twin without it to compare pointing with")
                continue
            p95, twin_p95 = (_as_float(r.episode.get("p95_pointing_error_deg")) for r in (reading, readings[twin.name]))
            if not p95 <= twin_p95:
                reasons.append(f"{feature}: pointing p95 {p95:.3f} deg is worse than {twin_p95:.3f} deg without it")
        judged[flight.name] = {"green": not reasons, "reasons": reasons}
    return judged


def judge_campaign_gate(root: Path, flights: list[recipe.Flight]) -> dict[str, Any]:
    """The gate over a campaign's episodes, per scene, as the recorder applies it to a merged multi-seed recording.

    Reads each flight's episode summaries (status.json) and mission (manifest.json) and applies the team's gate
    (autonomous.evaluation.metrics.compute_gate_summary) with at least recipe.GATE_EPISODES episodes and an injected-
    abort episode required. Every nominal flight with a scheduled close-up must also have returned to inspection.
    """
    from autonomous.evaluation.metrics import compute_gate_summary

    result: dict[str, Any] = {"scenes": {}, "reasons": []}
    for scene in sorted({f.scene for f in flights}):
        summaries, missions, missing = [], [], []
        for flight in (f for f in flights if f.scene == scene):
            status = _read_json(root / flight.directory / "status.json") or {}
            manifest = _read_json(root / flight.directory / "manifest.json") or {}
            if status.get("state") != "completed" or not status.get("summaries"):
                missing.append(flight.name)
                continue
            summaries += status["summaries"]
            missions.append(manifest.get("mission") or {})
            close_up = int((manifest.get("mission") or {}).get("close_up_trigger_step", -1)) >= 0
            episode = read_run(root / flight.directory).episode
            if close_up and not flight.abort and _as_float(episode.get("return_to_inspect_count")) < 1:
                result["reasons"].append(f"{flight.name}: the close-up flight never returned to inspection")
        if missing:
            result["reasons"].append(f"{scene}: {len(missing)} flight(s) without a completed recording: {missing[:5]}")
        if not summaries:
            continue
        gate = compute_gate_summary(summaries, standoff_target_m=float(missions[0]["standoff_m"]),
                                    min_episodes=recipe.GATE_EPISODES, coverage_target=float(missions[0]["coverage_target"]),
                                    standoff_fraction_limit=recipe.STANDOFF_MAE_FRACTION, require_abort_episode=True)
        failed = sorted(name for name, ok in gate["checks"].items() if ok is False)
        result["scenes"][scene] = {"gate_green": bool(gate["gate_green"]), "episodes": len(summaries), "failed_checks": failed,
                                   "mean_standoff_mae_m": gate.get("mean_standoff_mae_m"),
                                   "nominal_episode_count": gate.get("nominal_episode_count"),
                                   "abort_episode_count": gate.get("abort_episode_count"),
                                   "nominal_success_rate": gate.get("nominal_success_rate")}
        if not gate["gate_green"]:
            result["reasons"].append(f"{scene} gate RED over {len(summaries)} episodes: " + ", ".join(failed))
    result["green"] = not result["reasons"] and bool(result["scenes"])
    return result


# Metrics a campaign compares with the reference runs: (episodes.csv column, label, decimals).
CAMPAIGN_METRICS = (
    ("final_coverage", "coverage", 3), ("time_to_coverage_target_s", "0.95 reached at (s)", 1),
    ("standoff_mae_m", "standoff MAE (m)", 4), ("min_range_m", "closest approach (m)", 2),
    ("p95_pointing_error_deg", "pointing p95 (deg)", 2), ("max_speed_mps", "max speed (m/s)", 3),
    ("path_length_m", "path length (m)", 1),
)
LEDGER_METRICS = (("propellant_used_kg", "propellant used (kg)", 4), ("delta_v_used_mps", "delta-v used (m/s)", 3),
                  ("thruster_impulse_ns", "thruster impulse (N s)", 1))


def campaign_metrics(reading: RunReading) -> dict[str, float]:
    """Per-flight numbers for the campaign comparison (NaN where a flight did not record a value)."""
    episode = reading.episode
    out = {key: _as_float(episode.get(key)) for key, _, _ in CAMPAIGN_METRICS}
    out["events"] = float(reading.events) if episode else math.nan
    from autonomous.evaluation.coverage_reach import camera_coverage_fraction
    # Recorded per episode (camera_coverage.csv); runs recorded before it existed fall back to the regional fractions.
    recorded = _as_float(reading.camera.get("camera_coverage_fraction"))
    out["camera_coverage"] = recorded if math.isfinite(recorded) else camera_coverage_fraction(episode, reading.survey_area_m2)
    out["camera_reachable_coverage"] = _as_float(reading.camera.get("camera_reachable_coverage_fraction"))
    out["camera_coverage_ceiling"] = _as_float(reading.camera.get("camera_coverage_ceiling_fraction"))
    injected = _as_bool(episode.get("abort_injected"))
    out["abort_success"] = (1.0 if _as_bool(episode.get("abort_success")) else 0.0) if injected else math.nan
    out["at_bar"] = math.nan if injected else (1.0 if out["final_coverage"] >= recipe.COVERAGE_TARGET else 0.0)
    for key, _, _ in LEDGER_METRICS:
        out[key] = _as_float((reading.ledger or {}).get(key))
    return out


def summary_row(reading: RunReading) -> dict[str, Any]:
    """Compact numbers for the report."""
    e = reading.episode
    return {
        "state": reading.state, "steps": e.get("steps"), "coverage": e.get("final_coverage"),
        **({k: campaign_metrics(reading)[k] for k in ("camera_coverage", "camera_reachable_coverage", "camera_coverage_ceiling")}
           if e else {}),
        "time_to_target_s": e.get("time_to_coverage_target_s"), "standoff_mae_m": e.get("standoff_mae_m"),
        "min_range_m": e.get("min_range_m"), "events": reading.events if e else None,
        "abort_injected": e.get("abort_injected"), "abort_success": e.get("abort_success"),
        "gate_applicable": reading.gate_applicable, "gate_green": reading.gate_green,
        "telemetry_sha256": reading.hashes.get("telemetry.csv"), "episodes_sha256": reading.hashes.get("episodes.csv"),
        **({"u2_validation": reading.u2_validation["counts"]} if reading.u2_validation else {}),
    }
