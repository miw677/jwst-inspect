"""Predeclared failure-mode taxonomy: one primary label per failed episode, from fixed criteria.

Read in order: the ordered mode table, the per-episode classifier, then the paired raster/path-traced comparison.
Every rule reads recorded episodes.csv cells and the run's mission limits, so the same episode always gets the
same label and a label can be checked by hand. The table order is the precedence: an episode that entered the
keep-out zone and also missed its coverage target is labelled keep-out entry, with every other mode it meets
listed beside it. The labels describe what happened; they do not decide whether rendering caused it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class FailureMode:
    """One taxonomy entry: stable code, short label and the criterion as it is evaluated."""

    code: str
    label: str
    criterion: str


# Precedence order: contact and safety first, then mission quality, then mission outcome.
FAILURE_MODES = (
    FailureMode("collision", "Collision",
                "collision_count > 0 or termination_reason is collision"),
    FailureMode("keepout_entry", "Keep-out zone entry",
                "keepout_violation_count > 0 or min_range_m < keep-out radius"),
    FailureMode("left_workspace", "Left the allowed range",
                "outside_range_count > 0 or termination_reason is outside_max_range"),
    FailureMode("abort_not_completed", "Abort not completed",
                "abort_failed_count > 0 or abort_count > abort_completed_count"),
    FailureMode("high_velocity", "High relative velocity",
                "velocity_violation_count > 0 (speed above the mission limit)"),
    FailureMode("spin_rate", "Spin rate above limit",
                "angular_velocity_violation_count > 0"),
    FailureMode("corridor_exit", "Approach corridor exit",
                "corridor_violation_count > 0"),
    FailureMode("unstable_standoff", "Unstable standoff holding",
                "standoff_mae_m > STANDOFF_MAE_FRAC x commanded standoff"),
    FailureMode("lost_target_visibility", "Lost target visibility",
                "camera_aligned_fraction < REPORT_MIN_ALIGNED_FRACTION of nominal inspection steps"),
    FailureMode("fuel_limited", "Fuel-limited (propellant reserve)",
                "termination_reason is propellant_reserve"),
    FailureMode("runtime_failure", "Runtime or recovery failure",
                "termination_reason is invalid_state or recovery_failed, or recovery_failed_count > 0"),
    FailureMode("coverage_shortfall", "Coverage target not reached (timeout)",
                "whole-target mission and unique coverage not above the coverage target"),
)
MODE_CODES = tuple(mode.code for mode in FAILURE_MODES)
MODE_LABELS = {mode.code: mode.label for mode in FAILURE_MODES} | {"none": "No failure", "unclassified": "Unclassified"}
SAFETY_MODES = frozenset(MODE_CODES[:7])


def _number(episode: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = episode.get(key, default)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def classify_episode(episode: dict[str, Any], mission: dict[str, Any], *, standoff_mae_frac: float,
                     min_aligned_fraction: float) -> dict[str, Any]:
    """Return the episode's primary failure mode, every mode it meets and whether it failed.

    An episode failed when any mode applies or its recorded task_success is False; a failed episode that meets no
    mode is "unclassified" (reported, never hidden). Regional and manually assisted episodes have no coverage
    target (task_success is empty), so only the other modes can label them.
    """
    keepout = float(mission["keepout_m"])
    standoff = float(mission["standoff_m"])
    reason = str(episode.get("termination_reason") or "")
    regional = str(episode.get("inspection_target") or "whole") != "whole"
    coverage = _number(episode, "unique_coverage_fraction", _number(episode, "final_coverage", math.nan))
    target = float(mission.get("coverage_target", 0.95))
    min_range = _number(episode, "min_range_m", math.inf)
    mae = _number(episode, "standoff_mae_m", math.nan)
    aligned = _number(episode, "camera_aligned_fraction", math.nan)
    aborts, completed = _number(episode, "abort_count"), _number(episode, "abort_completed_count")
    met = {
        "collision": _number(episode, "collision_count") > 0 or reason == "collision",
        "keepout_entry": _number(episode, "keepout_violation_count") > 0 or min_range < keepout,
        "left_workspace": _number(episode, "outside_range_count") > 0 or reason == "outside_max_range",
        "abort_not_completed": _number(episode, "abort_failed_count") > 0 or aborts > completed,
        "high_velocity": _number(episode, "velocity_violation_count") > 0,
        "spin_rate": _number(episode, "angular_velocity_violation_count") > 0,
        "corridor_exit": _number(episode, "corridor_violation_count") > 0,
        "unstable_standoff": math.isfinite(mae) and mae > standoff_mae_frac * standoff,
        "lost_target_visibility": math.isfinite(aligned) and aligned < min_aligned_fraction,
        "fuel_limited": reason == "propellant_reserve",
        "runtime_failure": (reason in ("invalid_state", "recovery_failed")
                            or _number(episode, "recovery_failed_count") > 0),
        "coverage_shortfall": not regional and not (math.isfinite(coverage) and coverage > target),
    }
    modes = [code for code in MODE_CODES if met[code]]
    success = episode.get("task_success")
    recorded_failure = success is False or (isinstance(success, str) and success.strip().lower() == "false")
    failed = bool(modes) or recorded_failure
    primary = modes[0] if modes else ("unclassified" if failed else "none")
    return {"failure_mode": primary, "failure_modes": ";".join(modes), "failed": failed,
            "safety_failure": any(code in SAFETY_MODES for code in modes)}


def mode_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Primary-mode counts in taxonomy order, then none/unclassified; zero counts are kept for comparison."""
    counted = Counter(row["failure_mode"] for row in rows)
    return {code: counted.get(code, 0) for code in (*MODE_CODES, "unclassified", "none")}


def paired_transitions(baseline: list[dict[str, Any]], treatment: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare seed-aligned primary modes: which episodes changed label from rasterized to path-traced.

    Both lists must be aligned by seed (same seed at the same index). Returns the transition counts, the seeds that
    failed only under the treatment ("new") and only under the baseline ("resolved").
    """
    if len(baseline) != len(treatment):
        raise ValueError("Paired failure modes need seed-aligned episode lists of equal length")
    transitions = Counter()
    new, resolved = [], []
    for before, after in zip(baseline, treatment):
        if before["seed"] != after["seed"]:
            raise ValueError("Paired failure modes need the same seed at the same index")
        transitions[(before["failure_mode"], after["failure_mode"])] += 1
        if after["failed"] and not before["failed"]:
            new.append(int(after["seed"]))
        if before["failed"] and not after["failed"]:
            resolved.append(int(before["seed"]))
    return {"transitions": dict(transitions), "new_failure_seeds": new, "resolved_failure_seeds": resolved,
            "pairs": len(baseline)}
