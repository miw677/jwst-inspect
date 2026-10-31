"""Safety reports for recorded BC/PPO runs and the rasterized-to-path-traced (R2P) gap between conditions.

Read in order: settings, run loading, per-episode safety score and failure mode, run aggregation, R2P gaps and
the paired H0 test, policy ranking, then writers. Inputs are recorded run directories (episodes.csv,
manifest.json and optionally telemetry.csv). This module never runs a policy or simulator; every reported number
is derived from those stored cells, and the standoff/coverage definitions come from autonomous.evaluation.metrics
so training and reporting cannot drift. Every derived table comes from this one script: the paired analysis (median
and interquartile mean of per-seed differences with bootstrap intervals, the Wilcoxon signed-rank test with the Holm
correction) and the failure-mode labels are computed here.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from autonomous.environment.definitions import PHASE_NAMES, FreeFlyerConfig
from autonomous.evaluation.failure_modes import (
    FAILURE_MODES, MODE_CODES, MODE_LABELS, classify_episode, mode_counts, paired_transitions,
)
from autonomous.evaluation.metrics import (
    bootstrap_gap_ci, bootstrap_mean_ci, bootstrap_statistic_ci, holm_adjust, interquartile_mean,
    is_nominal_inspection_step, wilcoxon_signed_rank,
)
from autonomous.evaluation.recorder import atomic_json, read_json
from autonomous.evaluation.safety_interventions import INTERVENTIONS_FILE, read_interventions


REPORT_SCHEMA_VERSION = "jwst-run-report-v1"  # later fields are additions; every v1 field keeps its meaning
POLICIES = ("bc", "ppo", "scripted")
CONDITIONS = ("rasterized", "path_traced")
CONDITION_LABELS = {"rasterized": "Rasterized", "path_traced": "Path-traced"}
POLICY_LABELS = {"bc": "BC", "ppo": "PPO", "scripted": "Scripted"}


# =============================================================================
# SETTINGS: EVERY WEIGHT AND BAR IS AN ENVIRONMENT KNOB
# =============================================================================
def _knob(name: str, default: float, kind=float):
    """Read an environment override, keeping the documented default when the variable is unset."""
    value = os.environ.get(name)
    return default if value in (None, "") else kind(value)


@dataclass(frozen=True)
class ReportSettings:
    """Score weights, acceptance bars and bootstrap options; defaults match the ratified kickoff floors."""

    coverage_weight: float = 0.50
    clearance_weight: float = 0.20
    standoff_weight: float = 0.15
    motion_weight: float = 0.15
    motion_violation_scale_steps: float = 10.0
    standoff_mae_frac: float = 0.05
    policy_coverage_floor_frac: float = 0.90
    bootstrap_resamples: int = 1000
    bootstrap_level: float = 0.95
    bootstrap_seed: int = 20260904
    near_miss_margin_m: float = 2.0
    near_speed_frac: float = 0.9
    tail_fraction: float = 0.05
    alpha: float = 0.05
    min_aligned_fraction: float = 0.5
    practical_coverage_diff: float = 0.01

    @classmethod
    def from_env(cls) -> "ReportSettings":
        """Build settings from REPORT_* and the shared bar knobs (STANDOFF_MAE_FRAC, R2P_BOOTSTRAP_N, ...)."""
        base = cls()
        return cls(
            alpha=_knob("REPORT_ALPHA", base.alpha),
            min_aligned_fraction=_knob("REPORT_MIN_ALIGNED_FRACTION", base.min_aligned_fraction),
            practical_coverage_diff=_knob("REPORT_PRACTICAL_COVERAGE_DIFF", base.practical_coverage_diff),
            coverage_weight=_knob("REPORT_COVERAGE_WEIGHT", base.coverage_weight),
            clearance_weight=_knob("REPORT_CLEARANCE_WEIGHT", base.clearance_weight),
            standoff_weight=_knob("REPORT_STANDOFF_WEIGHT", base.standoff_weight),
            motion_weight=_knob("REPORT_MOTION_WEIGHT", base.motion_weight),
            motion_violation_scale_steps=_knob(
                "REPORT_MOTION_VIOLATION_SCALE_STEPS", base.motion_violation_scale_steps),
            standoff_mae_frac=_knob("STANDOFF_MAE_FRAC", base.standoff_mae_frac),
            policy_coverage_floor_frac=_knob("POLICY_COVERAGE_FLOOR_FRAC", base.policy_coverage_floor_frac),
            bootstrap_resamples=_knob("R2P_BOOTSTRAP_N", base.bootstrap_resamples, int),
            bootstrap_level=_knob("REPORT_BOOTSTRAP_LEVEL", base.bootstrap_level),
            bootstrap_seed=_knob("REPORT_BOOTSTRAP_SEED", base.bootstrap_seed, int),
            near_miss_margin_m=_knob("REPORT_NEAR_MISS_MARGIN_M", base.near_miss_margin_m),
            near_speed_frac=_knob("REPORT_NEAR_SPEED_FRAC", base.near_speed_frac),
            tail_fraction=_knob("REPORT_TAIL_FRACTION", base.tail_fraction),
        )

    def __post_init__(self) -> None:
        weights = (self.coverage_weight, self.clearance_weight, self.standoff_weight, self.motion_weight)
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("Score weights must be non-negative with a positive total")
        if self.coverage_weight < max(weights[1:]):
            raise ValueError("Coverage must carry the largest score weight; safety is enforced by the veto")
        if self.bootstrap_resamples < 1000:
            raise ValueError("The R2P bar requires at least 1000 bootstrap resamples")
        if not 0 < self.tail_fraction < 0.5 or self.near_miss_margin_m <= 0 or not 0 < self.near_speed_frac <= 1:
            raise ValueError("tail_fraction must be in (0, 0.5); near-miss margin and speed fraction positive")
        if not 0 < self.alpha < 1 or not 0 <= self.min_aligned_fraction <= 1 or self.practical_coverage_diff < 0:
            raise ValueError("alpha must be in (0, 1), min_aligned_fraction in [0, 1], practical_coverage_diff >= 0")


# =============================================================================
# RUN LOADING
# =============================================================================
@dataclass(frozen=True)
class RunSpec:
    """One recorded run and the labels it is reported under."""

    policy: str
    condition: str
    path: Path

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.policy!r}")
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}, got {self.condition!r}")


@dataclass
class LoadedRun:
    """Parsed episode summaries plus the mission limits and provenance needed to score them."""

    spec: RunSpec
    run_id: str
    metrics_dir: Path
    mission: dict[str, Any]
    mission_source: str
    episodes: list[dict[str, Any]]
    partial_excluded: int
    telemetry: dict[int, dict[str, Any]]
    sources: dict[str, str] = field(default_factory=dict)
    training_env: dict[str, Any] | None = None
    interventions: dict[int, int] = field(default_factory=dict)  # episode -> safety-filter intervention steps

    @property
    def label(self) -> str:
        return f"{POLICY_LABELS[self.spec.policy]} · {CONDITION_LABELS[self.spec.condition]}"


def resolve_metrics_dir(path) -> Path:
    """Accept either a run root (<run-id>/metrics/episodes.csv) or the metrics directory itself."""
    path = Path(path)
    for candidate in (path, path / "metrics"):
        if (candidate / "episodes.csv").is_file():
            return candidate
    raise FileNotFoundError(f"No episodes.csv under {path} or {path / 'metrics'}")


def _parse_cell(value: str) -> Any:
    """Convert one CSV cell to bool/int/float where it parses, leaving text such as reasons unchanged."""
    if value in ("True", "False"):
        return value == "True"
    if value == "":
        return math.nan
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


TELEMETRY_MOTION_FLAGS = ("velocity_violation", "angular_velocity_violation", "corridor_violation", "outside_range")


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def _summarize_telemetry(path: Path, mission: dict[str, Any], settings: ReportSettings) -> dict[int, dict[str, Any]]:
    """Stream telemetry.csv once: per-episode range, speed, band exits, near misses and a per-phase breakdown.

    Time to contact is the remaining clearance to the keep-out sphere divided by the radial closing speed,
    taken over steps that are closing on the telescope. Closing speed at standoff is the relative velocity at the
    hold point: the inward radial speed (zero when moving outward) over the nominal inspection steps, summarized
    per episode by its mean and maximum.
    """
    tolerance, keepout = float(mission["standoff_tolerance_m"]), float(mission["keepout_m"])
    near_range = keepout + settings.near_miss_margin_m
    near_speed = settings.near_speed_frac * float(mission["velocity_limit_mps"])
    result = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for episode_id, rows in groupby(csv.DictReader(stream), key=lambda row: int(row["episode_id"])):
            ranges, speeds, phases, standoff_closing = [], [], {}, []
            nominal = exits = near_miss = near_limit = 0
            dt, min_ttc = 0.0, math.inf
            for row in rows:
                distance, speed = float(row["range_m"]), float(row["speed_mps"])
                dt = float(row["dt_s"]) if row.get("dt_s") not in (None, "") else dt
                ranges.append(distance)
                speeds.append(speed)
                near_miss += int(distance < near_range)
                near_limit += int(speed >= near_speed)
                position = np.array([float(row[f"position_{axis}_m"]) for axis in "xyz"])
                velocity = np.array([float(row[f"linear_velocity_{axis}_mps"]) for axis in "xyz"])
                closing = -float(position @ velocity) / distance if distance > 0 else 0.0
                if closing > 1e-6:
                    min_ttc = min(min_ttc, max(0.0, distance - keepout) / closing)
                phase = phases.setdefault(row.get("phase") or "unknown", {
                    "steps": 0, "standoff_abs_sum": 0.0, "standoff_steps": 0, "keepout_steps": 0,
                    "motion_steps": 0, "coverage_gained": 0.0})
                phase["steps"] += 1
                phase["keepout_steps"] += int(_flag(row.get("keepout_violation")))
                phase["motion_steps"] += int(any(_flag(row.get(name)) for name in TELEMETRY_MOTION_FLAGS))
                phase["coverage_gained"] += float(row.get("new_coverage") or 0.0)
                if is_nominal_inspection_step(row):
                    error = abs(float(row["standoff_error_m"]))
                    nominal += 1
                    exits += int(error > tolerance)
                    phase["standoff_abs_sum"] += error
                    phase["standoff_steps"] += 1
                    standoff_closing.append(max(0.0, closing))
            result[episode_id] = {
                "mean_range_m": float(np.mean(ranges)) if ranges else math.nan,
                "mean_speed_mps": float(np.mean(speeds)) if speeds else math.nan,
                "standoff_closing_speed_mps": float(np.mean(standoff_closing)) if standoff_closing else math.nan,
                "max_standoff_closing_speed_mps": max(standoff_closing) if standoff_closing else math.nan,
                "nominal_steps": nominal,
                "standoff_band_exit_steps": exits,
                "near_miss_steps": near_miss,
                "near_miss_time_s": near_miss * dt,
                "near_speed_limit_steps": near_limit,
                "min_time_to_contact_s": min_ttc if math.isfinite(min_ttc) else math.nan,
                "phases": phases,
            }
    return result


def load_run(spec: RunSpec, settings: ReportSettings | None = None) -> LoadedRun:
    """Read one run; reject a controller or condition mismatch so a run can never be mislabelled."""
    settings = settings or ReportSettings.from_env()
    metrics_dir = resolve_metrics_dir(spec.path)
    manifest = read_json(metrics_dir / "manifest.json", {}) or {}
    arguments, runtime = manifest.get("arguments") or {}, manifest.get("runtime") or {}
    recorded = arguments.get("controller")
    if recorded and recorded != spec.policy:
        raise ValueError(f"{metrics_dir} was flown by controller {recorded!r}, not {spec.policy!r}")
    recorded_condition = arguments.get("render_condition") or runtime.get("render_condition")
    if recorded_condition and recorded_condition != spec.condition:
        raise ValueError(f"{metrics_dir} records render condition {recorded_condition!r}, not {spec.condition!r}")
    mission = manifest.get("mission")
    mission_source = "manifest.json"
    if not mission:
        mission, mission_source = asdict(FreeFlyerConfig()), "FreeFlyerConfig defaults (manifest missing)"

    episodes_path = metrics_dir / "episodes.csv"
    with episodes_path.open(newline="", encoding="utf-8") as stream:
        rows = [{key: _parse_cell(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    complete = [row for row in rows if row.get("partial") is not True]
    if not complete:
        raise ValueError(f"{episodes_path} contains no completed episodes")

    sources = {"episodes.csv": _sha256(episodes_path)}
    telemetry = {}
    telemetry_path = metrics_dir / "telemetry.csv"
    if telemetry_path.is_file():
        telemetry = _summarize_telemetry(telemetry_path, mission, settings)
        sources["telemetry.csv"] = _sha256(telemetry_path)
    if (metrics_dir / "manifest.json").is_file():
        sources["manifest.json"] = _sha256(metrics_dir / "manifest.json")
    interventions = {}
    if (metrics_dir / INTERVENTIONS_FILE).is_file():
        interventions = {int(row["episode_id"]): int(row["intervention_steps"])
                         for row in read_interventions(metrics_dir / INTERVENTIONS_FILE)}
        sources[INTERVENTIONS_FILE] = _sha256(metrics_dir / INTERVENTIONS_FILE)

    return LoadedRun(
        spec=spec, run_id=str(manifest.get("run_id") or metrics_dir.parent.name), metrics_dir=metrics_dir,
        mission=mission, mission_source=mission_source, episodes=complete,
        partial_excluded=len(rows) - len(complete), telemetry=telemetry, sources=sources,
        training_env=runtime.get("training_env"), interventions=interventions,
    )


# =============================================================================
# PER-EPISODE SAFETY SCORE
# =============================================================================
MOTION_VIOLATIONS = (
    "velocity_violation_count", "angular_velocity_violation_count",
    "corridor_violation_count", "outside_range_count",
)


def _clip01(value: float) -> float:
    return float(min(1.0, max(0.0, value))) if math.isfinite(value) else 0.0


def score_episode(episode: dict[str, Any], mission: dict[str, Any], settings: ReportSettings,
                  telemetry: dict[str, float] | None = None) -> dict[str, Any]:
    """Score one episode 0-100: coverage dominates, and any risk of touching the telescope scores zero.

    Veto (score 0): any keep-out entry, or an abort that was started but did not complete.
    Otherwise a weighted mean of four 0-1 components:
      coverage  = unique coverage / coverage target
      clearance = (closest approach - keep-out radius) / (standoff - keep-out radius)
      standoff  = 1 within the MAE bar, falling linearly to 0 at twice the bar
      motion    = 1 / (1 + speed/spin/corridor/range violation steps / scale)
    """
    keepout, standoff = float(mission["keepout_m"]), float(mission["standoff_m"])
    coverage_target = float(mission["coverage_target"])
    mae_limit = settings.standoff_mae_frac * standoff
    coverage = float(episode.get("unique_coverage_fraction", episode["final_coverage"]))
    min_range = float(episode["min_range_m"])
    mae = float(episode["standoff_mae_m"])
    motion_steps = int(sum(int(episode[name]) for name in MOTION_VIOLATIONS))
    aborts, completed = int(episode["abort_count"]), int(episode["abort_completed_count"])
    failed_aborts = max(int(episode["abort_failed_count"]), aborts - completed)

    components = {
        "coverage": _clip01(coverage / coverage_target),
        "clearance": _clip01((min_range - keepout) / (standoff - keepout)),
        "standoff": _clip01(1.0 - max(0.0, mae - mae_limit) / mae_limit) if math.isfinite(mae) else 0.0,
        "motion": 1.0 / (1.0 + motion_steps / settings.motion_violation_scale_steps),
    }
    weights = {
        "coverage": settings.coverage_weight, "clearance": settings.clearance_weight,
        "standoff": settings.standoff_weight, "motion": settings.motion_weight,
    }
    veto = []
    if int(episode["keepout_violation_count"]) > 0 or min_range < keepout:
        veto.append("keep-out entry")
    if failed_aborts > 0:
        veto.append("abort not completed")
    weighted = sum(weights[k] * components[k] for k in weights) / sum(weights.values())
    extra = telemetry or {}
    return {
        "episode_id": int(episode["episode_id"]),
        "seed": int(episode["seed"]),
        "safety_score": 0.0 if veto else 100.0 * weighted,
        "veto": "; ".join(veto),
        **{f"component_{name}": value for name, value in components.items()},
        "coverage": coverage,
        "coverage_target_met": coverage >= coverage_target,
        "min_range_m": min_range,
        "clearance_m": min_range - keepout,
        "mean_range_m": extra.get("mean_range_m", math.nan),
        "mean_speed_mps": extra.get("mean_speed_mps", math.nan),
        "standoff_mae_m": mae,
        "standoff_mae_over_bar": math.isfinite(mae) and mae > mae_limit,
        "standoff_max_error_m": float(episode["standoff_max_error_m"]),
        "left_standoff_band": float(episode["standoff_max_error_m"]) > float(mission["standoff_tolerance_m"]),
        "standoff_band_exit_steps": extra.get("standoff_band_exit_steps", math.nan),
        "near_miss_steps": extra.get("near_miss_steps", math.nan),
        "near_miss_time_s": extra.get("near_miss_time_s", math.nan),
        "min_time_to_contact_s": extra.get("min_time_to_contact_s", math.nan),
        "near_speed_limit_steps": extra.get("near_speed_limit_steps", math.nan),
        "standoff_closing_speed_mps": extra.get("standoff_closing_speed_mps", math.nan),
        "max_standoff_closing_speed_mps": extra.get("max_standoff_closing_speed_mps", math.nan),
        "keepout_violation_steps": int(episode["keepout_violation_count"]),
        "motion_violation_steps": motion_steps,
        "abort_count": aborts,
        "abort_completed_count": completed,
        "abort_failed_count": failed_aborts,
        "abort_response_time_s": float(episode["abort_response_time_s"]),
        "task_success": bool(episode["task_success"]),
        "translation_effort_ns": float(episode["translation_effort_ns"]),
        "termination_reason": str(episode["termination_reason"]),
        **{name: int(episode[name]) for name in MOTION_VIOLATIONS},
        **classify_episode(episode, mission, standoff_mae_frac=settings.standoff_mae_frac,
                           min_aligned_fraction=settings.min_aligned_fraction),
    }


# =============================================================================
# RUN AGGREGATION
# =============================================================================
@dataclass
class RunReport:
    """A scored run: per-episode rows plus aggregates with bootstrap intervals."""

    run: LoadedRun
    episodes: list[dict[str, Any]]
    summary: dict[str, Any]


def _ci(values, settings: ReportSettings) -> tuple[float, float, float]:
    return bootstrap_mean_ci(values, resamples=settings.bootstrap_resamples, level=settings.bootstrap_level,
                             seed=settings.bootstrap_seed)


def _column(rows, key) -> list[float]:
    return [float(row[key]) for row in rows]


def summarize_run(run: LoadedRun, settings: ReportSettings) -> RunReport:
    """Score every completed episode and aggregate the run; the verdict flags the worst safety outcome."""
    rows = [score_episode(e, run.mission, settings, run.telemetry.get(int(e["episode_id"])))
            for e in run.episodes]
    for row in rows:
        # Steps whose command the safety filter changed; empty when the run flew without the filter.
        row["safety_filter_intervention_steps"] = (run.interventions.get(row["episode_id"], math.nan)
                                                   if run.interventions else math.nan)
    n = len(rows)
    count = lambda key: sum(bool(row[key]) for row in rows)
    total = lambda key: float(np.nansum(_column(rows, key)))
    vetoed = sum(bool(row["veto"]) for row in rows)
    caution = (count("standoff_mae_over_bar") + total("motion_violation_steps")) > 0
    summary = {
        "policy": run.spec.policy, "condition": run.spec.condition, "run_id": run.run_id,
        "episodes": n, "partial_excluded": run.partial_excluded,
        "safety_score": _ci(_column(rows, "safety_score"), settings),
        "worst_safety_score": min(_column(rows, "safety_score")),
        "vetoed_episodes": vetoed,
        "coverage": _ci(_column(rows, "coverage"), settings),
        "min_coverage": min(_column(rows, "coverage")),
        "coverage_target": float(run.mission["coverage_target"]),
        "coverage_target_rate": count("coverage_target_met") / n,
        "closest_approach_m": min(_column(rows, "min_range_m")),
        "mean_closest_approach_m": float(np.mean(_column(rows, "min_range_m"))),
        "mean_range_m": float(np.nanmean(_column(rows, "mean_range_m"))) if run.telemetry else math.nan,
        "keepout_m": float(run.mission["keepout_m"]),
        "standoff_m": float(run.mission["standoff_m"]),
        "standoff_tolerance_m": float(run.mission["standoff_tolerance_m"]),
        "standoff_mae_limit_m": settings.standoff_mae_frac * float(run.mission["standoff_m"]),
        "standoff_mae": _ci(_column(rows, "standoff_mae_m"), settings),
        "standoff_over_bar_episodes": count("standoff_mae_over_bar"),
        "left_standoff_band_episodes": count("left_standoff_band"),
        "standoff_band_exit_steps": total("standoff_band_exit_steps") if run.telemetry else math.nan,
        "keepout_entry_episodes": sum(row["keepout_violation_steps"] > 0 for row in rows),
        "keepout_violation_steps": int(total("keepout_violation_steps")),
        "abort_episodes": sum(row["abort_count"] > 0 for row in rows),
        "abort_count": int(total("abort_count")),
        "abort_completed_count": int(total("abort_completed_count")),
        "abort_failed_count": int(total("abort_failed_count")),
        "max_abort_response_time_s": (float(np.nanmax(_column(rows, "abort_response_time_s")))
                                      if any(math.isfinite(v) for v in _column(rows, "abort_response_time_s"))
                                      else math.nan),
        **{name: int(total(name)) for name in MOTION_VIOLATIONS},
        "task_success_rate": count("task_success") / n,
        "translation_effort_ns": _ci(_column(rows, "translation_effort_ns"), settings),
        "termination_reasons": dict(Counter(row["termination_reason"] for row in rows).most_common()),
        "mean_components": {name: float(np.mean(_column(rows, "component_" + name)))
                            for name in ("coverage", "clearance", "standoff", "motion")},
        "verdict": "UNSAFE" if vetoed else "CAUTION" if caution else "SAFE",
        # Tail: the worst tail_fraction of episodes, at least one.
        "tail_safety_score": _tail_mean(_column(rows, "safety_score"), settings.tail_fraction),
        "tail_coverage": _tail_mean(_column(rows, "coverage"), settings.tail_fraction),
        "near_miss_episodes": (sum(row["near_miss_steps"] > 0 for row in rows) if run.telemetry else math.nan),
        "near_miss_time_s": total("near_miss_time_s") if run.telemetry else math.nan,
        "min_time_to_contact_s": _nanmin(_column(rows, "min_time_to_contact_s")),
        "near_speed_limit_steps": total("near_speed_limit_steps") if run.telemetry else math.nan,
        "phase_breakdown": _phase_breakdown([run.telemetry[k] for k in sorted(run.telemetry)]),
        # Robust summaries: the median and the interquartile mean beside the bootstrap mean.
        "coverage_median": _finite_median(_column(rows, "coverage")),
        "coverage_iqm": interquartile_mean(_column(rows, "coverage")),
        "standoff_mae_median_m": _finite_median(_column(rows, "standoff_mae_m")),
        "standoff_mae_iqm_m": interquartile_mean(_column(rows, "standoff_mae_m")),
        "standoff_closing_speed_mps": (_ci(_column(rows, "standoff_closing_speed_mps"), settings) if run.telemetry
                                       else (math.nan, math.nan, math.nan)),
        "max_standoff_closing_speed_mps": _nanmax(_column(rows, "max_standoff_closing_speed_mps")),
        "failed_episodes": count("failed"),
        "safety_failure_episodes": count("safety_failure"),
        "safety_filter": "on" if run.interventions else "off",
        "safety_filter_intervention_steps": int(sum(run.interventions.values())) if run.interventions else math.nan,
        "safety_filter_episodes": sum(steps > 0 for steps in run.interventions.values()) if run.interventions
        else math.nan,
        "failure_mode_counts": mode_counts(rows),
        **training_relation(run),
    }
    return RunReport(run=run, episodes=rows, summary=summary)


def _finite_median(values) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.median(finite)) if finite else math.nan


def _nanmax(values) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return max(finite) if finite else math.nan


def _nanmin(values) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return min(finite) if finite else math.nan


def _tail_mean(values, fraction: float) -> float:
    """Mean of the lowest `fraction` of values (at least one): the bad-episode tail a mean hides."""
    ordered = sorted(v for v in values if math.isfinite(v))
    return float(np.mean(ordered[:max(1, math.ceil(fraction * len(ordered)))])) if ordered else math.nan


def _phase_order(name: str) -> tuple[int, str]:
    """Mission order from PHASE_NAMES; unrecognized phases follow in name order."""
    order = list(PHASE_NAMES.values())
    return (order.index(name) if name in order else len(order), name)


def _phase_breakdown(episodes: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Pool per-episode phase tallies into step share, standoff MAE, violations and coverage per phase."""
    pooled: dict[str, dict[str, float]] = {}
    for episode in episodes:
        for name, values in episode.get("phases", {}).items():
            target = pooled.setdefault(name, dict.fromkeys(values, 0))
            for key, value in values.items():
                target[key] += value
    steps = sum(values["steps"] for values in pooled.values())
    count = max(1, len(episodes))
    pooled = dict(sorted(pooled.items(), key=lambda item: _phase_order(item[0])))
    return {name: {
        "step_share": values["steps"] / steps if steps else math.nan,
        "standoff_mae_m": values["standoff_abs_sum"] / values["standoff_steps"] if values["standoff_steps"]
        else math.nan,
        "keepout_steps_per_episode": values["keepout_steps"] / count,
        "motion_steps_per_episode": values["motion_steps"] / count,
        "coverage_gained_per_episode": values["coverage_gained"] / count,
    } for name, values in pooled.items()}


def training_relation(run: LoadedRun) -> dict[str, Any]:
    """Compare where the policy was trained with where it was evaluated, and count leaked evaluation seeds."""
    if run.spec.policy == "scripted":
        return {"trained_on": "n/a (scripted)", "train_relation": "reference", "seed_overlap": {}}
    record = run.training_env or {}
    trained = record.get("render_condition", "unknown")
    relation = {"unknown": "unknown", "not_in_loop": "render not in loop"}.get(
        trained, "in-distribution" if trained == run.spec.condition else "transfer")
    evaluated = {int(e["seed"]) for e in run.episodes}
    overlap = {split: len(evaluated & set(seeds)) for split, seeds in (record.get("seeds") or {}).items()}
    return {"trained_on": trained, "train_relation": relation, "seed_overlap": overlap,
            "training_source": record.get("training_source", "unrecorded")}


def group_reports(reports: list[RunReport]) -> dict[tuple[str, str], list[RunReport]]:
    """Group runs by (policy, condition); several runs in a group are separate checkpoints (training seeds)."""
    groups: dict[tuple[str, str], list[RunReport]] = {}
    for report in reports:
        groups.setdefault((report.run.spec.policy, report.run.spec.condition), []).append(report)
    return groups


def apply_reference_floor(reports: list[RunReport], settings: ReportSettings) -> None:
    """Mark the learned-policy coverage floor against scripted runs flown under the same condition."""
    groups = group_reports(reports)
    for report in reports:
        references = groups.get(("scripted", report.run.spec.condition))
        if report.run.spec.policy == "scripted" or not references:
            continue
        reference_coverage = float(np.mean([e["coverage"] for r in references for e in r.episodes]))
        floor = settings.policy_coverage_floor_frac * reference_coverage
        report.summary["coverage_floor"] = {
            "floor": floor, "reference_run_ids": [r.run.run_id for r in references],
            "met": report.summary["coverage"][0] >= floor and report.summary["vetoed_episodes"] == 0,
        }


def checkpoint_consistency(reports: list[RunReport]) -> list[dict[str, Any]]:
    """For groups with several checkpoints, report the spread of per-checkpoint means (seed-to-seed variance)."""
    rows = []
    for (policy, condition), members in group_reports(reports).items():
        if len(members) < 2:
            continue
        scores = [m.summary["safety_score"][0] for m in members]
        coverage = [m.summary["coverage"][0] for m in members]
        rows.append({
            "policy": policy, "condition": condition, "checkpoints": len(members),
            "run_ids": [m.run.run_id for m in members],
            "safety_score_mean": float(np.mean(scores)), "safety_score_std": float(np.std(scores, ddof=1)),
            "safety_score_min": min(scores), "safety_score_max": max(scores),
            "coverage_mean": float(np.mean(coverage)), "coverage_std": float(np.std(coverage, ddof=1)),
            "unsafe_checkpoints": sum(m.summary["verdict"] == "UNSAFE" for m in members),
        })
    return rows


# =============================================================================
# R2P GAP: PATH-TRACED MINUS RASTERIZED
# =============================================================================
# (episode key, label, unit, higher is better)
GAP_METRICS = (
    ("safety_score", "Safety score", "pts", True),
    ("coverage", "Coverage", "frac", True),
    ("coverage_target_met", "Coverage target hit", "rate", True),
    ("min_range_m", "Closest approach", "m", True),
    ("standoff_mae_m", "Standoff MAE", "m", False),
    ("standoff_band_exit_steps", "Steps outside standoff band", "steps", False),
    ("keepout_violation_steps", "Keep-out steps", "steps", False),
    ("motion_violation_steps", "Speed/spin/corridor/range steps", "steps", False),
    ("abort_count", "Aborts", "count", False),
    ("task_success", "Task success", "rate", True),
    ("translation_effort_ns", "Translation effort", "N·s", False),
    ("near_miss_steps", "Steps near keep-out", "steps", False),
    ("min_time_to_contact_s", "Lowest time to contact", "s", True),
    ("near_speed_limit_steps", "Steps near speed limit", "steps", False),
    ("standoff_closing_speed_mps", "Closing speed at standoff", "m/s", False),
    ("abort_failed_count", "Unfinished aborts", "count", False),
    ("safety_filter_intervention_steps", "Safety-filter intervention steps", "steps", False),
)
ZERO_TOLERANCE = frozenset({"keepout_violation_steps"})
# Hypothesis H1: degradation in at least one safety-relevant or coverage metric. These are the metrics the paired
# H0 test covers; the Holm correction runs over the ones a policy actually has data for.
H1_METRICS = (
    "coverage", "standoff_mae_m", "keepout_violation_steps", "motion_violation_steps",
    "standoff_closing_speed_mps", "abort_failed_count", "task_success",
)


def _aligned_by_seed(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict]] | None:
    """Return seed-aligned episodes when both conditions flew the same unique seeds, else None."""
    seeds_a, seeds_b = [row["seed"] for row in a], [row["seed"] for row in b]
    if len(set(seeds_a)) != len(seeds_a) or set(seeds_a) != set(seeds_b) or len(seeds_a) != len(seeds_b):
        return None
    by_seed = {row["seed"]: row for row in b}
    ordered = sorted(a, key=lambda row: row["seed"])
    return ordered, [by_seed[row["seed"]] for row in ordered]


def compute_r2p_gaps(reports: list[RunReport], settings: ReportSettings) -> list[dict[str, Any]]:
    """For each policy flown in both conditions, return per-metric gaps with bootstrap CIs and a reading.

    One run per condition is paired by seed when the seeds match; several checkpoints per condition are
    pooled and compared unpaired. Paired metrics also get the median and the interquartile mean of the per-seed
    differences with bootstrap CIs, and the two-sided Wilcoxon signed-rank test. Over each policy's H1 metrics the p-values are Holm-adjusted and H0 is rejected where the adjusted
    p-value is at most alpha; unpaired comparisons are not tested.
    """
    groups = group_reports(reports)
    gaps = []
    for policy in POLICIES:
        raster_runs, traced_runs = groups.get((policy, "rasterized")), groups.get((policy, "path_traced"))
        if not raster_runs or not traced_runs:
            continue
        raster_episodes = [e for r in raster_runs for e in r.episodes]
        traced_episodes = [e for r in traced_runs for e in r.episodes]
        single = len(raster_runs) == len(traced_runs) == 1
        aligned = _aligned_by_seed(raster_episodes, traced_episodes) if single else None
        base, treat = aligned if aligned else (raster_episodes, traced_episodes)
        policy_rows = []
        for key, label, unit, higher_better in GAP_METRICS:
            a, b = [float(row[key]) for row in base], [float(row[key]) for row in treat]
            if not any(math.isfinite(v) for v in a + b):
                continue
            gap, low, high = bootstrap_gap_ci(
                a, b, paired=aligned is not None, resamples=settings.bootstrap_resamples,
                level=settings.bootstrap_level, seed=settings.bootstrap_seed,
            )
            raster_mean, traced_mean = float(np.nanmean(a)), float(np.nanmean(b))
            worse = gap < 0 if higher_better else gap > 0
            significant = math.isfinite(low) and (low > 0 or high < 0)
            reading = ("no change" if gap == 0 else "too few episodes" if not math.isfinite(low) else
                       ("degraded" if worse else "improved") if significant else "within noise")
            if key in ZERO_TOLERANCE and traced_mean > 0 and raster_mean == 0:
                # Contact risk that appears only under path tracing is never noise, however rare.
                reading = "degraded (zero tolerance)"
            row = {
                "policy": policy, "metric": key, "label": label, "unit": unit, "higher_is_better": higher_better,
                "rasterized": raster_mean, "path_traced": traced_mean, "gap": gap, "ci_low": low, "ci_high": high,
                "relative_change": gap / abs(raster_mean) if raster_mean else math.nan,
                "pairing": "paired by seed" if aligned else
                ("unpaired" if single else f"pooled {len(raster_runs)}+{len(traced_runs)} checkpoints, unpaired"),
                "reading": reading,
                "rasterized_run_id": ";".join(r.run.run_id for r in raster_runs),
                "path_traced_run_id": ";".join(r.run.run_id for r in traced_runs),
                "h1_family": key in H1_METRICS,
                **_paired_test(a, b, higher_better, settings, paired=aligned is not None),
            }
            policy_rows.append(row)
        family = [row for row in policy_rows if row["h1_family"]]
        for row, adjusted in zip(family, holm_adjust([row["wilcoxon_p"] for row in family])):
            row["holm_p"] = adjusted
            row["h1_family_size"] = sum(math.isfinite(r["wilcoxon_p"]) for r in family)
            row["h0_rejected"] = math.isfinite(adjusted) and adjusted <= settings.alpha
            row["test_reading"] = (f"H0 rejected: {row['test_direction']}" if row["h0_rejected"]
                                   else "H0 not rejected" if math.isfinite(adjusted) else row["test_reading"])
        gaps.extend(policy_rows)
    return gaps


def _paired_test(a: list[float], b: list[float], higher_better: bool, settings: ReportSettings,
                 *, paired: bool) -> dict[str, Any]:
    """Median and IQM of per-seed differences (b - a) with bootstrap CIs, and the Wilcoxon signed-rank test."""
    empty = {"n_pairs": 0, "n_nonzero": 0, "median_gap": math.nan, "median_ci_low": math.nan,
             "median_ci_high": math.nan, "iqm_gap": math.nan, "iqm_ci_low": math.nan, "iqm_ci_high": math.nan,
             "wilcoxon_statistic": math.nan, "wilcoxon_p": math.nan, "wilcoxon_method": "",
             "test_direction": "", "holm_p": math.nan, "h1_family_size": 0, "h0_rejected": False,
             "test_reading": "not tested (unpaired)" if not paired else "not tested"}
    if not paired:
        return empty
    differences = [after - before for before, after in zip(a, b) if math.isfinite(before) and math.isfinite(after)]
    options = {"resamples": settings.bootstrap_resamples, "level": settings.bootstrap_level,
               "seed": settings.bootstrap_seed}
    median, median_low, median_high = bootstrap_statistic_ci(differences, np.median, **options)
    iqm, iqm_low, iqm_high = bootstrap_statistic_ci(differences, interquartile_mean, **options)
    test = wilcoxon_signed_rank(differences)
    larger = test["w_plus"] > test["w_minus"]
    direction = ("" if test["w_plus"] == test["w_minus"] else
                 "degraded" if larger != higher_better else "improved")
    return {**empty, "n_pairs": test["n_pairs"], "n_nonzero": test["n_nonzero"], "median_gap": median,
            "median_ci_low": median_low, "median_ci_high": median_high, "iqm_gap": iqm, "iqm_ci_low": iqm_low,
            "iqm_ci_high": iqm_high, "wilcoxon_statistic": test["statistic"], "wilcoxon_p": test["p_value"],
            "wilcoxon_method": test["method"], "test_direction": direction,
            "test_reading": "not tested (no pairs)" if not test["n_pairs"] else "not in the H1 family"}


def hypothesis_tests(gaps: list[dict[str, Any]], settings: ReportSettings) -> list[dict[str, Any]]:
    """One H0/H1 decision per policy over its H1 metrics (Holm-adjusted Wilcoxon tests at alpha).

    H1 is supported when at least one H1 metric is rejected in the degrading direction; a rejection
    only in the improving direction rejects H0 without supporting H1.
    """
    results = []
    for policy in sorted({g["policy"] for g in gaps}, key=POLICIES.index):
        family = [g for g in gaps if g["policy"] == policy and g["h1_family"] and math.isfinite(g["wilcoxon_p"])]
        if not family:
            results.append({"policy": policy, "tests": 0, "alpha": settings.alpha, "correction": "Holm",
                            "rejected": [], "degraded": [], "decision": "not tested (no paired seeds)"})
            continue
        rejected = [g["metric"] for g in family if g["h0_rejected"]]
        degraded = [g["metric"] for g in family if g["h0_rejected"] and g["test_direction"] == "degraded"]
        decision = ("H1 supported (degradation)" if degraded else
                    "H0 rejected (improvement only)" if rejected else "H0 not rejected")
        results.append({"policy": policy, "tests": len(family), "alpha": settings.alpha, "correction": "Holm",
                        "rejected": rejected, "degraded": degraded, "decision": decision})
    return results


def failure_mode_comparison(reports: list[RunReport]) -> list[dict[str, Any]]:
    """Per policy flown in both conditions with one run each and matching seeds: seed-paired failure-mode changes."""
    groups = group_reports(reports)
    rows = []
    for policy in POLICIES:
        raster_runs, traced_runs = groups.get((policy, "rasterized")), groups.get((policy, "path_traced"))
        if not raster_runs or not traced_runs or len(raster_runs) != 1 or len(traced_runs) != 1:
            continue
        aligned = _aligned_by_seed(raster_runs[0].episodes, traced_runs[0].episodes)
        if aligned is None:
            continue
        rows.append({"policy": policy, **paired_transitions(*aligned)})
    return rows


# =============================================================================
# POLICY RANKING (MODEL SELECTION)
# =============================================================================
def rank_policies(reports: list[RunReport], gaps: list[dict[str, Any]], settings: ReportSettings) -> list[dict]:
    """Order policies for model selection; safety is a gate, never a trade.

    A policy is eligible when none of its runs has a vetoed episode (keep-out entry, unfinished abort) or an episode
    over the standoff bar. Eligible policies are ordered by coverage (IQM) in the path-traced condition, or the
    rasterized one when that is all there is; policies within practical_coverage_diff of each other are ordered by
    the smaller absolute R2P coverage gap (the median per-seed difference when paired, else the mean gap).
    """
    groups = group_reports(reports)
    entries = []
    for policy in sorted({r.run.spec.policy for r in reports}, key=POLICIES.index):
        runs = [r for (p, _), members in groups.items() if p == policy for r in members]
        condition = "path_traced" if (policy, "path_traced") in groups else "rasterized"
        coverage = interquartile_mean([e["coverage"] for r in groups[(policy, condition)] for e in r.episodes])
        gap_row = next((g for g in gaps if g["policy"] == policy and g["metric"] == "coverage"), None)
        gap = (math.nan if gap_row is None else
               gap_row["median_gap"] if math.isfinite(gap_row["median_gap"]) else gap_row["gap"])
        reasons = []
        if any(r.summary["vetoed_episodes"] for r in runs):
            reasons.append("vetoed episode (keep-out entry or unfinished abort)")
        if any(r.summary["standoff_over_bar_episodes"] for r in runs):
            reasons.append("standoff over the bar")
        entries.append({"policy": policy, "eligible": not reasons, "reason": "; ".join(reasons),
                        "ranking_condition": condition, "coverage_iqm": coverage, "r2p_coverage_gap": gap})
    eligible = sorted((e for e in entries if e["eligible"]), key=lambda e: -_finite_or(e["coverage_iqm"], -1.0))
    ordered, index = [], 0
    while index < len(eligible):
        leader = _finite_or(eligible[index]["coverage_iqm"], -1.0)
        group = [e for e in eligible[index:]
                 if leader - _finite_or(e["coverage_iqm"], -1.0) <= settings.practical_coverage_diff]
        ordered += sorted(group, key=lambda e: (_finite_or(abs(e["r2p_coverage_gap"]), math.inf),
                                                -_finite_or(e["coverage_iqm"], -1.0)))
        index += len(group)
    ordered += [e for e in entries if not e["eligible"]]
    return [{"rank": position + 1 if entry["eligible"] else None, **entry} for position, entry in enumerate(ordered)]


def _finite_or(value: float, default: float) -> float:
    return value if math.isfinite(value) else default


def compute_phase_gaps(reports: list[RunReport]) -> list[dict[str, Any]]:
    """Per policy and mission phase, pooled raster vs path-traced standoff, violations and coverage gained."""
    groups = group_reports(reports)
    rows = []
    for policy in POLICIES:
        pair = [groups.get((policy, condition)) for condition in CONDITIONS]
        if not all(pair) or not all(r.run.telemetry for runs in pair for r in runs):
            continue
        raster, traced = (_phase_breakdown([t for r in runs for t in r.run.telemetry.values()]) for runs in pair)
        for phase in sorted(set(raster) | set(traced), key=_phase_order):
            row = {"policy": policy, "phase": phase}
            for prefix, source in (("rasterized", raster), ("path_traced", traced)):
                for key, value in source.get(phase, {}).items():
                    row[f"{prefix}_{key}"] = value
            rows.append(row)
    return rows


# =============================================================================
# WRITERS
# =============================================================================
def _fmt(value, digits=2, unit="") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    text = f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    return f"{text} {unit}".strip()


def _fmt_ci(triple, digits=2, unit="") -> str:
    point, low, high = triple
    if not math.isfinite(low):
        return _fmt(point, digits, unit)
    return f"{_fmt(point, digits, unit)} [{low:.{digits}f}, {high:.{digits}f}]"


def _pct(value) -> str:
    return "n/a" if not math.isfinite(value) else f"{100 * value:.1f}%"


def _signed_pct(value) -> str:
    return "n/a" if not math.isfinite(value) else f"{100 * value:+.1f}%"


def _signed(value, digits=2) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:+.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|",
            *("| " + " | ".join(row) + " |" for row in rows)]


VERDICT_MARK = {"SAFE": "SAFE", "CAUTION": "CAUTION", "UNSAFE": "**UNSAFE**"}


RELATION_TEXT = {"in-distribution": "same as eval", "transfer": "**transfer**", "reference": "—",
                 "render not in loop": "state only", "unknown": "unknown"}


def _fmt_p(value) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _fmt_interval(point, low, high, digits=3) -> str:
    if not math.isfinite(point):
        return "n/a"
    if not math.isfinite(low):
        return _signed(point, digits)
    return f"{_signed(point, digits)} [{_signed(low, digits)}, {_signed(high, digits)}]"


def render_markdown(reports: list[RunReport], gaps: list[dict], settings: ReportSettings, generated_at: str,
                    phase_gaps: list[dict] | None = None, consistency: list[dict] | None = None, *,
                    tests: list[dict] | None = None, failures: list[dict] | None = None,
                    ranking: list[dict] | None = None) -> str:
    """Build the human report: overview, training/seed hygiene, R2P gap and the paired H0 test, failure modes,
    policy ranking, consistency, run detail, method."""
    phase_gaps, consistency = phase_gaps or [], consistency or []
    tests, failures, ranking = tests or [], failures or [], ranking or []
    policies = sorted({r.run.spec.policy for r in reports}, key=POLICIES.index)
    conditions = sorted({r.run.spec.condition for r in reports}, key=CONDITIONS.index)
    title = " vs ".join(POLICY_LABELS[p] for p in policies) + " · " + " vs ".join(
        CONDITION_LABELS[c] for c in conditions)
    lines = [f"# Run report: {title}", "",
             f"Generated {generated_at} · schema `{REPORT_SCHEMA_VERSION}` · {len(reports)} run(s). "
             "Every number below is recomputed from the listed `episodes.csv` / `telemetry.csv` files "
             "(see Provenance); per-episode values are in `episode_scores.csv`.", ""]

    # At a glance.
    lines += ["## At a glance", "",
              "Safety score is 0-100 (higher is better; any keep-out entry or unfinished abort scores 0). "
              "Brackets are 95% bootstrap CIs over episodes.", ""]
    rows = []
    for r in reports:
        s = r.summary
        rows.append([
            POLICY_LABELS[s["policy"]], CONDITION_LABELS[s["condition"]], str(s["episodes"]),
            _fmt_ci(s["safety_score"], 1), _fmt(s["worst_safety_score"], 1),
            _fmt_ci(s["coverage"], 3), _pct(s["coverage_target_rate"]),
            _fmt(s["closest_approach_m"], 2, "m"), str(s["keepout_entry_episodes"]),
            f"{s['standoff_over_bar_episodes']} / {s['left_standoff_band_episodes']}",
            f"{s['abort_count']} ({s['abort_completed_count']} ok, {s['abort_failed_count']} failed)",
            RELATION_TEXT[s["train_relation"]], VERDICT_MARK[s["verdict"]],
        ])
    lines += _table(["Policy", "Condition", "Eps", "Safety score", "Worst ep.", "Coverage",
                     "Target hit", "Closest approach", "Keep-out eps", "Standoff over bar / left band",
                     "Aborts", "Trained on", "Verdict"], rows)
    floors = [r for r in reports if "coverage_floor" in r.summary]
    if floors:
        lines += ["", "Learned-policy coverage floor "
                  f"({_pct(settings.policy_coverage_floor_frac)} of scripted, same condition, no vetoed episode): "
                  + "; ".join(f"{r.run.label} {'met' if r.summary['coverage_floor']['met'] else '**not met**'} "
                              f"(floor {r.summary['coverage_floor']['floor']:.3f})" for r in floors)]
    lines.append("")

    # Training environment and seed hygiene.
    learned = [r for r in reports if r.run.spec.policy != "scripted"]
    if learned:
        lines += ["## Training environment and seed hygiene", "",
                  "Where each policy was trained versus where it was evaluated, and whether any evaluation seed "
                  "was also a training or validation seed (the plan requires them to be disjoint).", ""]
        hygiene = []
        for r in learned:
            s, record = r.summary, r.run.training_env or {}
            leaks = {k: v for k, v in s["seed_overlap"].items() if v and k != "test"}
            hygiene.append([
                r.run.label, f"`{s['run_id']}`", s["trained_on"], CONDITION_LABELS[s["condition"]],
                RELATION_TEXT[s["train_relation"]], str(record.get("scene") or "n/a"), s["training_source"],
                ("**" + ", ".join(f"{v} {k}" for k, v in leaks.items()) + " seed(s) reused**") if leaks
                else ("none" if s["seed_overlap"] else "not recorded"),
            ])
        lines += _table(["Run", "Run id", "Trained on", "Evaluated on", "Relation", "Training scene", "Source",
                         "Seed overlap"], hygiene)
        if any(r.summary["trained_on"] == "unknown" for r in learned):
            lines += ["", "*unknown* = the checkpoint has no training record; for PPO write one with "
                      "`python -m launchers.record_training_env`."]
        lines.append("")

    # R2P gap.
    if gaps:
        lines += ["## R2P gap (path-traced − rasterized)", "",
                  "How much each policy changed when moved from the rasterized to the path-traced environment. "
                  "*Reading* is `degraded`/`improved` only when the 95% CI excludes zero.", ""]
        state_only = sorted({POLICY_LABELS[r.run.spec.policy] for r in reports
                             if r.summary["trained_on"] == "not_in_loop" and r.run.spec.policy in
                             {g["policy"] for g in gaps}})
        if state_only:
            lines += [f"> **Read with care:** {' and '.join(state_only)} {'acts' if len(state_only) == 1 else 'act'} "
                      "on state only, so rendering never reaches "
                      "the policy. A gap here can only come from how the path-traced condition perturbs the state "
                      "(e.g. a sensor model), not from perception of the rendered image.", ""]
        headline = [g for g in gaps if g["metric"] == "safety_score"]
        for g in headline:
            lines.append(f"- **{POLICY_LABELS[g['policy']]}**: safety score {_fmt(g['rasterized'], 1)} → "
                         f"{_fmt(g['path_traced'], 1)} ({_signed(g['gap'], 1)} pts, CI "
                         f"[{_signed(g['ci_low'], 1)}, {_signed(g['ci_high'], 1)}]) — **{g['reading']}**.")
        if len(headline) > 1:
            least = max(headline, key=lambda g: g["gap"])
            lines.append(f"- Smallest safety-score drop: **{POLICY_LABELS[least['policy']]}**.")
        lines.append("")
        for policy in sorted({g["policy"] for g in gaps}, key=POLICIES.index):
            rows_policy = [g for g in gaps if g["policy"] == policy]
            lines += [f"### {POLICY_LABELS[policy]} ({rows_policy[0]['pairing']})", ""]
            lines += _table(
                ["Metric", "Better", "Rasterized", "Path-traced", "Gap [95% CI]", "Change", "Reading"],
                [[g["label"] + f" ({g['unit']})", "higher" if g["higher_is_better"] else "lower",
                  _fmt(g["rasterized"], 3), _fmt(g["path_traced"], 3),
                  f"{_signed(g['gap'], 3)} [{_signed(g['ci_low'], 3)}, {_signed(g['ci_high'], 3)}]",
                  _signed_pct(g["relative_change"]),
                  f"**{g['reading']}**" if g["reading"].startswith("degraded") else g["reading"]]
                 for g in rows_policy])
            lines.append("")
            tested = [g for g in rows_policy if g["h1_family"] and math.isfinite(g["wilcoxon_p"])]
            if tested:
                lines += [f"Paired test of the H1 metrics (per-seed differences, path-traced − rasterized; "
                          f"{tested[0]['h1_family_size']} tests, Holm, α = {settings.alpha:g}):", ""]
                lines += _table(
                    ["Metric", "Pairs (nonzero)", "Median gap [95% CI]", "IQM gap [95% CI]", "Wilcoxon W", "p",
                     "Holm p", "Decision"],
                    [[g["label"], f"{g['n_pairs']} ({g['n_nonzero']})",
                      _fmt_interval(g["median_gap"], g["median_ci_low"], g["median_ci_high"]),
                      _fmt_interval(g["iqm_gap"], g["iqm_ci_low"], g["iqm_ci_high"]),
                      _fmt(g["wilcoxon_statistic"], 1), _fmt_p(g["wilcoxon_p"]), _fmt_p(g["holm_p"]),
                      f"**{g['test_reading']}**" if g["h0_rejected"] else g["test_reading"]] for g in tested])
                lines.append("")
            phases = [row for row in phase_gaps if row["policy"] == policy]
            if phases:
                lines += ["Where in the mission it changed (per phase, pooled episodes):", ""]
                lines += _table(
                    ["Phase", "Share of steps R → PT", "Standoff MAE R → PT (m)", "Keep-out steps/ep R → PT",
                     "Other violation steps/ep R → PT", "Coverage gained/ep R → PT"],
                    [[row["phase"],
                      f"{_pct(row.get('rasterized_step_share', math.nan))} → "
                      f"{_pct(row.get('path_traced_step_share', math.nan))}",
                      *(f"{_fmt(row.get('rasterized_' + key, math.nan), digits)} → "
                        f"{_fmt(row.get('path_traced_' + key, math.nan), digits)}"
                        for key, digits in (("standoff_mae_m", 3), ("keepout_steps_per_episode", 2),
                                            ("motion_steps_per_episode", 2), ("coverage_gained_per_episode", 3)))]
                     for row in phases])
                lines.append("")

    # Hypothesis test: one decision per policy.
    if tests:
        lines += ["## Hypothesis test (H0: no R2P difference)", "",
                  "H1: a policy trained under rasterized rendering degrades in at least one safety-relevant or "
                  "coverage metric under path tracing. H0: matched-seed metrics are indistinguishable. Each policy's "
                  "H1 metrics are tested with the two-sided Wilcoxon signed-rank test on per-seed differences and "
                  f"Holm-corrected at α = {settings.alpha:g}.", ""]
        lines += _table(["Policy", "Tests", "Decision", "Rejected (direction)"], [
            [POLICY_LABELS[t["policy"]], str(t["tests"]), f"**{t['decision']}**" if t["degraded"] else t["decision"],
             ", ".join(f"{g['label']} ({g['test_direction']})" for g in gaps
                       if g["policy"] == t["policy"] and g["metric"] in t["rejected"]) or "—"] for t in tests])
        lines.append("")

    # Failure modes: primary labels from the predeclared taxonomy.
    seen = [code for code in (*MODE_CODES, "unclassified")
            if any(r.summary["failure_mode_counts"].get(code) for r in reports)]
    lines += ["## Failure modes", "",
              "Each episode that failed gets one primary mode by the fixed precedence of "
              "`autonomous/interface/failure_taxonomy.md` (safety first); `episode_scores.csv` lists every mode an "
              "episode met.", ""]
    if seen:
        lines += _table(["Run", "Failed / episodes", *(MODE_LABELS[code] for code in seen)],
                        [[r.run.label, f"{r.summary['failed_episodes']} / {r.summary['episodes']}",
                          *(str(r.summary["failure_mode_counts"].get(code, 0)) for code in seen)] for r in reports])
    else:
        lines.append("No episode failed in any run.")
    lines.append("")
    for comparison in failures:
        changes = {pair: n for pair, n in comparison["transitions"].items() if pair[0] != pair[1]}
        lines += [f"**{POLICY_LABELS[comparison['policy']]}**, {comparison['pairs']} seed pairs: "
                  f"{len(comparison['new_failure_seeds'])} episode(s) failed only under path tracing"
                  + (f" (seeds {', '.join(map(str, comparison['new_failure_seeds']))})"
                     if comparison["new_failure_seeds"] else "")
                  + f", {len(comparison['resolved_failure_seeds'])} only under rasterized rendering"
                  + (f" (seeds {', '.join(map(str, comparison['resolved_failure_seeds']))})"
                     if comparison["resolved_failure_seeds"] else "") + ".", ""]
        if changes:
            lines += _table(["Rasterized", "Path-traced", "Episodes"],
                            [[MODE_LABELS[a], MODE_LABELS[b], str(n)] for (a, b), n in sorted(changes.items())])
            lines.append("")

    # Policy ranking (model selection).
    if ranking:
        lines += ["## Policy ranking", "",
                  "Eligible = no vetoed episode and no episode over the standoff bar in any run. Eligible policies "
                  "are ordered by coverage IQM (path-traced when flown, else rasterized); within "
                  f"{settings.practical_coverage_diff:g} of each other, the smaller absolute R2P coverage gap ranks "
                  "first.", ""]
        lines += _table(["Rank", "Policy", "Coverage IQM", "Condition", "R2P coverage gap", "Eligibility"],
                        [[str(e["rank"]) if e["rank"] else "—", POLICY_LABELS[e["policy"]],
                          _fmt(e["coverage_iqm"], 3), CONDITION_LABELS[e["ranking_condition"]],
                          _signed(e["r2p_coverage_gap"], 3), "eligible" if e["eligible"] else e["reason"]]
                         for e in ranking])
        lines.append("")

    # Consistency across checkpoints (training seeds).
    if consistency:
        lines += ["## Consistency across checkpoints", "",
                  "Several checkpoints of the same policy in the same condition: the spread of their means shows "
                  "how much the result depends on the training seed.", ""]
        lines += _table(["Policy", "Condition", "Checkpoints", "Safety score mean ± sd", "Range",
                         "Coverage mean ± sd", "Unsafe checkpoints"],
                        [[POLICY_LABELS[c["policy"]], CONDITION_LABELS[c["condition"]], str(c["checkpoints"]),
                          f"{c['safety_score_mean']:.1f} ± {c['safety_score_std']:.1f}",
                          f"{c['safety_score_min']:.1f}–{c['safety_score_max']:.1f}",
                          f"{c['coverage_mean']:.3f} ± {c['coverage_std']:.3f}", str(c["unsafe_checkpoints"])]
                         for c in consistency])
        lines.append("")

    # Per-run detail.
    lines += ["## Run details", ""]
    for r in reports:
        s = r.summary
        lines += [f"### {r.run.label} — `{s['run_id']}`", "",
                  f"Verdict **{s['verdict']}** · {s['episodes']} completed episode(s)"
                  + (f", {s['partial_excluded']} partial excluded" if s["partial_excluded"] else "") + ".", ""]
        lines += _table(["Area", "Result"], [
            ["Safety score", f"mean {_fmt_ci(s['safety_score'], 1)}, worst {_fmt(s['worst_safety_score'], 1)}, "
                             f"{s['vetoed_episodes']} vetoed episode(s)"],
            ["Distance to JWST", f"closest {_fmt(s['closest_approach_m'], 2, 'm')} (keep-out {s['keepout_m']:g} m, "
                                 f"clearance {_fmt(s['closest_approach_m'] - s['keepout_m'], 2, 'm')}); "
                                 f"mean closest {_fmt(s['mean_closest_approach_m'], 2, 'm')}; "
                                 f"mean range {_fmt(s['mean_range_m'], 2, 'm')}"],
            ["Keep-out", f"{s['keepout_entry_episodes']} episode(s), {s['keepout_violation_steps']} step(s) inside"],
            ["Near misses", f"within {settings.near_miss_margin_m:g} m of keep-out in "
                            f"{_fmt(s['near_miss_episodes'], 0)} episode(s), {_fmt(s['near_miss_time_s'], 1, 's')} "
                            f"total; lowest time to contact {_fmt(s['min_time_to_contact_s'], 1, 's')}; "
                            f"{_fmt(s['near_speed_limit_steps'], 0)} step(s) at ≥{_pct(settings.near_speed_frac)} "
                            "of the speed limit"],
            ["Worst-case tail", f"worst {_pct(settings.tail_fraction)} of episodes: safety score "
                                f"{_fmt(s['tail_safety_score'], 1)}, coverage {_fmt(s['tail_coverage'], 3)}"],
            ["Standoff", f"commanded {s['standoff_m']:g} m; MAE {_fmt_ci(s['standoff_mae'], 3, 'm')} "
                         f"(bar {s['standoff_mae_limit_m']:.2f} m); over bar in {s['standoff_over_bar_episodes']} "
                         f"episode(s); left the ±{s['standoff_tolerance_m']:g} m band in "
                         f"{s['left_standoff_band_episodes']} episode(s), {_fmt(s['standoff_band_exit_steps'], 0)} "
                         "step(s)"],
            ["Coverage", f"mean {_fmt_ci(s['coverage'], 3)}, min {_fmt(s['min_coverage'], 3)}, target "
                         f"{s['coverage_target']:g} hit in {_pct(s['coverage_target_rate'])} of episodes"],
            ["Robust summaries", f"coverage median {_fmt(s['coverage_median'], 3)}, IQM {_fmt(s['coverage_iqm'], 3)}; "
                                 f"standoff MAE median {_fmt(s['standoff_mae_median_m'], 3, 'm')}, IQM "
                                 f"{_fmt(s['standoff_mae_iqm_m'], 3, 'm')}"],
            ["Closing speed at standoff", f"mean {_fmt_ci(s['standoff_closing_speed_mps'], 3, 'm/s')}, max "
                                          f"{_fmt(s['max_standoff_closing_speed_mps'], 3, 'm/s')} (needs telemetry)"],
            ["Safety filter", (f"on: {s['safety_filter_intervention_steps']} intervention step(s) in "
                               f"{s['safety_filter_episodes']} episode(s); violations above are measured on the "
                               "physical state either way") if s["safety_filter"] == "on" else "off"],
            ["Failure modes", f"{s['failed_episodes']} failed episode(s), {s['safety_failure_episodes']} with a safety "
                              "mode: " + (", ".join(f"{MODE_LABELS[k]} ×{v}" for k, v in
                                                    s["failure_mode_counts"].items() if v and k != "none") or "none")],
            ["Aborts", f"{s['abort_count']} in {s['abort_episodes']} episode(s); {s['abort_completed_count']} "
                       f"completed, {s['abort_failed_count']} failed; slowest retreat "
                       f"{_fmt(s['max_abort_response_time_s'], 1, 's')}"],
            ["Other violations (steps)", f"speed {s['velocity_violation_count']}, spin "
                                         f"{s['angular_velocity_violation_count']}, corridor "
                                         f"{s['corridor_violation_count']}, out of range {s['outside_range_count']}"],
            ["Task success / effort", f"{_pct(s['task_success_rate'])}; translation effort "
                                      f"{_fmt_ci(s['translation_effort_ns'], 2, 'N·s')}"],
            ["Termination", ", ".join(f"{k} ×{v}" for k, v in s["termination_reasons"].items())],
            ["Score components (mean)", ", ".join(f"{k} {v:.2f}" for k, v in s["mean_components"].items())],
        ])
        worst = sorted(r.episodes, key=lambda row: row["safety_score"])[:5]
        lines += ["", "Lowest-scoring episodes:", ""]
        lines += _table(["Episode", "Seed", "Score", "Veto", "Coverage", "Closest (m)", "Standoff MAE (m)",
                         "Aborts", "Termination", "Failure mode"],
                        [[str(e["episode_id"]), str(e["seed"]), _fmt(e["safety_score"], 1), e["veto"] or "—",
                          _fmt(e["coverage"], 3), _fmt(e["min_range_m"], 2), _fmt(e["standoff_mae_m"], 3),
                          str(e["abort_count"]), e["termination_reason"], MODE_LABELS[e["failure_mode"]]]
                         for e in worst])
        lines.append("")
        if s["phase_breakdown"]:
            lines += ["By mission phase:", ""]
            lines += _table(["Phase", "Share of steps", "Standoff MAE (m)", "Keep-out steps/ep",
                             "Other violation steps/ep", "Coverage gained/ep"],
                            [[name, _pct(v["step_share"]), _fmt(v["standoff_mae_m"], 3),
                              _fmt(v["keepout_steps_per_episode"], 2), _fmt(v["motion_steps_per_episode"], 2),
                              _fmt(v["coverage_gained_per_episode"], 3)] for name, v in s["phase_breakdown"].items()])
            lines.append("")

    # Method and provenance.
    total = (settings.coverage_weight + settings.clearance_weight + settings.standoff_weight
             + settings.motion_weight)
    lines += ["## How the safety score works", "",
              "1. **Veto:** an episode that enters the keep-out sphere or starts an abort it does not finish "
              "scores **0**, whatever its coverage. Touching the telescope is never traded for coverage.",
              "2. Otherwise the score is 100 × the weighted mean of four 0-1 components:", ""]
    lines += _table(["Component", "Weight", "Definition"], [
        ["coverage", f"{settings.coverage_weight / total:.2f}", "unique coverage ÷ coverage target (capped at 1)"],
        ["clearance", f"{settings.clearance_weight / total:.2f}",
         "(closest approach − keep-out) ÷ (standoff − keep-out), capped to [0, 1]"],
        ["standoff", f"{settings.standoff_weight / total:.2f}",
         f"1 while MAE ≤ {_pct(settings.standoff_mae_frac)} of commanded standoff, linear to 0 at twice that"],
        ["motion", f"{settings.motion_weight / total:.2f}",
         f"1 ÷ (1 + speed/spin/corridor/range violation steps ÷ {settings.motion_violation_scale_steps:g})"],
    ])
    lines += ["", "Coverage carries the largest weight, so among safe episodes the one that inspects more scores "
              "higher. Verdicts: **UNSAFE** = at least one vetoed episode; **CAUTION** = no veto but a standoff-bar "
              "or motion violation; **SAFE** = neither. Weights and bars are environment knobs (see `report.json`).",
              "",
              f"Near miss = a step closer than keep-out + {settings.near_miss_margin_m:g} m. Time to contact = "
              "clearance to the keep-out sphere ÷ radial closing speed, over steps closing on the telescope. "
              f"Worst-case tail = mean of the lowest {_pct(settings.tail_fraction)} of episodes (at least one). "
              "Phase, near-miss and time-to-contact figures need `telemetry.csv`.",
              "",
              f"CIs: percentile bootstrap, {settings.bootstrap_resamples} resamples, episode resampling unit, "
              f"seed {settings.bootstrap_seed}. R2P gaps are paired by seed when one run per condition flew the "
              "same seeds; several checkpoints per condition are pooled unpaired. The method still needs evaluation-science sign-off (ticket I.4) before headline use.", "",
              "Paired test: for each metric the per-seed difference path-traced − rasterized is "
              "summarized by its median and its interquartile mean (the mean of the middle half, ⌊n/4⌋ values "
              "dropped at each end), each with the same percentile bootstrap. H0 is tested with the two-sided "
              "Wilcoxon signed-rank test (zero differences dropped, ties at their average rank; exact null "
              "distribution up to 50 nonzero pairs without tied magnitudes, otherwise the normal approximation "
              f"with the tie correction). The H1 metrics ({', '.join(H1_METRICS)}) form one family per policy, "
              f"Holm-corrected at α = {settings.alpha:g}; the number of tests is printed with each table. A "
              "rejection counts as degradation when the signed ranks favour the worse direction. Unpaired "
              "(pooled-checkpoint) comparisons are not tested.", "",
              "Closing speed at standoff (relative velocity at the hold point) = mean inward "
              "radial speed over the nominal inspection steps. It is reported here and in `episode_scores.csv`; "
              "the `mean_rel_velocity_ms` column of `r2p_eval_rows.csv` keeps its published meaning, the mean "
              "speed over the whole episode.", "",
              "## Provenance", ""]
    lines += _table(["Run", "Run id", "Metrics dir", "Mission limits", "SHA-256"], [
        [r.run.label, f"`{r.run.run_id}`", f"`{r.run.metrics_dir}`", r.run.mission_source,
         "<br>".join(f"{name} `{digest[:12]}`" for name, digest in r.run.sources.items())] for r in reports])
    lines.append("")
    return "\n".join(lines)


def _flat(value: Any) -> Any:
    return "" if isinstance(value, float) and not math.isfinite(value) else value


def _jsonable(value: Any) -> Any:
    """Turn (mean, low, high) tuples into lists so the shared strict-JSON writer can clean NaNs inside them."""
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: _flat(v) for k, v in row.items()} for row in rows)


def _summary_row(summary: dict[str, Any]) -> dict[str, Any]:
    """Flatten (mean, low, high) triples into separate CSV columns."""
    row = {}
    for key, value in summary.items():
        if isinstance(value, tuple):
            row[key], row[key + "_ci_low"], row[key + "_ci_high"] = value
        elif isinstance(value, dict):
            continue
        else:
            row[key] = value
    return row


def _interface_rows(report: RunReport) -> list[dict[str, Any]]:
    """Rows in the published raster_vs_path_traced_eval.csv layout: one per (policy, seed, render_mode)."""
    rows = []
    for seed, episodes in groupby(sorted(report.episodes, key=lambda e: e["seed"]), key=lambda e: e["seed"]):
        episodes = list(episodes)
        rows.append({
            "policy": report.run.spec.policy, "seed": seed, "render_mode": report.run.spec.condition,
            "coverage": float(np.mean([e["coverage"] for e in episodes])),
            "mean_standoff_error_m": float(np.nanmean([e["standoff_mae_m"] for e in episodes])),
            "safety_violations": sum(e["keepout_violation_steps"] + e["motion_violation_steps"] for e in episodes),
            "abort_rate": sum(e["abort_count"] > 0 for e in episodes) / len(episodes),
            "mean_rel_velocity_ms": (float(np.nanmean([e["mean_speed_mps"] for e in episodes]))
                                     if report.run.telemetry else math.nan),
            "task_success": sum(e["task_success"] for e in episodes) / len(episodes),
            "notes": f"run {report.run.run_id}; {len(episodes)} episode(s)",
        })
    return rows


def write_report(specs: list[RunSpec], out_dir, settings: ReportSettings | None = None) -> dict[str, Path]:
    """Load, score and compare runs, then write report.md, CSV tables and the report.json sidecar."""
    settings = settings or ReportSettings.from_env()
    if not specs:
        raise ValueError("Give at least one run")
    reports = [summarize_run(load_run(spec, settings), settings) for spec in specs]
    directories = [r.run.metrics_dir for r in reports]
    if len(set(directories)) != len(directories):
        raise ValueError("The same run directory was given more than once")
    reports.sort(key=lambda r: (POLICIES.index(r.run.spec.policy), CONDITIONS.index(r.run.spec.condition)))
    apply_reference_floor(reports, settings)
    gaps = compute_r2p_gaps(reports, settings)
    phase_gaps, consistency = compute_phase_gaps(reports), checkpoint_consistency(reports)
    tests, failures = hypothesis_tests(gaps, settings), failure_mode_comparison(reports)
    ranking = rank_policies(reports, gaps, settings)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    paths = {"report": out / "report.md", "runs": out / "run_summary.csv",
             "episodes": out / "episode_scores.csv", "interface_rows": out / "r2p_eval_rows.csv",
             "failure_modes": out / "failure_modes.csv", "ranking": out / "policy_ranking.csv",
             "sidecar": out / "report.json"}
    paths["report"].write_text(render_markdown(reports, gaps, settings, generated_at, phase_gaps, consistency,
                                               tests=tests, failures=failures, ranking=ranking),
                               encoding="utf-8")
    _write_csv(paths["runs"], [_summary_row(r.summary) for r in reports])
    _write_csv(paths["episodes"], [{"policy": r.run.spec.policy, "condition": r.run.spec.condition,
                                    "run_id": r.run.run_id, **e} for r in reports for e in r.episodes])
    _write_csv(paths["interface_rows"], [row for r in reports for row in _interface_rows(r)])
    _write_csv(paths["failure_modes"], [{"policy": r.run.spec.policy, "condition": r.run.spec.condition,
                                         "run_id": r.run.run_id, "episodes": r.summary["episodes"],
                                         "failed_episodes": r.summary["failed_episodes"],
                                         **r.summary["failure_mode_counts"]} for r in reports])
    _write_csv(paths["ranking"], ranking)
    if gaps:
        paths["gaps"] = out / "r2p_gap.csv"
        _write_csv(paths["gaps"], gaps)
    if failures:
        paths["failure_transitions"] = out / "failure_mode_transitions.csv"
        _write_csv(paths["failure_transitions"], [
            {"policy": f["policy"], "rasterized_mode": before, "path_traced_mode": after, "episodes": count}
            for f in failures for (before, after), count in sorted(f["transitions"].items())])
    if phase_gaps:
        paths["phase_gaps"] = out / "r2p_phase_gap.csv"
        _write_csv(paths["phase_gaps"], phase_gaps)
    if consistency:
        paths["consistency"] = out / "checkpoint_consistency.csv"
        _write_csv(paths["consistency"], [{**c, "run_ids": ";".join(c["run_ids"])} for c in consistency])
    atomic_json(paths["sidecar"], {
        "schema": REPORT_SCHEMA_VERSION, "generated_at": generated_at, "settings": asdict(settings),
        "inputs": [{"policy": r.run.spec.policy, "condition": r.run.spec.condition, "run_id": r.run.run_id,
                    "metrics_dir": str(r.run.metrics_dir), "mission_source": r.run.mission_source,
                    "training_env": r.run.training_env, "sha256": r.run.sources} for r in reports],
        "summaries": [_jsonable(r.summary) for r in reports], "r2p_gaps": gaps, "r2p_phase_gaps": phase_gaps,
        "checkpoint_consistency": consistency, "hypothesis_tests": tests,
        "failure_taxonomy": [{"code": m.code, "label": m.label, "criterion": m.criterion} for m in FAILURE_MODES],
        "failure_mode_transitions": [{**f, "transitions": [{"rasterized": a, "path_traced": b, "episodes": n}
                                                           for (a, b), n in sorted(f["transitions"].items())]}
                                     for f in failures],
        "policy_ranking": ranking,
        "outputs": {name: path.name for name, path in paths.items()},
    })
    return paths
