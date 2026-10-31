"""Per-episode record of the safety filter's interventions, written as safety_filter.csv beside episodes.csv.

The environment publishes one filter record per control step (telemetry.jsonl only); this module counts them per
episode. The file is separate on purpose, like the propellant ledger: telemetry.csv and episodes.csv keep their
published column sets, and a flight with the filter off writes no file at all. An intervention step is a control
step whose command the filter changed; an intervention is a run of consecutive intervention steps.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

from autonomous.environment.definitions import SAFETY_FILTER_CONSTRAINT_BITS as CONSTRAINT_BITS


INTERVENTIONS_SCHEMA_VERSION = "jwst-safety-filter-v1"
INTERVENTIONS_FILE = "safety_filter.csv"
INTERVENTION_COLUMNS = (
    "episode_id", "seed", "steps", "intervention_steps", "interventions", "first_intervention_step",
    *(f"{name}_steps" for name in CONSTRAINT_BITS), "max_correction", "mean_correction",
    "min_keepout_barrier", "min_keepin_barrier", "min_speed_barrier", "min_spin_barrier", "partial",
)


def interventions_manifest(cfg) -> dict[str, Any] | None:
    """Describe the filter for manifest.json, or None when it is off (no file, no section)."""
    if getattr(cfg, "safety_filter", "off") == "off":
        return None
    return {
        "schema": INTERVENTIONS_SCHEMA_VERSION, "file": INTERVENTIONS_FILE, "mode": cfg.safety_filter,
        "margin_m": cfg.safety_filter_margin_m, "speed_fraction": cfg.safety_filter_speed_fraction,
        "spin_fraction": cfg.safety_filter_spin_fraction, "gain_per_s": cfg.safety_filter_gain_per_s,
        "braking_fraction": cfg.safety_filter_braking_fraction,
        "notes": "Safety statistics are measured on the physical state at every step whether or not the filter "
                 "intervened; this file only counts the filter's own actions.",
    }


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number


class EpisodeInterventions:
    """Count filter records per episode and write them as one CSV row each (nothing while the filter is off)."""

    def __init__(self, cfg):
        self.enabled = getattr(cfg, "safety_filter", "off") != "off"
        self.rows: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None
        self._previous_active = False
        self._correction_sum = 0.0

    def observe(self, row: dict[str, Any]) -> None:
        """Track one recorded step; steps without filter fields leave the episode unrecorded."""
        if not self.enabled or "safety_filter_active" not in row:
            return
        if self.current is None or self.current["episode_id"] != row["episode_id"]:
            self.current = {"episode_id": row["episode_id"], "seed": row["seed"], "steps": 0,
                            "intervention_steps": 0, "interventions": 0, "first_intervention_step": "",
                            **{f"{name}_steps": 0 for name in CONSTRAINT_BITS}, "max_correction": 0.0,
                            "mean_correction": 0.0, "min_keepout_barrier": math.inf, "min_keepin_barrier": math.inf,
                            "min_speed_barrier": math.inf, "min_spin_barrier": math.inf}
            self._previous_active, self._correction_sum = False, 0.0
        current = self.current
        current["steps"] += 1
        active = _flag(row.get("safety_filter_active"))
        if active:
            current["intervention_steps"] += 1
            current["interventions"] += int(not self._previous_active)
            if current["first_intervention_step"] == "":
                current["first_intervention_step"] = row.get("step", "")
            mask = int(_number(row.get("safety_filter_constraints")) or 0)
            for name, bit in CONSTRAINT_BITS.items():
                current[f"{name}_steps"] += int(bool(mask & bit))
            correction = _number(row.get("safety_filter_correction"))
            if math.isfinite(correction):
                current["max_correction"] = max(current["max_correction"], correction)
                self._correction_sum += correction
                current["mean_correction"] = self._correction_sum / current["intervention_steps"]
        self._previous_active = active
        for name in ("keepout", "keepin", "speed", "spin"):
            value = _number(row.get(f"safety_filter_{name}_barrier"))
            if math.isfinite(value):
                current[f"min_{name}_barrier"] = min(current[f"min_{name}_barrier"], value)

    def end_episode(self, *, partial: bool) -> None:
        if self.current is None:
            return
        self.current["partial"] = bool(partial)
        self.rows.append(self.current)
        self.current = None

    def write(self, directory) -> Path | None:
        """Atomically replace safety_filter.csv with every closed row plus the episode in progress."""
        rows = self.rows + ([{**self.current, "partial": True}] if self.current is not None else [])
        if not self.enabled or not rows:
            return None
        return write_interventions(Path(directory) / INTERVENTIONS_FILE, rows)


def write_interventions(path: Path, rows) -> Path:
    """Write intervention rows with the fixed column order; non-finite values are left empty."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=INTERVENTION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if isinstance(value, float) and not math.isfinite(value) else value)
                             for key, value in row.items()})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return path


def read_interventions(path) -> list[dict[str, str]]:
    """Read safety_filter.csv rows as strings, in file order."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
