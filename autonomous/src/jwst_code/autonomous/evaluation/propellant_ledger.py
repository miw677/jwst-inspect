"""Per-episode propellant and delta-v ledger (D.4) and its closed-form rocket-equation reference (D.5).

The environment accumulates the step values; this module names them, gives their units, keeps one row per
episode and writes propellant_ledger.csv beside episodes.csv. The ledger is a separate file on purpose:
telemetry.csv and episodes.csv keep their published column sets (jwst-telemetry-v6 / jwst-episode-metrics-v7),
which the paired R2P harness checks exactly. Per-step values also travel in telemetry.jsonl.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any


LEDGER_SCHEMA_VERSION = "jwst-propellant-ledger-v1"
LEDGER_FILE = "propellant_ledger.csv"
STANDARD_GRAVITY_MPS2 = 9.80665

# Cumulative within an episode; written on every telemetry step (telemetry.jsonl only).
LEDGER_STEP_FIELDS = (
    "thruster_impulse_ns", "propellant_used_kg", "propellant_remaining_kg", "delta_v_used_mps", "propellant_exhausted",
)
LEDGER_COLUMNS = (
    "episode_id", "seed", "steps", "propellant_model", "wet_mass_kg", "specific_impulse_s",
    "propellant_initial_kg", "thruster_impulse_ns", "propellant_used_kg", "propellant_remaining_kg",
    "delta_v_used_mps", "propellant_exhausted", "partial",
)
LEDGER_UNITS = {
    "thruster_impulse_ns": "N*s, sum over valves of thrust x on-time (valves) or |net applied force| x dt (ideal)",
    "propellant_used_kg": "kg, impulse / (Isp * g0); NaN when propellant is not modelled",
    "propellant_remaining_kg": "kg, NaN when propellant is not modelled",
    "delta_v_used_mps": "m/s, sum of step impulse / mass at the start of the step (wet mass minus propellant used)",
    "propellant_exhausted": "true once the valve model refused a pulse it could not fuel; thrust then stops",
    "wet_mass_kg": "kg, vehicle mass at episode start",
    "specific_impulse_s": "s",
}


def propellant_model_name(cfg) -> str:
    """'valves' when the certified thruster model meters propellant, otherwise 'ideal' (no propellant)."""
    return "valves" if getattr(cfg, "thruster_model", None) is not None else "ideal"


def ledger_manifest(cfg) -> dict[str, Any]:
    """Describe the ledger for manifest.json: file, schema, model, constants and units."""
    model = getattr(cfg, "thruster_model", None) or {}
    return {
        "schema": LEDGER_SCHEMA_VERSION, "file": LEDGER_FILE, "propellant_model": propellant_model_name(cfg),
        "wet_mass_kg": float(cfg.mass_kg), "specific_impulse_s": model.get("specific_impulse_s"),
        "propellant_initial_kg": model.get("propellant_kg"), "standard_gravity_mps2": STANDARD_GRAVITY_MPS2,
        "units": dict(LEDGER_UNITS),
        "notes": "Rigid-body mass and inertia stay at the wet values in PhysX; the ledger alone tracks depletion.",
    }


def tsiolkovsky_delta_v(specific_impulse_s: float, wet_mass_kg: float, propellant_used_kg: float) -> float:
    """Ideal rocket equation: Isp * g0 * ln(m0 / (m0 - mp)) in m/s."""
    if not wet_mass_kg > propellant_used_kg >= 0 or specific_impulse_s <= 0:
        raise ValueError("Need specific impulse > 0 and 0 <= propellant used < wet mass")
    return specific_impulse_s * STANDARD_GRAVITY_MPS2 * math.log(wet_mass_kg / (wet_mass_kg - propellant_used_kg))


def constant_burn_reference(thrust_n: float, duration_s: float, *, specific_impulse_s: float,
                            wet_mass_kg: float) -> dict[str, float]:
    """Closed-form propellant and delta-v for one constant-thrust straight-line burn."""
    used = thrust_n * duration_s / (specific_impulse_s * STANDARD_GRAVITY_MPS2)
    return {"impulse_ns": thrust_n * duration_s, "propellant_used_kg": used,
            "delta_v_mps": tsiolkovsky_delta_v(specific_impulse_s, wet_mass_kg, used)}


class EpisodeLedger:
    """Keep the latest cumulative ledger values per episode and write them as one CSV row each."""

    def __init__(self, cfg):
        model = getattr(cfg, "thruster_model", None) or {}
        self.constants = {
            "propellant_model": propellant_model_name(cfg), "wet_mass_kg": float(cfg.mass_kg),
            "specific_impulse_s": model.get("specific_impulse_s", math.nan),
            "propellant_initial_kg": model.get("propellant_kg", math.nan),
        }
        self.rows: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None

    def observe(self, row: dict[str, Any]) -> None:
        """Track one recorded step; steps without ledger fields (older producers) leave the row empty."""
        if not any(field in row for field in LEDGER_STEP_FIELDS):
            return
        if self.current is None or self.current["episode_id"] != row["episode_id"]:
            self.current = {"episode_id": row["episode_id"], "seed": row["seed"], "steps": 0,
                            "propellant_exhausted": False, **self.constants}
        self.current["steps"] += 1
        for field in LEDGER_STEP_FIELDS:
            if field == "propellant_exhausted":
                self.current[field] = self.current[field] or str(row.get(field, False)).lower() in ("true", "1")
            else:
                self.current[field] = row.get(field, math.nan)

    def end_episode(self, *, partial: bool) -> None:
        """Close the current episode's row; propellant_exhausted is the valve model's own flag."""
        if self.current is None:
            return
        self.current["partial"] = bool(partial)
        self.rows.append(self.current)
        self.current = None

    def write(self, directory) -> Path | None:
        """Atomically replace propellant_ledger.csv with every closed row plus the episode in progress."""
        rows = self.rows + ([{**self.current, "partial": True}]
                            if self.current is not None else [])
        if not rows:
            return None
        return write_ledger(Path(directory) / LEDGER_FILE, rows)


def write_ledger(path: Path, rows) -> Path:
    """Write ledger rows with the fixed column order; non-finite values are left empty."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LEDGER_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if isinstance(value, float) and not math.isfinite(value) else value)
                             for key, value in row.items()})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return path


def read_ledger(path) -> list[dict[str, str]]:
    """Read propellant_ledger.csv rows as strings, in file order."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
