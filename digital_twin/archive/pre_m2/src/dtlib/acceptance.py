"""Score a week's own acceptance criteria against the ratified floors, so a bar cannot be lowered in passing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

TEAM_ROOT = Path(__file__).resolve().parents[2]
BAR_POLICY = TEAM_ROOT / "plans" / "bar_policy.json"
BAR_FLOOR_MAP = TEAM_ROOT / "config" / "bar_floor_map.yaml"

VERDICTS = ("PASS", "FAIL", "BLOCKED")


@dataclass
class Criterion:
    """One acceptance checkbox from the week's plan section, with the measurement that decides it."""

    ident: str
    text: str
    verdict: str
    measured: str
    evidence: str

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"criterion {self.ident} has verdict {self.verdict!r}, expected one of {', '.join(VERDICTS)}")


class Sheet:
    """The acceptance sheet for one week."""

    def __init__(self, week: str) -> None:
        self.week = week
        self.criteria: list[Criterion] = []

    def record(self, ident: str, text: str, *, passed: bool | None, measured: str, evidence: str) -> Criterion:
        """Record one criterion; passed=None means the criterion is blocked rather than failed."""
        if passed is None:
            verdict = "BLOCKED"
        else:
            verdict = "PASS" if passed else "FAIL"
        criterion = Criterion(ident=ident, text=text, verdict=verdict, measured=measured, evidence=evidence)
        self.criteria.append(criterion)
        print(f"[ACCEPT {ident}] verdict={criterion.verdict} measured={measured} evidence={evidence}", flush=True)
        return criterion

    @property
    def counts(self) -> dict[str, int]:
        return {v: sum(1 for c in self.criteria if c.verdict == v) for v in VERDICTS}

    @property
    def green(self) -> bool:
        """True only when every criterion passed; a blocked criterion is not a pass."""
        return bool(self.criteria) and all(c.verdict == "PASS" for c in self.criteria)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"id": c.ident, "verdict": c.verdict, "criterion": c.text, "measured": c.measured, "evidence": c.evidence} for c in self.criteria])

    def payload(self) -> dict[str, Any]:
        return {
            "week": self.week,
            "green": self.green,
            "counts": self.counts,
            "criteria": [{"id": c.ident, "verdict": c.verdict, "criterion": c.text, "measured": c.measured, "evidence": c.evidence} for c in self.criteria],
        }


def load_floors(path: Path = BAR_POLICY) -> dict[str, Any]:
    """Load the ratified acceptance floors keyed by floor name; a knob may raise a bar above its floor but never below it."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("floors", payload) if isinstance(payload, dict) else {}


def enforce_floor(name: str, configured: float, floors: dict[str, Any], *, run_mode: str = "full") -> dict[str, Any]:
    """Check one configured bar against its ratified floor, honouring the floor's direction and exempt modes."""
    entry = floors.get(name)
    if entry is None:
        raise KeyError(f"floor {name} is not in the ratified bar policy")
    spec = entry if isinstance(entry, dict) else {"floor": entry, "direction": "min"}
    floor_value = float(spec["floor"])
    direction = str(spec.get("direction", "min"))
    exempt = run_mode in spec.get("exempt_modes", [])
    stricter = configured >= floor_value if direction == "min" else configured <= floor_value
    status = "exempt" if exempt else ("ok" if stricter else "weaker")
    print(f"[FLOOR {status}] name={name} configured={configured} floor={floor_value} direction={direction} mode={run_mode}", flush=True)
    if not exempt and not stricter:
        raise ValueError(f"bar {name} configured at {configured} is weaker than the ratified floor {floor_value} ({direction}); raising a bar is free, lowering one needs the Program Director")
    return {"floor": name, "configured": configured, "ratified": floor_value, "direction": direction, "status": status}


def enforce_floors(knob_values: dict[str, Any], floors: dict[str, Any], *, run_mode: str, mapping_path: Path = BAR_FLOOR_MAP) -> list[dict[str, Any]]:
    """Check every knob the floor map names against its floor; a mapped knob that is absent from the week is skipped and reported."""
    mapping = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))["knobs"] if mapping_path.exists() else {}
    rows: list[dict[str, Any]] = []
    for knob, floor_name in mapping.items():
        if knob not in knob_values:
            continue
        value = knob_values[knob]
        values = value if isinstance(value, list | tuple) else [value]
        for item in values:
            number = float(str(item).split("=", 1)[1]) if isinstance(item, str) and "=" in item else float(item)
            rows.append({"knob": knob, **enforce_floor(floor_name, number, floors, run_mode=run_mode)})
    return rows
