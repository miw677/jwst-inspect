"""Score a stage's own acceptance criteria against the ratified floors, so a bar cannot be lowered in passing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

TEAM_ROOT = Path(__file__).resolve().parents[2]
# Carried forward from the frozen M2 originals at archive/m2_weeks_01_06 with identical content; the archive copies stay pinned.
BAR_POLICY = TEAM_ROOT / "plans" / "baselines" / "bar_policy.json"
BAR_FLOOR_MAP = TEAM_ROOT / "config" / "common" / "bar_floor_map.yaml"

VERDICTS = ("PASS", "FAIL", "BLOCKED")



def provenance_row(role: str, provenance: dict[str, Any], *, produced_by_run: str, created_at_utc: str) -> dict[str, str]:
    """The provenance columns for one packaged file, resolved from the release provenance configuration.

    Raises when a role carries no rule, because shipping a file with blank provenance is the defect this
    exists to prevent rather than something to fill in with a default.
    """
    rule = (provenance.get("roles") or {}).get(role)
    if rule is None:
        raise KeyError(f"role {role!r} has no provenance rule; add one to the release provenance configuration before packaging it")
    upstream = provenance.get("upstream") or {}
    datasets = list(rule.get("derives_from") or [])
    missing = [name for name in datasets if name not in upstream]
    if missing:
        raise KeyError(f"role {role!r} derives from {missing} which the release provenance configuration does not describe")
    licenses = "; ".join(f"{name}: {upstream[name]['license']}" for name in datasets)
    return {
        "source": f"derived by run {produced_by_run} from " + ", ".join(datasets),
        "license": f"derived work, upstream {licenses}",
        "retrieved_at_utc": created_at_utc,
        "intended_use": str(rule["intended_use"]),
    }


@dataclass
class Criterion:
    """One acceptance checkbox from the stage's protocol, with the measurement that decides it."""

    ident: str
    text: str
    verdict: str
    measured: str
    evidence: str

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"criterion {self.ident} has verdict {self.verdict!r}, expected one of {', '.join(VERDICTS)}")


class Sheet:
    """The acceptance sheet for one stage."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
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
            "stage": self.stage,
            "green": self.green,
            "counts": self.counts,
            "criteria": [{"id": c.ident, "verdict": c.verdict, "criterion": c.text, "measured": c.measured, "evidence": c.evidence} for c in self.criteria],
        }


def load_floors(path: Path = BAR_POLICY, *, target: str = "") -> dict[str, Any]:
    """Load the ratified acceptance floors keyed by floor name, overlaying the target's own ratified shape floors when it carries any; a knob may raise a bar above its floor but never below it."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    floors = dict(payload.get("floors", payload)) if isinstance(payload, dict) else {}
    overlay_path = TEAM_ROOT / "config" / "targets" / target / "bar_policy.json" if target else None
    if overlay_path is not None and overlay_path.exists():
        overlay_payload = json.loads(overlay_path.read_text(encoding="utf-8"))
        overlay = overlay_payload.get("floors", overlay_payload) if isinstance(overlay_payload, dict) else {}
        print(f"[FLOORS overlay] target={target} path={overlay_path} floors={sorted(overlay)}", flush=True)
        floors.update(overlay)
    return floors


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
    """Check every knob the floor map names against its floor; a mapped knob that is absent from the stage is skipped and reported."""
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
