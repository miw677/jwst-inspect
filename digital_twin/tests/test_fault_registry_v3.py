"""G1-24 fault registry v3: visual families mirror the damage profile, impact bands are the severity table's, temporal families are the v2 proposal's, the LWIR channel resolves in inspector_spec_v1_1, scratch references are unsealed and every number carries provenance."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

from dtlib import fault_registry as fr

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("jwst", "roman")


@pytest.fixture(scope="module", params=TARGETS)
def registry(request) -> dict:
    return fr.load(ROOT / "config" / "targets" / request.param / "fault_registry_v3.yaml")


@readable.needs_records
def test_v3_validates_with_no_problems(registry: dict) -> None:
    assert fr.validate(registry, ROOT)["problems"] == []


def test_the_v2_registries_are_still_v2() -> None:
    for target in TARGETS:
        assert fr.load(ROOT / "config" / "targets" / target / "fault_registry.yaml")["schema"] == "fault_registry_v2"


@readable.needs_records
def test_an_edited_impact_band_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    family = next(f for f in broken["families"]["visual"].values() if f["severity"].get("basis") == "impact_energy_by_recurrence")
    family["severity"]["bands"][0]["energy_j"] *= 2
    assert any("impact energy bands" in p for p in fr.validate(broken, ROOT)["problems"])


@readable.needs_records
def test_a_scratch_reference_not_marked_unsealed_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    path = "/data/scratch/someone/digital_twin/executions/an_unsealed_attempt"
    next(iter(broken["families"]["visual"].values()))["note"] = f"read from {path}"
    assert any("not marked unsealed" in p for p in fr.validate(broken, ROOT)["problems"])
    broken["unsealed_references"] = list(broken.get("unsealed_references") or []) + [{"path": path, "status": "unsealed"}]
    assert not any("not marked unsealed" in p for p in fr.validate(broken, ROOT)["problems"])


@readable.needs_records
def test_a_number_without_provenance_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["thermal_channel"]["band_um"] = 8.0
    assert any("carry no source" in p for p in fr.validate(broken, ROOT)["problems"])


@readable.needs_records
def test_applicability_follows_the_profile(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    name, family = next(iter(broken["families"]["visual"].items()))
    family["applicable"] = not family["applicable"]
    assert any(f"family {name} applicable" in p for p in fr.validate(broken, ROOT)["problems"])


@readable.needs_records
def test_a_temporal_severity_not_from_the_proposal_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    family = next(f for f in broken["families"]["temporal"].values() if f.get("severity_key"))
    family["severity"] = {"source": "invented"}
    assert any("is not the proposal's" in p for p in fr.validate(broken, ROOT)["problems"])
