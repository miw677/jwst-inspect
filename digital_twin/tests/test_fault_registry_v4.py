"""G1-24 fault registry v4: the v3 families and sources unchanged, the LWIR channel declared through inspector specification v1.2, and the simulator-truth temperature and emissivity maps sourced from the published surface thermal states, every pin checked."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

from dtlib import fault_registry as fr

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("jwst", "roman")
STATES = "/data/shared/assets/digital_twin/surface_thermal_states/versions/v2"


@pytest.fixture(scope="module", params=TARGETS)
def registry(request) -> dict:
    return fr.load(ROOT / "config" / "targets" / request.param / "fault_registry_v4.yaml")


@readable.needs_records
@readable.needs(STATES)
def test_v4_validates_with_no_problems_and_names_its_states(registry: dict) -> None:
    assert fr.validate(registry, ROOT)["problems"] == []
    truth = registry["thermal_truth"]
    assert truth["publication"]["deliverable"] == "surface_thermal_states"
    assert truth["state"]["path"] == f"{STATES}/{registry['target']}/state.npz"
    assert set(truth["fields"]) == {"simulator_truth.temperature_map", "simulator_truth.emissivity_map"}


@readable.needs_records
@readable.needs(STATES)
def test_the_families_are_the_v3_registrys(registry: dict) -> None:
    v3 = fr.load(ROOT / "config" / "targets" / registry["target"] / "fault_registry_v3.yaml")
    for group in ("visual", "temporal"):
        assert set(registry["families"][group]) == set(v3["families"][group])
    assert registry["thermal_channel"]["replaces"] == v3["thermal_channel"]


@readable.needs_records
@readable.needs(STATES)
def test_a_state_that_differs_from_its_pin_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["thermal_truth"]["state"]["sha256"] = "0" * 64
    assert any("thermal truth state" in p for p in fr.validate(broken, ROOT)["problems"])
    broken = copy.deepcopy(registry)
    broken["thermal_truth"]["fields"]["simulator_truth.temperature_map"] = ["temperature_side_k"]
    assert any("arrays ['temperature_side_k']" in p for p in fr.validate(broken, ROOT)["problems"])


@readable.needs_records
@readable.needs(STATES)
def test_a_truth_field_without_a_source_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    del broken["thermal_truth"]["fields"]["simulator_truth.emissivity_map"]
    assert any("simulator_truth.emissivity_map has no source" in p for p in fr.validate(broken, ROOT)["problems"])


@readable.needs_records
@readable.needs(STATES)
def test_the_registries_on_disk_are_what_the_builder_writes() -> None:
    result = subprocess.run([sys.executable, str(ROOT / "tools/build_fault_registry_v4.py"), "--check"], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
