"""G1-24 fault registry: three visual and three temporal families with three bands, a no-fault state, visual bands read from the footprint table, truth kept truth-only, and variants that land in their band and reproduce."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from dtlib import fault_registry as fr

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "config" / "targets" / "jwst" / "fault_registry.yaml"
STAGE = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda")
ROMAN = ROOT / "config" / "targets" / "roman" / "fault_registry.yaml"
INSPECTOR_SHEET = Path("/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_spec.yaml")


@pytest.fixture(scope="module")
def registry() -> dict:
    return fr.load(REGISTRY)


def test_the_registry_validates_and_can_damage_the_target(registry: dict) -> None:
    report = fr.validate(registry, ROOT)
    assert report["problems"] == []
    assert report["verdict"]["visual"] >= 3 and report["verdict"]["temporal"] >= 3
    assert report["verdict"]["damaged_target_ready"]


def test_a_registry_without_the_no_fault_state_or_with_typed_bands_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    del broken["no_fault"]
    broken["severity_bands"]["moderate"]["min_size_m"] = 0.01
    problems = fr.validate(broken, ROOT)["problems"]
    assert any("no_fault" in p for p in problems)
    assert any("band moderate lower bound" in p for p in problems)
    assert any("does not end where moderate begins" in p for p in problems)


def test_too_few_families_and_policy_visible_truth_are_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["families"]["temporal"].pop("power_deviation")
    broken["truth_access"]["register_field"] = "camera_observation.image_asset_ref"
    problems = fr.validate(broken, ROOT)["problems"]
    assert any("2 temporal families" in p for p in problems)
    assert any("is not truth-only" in p for p in problems)


def test_citations_follow_the_specification_the_mission_contract_names(registry: dict) -> None:
    assert fr.measurement_specification(registry, ROOT) == ROOT / "interface" / "v2" / "inspector_spec_v1.yaml"
    stale = copy.deepcopy(registry)
    exposure = next(c for c in stale["confounders"] if c["id"] == "exposure_change")
    exposure["source"] = exposure["source"].replace("inspector_spec_v1", "inspector_spec_v0")
    assert any("inspector_spec_v0.yaml" in p and "not the contract's measurement specification" in p for p in fr.validate(stale, ROOT)["problems"])
    orphan = copy.deepcopy(registry)
    orphan.pop("mission_contract")
    assert any("names no mission contract" in p for p in fr.validate(orphan, ROOT)["problems"])


def test_an_implemented_family_must_name_a_program_that_exists(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["families"]["visual"]["mli_missing"]["injection"]["program"] = "src/programs/no_such_injector.py"
    assert any("does not exist" in p for p in fr.validate(broken, ROOT)["problems"])


@pytest.mark.skipif(not STAGE.is_file(), reason="published JWST stage not mounted on this host")
@pytest.mark.parametrize("severity", ["minor", "moderate", "severe"])
def test_a_visual_variant_lands_in_its_band_and_reproduces(severity: str, tmp_path: Path) -> None:
    pytest.importorskip("pxr")
    from programs import fault_inject

    first = fault_inject.inject(REGISTRY, "mli_missing", severity, 50, STAGE, tmp_path / "a")
    again = fault_inject.inject(REGISTRY, "mli_missing", severity, 50, STAGE, tmp_path / "b")
    assert first["severity_achieved"] == severity
    first.pop("authored_utc"), again.pop("authored_utc")
    assert first == again
    band = fr.load(REGISTRY)["severity_bands"][severity]
    assert band["min_size_m"] <= first["characteristic_size_m"] < band["max_size_m"]
    assert json.loads((tmp_path / "a" / "fault_truth.json").read_text())["truth_access"] == "simulator_truth.damage_labels"


@pytest.mark.parametrize("family", ["attitude_estimate_bias", "thrust_underperformance", "power_deviation"])
def test_a_temporal_command_reproduces_and_stays_inside_the_horizon(family: str, tmp_path: Path) -> None:
    from programs import fault_inject

    if family == "thrust_underperformance" and not INSPECTOR_SHEET.is_file():
        pytest.skip("published inspector sheet not mounted on this host")
    first = fault_inject.command(REGISTRY, family, "severe", 50, 1800.0, tmp_path / "a")
    again = fault_inject.command(REGISTRY, family, "severe", 50, 1800.0, tmp_path / "b")
    assert first == again
    assert first["onset_s"] >= 0 and first["onset_s"] + first["duration_s"] <= 1800.0


def test_both_targets_validate_with_one_family_per_class_and_a_frozen_budget() -> None:
    for path in (REGISTRY, ROMAN):
        report = fr.validate(fr.load(path), ROOT)
        assert report["problems"] == [], (path, report["problems"])
        assert report["verdict"]["specified_only"] == 0
    jwst, roman = fr.load(REGISTRY), fr.load(ROMAN)
    for group in ("visual", "temporal"):
        assert set(fr.by_class(jwst, group)) == set(fr.by_class(roman, group))


def test_a_legacy_alias_or_unfrozen_budget_is_refused(registry: dict) -> None:
    broken = copy.deepcopy(registry)
    broken["target_stage"] = "/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda"
    broken["sample_budget"]["status"] = "proposed"
    broken["sample_budget"]["temporal"]["horizon_s"]["value"] = 60.0
    problems = fr.validate(broken, ROOT)["problems"]
    assert any("not under the pinned scene version" in p for p in problems)
    assert any("not a pinned versions/<version>/ path" in p for p in problems)
    assert any("is not frozen" in p for p in problems)
    assert any("does not equal its source" in p for p in problems)


def test_a_missing_privilege_register_is_reported_not_checked(registry: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fr, "PRIVILEGE_REGISTERS", (str(tmp_path / "absent.json"),))
    monkeypatch.setattr(fr, "privilege_register", lambda _root: None)
    verdict = fr.validate(registry, ROOT)["verdict"]
    assert verdict["privilege_register"]["status"] == "not_checked"


def test_a_patch_family_is_not_authored_as_face_holes(tmp_path: Path) -> None:
    from programs import fault_inject

    with pytest.raises(SystemExit, match="not by face holes"):
        fault_inject.inject(REGISTRY, "sunshield_tear", "moderate", 50, STAGE, tmp_path)
