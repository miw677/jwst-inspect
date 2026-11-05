"""The target-adapter check passes both real target layers against their published releases and rejects a layer broken in one named way."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from dtlib import gatefixtures, gaterows
from programs import target_adapter_check

TEAM = Path(__file__).resolve().parents[1]
ASSETS = Path("/data/shared/assets/digital_twin")
# each target with the scene contract its current published release ships
RELEASES = {"jwst": ASSETS / "jwst_inspect_scene/versions/v2/scene_contract_v1.yaml", "roman": ASSETS / "roman_inspect_scene/versions/v4/scene_contract.yaml"}
SCHEMA = yaml.safe_load(target_adapter_check.newest_schema(TEAM / "interface" / "v2").read_text(encoding="utf-8"))

pytestmark = pytest.mark.skipif(not all(path.is_file() for path in RELEASES.values()), reason="published scene releases not mounted")


def layer_of(target: str) -> Path:
    """A target's own layer."""
    return TEAM / SCHEMA["layer_contract"]["file"].replace("<target>", target)


def judge(target: str, layer: Path | None = None, contract: Path | None = None) -> dict:
    """Judge a target with its own layer and release contract unless one is replaced."""
    return target_adapter_check.check_target(target, root=TEAM, contract=contract or RELEASES[target], layer_path=layer)


def knobs_of(target: str) -> dict:
    """A target layer's knobs."""
    return yaml.safe_load(layer_of(target).read_text(encoding="utf-8"))["knobs"]


def bars(target: str) -> list[str]:
    """A target's shape bars, as the check derives them."""
    return target_adapter_check.shape_keys(SCHEMA, knobs_of(target), "geometry_and_shape")


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_a_real_target_passes_with_every_row_in_the_report_fields(target: str) -> None:
    result = judge(target)
    assert result["passed"] and gaterows.failed(result["rows"]) == []
    assert all({"check", "expected", "measured", "threshold", "status"} <= set(row) for row in result["rows"])
    assert bars(target), "the check found no shape bar to compare"


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_a_layer_missing_a_required_key_fails_required_keys_and_nothing_else(tmp_path: Path, target: str) -> None:
    key = SCHEMA["sections"]["safety_regions"]["required"][0]
    result = judge(target, gatefixtures.layer_with(layer_of(target), tmp_path / "target.yaml", drop=(key,)))
    assert gaterows.failed(result["rows"]) == ["target_adapter.required_keys"]
    assert next(row for row in result["rows"] if row["check"] == "target_adapter.required_keys")["detail"] == [key]


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_a_key_the_schema_does_not_classify_fails_classified_keys_and_nothing_else(tmp_path: Path, target: str) -> None:
    result = judge(target, gatefixtures.layer_with(layer_of(target), tmp_path / "target.yaml", knobs={"UNCLASSIFIED_FIXTURE_KEY": 1}))
    assert gaterows.failed(result["rows"]) == ["target_adapter.classified_keys"]


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_a_layer_that_names_another_target_fails_identity_and_nothing_else(tmp_path: Path, target: str) -> None:
    other = next(name for name in sorted(RELEASES) if name != target)
    result = judge(target, gatefixtures.layer_with(layer_of(target), tmp_path / "target.yaml", top={"target": other}))
    assert gaterows.failed(result["rows"]) == ["target_adapter.identity"]


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_a_named_file_that_is_not_there_fails_named_files_and_nothing_else(tmp_path: Path, target: str) -> None:
    knobs = knobs_of(target)
    key = next(k for section in SCHEMA["sections"].values() for k in section.get("required") or [] if isinstance(target_adapter_check.value(knobs[k]), str) and "/" in target_adapter_check.value(knobs[k]) and Path(target_adapter_check.value(knobs[k])).suffix and "," not in target_adapter_check.value(knobs[k]))
    moved = str(Path(target_adapter_check.value(knobs[key])).with_name("not_there" + Path(target_adapter_check.value(knobs[key])).suffix))
    result = judge(target, gatefixtures.layer_with(layer_of(target), tmp_path / "target.yaml", knobs={key: moved}))
    assert gaterows.failed(result["rows"]) == ["target_adapter.named_files"]


def test_one_targets_shape_bars_in_anothers_layer_disagree_with_that_targets_release(tmp_path: Path) -> None:
    # a layer that carries another telescope's counts is the hidden component count the adapter exists to keep out
    donor = knobs_of("jwst")
    borrowed = {key: target_adapter_check.value(donor[key]) for key in bars("jwst")}
    assert borrowed != {key: target_adapter_check.value(knobs_of("roman")[key]) for key in bars("roman")}
    result = judge("roman", gatefixtures.layer_with(layer_of("roman"), tmp_path / "target.yaml", knobs=borrowed))
    assert gaterows.failed(result["rows"]) == ["target_adapter.contract_agreement"]
    assert len(next(row for row in result["rows"] if row["check"] == "target_adapter.contract_agreement")["detail"]) == len(borrowed)


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_a_shape_bar_left_blank_fails_shape_bars_and_blocks_the_comparison(tmp_path: Path, target: str) -> None:
    key = bars(target)[0]
    result = judge(target, gatefixtures.layer_with(layer_of(target), tmp_path / "target.yaml", knobs={key: None}))
    assert gaterows.failed(result["rows"]) == ["target_adapter.shape_bars"] and not result["passed"]
    assert next(row for row in result["rows"] if row["check"] == "target_adapter.contract_agreement")["status"] == "BLOCKED"


def test_a_release_without_its_contract_fails_the_comparison(tmp_path: Path) -> None:
    result = judge("jwst", contract=tmp_path / "scene_contract.yaml")
    assert gaterows.failed(result["rows"]) == ["target_adapter.contract_agreement"]


@pytest.mark.parametrize("target", sorted(RELEASES))
def test_a_directory_a_target_does_not_ship_is_reported_and_never_decides(tmp_path: Path, target: str) -> None:
    real = next(row for row in judge(target)["rows"] if row["check"] == "target_adapter.named_directories")
    assert real["status"] == "REPORTED"
    key = next(k for section in SCHEMA["sections"].values() for k in section.get("required") or [] if k.endswith(target_adapter_check.DIRECTORY_SUFFIX) and k in knobs_of(target))
    result = judge(target, gatefixtures.layer_with(layer_of(target), tmp_path / "target.yaml", knobs={key: str(tmp_path / "not_shipped")}))
    row = next(r for r in result["rows"] if r["check"] == "target_adapter.named_directories")
    assert row["status"] == "REPORTED" and any(entry.startswith(f"{key}:") for entry in row["detail"])
    assert result["passed"] and gaterows.failed(result["rows"]) == []


def test_a_fixture_never_touches_the_layer_it_is_derived_from(tmp_path: Path) -> None:
    before = {target: hashlib.sha256(layer_of(target).read_bytes()).hexdigest() for target in sorted(RELEASES)}
    for target in sorted(RELEASES):
        gatefixtures.layer_with(layer_of(target), tmp_path / target / "target.yaml", knobs={"UNCLASSIFIED_FIXTURE_KEY": 1}, top={"target": "x"})
    assert {target: hashlib.sha256(layer_of(target).read_bytes()).hexdigest() for target in sorted(RELEASES)} == before
