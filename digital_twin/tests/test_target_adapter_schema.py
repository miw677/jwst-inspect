"""G1-25 target adapter schema draft: both target layers declare every required key, every key they carry is classified, and shape bars come from each target."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "interface" / "v2"


def version_key(path: Path) -> tuple[int, ...]:
    return tuple(int(part) for part in path.stem.removeprefix("target_adapter_schema_v").split("_"))


# target layers conform to the newest frozen schema; every earlier version stays as the history it superseded
SCHEMA_PATH = max(V2.glob("target_adapter_schema_v*.yaml"), key=version_key)
SCHEMA = yaml.safe_load(SCHEMA_PATH.read_text(encoding="utf-8"))
TARGETS = ("jwst", "roman")
PATH_KEYS = ("TAXONOMY", "SCENE_COMPONENTS", "SUBTREE_SPEC", "REFERENCE_DIMENSIONS", "MASS_BUDGET", "LIGHTING_PRESETS", "OWNERS", "VALIDATOR_ALLOWLIST", "RELEASE_PROVENANCE")


def layer(target: str) -> dict:
    return yaml.safe_load((ROOT / "config" / "targets" / target / "target.yaml").read_text(encoding="utf-8"))


def value(entry):
    return entry.get("value") if isinstance(entry, dict) else entry


@pytest.mark.parametrize("target", TARGETS)
def test_layer_declares_every_required_key(target: str) -> None:
    doc = layer(target)
    assert doc["layer"] == "target" and doc["target"] == target
    missing = [key for section in SCHEMA["sections"].values() for key in section.get("required", []) if key not in doc["knobs"]]
    assert missing == []


@pytest.mark.parametrize("target", TARGETS)
def test_every_layer_key_is_classified_by_the_schema(target: str) -> None:
    classified = {key for section in SCHEMA["sections"].values() for key in section.get("required", []) + section.get("target_specific", [])}
    unclassified = sorted(set(layer(target)["knobs"]) - classified)
    assert unclassified == []


@pytest.mark.parametrize("target", TARGETS)
def test_named_files_exist(target: str) -> None:
    knobs = layer(target)["knobs"]
    missing = [key for key in PATH_KEYS if not (ROOT / str(value(knobs[key]))).is_file()]
    assert missing == []


@pytest.mark.parametrize("target", TARGETS)
def test_every_target_has_a_disclosure_that_resolves(target: str) -> None:
    card = SCHEMA["discrepancy_disclosure"]["cards"][target]
    raw = Path(card["path"])
    if raw.is_absolute() and not Path("/data/shared/assets").is_dir():
        pytest.skip("the published assets tree is not mounted here")
    path = raw if raw.is_absolute() else ROOT / raw
    assert path.is_file(), f"{target} disclosure {path} does not exist"
    if card.get("section"):
        assert f"## {card['section']}" in path.read_text(encoding="utf-8")


def test_shape_bars_are_each_targets_own() -> None:
    jwst, roman = (layer(t)["knobs"] for t in TARGETS)
    assert value(jwst["PRIMARY_MIRROR_SEGMENTS"]) != value(roman["PRIMARY_MIRROR_SEGMENTS"])
    assert value(jwst["SUNSHIELD_LAYERS"]) != value(roman["SUNSHIELD_LAYERS"])


def test_the_newest_schema_supersedes_its_predecessor_without_moving_a_required_key() -> None:
    versions = sorted(V2.glob("target_adapter_schema_v*.yaml"), key=version_key)
    newest, previous = versions[-1], versions[-2]
    assert SCHEMA["status"] == "frozen" and SCHEMA["supersedes"] == f"interface/v2/{previous.name}"
    if SCHEMA.get("changes_from_v1"):
        old = yaml.safe_load(previous.read_text(encoding="utf-8"))
        required = {name: sorted(section.get("required", [])) for name, section in SCHEMA["sections"].items()}
        assert required == {name: sorted(section.get("required", [])) for name, section in old["sections"].items()}, f"{newest.name} moved a required key"


def test_no_key_is_both_required_and_target_specific() -> None:
    required = [key for section in SCHEMA["sections"].values() for key in section.get("required", [])]
    specific = [key for section in SCHEMA["sections"].values() for key in section.get("target_specific", [])]
    assert len(required) == len(set(required)) and not set(required) & set(specific)
