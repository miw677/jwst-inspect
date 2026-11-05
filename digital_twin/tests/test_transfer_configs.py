"""The G1-25 transfer evaluation configs regenerate from their sources and keep one environment across both modes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

TEAM = Path(__file__).resolve().parents[1]
SPEC_PATH = TEAM / "config/targets/roman/transfer_evaluation.yaml"
SPEC = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
CONTRACT = yaml.safe_load((TEAM / SPEC["mission_contract"]).read_text(encoding="utf-8"))
STAGES = [Path(CONTRACT["mission"]["targets"][name]["release"]) for name in (SPEC["target"], SPEC["source_target"])]
CONFIGS = {mode: TEAM / entry["file"] for mode, entry in SPEC["modes"].items()}

loader = importlib.util.spec_from_file_location("build_transfer_configs", TEAM / "tools" / "build_transfer_configs.py")
tool = importlib.util.module_from_spec(loader)
loader.loader.exec_module(tool)

pytestmark = pytest.mark.skipif(not all(stage.is_file() for stage in STAGES), reason="published scene releases not mounted")


def committed(mode: str) -> dict:
    """One committed config."""
    return yaml.safe_load(CONFIGS[mode].read_text(encoding="utf-8"))


def test_committed_configs_are_what_the_sources_regenerate() -> None:
    pytest.importorskip("pxr")
    texts, _ = tool.build(SPEC_PATH)
    assert sorted(texts) == sorted(SPEC["modes"][mode]["file"] for mode in SPEC["modes"])
    for relative, text in texts.items():
        assert (TEAM / relative).read_text(encoding="utf-8") == text, f"{relative} differs from its regeneration; run tools/build_transfer_configs.py"


def test_both_modes_share_one_environment_and_differ_only_in_models() -> None:
    documents = {mode: committed(mode) for mode in CONFIGS}
    environments = {mode: (doc["environment"], doc["environment_sha256"]) for mode, doc in documents.items()}
    assert len({repr(value) for value in environments.values()}) == 1
    differing = {key for key in documents["untouched"] if documents["untouched"][key] != documents["limited_adaptation"][key]}
    assert differing == {"mode", "models"}


def test_the_environment_is_the_contract_transfer_scenario() -> None:
    environment = committed("untouched")["environment"]
    scenario = next(s for s in CONTRACT["scenarios"] if s["id"] == SPEC["scenario"])
    assert environment["scenario"]["inputs"] == scenario["inputs"]
    assert environment["release"]["stage"] in scenario["inputs"]
    assert environment["release"]["release_gate"]["green"] is True
    assert environment["dynamics"]["encounter_parameters"]["differing"] == []


def test_limited_adaptation_leaves_its_budget_to_the_consumers() -> None:
    budget = committed("limited_adaptation")["models"]["budget"]
    assert budget["value"] is None
    assert set(budget["owners"]) == set(SPEC["consumers"])


def test_the_crosswalk_places_every_target_class_once() -> None:
    taxonomy = committed("untouched")["environment"]["taxonomy"]
    target = SPEC["target"]
    listed = list(taxonomy["shared_class_names"]) + taxonomy[f"{target}_only_class_names"]
    families = [name for names in taxonomy[f"{target}_families"].values() for name in names]
    assert sorted(listed) == sorted(families)
    assert len(listed) == taxonomy[f"{target}_labels"]["classes_total"]


def test_shells_that_imply_different_bounding_radii_are_refused() -> None:
    shells = [{"radius_m": 1.15, "envelope_ratio": 1.15}, {"radius_m": 1.7, "envelope_ratio": 1.6}]
    with pytest.raises(SystemExit, match="relative spread"):
        tool.bounding_radius(shells, Path("fixture.usda"))
