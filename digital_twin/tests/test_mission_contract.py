"""G1-21 mission contract draft: every quantity equals its cited source, every scenario reports what it instantiates from and the epoch it lights at, a pending scenario cannot pass a frozen contract, and broken rows are refused."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from dtlib import mission_contract as mc

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "interface" / "v2" / "mission_contract_v0.yaml"
FROZEN = max((ROOT / "interface" / "v2").glob("mission_contract_v1*.yaml"), key=lambda p: tuple(int(part) for part in p.stem.removeprefix("mission_contract_v").split("_")))
LIVE = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2").is_dir()


@pytest.fixture(scope="module")
def contract() -> dict:
    return mc.load(CONTRACT)


@pytest.mark.skipif(not LIVE, reason="published assets not mounted on this host")
def test_the_newest_frozen_contract_validates_and_every_quantity_agrees_with_its_source() -> None:
    # the v0 draft is the fixture of the refusal tests below; its sources have moved since it was superseded, so only the newest frozen contract is held to them
    frozen = mc.load(FROZEN)
    report = mc.validate(frozen, ROOT)
    # a scenario whose only missing input is a release the contract names before its approval lands is judged once it lands
    _, waiting = mc.awaiting_approval(frozen, report)
    assert mc.problems_beyond_approval(report, waiting) == []
    assert report["quantities"] and all(row["agrees"] for row in report["quantities"])


@pytest.mark.skipif(not LIVE, reason="published assets not mounted on this host")
def test_scenarios_report_their_instantiation(contract: dict) -> None:
    rows = {row["id"]: row for row in mc.validate(contract, ROOT)["scenarios"]}
    assert set(rows) == {"nominal", "degraded_sensor", "damaged_target", "transfer"}
    assert rows["nominal"]["instantiable"] and rows["degraded_sensor"]["instantiable"]
    if rows["transfer"]["blocked_references"]:
        assert rows["transfer"]["state"] == "pending" and not rows["transfer"]["instantiable"]
    if not (ROOT / "config/targets/jwst/fault_registry.yaml").is_file():
        assert rows["damaged_target"]["missing"] == ["config/targets/jwst/fault_registry.yaml"]
        assert rows["damaged_target"]["state"] == "pending"


@pytest.mark.skipif(not LIVE, reason="published assets not mounted on this host")
def test_the_verdict_counts_scenarios_and_every_scenario_names_its_epoch(contract: dict) -> None:
    report = mc.validate(contract, ROOT)
    verdict = report["verdict"]
    assert verdict["scenarios"] == verdict["instantiable"] + verdict["pending"] + verdict["missing_inputs"] == 4
    epochs = {row["id"]: (row["epoch"], row["epoch_time_scale"]) for row in report["scenarios"]}
    assert epochs["nominal"] == ("release_epoch_jwst", "UTC") and epochs["transfer"] == ("release_epoch_roman", "UTC")


@pytest.mark.skipif(not LIVE, reason="published assets not mounted on this host")
def test_a_pending_scenario_fails_a_frozen_contract_and_an_undeclared_gap_always_fails(contract: dict) -> None:
    frozen = copy.deepcopy(contract)
    frozen["status"] = "frozen"
    target = next(s for s in frozen["scenarios"] if s["id"] == "damaged_target")
    target["inputs"] = [*target["inputs"], "config/targets/jwst/no_such_registry.yaml"]
    assert any("still pending" in p for p in mc.validate(frozen, ROOT)["problems"])
    undeclared = copy.deepcopy(contract)
    scenario = next(s for s in undeclared["scenarios"] if s["id"] == "nominal")
    scenario["inputs"] = [*scenario["inputs"], "config/targets/jwst/no_such_file.yaml"]
    assert any("not declared pending" in p for p in mc.validate(undeclared, ROOT)["problems"])


def test_a_scenario_without_a_dated_epoch_is_refused(contract: dict) -> None:
    broken = copy.deepcopy(contract)
    broken["scenarios"][0]["epoch"] = "survey_clearance"
    problems = mc.validate(broken, ROOT)["problems"]
    assert any("epoch 'survey_clearance'" in p for p in problems)


def test_every_quantity_carries_units_frame_time_and_a_known_classification(contract: dict) -> None:
    for row in contract["quantities"]:
        assert row["units"] and row["frame"] and row["time_context"], row["id"]
        assert row["classification"] in mc.CLASSIFICATIONS, row["id"]


def test_a_drifted_value_is_refused(contract: dict) -> None:
    broken = copy.deepcopy(contract)
    row = next(r for r in broken["quantities"] if r["id"] == "survey_clearance")
    row["value"] = float(row["value"]) + 1.0
    problems = mc.validate(broken, ROOT)["problems"]
    assert any("survey_clearance" in p and "differs from its source" in p for p in problems)


def test_missing_units_and_unknown_classification_are_refused(contract: dict) -> None:
    broken = copy.deepcopy(contract)
    broken["quantities"][0]["units"] = ""
    broken["quantities"][1]["classification"] = "measured"
    problems = mc.validate(broken, ROOT)["problems"]
    assert any("lacks ['units']" in p for p in problems)
    assert any("classification 'measured'" in p for p in problems)


def test_exclusions_state_their_claim_limits(contract: dict) -> None:
    excluded = {row["excluded"] for row in contract["exclusions"]}
    assert any("propellant" in text for text in excluded)
    assert all(row["limits_claims"] for row in contract["exclusions"])


def _package(tmp_path: Path, reference: str) -> Path:
    """A published package at tmp_path/pub whose sublayer references the given asset path."""
    layers = tmp_path / "pub" / "layers"
    layers.mkdir(parents=True)
    (tmp_path / "pub" / "stage.usda").write_text('#usda 1.0\n(\n    subLayers = [@./layers/parts.usda@]\n)\n', encoding="utf-8")
    (layers / "parts.usda").write_text(f'#usda 1.0\n\ndef "World"\n{{\n    def "Part" (\n        references = @{reference}@\n    )\n    {{\n    }}\n}}\n', encoding="utf-8")
    (tmp_path / "epochs.json").write_text(json.dumps({"release": "2026-07-27T00:00:00"}), encoding="utf-8")
    return tmp_path / "pub" / "stage.usda"


def _minimal(pending: str = "", status: str = "draft") -> dict:
    scenario = {"id": "survey", "epoch": "release", "inputs": ["pub/stage.usda"]}
    if pending:
        scenario["pending"] = pending
    return {"status": status, "scenarios": [scenario], "quantities": [{"id": "release", "quantity": "release epoch", "value": "2026-07-27T00:00:00", "units": "ISO 8601", "frame": "not applicable", "time_context": "UTC", "classification": "configuration", "source": "epochs.json#release"}]}


def test_references_leaving_the_published_roots_are_found_whether_or_not_they_resolve(tmp_path: Path) -> None:
    outside = tmp_path / "private" / "geometry.usda"
    outside.parent.mkdir()
    outside.write_text('#usda 1.0\n\ndef "Geometry"\n{\n}\n', encoding="utf-8")
    stage = _package(tmp_path, str(outside))
    assert mc.blocked_references(stage, (str(tmp_path / "pub"),)) == [f"{tmp_path / 'pub' / 'layers' / 'parts.usda'} -> {outside}"]
    assert mc.blocked_references(stage, (str(tmp_path),)) == []
    outside.unlink()
    assert len(mc.blocked_references(stage, (str(tmp_path / "pub"),))) == 1
    assert mc.blocked_references(stage, (str(tmp_path),)) == [f"{tmp_path / 'pub' / 'layers' / 'parts.usda'} -> {outside} (does not open)"]


def test_a_relative_reference_that_climbs_out_of_the_package_is_found(tmp_path: Path) -> None:
    stage = _package(tmp_path, "../../private/geometry.usda")
    assert mc.blocked_references(stage, (str(tmp_path / "pub"),)) == [f"{tmp_path / 'pub' / 'layers' / 'parts.usda'} -> {tmp_path / 'private' / 'geometry.usda'}"]


def test_a_scenario_whose_stage_leaves_the_published_roots_does_not_instantiate(tmp_path: Path) -> None:
    _package(tmp_path, str(tmp_path / "private" / "geometry.usda"))
    roots = (str(tmp_path / "pub"),)
    undeclared = mc.validate(_minimal(), tmp_path, roots)
    assert undeclared["scenarios"][0]["state"] == "missing_inputs"
    assert any("cannot instantiate for a consumer" in p for p in undeclared["problems"])
    declared = mc.validate(_minimal(pending="relocatable release, 2026-10-09"), tmp_path, roots)
    assert declared["problems"] == [] and declared["verdict"]["pending"] == 1
    for status in mc.FROZEN_STATUSES:
        assert any("still pending" in p for p in mc.validate(_minimal(pending="relocatable release, 2026-10-09", status=status), tmp_path, roots)["problems"])


def test_a_pending_note_on_a_scenario_that_instantiates_is_refused(tmp_path: Path) -> None:
    _package(tmp_path, "./local.usda")
    (tmp_path / "pub" / "layers" / "local.usda").write_text('#usda 1.0\n\ndef "Geometry"\n{\n}\n', encoding="utf-8")
    report = mc.validate(_minimal(pending="a release that already landed"), tmp_path, (str(tmp_path / "pub"),))
    assert report["scenarios"][0]["instantiable"]
    assert any("remove the pending note" in p for p in report["problems"])


def test_a_release_named_before_its_approval_sets_aside_only_the_scenarios_that_miss_nothing_else(tmp_path: Path) -> None:
    destination = str(tmp_path / "custody" / "versions" / "v9" / "scene_v9.usda")
    contract = {"mission": {"targets": {"t": {"release": destination}}}}
    report = {"scenarios": [{"id": "transfer", "missing": [destination], "blocked_references": []}, {"id": "nominal", "missing": [destination, "config/not_there.yaml"], "blocked_references": []}],
              "problems": ["scenario 'transfer' cannot instantiate", "scenario 'nominal' cannot instantiate", "quantity q disagrees"]}
    awaiting, waiting = mc.awaiting_approval(contract, report, published_roots=(str(tmp_path / "custody"),))
    assert awaiting == {destination} and waiting == {"transfer"}
    assert mc.problems_beyond_approval(report, waiting) == ["scenario 'nominal' cannot instantiate", "quantity q disagrees"]
    # once the bytes land the release is no longer awaited and every problem counts again
    Path(destination).parent.mkdir(parents=True)
    Path(destination).write_text("#usda 1.0\n", encoding="utf-8")
    assert mc.awaiting_approval(contract, report, published_roots=(str(tmp_path / "custody"),)) == (set(), set())

