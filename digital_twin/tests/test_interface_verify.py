"""The interface verifier settles each former review by measurement, and each check can fail."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
import yaml

from programs import interface_verify

TEAM_ROOT = Path(os.environ.get("DT_TEAM_ROOT", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution"))
SPEC = TEAM_ROOT / "config" / "interface_verification.yaml"
RECORD = TEAM_ROOT / "interface" / "interface_verification_v1.json"

def _readable_file(path: Path) -> bool:
    """True only when the file exists and this account may read it."""
    try:
        return path.is_file() and os.access(path, os.R_OK)
    except OSError:
        return False


# The historical execution record lives outside Git; a clone or principal without it skips the preservation checks instead of failing.
pytestmark = pytest.mark.skipif(not _readable_file(SPEC) or not _readable_file(RECORD), reason="historical execution record absent or unreadable under DT_TEAM_ROOT")


def _spec() -> dict:
    return yaml.safe_load(SPEC.read_text(encoding="utf-8"))


def _item(item_id: str) -> dict:
    for item in _spec()["items"]:
        if item["id"] == item_id:
            return {**item, "_artifact_path": str(TEAM_ROOT / item["artifact"])}
    raise KeyError(item_id)


def _criteria() -> dict:
    """Criteria from the chain the stored record was built against, so the test follows the record."""
    payload = json.loads(RECORD.read_text(encoding="utf-8"))
    run_dirs = [TEAM_ROOT / "runs" / name for name in payload["chain_runs"]]
    present = [directory for directory in run_dirs if directory.is_dir()]
    if len(present) != len(run_dirs):
        pytest.skip("the chain the verification record cites is no longer on disk")
    return interface_verify.chain_criteria(present)


def _artifact(item: dict):
    return interface_verify.load_artifact(TEAM_ROOT / item["artifact"])


def test_measured_fields_parses_a_criterion_string():
    fields = interface_verify.measured_fields("classes=17 present_in_hierarchy=16 free")
    assert fields == {"classes": "17", "present_in_hierarchy": "16"}


def test_the_stored_record_verifies_every_configured_item():
    if not RECORD.is_file():
        pytest.skip("no verification record has been written")
    payload = json.loads(RECORD.read_text(encoding="utf-8"))
    assert payload["verified"] == payload["total"]
    assert {row["id"] for row in payload["items"]} == {item["id"] for item in _spec()["items"]}
    for row in payload["items"]:
        assert row["verdict"] == "VERIFIED", f"{row['id']}: {row['problems']}"
        assert row["measured"], f"{row['id']} carries no measured value"


@pytest.mark.parametrize("item_id", ["SO-01", "SO-02", "SO-03", "SO-04", "SO-05"])
def test_every_item_verifies_against_the_live_artifacts(item_id):
    item = _item(item_id)
    outcome = interface_verify.CHECKS[item["check"]](item, _artifact(item), _criteria())
    assert outcome["passed"], outcome["problems"]


def test_taxonomy_check_fails_when_the_artifact_disagrees_with_the_run():
    item = _item("SO-01")
    broken = copy.deepcopy(_artifact(item))
    broken["classes_present_in_hierarchy"] = int(broken["classes_present_in_hierarchy"]) - 1
    outcome = interface_verify.CHECKS[item["check"]](item, broken, _criteria())
    assert not outcome["passed"]
    assert any("present_in_hierarchy" in problem for problem in outcome["problems"])


def test_taxonomy_check_fails_on_duplicate_class_ids():
    item = _item("SO-01")
    broken = copy.deepcopy(_artifact(item))
    names = list(broken["classes"])
    broken["classes"][names[1]]["id"] = broken["classes"][names[0]]["id"]
    outcome = interface_verify.CHECKS[item["check"]](item, broken, _criteria())
    assert not outcome["passed"]
    assert any("unique" in problem or "distinct_ids" in problem for problem in outcome["problems"])


def test_zone_check_fails_when_a_zone_drops_its_consumer():
    item = _item("SO-02")
    broken = copy.deepcopy(_artifact(item))
    first = next(iter(broken["zone_classes"]))
    broken["zone_classes"][first]["consumer"] = ""
    outcome = interface_verify.CHECKS[item["check"]](item, broken, _criteria())
    assert not outcome["passed"]
    assert any("consumer" in problem for problem in outcome["problems"])


def test_zone_check_fails_when_the_id_block_is_not_contiguous():
    item = _item("SO-02")
    broken = copy.deepcopy(_artifact(item))
    last = list(broken["zone_classes"])[-1]
    broken["zone_classes"][last]["id"] = int(broken["zone_classes"][last]["id"]) + 7
    outcome = interface_verify.CHECKS[item["check"]](item, broken, _criteria())
    assert not outcome["passed"]
    assert any("contiguous" in problem for problem in outcome["problems"])


def test_glare_check_fails_when_the_run_reports_out_of_tolerance():
    item = _item("SO-03")
    criteria = copy.deepcopy(_criteria())
    criteria["W6-04"]["fields"]["within_tol"] = "False"
    outcome = interface_verify.CHECKS[item["check"]](item, _artifact(item), criteria)
    assert not outcome["passed"]
    assert any("within_tol" in problem for problem in outcome["problems"])


def test_glare_check_fails_when_the_current_record_has_no_render_measurements():
    item = _item("SO-03")
    broken = copy.deepcopy(_artifact(item))
    broken["renders"] = []
    broken["per_class"] = []
    outcome = interface_verify.CHECKS[item["check"]](item, broken, _criteria())
    assert not outcome["passed"]
    assert any("render count" in problem or "per-class" in problem for problem in outcome["problems"])


def test_downstream_check_fails_when_the_labeled_frames_are_absent():
    item = _item("SO-05")
    broken = copy.deepcopy(_artifact(item))
    broken["benchmark_labelled_frames"] = 0
    broken["frames"] = []
    broken["frames_sufficient"] = None
    outcome = interface_verify.CHECKS[item["check"]](item, broken, _criteria())
    assert not outcome["passed"]
    assert any("frames" in problem for problem in outcome["problems"])


def test_current_artifact_hash_must_match_the_certified_chain():
    item = _item("SO-03")
    criteria = copy.deepcopy(_criteria())
    criteria["__artifact_hashes__"][Path(item["artifact"]).name] = ["0" * 64]
    outcome = interface_verify.CHECKS[item["check"]](item, _artifact(item), criteria)
    assert not outcome["passed"]
    assert any("sha256" in problem for problem in outcome["problems"])


def test_contract_check_fails_when_the_dry_run_stops_discriminating():
    item = _item("SO-04")
    criteria = copy.deepcopy(_criteria())
    criteria["W1-04"]["fields"]["dry_run_failures"] = "0"
    criteria["W1-04"]["fields"]["discriminates"] = "False"
    outcome = interface_verify.CHECKS[item["check"]](item, _artifact(item), criteria)
    assert not outcome["passed"]
    assert any("rubber-stamp" in problem or "discriminates" in problem for problem in outcome["problems"])


def test_contract_check_fails_when_a_component_drops_its_pattern():
    item = _item("SO-04")
    broken = copy.deepcopy(_artifact(item))
    broken["components"][0].pop("pattern")
    outcome = interface_verify.CHECKS[item["check"]](item, broken, _criteria())
    assert not outcome["passed"]
    assert any("pattern" in problem for problem in outcome["problems"])


def test_a_corroborating_criterion_that_is_not_pass_fails_the_item():
    item = _item("SO-01")
    criteria = copy.deepcopy(_criteria())
    criteria["W4-02"]["verdict"] = "FAIL"
    outcome = interface_verify.CHECKS[item["check"]](item, _artifact(item), criteria)
    assert not outcome["passed"]
    assert any("W4-02" in problem for problem in outcome["problems"])


def test_an_unknown_check_name_raises_rather_than_passing():
    spec = {"schema": "interface_verification_v1", "items": [dict(_item("SO-01"), check="not_a_check")]}
    with pytest.raises(KeyError):
        interface_verify.verify(spec, TEAM_ROOT, _criteria())
