"""The fault-truth check passes a published anomaly scene and rejects truth that leaks into what a sensor renders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dtlib import anomaly_release, anomaly_scene, gatefixtures
from programs import fault_truth_check

PACKAGE = Path("/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v1")
SCENE = PACKAGE / "single" / "crater_c3_seg01"
RENDERED = SCENE / "anomaly_scene.usda"
LABELLED = SCENE / "anomaly_scene_labeled.usda"
TRUTH = SCENE / "truth" / "simulator_truth.json"
TEAM = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not RENDERED.is_file(), reason="published jwst_anomaly_scenes v1 not mounted")


def failed(result: dict) -> list[str]:
    """Names of the judged rows a result failed."""
    return [row["check"] for row in result["rows"] if row["status"] == "FAIL"]


def damage_root() -> tuple[str, dict]:
    """One damage subtree of the scene's truth, and its record."""
    record = json.loads(TRUTH.read_text(encoding="utf-8"))[anomaly_scene.TRUTH_FIELD[0]][anomaly_scene.TRUTH_FIELD[1]][0]
    return next(iter(anomaly_release.leaves(record).values())), record


def test_a_published_scene_passes_and_every_judged_row_carries_the_report_fields() -> None:
    result = fault_truth_check.check_scene(SCENE)
    assert result["passed"] and failed(result) == []
    assert all({"check", "expected", "measured", "threshold", "status"} <= set(row) for row in result["rows"])
    assert {row["check"].split("[")[0] for row in result["rows"]} == {"fault_truth.document", "fault_truth.rendered_stage", "fault_truth.plain_attributes", "fault_truth.labelled_stage"}


def test_the_labelled_stage_really_carries_what_the_rendered_stage_must_not() -> None:
    # without this the rendered-stage row could pass because the scan sees no label anywhere
    assert fault_truth_check.truth_labels(RENDERED) == []
    assert len(fault_truth_check.truth_labels(LABELLED)) >= len(fault_truth_check.LABEL_ATTRIBUTES)


def test_truth_labels_on_the_stage_a_sensor_renders_are_rejected_and_nothing_else_is(tmp_path: Path) -> None:
    prim, record = damage_root()
    leaking = gatefixtures.truth_labelled(RENDERED, tmp_path / "anomaly_scene.usda", prim=prim, labels={"semantics:labels:damage": record["family_class"], "semantics:labels:anomaly": record["anomaly_key"]})
    result = fault_truth_check.check_scene(SCENE, rendered=[leaking])
    assert failed(result) == ["fault_truth.rendered_stage[anomaly_scene.usda]"]
    leaked = next(row for row in result["rows"] if row["status"] == "FAIL")["detail"]
    assert set(leaked) == {f"{prim} semantics:labels:damage", f"{prim} semantics:labels:anomaly"}


def test_one_leaked_label_of_any_kind_is_enough(tmp_path: Path) -> None:
    prim, record = damage_root()
    for index, name in enumerate(fault_truth_check.LABEL_ATTRIBUTES):
        leaking = gatefixtures.truth_labelled(RENDERED, tmp_path / str(index) / "anomaly_scene.usda", prim=prim, labels={name: record["family_class"]})
        assert not fault_truth_check.check_scene(SCENE, rendered=[leaking])["passed"]


def test_truth_under_a_field_consumers_are_denied_is_rejected_in_the_document(tmp_path: Path) -> None:
    registry = yaml.safe_load((TEAM / "config/targets/jwst/fault_registry_v3.yaml").read_text(encoding="utf-8"))
    for field in registry["truth_access"]["group2_denied_fields"]:
        moved = gatefixtures.truth_document_moved(TRUTH, tmp_path / field / "simulator_truth.json", field=field)
        result = fault_truth_check.check_scene(SCENE, truth_document=moved)
        assert failed(result) == ["fault_truth.document"] and not result["passed"]
        # the labelled stage cannot be judged against a document that failed, and a blocked required row is not a pass
        assert [row["status"] for row in result["rows"] if row["check"].startswith("fault_truth.labelled_stage")] == ["BLOCKED"]
        assert field in " ".join(next(row for row in result["rows"] if row["check"] == "fault_truth.document")["detail"])


def test_a_truth_document_without_its_access_rule_is_rejected(tmp_path: Path) -> None:
    content = json.loads(TRUTH.read_text(encoding="utf-8"))
    content["access"] = ""
    blank = tmp_path / "simulator_truth.json"
    blank.write_text(json.dumps(content), encoding="utf-8")
    assert failed(fault_truth_check.check_scene(SCENE, truth_document=blank)) == ["fault_truth.document"]


def test_a_scene_without_its_truth_document_is_rejected(tmp_path: Path) -> None:
    result = fault_truth_check.check_scene(SCENE, truth_document=tmp_path / "simulator_truth.json")
    assert "fault_truth.document" in failed(result) and not result["passed"]


def test_plain_damage_attributes_on_the_rendered_stage_are_reported_and_never_decide() -> None:
    rows = [row for row in fault_truth_check.check_scene(SCENE)["rows"] if row["check"].startswith("fault_truth.plain_attributes")]
    assert rows and all(row["status"] == "REPORTED" for row in rows)
    assert all(row["detail"] for row in rows)


def test_a_fixture_never_touches_the_scene_it_is_derived_from(tmp_path: Path) -> None:
    before = anomaly_release.sha256_file(RENDERED), anomaly_release.sha256_file(TRUTH)
    prim, record = damage_root()
    gatefixtures.truth_labelled(RENDERED, tmp_path / "a.usda", prim=prim, labels={"semantics:labels:damage": record["family_class"]})
    gatefixtures.truth_document_moved(TRUTH, tmp_path / "b.json", field="fault_labels")
    assert (anomaly_release.sha256_file(RENDERED), anomaly_release.sha256_file(TRUTH)) == before
