"""The runner reports every named check of the gate on a published release, each under its own name with its own verdict."""

from __future__ import annotations

from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

from programs import fault_truth_check, mission_frames_check, named_checks, provenance_check, target_adapter_check, telemetry_schema_check

TEAM = Path(__file__).resolve().parents[1]
ASSETS = Path("/data/shared/assets/digital_twin")
FRAME_GRAPH = ASSETS / "frame_reference/versions/v1/interface/frame_graph.json"
ROMAN = ASSETS / "roman_inspect_scene/versions/v4"

pytestmark = pytest.mark.skipif(not (FRAME_GRAPH.is_file() and ROMAN.is_dir()), reason="published releases or frame reference not mounted")


@pytest.fixture(scope="module")
def report() -> dict:
    return named_checks.run_checks("roman", package=ROMAN, root=TEAM, frame_graph=FRAME_GRAPH)


@readable.needs_records
def test_every_named_check_is_reported_under_its_own_name(report: dict) -> None:
    assert [check["check"] for check in report["checks"]] == [target_adapter_check.CHECK, telemetry_schema_check.CHECK, fault_truth_check.CHECK, mission_frames_check.CHECK, provenance_check.CHECK]


@readable.needs_records
def test_every_line_carries_expected_measured_threshold_and_status(report: dict) -> None:
    lines = [line for check in report["checks"] for line in check["rows"]]
    assert lines and all({"check", "expected", "measured", "threshold", "status"} <= set(line) for line in lines)


@readable.needs_records
def test_a_target_without_an_anomaly_set_has_its_fault_truth_reported_not_judged(report: dict) -> None:
    assert report["checks_not_judged"] == [fault_truth_check.CHECK]
    assert next(check for check in report["checks"] if check["check"] == fault_truth_check.CHECK)["status"] == named_checks.NOT_JUDGED


@readable.needs_records
def test_the_report_is_green_only_when_every_judged_check_passes(report: dict) -> None:
    judged = [check for check in report["checks"] if check["status"] != named_checks.NOT_JUDGED]
    assert report["green"] == all(check["status"] == "PASS" for check in judged)
    assert report["checks_passing"] == sum(1 for check in report["checks"] if check["status"] == "PASS")
    assert all(bool(check["rows_failing"]) == (check["status"] == "FAIL") for check in judged)


def test_a_directory_that_is_not_a_release_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        named_checks.run_checks("roman", package=tmp_path, root=TEAM, frame_graph=FRAME_GRAPH)


@readable.needs_records
def test_the_provenance_check_compares_licences_against_the_target_release_provenance(report: dict) -> None:
    provenance = next(check for check in report["checks"] if check["check"] == provenance_check.CHECK)
    licences = next(line for line in provenance["rows"] if line["check"] == f"{provenance_check.CHECK}.licences_are_disposed")
    assert "against its release provenance" in licences["expected"] and licences["status"] == "PASS"
