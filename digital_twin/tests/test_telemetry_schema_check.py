"""The telemetry-schema check judges the measurement specification the mission contract names and rejects one that is unfrozen, incomplete, leaking truth or out of step with the Group 2 register."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

from dtlib import gatefixtures, gaterows, inspector_spec
from programs import telemetry_schema_check

TEAM = Path(__file__).resolve().parents[1]
INTERFACE = TEAM / "interface" / "v2"
# the newest specification, which is the one that agrees with the register as it stands
NEWEST = sorted(INTERFACE.glob("inspector_spec_v*.yaml"), key=lambda p: tuple(int(part) for part in p.stem.removeprefix("inspector_spec_v").split("_")))[-1]
SPEC = inspector_spec.load(NEWEST)
LIVE = Path(SPEC["extends"]["path"]).is_file() and inspector_spec.register_path(SPEC, TEAM).is_file()

pytestmark = pytest.mark.skipif(not LIVE, reason="published inspector package or Group 2 register not available")


def failed(specification: Path) -> set[str]:
    """The rows a specification fails, without the check's prefix."""
    return {name.split(".", 1)[1] for name in gaterows.failed(telemetry_schema_check.check_schema(root=TEAM, specification=specification)["rows"])}


def control(tmp_path: Path) -> Path:
    """The newest specification, frozen, so one other fault can be isolated."""
    destination = tmp_path / "control" / NEWEST.name
    if SPEC["status"] == "frozen":
        destination.parent.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copyfile(NEWEST, destination))
    return gatefixtures.yaml_with(NEWEST, destination, lambda spec: spec.update(status="frozen"))


def broken(tmp_path: Path, edit) -> Path:
    """The control with one further edit."""
    return gatefixtures.yaml_with(control(tmp_path), tmp_path / "broken" / NEWEST.name, edit)


@readable.needs_records
def test_a_frozen_specification_that_agrees_with_the_register_passes_every_row(tmp_path: Path) -> None:
    result = telemetry_schema_check.check_schema(root=TEAM, specification=control(tmp_path))
    assert all({"check", "expected", "measured", "threshold", "status"} <= set(row) for row in result["rows"])
    assert result["passed"] and [row["status"] for row in result["rows"]] == ["PASS"] * len(result["rows"])


@readable.needs_records
def test_an_unfrozen_specification_fails_frozen_and_nothing_else(tmp_path: Path) -> None:
    draft = gatefixtures.yaml_with(control(tmp_path), tmp_path / "draft" / NEWEST.name, lambda spec: spec.update(status="draft"))
    assert failed(draft) == {"frozen"}


@readable.needs_records
def test_the_specification_the_contract_names_is_judged_by_default() -> None:
    result = telemetry_schema_check.check_schema(root=TEAM)
    named = telemetry_schema_check.named_specification(telemetry_schema_check.newest_contract(INTERFACE), TEAM)
    assert result["specification"] == named.name


@readable.needs_records
def test_a_sensor_without_a_validity_flag_fails_sensor_statements(tmp_path: Path) -> None:
    def edit(spec: dict) -> None:
        del spec["sensors"][next(iter(spec["sensors"]))]["validity_flag"]

    assert failed(broken(tmp_path, edit)) == {"sensor_statements", "validator"}


@readable.needs_records
def test_a_truth_field_on_the_observable_allowlist_fails_truth_separation(tmp_path: Path) -> None:
    assert failed(broken(tmp_path, lambda spec: spec["observable_allowlist"].append(spec["truth_only"][0]))) == {"truth_separation", "validator"}


@readable.needs_records
def test_a_forbidden_field_that_is_not_declared_truth_only_fails_truth_separation(tmp_path: Path) -> None:
    def edit(spec: dict) -> None:
        forbidden = next(entry["field"] for entry in spec["record_fields"] if entry["access"].startswith("forbidden"))
        spec["truth_only"].remove(forbidden)

    assert failed(broken(tmp_path, edit)) == {"truth_separation"}


@readable.needs_records
def test_a_record_field_with_another_access_than_the_register_fails_register_agreement(tmp_path: Path) -> None:
    def edit(spec: dict) -> None:
        entry = next(entry for entry in spec["record_fields"] if entry["access"] == "metadata_only")
        entry["access"] = "permitted_observation"

    assert failed(broken(tmp_path, edit)) == {"register_agreement", "validator"}


@readable.needs_records
def test_a_record_field_the_register_does_not_carry_fails_register_agreement(tmp_path: Path) -> None:
    def edit(spec: dict) -> None:
        spec["record_fields"].append({"field": "target_internal_telemetry.not_in_register", "access": "permitted_observation", "source": "target"})

    assert failed(broken(tmp_path, edit)) == {"register_agreement", "validator"}


@readable.needs_records
def test_a_register_other_than_the_pinned_one_fails_register_pin(tmp_path: Path) -> None:
    def edit(spec: dict) -> None:
        spec["aligned_with"]["measurement_register_sha256"] = hashlib.sha256(NEWEST.read_bytes()).hexdigest()

    assert failed(broken(tmp_path, edit)) == {"register_pin", "validator"}


@readable.needs_records
def test_an_absent_register_blocks_its_rows_and_fails_the_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inspector_spec, "REGISTER_OVERRIDE", str(tmp_path / "absent.yaml"))
    result = telemetry_schema_check.check_schema(root=TEAM, specification=control(tmp_path))
    statuses = {row["check"].split(".", 1)[1]: row["status"] for row in result["rows"]}
    assert statuses["register_pin"] == statuses["register_agreement"] == "BLOCKED" and not result["passed"]


def test_a_fixture_never_touches_what_it_is_derived_from(tmp_path: Path) -> None:
    before = hashlib.sha256(NEWEST.read_bytes()).hexdigest()
    broken(tmp_path, lambda spec: spec["truth_only"].pop())
    assert hashlib.sha256(NEWEST.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError):
        gatefixtures.yaml_with(NEWEST, tmp_path / "same.yaml", dict.copy)
