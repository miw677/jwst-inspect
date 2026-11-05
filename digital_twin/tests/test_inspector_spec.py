"""G1-23 measurement specification, the newest frozen version: sensors complete, register alignment, disjoint observable and truth fields, and a footprint table that regenerates from the published intrinsics."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

from dtlib import inspector_spec as spec_lib

ROOT = Path(__file__).resolve().parents[1]
# the newest frozen specification; the superseded drafts pin sheets that the in-place amendment of the published inspector replaced
SPEC = max((ROOT / "interface" / "v2").glob("inspector_spec_v1*.yaml"), key=lambda p: tuple(int(part) for part in p.stem.removeprefix("inspector_spec_v").split("_")))
LIVE = Path("/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_spec.yaml").is_file()
# a package-only checkout carries no Group 2 register unless DT_MEASUREMENT_REGISTER names one
REGISTER = spec_lib.register_path(spec_lib.load(SPEC), ROOT).is_file()


@pytest.fixture(scope="module")
def spec() -> dict:
    return spec_lib.load(SPEC)


@readable.needs_records
@pytest.mark.skipif(not LIVE, reason="published inspector package not mounted on this host")
@pytest.mark.skipif(not REGISTER, reason="no Group 2 measurement register beside this package; set DT_MEASUREMENT_REGISTER")
def test_the_specification_validates_with_no_problems(spec: dict) -> None:
    assert spec_lib.validate(spec, ROOT) == []


@readable.needs_records
@pytest.mark.skipif(not LIVE, reason="published inspector package not mounted on this host")
@pytest.mark.skipif(not REGISTER, reason="no Group 2 measurement register beside this package; set DT_MEASUREMENT_REGISTER")
def test_a_changed_register_is_refused(spec: dict) -> None:
    broken = copy.deepcopy(spec)
    broken["aligned_with"]["measurement_register_sha256"] = "0" * 64
    assert any("the Group 2 interface changed" in p for p in spec_lib.validate(broken, ROOT))


def test_the_register_path_follows_the_override(spec: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(spec_lib, "REGISTER_OVERRIDE", str(tmp_path / "register.yaml"))
    assert spec_lib.register_path(spec, ROOT) == tmp_path / "register.yaml"
    monkeypatch.setattr(spec_lib, "REGISTER_OVERRIDE", "")
    assert spec_lib.register_path(spec, ROOT) == ROOT.parent / spec["aligned_with"]["measurement_register"]


def test_every_sensor_has_the_g1_23_fields(spec: dict) -> None:
    for name, body in spec["sensors"].items():
        for key in spec_lib.SENSOR_KEYS:
            assert body.get(key), f"{name} lacks {key}"


def test_observable_and_truth_fields_are_disjoint(spec: dict) -> None:
    assert not set(spec["observable_allowlist"]) & set(spec["truth_only"])


@pytest.mark.skipif(not LIVE, reason="published inspector package not mounted on this host")
def test_footprint_table_regenerates_exactly(spec: dict) -> None:
    rows = spec_lib.footprint_rows(spec, ROOT)
    with (ROOT / spec["observability"]["footprint_table"]).open(encoding="utf-8") as handle:
        committed = list(csv.DictReader(handle))
    assert len(committed) == len(rows)
    for got, want in zip(committed, rows, strict=True):
        assert float(got["range_m"]) == want["range_m"]
        assert float(got["footprint_m"]) == pytest.approx(want["footprint_m"], rel=1e-8)
        assert float(got["resolvable_m"]) == pytest.approx(want["resolvable_m"], rel=1e-8)


def test_footprint_sidecar_records_the_inputs_the_table_came_from(spec: dict) -> None:
    table = ROOT / spec["observability"]["footprint_table"]
    sidecar = json.loads(table.with_suffix(".sidecar.json").read_text(encoding="utf-8"))
    assert sidecar["extends"] == spec["extends"], f"regenerate with {sidecar['generated_by']}"
    if "--spec" in sidecar["generated_by"]:
        assert sidecar["generated_by"].split("--spec ", 1)[1].split()[0] == sidecar["specification"], "the recorded command rebuilds another specification"
    assert sidecar["table_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    with table.open(encoding="utf-8") as handle:
        assert sidecar["rows"] == len(list(csv.DictReader(handle)))


@readable.needs_records
@pytest.mark.skipif(not LIVE, reason="published inspector package not mounted on this host")
def test_a_datasheet_value_without_its_source_is_refused(spec: dict) -> None:
    broken = copy.deepcopy(spec)
    broken["sensors"]["camera"]["noise_model"]["temporal_dark_noise_e"]["source"] = ""
    assert any("temporal_dark_noise_e" in p and "names no source" in p for p in spec_lib.validate(broken, ROOT))


@readable.needs_records
@pytest.mark.skipif(not LIVE, reason="published inspector package not mounted on this host")
def test_a_stale_extended_digest_is_refused(spec: dict) -> None:
    broken = copy.deepcopy(spec)
    broken["extends"]["sha256"] = broken["extends"]["superseded"][0]["sha256"]
    assert any("sha256 differs" in p for p in spec_lib.validate(broken, ROOT))


def test_sheet_differences_names_every_changed_field() -> None:
    old = {"camera": {"fps": 34}, "mass": {"dry_kg": 10.0, "inertia": [1, 2, 3]}, "stores": {"n2": 1.0}}
    new = {"camera": {"fps": 34}, "mass": {"dry_kg": 11.0, "inertia": [1, 2, 4]}, "stores": {"n2": 1.0, "xe": 2.0}}
    assert spec_lib.sheet_differences(old, new) == ["mass.dry_kg", "mass.inertia", "stores.xe"]


@readable.needs_records
@pytest.mark.skipif(not LIVE, reason="published inspector package not mounted on this host")
def test_a_missing_readable_copy_is_reported_not_skipped(spec: dict, tmp_path: Path) -> None:
    broken = copy.deepcopy(spec)
    broken["extends"]["superseded"][0]["readable_copy"] = str(tmp_path / "gone" / "inspector_spec.yaml")
    assert any("is missing" in p for p in spec_lib.validate(broken, ROOT))


@readable.needs_records
@pytest.mark.skipif(not LIVE, reason="published inspector package not mounted on this host")
def test_a_superseded_entry_that_misstates_its_differences_is_refused(spec: dict) -> None:
    broken = copy.deepcopy(spec)
    broken["extends"]["superseded"][0]["differs_in"] = ["mass.dry_kg"]
    assert any("differs_in" in p and "is not the measured" in p for p in spec_lib.validate(broken, ROOT))
