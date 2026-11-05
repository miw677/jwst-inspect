"""The v1.1 inspector specification validates, and its catalog, lens-rule, mount and pending checks refuse a changed value."""

import copy
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

from dtlib import inspector_spec

PACKAGE = Path(__file__).resolve().parents[1]
SPEC = PACKAGE / "interface/v2/inspector_spec_v1_1.yaml"


@pytest.fixture(scope="module")
def spec():
    data = inspector_spec.load(SPEC)
    if not Path(data["sources"]["flir_boson_datasheet"]["facts_table"]["path"]).is_file():
        pytest.skip("the catalog run of record is not readable from this checkout")
    return data


@readable.needs_records
def test_v1_1_validates_with_no_problems(spec):
    assert inspector_spec.validate(spec, PACKAGE) == []


@readable.needs_records
def test_a_value_off_its_catalog_fact_is_refused(spec):
    changed = copy.deepcopy(spec)
    changed["sensors"]["thermal_camera"]["lens"]["candidates"]["20640A032"]["transmission"]["value"] = 0.93
    assert any("differs from catalog fact lens_640_a032" in p for p in inspector_spec.validate(changed, PACKAGE))


@readable.needs_records
def test_a_lens_the_rule_does_not_choose_is_refused(spec):
    changed = copy.deepcopy(spec)
    changed["sensors"]["thermal_camera"]["lens"]["selected"] = "20640AS50"
    assert any("is not the rule's choice" in p for p in inspector_spec.validate(changed, PACKAGE))


@readable.needs_records
def test_an_uncatalogued_value_without_its_gap_is_refused(spec):
    changed = copy.deepcopy(spec)
    changed["gaps"] = [row for row in changed["gaps"] if row["id"] != "G-LWIR-01"]
    assert any("names no gap" in p for p in inspector_spec.validate(changed, PACKAGE))


@readable.needs_records
def test_a_star_tracker_value_off_its_catalog_fact_is_refused(spec):
    changed = copy.deepcopy(spec)
    changed["star_tracker"]["block"]["values"]["update_hz"]["value"] = 11
    problems = inspector_spec.validate(changed, PACKAGE)
    assert any("differs from catalog fact update_hz" in p for p in problems)
    if (PACKAGE / spec["star_tracker"]["merged_from"]["readable_copy"]).is_file():
        assert any("include it verbatim" in p for p in problems)


@readable.needs_records
def test_the_column_and_row_terms_cite_their_catalog_facts(spec):
    changed = copy.deepcopy(spec)
    changed["sensors"]["thermal_camera"]["noise_model"]["column_row_alternatives_k"]["professional"]["row"]["value"] = 0.019
    assert any("differs from catalog fact netd_mk" in p for p in inspector_spec.validate(changed, PACKAGE))


def test_v1_footprint_columns_are_unchanged():
    v1 = inspector_spec.load(PACKAGE / "interface/v2/inspector_spec_v1.yaml")
    assert "thermal_camera" not in v1["sensors"]
    assert inspector_spec.FOOTPRINT_COLUMNS == ("range_m", "range_source", "ifov_rad", "footprint_m", "resolvable_m")
