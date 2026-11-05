"""Whole-telescope LWIR helpers of the jwst_anomaly_scenes atlas: verdict words, matrix groups, zoom boxes and the LWIR rules."""

import sys
from pathlib import Path

import pytest

import readable  # missing and untraversable paths both read as not mounted

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dtlib import anomaly_atlas as atlas  # noqa: E402


def test_verdict_words_separate_detection_from_absence():
    assert atlas.verdict_word({"status": "measured", "observable": True, "contrast_k": 4.6}) == "observable"
    assert atlas.verdict_word({"status": "measured", "observable": False, "contrast_k": 0.2}) == "below threshold"
    assert atlas.verdict_word({"status": "measured", "observable": False, "contrast_k": 0.0}) == "no change seen"
    assert atlas.verdict_word({"status": "unsourced", "observable": False, "contrast_k": 225.0}) == "unsourced"
    assert atlas.verdict_word({"status": "sampling_capped", "observable": False, "contrast_k": 1.0}) == "sampling capped"
    assert atlas.verdict_word({"in_frame": False, "status": "out_of_frame"}) == "out of frame"
    assert atlas.verdict_word({"status": "visible", "observable": True}) == "observable"


def test_matrix_groups_follow_the_verdict():
    assert atlas.matrix_group({"status": "below_resolution", "observable": False}) == "below"
    assert atlas.matrix_group({"status": "unresolved", "observable": False}) == "below"
    assert atlas.matrix_group({"status": "occluded", "observable": False}) == "absent"
    assert atlas.matrix_group({"status": "unsourced", "observable": False, "contrast_k": 3.0}) == "unsourced"
    assert atlas.matrix_group({"status": "measured", "observable": True, "contrast_k": 3.0}) == "observable"


def test_zoom_box_holds_every_site_in_a_frame_aspect_crop():
    width, height = 2464, 2056
    sites = [(1000.0, 900.0), (1300.0, 950.0), (1120.0, 1010.0)]
    rows, cols = atlas.zoom_box(sites, width, height)
    for u, v in sites:
        assert cols.start + atlas.LWIR_ZOOM_PAD_PX <= u + 1 and u <= cols.stop - atlas.LWIR_ZOOM_PAD_PX
        assert rows.start <= v < rows.stop
    assert abs((cols.stop - cols.start) / (rows.stop - rows.start) - width / height) < 0.02


def test_zoom_box_stays_inside_the_frame():
    rows, cols = atlas.zoom_box([(5.0, 5.0), (40.0, 2050.0)], 2464, 2056)
    assert rows.start >= 0 and cols.start >= 0 and rows.stop <= 2056 and cols.stop <= 2464


def test_lwir_rules_are_named_by_what_they_do():
    from dtlib import lwir_scene
    assert lwir_scene.RULES["cell"] == {"leaf_temperatures": False, "unsourced_by": "max"}
    assert lwir_scene.RULES["leaf"] == {"leaf_temperatures": True, "unsourced_by": "mean"}
    assert set(atlas.RULE_TITLES) == set(lwir_scene.RULES)
    assert atlas.rule_title("leaf", "leaf").endswith("the run of record") and "no run of record" in atlas.rule_title("cell", "leaf")


@readable.needs_records
@pytest.mark.parametrize(("attempt", "rule"), [("anomaly_scene_combined_v1__20261005T064357Z__apmc5__35e4d9", "cell"), ("anomaly_scene_combined_v1__20261009T210557Z__apmc5__8d5df0", "leaf")])
def test_the_rule_of_record_is_read_from_the_sealed_run(attempt: str, rule: str):
    from dtlib import lwir_scene
    tables = Path("/data/groups/digital_twin/records/runs/semantics_zones_anomalies") / attempt / "attempt/outputs/tables"
    if not tables.is_dir():
        pytest.skip(f"sealed record {attempt} is not on this host")
    assert lwir_scene.run_rule(tables) == rule
