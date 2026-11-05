"""Label map, label overlay, observability summary, mask parsing and atlas label placement of the jwst_anomaly_scenes release."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dtlib import anomaly_atlas as atlas  # noqa: E402
from dtlib import anomaly_release as ar  # noqa: E402

MAP = ROOT / "interface/v2/damage_label_map_v1.yaml"
MAP_V1_1 = ROOT / "interface/v2/damage_label_map_v1_1.yaml"
COMBINED = ROOT / "config/targets/jwst/anomaly_scene_combined_v1.yaml"
REGISTRY = ROOT / "config/targets/jwst/fault_registry_v3.yaml"


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def truth(records: list[dict], not_applicable: list[dict] | None = None) -> dict:
    return {"simulator_truth": {"damage_labels": records}, "not_applicable": not_applicable or []}


def crater(key: str = "A0001", root: str = "/World/PrimaryMirror/Segment_13/Damage_A0001", **extra) -> dict:
    return {"anomaly_key": key, "family_class": "micrometeoroid_crater", "damage_layer": {"leaves": {"patch": {"subtree_root": root}}}, **extra}


def test_committed_label_map_has_unique_ids_and_covers_every_family():
    label_map = load(MAP)
    for kind in ("damage", "damage_part"):
        ids = [row["id"] for row in label_map[kind]]
        assert len(ids) == len(set(ids)) and min(ids) == 1
    assert label_map["background"] == {"id": 0, "name": "no_damage"}
    combined = load(COMBINED)
    families = set(combined["families"]) | {row["family_class"] for row in combined.get("not_drawn", [])}
    families |= {f["family_class"] for f in load(REGISTRY)["families"]["visual"].values() if f.get("family_class")}
    assert families <= set(ar.label_ids(label_map, "damage"))


def test_committed_v1_1_map_rebuilds_to_itself_and_keeps_v1_ids():
    v1, v1_1 = load(MAP), load(MAP_V1_1)
    for kind in ("damage", "damage_part"):
        assert v1_1[kind][: len(v1[kind])] == v1[kind]
    assert v1_1["schema"] == ar.LABEL_MAP_SCHEMA_V1_1
    parts = [row["name"] for row in v1_1["damage_part"]]
    assert ar.build_label_map(load(COMBINED), load(REGISTRY), parts, previous=copy.deepcopy(v1_1)) == v1_1


def test_rebuilding_the_label_map_keeps_every_id_and_appends_new_names():
    label_map = load(MAP)
    parts = [row["name"] for row in label_map["damage_part"]]
    rebuilt = ar.build_label_map(load(COMBINED), load(REGISTRY), parts, previous=copy.deepcopy(label_map))
    assert {k: v for k, v in rebuilt.items() if k not in ("schema", "visibility_state")} == {k: v for k, v in label_map.items() if k != "schema"}
    assert rebuilt["schema"] == ar.LABEL_MAP_SCHEMA_V1_1
    assert [row["name"] for row in rebuilt["visibility_state"]] == list(ar.VISIBILITY_STATES)
    assert rebuilt["visibility_state"][-1] == {"id": len(ar.VISIBILITY_STATES), "name": "marginal"}
    grown = ar.build_label_map({"families": ["a_new_family"]}, {"families": {"visual": {}}}, parts + ["a_new_part"], previous=copy.deepcopy(label_map))
    for kind in ("damage", "damage_part"):
        assert grown[kind][: len(label_map[kind])] == label_map[kind]
    assert grown["damage"][-1] == {"id": max(r["id"] for r in label_map["damage"]) + 1, "name": "a_new_family"}
    assert grown["damage_part"][-1]["name"] == "a_new_part"


def test_overlay_labels_each_composed_damage_subtree_and_nothing_else(tmp_path):
    pytest.importorskip("pxr")
    (tmp_path / "scene.usda").write_text('#usda 1.0\ndef Xform "World"\n{\n    def Xform "PrimaryMirror"\n    {\n        def Xform "Segment_13"\n        {\n'
                                         '            def Xform "Damage_A0001"\n            {\n            }\n        }\n    }\n}\n', encoding="utf-8")
    doc = truth([crater(), crater("A0002", "/World/PrimaryMirror/Segment_13/Damage_A0002")])
    present = ar.present_subtrees(tmp_path / "scene.usda", doc)
    assert present == {"/World/PrimaryMirror/Segment_13/Damage_A0001"}
    (tmp_path / "scene_labeled.usda").write_text(ar.overlay_text(doc, load(MAP), "scene.usda", present), encoding="utf-8")
    check = ar.check_overlay(tmp_path / "scene_labeled.usda", doc, present)
    assert check["status"] == "PASS" and check["expected"] == check["labeled"] == 1 and not check["stray"]


def test_overlay_check_fails_on_a_wrong_label(tmp_path):
    pytest.importorskip("pxr")
    (tmp_path / "scene.usda").write_text('#usda 1.0\ndef Xform "World"\n{\n    def Xform "Damage_A0001"\n    {\n    }\n}\n', encoding="utf-8")
    doc = truth([crater(root="/World/Damage_A0001")])
    text = ar.overlay_text(doc, load(MAP), "scene.usda").replace('"micrometeoroid_crater"', '"film_perforation"')
    (tmp_path / "scene_labeled.usda").write_text(text, encoding="utf-8")
    check = ar.check_overlay(tmp_path / "scene_labeled.usda", doc)
    assert check["status"] == "FAIL" and check["wrong"][0]["damage"] == ["film_perforation"]


def test_overlay_refuses_a_part_the_map_does_not_name():
    record = crater()
    record["damage_layer"]["leaves"] = {"not_a_part": {"subtree_root": "/World/Damage_A0001"}}
    with pytest.raises(ValueError, match="not in the frozen label map"):
        ar.overlay_text(truth([record]), load(MAP), "scene.usda")


def test_label_rows_refuse_a_family_outside_the_map():
    record = crater()
    record["family_class"] = "not_a_family"
    with pytest.raises(ValueError, match="not in the frozen label map"):
        ar.label_rows("digital_twin/jwst_anomaly_scenes@v1", "s", "single", truth([record]), {}, load(MAP))


def test_best_status_keeps_inspector_and_diagnostic_views_apart():
    record = crater(observability={
        "mirror_specular/A0001_closeup": {"range_m": 5.0, "footprints": {"relief": {"label": "damaged_visible", "observable_positive": True}}},
        "mirror_specular/A0001_survey": {"range_m": 25.0, "footprints": {"relief": {"label": "damaged_below_resolution", "observable_positive": False}}},
        "mirror_specular/A0001_diagnostic": {"range_m": 1.5, "range_quantity": "diagnostic_not_inspector", "footprints": {"relief": {"label": "damaged_unresolved"}}},
    })
    status = ar.best_status(record)
    assert status["inspector"]["relief"] == {"best_label": "damaged_visible", "observable_ranges_m": [5.0]}
    assert status["diagnostic"]["relief"] == {"best_label": "damaged_unresolved", "observable_ranges_m": []}


def test_locate_names_the_nearest_named_ancestor():
    names = {"/World/Sunshield/Layer_000": "sunshield layer 1 (Layer_000)"}
    assert ar.locate("/World/Sunshield/Layer_000/Damage_A0517/hole", names) == "sunshield layer 1 (Layer_000)"
    assert ar.locate("/World/Bus/Panel", names) == "Bus"


def test_mask_rows_read_footprint_preset_and_view_from_the_mask_name(tmp_path):
    (tmp_path / "masks").mkdir()
    (tmp_path / "views.json").write_text(json.dumps([{"name": "A0508_closeup"}, {"name": "A0508_survey"}]), encoding="utf-8")
    (tmp_path / "lighting_presets.json").write_text(json.dumps({"presets": ["sunshield_backlit", "mirror_specular"]}), encoding="utf-8")
    mask = np.zeros((4, 6), dtype=bool)
    mask[1, 2:4] = True
    np.save(tmp_path / "masks/A0508__hole__sunshield_backlit__A0508_closeup__damage_mask.npy", mask)
    rows = ar.mask_rows(tmp_path, "perforation_a", truth([]))
    assert len(rows) == 1
    row = rows[0]
    assert (row["anomaly_key"], row["footprint"], row["preset"], row["view"]) == ("A0508", "hole", "sunshield_backlit", "A0508_closeup")
    assert (row["height"], row["width"], row["damage_pixels"]) == (4, 6, 2)


def test_place_labels_keeps_each_site_on_its_side_in_top_to_bottom_order():
    points = [(10.0, 50.0), (90.0, 20.0), (20.0, 10.0), (80.0, 70.0)]
    anchors = atlas.place_labels(points, y_top=0.0, y_bottom=100.0, x_left=-5.0, x_right=105.0, x_split=50.0)
    assert [a[0] for a in anchors] == [-5.0, 105.0, -5.0, 105.0]
    assert anchors[2][1] < anchors[0][1] and anchors[1][1] < anchors[3][1]
    assert all(0.0 < a[1] < 100.0 for a in anchors)
