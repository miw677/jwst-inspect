"""A pair whose repeats flip, or whose contrast sits within the repeat spread of the threshold, is marginal and neither an image-only positive nor negative; a later release carries an earlier release's label ids verbatim."""

from __future__ import annotations

from pathlib import Path

import pytest

from dtlib import anomaly_release as rel
from dtlib import fault_pack as fp

av = pytest.importorskip("programs.anomaly_visibility")
V1_LABELS = Path("/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v1/labels/damage_labels.csv")


def result(status: str, contrast: int, damage: int = 400) -> dict:
    return {"status": status, "contrast_pixels": contrast, "damage_pixels": damage, "resolvable_threshold_px": 2.0, "contrast_fraction_required": 0.1, "label": f"damaged_{status}", "observable_positive": status == "visible"}


def test_a_status_that_flips_across_repeats_is_marginal() -> None:
    verdict = av.repeat_verdict([result("visible", 45), result("unresolved", 35), result("visible", 44)])
    assert verdict["status"] == "marginal" and not verdict["observable_positive"] and not verdict["image_only_eligible"]


def test_a_contrast_within_the_repeat_spread_of_the_threshold_is_marginal() -> None:
    verdict = av.repeat_verdict([result("visible", 41), result("visible", 43), result("visible", 46)])
    assert verdict["status"] == "marginal" and verdict["marginal_reason"].startswith("contrast")


def test_a_contrast_far_above_the_threshold_keeps_its_status() -> None:
    verdict = av.repeat_verdict([result("visible", 300), result("visible", 302), result("visible", 305)])
    assert verdict["status"] == "visible" and verdict["observable_positive"] and verdict["image_only_eligible"]


def test_fewer_repeats_than_configured_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("G1_12S_MARGINAL_REPEATS", "3")
    with pytest.raises(ValueError, match="G1_12S_MARGINAL_REPEATS"):
        av.repeat_verdict([result("visible", 300), result("visible", 302)])


def test_the_pack_never_counts_a_marginal_pair_as_image_only() -> None:
    label = fp.visual_label({"id": "p", "purpose": "closeup", "detectability": {"status": "marginal", "projected_footprint_px": 40.0, "resolvable_threshold_px": 2.0}})
    assert label["status"] == "marginal" and not label["observable_positive"] and not label["image_only_eligible"]


@pytest.mark.skipif(not V1_LABELS.is_file(), reason="published v1 release not mounted")
def test_a_later_release_carries_the_v1_label_ids_verbatim() -> None:
    carried = rel.carried_label_ids(V1_LABELS)
    assert carried and all(row["label_id"].startswith("jwst_anomaly_scenes@v1:") for row in carried.values())
    assert carried[("combined_full", "A0519")]["label_id"] == "jwst_anomaly_scenes@v1:combined_full:A0519"

def truth(footprints: dict[str, dict]) -> dict:
    return {"simulator_truth": {"damage_labels": [{"anomaly_key": "A0001", "observability": {"grazing_relief/closeup": {"range_m": 5.0, "footprints": footprints}}}]}}


def test_folding_repeats_marks_a_flipping_footprint_marginal_and_keeps_agreeing_geometry() -> None:
    primary = truth({"opening": result("visible", 45), "rim": {"status": "occluded", "label": "damaged_occluded", "observable_positive": False}})
    repeats = [truth({"opening": result("unresolved", 35), "rim": {"status": "occluded", "label": "damaged_occluded", "observable_positive": False}}),
               truth({"opening": result("visible", 44), "rim": {"status": "occluded", "label": "damaged_occluded", "observable_positive": False}})]
    folded, rows = rel.fold_repeats(primary, repeats, av.repeat_verdict)
    capture = folded["simulator_truth"]["damage_labels"][0]["observability"]["grazing_relief/closeup"]["footprints"]
    assert capture["opening"]["status"] == "marginal" and capture["opening"]["label"] == "damaged_marginal"
    assert capture["rim"]["status"] == "occluded" and capture["rim"]["repeats"] == 3
    assert rel.best_status(folded["simulator_truth"]["damage_labels"][0])["inspector"]["opening"]["best_label"] == "damaged_marginal"
    assert {r["footprint"]: r["status"] for r in rows} == {"opening": "marginal", "rim": "occluded"}
    assert primary["simulator_truth"]["damage_labels"][0]["observability"]["grazing_relief/closeup"]["footprints"]["opening"]["status"] == "visible"


def test_folding_refuses_a_repeat_that_lacks_a_measured_footprint() -> None:
    with pytest.raises(ValueError, match="missing from a repeat"):
        rel.fold_repeats(truth({"opening": result("visible", 45)}), [truth({}), truth({"opening": result("visible", 44)})], av.repeat_verdict)


def test_occlusion_control_is_moved_only_as_far_as_needed_to_be_resolvable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("G1_12S_CLOSEUP_RANGE_M", "1.2")
    monkeypatch.setenv("G1_12S_CONTROL_FOOTPRINT_PX", "0.5")
    monkeypatch.setenv("G1_12S_RESOLVABLE_PIXELS", "2")
    record = {"family": "mli_missing", "centroid_world_m": [0.0, 0.0, 0.0], "meters_per_unit": 1.0,
              "capture_reference_fx": 1050.0, "characteristic_size_m": 0.01, "lighting_preset": "test"}
    references = {"mli_missing": {"position": [0.0, 0.0, 10.0], "look_at": [0.0, 0.0, 0.0]}}
    occluder = {"source_view": "test_view", "position": [0.0, 0.0, 10.0], "blocker_prim": "/World/Blocker",
                "blocker_distance": 9.0, "site_distance": 10.0}

    views, pairs, missing = av.matched_views_v2({"mli_missing": record}, references, "variant", {"mli_missing": [occluder]})

    control = next(view for view in views if view["name"] == "mli_missing_occlusion_control_damaged")
    assert control["position"] == pytest.approx([0.0, 0.0, 5.0])
    plan = next(pair["occlusion_plan"] for pair in pairs if pair["purpose"] == "occlusion_control")
    assert plan["estimated_footprint_px"] == pytest.approx(2.1)
    assert occluder["blocker_distance"] - plan["advance"] >= 1.2
    assert missing == {}


def test_occlusion_control_is_reported_missing_when_blocker_prevents_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("G1_12S_CLOSEUP_RANGE_M", "1.2")
    monkeypatch.setenv("G1_12S_CONTROL_FOOTPRINT_PX", "0.5")
    monkeypatch.setenv("G1_12S_RESOLVABLE_PIXELS", "2")
    record = {"family": "mli_missing", "centroid_world_m": [0.0, 0.0, 0.0], "meters_per_unit": 1.0,
              "capture_reference_fx": 1050.0, "characteristic_size_m": 0.01, "lighting_preset": "test"}
    references = {"mli_missing": {"position": [0.0, 0.0, 10.0], "look_at": [0.0, 0.0, 0.0]}}
    occluder = {"source_view": "test_view", "position": [0.0, 0.0, 10.0], "blocker_prim": "/World/Blocker",
                "blocker_distance": 2.0, "site_distance": 10.0}

    views, pairs, missing = av.matched_views_v2({"mli_missing": record}, references, "variant", {"mli_missing": [occluder]})

    assert not any(view["name"] == "mli_missing_occlusion_control_damaged" for view in views)
    assert not any(pair["purpose"] == "occlusion_control" for pair in pairs)
    assert "resolvable footprint" in missing["mli_missing"]


def test_sunshield_occlusion_plan_survives_footprint_rounding() -> None:
    record = {
        "family": "sunshield_tear",
        "centroid_world_m": [0.0, 0.0, 0.0],
        "meters_per_unit": 1.0,
        "capture_reference_fx": 1649.2484609457738,
        "characteristic_size_m": 0.004107758959216033,
    }
    candidate = {"position": [0.0, 0.0, 8.8847], "blocker_distance": 8.0587, "site_distance": 8.8847}
    plan = av.plan_occlusion_control(record, candidate, 1.2, 2.0)

    assert plan is not None
    assert plan["estimated_footprint_px"] >= 2.0


def test_occlusion_margin_is_a_knob(monkeypatch) -> None:
    record = {"family": "sunshield_tear", "centroid_world_m": [0.0, 0.0, 0.0], "meters_per_unit": 1.0,
              "capture_reference_fx": 1649.2484609457738, "characteristic_size_m": 0.004107758959216033}
    candidate = {"position": [0.0, 0.0, 8.8847], "blocker_distance": 8.0587, "site_distance": 8.8847}
    monkeypatch.setenv("G1_12S_RESOLVABLE_MARGIN", "1.2")
    plan = av.plan_occlusion_control(record, candidate, 1.2, 2.0)
    assert plan is not None and plan["estimated_footprint_px"] >= 2.4
    monkeypatch.setenv("G1_12S_RESOLVABLE_MARGIN", "0.9")
    with pytest.raises(ValueError, match="G1_12S_RESOLVABLE_MARGIN"):
        av.plan_occlusion_control(record, candidate, 1.2, 2.0)
