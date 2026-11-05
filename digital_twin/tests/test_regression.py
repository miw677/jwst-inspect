"""The golden-set regression checks agree with the host image comparison and behave as preregistered on synthetic frames with known answers."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from dtlib import imagecompare, regression

RNG = np.random.default_rng(50)


def frame(value: int = 90, noise: float = 0.0, shape: tuple[int, int] = (48, 64)) -> np.ndarray:
    base = np.full((*shape, 4), value, dtype=np.float64)
    base[..., 3] = 255
    if noise:
        base[..., :3] += RNG.normal(0.0, noise, size=(*shape, 3))
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


def test_luma_and_ssim_match_the_host_implementation() -> None:
    a, b = frame(noise=12.0), frame(noise=12.0)
    assert np.allclose(regression.luma(a), imagecompare.luma(a), atol=1e-6)
    assert regression.ssim(regression.luma(a), regression.luma(b), gaussian=gaussian_filter) == pytest.approx(imagecompare.ssim(a, b), abs=1e-5)


def test_identical_frames_have_unit_similarity_and_zero_differences() -> None:
    a = frame(noise=8.0)
    assert regression.ssim(regression.luma(a), regression.luma(a), gaussian=gaussian_filter) == pytest.approx(1.0)
    assert regression.mapd(a, a) == 0.0
    assert regression.embedding_rmse(np.arange(8.0), np.arange(8.0)) == 0.0


def test_mapd_of_a_uniform_offset_is_the_offset() -> None:
    assert regression.mapd(frame(100), frame(110)) == pytest.approx(10 / 255, abs=1e-7)


def test_thresholds_sit_at_the_detection_ratio_over_the_worst_view() -> None:
    rows = [{"view": "a", "ssim": 0.999, "mapd": 0.002, "tile_mad": 0.004, "embedding_rmse": 0.01}, {"view": "b", "ssim": 0.995, "mapd": 0.001, "tile_mad": 0.003, "embedding_rmse": 0.03}]
    t = regression.thresholds_from_floor(rows, detect_ratio=3.0, basis="anchor")
    assert t["ssim_floor"] == pytest.approx(1.0 - 3.0 * 0.005)
    assert t["mapd_ceiling"] == pytest.approx(0.006)
    assert t["tile_mad_ceiling"] == pytest.approx(0.012)
    assert t["embedding_rmse_ceiling"] == pytest.approx(0.09)
    assert t["worst_views"] == {"ssim": "b", "mapd": "a", "tile_mad": "a", "embedding_rmse": "b"}
    assert regression.breaches({"ssim": 0.98, "mapd": 0.001, "tile_mad": 0.001, "embedding_rmse": 0.01}, t) == ["ssim"]
    assert regression.breaches({"ssim": 0.999, "mapd": 0.001, "tile_mad": 0.02, "embedding_rmse": 0.01}, t) == ["tile_mad"]
    assert regression.breaches(rows[0], t) == []


def test_a_zero_floor_refuses_to_set_thresholds() -> None:
    with pytest.raises(ValueError, match="zero floor"):
        regression.thresholds_from_floor([{"view": "a", "ssim": 1.0, "mapd": 0.0, "tile_mad": 0.0, "embedding_rmse": 0.0}], detect_ratio=3.0, basis="repeat")


def test_missing_buffers_names_the_sidecar_first() -> None:
    assert regression.missing_buffers({"rgb"}, {"rgb", "normals"}, sidecar=False) == ["sidecar", "normals"]
    assert regression.missing_buffers({"rgb", "normals"}, {"rgb", "normals"}) == []


def test_a_relabelled_class_is_drift_and_an_unchanged_one_is_not() -> None:
    seg = np.zeros((10, 10), dtype=np.uint32)
    seg[:5] = 1
    seg[5:, :5] = 2
    labels = {"0": {"class": "BACKGROUND"}, "1": {"class": "primary_mirror_segment"}, "2": {"class": "secondary_mirror"}}
    golden = regression.class_shares(seg, labels)
    swapped = regression.class_shares(seg, {**labels, "2": {"class": "primary_mirror_segment"}})
    assert regression.share_drift(golden, golden, golden, detect_ratio=3.0) == []
    drift = regression.share_drift(swapped, golden, golden, detect_ratio=3.0)
    assert {d["class"] for d in drift} == {"primary_mirror_segment", "secondary_mirror"}


def test_a_boundary_swap_inside_the_recorded_label_noise_is_not_drift() -> None:
    golden = {"instrument_module": 0.25, "solar_array_sunshield": 0.75}
    other_job = {"instrument_module": 0.25 + 4e-6, "solar_array_sunshield": 0.75 - 4e-6}
    noise = regression.share_noise(golden, [golden, other_job])
    assert all(abs(noise[k] - 4e-6) < 1e-12 for k in golden)
    assert regression.share_drift(other_job, golden, golden, detect_ratio=3.0) != []
    assert regression.share_drift(other_job, golden, golden, detect_ratio=3.0, noise_move=noise) == []
    moved = {"instrument_module": 0.25 + 1e-4, "solar_array_sunshield": 0.75 - 1e-4}
    assert {d["class"] for d in regression.share_drift(moved, golden, golden, detect_ratio=3.0, noise_move=noise)} == set(golden)


def test_a_change_inside_the_region_is_enriched_and_noise_is_not_counted() -> None:
    shape = (60, 80)
    region = np.zeros(shape, dtype=bool)
    region[10:30, 10:30] = True
    noise = RNG.normal(0.0, 0.002, size=shape)
    delta = RNG.normal(0.0, 0.002, size=shape)
    delta[region] += 0.2
    out = regression.change_region(delta, noise, region, detect_ratio=3.0, quantum=1 / 255, gaussian=gaussian_filter, sigma=2.0)
    assert out["inside_share"] > 0.95
    assert out["enrichment"] > 3.0
    quiet = regression.change_region(RNG.normal(0.0, 0.002, size=shape), noise, region, detect_ratio=3.0, quantum=1 / 255, gaussian=gaussian_filter, sigma=2.0)
    assert quiet["changed_pixels"] == 0.0


def test_class_mask_selects_named_classes() -> None:
    seg = np.array([[0, 1], [2, 1]], dtype=np.uint32)
    labels = {"0": {"class": "BACKGROUND"}, "1": {"class": "primary_mirror_segment"}, "2": {"class": "secondary_mirror"}}
    assert regression.class_mask(seg, labels, ["primary_mirror_segment"]).tolist() == [[False, True], [False, True]]


def test_prim_mask_selects_instances_under_a_prim_path() -> None:
    inst = np.array([[0, 7], [8, 9]], dtype=np.uint32)
    labels = {"0": "BACKGROUND", "7": "/World/PrimaryMirror/Segment_00/Geom", "8": "/World/PrimaryMirror/Segment_001/Geom", "9": "/World/SecondaryMirror/Element_000/Geom"}
    assert regression.prim_mask(inst, labels, ["/World/PrimaryMirror/Segment_00"]).tolist() == [[False, True], [False, False]]


def test_view_inventory_reports_a_deleted_buffer(tmp_path) -> None:
    import json

    (tmp_path / "v.sidecar.json").write_text(json.dumps({"buffers": {"rgb": {"path": "v__rgb.npy"}, "normals": {"path": "v__normals.npy"}}}))
    np.save(tmp_path / "v__rgb.npy", np.zeros((2, 2, 4), dtype=np.uint8))
    inventory = regression.view_inventory(tmp_path, "v")
    assert inventory["sidecar"] and inventory["present"] == {"rgb"}
    assert regression.missing_buffers(inventory["present"], {"rgb", "normals"}, sidecar=inventory["sidecar"]) == ["normals"]
    assert regression.view_inventory(tmp_path, "absent")["sidecar"] is False


def test_a_local_change_the_frame_mean_dilutes_is_caught_by_the_worst_tile() -> None:
    golden = np.zeros((64, 96), dtype=np.float32)
    changed = golden.copy()
    changed[8:16, 8:16] = 0.1
    assert regression.worst_tile_mad(changed, golden, tile=8) == pytest.approx(0.1)
    assert float(np.abs(changed - golden).mean()) == pytest.approx(0.1 * 64 / (64 * 96))
    with pytest.raises(ValueError, match="larger than the frame"):
        regression.worst_tile_mad(golden, golden, tile=128)


def labelled(semantic: np.ndarray, instance: np.ndarray, classes: dict[int, str], prims: dict[int, str]) -> dict:
    """A frame's segmentation buffers with their id maps, in the shape the golden-set run loads."""
    return {"semantic": semantic, "instance": instance, "semantic_labels": {str(k): {"class": v} for k, v in classes.items()}, "instance_labels": {str(k): v for k, v in prims.items()}}


def two_prims(shape: tuple[int, int] = (8, 8), split: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Left half one prim of class id 1, right half another prim of class id 2."""
    sem = np.ones(shape, dtype=np.int64)
    sem[:, split:] = 2
    inst = np.full(shape, 10, dtype=np.int64)
    inst[:, split:] = 11
    return sem, inst


def test_a_relabel_is_told_from_a_moved_instance_even_when_ids_are_renumbered() -> None:
    sem, inst = two_prims()
    golden = labelled(sem, inst, {1: "mirror", 2: "truss"}, {10: "/World/A", 11: "/World/B"})
    # the candidate numbers its ids differently and relabels prim B from truss to mirror
    relabel = labelled(np.where(sem == 1, 7, 7), np.where(inst == 10, 30, 31), {7: "mirror"}, {30: "/World/A", 31: "/World/B"})
    got = regression.relabelled_pixels(golden, relabel)
    assert got["relabelled_pixels"] == 32 and got["transitions"] == {"truss>mirror": 32}
    # geometry: prim A grows over half of B's pixels, classes unchanged, so nothing is relabelled
    sem_m, inst_m = two_prims(split=6)
    moved = labelled(sem_m + 4, inst_m + 20, {5: "mirror", 6: "truss"}, {30: "/World/A", 31: "/World/B"})
    assert regression.relabelled_pixels(golden, moved)["relabelled_pixels"] == 0
    region = np.zeros((8, 8), dtype=bool)
    region[:, 3:7] = True
    located = regression.moved_instance_region(golden, moved, region)
    assert located["moved_pixels"] == 16 and located["moved_inside"] == 16
    assert located["enrichment"] == pytest.approx(1.0 / 0.5)


def test_a_swap_between_coincident_same_class_surfaces_is_a_tie_not_a_move() -> None:
    # two membranes of one class share the right half at identical depth; the candidate launch shows the other membrane there
    sem = np.full((8, 8), 1, dtype=np.int64)
    inst = np.full((8, 8), 10, dtype=np.int64)
    inst[:, 4:] = 11
    depth = np.full((8, 8), 12.5)
    golden = {**labelled(sem, inst, {1: "membrane"}, {10: "/World/L0", 11: "/World/L1"}), "distance": depth}
    tie = {**labelled(sem, np.where(inst == 11, 12, inst), {1: "membrane"}, {10: "/World/L0", 11: "/World/L1", 12: "/World/L2"}), "distance": depth.copy()}
    region = np.zeros((8, 8), dtype=bool)
    region[:2, :2] = True
    got = regression.moved_instance_region(golden, tie, region, tie_depth_m=0.0)
    assert got["tie_pixels"] == 32 and got["moved_pixels"] == 0
    report = regression.instance_ties(golden, tie, tie_depth_m=0.0)
    assert report["tie_pixels"] == 32 and report["tie_pairs"] == {"/World/L1|/World/L2": 32}
    # the same swap with a depth change is geometry, and without a tie depth every swap counts as moved
    moved = {**tie, "distance": np.where(inst == 11, 12.51, 12.5)}
    assert regression.moved_instance_region(golden, moved, region, tie_depth_m=0.0)["moved_pixels"] == 32
    assert regression.moved_instance_region(golden, tie, region)["moved_pixels"] == 32
    with pytest.raises(ValueError, match="distance"):
        regression.moved_instance_region({k: v for k, v in golden.items() if k != "distance"}, tie, region, tie_depth_m=0.0)


def test_untie_reads_tie_pixels_as_unchanged_and_keeps_every_other_difference() -> None:
    golden = np.zeros((4, 4, 3), dtype=np.uint8)
    candidate = golden.copy()
    candidate[0, :2] = 7
    candidate[3, 3] = 9
    ties = np.zeros((4, 4), dtype=bool)
    ties[0, :2] = True
    untied = regression.untie(candidate, golden, ties)
    assert untied[0, :2].sum() == 0 and untied[3, 3].tolist() == [9, 9, 9]
    luma = regression.untie(candidate[..., 0].astype(float), golden[..., 0].astype(float), ties)
    assert luma[0, :2].sum() == 0 and luma[3, 3] == 9
    with pytest.raises(ValueError, match="shapes differ"):
        regression.untie(candidate, golden, ties[:2])


def test_the_label_verdict_fails_any_relabel_and_accepts_only_localized_geometry() -> None:
    kw = {"detect_ratio": 3.0}
    assert regression.label_verdict(drifted=True, relabelled=12, annotated=True, enrichment=50.0, **kw) == "semantic_drift"
    assert regression.label_verdict(drifted=False, relabelled=1, annotated=False, enrichment=None, **kw) == "semantic_drift"
    assert regression.label_verdict(drifted=False, relabelled=0, annotated=False, enrichment=None, **kw) == "unchanged"
    assert regression.label_verdict(drifted=True, relabelled=0, annotated=True, enrichment=4.0, **kw) == "accepted_geometry"
    assert regression.label_verdict(drifted=True, relabelled=0, annotated=True, enrichment=2.0, **kw) == "regression"
    assert regression.label_verdict(drifted=True, relabelled=0, annotated=False, enrichment=None, **kw) == "regression"


def test_outside_classes_names_where_changed_pixels_escape_the_region() -> None:
    sem, _ = two_prims()
    changed = np.zeros((8, 8), dtype=bool)
    changed[:2, :] = True
    region = np.zeros((8, 8), dtype=bool)
    region[:, :4] = True
    rows = regression.outside_classes(changed, region, sem, {"1": {"class": "mirror"}, "2": {"class": "truss"}})
    assert rows == [{"class": "truss", "pixels": 8}]


def test_view_verdict_fails_what_the_suite_must_fail_and_accepts_only_a_localized_annotated_change() -> None:
    v = regression.view_verdict
    assert v(missing=["rgb"], breached=[], label="unchanged", annotated=False, localized=None) == "missing_buffer"
    assert v(missing=[], breached=[], label="semantic_drift", annotated=True, localized=True) == "semantic_drift"
    assert v(missing=[], breached=["tile_mad"], label="unchanged", annotated=False, localized=None) == "regression"
    assert v(missing=[], breached=["tile_mad"], label="unchanged", annotated=True, localized=False) == "regression"
    assert v(missing=[], breached=["tile_mad"], label="accepted_geometry", annotated=True, localized=True) == "accepted_change"
    assert v(missing=[], breached=[], label="unchanged", annotated=False, localized=None) == "pass"
    assert set(regression.VIEW_FAILURES) == {"missing_buffer", "semantic_drift", "regression"}


def _floor(view: str, tile: float) -> dict:
    return {"view": view, "ssim": 1.0 - 1e-5, "mapd": 1e-5, "tile_mad": tile, "embedding_rmse": 2e-4}


def test_view_scope_judges_each_view_by_its_own_floor_held_at_the_median() -> None:
    rows = [_floor("loud", 1e-3), _floor("quiet_a", 2e-4), _floor("quiet_b", 2.5e-4), _floor("hushed", 5e-5)]
    worst = regression.thresholds_from_floor(rows, detect_ratio=3.0, basis="repeat_vs_golden")
    view = regression.thresholds_from_floor(rows, detect_ratio=3.0, basis="repeat_vs_golden", scope="view")
    assert worst["schema"] == regression.THRESHOLDS_SCHEMA and "per_view" not in worst
    assert view["schema"] == regression.THRESHOLDS_SCHEMA_VIEW and view["tile_mad_ceiling"] == worst["tile_mad_ceiling"]
    median = view["median_floors"]["tile_mad"]
    assert median == pytest.approx(2.25e-4)
    assert view["per_view"]["loud"]["tile_mad_ceiling"] == pytest.approx(3e-3)
    assert view["per_view"]["hushed"]["tile_mad_ceiling"] == pytest.approx(3.0 * median)
    change = {"ssim": 1.0, "mapd": 0.0, "tile_mad": 1.5e-3, "embedding_rmse": 0.0}
    assert regression.breaches({**change, "view": "quiet_a"}, worst) == []
    assert regression.breaches({**change, "view": "quiet_a"}, view) == ["tile_mad"]
    assert regression.breaches({**change, "view": "loud"}, view) == []
    for row in rows:
        assert regression.breaches(row, view) == []


def test_view_scope_refuses_a_view_it_has_no_floor_for() -> None:
    view = regression.thresholds_from_floor([_floor("a", 1e-4), _floor("b", 2e-4)], detect_ratio=3.0, basis="repeat_vs_golden", scope="view")
    with pytest.raises(KeyError, match="no per-view threshold"):
        regression.breaches({"view": "c", "ssim": 1.0, "mapd": 0.0, "tile_mad": 0.0, "embedding_rmse": 0.0}, view)
    with pytest.raises(ValueError, match="neither"):
        regression.thresholds_from_floor([_floor("a", 1e-4)], detect_ratio=3.0, basis="repeat_vs_golden", scope="median")


def test_a_sub_tile_change_is_localized_by_its_breaching_tile() -> None:
    delta = np.zeros((64, 64))
    mask = np.zeros((64, 64), dtype=bool)
    mask[4:8, 36:40] = True
    delta[0:16, 32:48] = 0.004 * (RNG.random((16, 16)) < 0.25)
    tiles = regression.tile_localization(delta, mask, tile=16, ceiling=0.0005)
    assert tiles["hot_tiles"] == 1 and tiles["hot_tiles_inside"] == 1 and tiles["region_tile_share"] == pytest.approx(1 / 16)
    sparse = {"changed_pixels": 1, "enrichment": 0.0, "inside_share": 0.0, "region_share": float(mask.mean()), "region_pixels": float(mask.sum())}
    judged = regression.judged_localization(sparse, tiles, tile=16, detect_ratio=3.0)
    assert judged["resolution"] == "tile" and judged["judged_enrichment"] == pytest.approx(16.0) and judged["region_visible"] and judged["localized"]
    dense = {"changed_pixels": 400, "enrichment": 1.2, "inside_share": 0.005, "region_share": float(mask.mean()), "region_pixels": float(mask.sum())}
    assert regression.judged_localization(dense, tiles, tile=16, detect_ratio=3.0)["localized"] is False


def test_a_region_out_of_frame_is_never_localized() -> None:
    tiles = {"hot_tiles": 5, "hot_tiles_inside": 0, "region_tile_share": 0.0, "tile_enrichment": 0.0}
    judged = regression.judged_localization({"changed_pixels": 244, "enrichment": 0.0, "inside_share": 0.0, "region_share": 0.0, "region_pixels": 0.0}, tiles, tile=16, detect_ratio=3.0)
    assert judged["region_visible"] is False and judged["localized"] is False


# measured rows of golden_set_design run 20260928T144647Z (job 8109), reports/change_regions.csv, on the v1.3 release
# whose gold faces are the surface seen: the roughness fixture fills the close-up mirror and reaches the membrane
# through its reflection where the mirror shows four pixels
TILES_ANY = {"hot_tiles": 5186, "hot_tiles_inside": 4627, "region_tile_share": 0.575622, "tile_enrichment": 1.549993}


def test_a_change_filling_a_frame_filling_region_is_localized_by_depletion() -> None:
    closeup = {"changed_pixels": 1124811.0, "enrichment": 1.801796, "inside_share": 0.989147, "region_share": 0.548978, "region_pixels": 0.548978 * 1920 * 1080}
    judged = regression.judged_localization(closeup, TILES_ANY, tile=16, detect_ratio=3.0)
    assert 1.0 / closeup["region_share"] < 3.0
    assert judged["judged_depletion"] == pytest.approx((1 - 0.548978) / (1 - 0.989147))
    assert judged["region_visible"] and judged["localized"]
    spread = {**closeup, "inside_share": 0.60, "enrichment": 0.60 / 0.548978}
    assert regression.judged_localization(spread, TILES_ANY, tile=16, detect_ratio=3.0)["localized"] is False


def test_a_region_too_small_to_hold_a_tile_of_changed_pixels_is_out_of_frame() -> None:
    glint = {"changed_pixels": 118660.0, "enrichment": 0.0, "inside_share": 0.0, "region_share": 0.000002, "region_pixels": 4.0}
    tiles = {"hot_tiles": 120, "hot_tiles_inside": 1, "region_tile_share": 0.000985, "tile_enrichment": 8.454259}
    judged = regression.judged_localization(glint, tiles, tile=16, detect_ratio=3.0)
    assert judged["resolution"] == "pixel" and judged["region_visible"] is False and judged["localized"] is False
