"""Dataset builder: split refusals, Raster run selection, duplicates, routes and segments, seen/unseen, clusters."""
import json
import math

import numpy as np
import pytest

from G2_benchmark.dataset import build
from G2_benchmark.dataset.build import (
    build_dataset, leader_clusters, load_split_spec, mark_duplicates, nearest_train, route_type, segment_labels,
    train_fingerprint, write_dataset)
from G2_benchmark.dataset.tables import read_dataset
from tests.G2_benchmark.dataset_fixtures import look_at, write_flight, write_g2_root


def _spec(tmp_path, spec):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return load_split_spec(path)


@pytest.fixture()
def g2(tmp_path):
    root = tmp_path / "G2_model_output"
    return root, write_g2_root(root)


def test_build_dataset_rows_views_and_meta(tmp_path, g2):
    root, raw = g2
    rows, meta = build_dataset(_spec(tmp_path, raw), g2_root=root, dataset_id="synthetic_v1", workers=2)
    by_id = {row["row_id"]: row for row in rows}
    assert meta["splits"]["train"]["views"] == 14 and meta["splits"]["train"]["views_dedup"] == 13
    assert meta["splits"]["val"]["views"] == 4 and meta["splits"]["optionb"]["views"] == 4
    # Our flights have rt, pt and raster rows; Option B has rt and pt only.
    assert len(rows) == 18 * 3 + 4 * 2
    first = by_id["capture_aaaa00000002:1:raster"]
    assert first["gt_rt_path"] == by_id["capture_aaaa00000002:1:rt"]["gt_path"]
    assert first["ignore_px_own"] == 0 and first["ignore_px_union"] == 4 * 80          # RT's UNLABELLED band
    assert by_id["capture_aaaa00000002:1:rt"]["ignore_px_union"] == 4 * 80
    assert first["raster_run"] == "g3_raster_v1_test" and first["raster_qc_black"] == 0.01
    assert first["image_path"].startswith("raster/capture_aaaa00000002/g3_raster_v1_test/frame_000001/")
    assert by_id["capture_aaaa00000002:1:pt"]["renderer_detail"] == "PathTracing:128spp"
    assert all(row["image_sha256"] and row["gt_sha256"] for row in rows)
    # Routes, segments, duplicates.
    assert {row["route_type"] for row in rows if row["capture_run_id"] == "capture_aaaa00000001"} == {"all_regions"}
    assert {row["route_type"] for row in rows if row["image_root"] == "optionb"} == {"total"}
    assert by_id["capture_aaaa00000002:0:rt"]["segment"] == "start->approach"
    assert by_id["capture_aaaa00000002:2:rt"]["segment"] == "approach->sensor"
    assert by_id["capture_aaaa00000003:0:rt"]["duplicate_of"] == "capture_aaaa00000002:0"
    assert by_id["capture_aaaa00000003:1:rt"]["duplicate_of"] is None
    # Pose labels: the val flight flies within 1 deg of training views, Option B 31 m out and 2 m up elsewhere.
    val = [row for row in rows if row["eval_set"] == "val" and row["renderer"] == "rt"]
    assert all(row["seen"] for row in val) and all(row["nn_train_view"] for row in val)
    assert not any(row["seen"] for row in rows if row["eval_set"] == "optionb")
    assert all(row["seen"] is None and row["view_cluster"] is None for row in rows if row["split"] == "train")
    # Val views sit 2.36 m apart (5 deg on a 27 m orbit), so each leads its own cluster.
    assert sorted({row["view_cluster"] for row in rows if row["eval_set"] == "val"}) == [
        f"val/c{k:04d}" for k in range(4)]
    assert by_id["capture_aaaa00000001:2:rt"]["cam_to_target_center_m"] == pytest.approx(
        math.dist([27 * math.cos(math.radians(10)), 27 * math.sin(math.radians(10)), 0], [-4.46, 0, 5.23]))
    assert meta["classes"]["inspector"] == 9 and meta["roots"]["g2"] == str(root)
    assert len(meta["probe_views"]) == 13 and meta["raster"]["missing"] == []

    out = tmp_path / "datasets" / "synthetic_v1"
    write_dataset(out, rows, meta)
    back, meta_back = read_dataset(out)
    assert back[0]["row_id"] == rows[0]["row_id"] and isinstance(back[0]["step"], int)
    assert back[0]["cam_pos_x"] == pytest.approx(rows[0]["cam_pos_x"]) and meta_back["train_fingerprint"]
    with pytest.raises(FileExistsError):
        write_dataset(out, rows, meta)


def test_train_fingerprint_is_stable_and_guards_later_builds(tmp_path, g2):
    root, raw = g2
    spec = _spec(tmp_path, raw)
    rows, meta = build_dataset(spec, g2_root=root, workers=2)
    assert train_fingerprint(list(reversed(rows))) == meta["train_fingerprint"]
    again, meta_again = build_dataset(spec, g2_root=root, expect_train_fingerprint=meta["train_fingerprint"],
                                      workers=2)
    assert meta_again["train_fingerprint"] == meta["train_fingerprint"]
    with pytest.raises(ValueError, match="Training rows changed"):
        build_dataset(spec, g2_root=root, expect_train_fingerprint="0" * 64, workers=2)
    with pytest.raises(ValueError, match="image hashes"):
        build_dataset(spec, g2_root=root, hash_images=False, expect_train_fingerprint="0" * 64)


def test_split_spec_refusals(tmp_path, g2):
    root, raw = g2
    with pytest.raises(ValueError, match="two splits"):
        _spec(tmp_path, {**raw, "splits": {**raw["splits"], "test": ["capture_aaaa00000001"]},
                         "status": {"val": "final", "test": "final"}})
    with pytest.raises(ValueError, match="status"):
        _spec(tmp_path, {**raw, "status": {"val": "absent", "test": "absent"}})
    with pytest.raises(ValueError, match="reason"):
        _spec(tmp_path, {**raw, "excluded": {"capture_x": ""}})
    unassigned = {**raw, "splits": {**raw["splits"], "val": []}, "status": {"val": "absent", "test": "absent"}}
    with pytest.raises(ValueError, match="neither assigned"):
        build_dataset(_spec(tmp_path, unassigned), g2_root=root)
    excluded = {**unassigned, "excluded": {"capture_bbbb00000001": "lighting test flight"}}
    rows, _ = build_dataset(_spec(tmp_path, excluded), g2_root=root, hash_images=False, workers=2)
    assert not any(row["capture_run_id"] == "capture_bbbb00000001" for row in rows)
    with pytest.raises(ValueError, match="not capture sources"):
        build_dataset(_spec(tmp_path, {**raw, "excluded": {"capture_gone": "never captured"}}), g2_root=root)
    write_flight(root, "capture_cccc00000001", "scripted_seed1001_again_L0", [0, 50], seed=1001, salt=4)
    overlap = {**raw, "splits": {**raw["splits"], "test": ["capture_cccc00000001"]},
               "status": {"val": "final", "test": "final"}}
    with pytest.raises(ValueError, match="share seeds"):
        build_dataset(_spec(tmp_path, overlap), g2_root=root, hash_images=False)


@pytest.mark.parametrize("problem, match", [("status", "not complete"), ("count", "frames"),
                                            ("scene", "another scene"), ("resolution", "resolution")])
def test_raster_run_selection_refusals(tmp_path, g2, problem, match):
    root, raw = g2
    run = root / "raster" / "capture_aaaa00000002" / "g3_raster_v1_test"
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if problem == "status":
        report["status"] = "failed"
    elif problem == "count":
        report["frames"] = {"count": 3, "ids": [0, 1, 2]}
    elif problem == "resolution":
        report["resolution"] = [1232, 1028]
    else:
        report["source"]["scene_sha256"] = "f" * 64
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        build_dataset(_spec(tmp_path, raw), g2_root=root, hash_images=False)


def test_missing_raster_run_leaves_rt_pt_rows(tmp_path):
    root = tmp_path / "G2_model_output"
    raw = write_g2_root(root, optionb=False, val=False)
    write_flight(root, "capture_dddd00000001", "scripted_seed3001_L0", [0, 50], seed=3001, salt=5, raster=False)
    raw["splits"]["train"].append("capture_dddd00000001")
    rows, meta = build_dataset(_spec(tmp_path, raw), g2_root=root, hash_images=False, workers=2)
    assert {row["renderer"] for row in rows if row["capture_run_id"] == "capture_dddd00000001"} == {"rt", "pt"}
    assert meta["raster"]["missing"] == ["capture_dddd00000001"] and "optionb" not in meta["splits"]


def test_option_b_rows_skip_unverified_pairs(tmp_path):
    from tests.G2_benchmark.dataset_fixtures import write_optionb

    root = tmp_path / "optionb"
    write_optionb(root, "20261017_0849_scripted_webrtc_5469", 51, [0, 50, 100], unverified=(1,))
    views, pairs = build.optionb_views(root)
    assert [view["frame_id"] for view in views] == [0, 2] and len(pairs) == 1
    assert {view["seed"] for view in views} == {51} and views[0]["capture_id"] == "capture_51_0000"
    assert views[0]["lighting"] == "optionb_updated" and views[0]["files"]["rt"].endswith("step_00000000/rgb_rt.png")


def _view(view_id, position, axis_target=(0.0, 0.0, 0.0), flight="f", step=0, eval_set="val"):
    matrix = np.asarray(look_at(position, axis_target))
    axis = -matrix[2, :3]
    return {"physical_view_id": view_id, "pos": matrix[3, :3], "axis": axis / np.linalg.norm(axis),
            "cam_matrix": matrix, "lighting": "L0", "duplicate_of": None, "flight_id": flight, "step": step,
            "frame_id": step, "eval_set": eval_set}


def test_seen_boundary_is_exactly_two_metres_and_ten_degrees():
    train = [_view("t", (27.0, 0.0, 0.0), (0.0, 0.0, 0.0))]
    shifted = _view("d", (27.0, 2.0, 0.0), (0.0, 2.0, 0.0))                  # parallel, 2 m to the side
    near = _view("n", (27.0, 1.999, 0.0), (0.0, 1.999, 0.0))
    tilt = 27.0 * math.tan(math.radians(10.0))
    turned = _view("a", (27.0, 0.0, 0.0), (0.0, tilt, 0.0))                   # same place, 10 deg off axis
    turned_less = _view("b", (27.0, 0.0, 0.0), (0.0, 27.0 * math.tan(math.radians(9.99)), 0.0))
    views = [shifted, near, turned, turned_less]
    nearest_train(views, train)
    assert [view["seen"] for view in views] == [False, True, False, True]
    assert shifted["nn_train_pos_m"] == 2.0 and turned["nn_train_ang_deg"] == 10.0
    assert all(view["nn_train_view"] == "t" for view in views)


def test_leader_clusters_bound_the_diameter():
    # 1.5 m steps: each view is within 2 m of its neighbour, so chaining would merge them all.
    views = [_view(f"v{k}", (27.0, 1.5 * k, 0.0), (0.0, 1.5 * k, 0.0), step=k) for k in range(5)]
    leader_clusters(views)
    assert [view["view_cluster"] for view in views] == ["val/c0000", "val/c0000", "val/c0001", "val/c0001",
                                                        "val/c0002"]


def test_duplicates_follow_camera_matrices_at_1e4():
    a = _view("a", (27.0, 0.0, 0.0))
    b = _view("b", (27.0, 0.0, 0.00002))
    c = _view("c", (27.0, 0.0, 0.001))
    d = {**_view("d", (27.0, 0.0, 0.0)), "lighting": "optionb_updated"}
    mark_duplicates([a, b, c, d])
    assert [view["duplicate_of"] for view in (a, b, c, d)] == [None, "a", None, None]


def test_route_type_and_segments():
    def frame(step, phase, active="", mode="segment_total_nbv", selected="sensor"):
        return {"control_step": step, "phase": phase, "active_region": active, "inspection_mode": mode,
                "selected_regions": selected}

    region = [frame(100, "inspect", "sensor"), frame(0, "approach"),
              frame(150, "inspect", "antenna", selected="antenna"), frame(50, "approach")]
    assert route_type(region) == "region"
    assert segment_labels(region) == ["approach->sensor", "start->approach", "sensor->antenna", "start->approach"]
    total = [frame(0, "approach", mode="total_nbv", selected=""), frame(50, "inspect", mode="total_nbv", selected="")]
    assert route_type(total) == "total" and segment_labels(total) == ["start->approach", "approach->total"]
    every = [frame(0, "approach", selected="mirror|structure|sunshield|bus|solar_array|antenna|sensor|mli")]
    assert route_type(every) == "all_regions"
