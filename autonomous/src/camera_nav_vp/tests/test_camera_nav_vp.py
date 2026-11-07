"""CPU tests of camera_nav_vp: pose math against his recorded cameras, the family labels, the dataset builder and the
fresh-view scorer's metric. Run with autonomous/src/jwst_code and autonomous/src/camera_nav_vp on PYTHONPATH."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import cnav_raster as C  # noqa: E402
import score_fresh12 as S  # noqa: E402

MOUNT = np.array([-0.31199999153614044, 0.274499995470047, 0.02499999984866008])
R_BODY_CAMERA = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
CONSTANTS = {"mount": MOUNT, "r_body_camera": R_BODY_CAMERA,
             "science_k": {"width": 2464, "height": 2056, "fx": 4637.68115942029, "fy": 4637.68115942029,
                           "cx": 1232.0, "cy": 1028.0}}
# His fresh view capture_000000 (pair.json): body state and the camera it gives.
HIS_BODY_Q = [-0.35551523278820935, 0.01806669642195357, -0.047428332361910436, 0.9332915230651729]
HIS_BODY_P = [-13.4488410949707, 16.405998139088794, 5.2436418533325195]
HIS_CAMERA_P = [-13.032539244855009, 16.407807197919706, 5.240685652994142]
HIS_CAMERA_R = [[-0.7465650274718847, 0.06744597848160465, -0.6618849595983908],
                [-0.6653124527287194, -0.0756829495246478, 0.742718945089827],
                [0.0, 0.9948482955395302, 0.10137489266130675]]


def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = C.rotation(q)
        back = np.asarray(C.quaternion_wxyz(R))
        assert np.allclose(C.rotation(back), R, atol=1e-12)
        assert back[0] >= 0


def test_pose_row_reproduces_his_recorded_body_state():
    row = C.pose_row(HIS_CAMERA_P, HIS_CAMERA_R, CONSTANTS)
    body = row["body_state"]
    assert np.allclose(body["actual_position_m"], HIS_BODY_P, atol=1e-9)
    assert np.allclose(C.rotation(body["actual_quaternion_wxyz"]), C.rotation(HIS_BODY_Q), atol=1e-12)
    assert row["intrinsics"] == CONSTANTS["science_k"]


def test_atlas_row_reproduces_his_recorded_view():
    # His fresh view capture_000000 was taken at his atlas view 6: the body at the view position, the camera on the
    # mount, rotated to look from the view position at the view's aim (FRESH12-POSES.json, geometric_aim_m).
    import make_poses as P
    aim = [1.2469237832812492, -0.08451555121496576, 2.9928253549299244]
    row = P.atlas_row(6, HIS_BODY_P, aim, CONSTANTS)
    assert np.allclose(row["body_state"]["actual_position_m"], HIS_BODY_P, atol=1e-9)
    assert np.allclose(row["camera_position_m"], HIS_CAMERA_P, atol=1e-6)
    assert np.allclose(row["camera_to_world_rotation"], HIS_CAMERA_R, atol=1e-6)
    assert row["view_id"] == "atlas006" and row["atlas_view"] == 6 and row["split"] == "atlas192"


def test_look_rotation_points_the_camera_and_keeps_up():
    eye, target = np.array([10.0, -3.0, 4.0]), np.array([-2.0, 1.0, 6.0])
    R = C.look_rotation(eye, target)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1.0)
    forward = (target - eye) / np.linalg.norm(target - eye)
    assert np.allclose(-R[:, 2], forward)
    assert R[2, 1] > 0 and abs(R[2, 0]) < 1e-12           # up toward +z, no roll
    rolled = C.look_rotation(eye, target, roll_deg=30.0)
    assert np.allclose(rolled[:, 2], R[:, 2])
    assert np.isclose(np.degrees(np.arccos(rolled[:, 1] @ R[:, 1])), 30.0)
    straight_up = C.look_rotation([0, 0, 0], [0, 0, 5])   # optical axis along the up hint
    assert np.allclose(straight_up.T @ straight_up, np.eye(3), atol=1e-12)


def test_instance_families_maps_labels_and_the_inspector():
    instances = [{"prim": "/World/PrimaryMirror/Segment_000/Geom", "class": "primary_mirror_segment"},
                 {"prim": "/World/Bus/Element_000/Geom", "class": "spacecraft_bus"},
                 {"prim": "/World/Inspector/Arm/Geom", "class": "inspector_arm"},
                 {"prim": "/World/Inspector/Solar/Geom", "class": "solar_array"},
                 {"prim": "/World/Misc/Geom", "class": "UNLABELLED"},
                 {"prim": "/World/Sunshield/Layer_000/Geom", "class": "thermal_blanket"}]
    lut, used = C.instance_families(instances)
    assert lut.tolist() == [1, 4, 9, 9, 255, 8]
    assert used["solar_array"] == ["inspector"]
    with pytest.raises(ValueError, match="unmapped"):
        C.instance_families([{"prim": "/World/Thing/Geom", "class": "mystery_part"}])


def test_fresh12_metric_matches_summarize():
    from G2_benchmark.models.taxonomy import class_table
    table = {"background": 0, "mirror": 1, "structure": 2, "sunshield": 3, "bus": 4, "solar_array": 5,
             "antenna": 6, "sensor": 7, "mli": 8, "inspector": 9}
    class_table(table)
    id2name = {v: k for k, v in table.items()}
    rng = np.random.default_rng(1)
    target = rng.integers(0, 10, size=(64, 80)).astype(np.uint8)
    target[:4] = 255
    pred = np.where(rng.random(target.shape) < 0.7, target, rng.integers(0, 10, size=target.shape)).astype(np.uint8)
    pred[pred == 255] = 0
    m = S.confusion(target, pred)
    assert m.sum() == int((target != 255).sum())
    full = S.summary(m, id2name)
    assert np.isclose(S.core(m, table), full["mIoU_core"])
    assert np.isclose(S.mean_iou(m, table, S.FAMILIES), full["mIoU_8class"])


def _synthetic_render(root: Path, n_train: int, n_val: int):
    ids_table = {"background": 0, "mirror": 1, "structure": 2, "sunshield": 3, "bus": 4, "solar_array": 5,
                 "antenna": 6, "sensor": 7, "mli": 8, "inspector": 9}
    rng = np.random.default_rng(2)
    for split, n in (("train", n_train), ("val", n_val)):
        for k in range(n):
            folder = root / "frames" / f"{split}{k:05d}"
            folder.mkdir(parents=True)
            ids = rng.integers(0, 9, size=(48, 64)).astype(np.uint8)
            Image.fromarray((rng.random((48, 64, 3)) * 255).astype(np.uint8)).save(folder / "rgb_raster.png")
            Image.fromarray(ids).save(folder / "component_ids.png")
            (folder / "component_labels.json").write_text(json.dumps({"class_ids": ids_table, "ignore_id": 255}))
            az = 2 * np.pi * k / max(n, 1) + (0.3 if split == "val" else 0.0)
            (folder / "frame.json").write_text(json.dumps({
                "view_id": f"{split}{k:05d}", "split": split, "camera_position_m": [19 * np.cos(az), 19 * np.sin(az), 5],
                "camera_to_world_rotation": np.eye(3).tolist(), "draw": {"aim_m": [0.0, 0.0, 5.0]}}))
    (root / "frames" / "capture_000000_repeat0").mkdir()          # an unfinished folder is skipped


def test_build_dataset_writes_a_trainable_table(tmp_path):
    from G2_benchmark.dataset.tables import read_dataset
    _synthetic_render(tmp_path / "render", 6, 3)
    out = tmp_path / "dataset"
    subprocess.run([sys.executable, str(HERE / "build_dataset.py"), str(tmp_path / "render"), str(out),
                    "--g2-root", str(tmp_path / "g2")], check=True)
    rows, meta = read_dataset(out)
    assert len(rows) == 2 * 9
    by_view = {}
    for row in rows:
        by_view.setdefault(row["physical_view_id"], {})[row["renderer"]] = row
    for view, members in by_view.items():
        assert set(members) == {"rt", "raster"}
        assert members["rt"]["gt_path"] == members["raster"]["gt_path"]       # the carrier names the Raster labels
        assert members["rt"]["image_path"] == members["raster"]["image_path"]
    assert meta["renderers"] == ["rt", "raster"] and meta["splits"]["val"]["status"] == "final"
    assert {r["eval_set"] for r in rows if r["split"] == "val"} == {"val"}
    assert all(r["eval_set"] is None for r in rows if r["split"] == "train")
    assert set(meta["probe_views"]) <= {r["physical_view_id"] for r in rows if r["split"] == "train"}
    assert all(r["view_cluster"] for r in rows if r["split"] == "val")
    counts = sum(r[f"gt_px_{name}"] for name in meta["classes"] for r in rows[:1])
    assert counts == 48 * 64
