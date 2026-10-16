"""Semantic families, complete same-frame publication and portable Factory handoff."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from interface.group2.component_gt import FAMILY_IDS, GT_FIELDS, export_factory, write_component_gt
from interface.group2.group2_storage import Group2Storage, export_episode
from interface.group2.manual_capture import ManualCaptureStorage
from interface.group2.group2_adapter import serialize_inspector_state
from tests.helpers import state


def payload(folder, *, frame_id=7):
    labels = ["BACKGROUND", "primary_mirror_segment", "unclassified_structure", "sunshield_membrane",
              "spacecraft_bus", "solar_array_panel", "antenna_dish", "star_tracker", "thermal_blanket",
              "inspector_body", "UNLABELLED"]
    pixels = np.array([[(i, 10, 20, 255) for i in range(len(labels))]], dtype=np.uint8)
    mapping = {str(tuple(map(int, color))): {"class": label} for color, label in zip(pixels[0], labels)}
    gt = write_component_gt(folder, pixels, mapping, frame_id=frame_id, resolution=(11, 1))
    for name in ("rt", "pt"):
        Image.fromarray(pixels[:, :, :3]).save(folder / f"{name}.png")
    return gt


def record(step=0, **changes):
    return {"schema_version": "group3-live-capture-v3", "episode_id": 1, "seed": 20, "frame_id": 7,
            "control_step": step, "dt_s": .1, "sim_time_s": step * .1, "phase": "inspect",
            "captured_at": "2026-10-15T12:30:45.000000-04:00", "resolution": [11, 1],
            "true_state": serialize_inspector_state(state()), "state_source": "truth",
            "coordinate_frame": "target", "units": "m-rad-s", "quaternion_order": "xyzw",
            "freeze_check": "passed", "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
            "realtime": {"renderer": "RaytracedLighting"}, "pathtraced": {"renderer": "PathTracing"},
            "semantic_gt_verified": True, "semantic_gt_renderer": "realtime",
            "inspection_mode": "segment_total_nbv", "selected_regions": "mirror", "inspection_task_id": 2,
            "selected_sample_coverage": .25, "whole_sample_coverage": .125, **changes}


def test_gt_is_full_taxonomy_not_the_current_task_filter(tmp_path):
    gt = payload(tmp_path)
    with Image.open(gt["files"]["component_gt"]) as image:
        assert np.asarray(image).tolist() == [list(range(10)) + [255]]
    assert len(FAMILY_IDS) == 10
    table = json.loads(gt["files"]["semantic_labels"].read_text())
    assert table["colorized"] and table["frame_id"] == 7
    assert {item["class"] for item in table["classes"].values()} >= {"unclassified_structure", "star_tracker"}
    assert gt["visible_pixel_count"]["mirror"] == 1 and gt["ignore_pixel_count"] == 1


@pytest.mark.parametrize("error", ["dimensions", "unknown", "missing_color"])
def test_incomplete_or_unknown_gt_fails_before_publication(tmp_path, error):
    pixels = np.array([[[1, 2, 3, 255]]], dtype=np.uint8)
    mapping = {"(1, 2, 3, 255)": {"class": "primary_mirror_segment"}}
    if error == "unknown":
        mapping["(1, 2, 3, 255)"]["class"] = "unreviewed_module"
    if error == "missing_color":
        mapping = {}
    with pytest.raises(ValueError):
        write_component_gt(tmp_path, pixels, mapping, frame_id=0,
                           resolution=(2, 1) if error == "dimensions" else (1, 1))
    assert not list(tmp_path.iterdir())


def test_archives_export_all_six_files_and_keep_episode_splits(tmp_path):
    storage = Group2Storage(tmp_path / "capture", save_mode=1)
    storage.begin_episode(episode=1, seed=20, run_id="run_a")
    archive = storage.archive
    for step in (0, 1):
        pending = storage.prepare_frame()
        gt = payload(pending)
        storage.commit_pair(record(step), realtime_rgb=pending / "rt.png", pathtraced_rgb=pending / "pt.png",
                            **gt["files"])
    storage.close()
    export_episode(archive)
    with (archive / "flight_data.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["selected_regions"] == "mirror" and rows[1]["inspection_task_id"] == "2"
    assert all((archive / row[field]).is_file() for row in rows for field in GT_FIELDS)
    manifest_path = export_factory([archive], tmp_path / "factory")
    manifest = json.loads(manifest_path.read_text())
    splits = json.loads((manifest_path.parent / "splits.json").read_text())
    assert len(splits) == 2 and len(set(splits.values())) == 1
    for frame in manifest["frames"]:
        assert frame["split_group"] == "seed:20"
        assert len(frame["files"]) == 6 and len(frame["sha256"]) == 7
        for name in frame["files"].values():
            assert (manifest_path.parent / name).is_file()
    with pytest.raises(FileExistsError):
        export_factory([archive], tmp_path / "factory")
    (archive / rows[0]["component_gt"]).unlink()
    with pytest.raises(ValueError, match="Incomplete GT"):
        export_factory([archive], tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()


def test_manual_gt_uses_same_capture_without_copying_a_file_onto_itself(tmp_path):
    storage = ManualCaptureStorage(tmp_path / "manual")
    pending = storage.prepare_frame()
    gt = payload(pending)
    saved = storage.commit_pair(record(), realtime_rgb=pending / "rt.png", pathtraced_rgb=pending / "pt.png",
                                **gt["files"])
    assert all(Path(saved[field]).is_file() for field in GT_FIELDS)
    assert saved["inspection_task_id"] == 2 and saved["selected_sample_coverage"] == .25
    storage.close()


def test_missing_one_gt_file_never_publishes_latest(tmp_path):
    storage = Group2Storage(tmp_path / "capture", save_mode=1)
    storage.begin_episode(episode=1, seed=20, run_id="run_a")
    pending = storage.prepare_frame()
    gt = payload(pending)
    del gt["files"]["component_labels"]
    with pytest.raises(ValueError, match="both masks"):
        storage.commit_pair(record(), realtime_rgb=pending / "rt.png", pathtraced_rgb=pending / "pt.png",
                            **gt["files"])
    assert json.loads((storage.root / "latest.json").read_text()) is None
    storage.close()
