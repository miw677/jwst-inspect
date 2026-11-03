"""Exercise saved-image identity, actual camera labels and strict portable delivery tables."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from interface.group2 import capture_delivery as delivery


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def saved_capture(root, *, frame=4, run="capture-session-1", gt=False):
    """Use a translated target, rotated body, rotated camera mount and nonzero lever-arm velocity."""
    folder = root / f"saved_{run}_{frame}"
    folder.mkdir(parents=True)
    body_rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    camera_rotation = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    body_world = np.eye(4)
    body_world[:3, :3] = body_rotation.T
    body_world[3, :3] = [110., 220., 330.]
    camera_in_body = np.eye(4)
    camera_in_body[:3, :3] = camera_rotation.T
    camera_in_body[3, :3] = [1., 0., 0.]
    record = {
        "schema_version": "group3-live-capture-v2", "source_flight_id": "flight-original-7",
        "capture_run_id": run, "frame_id": frame, "episode_id": 2, "control_step": 50,
        "sim_time_s": 5., "seed": 42, "freeze_check": "passed", "state_source": "truth",
        "coordinate_frame": "target", "quaternion_order": "xyzw", "units": "m-rad-s",
        "scene": {"mission_origin_m": [100., 200., 300.], "scene_id": "pinned-jwst-scene"},
        "true_state": {"position_m": [10., 20., 30.], "quaternion_xyzw": [0., 0., 2 ** -.5, 2 ** -.5],
                       "linear_velocity_mps": [3., 4., 5.], "angular_velocity_radps": [1., 2., 3.]},
        "camera_world_transform_gt": (camera_in_body @ body_world).tolist(),
        "camera_in_body_transform": camera_in_body.tolist(),
        "camera_prim": "/World/Inspector/Camera", "resolution": [640, 480],
        "intrinsics_pixels": [[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]],
        "camera_calibration": {"projection": "perspective", "focal_length": 35.0},
        "realtime": {"renderer": "RayTracedLighting"}, "pathtraced": {"renderer": "PathTracing"},
        "factory_sha256": "recorded-factory-hash",
    }
    for key, name in (("realtime_rgb", "rgb_rt.png"), ("pathtraced_rgb", "rgb_pt.png")):
        path = folder / name
        path.write_bytes(b"saved image")
        record[key] = str(path)
    if gt:
        for key, name in zip(delivery.GT_COLUMNS,
                             ("semantic.png", "classes.json", "components.png", "components.json"), strict=True):
            path = folder / name
            path.write_bytes(b"saved verified GT")
            record[key] = str(path)
        record.update(semantic_gt_verified=True, semantic_gt_renderer="realtime", taxonomy_version="recorded-taxonomy")
    (folder / "frame.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def test_option_a_delivers_actual_camera_origin_target_to_camera_rotation_and_camera_velocity(tmp_path):
    record = saved_capture(tmp_path)
    metadata = Path(record["realtime_rgb"]).parent / "frame.json"
    metadata_before = metadata.read_bytes()
    result = delivery.append_delivery_tables(tmp_path, record, option="optionA")
    frames, labels = read_rows(tmp_path / "frames.csv"), read_rows(tmp_path / "labels.csv")
    assert len(frames) == 2 and len(labels) == 1
    assert list(frames[0]) == list(delivery.FRAME_COLUMNS)
    assert list(labels[0]) == list(delivery.LABEL_COLUMNS)
    assert len(labels[0]) == 14  # Join key plus exactly thirteen camera labels.
    assert {row["renderer"] for row in frames} == {"realtime", "pathtraced"}
    assert len({row["image_id"] for row in frames}) == 2
    assert {row["capture_id"] for row in frames} == {labels[0]["capture_id"]} == {result["capture_id"]}
    values = np.array([float(labels[0][key]) for key in delivery.LABEL_COLUMNS[1:]])
    np.testing.assert_allclose(values[:3], [10., 21., 30.], atol=1e-12)
    np.testing.assert_allclose(values[3:7], [-.5, -.5, -.5, .5], atol=1e-12)
    np.testing.assert_allclose(values[7:10], [0., 4., 6.], atol=1e-12)
    np.testing.assert_allclose(values[10:], [1., 2., 3.], atol=1e-12)
    for row in frames:
        assert not Path(row["image_path"]).is_absolute()
        assert (tmp_path / row["image_path"]).is_file()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    provenance = manifest["captures"][result["capture_id"]]
    calibration = json.loads((tmp_path / "calibration.json").read_text())
    assert calibration["calibrations"][provenance["calibration_id"]]["intrinsics_pixels"] == record["intrinsics_pixels"]
    assert provenance["metadata_path"] == metadata.relative_to(tmp_path).as_posix()
    assert provenance["scene"] == record["scene"]
    assert provenance["source_flight_id"] == "flight-original-7"
    assert "target-to-camera" in manifest["pose_contract"]["quaternion"]
    assert metadata.read_bytes() == metadata_before
    assert "capture_id" not in record
    assert not (tmp_path / "pairs.csv").exists()


def test_manifest_names_the_scene_contract_by_digest_only(tmp_path):
    """The source contract stays in frame.json; the manifest links it through metadata_path and a digest."""
    record = saved_capture(tmp_path)
    contract = {"surface_survey": {"triangle_spans": [[i, i + 1] for i in range(2000)], "mesh_paths": {"a": "/World/A"}},
                "inspector": {"mass_kg": 162.0}}
    record["scene"]["source_contract"] = contract
    metadata = Path(record["realtime_rgb"]).parent / "frame.json"
    metadata.write_text(json.dumps(record), encoding="utf-8")
    before = metadata.read_bytes()
    result = delivery.append_delivery_tables(tmp_path, record, option="A")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    scene = manifest["captures"][result["capture_id"]]["scene"]
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert scene["source_contract"] == {"sha256": digest, "recorded_in": "metadata_path"}
    assert scene["mission_origin_m"] == record["scene"]["mission_origin_m"]
    assert scene["scene_id"] == "pinned-jwst-scene"
    assert (tmp_path / "manifest.json").stat().st_size < 8000 < len(json.dumps(contract))
    assert metadata.read_bytes() == before
    assert json.loads(metadata.read_text(encoding="utf-8"))["scene"]["source_contract"] == contract
    # Replaying the same capture is idempotent; a different contract behind the same capture id is a conflict.
    delivery.append_delivery_tables(tmp_path, record, option="A")
    changed = deepcopy(record)
    changed["scene"]["source_contract"]["inspector"]["mass_kg"] = 150.0
    with pytest.raises(ValueError, match="Conflicting capture provenance"):
        delivery.append_delivery_tables(tmp_path, changed, option="A")


def test_capture_ids_include_session_frame_episode_and_step_without_mutating_metadata(tmp_path):
    record = saved_capture(tmp_path)
    original = deepcopy(record)
    baseline = delivery.ensure_capture_identity(record)
    assert baseline == delivery.ensure_capture_identity(record)
    assert baseline["seed"] == 42 and baseline["freeze_check"] == "passed"
    for key, value in (("capture_run_id", "session-2"), ("frame_id", 9), ("episode_id", 3), ("control_step", 51)):
        changed = {**record, key: value}
        assert delivery.ensure_capture_identity(changed)["capture_id"] != baseline["capture_id"]
    baseline["true_state"]["position_m"][0] = -99
    assert record == original
    manual = delivery.ensure_capture_identity({**record, "capture_id": "20261015_100000_42", "capture_kind": "manual"})
    assert manual["capture_id"] == "20261015_100000_42"
    with pytest.raises(ValueError, match="capture_run_id"):
        delivery.ensure_capture_identity({key: value for key, value in record.items() if key != "capture_run_id"})


@pytest.mark.parametrize("option", ["A", "option_a", "optionA", "B", "option_b", "optionB"])
def test_idempotent_replay_does_not_duplicate_rows(tmp_path, option):
    record = saved_capture(tmp_path, gt=True)
    delivery.append_delivery_tables(tmp_path, record, option=option)
    before = {path.name: path.read_bytes() for path in tmp_path.glob("*.csv")}
    delivery.append_delivery_tables(tmp_path, deepcopy(record), option=option)
    assert before == {path.name: path.read_bytes() for path in tmp_path.glob("*.csv")}
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["captures"]) == 1


def test_option_b_has_one_pair_four_real_gt_paths_and_no_pose_csv(tmp_path):
    record = saved_capture(tmp_path, gt=True)
    delivery.append_delivery_tables(tmp_path, record, option="B")
    rows = read_rows(tmp_path / "pairs.csv")
    assert len(rows) == 1 and list(rows[0]) == list(delivery.PAIR_COLUMNS)
    assert rows[0]["gt_status"] == "verified"
    for key in ("realtime_rgb", "pathtraced_rgb", *delivery.GT_COLUMNS):
        assert rows[0][key] and not Path(rows[0][key]).is_absolute()
        assert (tmp_path / rows[0][key]).read_bytes() == Path(record[key]).read_bytes()
    assert not (tmp_path / "labels.csv").exists()
    assert not (tmp_path / "frames.csv").exists()
    assert "true_state" not in rows[0] and "seed" not in rows[0]


def test_option_b_without_gt_never_invents_mask_paths(tmp_path):
    record = saved_capture(tmp_path)
    delivery.append_delivery_tables(tmp_path, record, option="optionB")
    row = read_rows(tmp_path / "pairs.csv")[0]
    assert row["gt_status"] == "not_available"
    assert all(row[key] == "" for key in delivery.GT_COLUMNS)


def test_option_b_can_deliver_historical_segmentation_without_pose_truth_or_calibration(tmp_path):
    record = saved_capture(tmp_path, gt=True)
    for key in ("scene", "true_state", "camera_world_transform_gt", "camera_in_body_transform",
                "resolution", "intrinsics_pixels", "camera_calibration"):
        record.pop(key)
    delivery.append_delivery_tables(tmp_path, record, option="B")
    calibration = json.loads((tmp_path / "calibration.json").read_text())
    entry = next(iter(calibration["calibrations"].values()))
    assert entry["status"] == "not_available"
    assert entry["intrinsics_pixels"] is None and entry["camera_in_body_transform"] is None
    assert read_rows(tmp_path / "pairs.csv")[0]["gt_status"] == "verified"


@pytest.mark.parametrize("supplied_kind", ["auto", "automatic"])
def test_legacy_automatic_kind_is_normalized_without_changing_capture_id(tmp_path, supplied_kind):
    record = saved_capture(tmp_path)
    record["capture_kind"] = "automatic"
    expected = delivery.ensure_capture_identity(record)["capture_id"]
    delivery.append_delivery_tables(tmp_path, record, option="A", capture_kind=supplied_kind)
    rows = read_rows(tmp_path / "frames.csv")
    assert {row["capture_kind"] for row in rows} == {"auto"}
    assert {row["capture_id"] for row in rows} == {expected}


@pytest.mark.parametrize("change", ["partial", "unverified", "verified_without_files", "missing_file"])
def test_option_b_rejects_incomplete_or_false_gt_evidence_before_writing(tmp_path, change):
    record = saved_capture(tmp_path, gt=change != "verified_without_files")
    if change == "partial":
        record.pop("component_labels")
    elif change == "unverified":
        record["semantic_gt_verified"] = False
    elif change == "verified_without_files":
        record["semantic_gt_verified"] = True
    else:
        Path(record["component_gt"]).unlink()
    with pytest.raises(ValueError):
        delivery.append_delivery_tables(tmp_path, record, option="B")
    assert not list(tmp_path.glob("*.csv")) and not (tmp_path / "manifest.json").exists()


def test_manual_capture_keeps_original_id_and_unknown_flight_is_not_invented(tmp_path):
    record = saved_capture(tmp_path)
    record.update(capture_id="20261015_100000_42", capture_kind="manual")
    record.pop("source_flight_id")
    metadata = Path(record["realtime_rgb"]).parent / "frame.json"
    record["metadata_path"] = metadata.relative_to(tmp_path).as_posix()
    delivery.append_delivery_tables(tmp_path, record, option="A", capture_kind="manual")
    assert read_rows(tmp_path / "labels.csv")[0]["capture_id"] == "20261015_100000_42"
    assert read_rows(tmp_path / "frames.csv")[0]["source_flight_id"] == ""
    provenance = json.loads((tmp_path / "manifest.json").read_text())["captures"][record["capture_id"]]
    assert provenance["source_flight_id"] is None
    assert provenance["source_flight_identity_status"] == "unknown"


def test_changed_intrinsics_preserve_calibrations_per_capture(tmp_path):
    first, second = saved_capture(tmp_path, frame=1), saved_capture(tmp_path, frame=2)
    second["intrinsics_pixels"][0][0] = 600.
    for record in (first, second):
        delivery.append_delivery_tables(tmp_path, record, option="A")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    calibration = json.loads((tmp_path / "calibration.json").read_text())
    assert len(calibration["calibrations"]) == 2
    assert len({item["calibration_id"] for item in manifest["captures"].values()}) == 2
    assert len(read_rows(tmp_path / "frames.csv")) == 4


@pytest.mark.parametrize("change", ["not_unit", "nonfinite_velocity", "scaled", "reflected", "column_matrix",
                                    "wrong_origin", "wrong_camera_position", "bad_intrinsics", "wrong_axes"])
def test_invalid_pose_or_calibration_is_rejected_before_output(tmp_path, change):
    record = saved_capture(tmp_path)
    if change == "not_unit":
        record["true_state"]["quaternion_xyzw"] = [0., 0., 0., 2.]
    elif change == "nonfinite_velocity":
        record["true_state"]["linear_velocity_mps"][0] = float("nan")
    elif change == "scaled":
        record["camera_world_transform_gt"][0][0] = 2.
    elif change == "reflected":
        record["camera_in_body_transform"][0][0] = -1.
    elif change == "column_matrix":
        record["camera_world_transform_gt"] = np.array(record["camera_world_transform_gt"]).T.tolist()
    elif change == "wrong_origin":
        record["scene"]["mission_origin_m"][0] += 1.
    elif change == "wrong_camera_position":
        record["camera_world_transform_gt"][3][0] += 1.
    elif change == "bad_intrinsics":
        record["intrinsics_pixels"][0][0] = 0.
    else:
        record["coordinate_frame"] = "body"
    with pytest.raises(ValueError):
        delivery.append_delivery_tables(tmp_path, record, option="A")
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_half_turn_camera_rotations_produce_finite_normalized_labels(tmp_path, axis):
    record = saved_capture(tmp_path)
    record["true_state"]["quaternion_xyzw"] = [0., 0., 0., 1.]
    transform = np.eye(4)
    transform[:3, :3] = -np.eye(3)
    transform[axis, axis] = 1.
    record["camera_in_body_transform"] = transform.tolist()
    transform[3, :3] = [110., 220., 330.]
    record["camera_world_transform_gt"] = transform.tolist()
    delivery.append_delivery_tables(tmp_path, record, option="A")
    row = read_rows(tmp_path / "labels.csv")[0]
    quaternion = np.array([float(row[key]) for key in ("cam_qx", "cam_qy", "cam_qz", "cam_qw")])
    expected = np.zeros(4)
    expected[axis] = 1.
    np.testing.assert_allclose(quaternion, expected, atol=1e-12)


def test_finite_inputs_that_overflow_camera_velocity_are_rejected(tmp_path):
    record = saved_capture(tmp_path)
    record["true_state"]["linear_velocity_mps"] = [-1e308, 0., 0.]
    record["true_state"]["angular_velocity_radps"] = [0., 0., 1e308]
    with pytest.raises(ValueError, match="Computed camera labels must be finite"):
        delivery.append_delivery_tables(tmp_path, record, option="A")
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.parametrize("field", ["realtime_rgb", "semantic_gt", "metadata_path"])
def test_delivery_rejects_external_file_references(tmp_path, field):
    root = tmp_path / "delivery"
    record = saved_capture(root, gt=True)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    record[field] = str(outside)
    with pytest.raises(ValueError, match="escapes"):
        delivery.append_delivery_tables(root, record, option="B")
    assert not list(root.glob("*.csv"))


def test_metadata_relative_traversal_is_rejected(tmp_path):
    root = tmp_path / "delivery"
    record = saved_capture(root)
    (tmp_path / "answer.json").write_text("{}")
    record["metadata_path"] = "../answer.json"
    with pytest.raises(ValueError, match="escapes"):
        delivery.append_delivery_tables(root, record, option="A")


def test_symlink_image_escape_is_rejected(tmp_path):
    root = tmp_path / "delivery"
    record = saved_capture(root)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    link = root / "linked.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("This Windows account cannot create symbolic links")
    record["realtime_rgb"] = str(link)
    with pytest.raises(ValueError, match="escapes"):
        delivery.append_delivery_tables(root, record, option="A")


def test_conflicting_same_capture_is_rejected_without_changing_any_existing_table(tmp_path):
    record = saved_capture(tmp_path)
    delivery.append_delivery_tables(tmp_path, record, option="A")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    record["true_state"]["linear_velocity_mps"][0] += 1
    with pytest.raises(ValueError, match="Conflicting delivery row"):
        delivery.append_delivery_tables(tmp_path, record, option="A")
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}


def test_existing_csv_schema_and_option_conflicts_are_not_overwritten(tmp_path):
    record = saved_capture(tmp_path)
    delivery.append_delivery_tables(tmp_path, record, option="A")
    with pytest.raises(ValueError, match="different schema or option"):
        delivery.append_delivery_tables(tmp_path, record, option="B")
    (tmp_path / "labels.csv").write_text("bad,header\n")
    with pytest.raises(ValueError, match="Unknown delivery CSV schema"):
        delivery.append_delivery_tables(tmp_path, record, option="A")
    assert (tmp_path / "labels.csv").read_text() == "bad,header\n"


def test_failed_atomic_replace_keeps_previous_table_and_cleans_temporary_file(tmp_path, monkeypatch):
    first, second = saved_capture(tmp_path, frame=1), saved_capture(tmp_path, frame=2)
    delivery.append_delivery_tables(tmp_path, first, option="A")
    previous = (tmp_path / "frames.csv").read_bytes()
    original_replace = delivery.os.replace

    def fail_frames(source, destination):
        if Path(destination).name == "frames.csv":
            raise PermissionError("simulated sharing violation")
        return original_replace(source, destination)

    monkeypatch.setattr(delivery.os, "replace", fail_frames)
    with pytest.raises(PermissionError):
        delivery.append_delivery_tables(tmp_path, second, option="A")
    assert (tmp_path / "frames.csv").read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_replay_completes_interrupted_multi_file_publication_without_duplicates(tmp_path, monkeypatch):
    record = saved_capture(tmp_path)
    original_replace = delivery.os.replace

    def fail_labels(source, destination):
        if Path(destination).name == "labels.csv":
            raise PermissionError("simulated labels replacement interruption")
        return original_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(delivery.os, "replace", fail_labels)
        with pytest.raises(PermissionError):
            delivery.append_delivery_tables(tmp_path, record, option="A")
    assert len(read_rows(tmp_path / "frames.csv")) == 2
    assert not (tmp_path / "manifest.json").exists()
    delivery.append_delivery_tables(tmp_path, record, option="A")
    assert len(read_rows(tmp_path / "frames.csv")) == 2
    assert len(read_rows(tmp_path / "labels.csv")) == 1
    assert len(json.loads((tmp_path / "manifest.json").read_text())["captures"]) == 1


@pytest.mark.parametrize("field", ["pathtraced_rgb", "component_gt"])
def test_distinct_gt_and_renderers_cannot_alias_one_saved_file(tmp_path, field):
    record = saved_capture(tmp_path, gt=True)
    record[field] = record["realtime_rgb"]
    with pytest.raises(ValueError, match="separate"):
        delivery.append_delivery_tables(tmp_path, record, option="B")
