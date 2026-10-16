"""One rendered pair feeds both portable option layouts, with independent legacy reading."""
from pathlib import Path
from copy import deepcopy
import csv
import json

import numpy as np
from PIL import Image
import pytest

from interface.group2.component_gt import write_component_gt
from interface.group2.group2_storage import Group2Storage, run_archives
from interface.group2.manual_capture import ManualCaptureStorage
from interface.group2 import group2_storage, manual_capture


def capture_record(frame=0, step=0, episode=1):
    """Use a translated target and nonzero camera lever arm so body/camera labels differ."""
    camera = np.eye(4)
    camera[3, :3] = [136, 200, 300]
    extrinsics = np.eye(4)
    extrinsics[3, :3] = [1, 0, 0]
    return {
        "schema_version": "group3-live-capture-v3", "source_flight_id": "flight_a",
        "capture_run_id": "capture_a", "run_id": "capture_a", "frame_id": frame,
        "episode_id": episode, "seed": 42, "control_step": step, "sim_time_s": step * .1, "dt_s": .1,
        "captured_at": "2026-10-15T13:00:00.000000-04:00", "phase": "inspect", "state_source": "truth",
        "coordinate_frame": "target", "units": "m-rad-s", "quaternion_order": "xyzw",
        "freeze_check": "passed", "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
        "scene": {"mission_origin_m": [100, 200, 300], "scene_source": "group1", "group1_scene_mode": "jwst"},
        "camera_world_transform_gt": camera.tolist(), "camera_in_body_transform": extrinsics.tolist(),
        "body_world_pose_xyzw_gt": [135, 200, 300, 0, 0, 0, 1],
        "true_state": {"position_m": [35, 0, 0], "quaternion_xyzw": [0, 0, 0, 1],
                       "linear_velocity_mps": [0, 1, 0], "angular_velocity_radps": [0, 0, .1]},
        "intrinsics_pixels": [[20, 0, 2], [0, 20, 1.5], [0, 0, 1]], "resolution": [4, 3],
        "camera_calibration": {"projection": "perspective", "usd_camera_convention": "-Z forward, +Y up"},
        "realtime": {"renderer": "RaytracedLighting"}, "pathtraced": {"renderer": "PathTracing"},
        "semantic_gt_verified": True,
    }


def prepare_capture(storage, *, include_gt=True, **identity):
    """Prepare real small RGB/GT files while allowing a failed publication to retry these exact inputs."""
    pending = storage.prepare_frame()
    record = capture_record(**identity)
    for name, color in (("rt", (40, 80, 120)), ("pt", (42, 83, 121))):
        Image.new("RGB", (4, 3), color).save(pending / f"{name}.png")
    files = {"realtime_rgb": pending / "rt.png", "pathtraced_rgb": pending / "pt.png"}
    if include_gt:
        pixels = np.zeros((3, 4, 4), dtype=np.uint8)
        pixels[..., 3] = 255
        gt = write_component_gt(pending, pixels, {"(0, 0, 0, 255)": {"class": "BACKGROUND"}},
                                frame_id=record["frame_id"], resolution=(4, 3))
        record.update({key: value for key, value in gt.items() if key != "files"})
        files.update(gt["files"])
    else:
        record["semantic_gt_verified"] = False
    return record, files


def publish(storage, **identity):
    """Produce one genuine small RT/PT/GT file set without an Isaac or Factory dependency."""
    record, files = prepare_capture(storage, **identity)
    return storage.commit_pair(record, **files)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_automatic_pair_has_equal_identity_and_files_in_both_options(tmp_path):
    root = tmp_path / "group2/optionA/auto_capture/flight_a"
    storage = Group2Storage(root, cadence_steps=10, retention_root=root.parent, keep_episodes=1,
                            delivery_option="both")
    try:
        storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        publish(storage)
        publish(storage, frame=1, step=10)
        archive_a, archive_b = storage.archive, storage.paired_storage.archive
        assert not (archive_a / "flight_data.csv").exists()
        assert not (archive_b / "flight_data.csv").exists()
        frames, pairs = rows(archive_a / "frames.csv"), rows(archive_b / "pairs.csv")
        assert len(frames) == 4 and len(pairs) == 2
        assert {row["capture_id"] for row in frames} == {row["capture_id"] for row in pairs}
        for a, b in zip(sorted(archive_a.glob("step_*/frame.json")), sorted(archive_b.glob("step_*/frame.json"))):
            ar, br = json.loads(a.read_text()), json.loads(b.read_text())
            assert ar["capture_id"] == br["capture_id"]
            for key in ("realtime_rgb", "pathtraced_rgb"):
                assert Path(ar[key]).read_bytes() == Path(br[key]).read_bytes()
            assert "semantic_gt" not in ar and Path(br["semantic_gt"]).is_file()
        storage.end_episode()
        storage.begin_episode(episode=2, seed=42, run_id="capture_a")
        assert not archive_a.exists() and not archive_b.exists()
        assert len(run_archives(root.parent)) == len(run_archives(storage.paired_storage.root.parent)) == 1
    finally:
        storage.close()


def test_manual_same_step_keeps_two_captures_in_both_options(tmp_path):
    root = tmp_path / "group2/optionA/manual_capture/flight_a"
    storage = ManualCaptureStorage(root, delivery_option="both")
    first = publish(storage, frame=10, step=200)
    second = publish(storage, frame=11, step=200)
    storage.close()
    assert first["capture_id"] != second["capture_id"]
    paired = tmp_path / "group2/optionB/manual_capture/flight_a"
    assert len(rows(root / "frames.csv")) == 4 and len(rows(root / "labels.csv")) == 2
    assert len(rows(paired / "pairs.csv")) == 2
    for item in (first, second):
        other = json.loads(Path(item["option_b_metadata"]).read_text())
        assert other["capture_id"] == item["capture_id"]
        assert Path(other["realtime_rgb"]).read_bytes() == Path(item["realtime_rgb"]).read_bytes()
    assert not (root / "flight_data.csv").exists()
    assert not (paired / "flight_data.csv").exists()


def published_snapshot(root):
    """Capture all published bytes and directory names, excluding retryable render staging only."""
    result = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in {"incoming", "pending", "archive_pending", ".writer.lock", ".group2-retention.lock"}
               or part.startswith(".pending_")
               for part in relative.parts):
            continue
        result[relative.as_posix()] = path.read_bytes() if path.is_file() else None
    return result


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
@pytest.mark.parametrize("existing_pair", [False, True], ids=["first_capture", "after_saved_capture"])
def test_dual_publication_rolls_back_both_options_and_retries_same_inputs(tmp_path, monkeypatch, manual, existing_pair):
    """A failing after B and its own CSV writes must not leave either option advanced or lose previous images."""
    root = tmp_path / "group2/optionA" / ("manual_capture" if manual else "auto_capture") / "flight_a"
    storage = (ManualCaptureStorage(root, delivery_option="both") if manual else
               Group2Storage(root, cadence_steps=10, retention_root=root.parent, delivery_option="both"))
    try:
        if not manual:
            storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        if existing_pair:
            publish(storage, frame=0, step=0)
        writers = (storage, storage.paired_storage)
        previous = [published_snapshot(writer.root) for writer in writers]
        previous_episodes = [deepcopy(getattr(writer, "episode", None)) for writer in writers]
        previous_steps = [getattr(writer, "last_step", None) for writer in writers]
        record, files = prepare_capture(storage, frame=1, step=10)
        source_bytes = {key: path.read_bytes() for key, path in files.items()}
        module = manual_capture if manual else group2_storage
        actual_append = module.append_delivery_tables
        failure_reached = []

        def fail_after_a_tables(table_root, frame, *, option, capture_kind):
            result = actual_append(table_root, frame, option=option, capture_kind=capture_kind)
            if option == "optionA":
                b_latest = json.loads((writers[1].root / "latest.json").read_text())
                assert b_latest["frame_id"] == record["frame_id"]
                assert b_latest["control_step"] == record["control_step"]
                b_tables = writers[1].root if manual else writers[1].archive
                assert rows(b_tables / "pairs.csv")[-1]["capture_id"] == frame["capture_id"]
                failure_reached.append(frame["capture_id"])
                raise OSError("injected Option A table publication failure")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(module, "append_delivery_tables", fail_after_a_tables)
            with pytest.raises(OSError, match="injected Option A"):
                storage.commit_pair(record, **files)
        assert len(failure_reached) == 1
        assert [published_snapshot(writer.root) for writer in writers] == previous
        assert [getattr(writer, "episode", None) for writer in writers] == previous_episodes
        assert [getattr(writer, "last_step", None) for writer in writers] == previous_steps
        assert all(not getattr(writer, "_defer_cleanup", False) for writer in writers)
        assert {key: path.read_bytes() for key, path in files.items()} == source_bytes

        # No prepare_frame/render or frame/step change: the failed capture's original files remain usable.
        saved = storage.commit_pair(record, **files)
        assert saved["capture_id"] == failure_reached[0]
        a_tables = storage.root if manual else storage.archive
        b_tables = writers[1].root if manual else writers[1].archive
        count = 2 if existing_pair else 1
        assert len(rows(a_tables / "frames.csv")) == 2 * count
        assert len(rows(a_tables / "labels.csv")) == count
        assert len(rows(b_tables / "pairs.csv")) == count
        assert {row["capture_id"] for row in rows(a_tables / "labels.csv")} == {
            row["capture_id"] for row in rows(b_tables / "pairs.csv")}
        for writer in writers:
            latest = json.loads((writer.root / "latest.json").read_text())
            assert latest["capture_id"] == saved["capture_id"]
            assert Path(latest["realtime_rgb"]).is_file() and Path(latest["pathtraced_rgb"]).is_file()
            if not manual:
                assert writer.last_step == 10 and writer.episode["pairs"] == count
    finally:
        storage.close()


@pytest.mark.parametrize("identity_key", ["capture_run_id", "run_id"])
@pytest.mark.parametrize("option", ["optionA", "optionB", "both"])
def test_managed_capture_rejects_foreign_session_before_publication(tmp_path, identity_key, option):
    primary = "optionA" if option == "both" else option
    root = tmp_path / "group2" / primary / "auto_capture/flight_a"
    storage = Group2Storage(root, cadence_steps=10, retention_root=root.parent, delivery_option=option)
    try:
        storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        publish(storage)
        writers = tuple(writer for writer in (storage, storage.paired_storage) if writer is not None)
        previous = [published_snapshot(writer.root) for writer in writers]
        record, files = prepare_capture(storage, frame=1, step=10)
        record[identity_key] = "foreign_capture_session"
        with pytest.raises(ValueError, match="does not match"):
            storage.commit_pair(record, **files)
        assert [published_snapshot(writer.root) for writer in writers] == previous
        assert all(path.is_file() for path in files.values())
        assert all(writer.last_step == 0 for writer in writers)
        record[identity_key] = "capture_a"
        assert storage.commit_pair(record, **files)["capture_run_id"] == "capture_a"
    finally:
        storage.close()


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
@pytest.mark.parametrize("option", ["optionA", "optionB"])
@pytest.mark.parametrize("explicit", [False, True], ids=["directory_default", "explicit_option"])
def test_single_option_writes_only_selected_directory_and_contract(tmp_path, manual, option, explicit):
    root = tmp_path / "group2" / option / ("manual_capture" if manual else "auto_capture") / "flight_a"
    kwargs = {"delivery_option": option} if explicit else {}
    storage = (ManualCaptureStorage(root, **kwargs) if manual else
               Group2Storage(root, cadence_steps=10, retention_root=root.parent, **kwargs))
    try:
        if not manual:
            storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        saved = publish(storage, include_gt=option == "optionB")
        assert storage.paired_storage is None
        other = "optionB" if option == "optionA" else "optionA"
        assert not (tmp_path / "group2" / other).exists()
        tables = storage.root if manual else storage.archive
        assert not (tables / "flight_data.csv").exists()
        if option == "optionA":
            assert len(rows(tables / "frames.csv")) == 2 and len(rows(tables / "labels.csv")) == 1
            assert not (tables / "pairs.csv").exists()
            assert all(key not in saved for key in ("semantic_gt", "semantic_labels", "component_gt", "component_labels"))
            assert not list(root.rglob("semantic_segmentation.png")) and not list(root.rglob("component_ids.png"))
        else:
            assert rows(tables / "pairs.csv")[0]["gt_status"] == "verified"
            assert not (tables / "frames.csv").exists() and not (tables / "labels.csv").exists()
            assert all(Path(saved[key]).is_file() for key in ("semantic_gt", "semantic_labels", "component_gt", "component_labels"))
    finally:
        storage.close()


def test_successful_capture_cleanup_failure_does_not_become_a_failed_publication(tmp_path, monkeypatch):
    root = tmp_path / "group2/optionA/auto_capture/flight_a"
    storage = Group2Storage(root, cadence_steps=10, retention_root=root.parent, delivery_option="both")
    try:
        storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        publish(storage)

        def locked_old_file(current):
            raise PermissionError("old preview is temporarily open")

        monkeypatch.setattr(storage, "_recycle_live_pairs", locked_old_file)
        with pytest.warns(RuntimeWarning, match="Capture saved"):
            saved = publish(storage, frame=1, step=10)
        assert storage.last_step == storage.paired_storage.last_step == 10
        assert len(rows(storage.archive / "labels.csv")) == len(rows(storage.paired_storage.archive / "pairs.csv")) == 2
        for writer in (storage, storage.paired_storage):
            assert json.loads((writer.root / "latest.json").read_text())["capture_id"] == saved["capture_id"]
    finally:
        storage.close()


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
def test_failed_second_writer_snapshot_does_not_leave_transaction_flags_enabled(tmp_path, monkeypatch, manual):
    """A context-manager entry failure must not disable validation/transactions on the next capture."""
    root = tmp_path / "group2/optionA" / ("manual_capture" if manual else "auto_capture") / "flight_a"
    storage = (ManualCaptureStorage(root, delivery_option="both") if manual else
               Group2Storage(root, cadence_steps=10, retention_root=root.parent, delivery_option="both"))
    try:
        if not manual:
            storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        publish(storage)
        writers = (storage, storage.paired_storage)
        previous = [published_snapshot(writer.root) for writer in writers]
        record, files = prepare_capture(storage, frame=1, step=10)
        b_tables = writers[1].root if manual else writers[1].archive
        blocked = b_tables / "manifest.json"
        original_read = Path.read_bytes

        def fail_b_snapshot(path):
            if path == blocked:
                raise PermissionError("injected B snapshot read failure")
            return original_read(path)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_bytes", fail_b_snapshot)
            with pytest.raises(PermissionError, match="B snapshot"):
                storage.commit_pair(record, **files)
        assert all(not getattr(writer, "_defer_cleanup", False) for writer in writers)
        assert [published_snapshot(writer.root) for writer in writers] == previous
        assert all(path.is_file() for path in files.values())
        assert storage.commit_pair(record, **files)["frame_id"] == 1
    finally:
        storage.close()


@pytest.mark.parametrize("option", ["optionA", "optionB"])
def test_explicit_custom_option_retention_honors_keep_episodes(tmp_path, option):
    """An accepted custom centralized directory must be discoverable by the same retention reader."""
    root = tmp_path / "custom/auto_capture/flight_a"
    storage = Group2Storage(root, cadence_steps=10, retention_root=root.parent, keep_episodes=1,
                            delivery_option=option)
    try:
        storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        publish(storage, include_gt=option == "optionB")
        first = storage.archive
        storage.end_episode()
        assert any(folder == first for folder, _ in run_archives(root.parent))
        storage.begin_episode(episode=2, seed=42, run_id="capture_a")
        assert not first.exists()
        assert len(run_archives(root.parent)) == 1
    finally:
        storage.close()
