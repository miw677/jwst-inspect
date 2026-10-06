"""Manual photo permanence, synchronized state and collisions, using real small PNG files."""
import csv
import json
import re

import pytest
from PIL import Image

from interface.group2.group2_adapter import serialize_inspector_state
from interface.group2.group2_storage import Group2Storage, read_latest, run_archives
from interface.group2.manual_capture import ManualCaptureStorage
from tests.helpers import state, store_pair


def save_photo(storage, *, step=12, at="2026-10-02T15:30:45.000000-04:00", **changes):
    """Supply verified pose metadata and two real PNGs to the production publisher."""
    pending = storage.prepare_frame()
    for name in ("rt", "pt"):
        Image.new("RGB", (4, 3), (100, 80, 60)).save(pending / f"{name}.png")
    record = {"episode_id": 2, "seed": 42, "control_step": step, "frame_id": 3,
              "dt_s": .1, "sim_time_s": step * .1, "captured_at": at, "phase": "inspect",
              "true_state": serialize_inspector_state(state()), "state_source": "truth",
              "coordinate_frame": "target", "units": "m-rad-s", "quaternion_order": "xyzw",
              "freeze_check": "passed", "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
              "realtime": {"renderer": "RaytracedLighting"}, "pathtraced": {"renderer": "PathTracing"},
              **changes}
    return storage.commit_pair(record, realtime_rgb=pending / "rt.png", pathtraced_rgb=pending / "pt.png")


def test_manual_photos_same_second_are_unique_portable_and_permanent(tmp_path):
    storage = ManualCaptureStorage(tmp_path / "run/manual_capture")
    photos = [save_photo(storage) for _ in range(4)]
    assert len({p["capture_id"] for p in photos}) == 4
    assert all(re.fullmatch(r"20261002_153045_\d{2}", p["capture_id"]) for p in photos)
    with (storage.root / "flight_data.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for row, photo in zip(rows, photos):
        assert float(row["time_s"]) == pytest.approx(1.2) and row["x"] == "35.0"
        assert row["episode_id"] == "2" and row["phase"] == "inspect"
        assert row["captured_at"].endswith("-04:00")
        assert json.loads((storage.root / row["capture_id"] / "metadata.json").read_text()) == photo
        for field in ("rt_path", "pt_path"):
            with Image.open(storage.root / row[field]) as image:
                assert image.size == (4, 3)
    storage.close()
    assert read_latest(storage.root)["record"]["capture_id"] == photos[-1]["capture_id"]
    for run in ("run", "next_run"):
        automatic = Group2Storage(tmp_path / run / "auto_capture", retention_root=tmp_path,
                                  cadence_steps=10, keep_episodes=1)
        automatic.begin_episode(episode=1, seed=1, run_id=run)
        store_pair(automatic, 0)
        automatic.close()
    assert len(run_archives(tmp_path)) == 1
    assert len(list(storage.root.glob("*/metadata.json"))) == 4


def test_id_collision_exhaustion_never_overwrites_existing_photos(tmp_path):
    storage = ManualCaptureStorage(tmp_path / "manual_capture")
    for number in range(100):
        folder = storage.root / f"20261002_153045_{number:02d}"
        folder.mkdir()
        (folder / "metadata.json").write_text("keep")
    with pytest.raises(RuntimeError, match="100 photo IDs"):
        save_photo(storage)
    assert all(p.read_text() == "keep" for p in storage.root.glob("*/metadata.json"))
    assert not (storage.root / "flight_data.csv").exists()
    storage.close()


def test_unverified_pose_cannot_publish_a_manual_photo(tmp_path):
    storage = ManualCaptureStorage(tmp_path / "manual_capture")
    with pytest.raises(ValueError, match="freeze_check"):
        save_photo(storage, freeze_check="failed")
    assert not (storage.root / "latest.json").exists()
    storage.close()
