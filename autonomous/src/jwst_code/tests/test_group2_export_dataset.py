"""CSV contracts and archive lifecycle checks with small local image fixtures."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from interface_group2 import group2_export_dataset as exporter
from interface_group2.group2_export_dataset import export_episode
from interface_group2.group2_storage import Group2Storage, read_latest
from test_group2_live import store_pair


TRUTH = {"position_m": [1.25, -2.5, 3.75], "quaternion_xyzw": [0., .6, 0., .8],
         "linear_velocity_mps": [.1, -.2, .3], "angular_velocity_radps": [-.01, .02, -.03]}
HEADER = "step,time_s,rt_path,pt_path,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz"


def rows(episode):
    with (episode / "flight_data.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == HEADER.split(",")
        return list(reader)


@pytest.mark.parametrize("cadence", [1, 10, 50, 100])
def test_csv_follows_archived_pairs_and_survives_partial_stop(tmp_path, cadence):
    storage = Group2Storage(tmp_path, cadence_steps=cadence)
    storage.begin_episode(episode=1, seed=17, run_id="test")
    episode = storage.archive
    assert rows(episode) == []
    try:
        for step in sorted({0, cadence, cadence + 1}):
            store_pair(storage, step, true_state=TRUTH)
            expected = [n for n in sorted({0, cadence, cadence + 1}) if n <= step and n % cadence == 0]
            assert [int(row["step"]) for row in rows(episode)] == expected
    finally:
        storage.close()
    assert json.loads((episode / "episode.json").read_text())["status"] == "interrupted"
    assert not (tmp_path / "mode_0").exists()
    for row in rows(episode):
        assert float(row["time_s"]) == int(row["step"]) * .1
        assert [float(row[key]) for key in HEADER.split(",")[4:]] == [v for vector in TRUTH.values() for v in vector]
        for key in ("rt_path", "pt_path"):
            assert not Path(row[key]).is_absolute()
            assert (episode / row[key]).is_file()


def make_episode(tmp_path):
    storage = Group2Storage(tmp_path, cadence_steps=100)
    storage.begin_episode(episode=1, seed=17, run_id="test")
    episode = storage.archive
    try:
        for step in (0, 100):
            store_pair(storage, step, true_state=TRUTH)
        storage.end_episode()
    finally:
        storage.close()
    return episode


def test_offline_export_is_portable_repeatable_and_preserves_source(tmp_path):
    original = make_episode(tmp_path / "images")
    moved = tmp_path / "moved episode"
    shutil.copytree(original, moved)
    before = {p.relative_to(moved): p.read_bytes() for p in moved.rglob("*") if p.is_file()}
    (moved / "flight_data.csv").write_text("interrupted table")
    export_episode(moved)
    assert {p.relative_to(moved): p.read_bytes() for p in moved.rglob("*") if p.is_file()} == before
    assert [int(row["step"]) for row in rows(moved)] == [0, 100]
    result = subprocess.run([sys.executable, "-B", "-m", "interface_group2.group2_export_dataset", str(moved)],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == moved / "flight_data.csv"
    assert (moved / "flight_data.csv").read_bytes() == before[Path("flight_data.csv")]


@pytest.mark.parametrize("defect", ["missing_pt", "wrong_episode", "legacy_camera", "bad_quaternion", "missing_velocity", "nonfinite", "wrong_time"])
def test_bad_export_never_overwrites_existing_table(tmp_path, defect):
    episode = make_episode(tmp_path)
    destination = episode / "flight_data.csv"
    before = destination.read_bytes()
    frame = episode / "step_00000100/frame.json"
    data = json.loads(frame.read_text())
    if defect == "missing_pt":
        (frame.parent / "rgb_pt.png").unlink()
    elif defect == "wrong_episode":
        data["episode_key"] = "another episode"
    elif defect == "legacy_camera":
        data.pop("camera_pose_source")
    elif defect == "bad_quaternion":
        data["true_state"]["quaternion_xyzw"] = [0, 0, 0, 0]
    elif defect == "missing_velocity":
        del data["true_state"]["linear_velocity_mps"]
    elif defect == "nonfinite":
        data["true_state"]["position_m"][0] = float("nan")
    elif defect == "wrong_time":
        data["sim_time_s"] = 123
    frame.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        export_episode(episode)
    assert destination.read_bytes() == before
    assert not list(episode.glob(".flight_data_*.tmp"))


def test_invalid_truth_cannot_publish_a_new_archive_row(tmp_path):
    storage = Group2Storage(tmp_path, save_mode=1)
    try:
        storage.begin_episode(episode=1, seed=17, run_id="test")
        store_pair(storage, 0)
        with pytest.raises(ValueError, match="linear_velocity"):
            store_pair(storage, 1, true_state={k: v for k, v in TRUTH.items() if k != "linear_velocity_mps"})
        assert [row["step"] for row in rows(storage.archive)] == ["0"]
        assert read_latest(tmp_path)["record"]["control_step"] == 0
        assert len(list(storage.archive.glob("step_*"))) == 1
    finally:
        storage.close()


def test_csv_write_failure_preserves_images_and_can_be_rebuilt(tmp_path, monkeypatch):
    storage = Group2Storage(tmp_path, save_mode=1)
    storage.begin_episode(episode=1, seed=17, run_id="test")
    episode = storage.archive
    store_pair(storage, 0)
    before = (episode / "flight_data.csv").read_bytes()
    try:
        with monkeypatch.context() as patch:
            def disk_error(_):
                raise OSError("injected CSV flush failure")
            patch.setattr(exporter.os, "fsync", disk_error)
            with pytest.raises(OSError, match="flush failure"):
                store_pair(storage, 1)
        assert (episode / "flight_data.csv").read_bytes() == before
        assert (episode / "step_00000001/rgb_rt.png").is_file()
        assert (episode / "step_00000001/rgb_pt.png").is_file()
        assert (episode / "step_00000001/frame.json").is_file()
    finally:
        storage.close()
    export_episode(episode)
    assert [row["step"] for row in rows(episode)] == ["0", "1"]


def test_csv_retention_is_independent_and_no_archive_means_no_csv(tmp_path):
    episodes = {}
    for cadence in (1, 100, 1):
        storage = Group2Storage(tmp_path, cadence_steps=cadence, keep_episodes=1)
        try:
            storage.begin_episode(episode=1, seed=17, run_id="test")
            if cadence == 1 and cadence in episodes:
                assert not episodes[1].exists()
                assert (episodes[100] / "flight_data.csv").is_file()
            episodes[cadence] = storage.archive
            store_pair(storage, 0)
        finally:
            storage.close()
    storage = Group2Storage(tmp_path, cadence_steps=10, archive_enabled=False)
    try:
        storage.begin_episode(episode=1, seed=17, run_id="live_only")
        store_pair(storage, 0)
        assert len(list(tmp_path.rglob("flight_data.csv"))) == 2
        assert not list(storage.live.rglob("flight_data.csv"))
    finally:
        storage.close()
