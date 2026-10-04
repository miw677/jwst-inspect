"""Storage lifecycle, retention, failure recovery and portable CSV export tests."""

from interface.group2 import group2_storage as exporter
from interface.group2.group2_storage import Group2Storage
from interface.group2.group2_storage import export_episode
from interface.group2.group2_storage import read_latest
from pathlib import Path
from tests.helpers import store_pair
import csv
import json
import os
import pytest
import shutil
import subprocess
import sys


@pytest.mark.parametrize("mode,expected", [(0, []), (1, list(range(21))), (2, [0, 10, 20]), (3, [0])])
def test_save_cadence_is_separate_from_latest_capture(tmp_path, mode, expected):
    """Verify save cadence is separate from latest capture."""
    storage = Group2Storage(tmp_path, save_mode=mode)
    try:
        storage.begin_episode(episode=1, seed=20, run_id="run_a")
        first_bytes = None
        for step in range(21):
            record = store_pair(storage, step)
            latest = read_latest(tmp_path)
            assert latest["record"]["control_step"] == step
            assert len(list((tmp_path / "mode_0").rglob("*.png"))) == 2
            if step == 0:
                first_bytes = latest["rgb_bytes"]
                first_path = Path(record["realtime_rgb"])
        assert not first_path.exists()
        assert all(data.startswith(b"\x89PNG") for data in first_bytes.values())
        records = list(tmp_path.glob(f"mode_{mode}/episode_*/step_*/frame.json")) if mode else []
        assert sorted(json.loads(p.read_text())["control_step"] for p in records) == expected
        assert all(
            Path(json.loads(p.read_text())[key]).is_file()
            for p in records for key in ("realtime_rgb", "pathtraced_rgb")
        )
        storage.end_episode()
    finally:
        storage.close()
    assert read_latest(tmp_path) is None
    assert not (tmp_path / "mode_0").exists()
    assert len(list(tmp_path.rglob("*.png"))) == 2 * len(expected)

def test_capture_stride_uses_control_steps_not_frame_numbers(tmp_path):
    """Verify capture stride uses control steps not frame numbers."""
    storage = Group2Storage(tmp_path, save_mode=2)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="stride3")
        for frame_id, step in enumerate(range(0, 34, 3)):
            store_pair(storage, step, frame_id=frame_id)
        saved = sorted(
            json.loads(p.read_text())["control_step"] for p in tmp_path.glob("mode_2/episode_*/step_*/frame.json")
        )
        assert saved == [0, 30]
        assert read_latest(tmp_path)["record"]["control_step"] == 33
    finally:
        storage.close()

def test_mode3_keeps_exact_hundred_step_boundaries(tmp_path):
    """Verify mode3 keeps exact hundred step boundaries."""
    storage = Group2Storage(tmp_path, save_mode=3)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="hundreds")
        for step in (0, 99, 100, 101, 199, 200):
            store_pair(storage, step)
        saved = sorted(json.loads(p.read_text())["control_step"] for p in storage.archive.glob("step_*/frame.json"))
        assert saved == [0, 100, 200]
    finally:
        storage.close()

@pytest.mark.parametrize("keep", [3, 4, 5])
def test_each_mode_rolls_independently_across_runs_at_episode_start(tmp_path, keep):
    """Verify each mode rolls independently across runs at episode start."""
    first_archives = {}
    for run in range(keep):
        for mode in (1, 2, 3):
            storage = Group2Storage(tmp_path, save_mode=mode, keep_episodes=keep)
            try:
                # Repeated user-visible IDs across restarts must not collide.
                storage.begin_episode(episode=1, seed=42, run_id=f"run_{run}")
                record = store_pair(storage, 0)
                if run == 0:
                    first_archives[mode] = Path(record["image_storage"]["archive_record"])
                storage.end_episode()
            finally:
                storage.close()
    storage = Group2Storage(tmp_path, save_mode=2, keep_episodes=keep)
    try:
        storage.begin_episode(episode=1, seed=42, run_id="next")
        assert not first_archives[2].exists()  # Eviction already happened, before first image.
        assert first_archives[1].exists() and first_archives[3].exists()
        for mode in (1, 2, 3):
            assert len(list((tmp_path / f"mode_{mode}").glob("episode_*"))) == keep
        current = storage.archive / "episode.json"
    finally:
        storage.close()
    assert json.loads(current.read_text())["status"] == "interrupted"

def test_incomplete_pair_does_not_replace_latest_or_create_archive(tmp_path):
    """Verify incomplete pair does not replace latest or create archive."""
    storage = Group2Storage(tmp_path, save_mode=1)
    try:
        storage.begin_episode(episode=1, seed=42, run_id="failure")
        store_pair(storage, 0)
        folder = storage.prepare_frame()
        (folder / "rt.png").write_bytes(b"partial capture")
        with pytest.raises((ValueError, FileNotFoundError)):
            storage.commit_pair({"episode_id": 1, "seed": 42, "control_step": 1},
                                realtime_rgb=folder / "rt.png", pathtraced_rgb=folder / "missing.png")
        assert read_latest(tmp_path)["record"]["control_step"] == 0
        assert len(list(storage.archive.glob("step_*"))) == 1
    finally:
        storage.close()
    assert len(list(tmp_path.rglob("*.png"))) == 2

def test_reader_retries_if_pair_is_recycled_mid_read(tmp_path, monkeypatch):
    """Verify reader retries if pair is recycled mid read."""
    storage = Group2Storage(tmp_path)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="reader")
        first = store_pair(storage, 0)
        original = Path.read_bytes
        def rotating_read(path):
            """Recycle the first pair between its RT and PT reads to exercise reader retry."""
            data = original(path)
            if path == Path(first["realtime_rgb"]):
                store_pair(storage, 1)
            return data
        monkeypatch.setattr(Path, "read_bytes", rotating_read)
        result = read_latest(tmp_path)
        assert result["record"]["control_step"] == 1
        assert result["rgb_bytes"] == {
            key: original(Path(result["record"][key])) for key in ("realtime_rgb", "pathtraced_rgb")
        }
    finally:
        storage.close()

def test_storage_rejects_second_writer_and_unowned_output_directory(tmp_path):
    """Verify storage rejects second writer and unowned output directory."""
    owned = tmp_path / "owned"
    storage = Group2Storage(owned)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="owner")
        store_pair(storage, 0)
        with pytest.raises(RuntimeError, match="writer"):
            Group2Storage(owned)
        assert read_latest(owned)["record"]["control_step"] == 0
    finally:
        storage.close()
    unrelated = tmp_path / "existing_outputs"
    unrelated.mkdir()
    keep = unrelated / "telemetry.csv"
    keep.write_text("existing data")
    with pytest.raises(ValueError, match="empty"):
        Group2Storage(unrelated)
    assert keep.read_text() == "existing data"

def test_process_crash_releases_lock_and_next_run_cleans_only_temporary_images(tmp_path):
    """Verify crash recovery releases the lock and clears only temporary images."""
    script = """
import os, sys
from pathlib import Path
from interface.group2.group2_storage import Group2Storage
s = Group2Storage(sys.argv[1], save_mode=1)
s.begin_episode(episode=1, seed=1, run_id='crashed')
p = s.prepare_frame()
(p/'rt.png').write_bytes(b'rt')
(p/'pt.png').write_bytes(b'pt')
s.commit_pair({'episode_id':1, 'seed':1, 'control_step':0, 'sim_time_s':0., 'dt_s':.1,
    'state_source':'truth', 'coordinate_frame':'target', 'units':'m-rad-s',
    'quaternion_order':'xyzw', 'freeze_check':'passed',
    'camera_pose_source':'physx_world_pose_with_fixed_camera_extrinsics',
    'true_state':{'position_m':[1,2,3], 'quaternion_xyzw':[0,0,0,1],
                  'linear_velocity_mps':[.1,.2,.3], 'angular_velocity_radps':[.01,.02,.03]}},
    realtime_rgb=p/'rt.png', pathtraced_rgb=p/'pt.png')
s.prepare_frame().joinpath('partial.png').write_bytes(b'partial')
os._exit(0)
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)],
                            cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert len(list(tmp_path.rglob("*.png"))) == 5
    import csv
    table = next(tmp_path.glob("mode_1/episode_*/flight_data.csv"))
    with table.open(newline="") as stream:
        assert [row["step"] for row in csv.DictReader(stream)] == ["0"]
    storage = Group2Storage(tmp_path)
    try:
        assert read_latest(tmp_path) is None
        assert len(list(tmp_path.rglob("*.png"))) == 2
    finally:
        storage.close()

def test_recursive_removal_rejects_escape_and_preserves_external_files(tmp_path):
    """Verify recursive removal rejects escape and preserves external files."""
    storage = Group2Storage(tmp_path / "cache")
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "keep.png").write_bytes(b"protected")
    try:
        with pytest.raises(ValueError, match="outside"):
            storage._remove_storage_path(outside)
        link = storage.live / "linked"
        # Junctions need no Windows symlink privilege.
        if os.name == "nt":
            result = subprocess.run(["powershell", "-NoProfile", "-Command",
                                     "New-Item -ItemType Junction -Path $env:G2_TEST_LINK "
                                     "-Target $env:G2_TEST_TARGET | Out-Null"],
                                    env=dict(os.environ, G2_TEST_LINK=str(link), G2_TEST_TARGET=str(outside)),
                                    capture_output=True, text=True, timeout=20)
            assert result.returncode == 0, result.stderr
        else:
            link.symlink_to(outside, target_is_directory=True)
        try:
            with pytest.raises(ValueError, match="links"):
                storage._remove_storage_path(storage.live)
            assert (outside / "keep.png").read_bytes() == b"protected"
        finally:
            if os.name == "nt":
                os.rmdir(link)
            else:
                link.unlink()
    finally:
        storage.close()

def test_archive_write_failure_keeps_previous_complete_pair(tmp_path, monkeypatch):
    """Verify archive write failure keeps previous complete pair."""
    from interface.group2 import group2_storage
    storage = Group2Storage(tmp_path, save_mode=1)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="disk_failure")
        store_pair(storage, 0)
        original = group2_storage.shutil.copyfile
        def fail_second(source, destination):
            """Simulate a disk failure while copying the PT half of an archive."""
            if Path(source).name == "rgb_pt.png":
                raise OSError("injected full disk")
            return original(source, destination)
        monkeypatch.setattr(group2_storage.shutil, "copyfile", fail_second)
        with pytest.raises(OSError, match="full disk"):
            store_pair(storage, 1)
        assert read_latest(tmp_path)["record"]["control_step"] == 0
        assert len(list(storage.archive.glob("step_*"))) == 1
    finally:
        storage.close()
    assert len(list(tmp_path.rglob("*.png"))) == 2


TRUTH = {"position_m": [1.25, -2.5, 3.75], "quaternion_xyzw": [0., .6, 0., .8],
         "linear_velocity_mps": [.1, -.2, .3], "angular_velocity_radps": [-.01, .02, -.03]}

HEADER = "step,time_s,rt_path,pt_path,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz"

def rows(episode):
    """Keep the original 17 export columns followed by episode and capture phase."""
    with (episode / "flight_data.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        from interface.group2.group2_storage import CSV_COLUMNS
        assert reader.fieldnames == list(CSV_COLUMNS)
        assert reader.fieldnames[:19] == HEADER.split(",") + ["episode_id", "phase"]
        return list(reader)

@pytest.mark.parametrize("cadence", [1, 10, 50, 100])
def test_csv_follows_archived_pairs_and_survives_partial_stop(tmp_path, cadence):
    """Verify csv follows archived pairs and survives partial stop."""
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
    """Create a stopped episode with two small pairs at steps 0 and 100."""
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
    """Verify offline export is portable repeatable and preserves source."""
    original = make_episode(tmp_path / "images")
    moved = tmp_path / "moved episode"
    shutil.copytree(original, moved)
    before = {p.relative_to(moved): p.read_bytes() for p in moved.rglob("*") if p.is_file()}
    (moved / "flight_data.csv").write_text("interrupted table")
    export_episode(moved)
    assert {p.relative_to(moved): p.read_bytes() for p in moved.rglob("*") if p.is_file()} == before
    assert [int(row["step"]) for row in rows(moved)] == [0, 100]
    result = subprocess.run([sys.executable, "-B", "-m", "interface.group2.group2_storage", str(moved)],
                            cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == moved / "flight_data.csv"
    assert (moved / "flight_data.csv").read_bytes() == before[Path("flight_data.csv")]

@pytest.mark.parametrize("defect", [
    "missing_pt", "wrong_episode", "legacy_camera", "bad_quaternion", "missing_velocity", "nonfinite", "wrong_time",
])
def test_bad_export_never_overwrites_existing_table(tmp_path, defect):
    """Verify bad export never overwrites existing table."""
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
    """Verify invalid truth cannot publish a new archive row."""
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
    """Verify csv write failure preserves images and can be rebuilt."""
    storage = Group2Storage(tmp_path, save_mode=1)
    storage.begin_episode(episode=1, seed=17, run_id="test")
    episode = storage.archive
    store_pair(storage, 0)
    before = (episode / "flight_data.csv").read_bytes()
    try:
        with monkeypatch.context() as patch:
            def disk_error(_):
                """Simulate a CSV flush failure after images have already been published."""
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
    """Verify csv retention is independent and no archive means no csv."""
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


@pytest.mark.parametrize("changes", [{"control_step": -1}, {"control_step": 100}, {"episode_id": 2}, {"seed": 99}])
def test_rejected_frame_preserves_published_pair_table_and_episode(tmp_path, changes):
    """Reject stale steps and foreign identities before any published artifact changes."""
    storage = Group2Storage(tmp_path, cadence_steps=100)
    try:
        storage.begin_episode(episode=1, seed=17, run_id="identity")
        published = store_pair(storage, 100)
        incoming = storage.prepare_frame()
        for name in ("rt.png", "pt.png"):
            (incoming / name).write_bytes(b"nonempty incoming data")
        artifact_paths = [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".lock"]
        before = {p.relative_to(tmp_path): p.read_bytes() for p in artifact_paths}
        rejected = dict(published, control_step=200, sim_time_s=20.0)
        rejected.update(changes)
        with pytest.raises(ValueError):
            storage.commit_pair(rejected, realtime_rgb=incoming / "rt.png", pathtraced_rgb=incoming / "pt.png")
        after = {
            p.relative_to(tmp_path): p.read_bytes()
            for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".lock"
        }
        assert after == before
        assert storage.last_step == 100
        assert read_latest(tmp_path)["record"] == published
    finally:
        storage.close()


def test_failed_cache_initialization_releases_both_writer_locks(tmp_path):
    """A bad ownership marker must not block a later valid writer in the same run or retention scope."""
    root = tmp_path / "run" / "group2_capture"
    root.mkdir(parents=True)
    marker = root / ".group2-storage.json"
    marker.write_text(json.dumps({"schema": "unknown"}), encoding="utf-8")
    with pytest.raises(ValueError, match="marker"):
        Group2Storage(root, retention_root=tmp_path, cadence_steps=100)
    marker.write_text(json.dumps(exporter.RUN_MARKER), encoding="utf-8")
    storage = Group2Storage(root, retention_root=tmp_path, cadence_steps=100)
    try:
        storage.begin_episode(episode=1, seed=17, run_id="run")
        store_pair(storage, 100)
        assert read_latest(root)["record"]["control_step"] == 100
    finally:
        storage.close()


def test_central_retention_only_evicts_owned_automatic_episodes(tmp_path):
    """A new flight shares automatic retention while manual captures and unowned folders survive."""
    root = tmp_path / 'group2/auto_capture'
    manual = tmp_path / 'group2/manual_capture/run_one/photo_20261003_011530_42'
    manual.mkdir(parents=True)
    (manual / 'rgb_rt.png').write_bytes(b'manual-photo')
    foreign = root / 'foreign/episode_00001'
    foreign.mkdir(parents=True)
    (foreign / 'unowned.txt').write_text('keep')
    archives = []
    for run_id in ('run_one', 'run_two'):
        storage = Group2Storage(root / run_id, retention_root=root, cadence_steps=100, keep_episodes=1)
        try:
            storage.begin_episode(episode=1, seed=17, run_id=run_id)
            store_pair(storage, 100)
            archives.append(storage.archive)
            storage.end_episode()
        finally:
            storage.close()
    assert not archives[0].exists() and (archives[1] / 'flight_data.csv').is_file()
    assert (manual / 'rgb_rt.png').read_bytes() == b'manual-photo'
    assert (foreign / 'unowned.txt').read_text() == 'keep'
    assert [record['run_id'] for _, record in exporter.run_archives(root)] == ['run_two']
    with pytest.raises(ValueError, match='automatic capture'):
        Group2Storage(manual.parent, retention_root=root, cadence_steps=100)
