"""Local contract tests: no Isaac/GPU or external Factory installation required."""
import asyncio
import ast
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autonomous.mission.definitions import FreeFlyerConfig, MissionPhase, TargetRelativeState
from autonomous.run_autonomous import build_parser
from autonomous.simulator.render_session import frozen_capture
from interface_group2 import group2_capture as capture_module
from interface_group2.group2_capture import Group2Capture, viewport_factory_class
from interface_group2.group2_state import DecisionStateTracker, copy_state, state_record
from interface_group2.group2_storage import Group2Storage, read_latest


def state(position=(35, 0, 0)):
    return TargetRelativeState(np.array([position]), np.array([[0, 0, 0, 1]]),
                               np.zeros((1, 3)), np.zeros((1, 3)))


def tracker(cfg=None, center=(0, 0, 0)):
    return DecisionStateTracker(cfg or FreeFlyerConfig(), visual_target_relative_m=center)


def test_capture_is_opt_in_and_model_is_not_faked():
    args = build_parser().parse_args([])
    assert args.group2_factory_root == ""
    assert args.observation_source == "truth"
    assert args.group2_capture_every == 1
    assert args.group2_save_mode == 0 and args.group2_keep_episodes == 3
    assert build_parser().parse_args(["--out-dir", "some_new_run"]).group2_storage_root == args.group2_storage_root
    for option, value in (("--group2-save-mode", "4"), ("--group2-keep-episodes", "0")):
        with pytest.raises(SystemExit):
            build_parser().parse_args([option, value])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--group2-capture-every", "0"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--observation-source", "group2_rt"])


def test_complete_state_required_and_inputs_are_copied():
    source = state()
    copied = copy_state(source)
    copied.position_m[0, 0] = 99
    assert source.position_m[0, 0] == 35
    for invalid in (
        replace(source, linear_velocity_mps=None),
        replace(source, position_m=np.full((1, 3), np.nan)),
        replace(source, quaternion_xyzw=np.zeros((1, 4))),
    ):
        with pytest.raises(ValueError):
            copy_state(invalid)


def test_prediction_controls_nbv_pointing_and_observation_without_moving_truth():
    truth = state((35, 0, 0))
    prediction = state((0, 35, 0))
    gt = tracker().update(truth, step=0)
    estimated = tracker(center=(1, 2, 0)).update(prediction, step=0)
    np.testing.assert_array_equal(truth.position_m, [[35, 0, 0]])
    assert not np.allclose(gt["navigation_goal"], estimated["navigation_goal"])
    np.testing.assert_allclose(estimated["pointing_direction"],
                               [[1 / np.sqrt(1090), -33 / np.sqrt(1090), 0]])
    np.testing.assert_allclose(estimated["observation"][0, :3], [0, .7, 0])


def test_decision_history_uses_estimate_and_resets_between_episodes():
    cfg = replace(FreeFlyerConfig(), hold_min_steps=2, coverage_target=1.0)
    estimated = tracker(cfg)
    estimated.update(state((25, 0, 0)), step=0)
    estimated.update(state((25, 0, 0)), step=1)
    inputs = estimated.update(state((25, 0, 0)), step=2)
    assert bool(inputs["inspection_enabled"][0])
    assert estimated.covered.any()
    fresh = tracker(cfg)
    fresh.update(state((35, 0, 0)), step=0)
    assert not fresh.covered.any()
    assert fresh.phase[0] == MissionPhase.APPROACH
    with pytest.raises(ValueError):
        fresh.update(state(), step=2)
    with pytest.raises(ValueError):
        fresh.update(state(), step=0)


def test_abort_is_synchronized_to_control_step():
    decision = tracker()
    for step in range(3):
        result = decision.update(state(), step=step, abort_step=2)
        assert bool(result["observation"][0, 17]) == (step >= 2)


class Timeline:
    def __init__(self, playing=True, automatic=True):
        self.playing, self.automatic, self.time = playing, automatic, 12.3
    def is_playing(self): return self.playing
    def is_auto_updating(self): return self.automatic
    def get_current_time(self): return self.time
    def pause(self): self.playing = False
    def play(self): self.playing = True
    def set_auto_update(self, value): self.automatic = value
    def commit_silently(self): pass
    def stop(self): pytest.fail("capture must never stop PhysX")


class Viewport:
    updates_enabled = True
    freeze_frame = False
    camera_path = "/Overview"
    render_product_path = "/OverviewRender"
    _resolution = (800, 600)
    def get_texture_resolution(self): return self._resolution
    def set_texture_resolution(self, value): self._resolution = tuple(value)
    async def wait_for_rendered_frames(self, frames):
        for _ in range(frames):
            await asyncio.sleep(0)


class Settings(dict):
    def set(self, key, value): self[key] = value
    def destroy_item(self, key): self.pop(key, None)


@pytest.mark.parametrize("playing,automatic", [(True, True), (False, False)])
def test_freeze_restores_overview_settings_and_original_timeline(playing, automatic):
    timeline, viewport = Timeline(playing, automatic), Viewport()
    settings = Settings({"/rtx/rendermode": "RaytracedLighting"})
    before = dict(settings)
    def update():
        assert not timeline.playing and not timeline.automatic
        assert viewport.camera_path == "/Overview"
    with frozen_capture(timeline=timeline, viewport=viewport, settings=settings,
                        snapshot=lambda: {"pose": [1, 2, 3]}, render_update=update):
        assert not timeline.playing and not timeline.automatic
        viewport.camera_path, viewport.render_product_path = "/InspectorCamera", "/FactoryRender"
        viewport.set_texture_resolution((1920, 1080))
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", 128)
    assert settings == before
    assert viewport.render_product_path == "/OverviewRender"
    assert viewport.get_texture_resolution() == (800, 600)
    assert timeline.playing == playing and timeline.automatic == automatic


@pytest.mark.parametrize("failure", ["exception", "pose", "time"])
def test_capture_failure_restores_display_but_never_resumes(failure):
    timeline, viewport, settings = Timeline(), Viewport(), Settings()
    physical = [35.0]
    with pytest.raises(RuntimeError):
        with frozen_capture(timeline=timeline, viewport=viewport, settings=settings,
                            snapshot=lambda: {"pose": list(physical)}, render_update=lambda: None):
            viewport.camera_path = "/InspectorCamera"
            if failure == "exception": raise RuntimeError("bad PNG")
            if failure == "pose": physical[0] = 34.0
            if failure == "time": timeline.time += .02
    assert viewport.camera_path == "/Overview"
    assert not timeline.playing
    if failure == "pose": assert physical[0] == 34.0  # No hidden teleport/rewind.


def test_external_source_is_verified_before_execution(tmp_path, monkeypatch):
    folder = tmp_path / "factory"
    folder.mkdir()
    path = folder / "replicator.py"
    path.write_text("raise AssertionError('must not execute unreviewed source')")
    with pytest.raises(RuntimeError, match="source changed"):
        capture_module.load_factory(str(tmp_path))
    path.write_text("class ReplicatorManager: pass\n")
    monkeypatch.setattr(capture_module, "FACTORY_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert capture_module.load_factory(str(tmp_path)).__name__ == "ReplicatorManager"
    assert not (folder / "__pycache__").exists()


def test_viewport_backend_waits_for_complete_png_and_avoids_movie_capture(tmp_path):
    from PIL import Image
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    viewport = Viewport()
    viewport.render_product_path = "/SensorRender"
    class Base:
        settings = Settings()
        config = {"camera": {"resolution": {"width": 12, "height": 8}}}
        output_dir = str(tmp_path)
        width, height = 12, 8
        render_product_path = "/SensorRender"
        pathtracing_denoiser = False
        pathtracing_max_bounces = 4
        def _update(self): loop.run_until_complete(asyncio.sleep(0))
        def _lock_viewport(self, camera): pytest.fail("must not switch the active overview")
        def _validate_render_product(self, camera): assert camera == viewport.camera_path
        def initialize(self, camera): pytest.fail("must not create a Factory Replicator product")
        def _initialize_capture_extension(self): pytest.fail("movie capture was started")
    class Result:
        async def wait_for_result(self):
            await asyncio.sleep(0)
            # Kit can resolve this future before its PNG writer finishes.
            loop.call_later(.02, lambda: Image.new("RGB", (12, 8), (20, 80, 150)).save(tmp_path / "rgb_pt_0000.png"))
    def capture(view, path):
        assert view.render_product_path == "/SensorRender"
        assert path == str(tmp_path / "rgb_pt_0000.png")
        return Result()
    try:
        manager = viewport_factory_class(Base, viewport=viewport, capture_to_file=capture)()
        manager.initialize("/InspectorCamera")
        assert manager.render_product_path == viewport.render_product_path
        result = manager._capture_renderer_side(0, "/InspectorCamera", "PT", "PathTracing",
                                                "pathtraced", "rgb_pt_0000", 128)
        assert result.is_file()
        assert manager.settings["/rtx/pathtracing/totalSpp"] == 128
        with pytest.raises(FileExistsError):
            manager._capture_renderer_side(0, "/InspectorCamera", "PT", "PathTracing",
                                            "pathtraced", "rgb_pt_0000", 128)
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def test_transition_uses_original_episode_even_after_simulator_auto_reset(tmp_path):
    capture = object.__new__(Group2Capture)
    capture.output = tmp_path
    frame = {"frame_id": 7, "episode_id": 2, "control_step": 99}
    row = {"episode_id": 2, "step": 100, "termination_reason": "success"}
    capture.record_transition(frame, action=[[.1, 0, 0, 0, 0, 0]], telemetry=row)
    saved = json.loads((tmp_path / "transitions.jsonl").read_text())
    assert saved["frame_id"] == 7 and saved["control_step"] == 99
    assert saved["episode_id"] == saved["next_telemetry"]["episode_id"] == 2
    assert saved["next_telemetry"]["step"] == 100


def test_pair_ids_span_episodes_and_failure_is_not_committed(tmp_path, monkeypatch):
    class Camera:
        def __init__(self, prim): pass
        def GetPrim(self): return self
        def GetFocalLengthAttr(self): return SimpleNamespace(Get=lambda: 24.)
        GetHorizontalApertureAttr = GetFocalLengthAttr
        GetVerticalApertureAttr = GetFocalLengthAttr
        def GetClippingRangeAttr(self): return SimpleNamespace(Get=lambda: (.1, 1000.))
    monkeypatch.setattr(capture_module, "clean_sensor_view", lambda stage: nullcontext())
    capture = object.__new__(Group2Capture)
    capture.output, capture.next_frame_id = tmp_path, 0
    capture.storage = Group2Storage(tmp_path / "images")
    capture.scene, capture.camera_path = {"mission_origin_m": [0, 0, 0]}, "/InspectorCamera"
    capture.viewport = SimpleNamespace(stage=SimpleNamespace(GetPrimAtPath=lambda path: path))
    capture._guard = lambda: nullcontext({"pose": [[35, 0, 0, 0, 0, 0, 1]]})
    capture.sensor_camera = SimpleNamespace(camera=Camera(None), sync=lambda pose: np.eye(4).tolist(),
                                           camera_in_body=np.eye(4))
    capture.sensor_viewport = SimpleNamespace(updates_enabled=False)
    calls = []
    def pair(number, path):
        calls.append((number, path))
        for renderer in ("rt", "pt"):
            (Path(capture.manager.output_dir) / f"rgb_{renderer}_{number:04d}.png").write_bytes(b"validated RGB")
    capture.manager = SimpleNamespace(output_dir=str(tmp_path), initialize=lambda path: None,
                                      _capture_counterfactual_pair=pair)
    frames = []
    for episode in (1, 2):
        capture.begin_episode(episode=episode, seed=episode+10)
        frames.append(capture.capture(episode=episode, seed=episode+10, step=0, dt_s=.1, true_state=state()))
        if episode == 1:
            capture.end_episode()
    assert [f["frame_id"] for f in frames] == [0, 1]
    assert [f["episode_id"] for f in frames] == [1, 2]
    assert [c[0] for c in calls] == [0, 1]
    def fail(*args): raise RuntimeError("capture rejected")
    capture.manager._capture_counterfactual_pair = fail
    with pytest.raises(RuntimeError, match="capture rejected"):
        capture.capture(episode=2, seed=12, step=1, dt_s=.1, true_state=state())
    assert capture.next_frame_id == 2
    assert len((tmp_path / "frames.jsonl").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "failed_0002.json").read_text())["freeze_check"] == "failed_or_incomplete"
    assert read_latest(capture.storage.root)["record"]["frame_id"] == 1
    capture.storage.close()


def store_pair(storage, step, *, frame_id=None, true_state=None):
    """Small real PNGs exercise publication/deletion without Isaac rendering."""
    from PIL import Image
    incoming = storage.prepare_frame()
    for renderer, color in (("rt", (step % 256, 40, 50)), ("pt", (60, step % 256, 80))):
        Image.new("RGB", (4, 3), color).save(incoming / f"{renderer}.png")
    return storage.commit_pair(
        {"episode_id": storage.episode["episode_id"], "seed": storage.episode["seed"],
         "control_step": step, "frame_id": step if frame_id is None else frame_id,
         "dt_s": .1, "sim_time_s": step * .1,
         "true_state": state_record(state()) if true_state is None else true_state,
         "state_source": "truth", "coordinate_frame": "target", "units": "m-rad-s",
         "quaternion_order": "xyzw", "freeze_check": "passed",
         "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics"},
        realtime_rgb=incoming / "rt.png", pathtraced_rgb=incoming / "pt.png")


@pytest.mark.parametrize("mode,expected", [(0, []), (1, list(range(21))), (2, [0, 10, 20]), (3, [0])])
def test_save_cadence_is_separate_from_latest_capture(tmp_path, mode, expected):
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
        assert all(Path(json.loads(p.read_text())[key]).is_file() for p in records for key in ("realtime_rgb", "pathtraced_rgb"))
        storage.end_episode()
    finally:
        storage.close()
    assert read_latest(tmp_path) is None
    assert not (tmp_path / "mode_0").exists()
    assert len(list(tmp_path.rglob("*.png"))) == 2 * len(expected)


def test_capture_stride_uses_control_steps_not_frame_numbers(tmp_path):
    storage = Group2Storage(tmp_path, save_mode=2)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="stride3")
        for frame_id, step in enumerate(range(0, 34, 3)):
            store_pair(storage, step, frame_id=frame_id)
        saved = sorted(json.loads(p.read_text())["control_step"] for p in tmp_path.glob("mode_2/episode_*/step_*/frame.json"))
        assert saved == [0, 30]
        assert read_latest(tmp_path)["record"]["control_step"] == 33
    finally:
        storage.close()


def test_mode3_keeps_exact_hundred_step_boundaries(tmp_path):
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
    storage = Group2Storage(tmp_path)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="reader")
        first = store_pair(storage, 0)
        original = Path.read_bytes
        def rotating_read(path):
            data = original(path)
            if path == Path(first["realtime_rgb"]):
                store_pair(storage, 1)
            return data
        monkeypatch.setattr(Path, "read_bytes", rotating_read)
        result = read_latest(tmp_path)
        assert result["record"]["control_step"] == 1
        assert result["rgb_bytes"] == {key: original(Path(result["record"][key])) for key in ("realtime_rgb", "pathtraced_rgb")}
    finally:
        storage.close()


def test_storage_rejects_second_writer_and_unowned_output_directory(tmp_path):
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
    script = """
import os, sys
from pathlib import Path
from interface_group2.group2_storage import Group2Storage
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
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=20)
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
    storage = Group2Storage(tmp_path / "cache")
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "keep.png").write_bytes(b"protected")
    try:
        with pytest.raises(ValueError, match="outside"):
            storage._remove(outside)
        link = storage.live / "linked"
        # Junctions need no Windows symlink privilege.
        if os.name == "nt":
            result = subprocess.run(["powershell", "-NoProfile", "-Command",
                                     "New-Item -ItemType Junction -Path $env:G2_TEST_LINK -Target $env:G2_TEST_TARGET | Out-Null"],
                                    env=dict(os.environ, G2_TEST_LINK=str(link), G2_TEST_TARGET=str(outside)),
                                    capture_output=True, text=True, timeout=20)
            assert result.returncode == 0, result.stderr
        else:
            link.symlink_to(outside, target_is_directory=True)
        try:
            with pytest.raises(ValueError, match="links"):
                storage._remove(storage.live)
            assert (outside / "keep.png").read_bytes() == b"protected"
        finally:
            if os.name == "nt":
                os.rmdir(link)
            else:
                link.unlink()
    finally:
        storage.close()


def test_archive_write_failure_keeps_previous_complete_pair(tmp_path, monkeypatch):
    from interface_group2 import group2_storage
    storage = Group2Storage(tmp_path, save_mode=1)
    try:
        storage.begin_episode(episode=1, seed=1, run_id="disk_failure")
        store_pair(storage, 0)
        original = group2_storage.shutil.copyfile
        def fail_second(source, destination):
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


def test_capture_snapshot_reads_uncached_view_and_current_lab_clock_api():
    path = Path(__file__).resolve().parents[1] / "autonomous/simulator/isaac_environment.py"
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "IsaacInspectionEnv")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "get_capture_snapshot")
    namespace = {}
    exec("from __future__ import annotations\n" + ast.unparse(method), namespace)
    pose = np.array([[35., 0, 0, 0, 0, 0, 1]])
    view = SimpleNamespace(
        get_transforms=lambda: SimpleNamespace(numpy=lambda: pose),
        get_velocities=lambda: SimpleNamespace(numpy=lambda: np.zeros((1, 6))))
    env = SimpleNamespace(_inspector=SimpleNamespace(root_view=view), common_step_counter=7,
                          sim=SimpleNamespace(get_physics_step_count=lambda: 35))
    before = namespace["get_capture_snapshot"](env)
    pose[0, 0] = 34.
    after = namespace["get_capture_snapshot"](env)
    assert before["pose"][0, 0] == 35. and after["pose"][0, 0] == 34.
    assert before["physics_step"] == 35 and before["control_step"] == 7
