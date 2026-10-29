"""Tests corresponding to interface/group2/test_group2_capture.py."""

from contextlib import contextmanager, nullcontext
from interface.group2 import group2_capture as capture_module
from interface.group2.group2_capture import Group2Capture
from interface.group2.group2_capture import build_viewport_factory_class
from interface.group2.group2_storage import CSV_COLUMNS, Group2Storage
from interface.group2.group2_storage import read_latest
from interface.isaac.isaac_camera_display import drive_updates
from pathlib import Path
from tests.helpers import Settings
from tests.helpers import Viewport
from tests.helpers import state
from types import ModuleType, SimpleNamespace
import asyncio
import hashlib
import json
import numpy as np
import os
import sys
import pytest


@pytest.fixture(autouse=True)
def capture_schema(tmp_path, monkeypatch):
    """Supply verified contract bytes without depending on any workstation snapshot."""
    path = tmp_path / 'synthetic_schema_v2.json'
    path.write_bytes(b'{"fixture": "capture-contract"}')
    monkeypatch.setattr(capture_module, 'GROUP2_SCHEMA_REFERENCE', str(path))
    monkeypatch.setattr(capture_module, 'GROUP2_SCHEMA_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_capture_schema_provenance_requires_the_reviewed_bytes(capture_schema):
    """Never label a changed or missing schema as the reviewed contract."""
    assert capture_module._verified_schema_path() == str(capture_schema.resolve())
    capture_schema.write_bytes(b'{}')
    with pytest.raises(RuntimeError, match='schema changed'):
        capture_module._verified_schema_path()
    capture_schema.unlink()
    with pytest.raises(FileNotFoundError):
        capture_module._verified_schema_path()


def test_external_source_is_verified_before_execution(tmp_path, monkeypatch):
    """Reject unreviewed Factory bytes and execute the matching source without writing its cache."""
    folder = tmp_path / "factory"
    folder.mkdir()
    path = folder / "replicator.py"
    path.write_text("raise AssertionError('must not execute unreviewed source')")
    with pytest.raises(RuntimeError, match="source changed"):
        capture_module.load_verified_factory_class(str(tmp_path))
    path.write_text("from factory.class_labels import MARKER\nclass ReplicatorManager: marker = MARKER\n")
    labels = folder / "class_labels.py"
    labels.write_text("MARKER = 42\ndef canonicalize_colorized_mask(*args): return args\n")
    monkeypatch.setattr(capture_module, "FACTORY_LABELS_SHA256", hashlib.sha256(labels.read_bytes()).hexdigest())
    monkeypatch.setattr(capture_module, "FACTORY_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert capture_module.load_verified_factory_class(str(tmp_path)).__name__ == "ReplicatorManager"
    assert capture_module.load_verified_factory_class(str(tmp_path)).marker == 42
    labels.write_text("raise AssertionError('unverified helper')")
    with pytest.raises(RuntimeError, match="class_labels source changed"):
        capture_module.load_verified_factory_class(str(tmp_path))
    assert not (folder / "__pycache__").exists()


def test_pinned_factory_is_verified_before_any_source_execution(tmp_path, monkeypatch):
    """The snapshot verifier runs before imported code; explicit custom roots still use byte guards."""
    root = tmp_path / 'frozen'
    root.mkdir()
    monkeypatch.setattr(capture_module, 'runtime_asset_path', lambda name: root)
    monkeypatch.setattr(capture_module, 'canonical_group2_factory_root', lambda value: str(root))
    def reject_changed_bundle(group):
        assert group == 'group2'
        raise RuntimeError('pinned bundle changed')
    monkeypatch.setattr(capture_module, 'verify_runtime_assets', reject_changed_bundle)
    with pytest.raises(RuntimeError, match='pinned bundle changed'):
        capture_module.load_verified_factory_class('/data/groups/benchmark/source/src/generation')


def test_factory_cannot_import_unpinned_offline_modules(tmp_path, monkeypatch):
    """Verified capture bytes still cannot reach mutable offline Factory modules through package imports."""
    folder = tmp_path / 'factory'
    folder.mkdir()
    source = folder / 'replicator.py'
    source.write_text('from factory.capture_diagnostics import begin\n')
    labels = folder / 'class_labels.py'
    labels.write_text('MARKER = 42\n')
    monkeypatch.setattr(capture_module, 'FACTORY_SHA256', hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(capture_module, 'FACTORY_LABELS_SHA256', hashlib.sha256(labels.read_bytes()).hexdigest())
    with pytest.raises(ImportError, match='Offline Factory hook'):
        capture_module.load_verified_factory_class(str(tmp_path))


def test_viewport_backend_waits_for_complete_png_and_avoids_movie_capture(tmp_path):
    """Wait for delayed PNG completion through both drivers without using Factory movie capture."""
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
        def _update(self):
            """Advance only the test event loop."""
            loop.run_until_complete(asyncio.sleep(0))
        def _lock_viewport(self, camera):
            """Reject attempts to switch the active overview during sensor capture."""
            pytest.fail("must not switch the active overview")
        def _validate_render_product(self, camera):
            """Require the capture camera to match the selected sensor view."""
            assert camera == viewport.camera_path
        def initialize(self, camera):
            """Reject use of the original Factory product-creation method."""
            pytest.fail("must not create a Factory Replicator product")
        def _initialize_capture_extension(self):
            """Reject startup of the timeline-stopping movie backend."""
            pytest.fail("movie capture was started")
    class Result:
        async def wait_for_result(self):
            """Complete readback before the delayed file writer to reproduce Kit completion ordering."""
            await asyncio.sleep(0)
            # Kit can resolve this future before its PNG writer finishes.
            loop.call_later(.02, lambda: Image.new("RGB", (12, 8), (20, 80, 150)).save(tmp_path / "rgb_pt_0000.png"))
    def capture(view, path):
        """Require the sensor product and expected PNG destination before returning the fake readback handle."""
        assert view.render_product_path == "/SensorRender"
        assert path == str(tmp_path / "rgb_pt_0000.png")
        return Result()
    try:
        manager = build_viewport_factory_class(Base, viewport=viewport, capture_to_file=capture)()
        manager.initialize("/InspectorCamera")
        assert manager.render_product_path == viewport.render_product_path
        def run():
            """Drive one renderer capture with the selected update mode."""
            steps=manager._capture_renderer_steps('/InspectorCamera','PathTracing','rgb_pt_0000',128)
            return drive_updates(steps, manager._update)
        result = run()
        assert result.is_file()
        assert manager.settings["/rtx/pathtracing/totalSpp"] == 128
        with pytest.raises(FileExistsError):
            run()
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def test_factory_pair_only_selects_capture_renderers(monkeypatch):
    """Factory selects RT/PT in order and leaves restoration of the original overview to Isaac."""
    settings = Settings({"/rtx/rendermode": "OriginalOverviewMode"})
    base = type("FactoryBase", (), {
        "settings": settings, "realtime_renderer": "RealtimeCapture", "pathtraced_renderer": "PathTracing",
        "pathtracing_spp": 128,
    })
    factory = build_viewport_factory_class(base, viewport=Viewport(), capture_to_file=None)()
    calls = []

    def capture_renderer(camera, mode, name, spp):
        """Record each requested image while modelling its renderer selection."""
        calls.append((camera, mode, name, spp))
        settings.set("/rtx/rendermode", mode)
        yield

    monkeypatch.setattr(factory, "_capture_renderer_steps", capture_renderer)
    list(factory.capture_pair_steps(7, "/SensorCamera"))
    assert calls == [
        ("/SensorCamera", "RealtimeCapture", "rgb_rt_0007", None),
        ("/SensorCamera", "PathTracing", "rgb_pt_0007", 128),
    ]
    assert settings["/rtx/rendermode"] == "PathTracing"


def test_pair_records_each_renderer_wall_time(monkeypatch):
    """H.4: each renderer's capture is timed separately, and an incomplete pair yields no cost record."""
    base = type("FactoryBase", (), {
        "settings": Settings({}), "realtime_renderer": "RealtimeCapture", "pathtraced_renderer": "PathTracing",
        "pathtracing_spp": 128, "width": 2464, "height": 2056,
    })
    factory = build_viewport_factory_class(base, viewport=Viewport(), capture_to_file=None)()
    clock = iter([10.0, 10.25, 20.0, 23.5])
    monkeypatch.setattr(capture_module.time, "perf_counter", lambda: next(clock))

    def capture_renderer(camera, mode, name, spp):
        """Stand in for one renderer capture."""
        yield

    monkeypatch.setattr(factory, "_capture_renderer_steps", capture_renderer)
    assert capture_module.render_cost_record(factory) is None
    list(factory.capture_pair_steps(3, "/SensorCamera"))
    assert factory.last_render_s == {"realtime": 0.25, "pathtraced": 3.5}
    cost = capture_module.render_cost_record(factory)
    assert cost["realtime_s"] == 0.25 and cost["pathtraced_s"] == 3.5
    assert cost["samples_per_pixel"] == 128 and cost["resolution"] == [2464, 2056]
    assert (cost["realtime_renderer"], cost["pathtraced_renderer"]) == ("RealtimeCapture", "PathTracing")
    factory.last_render_s = {"realtime": 0.25}
    assert capture_module.render_cost_record(factory) is None


def test_pair_marks_process_memory_at_each_phase(monkeypatch, capsys):
    """Each phase of a pair records the worker's memory in order and prints it flushed (2026-10-29 OOM kills)."""
    base = type("FactoryBase", (), {
        "settings": Settings({}), "realtime_renderer": "RealtimeCapture", "pathtraced_renderer": "PathTracing",
        "pathtracing_spp": 128, "width": 2464, "height": 2056,
    })
    factory = build_viewport_factory_class(base, viewport=Viewport(), capture_to_file=None)()
    real_reader = capture_module.process_memory_mb
    readings = iter([{"rss": 100.0, "cgroup": 150.0}, {"rss": 101.0}, {"rss": 102.0}, {"rss": 103.5}])
    monkeypatch.setattr(capture_module, "process_memory_mb", lambda: next(readings))

    def capture_renderer(camera, mode, name, spp):
        """Stand in for one renderer capture; the real one adds a `<renderer>_rendered` mark after validation."""
        yield

    monkeypatch.setattr(factory, "_capture_renderer_steps", capture_renderer)
    list(factory.capture_pair_steps(5, "/SensorCamera"))
    assert list(factory.last_memory_mb) == ["realtime_begin", "realtime_png", "pathtraced_begin", "pathtraced_png"]
    assert factory.last_memory_mb["realtime_begin"] == {"rss": 100.0, "cgroup": 150.0}
    assert factory.last_memory_mb["pathtraced_png"] == {"rss": 103.5}
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("capture memory:")]
    assert lines[0] == "capture memory: frame 5 realtime_begin rss=100.0 cgroup=150.0 MiB"
    assert len(lines) == 4
    # The real reading names at least the resident set on Linux and never raises.
    real = real_reader()
    assert isinstance(real, dict) and all(isinstance(value, float) for value in real.values())
    assert real.get("rss", 1.0) > 0

def test_transition_uses_original_episode_even_after_simulator_auto_reset(tmp_path):
    """Keep transition identity tied to the captured episode rather than the next auto-reset episode."""
    capture = object.__new__(Group2Capture)
    capture.manual_storage = None
    capture.output = tmp_path
    frame = {"frame_id": 7, "episode_id": 2, "control_step": 99}
    row = {"episode_id": 2, "step": 100, "termination_reason": "success"}
    capture.record_transition(frame, action=[[.1, 0, 0, 0, 0, 0]], telemetry=row)
    saved = json.loads((tmp_path / "transitions.jsonl").read_text())
    assert saved["frame_id"] == 7 and saved["control_step"] == 99
    assert saved["episode_id"] == saved["next_telemetry"]["episode_id"] == 2
    assert saved["next_telemetry"]["step"] == 100

def test_pair_ids_span_episodes_and_failure_is_not_committed(tmp_path, monkeypatch):
    """Preserve cross-episode frame IDs and the last successful pair when later capture fails."""
    class Camera:
        def __init__(self, prim):
            """Provide a minimal camera object without native USD construction."""
            pass
        def GetPrim(self):
            """Return the stand-in camera prim."""
            return self
        def GetFocalLengthAttr(self):
            """Supply a readable camera calibration attribute."""
            return SimpleNamespace(Get=lambda: 24.)
        def GetProjectionAttr(self):
            return SimpleNamespace(Get=lambda: "perspective")
        GetHorizontalApertureAttr = GetFocalLengthAttr
        GetVerticalApertureAttr = GetFocalLengthAttr
        def GetClippingRangeAttr(self):
            """Supply the near/far clipping calibration values."""
            return SimpleNamespace(Get=lambda: (.1, 1000.))
    monkeypatch.setattr(capture_module, "hide_flight_guides", lambda stage: nullcontext())
    capture = object.__new__(Group2Capture)
    capture.schema_reference = capture_module._verified_schema_path()
    capture.manual_storage = None
    capture.output, capture.next_frame_id = tmp_path, 0
    capture.settings = SimpleNamespace(get=lambda key: "RaytracedLighting")
    capture.storage = Group2Storage(tmp_path / "images", save_mode=1)
    capture.scene, capture.camera_path = {"mission_origin_m": [0, 0, 0], "visual_target_center_m": [0, 0, 0]}, "/InspectorCamera"
    capture.viewport = SimpleNamespace(stage=SimpleNamespace(GetPrimAtPath=lambda path: path))
    capture._freeze_physics = lambda: nullcontext(SimpleNamespace(
        physical_snapshot={"pose": [[35, 0, 0, 0, 0, 0, 1]]}, refresh_overview_steps=lambda: iter(()),
    ))
    capture.sensor_camera = SimpleNamespace(camera=Camera(None), sync_from_body_pose=lambda pose: np.eye(4).tolist(),
                                           camera_in_body=np.eye(4))
    capture.sensor_viewport = SimpleNamespace(updates_enabled=False)
    capture.app = SimpleNamespace(update=lambda: None, next_update_async=lambda: asyncio.sleep(0))
    def take(**options):
        """Select the public synchronous capture entry for this test case."""
        return capture.capture(**options)
    calls = []
    def pair(number, path):
        """Yield before writing the paired fixture artifacts and record each frame ID."""
        yield
        calls.append((number, path))
        capture.factory.last_render_s = {"realtime": .5, "pathtraced": 4. + number}
        for renderer in ("rt", "pt"):
            path = Path(capture.factory.output_dir) / f"rgb_{renderer}_{number:04d}.png"
            path.write_bytes(b"validated RGB")
            path.chmod(0o600)
    capture.factory = SimpleNamespace(output_dir=str(tmp_path), initialize=lambda path: None,
                                      capture_pair_steps=pair, width=2464, height=2056, realtime_renderer="RaytracedLighting",
                                      pathtraced_renderer="PathTracing", pathtracing_spp=128)
    frames = []
    for episode in (1, 2):
        capture.begin_episode(episode=episode, seed=episode+10)
        frame = take(episode=episode, seed=episode+10, step=0, dt_s=.1, true_state=state())
        frames.append(frame)
        if episode == 1:
            capture.end_episode()
    assert [f["frame_id"] for f in frames] == [0, 1]
    assert [f["episode_id"] for f in frames] == [1, 2]
    assert [c[0] for c in calls] == [0, 1]
    import csv
    csv_file = next((tmp_path / "images").rglob("flight_data.csv"))
    with csv_file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and rows[0]['x'] == '35.0'
    assert json.loads(rows[0]['cameras'])[capture.camera_path]['intrinsics']['projection'] == 'perspective'
    assert json.loads(rows[0]['resolution']) == [2464, 2056]
    assert json.loads(rows[0]['controls'])['same_camera'] is True
    assert rows[0]['group2_contract_scope'] == 'continuous_flight_rgb_camera_and_pair_subset'
    # H.4: per-frame render cost rides in frame.json/frames.jsonl only; the Group 2 CSV columns are unchanged.
    assert tuple(rows[0]) == CSV_COLUMNS
    assert [f["render_cost"]["pathtraced_s"] for f in frames] == [4., 5.]
    assert frames[0]["render_cost"]["samples_per_pixel"] == 128 and frames[0]["render_cost"]["resolution"] == [2464, 2056]
    saved = [json.loads(line) for line in (tmp_path / "frames.jsonl").read_text().splitlines()]
    assert [s["render_cost"]["realtime_s"] for s in saved] == [.5, .5]
    # Memory marks: the outer flow brackets the pair; a fake factory without marks of its own contributes none.
    assert list(frames[0]["process_memory_mb"]) == ["pair_begin", "guard_released"]
    assert set(saved[0]["process_memory_mb"]["pair_begin"]) >= {"rss"}
    def fail(*args):
        """Inject a capture failure before any pair can be published."""
        raise RuntimeError("capture rejected")
    capture.factory.capture_pair_steps = fail
    with pytest.raises(RuntimeError, match="capture rejected"):
        take(episode=2, seed=12, step=1, dt_s=.1, true_state=state())
    assert capture.next_frame_id == 2
    assert len((tmp_path / "frames.jsonl").read_text().splitlines()) == 2
    failed = json.loads((tmp_path / "failed_0002.json").read_text())
    assert failed["freeze_check"] == "failed_or_incomplete"
    assert list(failed["process_memory_mb"]) == ["pair_begin"]
    assert read_latest(capture.storage.root)["record"]["frame_id"] == 1
    capture.storage.close()


@pytest.mark.parametrize("failure", ["pending", "close", "readback", "missing_png", "wrong_size"])
def test_png_wait_failure_and_cancellation_are_bounded(tmp_path, monkeypatch, failure):
    """Bound both capture waits, cancel pending readback and reject unreadable or wrong-size output."""
    path = tmp_path / "image.png"

    class Future:
        """Simulate the readback future independently of a real event loop or GPU."""

        cancelled = False

        def done(self):
            """Leave only the timeout/cancellation scenarios pending."""
            return failure not in ("pending", "close")

        def result(self):
            """Propagate an explicit GPU readback failure."""
            if failure == "readback":
                raise RuntimeError("readback failed")

        def cancel(self):
            """Record cancellation of unfinished readback."""
            self.cancelled = True

    future = Future()
    monkeypatch.setattr(capture_module.asyncio, "ensure_future", lambda value: future)
    monkeypatch.setattr(capture_module, "CAPTURE_MAX_UPDATES", 3)
    ticks = iter((0., 31.))
    monkeypatch.setattr(capture_module.time, "monotonic", lambda: next(ticks))

    def request_capture(viewport, destination):
        """Return a fake readback handle and optionally save one deliberately wrong-size image."""
        assert destination == str(path)
        if failure == "wrong_size":
            from PIL import Image
            Image.new("RGB", (1, 1)).save(path)
        return SimpleNamespace(wait_for_result=lambda: None)

    steps = capture_module._write_viewport_png_steps(None, path, (2, 3), request_capture)
    if failure == "close":
        next(steps)
        steps.close()
    else:
        error, message = {
            "pending": (TimeoutError, "capture did not complete"),
            "readback": (RuntimeError, "readback failed"),
            "missing_png": (TimeoutError, "PNG writer did not finish"),
            "wrong_size": (RuntimeError, "Incorrect capture dimensions"),
        }[failure]
        with pytest.raises(error, match=message):
            list(steps)
    assert future.cancelled == (failure in ("pending", "close"))


@pytest.fixture
def capture_rig(tmp_path, monkeypatch):
    """Assemble a single capture with actual storage and traceable camera/physics doubles."""
    events = []
    capture = object.__new__(Group2Capture)
    capture.schema_reference = capture_module._verified_schema_path()
    capture.manual_storage = None
    capture.output, capture.next_frame_id = tmp_path, 0
    capture.settings = SimpleNamespace(get=lambda key: "RaytracedLighting")
    capture.scene = {"mission_origin_m": [10, -3, 2], "visual_target_center_m": [10, -3, 2]}
    capture.camera_path = "/InspectorCamera"
    capture.viewport = SimpleNamespace(stage=object())
    capture.sensor_viewport = SimpleNamespace(updates_enabled=False)
    capture.storage = Group2Storage(tmp_path / "images")
    pose = [45, -3, 2, 0, 0, 0, 1]
    options = {"failure": None}

    @contextmanager
    def freeze():
        """Trace the physics guard and optionally reject drift on guard exit."""
        events.append("freeze")
        try:
            yield SimpleNamespace(physical_snapshot={"pose": [pose]}, refresh_overview_steps=restore_overview)
        finally:
            events.append("guard_exit")
            if options["failure"] == "guard":
                raise RuntimeError("physical drift")

    @contextmanager
    def hide(stage):
        """Trace guide restoration before the outer physics guard exits."""
        events.append("hide")
        try:
            yield
        finally:
            events.append("restore_guides")

    def synchronize(body_pose):
        """Record the camera pose sync before rendering either image."""
        events.append("sync_camera")
        assert body_pose == pose
        return np.eye(4).tolist()

    camera = SimpleNamespace(
        GetProjectionAttr=lambda: SimpleNamespace(Get=lambda: "perspective"),
        GetFocalLengthAttr=lambda: SimpleNamespace(Get=lambda: 24.),
        GetHorizontalApertureAttr=lambda: SimpleNamespace(Get=lambda: 36.),
        GetVerticalApertureAttr=lambda: SimpleNamespace(Get=lambda: 24.),
        GetClippingRangeAttr=lambda: SimpleNamespace(Get=lambda: (.1, 1000.)),
    )
    capture.sensor_camera = SimpleNamespace(
        camera=camera, camera_in_body=np.eye(4), sync_from_body_pose=synchronize,
    )
    capture._freeze_physics = freeze
    monkeypatch.setattr(capture_module, "hide_flight_guides", hide)

    def restore_overview(*args):
        """Render the restored overview before physics may resume."""
        assert events[-1] == "restore_guides"
        events.append("restore_overview")
        yield


    def initialize(camera_path):
        """Trace Factory binding to the intended Inspector camera."""
        events.append("initialize_factory")
        assert camera_path == capture.camera_path

    def render_pair(frame_id, camera_path):
        """Yield between two placeholder writes while requiring sensor updates to be enabled."""
        for renderer in ("rt", "pt"):
            assert capture.sensor_viewport.updates_enabled
            events.append(renderer)
            yield
            if renderer == "pt" and options["failure"] == "renderer":
                raise RuntimeError("renderer failed")
            path = Path(capture.factory.output_dir) / f"rgb_{renderer}_{frame_id:04d}.png"
            path.write_bytes(b"validated fixture")

    capture.factory = SimpleNamespace(initialize=initialize, capture_pair_steps=render_pair, output_dir="",
                                      width=2464, height=2056, realtime_renderer="RaytracedLighting",
                                      pathtraced_renderer="PathTracing", pathtracing_spp=128)

    def update():
        """Trace app updates and optionally inject a driver failure into the suspended generator."""
        events.append("update")
        if options["failure"] == "update":
            raise RuntimeError("update failed")

    capture.app = SimpleNamespace(update=update)
    original_commit = capture.storage.commit_pair

    def commit(record, **images):
        """Require guard restoration before publication and optionally fail at the storage boundary."""
        assert events[-4:] == ["restore_guides", "restore_overview", "update", "guard_exit"]
        events.append("commit")
        if options["failure"] == "commit":
            raise RuntimeError("commit failed")
        return original_commit(record, **images)

    monkeypatch.setattr(capture.storage, "commit_pair", commit)
    capture.begin_episode(episode=1, seed=42)
    yield SimpleNamespace(capture=capture, events=events, pose=pose, options=options)
    capture.storage.close()


@pytest.mark.parametrize("failure", [None, "renderer", "guard"])
def test_manual_pair_uses_the_same_physics_guard_without_auto_archive(capture_rig, tmp_path, failure):
    rig = capture_rig
    rig.capture.manual_root = tmp_path / "manual_capture"
    rig.options["failure"] = failure
    kwargs = dict(episode=1, seed=42, step=100, dt_s=.1, true_state=state(), phase="hover",
                  manual=True, context={"run_id": "flight-a", "telemetry": "../metrics/telemetry.csv"})
    if failure:
        with pytest.raises(RuntimeError):
            rig.capture.capture(**kwargs)
        assert not (rig.capture.manual_root / "latest.json").exists()
    else:
        photo = rig.capture.capture(**kwargs)
        assert photo["freeze_check"] == "passed" and photo["phase"] == "hover"
        assert photo["body_world_pose_xyzw_gt"] == rig.pose
        assert photo["flight_context"]["run_id"] == "flight-a"
        assert photo["run_id"] == rig.capture.output.name
        assert rig.events.index("rt") < rig.events.index("pt") < rig.events.index("guard_exit")
        assert read_latest(rig.capture.manual_root)["record"]["capture_id"] == photo["capture_id"]
        assert read_latest(rig.capture.storage.root) is None
    rig.capture.manual_storage.close()


@pytest.mark.parametrize("failure", [None, "position", "attitude", "renderer", "update", "guard", "commit"])
def test_shared_capture_flow_retains_order_and_failure_records(capture_rig, failure):
    """Keep the freeze/render/restore/publish order, unchanged IDs and partial-result semantics in both drivers."""
    rig = capture_rig
    capture = rig.capture
    rig.options["failure"] = failure
    if failure == "position":
        rig.pose[0] += 1
    elif failure == "attitude":
        rig.pose[3:] = [0, 0, 1, 0]
    kwargs = dict(episode=1, seed=42, step=100, dt_s=.1, true_state=state(), phase="abort")

    def take():
        """Run the actual shared capture generator through the chosen public entry point."""
        return capture.capture(**kwargs)

    if failure is None:
        record = take()
        assert record["freeze_check"] == "passed"
        assert record['group2_schema_reference'] == capture.schema_reference
        assert record['group2_schema_sha256'] == capture_module.GROUP2_SCHEMA_SHA256
        assert record["control_step"] == 100 and record["sim_time_s"] == 10
        assert record["phase"] == "abort"
        assert record["body_world_pose_xyzw_gt"] == rig.pose
        assert capture.next_frame_id == 1
        assert rig.events == [
            "freeze", "hide", "sync_camera", "initialize_factory", "rt", "update", "pt", "update",
            "restore_guides", "restore_overview", "update", "guard_exit", "commit",
        ]
    else:
        with pytest.raises(RuntimeError):
            take()
        assert capture.next_frame_id == 0
        assert not (capture.output / "frames.jsonl").exists()
        record = json.loads((capture.output / "failed_0000.json").read_text())
        assert record["capture_status"] == "failed"
        assert record["freeze_check"] == ("passed" if failure == "commit" else "failed_or_incomplete")
        assert ("commit" in rig.events) == (failure == "commit")
    assert not capture.sensor_viewport.updates_enabled


@pytest.mark.parametrize("failure", [None, "widget", "camera", "storage"])
def test_close_attempts_each_owned_resource(capture_rig, failure):
    """Release camera/storage even after widget destruction fails, while retaining successful-release markers."""
    capture = capture_rig.capture
    events = []

    def release(name):
        """Record release order and inject one selected failure."""
        events.append(name)
        if failure == name:
            raise RuntimeError(name)

    capture.sensor_widget = SimpleNamespace(destroy=lambda: release("widget"))
    capture.sensor_camera = SimpleNamespace(close=lambda: release("camera"))
    storage = capture.storage
    capture.storage = SimpleNamespace(close=lambda: release("storage"))
    try:
        if failure is None:
            capture.close()
        else:
            with pytest.raises(RuntimeError, match=failure):
                capture.close()
        assert events == ["widget", "camera", "storage"]
        assert (capture.sensor_widget is None) == (failure != "widget")
        assert (capture.sensor_camera is None) == (failure != "camera")
    finally:
        capture.storage = storage


@pytest.mark.parametrize("failure", [None, "camera", "widget", "product", "factory", "storage"])
def test_initialization_closes_only_acquired_resources(tmp_path, monkeypatch, failure):
    """Exercise lazy native initialization with doubles and release every resource acquired before a failure."""
    events = []
    viewport = SimpleNamespace(stage=object(), usd_context_name="scene", render_product_path="/Overview")
    module_names = [
        "carb", "omni", "omni.kit", "omni.kit.app", "omni.kit.viewport", "omni.kit.viewport.utility",
        "omni.kit.widget", "omni.kit.widget.viewport", "omni.timeline",
    ]
    modules = {name: ModuleType(name) for name in module_names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, attribute = name.rsplit(".", 1)
            setattr(modules[parent], attribute, module)
    modules["carb"].settings = SimpleNamespace(get_settings=lambda: Settings())
    modules["omni.kit.app"].get_app = lambda: SimpleNamespace(update=lambda: None)
    modules["omni.timeline"].get_timeline_interface = lambda: object()
    modules["omni.kit.viewport.utility"].get_active_viewport = lambda: viewport
    modules["omni.kit.viewport.utility"].capture_viewport_to_file = lambda *args: None

    class Camera:
        """Track acquisition, initial pose binding and release of the sensor camera."""

        path = "/SensorCamera"

        def __init__(self, stage, scene):
            """Fail before camera acquisition only in the designated constructor case."""
            events.append("create_camera")
            if failure == "camera":
                raise RuntimeError("camera")

        def sync_from_body_pose(self, pose):
            """Require the initial physical snapshot rather than a fabricated camera location."""
            assert pose == [35, 0, 0, 0, 0, 0, 1]
            events.append("sync_camera")

        def validate_rendered_view(self, view):
            """Provide the validator callback; initialization must not start rendering."""
            pytest.fail("unexpected render during setup")

        def close(self):
            """Record release of the acquired camera."""
            events.append("close_camera")

    class Widget:
        """Expose either an independent product or a deliberately invalid shared one."""

        def __init__(self, **kwargs):
            """Record requested hidden viewport settings before returning a render product."""
            events.append("create_widget")
            assert kwargs["visible"] is False and kwargs["resolution"] == (12, 8)
            if failure == "widget":
                raise RuntimeError("widget")
            product = "/Overview" if failure == "product" else "/Sensor"
            self.viewport_api = SimpleNamespace(render_product_path=product)

        def destroy(self):
            """Record destruction of the acquired widget."""
            events.append("destroy_widget")

    class Factory:
        """Accept only the existing paired-RGB renderer configuration."""

        def __init__(self, config):
            """Check configuration without starting a dataset pipeline or second simulator."""
            events.append("create_factory")
            assert config["dataset"] == {"sensors": {}}
            assert config["camera"]["resolution"] == {"width": 12, "height": 8}
            assert config["renderer"] == {"mode": "counterfactual", "pathtraced": {"samples_per_pixel": 128}}
            if failure == "factory":
                raise RuntimeError("factory")

    @contextmanager
    def freeze(self):
        """Trace setup/cleanup boundaries without using native physics."""
        events.append("freeze")
        try:
            yield SimpleNamespace(physical_snapshot={"pose": [[35, 0, 0, 0, 0, 0, 1]]})
        finally:
            events.append("unfreeze")

    def storage(root, **kwargs):
        """Check cadence configuration and emulate storage acquisition or failure."""
        events.append("create_storage")
        assert kwargs["cadence_steps"] == 100
        if failure == "storage":
            raise RuntimeError("storage")
        return SimpleNamespace(close=lambda: events.append("close_storage"))

    modules["omni.kit.widget.viewport"].ViewportWidget = Widget
    monkeypatch.setattr(capture_module, "CaptureCamera", Camera)
    monkeypatch.setattr(capture_module, "load_verified_factory_class", lambda root: Factory)
    monkeypatch.setattr(capture_module, "Group2Storage", storage)
    monkeypatch.setattr(Group2Capture, "_freeze_physics", freeze)
    kwargs = dict(factory_root="unused", out_dir=tmp_path, scene_metadata={}, snapshot=lambda: {},
                  storage_root=tmp_path / "images", resolution=(12, 8), cadence_steps=100)
    if failure is None:
        capture = Group2Capture(**kwargs)
        assert capture.sensor_viewport.lock_to_render_result
        assert capture.sensor_viewport.updates_enabled is False
        capture.close()
    else:
        with pytest.raises(RuntimeError):
            Group2Capture(**kwargs)
    assert events.count("close_camera") == int(failure != "camera")
    assert events.count("destroy_widget") == int(failure not in ("camera", "widget"))
    assert events.count("close_storage") == int(failure is None)
    if failure not in ("camera", "widget"):
        assert events.index("destroy_widget") < events.index("close_camera")
