"""Simulation adapter contracts using native-API doubles; no live Isaac or RGB rendering."""

from autonomous.controllers import ppo_controller as ppo
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import TargetRelativeState
from interface.isaac import isaac_simulation_adapter as runner
from interface.isaac.isaac_policy import isaac_ppo, isaac_scripted
from launchers import run_autonomous as launcher
from pathlib import Path
from contextlib import nullcontext
from tests.helpers import checkpoint_bundle, native_environment_config_builder, perception_gate_spec
from types import ModuleType, SimpleNamespace
import asyncio
import json
import numpy as np
import pytest
import sys


@pytest.mark.parametrize('explicit_manual', [False, True])
@pytest.mark.parametrize('option,primary', [('A', 'optionA'), ('B', 'optionB'), ('both', 'optionA')])
def test_manual_photo_initializes_camera_on_demand_with_automatic_capture_off(
        tmp_path, monkeypatch, explicit_manual, option, primary):
    """A click uses the current pre-action state and never enables cadence capture or another runtime."""
    from autonomous.evaluation.artifact_io import read_json
    from interface.flight_control import FlightControl
    from interface.group2 import group2_capture
    from tests.helpers import state

    args = launcher.build_parser().parse_args(['--group2-option', option])
    monkeypatch.delenv('JWST_OUTPUT_ROOT', raising=False)
    if explicit_manual:
        monkeypatch.setenv('GROUP2_MANUAL_STORAGE_ROOT', str(tmp_path / 'explicit_manual'))
    args.run_id, args.out_dir, args.backend = "photo-run", str(tmp_path / "metrics"), "test"
    config = runner.prepare_run_arguments(args)
    config["capture"]["enabled"] = False
    args.group2_factory_root = ""
    cfg = SimpleNamespace(mission=FreeFlyerConfig(), sim=SimpleNamespace(render_interval=5))
    current = state()
    environment = SimpleNamespace(mission_cfg=cfg.mission, step_dt=.1, device="cpu",
                                  get_scene_metadata=lambda: {}, get_true_state=lambda: current,
                                  flight_state=lambda: {"phase": "inspect"},
                                  get_capture_snapshot=lambda: {}, close=lambda: None)
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnv=lambda **kwargs: environment,
                                        build_environment_config=lambda *args: cfg))
    monkeypatch.setattr(runner, "select_overview_camera", lambda *args: object())
    monkeypatch.setattr(runner, "_create_manual_controls", lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(runner, "_create_solar_scene", lambda *args: None)
    monkeypatch.setattr(runner, "_warmup_overview", lambda *args: True)
    monkeypatch.setattr(isaac_scripted, "create_controller", lambda *args: (object(), {}))
    constructed, captured = [], []

    class Capture:
        def __init__(self, **kwargs):
            constructed.append(kwargs)
            assert kwargs["automatic_enabled"] is False
            self.output, self.storage = tmp_path / "metadata", None
        def begin_episode(self, **kwargs): pass
        def end_episode(self, **kwargs): pass
        def close(self): pass
        def capture(self, **kwargs):
            assert kwargs["manual"] and kwargs["true_state"] is current
            captured.append(kwargs)
            return {"capture_id": "20261002_153045_27", "captured_at": "2026-10-02T15:30:45-04:00",
                    "episode_id": kwargs["episode"], "control_step": kwargs["step"],
                    "sim_time_s": kwargs["step"] * kwargs["dt_s"], "realtime_rgb": "rt.png", "pathtraced_rgb": "pt.png"}

    monkeypatch.setattr(group2_capture, "Group2Capture", Capture)
    def flight(args, environment, controller, recorder, *, control, on_episode_start, on_step_start,
               on_episode_end, **kwargs):
        assert on_episode_start(1, 5)
        on_step_start(1, 5, 12)
        assert constructed == []
        FlightControl.request(control.path.parent, "take_photo")
        on_step_start(1, 5, 13)
        on_step_start(1, 5, 100)  # An automatic cadence boundary must still produce no photo.
        assert len(captured) == 1 and captured[0]["step"] == 13
        assert captured[0]["context"]["control_mode"] == "automatic"
        assert read_json(control.path.parent / "capture_status.json")["last_photo"]["control_step"] == 13
        on_episode_end(True)
        return recorder.finish(state="completed")
    monkeypatch.setattr(runner, "run_inspection", flight)
    runner.run_isaac_simulation(args, run_config=config)
    assert len(constructed) == 1
    expected = tmp_path / ('explicit_manual' if explicit_manual else f'group2/{primary}/manual_capture/photo-run')
    assert constructed[0]["manual_root"] == expected
    assert constructed[0]["source_flight_id"] == 'photo-run'
    assert constructed[0]['delivery_option'] == ('both' if option == 'both' else primary)
    assert constructed[0]['semantic_gt'] is (option != 'A')
    assert not (tmp_path / 'group2').exists()  # The mock does not allocate any delivery storage.
    assert not (tmp_path / "auto_capture").exists()


@pytest.mark.parametrize('option,primary', [('A', 'optionA'), ('B', 'optionB'), ('both', 'optionA')])
def test_explicit_managed_auto_root_selects_its_manual_sibling(tmp_path, monkeypatch, option, primary):
    from interface.group2 import group2_capture

    automatic = tmp_path / 'custom/group2' / primary / 'auto_capture/selected-flight'
    args = launcher.build_parser().parse_args(['--group2-option', option, '--group2-storage-root', str(automatic)])
    args.run_id, args.out_dir = 'selected-flight', str(tmp_path / 'other/metrics')
    config = runner.prepare_run_arguments(args)
    args.scene_metadata, args.runtime_metadata = {}, {}
    monkeypatch.delenv('GROUP2_MANUAL_STORAGE_ROOT', raising=False)
    runner._configure_output_paths(args)
    captured = []

    def capture(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(output=automatic, storage=SimpleNamespace(root=automatic))

    monkeypatch.setattr(group2_capture, 'Group2Capture', capture)
    runner._create_group2_capture(SimpleNamespace(get_capture_snapshot=lambda: {}), args, config, automatic=False)
    assert captured[0]['storage_root'] == str(automatic)
    assert captured[0]['manual_root'] == automatic.parent.parent / 'manual_capture/selected-flight'
    assert captured[0]['delivery_option'] == ('both' if option == 'both' else primary)
    assert not automatic.exists() and not captured[0]['manual_root'].exists()


@pytest.mark.parametrize('source', ['legacy_flag', 'legacy_json', 'explicit_option', 'set_option'])
def test_legacy_gt_custom_root_keeps_its_contract_but_explicit_both_requires_pairable_layout(
        tmp_path, monkeypatch, source):
    from interface.group2 import group2_capture
    from interface.group2.group2_storage import Group2Storage
    from interface.run_config import apply_to_args

    flags = ['--group2-storage-root', str(tmp_path / 'custom-images')]
    if source == 'legacy_flag':
        flags += ['--capture-semantic-gt']
    elif source == 'explicit_option':
        flags += ['--group2-option', 'both']
    elif source == 'set_option':
        flags += ['--capture-semantic-gt', '--set', 'capture.option="both"']
    args = launcher.build_parser().parse_args(flags)
    args.run_id, args.out_dir = 'legacy-photo', str(tmp_path / 'metrics')
    config = apply_to_args(args, raw_config={'capture': {'semantic_gt': True}} if source == 'legacy_json' else None)
    args.scene_metadata, args.runtime_metadata = {}, {}
    monkeypatch.delenv('GROUP2_MANUAL_STORAGE_ROOT', raising=False)
    runner._configure_output_paths(args)
    received = []

    def capture(**kwargs):
        received.append(kwargs)
        storage = Group2Storage(kwargs['storage_root'], delivery_option=kwargs['delivery_option'])
        return SimpleNamespace(output=storage.root, storage=storage, close=storage.close)

    monkeypatch.setattr(group2_capture, 'Group2Capture', capture)
    environment = SimpleNamespace(get_capture_snapshot=lambda: {})
    if source in {'legacy_flag', 'legacy_json'}:
        capture = runner._create_group2_capture(environment, args, config, automatic=False)
        try:
            assert capture.storage.delivery_option is None
            assert received[0]['semantic_gt'] is True and received[0]['delivery_option'] is None
            assert received[0]['manual_root'] == tmp_path / 'manual_capture'
        finally:
            capture.close()
    else:
        with pytest.raises(ValueError, match='Both deliveries require'):
            runner._create_group2_capture(environment, args, config, automatic=False)
        assert received[0]['delivery_option'] == 'both'
    assert not (tmp_path / 'group2').exists()


@pytest.mark.parametrize('cancel', [False,True])
def test_runner_warmup_freezes_physics_and_publishes_readiness(monkeypatch,cancel):
    import sys
    from types import ModuleType
    from tests.helpers import Timeline, Viewport, Settings
    from interface.isaac.isaac_simulation_adapter import _warmup_overview
    # Overview readiness must work without loading the optional Factory adapter.
    monkeypatch.setitem(sys.modules, 'interface.group2.group2_capture', None)
    loop=asyncio.new_event_loop();asyncio.set_event_loop(loop)
    timeline,view,settings=Timeline(),Viewport(),Settings()
    updates=[]
    def update():
        assert not timeline.is_playing() and not timeline.is_auto_updating()
        assert view.updates_enabled
        updates.append(1);loop.run_until_complete(asyncio.sleep(0))
    modules={name:ModuleType(name) for name in ('omni','omni.kit','omni.kit.app','omni.timeline','carb')}
    modules['omni'].kit=modules['omni.kit'];modules['omni.kit'].app=modules['omni.kit.app']
    modules['omni'].timeline=modules['omni.timeline']
    modules['omni.kit.app'].get_app=lambda:SimpleNamespace(update=update)
    modules['omni.timeline'].get_timeline_interface=lambda:timeline
    modules['carb'].settings=SimpleNamespace(get_settings=lambda:settings)
    for name,module in modules.items():monkeypatch.setitem(sys.modules,name,module)
    states=[]
    environment=SimpleNamespace(get_capture_snapshot=lambda:{'pose':[1,2,3],'physics_step':7})
    recorder=SimpleNamespace(update_runtime=lambda **kw:states.append(kw))
    control=SimpleNamespace(command=lambda:'stop' if cancel else 'pause')
    try:
        ready=_warmup_overview(view,environment,recorder,control)
        assert ready is not cancel
        assert states[0]['viewport_ready'] is False
        assert states[-1]['viewport_ready'] is not cancel
        assert states[-1]['viewport_state'] == ('stopped' if cancel else 'ready')
        assert timeline.is_playing() and timeline.is_auto_updating()
        loop.run_until_complete(asyncio.sleep(0))
    finally:loop.close();asyncio.set_event_loop(None)


@pytest.mark.parametrize("capture_enabled, capture_failure", [
    (False, None), (True, None), (True, RuntimeError), (True, asyncio.CancelledError),
])
@pytest.mark.parametrize("overview_state", ["unavailable", "ready", "stopped"])
@pytest.mark.parametrize("solar_enabled", [False, True])
def test_runner_ppo_keeps_episode_capture_and_transition_order(
    tmp_path, monkeypatch, capture_enabled, capture_failure, overview_state, solar_enabled,
):
    """The worker retains policy inputs and the pre-action image / next-state relationship."""
    path = checkpoint_bundle(tmp_path)
    events = []
    solar_times, solar_closed = [], []
    solar = SimpleNamespace(update=solar_times.append, metadata=lambda: {"clock": "1:1"})
    monkeypatch.setattr(runner, "_create_solar_scene", lambda metadata: solar if solar_enabled else None)
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_solar_overview", SimpleNamespace(
        SolarOverview=lambda *args: SimpleNamespace(close=lambda: solar_closed.append(True)),
    ))
    monkeypatch.setitem(sys.modules, "isaaclab_rl.rsl_rl",
                        SimpleNamespace(RslRlVecEnvWrapper=lambda environment, **kwargs: environment))
    class Array(np.ndarray):
        def detach(self): return self
        def cpu(self): return self
    class Environment:
        device, num_envs, step_dt, sim = "cpu", 1, .1, None
        def __init__(self, cfg): self.mission_cfg = cfg.mission
        def get_scene_metadata(self): return {"visual_target_center_m": [0, 0, 0], "mission_origin_m": [0, 0, 0]}
        def reset(self, seed): self.step_count = 0; return {"policy": np.zeros((1, 18))}, {}
        def set_abort_trigger_step(self, step): pass
        def get_capture_snapshot(self): return {}
        def get_true_state(self):
            return TargetRelativeState(np.array([[35., 0, 0]]), np.array([[0., 0, 0, 1]]), np.zeros((1, 3)), np.zeros((1, 3)))
        def get_controller_inputs(self, observation):
            return {"observation": observation["policy"], "navigation_goal": np.array([[1., 0, 0]]),
                    "pointing_direction": np.array([[-1., 0, 0]]), "inspection_enabled": np.array([False])}
        def step(self, action):
            events.append("physics")
            np.testing.assert_allclose(action, .25)
            self.step_count += 1
            return {"policy": np.zeros((1, 18))}, 0, np.array([False]), np.array([self.step_count == 2]), {}
        def flight_state(self): return {"phase": "inspect"}
        def note_runtime_failure(self, reason): return {"phase": "inspect", "safety_failed": True}
        def get_last_telemetry(self): return {"step": self.step_count}
        def close(self): events.append("env_close")
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnv=Environment,
                                        build_environment_config=native_environment_config_builder(cfg_factory)))
    class Controller:
        def __init__(self, env, checkpoint, *, mission_cfg):
            assert mission_cfg is env.mission_cfg
            assert Path(checkpoint) == path.resolve()
            self.metadata = {"checkpoint": str(checkpoint), "uses_navigation_goal": False}
        def reset(self): events.append("reset")
        def act(self, observation, **hints):
            events.append("action")
            assert observation.shape == (1, 18)
            assert hints.keys() == {"navigation_goal", "pointing_direction", "inspection_enabled"}
            assert observation[0, 0] == 0.  # The supplied observation survives both capture settings.
            return np.full((1, 6), .25).view(Array)
    monkeypatch.setattr(ppo, "PPOFlightController", Controller)
    class Capture:
        def __init__(self, **kwargs): self.output = tmp_path; self.storage = SimpleNamespace(root=tmp_path)
        def begin_episode(self, **kwargs): events.append("begin")
        def capture(self, **kwargs):
            events.append("capture")
            if solar_enabled:
                assert solar_times[-1] == pytest.approx(kwargs["step"] * kwargs["dt_s"])
            if capture_failure is not None:
                raise capture_failure("capture failed")
            return {"frame_id": kwargs["step"]}
        def record_transition(self, frame, *, action, telemetry):
            events.append("transition")
            assert telemetry["step"] == frame["frame_id"] + 1
        def end_episode(self, **kwargs): events.append("end")
        def close(self): events.append("capture_close")
    from interface.group2 import group2_capture
    monkeypatch.setattr(group2_capture, "Group2Capture", Capture)
    viewport = None if overview_state == "unavailable" else SimpleNamespace(camera_path="/Overview")
    monkeypatch.setattr(runner, "select_overview_camera", lambda metadata: viewport)
    warmup_calls = []

    def warmup(*args):
        """Provide a controlled synchronous first-frame outcome; display mechanics are tested separately."""
        warmup_calls.append("sync")
        return overview_state == "ready"

    monkeypatch.setattr(runner, "_warmup_overview", warmup)
    from interface.isaac import isaac_camera_display
    from autonomous.environment import flight_loop
    monkeypatch.setattr(flight_loop, "build_telemetry_row", lambda row, **kwargs: row)
    # This test isolates controller/capture/physics ordering; recorder persistence
    # is exercised separately with full telemetry rows in test_web_runtime.py.
    class Recorder:
        state, closed = "running", False
        def __init__(self, args, cfg): self.args=args; self.rows=[]; self.summaries=[]
        def begin_episode(self): pass
        def append(self, row): self.rows.append(row)
        def end_episode(self, **kwargs): self.summaries.append({"duration_s": .2, "termination_reason": "timeout"})
        def note_runtime_failure(self, reason, *, recovery=None):
            assert reason == "capture failed" and recovery == {"phase": "inspect", "safety_failed": True}
        def finish(self, **kwargs):
            self.closed = True
            if kwargs["state"] == "failed":
                assert kwargs["error"] == "capture failed"
                events.append("record_failed")
            return {"rows": self.rows, "runtime": self.args.runtime_metadata}
    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    args = launcher.build_parser().parse_args(["--controller", "ppo", "--checkpoint", str(path), "--episodes", "2"])
    args.device, args.backend = "cpu", "test_double"
    args.livestream, args.group2_capture_every = 2, 1  # Exercise capture ordering on every mocked step.
    args.runtime_metadata = {"isaac_sim_version": "6.1.0.0", "isaac_lab_version": "3.0.0"}
    args.out_dir = str(tmp_path/"run")
    args.group2_factory_root = "test_factory" if capture_enabled else ""
    if capture_failure is not None and overview_state != "stopped":
        with pytest.raises(capture_failure, match="capture failed"):
            runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
        assert events == ["begin", "reset", "capture", "record_failed", "capture_close", "env_close"]
        assert solar_times == ([0.] if solar_enabled else [])
        assert solar_closed == ([True] if solar_enabled and viewport is not None else [])
        return
    result = runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    assert result["runtime"]["controller"] == "ppo"
    assert result["runtime"]["simulation_device"] == "cpu"
    assert result["runtime"]["policy_device"] == "cpu"
    assert result["runtime"]["isaac_sim_version"] == "6.1.0.0"
    assert result["runtime"]["isaac_lab_version"] == "3.0.0"
    episode = ["begin", "reset", "capture", "action", "physics", "transition", "capture", "action", "physics", "transition", "end"] if capture_enabled else ["reset", "action", "physics", "action", "physics"]
    if overview_state == "stopped":
        assert result["rows"] == []
        assert events == (["capture_close"] if capture_enabled else []) + ["env_close"]
    else:
        assert len(result["rows"]) == 4
        assert events == episode * 2 + (["capture_close"] if capture_enabled else []) + ["env_close"]
    expected_warmup = [] if overview_state == "unavailable" else ["sync"]
    assert warmup_calls == expected_warmup
    assert solar_times == (([0.] if overview_state == "stopped" else [0., .1, .2] * 2) if solar_enabled else [])
    assert solar_closed == ([True] if solar_enabled and viewport is not None else [])

def test_runner_closes_environment_if_ppo_initialization_fails(tmp_path, monkeypatch):
    path = checkpoint_bundle(tmp_path)
    closed = []
    cfg = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig())
    env = SimpleNamespace(mission_cfg=FreeFlyerConfig(), device="cpu",
                          get_scene_metadata=lambda: {}, close=lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnv=lambda **kwargs: env,
                                        build_environment_config=native_environment_config_builder(cfg)))
    def fail(*args): raise RuntimeError("invalid weights")
    monkeypatch.setattr(isaac_ppo, "create_controller", fail)
    args = launcher.build_parser().parse_args(["--controller", "ppo", "--checkpoint", str(path)])
    args.device = "cpu"
    with pytest.raises(RuntimeError, match="invalid weights"):
        runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    assert closed == [True]


@pytest.mark.parametrize("failure_stage", ["scene_metadata", "output_paths", "control_init"])
def test_early_setup_failure_closes_created_environment(tmp_path, monkeypatch, failure_stage):
    """Failures before controller creation still close the native environment exactly once."""
    closed = []

    def fail(*args, **kwargs):
        """Raise at the selected setup boundary before any episode starts."""
        raise RuntimeError(failure_stage)

    environment = SimpleNamespace(
        mission_cfg=FreeFlyerConfig(), device="cpu",
        get_scene_metadata=lambda: {}, close=lambda: closed.append("environment"),
    )
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                         mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment,
        build_environment_config=native_environment_config_builder(cfg_factory),
    ))
    if failure_stage == "scene_metadata":
        environment.get_scene_metadata = fail
    elif failure_stage == "output_paths":
        monkeypatch.setattr(runner, "_configure_output_paths", fail)
    else:
        monkeypatch.setattr(runner, "FlightControl", fail)
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path)])
    args.device = "cpu"
    with pytest.raises(RuntimeError, match=failure_stage):
        runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    assert closed == ["environment"]


@pytest.mark.parametrize("failure_stage", [
    "recorder_init", "flight", "learning_close", "panel_close", "control_close", "capture_close",
    "panel_close+control_close+capture_close",
])
@pytest.mark.parametrize("last_row", [None, {"step": 3, "manual_steps": 2, "automatic_steps": 1}])
def test_cleanup_attempts_all_created_resources(tmp_path, monkeypatch, failure_stage, last_row):
    """Keep control/capture/environment close order even if initialization, flight or an earlier close fails."""
    monkeypatch.setattr(runner, "_create_manual_controls", lambda *args, **kwargs:
                        (SimpleNamespace(status=lambda: {"manual_assisted": True}), None,
                         SimpleNamespace(close=lambda: close("panel"))))
    closed = []
    finished = []
    failures = []
    operators = []

    def close(resource):
        """Record a release attempt and fail only at the selected cleanup boundary."""
        closed.append(resource)
        if resource + "_close" in failure_stage.split("+"):
            raise RuntimeError(resource + "_close")

    class LearningHooks(runner.FlightLearningHooks):
        def close(self, *, status):
            """A dataset writer failure still releases every later native resource."""
            super().close(status=status)
            close("learning")

    monkeypatch.setattr(runner, "FlightLearningHooks", LearningHooks)

    environment = SimpleNamespace(mission_cfg=FreeFlyerConfig(), device="cpu", get_scene_metadata=lambda: {},
                                  close=lambda: close("environment"), note_runtime_failure=lambda reason:
                                  {"recovery_state": "failed", "recovery_failure": reason, "safety_failed": True})
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                         mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment,
        build_environment_config=native_environment_config_builder(cfg_factory),
    ))
    monkeypatch.setattr(runner, "FlightControl", lambda root, **options: SimpleNamespace(
        close=lambda: close("control"), publish_capture=lambda **kwargs: None, operator_status={},
        publish_operator=lambda state, **kwargs: operators.append(state)))
    monkeypatch.setattr(isaac_scripted, "create_controller", lambda *args: (object(), {}))
    monkeypatch.setattr(runner, "select_overview_camera", lambda metadata: None)
    monkeypatch.setattr(runner, "_create_group2_capture", lambda *args, **kwargs:
                        SimpleNamespace(close=lambda: close("capture")))

    class Recorder:
        closed = False
        latest = last_row

        def __init__(self, args, cfg):
            """Fail before recorder ownership is transferred when testing incomplete initialization."""
            if failure_stage == "recorder_init":
                raise RuntimeError(failure_stage)

        def finish(self, **kwargs):
            """Record final state and mark the recorder closed."""
            finished.append(kwargs)
            self.closed = True
            return {"state": kwargs["state"]}

        def note_runtime_failure(self, reason, *, recovery=None):
            failures.append((reason, recovery))

    def flight(args, environment, controller, recorder, **kwargs):
        """Exercise normal finalization or a core-loop failure after component creation."""
        if failure_stage == "flight":
            raise RuntimeError(failure_stage)
        return recorder.finish(state="completed")

    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    monkeypatch.setattr(runner, "run_inspection", flight)
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path), "--no-u2-handoff"])
    args.device = "cpu"
    with pytest.raises(RuntimeError, match=failure_stage.split("+")[-1]):
        runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    assert closed == ["learning", "panel", "control", "capture", "environment"]
    expected = [] if failure_stage == "recorder_init" else [
        {"state": "failed", "error": "flight"} if failure_stage == "flight" else {"state": "completed"},
    ]
    assert finished == expected
    assert failures == ([("flight", {"recovery_state": "failed", "recovery_failure": "flight",
                                     "safety_failed": True, "manual_assisted": True})]
                        if failure_stage == "flight" else [])
    assert operators == ([{"recovery_state": "failed", "recovery_failure": "flight", "safety_failed": True,
                           "manual_assisted": True, **(last_row or {"step": 0, "manual_steps": 0, "automatic_steps": 0}),
                           "state": "failed", "active": False, "enabled": False, "available_commands": [],
                           "error": "flight"}] if failure_stage == "flight" else [])


def test_capture_metadata_failure_releases_unreturned_capture(tmp_path, monkeypatch):
    """A capture created by the helper is released if its description fails before the helper returns."""
    from interface.group2 import group2_capture

    closed = []

    class InvalidOutput:
        def __str__(self):
            """Simulate a failure while describing an already-created capture resource."""
            raise RuntimeError("capture metadata")

    capture = SimpleNamespace(output=InvalidOutput(), close=lambda: closed.append("capture"))
    monkeypatch.setattr(group2_capture, "Group2Capture", lambda **kwargs: capture)
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path), "--group2-factory-root", "test_factory"])
    args.scene_metadata, args.runtime_metadata = {}, {}
    environment = SimpleNamespace(get_capture_snapshot=lambda: {})
    with pytest.raises(RuntimeError, match="capture metadata"):
        runner._create_group2_capture(environment, args, None)
    assert closed == ["capture"]
    assert args.runtime_metadata == {}


@pytest.mark.parametrize("scene,mode", [("simple", "solar"), ("group1", "jwst")])
def test_non_solar_scenes_do_not_create_orbital_runtime(scene, mode):
    """JWST and Simple must run without loading the optional solar/Omniverse presentation."""
    assert runner._create_solar_scene({"scene_source": scene, "group1_scene_mode": mode}) is None


@pytest.mark.parametrize("invalid", [None, "missing_background", "old_version", "missing_epoch"])
def test_solar_scene_uses_authored_v3_contract_without_legacy_data_file(monkeypatch, invalid):
    """Solar v3 declares source/epoch; its arrays are selected by the pinned reference loader."""
    import re
    from interface.group1 import group1_solar_system

    source = Path(group1_solar_system.__file__).with_name("group1_scene") / "solar_system.usda"
    authored = source.read_text(encoding="utf-8")
    attributes = dict(re.findall(r'custom string (background:\w+) = "([^"]+)"', authored))
    assert "background:dataFile" not in attributes
    if invalid == "old_version":
        attributes["background:sourceVersion"] = "solar_system_observatory/v2"
    if invalid == "missing_epoch":
        attributes.pop("background:epochTdb")
    background = SimpleNamespace(GetAttribute=lambda name:
                                 SimpleNamespace(Get=lambda: attributes[name]) if name in attributes else None)
    paths = []
    def get_prim(path):
        paths.append(path)
        return None if invalid == "missing_background" else background
    stage = SimpleNamespace(GetPrimAtPath=get_prim)
    usd = ModuleType("omni.usd")
    usd.get_context = lambda: SimpleNamespace(get_stage=lambda: stage)
    omni = ModuleType("omni")
    omni.usd = usd
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    calls = []
    monkeypatch.setattr(group1_solar_system, "SolarSystemScene",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or "solar-runtime")
    metadata = {"scene_source": "group1", "group1_scene_mode": "solar",
                "overview_camera_prim": "/World/envs/env_0/OverviewCamera", "visual_target_center_m": [1, 2, 3]}
    if invalid:
        with pytest.raises(ValueError, match="Solar composition"):
            runner._create_solar_scene(metadata)
        assert calls == []
    else:
        assert runner._create_solar_scene(metadata) == "solar-runtime"
        assert calls == [((stage, "/World/envs/env_0/SpaceBackground"), {"target_center_m": [1, 2, 3]})]
    assert paths == ["/World/envs/env_0/SpaceBackground"]


@pytest.mark.parametrize("scene_source", ["group1", "simple"])
@pytest.mark.parametrize("with_run_config", [False, True])
def test_comms_delays_survive_every_mission_transform(scene_source, with_run_config):
    """D.3: the launcher's delays reach the environment's mission after inspector, run-config and policy setup."""
    from interface.run_config import apply_to_args

    build = native_environment_config_builder(lambda: SimpleNamespace(
        scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig()))
    args = launcher.build_parser().parse_args([
        "--scene-source", scene_source, "--observation-delay-steps", "3", "--command-delay-steps", "12",
    ])
    args.device = "cpu"
    resolved = apply_to_args(args)  # fills the launcher defaults the parser leaves unset, as the launcher does
    run_config = resolved if with_run_config else None
    mission = build(args, run_config).mission
    assert (mission.observation_delay_steps, mission.command_delay_steps) == (3, 12)
    args = launcher.build_parser().parse_args(["--scene-source", scene_source])
    args.device = "cpu"
    apply_to_args(args)
    mission = build(args, run_config).mission
    assert mission.observation_delay_steps == mission.command_delay_steps == 0


def test_region_flow_hook_is_off_by_default_and_owns_exactly_one_ordinary_episode(tmp_path, monkeypatch):
    from interface.isaac import region_flow_driver

    flight = runner._IsaacFlightRun(SimpleNamespace(episodes=1), None, None, None)
    flight.learning = SimpleNamespace(enabled=False)
    monkeypatch.delenv("JWST_REGION_FLOW", raising=False)
    flight._start_region_flow()
    assert flight.region_flow is None
    monkeypatch.setenv("JWST_REGION_FLOW", str(tmp_path / "flow.json"))
    for episodes, assessed in ((2, False), (1, True)):
        flight.args, flight.learning = SimpleNamespace(episodes=episodes), SimpleNamespace(enabled=assessed)
        with pytest.raises(ValueError, match="exactly one ordinary flight episode"):
            flight._start_region_flow()
    created = []
    monkeypatch.setattr(region_flow_driver, "RegionFlowDriver",
                        lambda *values: created.append(values) or SimpleNamespace(name="driver"))
    flight.args, flight.learning = SimpleNamespace(episodes=1), SimpleNamespace(enabled=False)
    flight.environment, flight.control, flight.recorder = "environment", "control", "recorder"
    flight._start_region_flow()
    assert created == [(str(tmp_path / "flow.json"), "environment", "control", "recorder")]
    assert flight.region_flow.name == "driver"


def test_region_flow_sees_each_boundary_after_capture_and_closes_on_episode_end_or_failure():
    calls = []
    flight = runner._IsaacFlightRun(SimpleNamespace(episodes=1, capture_frame=""), None, None, None)
    flight.learning = SimpleNamespace(before_action=lambda: calls.append("learning before"),
                                      after_step=lambda step, row: calls.append("learning after"),
                                      end_episode=lambda completed: calls.append("learning end"))
    flight.control = SimpleNamespace(publish_capture=lambda **state: calls.append("capture"), capture_status={})
    flight.region_flow = SimpleNamespace(
        before_step=lambda episode, step: calls.append(("flow before", episode, step)),
        after_step=lambda row: calls.append(("flow after", row["step"])),
        finish=lambda completed, error=None: calls.append(("flow finish", completed, error)))
    flight.on_step_start(1, 50, 7)
    flight.on_step_end(8, None, {"step": 8})
    flight.on_episode_end(True)
    flight.record_failure(RuntimeError("native failure"))
    assert calls == ["learning before", "capture", ("flow before", 1, 7), "learning after", ("flow after", 8),
                     "learning end", ("flow finish", True, None), ("flow finish", False, "native failure")]


# Segmentation collection hooks (G2_benchmark/capture): off by default, never imported without the flag.
def test_exit_after_flight_keeps_scripted_collection_free_of_operator_controls():
    """No manual controller, recovery mode or panel is acquired for an explicit automatic capture batch."""
    args = SimpleNamespace(controller="scripted", exit_after_flight=True)
    assert runner._create_manual_controls(args, object(), object(), object(), object(), automated=False) == (
        None, None, None)


@pytest.mark.parametrize("export", [False, True])
def test_source_export_exists_only_with_its_flag_and_reaches_the_manifest(tmp_path, monkeypatch, export):
    """Without the flag the exporter module is never imported; with it, prepare() attaches it before recording."""
    created, recorded = [], []
    module = ModuleType("G2_benchmark.capture.flight_export")      # no attribute: any import of it fails
    if export:
        class FlightSourceExport:
            def __init__(self, root, capture, args):
                created.append((root, capture, args.run_id))
                self.root = tmp_path / "export" / "capture_abc"
        module.FlightSourceExport = FlightSourceExport
    monkeypatch.setitem(sys.modules, "G2_benchmark.capture.flight_export", module)
    capture = SimpleNamespace(close=lambda: None)
    environment = SimpleNamespace(mission_cfg=FreeFlyerConfig(), device="cpu", get_scene_metadata=lambda: {},
                                  close=lambda: None)
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                         mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment,
        build_environment_config=native_environment_config_builder(cfg_factory)))
    monkeypatch.setattr(runner, "FlightControl", lambda root, **options: SimpleNamespace(
        close=lambda: None, publish_capture=lambda **kwargs: None, operator_status={}))
    monkeypatch.setattr(isaac_scripted, "create_controller", lambda *args: (object(), {}))
    monkeypatch.setattr(runner, "select_overview_camera", lambda metadata: None)
    monkeypatch.setattr(runner, "_create_group2_capture", lambda *args, **kwargs: capture)
    monkeypatch.setattr(runner, "_create_manual_controls", lambda *args, **kwargs: (None, None, None))

    class Recorder:
        closed = False

        def __init__(self, args, cfg):
            recorded.append(dict(args.runtime_metadata))

        def finish(self, **kwargs):
            self.closed = True
            return {"state": kwargs["state"]}

    def flight(args, environment, controller, recorder, **callbacks):
        attached = callbacks["on_step_start"].__self__.source_export
        assert (attached is None) is (not export)
        return recorder.finish(state="completed")

    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    monkeypatch.setattr(runner, "run_inspection", flight)
    options = ["--exit-after-flight", "--group2-source-export", str(tmp_path / "export")] if export else []
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path / "metrics"), "--run-id", "seed1013_L0",
                                               "--no-u2-handoff", *options])
    args.device = "cpu"
    runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    assert created == ([(str(tmp_path / "export"), capture, "seed1013_L0")] if export else [])
    assert ("group2_source_export" in recorded[0]) is export
    if export:
        assert recorded[0]["group2_source_export"] == str(tmp_path / "export" / "capture_abc")


def test_export_sees_each_automatic_frame_after_capture_and_before_the_region_flow():
    """Hook order at step k: automatic capture, export of that committed frame, then the flow's command."""
    calls = []
    flight = runner._IsaacFlightRun(SimpleNamespace(episodes=1, capture_frame="", group2_capture_every=50,
                                                    run_id="seed1013_L0", controller="scripted", out_dir="m"),
                                    None, None, None)
    flight.learning = SimpleNamespace(before_action=lambda: None)
    flight.environment = SimpleNamespace(step_dt=0.1, get_true_state=lambda: "state",
                                         flight_state=lambda: {"phase": "inspect"})
    flight._capture_inspection_context = lambda: {}
    flight.control = SimpleNamespace(publish_capture=lambda **state: None, capture_status={},
                                     consume_photo_request=lambda episode: {"id": "photo"} if calls == [] else None,
                                     finish_photo=lambda **result: calls.append("photo finished"))
    flight.group2_capture = SimpleNamespace(capture=lambda **frame: calls.append(
        ("capture", "manual" if frame.get("manual") else "automatic", frame["step"])) or {"step": frame["step"]})
    flight.source_export = SimpleNamespace(add_frame=lambda record: calls.append(("export", record["step"])))
    flight.region_flow = SimpleNamespace(before_step=lambda episode, step: calls.append(("flow", step)))
    flight.automatic_capture = flight.photo_available = True
    flight.on_step_start(1, 1013, 49)                  # a manual photo between cadence frames
    flight.on_step_start(1, 1013, 50)
    assert calls == [("capture", "manual", 49), "photo finished", ("flow", 49),
                     ("capture", "automatic", 50), ("export", 50), ("flow", 50)]


@pytest.mark.parametrize('edits', [[], ['--set', 'capture.pt_wait="converged"', '--set', 'capture.render_profile="production_v1"',
                                        '--set', 'capture.pt_wait_stall_s=45']])
def test_capture_receives_the_run_config_wait_and_render_profile(tmp_path, monkeypatch, edits):
    from interface.group2 import group2_capture

    automatic = tmp_path / 'custom/group2/optionA/auto_capture/profile-flight'
    args = launcher.build_parser().parse_args(['--group2-storage-root', str(automatic), *edits])
    args.run_id, args.out_dir = 'profile-flight', str(tmp_path / 'metrics')
    config = runner.prepare_run_arguments(args)
    args.scene_metadata, args.runtime_metadata = {}, {}
    monkeypatch.delenv('GROUP2_MANUAL_STORAGE_ROOT', raising=False)
    runner._configure_output_paths(args)
    received = []

    def capture(**kwargs):
        received.append(kwargs)
        return SimpleNamespace(output=automatic, storage=SimpleNamespace(root=automatic))

    monkeypatch.setattr(group2_capture, 'Group2Capture', capture)
    runner._create_group2_capture(SimpleNamespace(get_capture_snapshot=lambda: {}), args, config, automatic=False)
    # a run without a run config (the automatic path with an explicit Factory root) captures as before the fields existed
    args.group2_factory_root = config['capture']['factory_root']
    runner._create_group2_capture(SimpleNamespace(get_capture_snapshot=lambda: {}), args, None, automatic=True)
    expected = ('converged', 45.0, 'production_v1') if edits else ('frames', 120.0, 'legacy')
    assert tuple(received[0][key] for key in ('pt_wait', 'pt_wait_stall_s', 'render_profile')) == expected
    assert tuple(received[1][key] for key in ('pt_wait', 'pt_wait_stall_s', 'render_profile')) == ('frames', 120.0, 'legacy')
    assert 'pt_wait' not in args.runtime_metadata.get('group2_capture', {})


# The modules only a gated flight loads: the gate, its wrapper and Group 2's scorer behind the model loader.
GATE_ONLY_MODULES = ("interface.group2.perception_gate", "interface.group2.perception_gated_controller",
                     "G2_benchmark.eval.score")


class _GateImportRecorder:
    """A meta-path finder placed first: it records and fails every import of a gate-only module."""

    def __init__(self):
        self.attempted = []

    def find_spec(self, name, path=None, target=None):
        if name in GATE_ONLY_MODULES:
            self.attempted.append(name)
            raise ImportError(f"a default flight imported {name}")
        return None


def test_default_flight_creates_no_perception_gate_and_never_imports_it(tmp_path, monkeypatch):
    """Without --perception-gate prepare() wraps nothing, records no gate and imports no gate-only module."""
    for name in GATE_ONLY_MODULES:
        # Forget any earlier import in this process, so only a fresh import could bring the module back.
        monkeypatch.delitem(sys.modules, name, raising=False)
        parent, _, child = name.rpartition(".")
        if parent in sys.modules:
            monkeypatch.delattr(sys.modules[parent], child, raising=False)
    finder = _GateImportRecorder()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    recorded, controllers = [], []
    capture = SimpleNamespace(close=lambda: None)
    environment = SimpleNamespace(mission_cfg=FreeFlyerConfig(), device="cpu", get_scene_metadata=lambda: {},
                                  close=lambda: None)
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                         mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment,
        build_environment_config=native_environment_config_builder(cfg_factory)))
    monkeypatch.setattr(runner, "FlightControl", lambda root, **options: SimpleNamespace(
        close=lambda: None, publish_capture=lambda **kwargs: None, operator_status={}))
    law = object()
    monkeypatch.setattr(isaac_scripted, "create_controller", lambda *args: (law, {}))
    monkeypatch.setattr(runner, "select_overview_camera", lambda metadata: None)
    monkeypatch.setattr(runner, "_create_group2_capture", lambda *args, **kwargs: capture)
    monkeypatch.setattr(runner, "_create_manual_controls", lambda *args, **kwargs: (None, None, None))

    class Recorder:
        closed = False

        def __init__(self, args, cfg):
            recorded.append(dict(args.runtime_metadata))

        def finish(self, **kwargs):
            self.closed = True
            return {"state": kwargs["state"]}

    def flight(args, environment, controller, recorder, **callbacks):
        controllers.append((controller, callbacks["on_step_start"].__self__.perception_gate))
        return recorder.finish(state="completed")

    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    monkeypatch.setattr(runner, "run_inspection", flight)
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path / "metrics"), "--run-id", "seed1013_L0",
                                               "--no-u2-handoff"])
    args.device = "cpu"
    runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    assert controllers == [(law, None)]
    assert "perception_gate" not in recorded[0]
    assert finder.attempted == [] and not [name for name in GATE_ONLY_MODULES if name in sys.modules]


def _gated_flight(tmp_path, monkeypatch, *, capture_created=True):
    """Fly run_isaac_simulation once with the gate flags on stubbed native parts and a stubbed model-free gate."""
    from interface.group2 import perception_gate as gate_module

    events, recorded, flown = [], [], []

    class Gate:
        """Stands in for the model-loading gate only; the settings checks and the wrapper stay real."""
        enforce = True

        def __init__(self, spec_path, out_dir, stream):
            events.append(("built", stream))

        def runtime_record(self, policy_inputs):
            return {"stream": "realtime", "policy_inputs_path": str(policy_inputs)}

        def begin_episode(self, episode):
            events.append(("begin_episode", episode))

        def close(self):
            events.append("gate closed")

    monkeypatch.setattr(gate_module, "PerceptionGate", Gate)
    capture = SimpleNamespace(close=lambda: events.append("capture closed"),
                              begin_episode=lambda **frame: events.append(("capture episode", frame["episode"])))

    def create_capture(environment, args, run_config, **options):
        args.runtime_metadata["group2_capture"] = {"model_inference": False}
        return capture if capture_created else None

    environment = SimpleNamespace(mission_cfg=FreeFlyerConfig(), device="cpu", get_scene_metadata=lambda: {},
                                  close=lambda: events.append("environment closed"))
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                         mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment,
        build_environment_config=native_environment_config_builder(cfg_factory)))
    monkeypatch.setattr(runner, "FlightControl", lambda root, **options: SimpleNamespace(
        close=lambda: None, publish_capture=lambda **kwargs: None, operator_status={}))
    law = SimpleNamespace(reset=lambda: None)
    monkeypatch.setattr(isaac_scripted, "create_controller", lambda *args: (law, {}))
    monkeypatch.setattr(runner, "select_overview_camera", lambda metadata: None)
    monkeypatch.setattr(runner, "_create_group2_capture", create_capture)

    def manual_controls(args, environment, controller, *rest, **options):
        events.append(("manual controls", controller))
        return None, None, None

    monkeypatch.setattr(runner, "_create_manual_controls", manual_controls)

    class Recorder:
        closed = False

        def __init__(self, args, cfg):
            recorded.append({"runtime": json.loads(json.dumps(args.runtime_metadata))})

        def finish(self, **kwargs):
            self.closed = True
            return {"state": kwargs["state"]}

    def flight(args, environment, controller, recorder, **callbacks):
        flown.append(controller)
        callbacks["on_episode_start"](1, 50)
        return recorder.finish(state="completed")

    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    monkeypatch.setattr(runner, "run_inspection", flight)
    spec = perception_gate_spec(tmp_path / "spec")
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path / "metrics"), "--run-id", "seed1013_L0",
                                               "--no-u2-handoff", "--perception-gate", str(spec),
                                               "--perception-stream", "realtime"])
    args.device, args.visualizer = "cpu", ["kit"]          # capture is configured only for a visualized launch
    runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    return law, events, recorded, flown


def test_gated_flight_wraps_the_law_and_records_the_gate_before_the_recorder(tmp_path, monkeypatch):
    """prepare() wraps the law before controls and recorder read it; the episode starts and close reach the gate."""
    from interface.group2.perception_gated_controller import PerceptionGatedController

    law, events, recorded, flown = _gated_flight(tmp_path, monkeypatch)
    wrapper = flown[0]
    assert isinstance(wrapper, PerceptionGatedController) and wrapper.inner is law
    assert ("manual controls", wrapper) in events and ("built", "realtime") in events
    runtime = recorded[0]["runtime"]
    assert runtime["group2_capture"]["model_inference"] is True
    assert runtime["perception_gate"] == {"stream": "realtime",
                                          "policy_inputs_path": str((tmp_path / "metrics" / "policy_inputs.jsonl").resolve())}
    assert events.index(("capture episode", 1)) < events.index(("begin_episode", 1))
    assert "gate closed" in events and wrapper._ledger.closed


def test_gated_flight_without_automatic_capture_is_refused_before_the_gate_loads(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="needs automatic capture"):
        _gated_flight(tmp_path, monkeypatch, capture_created=False)


def test_gate_observes_each_automatic_frame_after_capture_and_before_the_export():
    """Hook order at step k: the gate learns the step, the frozen capture commits, the gate reads its two images."""
    calls = []
    flight = runner._IsaacFlightRun(SimpleNamespace(episodes=1, capture_frame="", group2_capture_every=50,
                                                    run_id="seed1013_L0", controller="scripted", out_dir="m"),
                                    None, None, None)
    flight.learning = SimpleNamespace(before_action=lambda: None)
    flight.environment = SimpleNamespace(step_dt=0.1, get_true_state=lambda: "state",
                                         flight_state=lambda: {"phase": "inspect"})
    flight._capture_inspection_context = lambda: {}
    flight.control = SimpleNamespace(publish_capture=lambda **state: None, capture_status={},
                                     consume_photo_request=lambda episode: None)
    flight.group2_capture = SimpleNamespace(capture=lambda **frame: calls.append(("capture", frame["step"])) or {
        "frame_id": frame["step"] // 50, "realtime_rgb": "rt.png", "pathtraced_rgb": "pt.png", "true_state": "truth"})
    flight.perception_gate = SimpleNamespace(
        image_key="pathtraced_rgb", counterfactual_key="realtime_rgb",
        begin_step=lambda episode, step: calls.append(("step", step)),
        observe=lambda *values: calls.append(("observe", *values)))
    flight.source_export = SimpleNamespace(add_frame=lambda record: calls.append(("export", record["frame_id"])))
    flight.automatic_capture = True
    flight.on_step_start(1, 1013, 49)
    flight.on_step_start(1, 1013, 50)
    assert calls == [("step", 49), ("step", 50), ("capture", 50),
                     ("observe", 1, 50, 1, Path("pt.png"), Path("rt.png")), ("export", 1)]


def test_viewpoint_policy_capture_is_taken_only_on_its_planners_request():
    """vp_policy reading its own images: a raised capture_requested captures that step once and hands the frame to the
    planner; an automatic frame of the same step is the one handed over; without a request nothing is captured."""
    calls = []
    flight = runner._IsaacFlightRun(SimpleNamespace(episodes=1, capture_frame="", group2_capture_every=1000,
                                                    run_id="seed50_L0", controller="vp_policy", out_dir="m"),
                                    None, None, None)
    flight.learning = SimpleNamespace(before_action=lambda: None)
    planner = SimpleNamespace(capture_requested=False)
    planner.take_view = lambda frame: calls.append(("view", frame["step"])) or setattr(planner, "capture_requested",
                                                                                       False)
    flight.environment = SimpleNamespace(step_dt=0.1, get_true_state=lambda: "state",
                                         flight_state=lambda: {"phase": "inspect"}, task=SimpleNamespace(planner=planner))
    flight._capture_inspection_context = lambda: {}
    flight.control = SimpleNamespace(publish_capture=lambda **state: None, capture_status={},
                                     consume_photo_request=lambda episode: None)
    flight.group2_capture = SimpleNamespace(capture=lambda **frame: calls.append(("capture", frame["step"])) or {
        "step": frame["step"], "realtime_rgb": "rt.png", "pathtraced_rgb": "pt.png"})
    flight.automatic_capture = True
    flight.on_step_start(1, 50, 7)                     # no request: nothing
    planner.capture_requested = True
    flight.on_step_start(1, 50, 8)                     # one capture, handed to the planner
    flight.on_step_start(1, 50, 9)                     # served: nothing more
    planner.capture_requested = True
    flight.on_step_start(1, 50, 1000)                  # the automatic frame of this step is the one handed over
    assert calls == [("capture", 8), ("view", 8), ("capture", 1000), ("view", 1000)]
