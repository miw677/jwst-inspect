"""Simulation adapter contracts using native-API doubles; no live Isaac or RGB rendering."""

from autonomous.controllers import ppo_controller as ppo
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import TargetRelativeState
from interface.isaac import isaac_simulation_adapter as runner
from interface.isaac.isaac_policy import isaac_ppo, isaac_scripted
from launchers import run_autonomous as launcher
from pathlib import Path
from contextlib import nullcontext
from tests.helpers import checkpoint_bundle
from types import ModuleType, SimpleNamespace
import asyncio
import numpy as np
import pytest
import sys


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
        def get_last_telemetry(self): return {"step": self.step_count}
        def close(self): events.append("env_close")
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnv=Environment, IsaacInspectionEnvCfg=cfg_factory))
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
    from autonomous.environment import inspection_environment
    monkeypatch.setattr(inspection_environment, "build_telemetry_row", lambda row, **kwargs: row)
    # This test isolates controller/capture/physics ordering; recorder persistence
    # is exercised separately with full telemetry rows in test_web_runtime.py.
    class Recorder:
        state, closed = "running", False
        def __init__(self, args, cfg): self.args=args; self.rows=[]; self.summaries=[]
        def begin_episode(self): pass
        def append(self, row): self.rows.append(row)
        def end_episode(self, **kwargs): self.summaries.append({"duration_s": .2, "termination_reason": "timeout"})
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
    env = SimpleNamespace(mission_cfg=FreeFlyerConfig(), get_scene_metadata=lambda: {}, close=lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnv=lambda **kwargs: env, IsaacInspectionEnvCfg=cfg))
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
        mission_cfg=FreeFlyerConfig(), get_scene_metadata=lambda: {}, close=lambda: closed.append("environment"),
    )
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                         mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment, IsaacInspectionEnvCfg=cfg_factory,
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


@pytest.mark.parametrize("failure_stage", ["recorder_init", "flight", "control_close", "capture_close"])
def test_cleanup_attempts_all_created_resources(tmp_path, monkeypatch, failure_stage):
    """Keep control/capture/environment close order even if initialization, flight or an earlier close fails."""
    closed = []
    finished = []

    def close(resource):
        """Record a release attempt and fail only at the selected cleanup boundary."""
        closed.append(resource)
        if failure_stage == resource + "_close":
            raise RuntimeError(failure_stage)

    environment = SimpleNamespace(mission_cfg=FreeFlyerConfig(), get_scene_metadata=lambda: {},
                                  close=lambda: close("environment"))
    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                         mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge", SimpleNamespace(
        IsaacInspectionEnv=lambda **kwargs: environment, IsaacInspectionEnvCfg=cfg_factory,
    ))
    monkeypatch.setattr(runner, "FlightControl", lambda root: SimpleNamespace(close=lambda: close("control")))
    monkeypatch.setattr(isaac_scripted, "create_controller", lambda *args: (object(), {}))
    monkeypatch.setattr(runner, "select_overview_camera", lambda metadata: None)
    monkeypatch.setattr(runner, "_create_group2_capture", lambda *args, **kwargs:
                        SimpleNamespace(close=lambda: close("capture")))

    class Recorder:
        closed = False

        def __init__(self, args, cfg):
            """Fail before recorder ownership is transferred when testing incomplete initialization."""
            if failure_stage == "recorder_init":
                raise RuntimeError(failure_stage)

        def finish(self, **kwargs):
            """Record final state and mark the recorder closed."""
            finished.append(kwargs)
            self.closed = True
            return {"state": kwargs["state"]}

    def flight(args, environment, controller, recorder, **kwargs):
        """Exercise normal finalization or a core-loop failure after component creation."""
        if failure_stage == "flight":
            raise RuntimeError(failure_stage)
        return recorder.finish(state="completed")

    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    monkeypatch.setattr(runner, "run_inspection", flight)
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path)])
    args.device = "cpu"
    with pytest.raises(RuntimeError, match=failure_stage):
        runner.run_isaac_simulation(args, run_config=runner.prepare_run_arguments(args))
    assert closed == ["control", "capture", "environment"]
    expected = [] if failure_stage == "recorder_init" else [
        {"state": "failed", "error": "flight"} if failure_stage == "flight" else {"state": "completed"},
    ]
    assert finished == expected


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


@pytest.mark.parametrize("scene_source", ["group1", "simple"])
@pytest.mark.parametrize("with_run_config", [False, True])
def test_comms_delays_survive_every_mission_transform(monkeypatch, scene_source, with_run_config):
    """D.3: the launcher's delays reach the environment's mission after inspector, run-config and policy setup."""
    from interface.dashboard.dashboard_config import validate_config

    cfg_factory = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                          mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnvCfg=cfg_factory))
    args = launcher.build_parser().parse_args([
        "--scene-source", scene_source, "--observation-delay-steps", "3", "--command-delay-steps", "12",
    ])
    args.device = "cpu"
    run_config = validate_config({"scene": "group1" if scene_source == "group1" else "simple"}) \
        if with_run_config else None
    mission = runner._build_environment_config(args, run_config).mission
    assert (mission.observation_delay_steps, mission.command_delay_steps) == (3, 12)
    args = launcher.build_parser().parse_args(["--scene-source", scene_source])
    args.device = "cpu"
    mission = runner._build_environment_config(args, run_config).mission
    assert mission.observation_delay_steps == mission.command_delay_steps == 0
