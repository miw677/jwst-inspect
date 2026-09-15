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


@pytest.fixture
def kit_app(monkeypatch):
    """Provide a cooperative Kit update loop and count application updates without invoking physics."""
    updates = []

    async def next_update():
        """Yield to the event loop once and record a display update."""
        updates.append("update")
        await asyncio.sleep(0)

    modules = {name: ModuleType(name) for name in ("omni", "omni.kit", "omni.kit.app")}
    modules["omni"].kit = modules["omni.kit"]
    modules["omni.kit"].app = modules["omni.kit.app"]
    modules["omni.kit.app"].get_app = lambda: SimpleNamespace(next_update_async=next_update)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return updates


@pytest.mark.parametrize('cancel', [False,True])
@pytest.mark.parametrize('cooperative', [False,True])
def test_runner_warmup_freezes_physics_and_publishes_readiness(monkeypatch,cancel,cooperative):
    import sys
    from types import ModuleType
    from tests.helpers import Timeline, Viewport, Settings
    from interface.isaac.isaac_simulation_adapter import _warmup_overview, _warmup_overview_steps
    from interface.isaac.isaac_camera_display import drive_updates_async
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
        async def next_update():
            assert not timeline.is_playing() and not timeline.is_auto_updating()
            assert view.updates_enabled and states[-1]['viewport_ready'] is False
            updates.append(1)
            await asyncio.sleep(0)
        if cooperative:
            ready=loop.run_until_complete(drive_updates_async(
                _warmup_overview_steps(view,environment,recorder,control),next_update))
        else:
            ready=_warmup_overview(view,environment,recorder,control)
        assert ready is not cancel
        assert states[0]['viewport_ready'] is False
        assert states[-1]['viewport_ready'] is not cancel
        assert states[-1]['viewport_state'] == ('stopped' if cancel else 'ready')
        assert timeline.is_playing() and timeline.is_auto_updating()
        loop.run_until_complete(asyncio.sleep(0))
    finally:loop.close();asyncio.set_event_loop(None)


@pytest.mark.parametrize("capture_enabled", [False, True])
@pytest.mark.parametrize("cooperative", [False, True])
@pytest.mark.parametrize("overview_state", ["unavailable", "ready", "stopped"])
def test_runner_ppo_keeps_episode_capture_and_transition_order(
    tmp_path, monkeypatch, capture_enabled, cooperative, overview_state, kit_app,
):
    """Both execution modes retain policy inputs and the pre-action image / next-state relationship."""
    path = checkpoint_bundle(tmp_path)
    events = []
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
        def capture(self, **kwargs): events.append("capture"); return {"frame_id": kwargs["step"]}
        async def capture_async(self, **kwargs):
            """Return the same paired-frame contract through the resident asynchronous capture interface."""
            return self.capture(**kwargs)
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

    def warmup_steps(*args):
        """Provide the same outcome after yielding once to the resident application."""
        warmup_calls.append("async")
        yield None
        return overview_state == "ready"

    monkeypatch.setattr(runner, "_warmup_overview", warmup)
    monkeypatch.setattr(runner, "_warmup_overview_steps", warmup_steps)
    from interface.isaac import isaac_camera_display
    monkeypatch.setattr(isaac_camera_display, "render_only_update", lambda simulation: nullcontext())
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
        def finish(self, **kwargs): self.closed=True; return {"rows":self.rows,"runtime":self.args.runtime_metadata}
    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    args = launcher.build_parser().parse_args(["--controller", "ppo", "--checkpoint", str(path), "--episodes", "2"])
    args.device, args.backend = "cpu", "test_seat" if cooperative else "test_double"
    args.out_dir = str(tmp_path/"run")
    args.group2_factory_root = "test_factory" if capture_enabled else ""
    if cooperative:
        result = asyncio.run(runner.run_isaac_simulation_async(args))
    else:
        result = runner.run_isaac_simulation(args)
    assert result["runtime"]["controller"] == "ppo"
    episode = ["begin", "reset", "capture", "action", "physics", "transition", "capture", "action", "physics", "transition", "end"] if capture_enabled else ["reset", "action", "physics", "action", "physics"]
    if overview_state == "stopped":
        assert result["rows"] == []
        assert events == (["capture_close"] if capture_enabled else []) + ["env_close"]
    else:
        assert len(result["rows"]) == 4
        assert events == episode * 2 + (["capture_close"] if capture_enabled else []) + ["env_close"]
    expected_warmup = [] if overview_state == "unavailable" else ["async" if cooperative else "sync"]
    assert warmup_calls == expected_warmup
    assert bool(kit_app) is cooperative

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
        runner.run_isaac_simulation(args)
    assert closed == [True]

@pytest.mark.parametrize("cancel", [False, True])
def test_seat_driver_pumps_video_without_an_extra_physics_step(monkeypatch, cancel):
    import asyncio
    import sys
    from types import ModuleType
    from interface.isaac import isaac_simulation_adapter as runner
    from interface.isaac.isaac_camera_display import render_only_update
    from tests.helpers import Timeline, Settings

    timeline = Timeline()
    settings = Settings({"/app/player/playSimulations": True})
    state = {"physics_steps": 0, "rendered_pose": 0, "frames": 0}
    simulation = SimpleNamespace(forward=lambda: state.update(rendered_pose=state["physics_steps"]))

    async def next_update():
        await asyncio.sleep(0)
        if settings.get("/app/player/playSimulations"):
            state["physics_steps"] += 100  # A background Kit physics update.
        if timeline.is_auto_updating():
            timeline.time += 1
        state["frames"] += 1
        if cancel:
            raise asyncio.CancelledError()

    modules = {name: ModuleType(name) for name in
               ("omni", "omni.kit", "omni.kit.app", "omni.timeline", "carb")}
    modules["omni"].kit = modules["omni.kit"]
    modules["omni.kit"].app = modules["omni.kit.app"]
    modules["omni"].timeline = modules["omni.timeline"]
    modules["omni.kit.app"].get_app = lambda: SimpleNamespace(next_update_async=next_update)
    modules["omni.timeline"].get_timeline_interface = lambda: timeline
    modules["carb"].settings = SimpleNamespace(get_settings=lambda: settings)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    def flight(args, run_config):
        state["physics_steps"] += 1
        with render_only_update(simulation):
            yield None
        return {"state": "completed"}

    monkeypatch.setattr(runner, "_run_simulation_steps", flight)
    monkeypatch.setattr(runner, "prepare_run_arguments", lambda args: None)
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(runner.run_isaac_simulation_async(SimpleNamespace()))
    else:
        assert asyncio.run(runner.run_isaac_simulation_async(SimpleNamespace())) == {"state": "completed"}
    assert state == {"physics_steps": 1, "rendered_pose": 1, "frames": 1}
    assert timeline.time == 12.3 and timeline.is_auto_updating()
    assert settings["/app/player/playSimulations"] is True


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
        runner.run_isaac_simulation(args)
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
        """Exercise normal finalization or a core-loop failure after one driver checkpoint."""
        yield None
        if failure_stage == "flight":
            raise RuntimeError(failure_stage)
        return recorder.finish(state="completed")

    monkeypatch.setattr(runner, "FlightRunRecorder", Recorder)
    monkeypatch.setattr(runner, "run_inspection", flight)
    args = launcher.build_parser().parse_args(["--out-dir", str(tmp_path)])
    args.device = "cpu"
    with pytest.raises(RuntimeError, match=failure_stage):
        runner.run_isaac_simulation(args)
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
        runner._create_group2_capture(environment, args, None, cooperative=False)
    assert closed == ["capture"]
    assert args.runtime_metadata == {}


@pytest.mark.parametrize("cooperative", [False, True])
@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
def test_driver_returns_capture_results_and_unwinds_on_failure(monkeypatch, kit_app, cooperative, failure):
    """Both drivers send image results back and unwind active generator guards on errors or cancellation."""
    events = []
    frame = {"step": 100}

    def capture(**options):
        """Produce one controlled image result or raise the requested capture failure."""
        assert options == {"step": 100}
        events.append("capture")
        if failure is not None:
            raise failure("capture failed")
        return frame

    async def capture_async(**options):
        """Supply the same result through the asynchronous capture boundary."""
        return capture(**options)

    sensor = SimpleNamespace(capture=capture, capture_async=capture_async)

    def flight(args, run_config):
        """Keep an active cleanup scope across the yielded update and capture requests."""
        assert run_config is None
        try:
            yield None
            result = yield sensor, {"step": 100}
            assert result is frame
            events.append("received")
            return {"state": "completed"}
        finally:
            events.append("closed")

    monkeypatch.setattr(runner, "_run_simulation_steps", flight)

    def execute():
        """Choose the public entry point under test without changing the shared flow."""
        args = SimpleNamespace(controller="scripted", checkpoint="")
        if cooperative:
            return asyncio.run(runner.run_isaac_simulation_async(args))
        return runner.run_isaac_simulation(args)

    if failure is None:
        assert execute() == {"state": "completed"}
        assert events == ["capture", "received", "closed"]
    else:
        with pytest.raises(failure, match="capture failed"):
            execute()
        assert events == ["capture", "closed"]
    assert len(kit_app) == (1 if cooperative else 0)
