"""Tests corresponding to integration/test_inspection_capture.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from dataclasses import replace
from types import SimpleNamespace
import torch
import pytest


@pytest.mark.parametrize("cooperative", [False, True])
def test_control_loop_repeats_maneuvers_across_public_episodes(tmp_path, cooperative):
    """Exercise real command, core, recording and loop paths with prescribed engine states in both drivers."""
    import csv
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.environment.definitions import MissionPhase
    from autonomous.environment.inspection_environment import run_inspection
    from autonomous.evaluation.metrics import recompute_episode_metrics
    from interface.dashboard.dashboard_flights import FlightControl
    from tests.helpers import recorder

    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, episode_length_steps=8)
    captures = []

    class Engine:
        """Expose the native boundary, including additional native resets, without pretending to run PhysX."""

        def __init__(self):
            self.task = InspectionEnvironment(cfg)

        def reset(self, seed):
            self.task.reset(seed=seed)
            self.task.reset(seed=seed)  # Native reset counts differ from user-visible episode IDs.
            self.current, self.steps = state(), 0
            return {"policy": self.task.build_policy_observation(self.current)}, {}

        def set_abort_trigger_step(self, step):
            self.task.set_abort_trigger_step(step)

        def request_flight_command(self, command, **context):
            return self.task.request_flight_command(command, self.current, **context)

        def get_controller_inputs(self, observation):
            return self.task.get_controller_inputs(observation["policy"], self.current)

        def step(self, action):
            self.task.prepare_action(action)
            phase = self.task.flight_state()["phase"]
            radius = cfg.abort_orbit_radius_m if phase in {"abort", "outer_orbit"} else cfg.standoff_m
            self.current = state((radius, 0., 0.))
            self.steps += 1
            reward, done, timeout = self.task.step(self.current, torch.tensor([self.steps]), step_id=self.steps)
            return {"policy": self.task.build_policy_observation(self.current)}, reward, done, timeout, {}

        def get_last_telemetry(self):
            return self.task.get_last_telemetry()

    environment, records, control = Engine(), recorder(tmp_path, cfg), FlightControl(tmp_path)
    args = SimpleNamespace(episodes=2, seed=1, abort_every=0, abort_trigger_step=-1, backend="cpu_test")

    def capture_phase(episode, seed, step):
        """Observe the same pre-action phase that the Group 2 callback writes with each image pair."""
        captures.append((episode, step, environment.task.flight_state()["phase"]))
        yield from ()

    try:
        loop = run_inspection(args, environment, ScriptedFlightController(cfg), records, control=control,
                              on_step_start=capture_phase, cooperative=cooperative)
        for _ in loop:
            records.flush()
            step = records.latest["step"]
            if step in (1, 5):
                FlightControl.request(tmp_path, "abort")
            elif step in (3, 7):
                FlightControl.request(tmp_path, "return_to_inspect")
        rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")
        assert [r["abort_count"] for r in rebuilt] == [2, 2]
        assert [r["abort_completed_count"] for r in rebuilt] == [2, 2]
        assert [r["return_to_inspect_count"] for r in rebuilt] == [2, 2]
        assert [r["steps"] for r in rebuilt] == [8, 8]
        with (tmp_path / "telemetry.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 16 and {r["episode_id"] for r in rows} == {"1", "2"}
        expected = ["approach", "abort", "outer_orbit", "return", "inspect", "abort", "outer_orbit", "return"]
        assert [phase for _, _, phase in captures] == expected * 2
    finally:
        control.close()
        if not records.closed:
            records.finish(state="failed")


def state(position=(25., 0., 0.), count=1):
    return TargetRelativeState(torch.tensor([position]).repeat(count, 1),
                               torch.tensor([[0., 0., 0., 1.]]).repeat(count, 1),
                               torch.zeros(count, 3), torch.zeros(count, 3))

def test_runtime_capture_every_100_steps_preserves_noisy_policy_inputs(tmp_path, monkeypatch):
    """Run both real runtime branches over the same prescribed kinematics.

    The native engine and Factory are doubles; task math, Scripted policy,
    runtime ordering and on-disk telemetry recording are the real code.
    """
    import json
    import sys
    from interface.isaac import isaac_simulation_adapter as runtime
    from interface.group2 import group2_capture
    from launchers.run_autonomous import build_parser
    captured, transitions, closed, observations, actions = [], [], [], [], []

    class Engine:
        def __init__(self, cfg):
            self.mission_cfg = replace(cfg.mission, sensor_noise_std=.01)
            self.step_dt = self.mission_cfg.dt_s
            self.task = InspectionEnvironment(self.mission_cfg)
            self.step_number = self.clock = 0
            self.sim = None

        def reset(self, seed):
            torch.manual_seed(seed)
            self.task.reset(seed=seed)
            self.current = state((25., 0., 0.))
            self.step_number = 0
            return {'policy': self.task.build_policy_observation(self.current)}, {}

        def get_scene_metadata(self):
            return {'mission_origin_m': [0, 0, 0], 'visual_target_center_m': [0, 0, 0]}

        def get_true_state(self):
            s = self.current
            return TargetRelativeState(*(x.numpy().copy() for x in
                (s.position_m, s.quaternion_xyzw, s.linear_velocity_mps, s.angular_velocity_radps)))

        def get_capture_snapshot(self):
            return {'physics_step': self.clock, 'pose': self.current.position_m.numpy().copy()}

        def set_abort_trigger_step(self, step): self.task.set_abort_trigger_step(step)

        def get_controller_inputs(self, observation):
            observations.append(observation['policy'].clone())
            return self.task.get_controller_inputs(observation['policy'], self.current)

        def step(self, action):
            actions.append(action.clone())
            self.task.prepare_action(action)
            self.step_number += 1
            self.clock += 1
            self.task.step(self.current, torch.tensor([self.step_number]), step_id=self.clock)
            return ({'policy': self.task.build_policy_observation(self.current)}, self.task._last_telemetry['reward'],
                    self.task._cached_terminated, self.task._cached_time_out, {})

        def flight_state(self): return self.task.flight_state()
        def get_last_telemetry(self): return self.task.get_last_telemetry()
        def close(self): closed.append('engine')

    class Capture:
        def __init__(self, **options):
            self.output = tmp_path / 'fake_factory'
            self.storage = SimpleNamespace(root=self.output)
        def begin_episode(self, **options): pass
        def capture(self, **options):
            captured.append(options['step'])
            return {'step': options['step']}
        def record_transition(self, frame, *, action, telemetry):
            transitions.append((frame['step'], telemetry['step']))
        def end_episode(self, **options): pass
        def close(self): closed.append('capture')

    config = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5, mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, 'interface.isaac.isaac_physx_bridge',
                        SimpleNamespace(IsaacInspectionEnv=Engine, IsaacInspectionEnvCfg=config))
    monkeypatch.setattr(runtime, 'select_overview_camera', lambda scene: None)
    monkeypatch.setattr(group2_capture, 'Group2Capture', Capture)
    results = []
    for images in (False, True):
        observations.clear(); actions.clear()
        args = build_parser().parse_args(['--max-steps', '101', '--group2-capture-every', '100'])
        args.backend, args.device, args.out_dir = 'cpu_test', 'cpu', str(tmp_path/str(images))
        args.group2_factory_root = 'supplied_double' if images else ''
        result = runtime.run_isaac_simulation(args)
        telemetry_file = next((tmp_path/str(images)).rglob('telemetry.jsonl'))
        records = [json.loads(line) for line in telemetry_file.read_text().splitlines()]
        results.append((torch.stack(observations), torch.stack(actions), records))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    assert results[0][2] == results[1][2]
    assert captured == [0, 100] and transitions == [(0, 1), (100, 101)]
    assert closed.count('engine') == 2 and closed.count('capture') == 1
    assert not list(tmp_path.rglob('*.png'))
