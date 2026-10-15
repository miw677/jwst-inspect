"""Tests corresponding to integration/test_inspection_capture.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from dataclasses import replace
from types import SimpleNamespace
import torch
import pytest
from tests.helpers import native_environment_config_builder


@pytest.mark.parametrize("with_hover", [False, True])
def test_control_loop_repeats_maneuvers_across_public_episodes(tmp_path, monkeypatch, with_hover):
    """Exercise real command, core, recording and loop paths with prescribed engine states."""
    import csv
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.environment.definitions import MissionPhase
    from autonomous.environment.flight_loop import run_inspection
    from autonomous.evaluation.metrics import recompute_episode_metrics
    from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS
    from interface.flight_control import FlightControl
    from tests.helpers import recorder

    total_steps = 14 if with_hover else 8
    cfg = replace(FreeFlyerConfig(), hold_min_steps=1, episode_length_steps=total_steps)
    commands = ({1: "hover", 2: "continue_inspection", 3: "hover", 4: "abort", 6: "return_to_inspect",
                 8: "hover", 9: "continue_inspection", 10: "abort", 12: "return_to_inspect"}
                if with_hover else {1: "abort", 3: "return_to_inspect", 5: "abort", 7: "return_to_inspect"})
    captures = []
    recorded = []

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
            if phase in {"outer_orbit", "return", "inspect"}:
                self.current.linear_velocity_mps[0, 1] = .3  # Prescribed cruising state, not just arrival.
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

    append = records.append

    def append_and_request(row):
        """Simulate a dashboard request after the latest step becomes visible, before the next boundary."""
        append(row)
        records.flush()
        step = records.latest["step"]
        if step in commands:
            FlightControl.request(tmp_path, commands[step])

    monkeypatch.setattr(records, "append", append_and_request)

    def episode_recorded(episode, completed):
        assert completed and records.episode_metrics is None and not records.closed
        assert records.summaries[-1]['episode_id'] == episode
        records.export_episode(episode, tmp_path / f'checkpoint_{episode}')
        recorded.append(episode)

    try:
        run_inspection(args, environment, ScriptedFlightController(cfg), records, control=control,
                       on_step_start=capture_phase, on_episode_recorded=episode_recorded)
        assert recorded == [1, 2]
        rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")
        assert [r["abort_count"] for r in rebuilt] == [2, 2]
        assert [r["abort_completed_count"] for r in rebuilt] == [2, 2]
        assert [r["return_to_inspect_count"] for r in rebuilt] == [2, 2]
        assert [r["steps"] for r in rebuilt] == [total_steps, total_steps]
        with (tmp_path / "episodes.csv").open(newline="") as stream:
            saved_summaries = list(csv.DictReader(stream))
        for saved, reconstructed, online in zip(saved_summaries, rebuilt, records.summaries, strict=True):
            assert set(saved) == set(EPISODE_CSV_COLUMNS)
            assert reconstructed["inspection_evidence"] == online["inspection_evidence"]
            for field in EPISODE_CSV_COLUMNS:
                value = reconstructed[field]
                if isinstance(value, bool):
                    assert saved[field] == str(value)
                elif isinstance(value, (int, float)):
                    assert float(saved[field]) == pytest.approx(value, nan_ok=True)
                else:
                    assert saved[field] == ("" if value is None else str(value))
        with (tmp_path / "telemetry.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == total_steps * 2 and {r["episode_id"] for r in rows} == {"1", "2"}
        expected = ["approach", "abort", "outer_orbit", "return", "inspect", "abort", "outer_orbit", "return"]
        if with_hover:
            expected = ["approach", "hover", "inspect", "hover", "abort", "outer_orbit", "return", "inspect",
                        "hover", "inspect", "abort", "outer_orbit", "return", "inspect"]
        assert [phase for _, _, phase in captures] == expected * 2
    finally:
        control.close()
        if not records.closed:
            records.finish(state="failed")


def test_pause_and_resume_keep_hover_target_without_advancing_the_task(tmp_path, monkeypatch):
    """A lifecycle pause suspends an active hover; resume does not turn it into a Continue command."""
    from autonomous.evaluation.artifact_io import atomic_json
    from interface.flight_control import FlightControl
    from tests.helpers import recorder

    cfg = replace(FreeFlyerConfig(), hold_min_steps=1)
    environment = InspectionEnvironment(cfg)
    environment.reset()
    current = state()
    environment.step(current, torch.tensor([1]), step_id=1)
    assert environment.request_flight_command("hover", current)["accepted"]
    anchor, steps = environment._hover_position_m.clone(), environment.step_count.clone()
    records, control = recorder(tmp_path, cfg), FlightControl(tmp_path)
    try:
        FlightControl.request(tmp_path, "pause")
        def resume_after_display_poll(_delay):
            assert records.state == "paused"
            torch.testing.assert_close(environment.step_count, steps)
            torch.testing.assert_close(environment._hover_position_m, anchor)
            atomic_json(tmp_path / "status.json", {"state": "paused", "latest": {"phase": "hover", "episode_id": 1}})
            with pytest.raises(ValueError, match="unavailable"):
                FlightControl.request(tmp_path, "continue_inspection")
            FlightControl.request(tmp_path, "resume")
        monkeypatch.setattr("interface.flight_tasks.time.sleep", resume_after_display_poll)
        assert control.checkpoint(records) and records.state == "running"
        assert environment.flight_state()["phase"] == "hover"
        torch.testing.assert_close(environment._hover_position_m, anchor)
    finally:
        control.close()
        records.finish(state="stopped")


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
    monkeypatch.setattr(runtime, "_create_manual_controls", lambda *args, **kwargs: (None, None, None))
    from interface.group2 import group2_capture
    from launchers.run_autonomous import build_parser
    captured, transitions, closed, observations, actions = [], [], [], [], []

    class Engine:
        device = 'cpu'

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
                        SimpleNamespace(IsaacInspectionEnv=Engine,
                                        build_environment_config=native_environment_config_builder(config)))
    monkeypatch.setattr(runtime, 'select_overview_camera', lambda scene: None)
    monkeypatch.setattr(group2_capture, 'Group2Capture', Capture)
    results = []
    for images in (False, True):
        observations.clear(); actions.clear()
        args = build_parser().parse_args(['--max-steps', '101', '--group2-capture-every', '100'])
        args.backend, args.device, args.out_dir = 'cpu_test', 'cpu', str(tmp_path/str(images))
        args.group2_factory_root = 'supplied_double' if images else ''
        args.livestream = 2
        args.capture = images
        result = runtime.run_isaac_simulation(args, run_config=runtime.prepare_run_arguments(args))
        telemetry_file = next((tmp_path/str(images)).rglob('telemetry.jsonl'))
        records = [json.loads(line) for line in telemetry_file.read_text().splitlines()]
        results.append((torch.stack(observations), torch.stack(actions), records))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    assert results[0][2] == results[1][2]
    assert captured == [0, 100] and transitions == [(0, 1), (100, 101)]
    assert closed.count('engine') == 2 and closed.count('capture') == 1
    assert not list(tmp_path.rglob('*.png'))
