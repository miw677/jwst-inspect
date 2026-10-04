"""Compare real task/controller results with passive handoff recording enabled and disabled on a CPU double."""
from dataclasses import replace
from types import SimpleNamespace
import csv

import pytest
import torch

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.flight_loop import run_inspection
from interface.flight_control import FlightControl
from interface.group2.u2_recording import U2FlightRecorder
from interface.group2.u2_validation import validate_package
from tests.helpers import recorder


class CpuEngine:
    """Exercise the existing loop and observation noise; this test does not claim to execute PhysX."""

    def __init__(self, cfg):
        self.cfg, self.task = cfg, InspectionEnvironment(cfg)
        self.actions, self.inputs, self.observation_builds = [], [], 0

    def reset(self, seed):
        self.current = self.task.reset(seed=seed)
        self.steps = 0
        return self._observe(), {}

    def _observe(self):
        self.observation_builds += 1
        return self.task.build_policy_observation(self.current)

    def set_abort_trigger_step(self, step):
        self.task.set_abort_trigger_step(step)

    def get_controller_inputs(self, observation):
        inputs = self.task.get_controller_inputs(observation, self.current)
        self.inputs.append(inputs['observation'].clone())
        return inputs

    def get_last_telemetry(self):
        return self.task.get_last_telemetry()

    def step(self, action):
        self.actions.append(action.clone())
        force, _ = self.task.prepare_action(action)
        self.current.linear_velocity_mps.add_(force * self.cfg.dt_s / self.cfg.mass_kg)
        self.current.position_m.add_(self.current.linear_velocity_mps * self.cfg.dt_s)
        self.steps += 1
        reward, done, timeout = self.task.step(self.current, torch.tensor([self.steps]), step_id=self.steps)
        return self._observe(), reward, done, timeout, {}


@pytest.mark.parametrize('stop_after', [None, 7])
def test_u2_records_actual_noisy_inputs_without_changing_flight(tmp_path, monkeypatch, stop_after):
    cfg = replace(FreeFlyerConfig(), episode_length_steps=25, sensor_noise_std=.001)
    flights = []
    for enabled in (False, True):
        torch.manual_seed(41)
        root = tmp_path / ('enabled' if enabled else 'disabled')
        records, control, engine = recorder(root, cfg), FlightControl(root), CpuEngine(cfg)
        handoff = U2FlightRecorder(root / 'handoff', run_id='paired-cpu-test', mission=cfg,
                                  source_metadata={'backend': 'cpu_test'}) if enabled else None
        if stop_after is not None:
            append = records.append

            def append_and_stop(row, *, original=append, destination=root):
                original(row)
                if row['step'] == stop_after:
                    FlightControl.request(destination, 'stop')

            monkeypatch.setattr(records, 'append', append_and_stop)

        def begin(episode, seed):
            if handoff is not None:
                handoff.begin_episode(episode, seed, engine.current, engine.task.flight_state()['phase'])

        args = SimpleNamespace(episodes=2, seed=11, abort_every=0, abort_trigger_step=-1, backend='cpu_test')
        try:
            run_inspection(args, engine, ScriptedFlightController(cfg), records, control=control,
                           on_episode_start=begin,
                           action_transform=lambda ep, seed, step, inputs, teacher: teacher * .25,
                           on_transition_start=handoff.record_action if handoff else None,
                           on_step_end=handoff.after_step if handoff else None,
                           on_episode_end=handoff.end_episode if handoff else None)
        finally:
            if handoff is not None:
                handoff.close(status=records.state)
            control.close()
            if not records.closed:
                records.finish(state='failed')
        flights.append((engine, (root / 'telemetry.csv').read_bytes(), (root / 'episodes.csv').read_bytes()))

        if enabled:
            report = validate_package(root / 'handoff')
            assert not report.failed, report.text()
            commands, observations = [], []
            for path in sorted((root / 'handoff').rglob('commands.csv')):
                with path.open(newline='') as stream:
                    commands.extend(csv.DictReader(stream))
                with path.with_name('observations.csv').open(newline='') as stream:
                    observations.extend(csv.DictReader(stream))
            assert len(commands) == len(engine.actions)
            for command, observation, actual_action, actual_input in zip(
                    commands, observations, engine.actions, engine.inputs):
                assert float(command['commanded_force_x_normalized']) == pytest.approx(float(actual_action[0, 0]))
                assert float(observation['obs_position_x_norm']) == pytest.approx(float(actual_input[0, 0]))
    baseline, recorded = flights
    assert baseline[1:] == recorded[1:]  # Original telemetry and episode CSV stay byte-for-byte identical.
    assert baseline[0].observation_builds == recorded[0].observation_builds
    assert torch.equal(torch.cat(baseline[0].inputs), torch.cat(recorded[0].inputs))
    assert torch.equal(torch.cat(baseline[0].actions), torch.cat(recorded[0].actions))
