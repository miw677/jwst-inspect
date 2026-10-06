"""Exercise the common command/controller/recording loop with CPU integration, not a native PhysX claim."""
import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from autonomous.controllers.manual_controller import ManualFlightController
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.flight_loop import run_inspection
from interface.flight_control import FlightControl
from tests.helpers import recorder


@pytest.mark.parametrize('native_auto_reset', [False, True])
@pytest.mark.parametrize('u2_enabled', [False, True])
def test_automatic_manual_automatic_preserves_episode_and_csv(tmp_path, monkeypatch, native_auto_reset, u2_enabled):
    cfg = replace(FreeFlyerConfig(), episode_length_steps=12, continuous_inspection=False)

    class Engine:
        def __init__(self):
            self.task = InspectionEnvironment(cfg)
            self.task.enable_interactive_recovery()
            self.resets = 0
            self.telemetry_reads = 0

        def reset(self, seed):
            self.resets += 1
            self.task.reset(seed=seed)
            self.current = TargetRelativeState(torch.tensor([[35., 0., 0.]]), torch.tensor([[0., 0., 0., 1.]]),
                                               torch.zeros((1, 3)), torch.zeros((1, 3)))
            self.steps = 0
            return self.task.build_policy_observation(self.current), {}

        def set_abort_trigger_step(self, step):
            self.task.set_abort_trigger_step(step)

        def compensate_manual_step(self):
            self.task.compensate_manual_step()

        def set_manual_control(self, active):
            self.task.set_manual_control(active)

        def request_manual_recovery(self):
            return self.task.request_manual_recovery(self.current)

        def get_controller_inputs(self, observation):
            return self.task.get_controller_inputs(observation, self.current)

        def flight_state(self):
            return self.task.flight_state()

        def get_last_telemetry(self):
            self.telemetry_reads += 1
            return self.task.get_last_telemetry()

        def step(self, action):
            force, _ = self.task.prepare_action(action)
            self.current.linear_velocity_mps.add_(force * cfg.dt_s / cfg.mass_kg)
            self.current.position_m.add_(self.current.linear_velocity_mps * cfg.dt_s)
            self.steps += 1
            reward, done, timeout = self.task.step(self.current, torch.tensor([self.steps]), step_id=self.steps)
            if native_auto_reset and bool((done | timeout).any()):
                self.task.reset(preserve_terminal=True)
            return self.task.build_policy_observation(self.current), reward, done, timeout, {}

    engine = Engine()
    records, control = recorder(tmp_path, cfg), FlightControl(tmp_path)
    manual, automatic = ManualFlightController(cfg), ScriptedFlightController(cfg)
    args = SimpleNamespace(episodes=1, seed=5, abort_every=0, abort_trigger_step=-1, backend="cpu_test")
    append = records.append

    def append_and_command(row):
        append(row)
        control.publish_operator(control.operator_status, force=True)
        control._operator_poll = 0  # Deterministic command polling for faster-than-wall-time CPU steps.
        if row["step"] == 1:
            FlightControl.request(tmp_path, "manual")
        elif row["step"] == 2:
            FlightControl.request(tmp_path, "manual_input", move=[0, 1, 0])
        elif row["step"] == 5:
            FlightControl.request(tmp_path, "automatic")

    monkeypatch.setattr(records, "append", append_and_command)
    handoff = None
    if u2_enabled:
        from interface.group2.u2_recording import U2FlightRecorder

        handoff = U2FlightRecorder(tmp_path / 'u2', run_id='cpu-manual-test', mission=cfg,
                                  source_metadata={'backend': 'cpu_test'})

    def begin(episode, seed):
        if handoff is not None:
            handoff.begin_episode(episode, seed, engine.current, engine.flight_state()['phase'])

    try:
        run_inspection(args, engine, automatic, records, control=control, manual_controller=manual,
                       on_episode_start=begin,
                       on_transition_start=handoff.record_action if handoff is not None else None,
                       on_step_end=handoff.after_step if handoff is not None else None,
                       on_episode_end=handoff.end_episode if handoff is not None else None)
    finally:
        if handoff is not None:
            handoff.close(status=records.state)
        control.close()
        if not records.closed:
            records.finish(state="failed")
    assert engine.resets == 1 and engine.steps == 16
    assert engine.telemetry_reads == 16
    assert control.operator_status['step'] == 16
    assert control.operator_status['manual_steps'] == 4
    assert control.operator_status['automatic_steps'] == 12
    assert control.operator_status['dt_s'] == pytest.approx(cfg.dt_s)
    assert control.operator_status['recovery_state'] == 'failed'
    assert control.operator_status['recovery_event'] == 'failed'
    assert control.operator_status['safety_failed'] is True
    if native_auto_reset:
        assert engine.task.flight_state()['step'] == 0
        assert engine.task.flight_state()['recovery_state'] == 'idle'
    with (tmp_path / "telemetry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["control_mode"] for row in rows] == ["automatic"] + ["manual"] * 4 + ["automatic"] * 11
    assert {row["episode_id"] for row in rows} == {"1"}
    assert [int(row["step"]) for row in rows] == list(range(1, 17))
    assert rows[-1]["manual_assisted"] == "True" and rows[-1]["task_success"] == ""
    assert int(rows[-1]["manual_steps"]) == 4
    assert int(rows[-1]["automatic_steps"]) == 12
    assert rows[-1]["time_out"] == "True"
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert rows[-1]["recovery_state"] == "failed"
    assert "budget" in rows[-1]["recovery_failure"]
    assert gate["applicable"] is False and gate["gate_green"] is False
    if handoff is not None:
        from interface.group2.u2_validation import validate_package

        report = validate_package(tmp_path / 'u2')
        assert not report.failed, report.text()
        truth_path = next((tmp_path / 'u2').rglob('truth_state.csv'))
        with truth_path.open(newline='') as stream:
            truth = list(csv.DictReader(stream))
        assert len(truth) == 17  # Includes reset s0; the terminal state survives the native auto-reset double.
        assert float(truth[-1]['position_x_m']) == pytest.approx(float(rows[-1]['position_x_m']))


@pytest.mark.parametrize("reserved", ["on_action", "scenario_scheduler", "action_transform"])
def test_learning_and_assessment_cannot_accept_manual_actions(reserved):
    with pytest.raises(ValueError, match="automated assessment or training"):
        run_inspection(None, None, None, None, control=None, manual_controller=object(), **{reserved: object()})
