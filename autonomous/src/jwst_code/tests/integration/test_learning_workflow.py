"""Run the real loop, Scripted teacher, assessment, recorder and dataset against an explicit physics double."""
import csv
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest
from tests.helpers import native_environment_config_builder
import torch

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA
from autonomous.evaluation.recorder import TELEMETRY_CSV_COLUMNS, EPISODE_CSV_COLUMNS
from interface.isaac import isaac_simulation_adapter as runtime
from launchers.run_autonomous import build_parser
from tests.autonomous.behavior_cloning.fixtures import good_row, policy_inputs


@pytest.mark.parametrize("outcome", ["completed", "stopped", "failed"])
@pytest.mark.parametrize("collection", [False, True])
@pytest.mark.parametrize("compensated", [False, True])
def test_native_adapter_pairs_pre_action_data_and_preserves_partial_runs(
        tmp_path, monkeypatch, outcome, collection, compensated):
    """Synthetic states test callback order and IO, not the physical quality of any teacher."""
    # The family name selects only the demonstration admission rule (nominal requires no maneuver kind); the
    # Hover cycle still exercises scheduling, compensation and pre-action pairing.
    plan = {"schema": EXPERIMENT_SCHEMA, "parameters": {}, "scenarios": [
        {"name": "nominal_1", "seed": 51, "commands": [
            {"command": "hover", "phase": "inspect", "delay_steps": 1},
            {"command": "continue_inspection", "phase": "hover", "delay_steps": 55,
             "after_event": "hover_completed_event"},
        ]},
    ]}
    if collection:
        plan['scenarios'][0].update(collection=True, episode_steps=100)
    if compensated:
        plan['scenarios'][0].pop('episode_steps', None)
        plan['scenarios'][0]['base_steps'] = 100
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    frames, applied, closed, instances = [], [], [], []

    class Environment:
        device, num_envs, step_dt = "cpu", 1, .1

        def __init__(self, cfg):
            self.mission_cfg = cfg.mission
            self.step_count = 0
            instances.append(self)

        def get_scene_metadata(self):
            return {"scene_source": "simple", "fixture_only": True}

        def reset(self, seed):
            assert seed == 51
            self.step_count, self.phase, self.events = 0, MissionPhase.INSPECT, {}
            self.limit = 65
            return {"policy": policy_inputs()["observation"]}, {}

        def set_abort_trigger_step(self, step):
            assert step == -1

        def set_episode_step_limit(self, steps):
            self.limit = steps

        def flight_state(self):
            return {"phase": "hover" if self.phase == MissionPhase.HOVER else "inspect"}

        def note_runtime_failure(self, reason):
            assert reason == "fixture physics failure"
            return {**self.flight_state(), "safety_failed": True}

        def request_flight_command(self, command):
            self.phase = MissionPhase.HOVER if command == "hover" else MissionPhase.INSPECT
            event = "hover_completed_event" if command == "hover" else "hover_inspect_completed_event"
            self.events = {event: True}
            return {"accepted": True}

        def get_controller_inputs(self, observation):
            inputs = policy_inputs(25.0 + self.step_count * .01, self.phase)
            inputs["observation"] = observation["policy"]
            frames.append(inputs["observation"].clone())
            return inputs

        def step(self, action):
            if outcome == "failed" and self.step_count == 3:
                raise RuntimeError("fixture physics failure")
            applied.append(action.detach().clone())
            self.step_count += 1
            self.row = good_row(self.step_count, phase=self.flight_state()["phase"],
                                hover_position_error_m=.01, unique_coverage_fraction=.2 if collection else 1,
                                **self.events)
            self.events = {}
            next_observation = policy_inputs(25.0 + self.step_count * .01)["observation"]
            return {"policy": next_observation}, 0, torch.tensor([False]), torch.tensor([self.step_count >= self.limit]), {}

        def get_last_telemetry(self):
            return self.row

        def close(self):
            closed.append("environment")

    config = lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
                                     mission=FreeFlyerConfig())
    monkeypatch.setitem(sys.modules, "interface.isaac.isaac_physx_bridge",
                        SimpleNamespace(IsaacInspectionEnv=Environment,
                                        build_environment_config=native_environment_config_builder(config)))
    monkeypatch.setattr(runtime, "select_overview_camera", lambda metadata: None)
    monkeypatch.setattr(runtime, "_create_group2_capture", lambda *args: None)
    monkeypatch.setattr(runtime, "FlightControl", lambda path, **kwargs: SimpleNamespace(
        command=lambda: "run", consume_flight_request=lambda: None, close=lambda: closed.append("control"),
        checkpoint=lambda recorder: not (outcome == "stopped" and instances[0].step_count >= 3),
        publish_capture=lambda **kwargs: None, capture_status={},
    ))
    from autonomous.environment import flight_loop

    monkeypatch.setattr(flight_loop, "build_telemetry_row", lambda row, **kwargs: row)
    args = build_parser().parse_args([
        "--scene-source", "simple", "--flight-experiment", str(plan_path), "--run-id", "fixture",
        "--out-dir", str(tmp_path / "metrics"), "--bc-dataset-dir", str(tmp_path / "dataset"),
        "--gate-min-episodes", "1",
    ])
    args.device, args.backend = "cpu", "explicit_test_double"
    if collection or compensated:
        args.max_steps = 100
    run_config = runtime.prepare_run_arguments(args)
    if outcome == "failed":
        with pytest.raises(RuntimeError, match="fixture physics failure"):
            runtime.run_isaac_simulation(args, run_config=run_config)
    else:
        runtime.run_isaac_simulation(args, run_config=run_config)
        assessment = json.loads((tmp_path / "metrics/flight_assessment.json").read_text())
        assert assessment["aggregate"]["feasible"] == (outcome == "completed" and not collection)
        with (tmp_path / "metrics/episodes.csv").open(newline="") as stream:
            final_episode = next(csv.DictReader(stream))
        summary = assessment["episodes"][0]["summary"]
        assert summary["episode_status"] == final_episode["episode_status"] == outcome
        assert str(summary["partial"]) == final_episode["partial"] == str(outcome == "stopped")
        assert summary["termination_reason"] == final_episode["termination_reason"]
        if outcome == "stopped":
            assert summary["termination_reason"] == "manual_stop"
    manifest = json.loads((tmp_path / "dataset/manifest.json").read_text())
    assert manifest["status"] == outcome
    assert manifest["episodes"][0]["qualified"] == (outcome == "completed")
    assert manifest['admission_policy'] == ('safe_demonstrations' if collection else 'flight_qualification')
    assert manifest["provenance"]["source_sha256"]["autonomous/controllers/scripted_controller.py"]
    with np.load(tmp_path / "dataset/episode_00001.npz") as shard:
        np.testing.assert_allclose(shard["inputs"][:, 0:18], torch.cat(frames[:len(applied)]).numpy())
        np.testing.assert_allclose(shard["actions"], torch.cat(applied).numpy())
        assert shard["phases"][0] == int(MissionPhase.INSPECT)
        assert shard["phases"][1] == int(MissionPhase.HOVER)
        assert len(shard["steps"]) == ((157 if compensated else 65) if outcome == "completed" else 3)
    if compensated:
        status = json.loads((tmp_path / 'metrics/status.json').read_text())
        budget = status['flight_budgets']['1']
        assert budget['actual_steps'] == (157 if outcome == 'completed' else 3)
        assert budget['base_steps'] == 100
        assert budget['base_steps_used'] == (100 if outcome == 'completed' else 1)
        assert budget['maneuver_steps'] == (57 if outcome == 'completed' else 2)
    for filename, columns in (("telemetry.csv", TELEMETRY_CSV_COLUMNS), ("episodes.csv", EPISODE_CSV_COLUMNS)):
        with (tmp_path / "metrics" / filename).open(newline="") as stream:
            assert next(csv.reader(stream)) == list(columns)
    if outcome == "failed":
        with (tmp_path / "metrics/telemetry.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 3 and rows[-1]["safety_failed"] == "True"
        assert rows[-1]["episode_status"] == "failed"
    assert closed == ["control", "environment"]


def test_collection_plan_budget_must_match_native_configuration(tmp_path):
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps({'schema': EXPERIMENT_SCHEMA, 'parameters': {}, 'scenarios': [
        {'name': 'nominal_1', 'seed': 1, 'commands': [], 'collection': True, 'episode_steps': 100}]}))
    args = build_parser().parse_args(['--scene-source', 'simple', '--flight-experiment', str(path),
                                      '--max-steps', '200'])
    with pytest.raises(ValueError, match='matching native run base/fixed step budget'):
        runtime.prepare_run_arguments(args)
