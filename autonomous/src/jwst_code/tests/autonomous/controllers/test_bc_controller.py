"""Causal feature parity, separate datasets and offline training; fixtures do not certify native flight."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations
from autonomous.behavior_cloning.bc_model import FRAME_SIZE, HistoryEncoder, load_checkpoint
from autonomous.behavior_cloning.p3_train import split_episodes, train_candidate
from autonomous.controllers.bc_controller import BCFlightController
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig


def policy_inputs(position=35.0, phase=MissionPhase.INSPECT):
    obs = torch.zeros((1, 18), dtype=torch.float32)
    obs[:, 0], obs[:, 6] = position / 50, 1.0
    return {"observation": obs, "navigation_goal": torch.tensor([[0., 1., 0.]]),
            "pointing_direction": torch.tensor([[-1., 0., 0.]]), "inspection_enabled": torch.tensor([True]),
            "flight_phase": torch.tensor([int(phase)]), "orbit_normal": torch.tensor([[0., 0., 1.]]),
            "hover_position_m": torch.tensor([[25., 0., 0.]])}


def fixture_dataset(directory, *, episodes=6, history_steps=2):
    mission = FreeFlyerConfig()
    parameters = ScriptedControllerConfig()
    writer = DemonstrationWriter(directory, mission, parameters, history_steps=history_steps,
                                 provenance={"test_fixture": True})
    teacher = ScriptedFlightController(mission, parameters)
    for episode in range(1, episodes + 1):
        writer.begin_episode(episode, 100 + episode)
        teacher.reset()
        for step in range(12):
            inputs = policy_inputs(25.0 + episode * .1 + step * .01)
            action = teacher.act(**inputs)
            writer.before_action(episode, 100 + episode, step, inputs, action)
            writer.after_step(step + 1)
        # Deliberate fixture qualification exercises IO/training; no simulated trajectory is claimed.
        writer.end_episode(completed=True, assessment={"feasible": True, "fixture_only": True})
    writer.close(status="completed")
    return mission


def test_history_has_context_previous_action_and_no_label_leakage():
    encoder = HistoryEncoder(FreeFlyerConfig(), 2)
    inputs = policy_inputs(26, MissionPhase.HOVER)
    first = encoder.encode(inputs)
    assert first.shape == (1, FRAME_SIZE * 2)
    assert torch.count_nonzero(first[:, :FRAME_SIZE]) == 0
    assert torch.count_nonzero(first[:, -6:]) == 0
    assert first[0, FRAME_SIZE + 35].item() == pytest.approx(-1 / 50)
    action = torch.full((1, 6), .3)
    encoder.record_action(action)
    action.zero_()
    second = encoder.encode(inputs)
    assert torch.allclose(second[:, -6:], torch.full((1, 6), .3))
    encoder.reset()
    assert torch.equal(encoder.encode(inputs), first)
    changed = policy_inputs(26, MissionPhase.ABORT)
    encoder.reset()
    assert not torch.equal(encoder.encode(changed), first)


def test_missing_guidance_and_invalid_quaternions_are_rejected():
    encoder = HistoryEncoder(FreeFlyerConfig())
    inputs = policy_inputs()
    inputs.pop("flight_phase")
    with pytest.raises(ValueError, match="flight_phase"):
        encoder.encode(inputs)
    inputs = policy_inputs()
    inputs["observation"][:, 6] = 0
    with pytest.raises(ValueError, match="quaternion"):
        encoder.encode(inputs)


def test_dataset_commit_pairing_partial_exclusion_and_hash_check(tmp_path):
    root = tmp_path / "data"
    writer = DemonstrationWriter(root, FreeFlyerConfig(), ScriptedControllerConfig(), history_steps=1)
    writer.begin_episode(1, 10)
    writer.before_action(1, 10, 0, policy_inputs(), torch.ones(1, 6))
    with pytest.raises(ValueError, match="completed physics"):
        writer.after_step(2)
    writer.after_step(1)
    writer.end_episode(completed=True, assessment={"feasible": True})
    writer.begin_episode(2, 11)
    writer.before_action(2, 11, 0, policy_inputs(), torch.zeros(1, 6))
    writer.close(status="failed")
    manifest, episodes = load_demonstrations(root)
    assert len(episodes) == 1 and manifest["episodes"][1]["samples"] == 0
    np.testing.assert_array_equal(episodes[0]["actions"], np.ones((1, 6)))
    (root / "episode_00001.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_demonstrations(root)


def test_training_split_normalization_reload_and_mission_mismatch(tmp_path):
    torch.set_num_threads(2)
    mission = fixture_dataset(tmp_path / "data")
    manifest, episodes = load_demonstrations(tmp_path / "data")
    splits = split_episodes(episodes, 17)
    seed_sets = [{entry["seed"] for entry in values} for values in splits.values()]
    assert all(not first & second for index, first in enumerate(seed_sets) for second in seed_sets[index + 1:])
    report = train_candidate(tmp_path / "data", tmp_path / "model", epochs=12, patience=12, learning_rate=.01,
                      seed=17, hidden_sizes=(32, 32), batch_size=16)
    model, payload = load_checkpoint(tmp_path / "model/policy.pt")
    expected_mean = np.concatenate([entry["features"] for entry in splits["train"]]).mean(axis=0)
    np.testing.assert_allclose(model.feature_mean.numpy(), expected_mean, atol=1e-6)
    assert report["best_validation_mse"] < report["history"][0]["validation"]["mse"]
    assert report["closed_loop_validation"] == "not_run"
    progress = json.loads((tmp_path / "model/training_progress.json").read_text())
    assert progress["state"] == "completed" and progress["history"] == report["history"]
    assert progress["best_epoch"] == report["best_epoch"] and progress["device"] == "cpu"
    controller = BCFlightController(mission, str(tmp_path / "model/policy.pt"))
    inputs = policy_inputs(25.1)
    direct = model(HistoryEncoder(mission, 2).encode(inputs))
    assert torch.allclose(controller.act(**inputs), direct)
    controller.reset()
    assert torch.allclose(controller.act(**inputs), direct)
    assert torch.isfinite(direct).all() and direct.abs().max() <= 1
    with pytest.raises(ValueError, match="contract differs"):
        BCFlightController(replace(mission, max_thrust_n=1), str(tmp_path / "model/policy.pt"))
    from interface.isaac.isaac_policy import isaac_bc

    args = SimpleNamespace(checkpoint=str(tmp_path / "model/policy.pt"), experiment_plan=None)
    restored = isaac_bc.configure_mission(replace(mission, max_thrust_n=2, max_torque_nm=1,
                                                velocity_limit_mps=.6, angular_velocity_limit_radps=.1,
                                                coverage_half_angle_deg=55), args)
    assert restored == mission
    assert payload['planning_parameters']['coverage_half_angle_deg'] == mission.coverage_half_angle_deg
    adapter_controller, metadata = isaac_bc.create_controller(SimpleNamespace(mission_cfg=restored, device="cpu"), args)
    assert torch.allclose(adapter_controller.act(**inputs), direct)
    for overrides in ({"max_torque_nm": 5}, {"velocity_limit_mps": .6}, {"angular_velocity_limit_radps": .1}):
        args.experiment_plan = {"parameters": overrides}
        with pytest.raises(ValueError, match="control-limit contract"):
            isaac_bc.configure_mission(mission, args)
    args.experiment_plan = {'parameters': {'coverage_half_angle_deg': 55}}
    with pytest.raises(ValueError, match='trained planner configuration'):
        isaac_bc.configure_mission(mission, args)
    payload["feature_schema"] = "wrong-version"
    torch.save(payload, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="feature schema"):
        load_checkpoint(tmp_path / "bad.pt")


def test_split_groups_duplicate_initial_conditions_together():
    episodes = [{"seed": seed, "episode": index} for index, seed in enumerate([10, 10, 11, 12, 13, 14])]
    splits = split_episodes(episodes, 20)
    assert sum(any(entry["seed"] == 10 for entry in values) for values in splits.values()) == 1
    with pytest.raises(ValueError, match="three qualified"):
        split_episodes(episodes[:3], 20)


def test_engine_setup_reads_checkpoint_and_constructs_network_once(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import bc_model
    from interface.isaac.isaac_policy import isaac_bc

    mission = FreeFlyerConfig()
    contract = bc_model.mission_contract(mission)
    network = bc_model.BCNetwork(FRAME_SIZE, (32,))
    path = tmp_path / 'policy.pt'
    payload = {'schema': bc_model.CHECKPOINT_SCHEMA, 'feature_schema': bc_model.FEATURE_SCHEMA,
               'frame_size': FRAME_SIZE, 'history_steps': 1, 'hidden_sizes': [32],
               'mission_contract': contract, 'contract_hash': bc_model.contract_hash(contract),
               'state_dict': network.state_dict()}
    torch.save(payload, path)
    loads, builds = [], []
    original_load, original_network = torch.load, bc_model.BCNetwork

    def load(*args, **kwargs):
        loads.append(args[0])
        return original_load(*args, **kwargs)

    def build(*args, **kwargs):
        builds.append(args)
        return original_network(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', load)
    monkeypatch.setattr(bc_model, 'BCNetwork', build)
    args = SimpleNamespace(checkpoint=str(path))
    restored = isaac_bc.configure_mission(mission, args)
    assert len(loads) == 1 and not builds
    controller, _ = isaac_bc.create_controller(SimpleNamespace(mission_cfg=restored, device='cpu'), args)
    assert len(loads) == len(builds) == 1 and not hasattr(args, '_bc_checkpoint')
    inputs = policy_inputs()
    torch.testing.assert_close(controller.act(**inputs), network(HistoryEncoder(mission, 1).encode(inputs)))
    payload['state_dict']['feature_std'][0] = 0
    torch.save(payload, path)
    with pytest.raises(ValueError, match='standard deviations'):
        isaac_bc.configure_mission(mission, args)
    # Tensor-only deserialization is not enough: finite float64 data may be invalid after float32 conversion.
    payload['state_dict']['feature_std'] = torch.full((FRAME_SIZE,), 1e-300, dtype=torch.float64)
    torch.save(payload, path)
    with pytest.raises(ValueError, match='after dtype conversion'):
        load_checkpoint(path)
    payload['state_dict']['feature_std'] = torch.ones(FRAME_SIZE)
    payload['state_dict']['feature_mean'] = torch.full((FRAME_SIZE,), 1e300, dtype=torch.float64)
    torch.save(payload, path)
    with pytest.raises(ValueError, match='after dtype conversion'):
        load_checkpoint(path)


def test_group1_checkpoint_rejects_valve_dynamics_even_when_command_scales_match(tmp_path):
    """Equal body/limits cannot make an ideal-controller checkpoint valid for delayed pulsed valves."""
    from autonomous.behavior_cloning.bc_model import (
        BCNetwork, CHECKPOINT_SCHEMA, FEATURE_SCHEMA, contract_hash, mission_contract,
    )
    from interface.group1.group1_inspector import inspector_mission

    physical = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    ideal = replace(physical, thruster_model=None)
    contract = mission_contract(ideal)
    model = BCNetwork(FRAME_SIZE, hidden_sizes=(32,))
    path = tmp_path / 'fixture.pt'
    torch.save({'schema': CHECKPOINT_SCHEMA, 'feature_schema': FEATURE_SCHEMA, 'frame_size': FRAME_SIZE,
                'history_steps': 1, 'hidden_sizes': [32], 'mission_contract': contract,
                'contract_hash': contract_hash(contract), 'state_dict': model.state_dict()}, path)
    BCFlightController(ideal, str(path))
    with pytest.raises(ValueError, match='contract differs'):
        BCFlightController(physical, str(path))
