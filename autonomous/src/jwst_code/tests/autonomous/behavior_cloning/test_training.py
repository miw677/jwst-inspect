"""Offline training, held-out splits and saved-policy parity; fixtures do not certify native flight."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.p2_dataset import load_demonstrations
from autonomous.behavior_cloning.bc_model import HistoryEncoder, load_checkpoint
from autonomous.behavior_cloning.p3_train import split_episodes, train_candidate
from autonomous.controllers.bc_controller import BCFlightController
from tests.autonomous.behavior_cloning.fixtures import fixture_dataset, policy_inputs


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
    training_env = controller.metadata["training_env"]
    assert training_env == payload["training_env"] == report["training_env"]
    assert training_env["render_condition"] == "not_in_loop"
    assert training_env["seeds"]["train"] == sorted(int(entry["seed"]) for entry in splits["train"])
    assert json.loads((tmp_path / "model/training_env.json").read_text()) == training_env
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


def test_checkpoint_saved_before_training_records_existed_still_reports_its_training_environment(tmp_path):
    """Older policy.pt files carry no training_env; the controller derives it from the stored seed splits."""
    torch.set_num_threads(2)
    mission = fixture_dataset(tmp_path / "data")
    train_candidate(tmp_path / "data", tmp_path / "model", epochs=2, patience=2, learning_rate=.01,
                    seed=17, hidden_sizes=(16,), batch_size=16)
    _, payload = load_checkpoint(tmp_path / "model/policy.pt")
    current = payload.pop("training_env")
    torch.save(payload, tmp_path / "legacy.pt")
    derived = BCFlightController(mission, str(tmp_path / "legacy.pt")).metadata["training_env"]
    assert derived["seeds"] == current["seeds"] and derived["render_condition"] == "not_in_loop"
    assert derived["scene"] is None  # the scene is only known when training wrote the record itself
