"""Offline training, held-out splits and saved-policy parity; fixtures do not certify native flight."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autonomous.behavior_cloning import feedback_probes
from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations
from autonomous.behavior_cloning.bc_model import FEATURE_SCHEMA, FRAME_SIZE, FeatureEncoder, load_checkpoint
from autonomous.behavior_cloning.p3_train import (
    ACTION_SCALE_FLOOR, PreparedTrainingData, action_error_scale, evaluate_actions, phase_sampling_weights,
    split_episodes, train_candidate,
)
from autonomous.controllers.bc_controller import BCFlightController
from tests.autonomous.behavior_cloning.data_bc_v3.viewpoint_states import viewpoint_states
from tests.autonomous.behavior_cloning.fixtures import (
    cruise_dataset, cruise_states, cruise_teacher_config, fixture_dataset, policy_inputs, tensor_body_mission,
)


def test_training_split_normalization_reload_and_mission_mismatch(tmp_path):
    torch.set_num_threads(2)
    mission = fixture_dataset(tmp_path / "data")
    manifest, episodes = load_demonstrations(tmp_path / "data")
    splits = split_episodes(episodes, 17)
    seed_sets = [{entry["seed"] for entry in values} for values in splits.values()]
    assert all(not first & second for index, first in enumerate(seed_sets) for second in seed_sets[index + 1:])
    data = PreparedTrainingData(tmp_path / "data", 17)
    report = train_candidate(tmp_path / "data", tmp_path / "model", epochs=12, patience=12, learning_rate=.01,
                      seed=17, hidden_sizes=(32, 32), batch_size=16, training_data=data)
    model, payload = load_checkpoint(tmp_path / "model/policy.pt")
    # Normalization covers the recorded rows and the relabelled copies; the error scale only the recorded rows.
    train_frames = data.tensors()["train"][0]
    np.testing.assert_allclose(model.feature_mean.numpy(), train_frames.mean(dim=0).numpy(), atol=1e-5)
    # The fixture teacher saturates on these rows, so every relabelled copy is dropped here; surviving copies are
    # exercised by test_training_appends_surviving_relabelled_copies_after_the_recorded_rows.
    relabelled = report["splits"]["train"]["relabelled"]
    assert 0 < relabelled["requested"] and 0 <= relabelled["kept"] <= relabelled["requested"]
    assert len(train_frames) == relabelled["recorded_rows"] + relabelled["kept"]
    # The validation split's 12 inspection rows are all gate probe rows, so no relabelled copy may descend from them.
    validation = report["splits"]["validation"]["relabelled"]
    assert validation["excluded_rows"] == validation["recorded_rows"] == 12
    assert validation["requested"] == validation["kept"] == 0 and validation["phase_samples"] == {}
    assert len(data.tensors()["validation"][0]) == validation["recorded_rows"]
    assert payload["training_relabel"] == report["training_relabel"]
    assert report["training_relabel"]["schema"] == relabelled["schema"]
    assert report["history"][0]["validation"]["recorded"]["rows"] == report["splits"]["validation"]["samples"]
    best = report["history"][report["best_epoch"] - 1]
    assert report["best_validation_recorded_mse"] == best["validation"]["recorded"]["scaled_mse"]
    assert report["best_validation_mse"] < report["history"][0]["validation"]["scaled_mse"]
    assert report["best_validation_mse"] == min(entry["validation"]["scaled_mse"] for entry in report["history"])
    train_actions = torch.from_numpy(np.concatenate([entry["actions"] for entry in splits["train"]]))
    objective = report["training_objective"]
    assert objective["loss"] == "component_scaled_mse_v1" and objective["phase_balance_power"] == .5
    np.testing.assert_allclose(objective["action_scale"], action_error_scale(train_actions).numpy(), rtol=1e-6)
    assert payload["training_objective"] == objective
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
    direct = model(FeatureEncoder(mission).encode(inputs))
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


def test_training_appends_surviving_relabelled_copies_after_the_recorded_rows(tmp_path, monkeypatch):
    """Unsaturated cruise rows keep copies in both splits; selection sees them, the recorded figures do not."""
    torch.set_num_threads(2)
    cruise_dataset(tmp_path / "data")
    # The gate's probe rows are excluded as validation parents; with a 60-row validation split every inspection row
    # would be a probe row, so the probe sample is shrunk to leave candidates.
    monkeypatch.setattr(feedback_probes, "SAMPLE_ROWS", 10)
    data = PreparedTrainingData(tmp_path / "data", 17)
    tensors = data.tensors()
    for name in ("train", "validation"):
        relabelled = data.split_report[name]["relabelled"]
        samples = data.split_report[name]["samples"]
        assert 0 < relabelled["kept"] <= relabelled["requested"]
        assert all(len(value) == samples + relabelled["kept"] for value in tensors[name])
        torch.testing.assert_close(tensors[name][1][:samples], torch.from_numpy(data.rows(name, "actions")))
    assert data.split_report["validation"]["relabelled"]["excluded_rows"] == 10
    assert data.split_report["train"]["relabelled"]["excluded_rows"] == 0
    report = train_candidate(tmp_path / "data", tmp_path / "model", epochs=3, patience=3, learning_rate=.01,
                             seed=17, hidden_sizes=(16,), batch_size=16, training_data=data)
    model, payload = load_checkpoint(tmp_path / "model/policy.pt")
    samples = data.split_report["validation"]["samples"]
    best = report["history"][report["best_epoch"] - 1]["validation"]
    assert best["rows"] == len(tensors["validation"][0]) and best["recorded"]["rows"] == samples
    assert report["training_data_bytes"] == sum(value.numel() * value.element_size()
                                                for name in ("train", "validation") for value in tensors[name])
    scale = torch.tensor(payload["training_objective"]["action_scale"])
    recorded_only = evaluate_actions(model, tuple(value[:samples] for value in tensors["validation"]), device="cpu",
                                     action_scale=scale)
    assert best["recorded"]["scaled_mse"] == pytest.approx(recorded_only["scaled_mse"], rel=1e-6)
    assert best["recorded"]["scaled_mse"] != best["scaled_mse"]
    assert report["best_validation_recorded_mse"] == best["recorded"]["scaled_mse"]
    # Normalization covers recorded rows and copies; the error scale only the recorded rows.
    np.testing.assert_allclose(model.feature_mean.numpy(), tensors["train"][0].mean(dim=0).numpy(), atol=1e-5)
    np.testing.assert_allclose(payload["training_objective"]["action_scale"],
                               action_error_scale(torch.from_numpy(data.rows("train", "actions"))).numpy(), rtol=1e-6)
    # The seeded sample is reproducible, so a resumed job rebuilds the identical identity (splits incl. parents).
    rebuilt = PreparedTrainingData(tmp_path / "data", 17)
    assert rebuilt.split_report == data.split_report == payload["splits"]
    assert all(torch.equal(a, b) for name in ("train", "validation")
               for a, b in zip(rebuilt.tensors()[name], tensors[name]))


def test_objective_scales_each_command_and_softens_phase_balance():
    """Tiny torques get the same relative weight as forces; rare phases are oversampled, not equalized."""
    actions = torch.zeros((4, 6))
    actions[:, :3] = torch.tensor([[.2], [-.2], [.2], [-.2]])
    actions[:, 3] = torch.tensor([.01, -.01, .01, -.01])
    actions[:, 4] = .0001                        # nearly silent: held at the floor, not upweighted further
    scale = action_error_scale(actions)
    np.testing.assert_allclose(scale[:4].numpy(), [.2, .2, .2, .01], rtol=1e-6)
    assert scale[4] == scale[5] == pytest.approx(ACTION_SCALE_FLOOR)
    phases = torch.tensor([2] * 100 + [0] * 4)   # 100 inspection rows, 4 approach rows
    weights = phase_sampling_weights(phases)
    approach_share = float(weights[phases == 0].sum() / weights.sum())
    assert approach_share == pytest.approx(1 / 6)  # 4 * 4**-.5 / (4 * 4**-.5 + 100 * 100**-.5); equalized was 1/2
    # Phase x guided strata: without guided rows the weights are the phase-only ones.
    assert torch.equal(phase_sampling_weights(phases, torch.zeros(104, dtype=torch.bool)), weights)
    phases = torch.tensor([2] * 100 + [2] * 4 + [0] * 4)
    guided = torch.tensor([False] * 100 + [True] * 4 + [False] * 4)
    weights = phase_sampling_weights(phases, guided)
    assert float(weights[guided].sum() / weights.sum()) == pytest.approx(1 / 7)  # 2 / (10 + 2 + 2)
    assert float(phase_sampling_weights(phases)[guided].sum() / phase_sampling_weights(phases).sum()) < 1 / 7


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


def mixed_dataset(directory, *, episodes=8, rows=60):
    """Qualified shards alternating Total cruise and regional viewpoint rows (some in the pole cap), labelled by
    their teachers; no simulated trajectory is claimed."""
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    writer = DemonstrationWriter(directory, mission, policy, provenance={"test_fixture": True})
    for episode in range(1, episodes + 1):
        guided = episode % 2 == 0
        inputs, actions = (viewpoint_states if guided else cruise_states)(mission, policy, rows, seed=episode)
        polar = torch.arange(rows) % 6 == 0 if guided else None
        writer.begin_episode(episode, 100 + episode)
        writer.append_encoded_block(inputs=writer.encoder.pack(inputs).numpy(), actions=actions.numpy(),
                                    phases=inputs["flight_phase"].numpy(), steps=np.arange(rows),
                                    polar_cap=None if polar is None else polar.numpy())
        writer.end_episode(completed=True, assessment={"feasible": True, "fixture_only": True})
    writer.close(status="completed")
    return mission, policy


def test_training_on_total_and_viewpoint_rows_balances_strata_and_serves_guidance(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    mission, policy = mixed_dataset(tmp_path / "data")
    monkeypatch.setattr(feedback_probes, "SAMPLE_ROWS", 10)
    data = PreparedTrainingData(tmp_path / "data", 17)
    guided_episodes = {name: [entry for entry in selected if entry["episode"] % 2 == 0]
                       for name, selected in data.splits.items()}
    for name, selected in data.splits.items():
        report = data.split_report[name]
        guided = sum(entry["samples"] for entry in guided_episodes[name])
        assert report["guided_samples"] == ({"2": guided} if guided else {})
        assert report["phase_samples"] == {"2": report["samples"]}
        assert data.rows(name, "polar_cap").sum() == sum(entry["polar_cap"].sum() for entry in guided_episodes[name])
    train = data.split_report["train"]["relabelled"]
    assert train["guided_rows"] > 0 and train["kinds_applied"]["goal_arc"] > 0
    assert train["kinds_applied"]["target_attitude"] > 0 and train["polar_rows_skipped"] > 0
    # Validation copies never descend from probe rows: ten per populated Inspect stratum, pole-cap rows excepted.
    validation = data.split_report["validation"]["relabelled"]
    strata = feedback_probes.probe_strata(data.rows("validation", "phases"), data.rows("validation", "inputs"),
                                          data.rows("validation", "polar_cap"))
    assert validation["excluded_rows"] == sum(len(rows) for _, rows in strata.values())
    report = train_candidate(tmp_path / "data", tmp_path / "model", epochs=2, patience=2, learning_rate=.01,
                             seed=17, hidden_sizes=(16,), batch_size=16, training_data=data)
    assert report["training_objective"]["balance_strata"] == "phase_x_guided"
    assert report["feedback_sensitivity"]["schema"] == "jwst-bc-feedback-sensitivity-v2"
    assert set(report["feedback_sensitivity"]["strata"]) == set(feedback_probes.STRATA)
    model, payload = load_checkpoint(tmp_path / "model/policy.pt")
    assert (payload["feature_schema"], payload["frame_size"], model.frame_size) == (FEATURE_SCHEMA, FRAME_SIZE,
                                                                                    FRAME_SIZE)
    controller = BCFlightController(mission, str(tmp_path / "model/policy.pt"))
    inputs, _ = viewpoint_states(mission, policy, 4, seed=99)
    torch.testing.assert_close(controller.act(**inputs), model(FeatureEncoder(mission).encode(inputs)))
