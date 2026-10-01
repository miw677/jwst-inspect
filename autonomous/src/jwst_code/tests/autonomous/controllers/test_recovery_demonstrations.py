"""Recovery samples preserve expert labels, executed history, seeded scheduling and physical budgets."""
import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.p2_collect_demonstrations import RecoveryPerturbation
from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter
from autonomous.behavior_cloning.flight_cases import validate_experiment
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig
from tests.autonomous.controllers.test_bc_controller import policy_inputs


def rollout(seed=31, phase=MissionPhase.INSPECT, position=25.0, enabled=True, force=(.1, .2, .3)):
    mission = FreeFlyerConfig()
    recovery = RecoveryPerturbation(mission, {"recovery_perturbation": {"enabled": enabled, "seed": seed}})
    inputs = policy_inputs(position, phase)
    original = torch.tensor([[*force, .4, -.2, .1]])
    outputs = []
    for step in range(2400):
        action = recovery.apply(1, seed, step, inputs, original)
        outputs.append(action.clone())
        assert torch.equal(action[:, 3:], original[:, 3:])
        assert action.abs().max() <= 1.000001
        assert float((action - original)[:, :3].norm()) <= .050001
        recovery.after_step()
        assert recovery.perturbed_steps <= .05 * recovery.inspection_steps
    return recovery.summary(), torch.cat(outputs), original


def test_seeded_bursts_obey_quota_spacing_and_force_norm():
    report, actions, original = rollout()
    other, repeated, _ = rollout()
    assert report == other and torch.equal(actions, repeated)
    assert report["burst_count"] >= 2
    assert all(burst["steps"] == 20 for burst in report["bursts"])
    for first, second in zip(report["bursts"], report["bursts"][1:]):
        assert second["start_step"] - first["start_step"] - first["steps"] >= 100
    assert not torch.equal(actions, rollout(seed=32)[1])
    assert torch.equal(original, torch.tensor([[.1, .2, .3, .4, -.2, .1]]))


def test_saturated_per_axis_commands_do_not_get_an_extra_force_norm_limit():
    report, actions, original = rollout(force=(1., -1., 1.))
    assert report["burst_count"] >= 2
    assert torch.all(actions[:, :3].norm(dim=1) > 1)
    assert torch.max((actions[:, :3] - original[:, :3]).norm(dim=1)) <= .050001


@pytest.mark.parametrize("options", [{"phase": MissionPhase.HOVER}, {"phase": MissionPhase.ABORT},
                                     {"position": 27.0}, {"enabled": False}])
def test_no_bursts_outside_recovered_inspection(options):
    report, actions, original = rollout(**options)
    assert report["perturbed_steps"] == 0
    assert torch.equal(actions, original.expand_as(actions))


def test_clean_label_and_executed_history_are_separate(tmp_path):
    mission = FreeFlyerConfig()
    writer = DemonstrationWriter(tmp_path / "data", mission, ScriptedControllerConfig(), history_steps=1)
    writer.begin_episode(1, 12)
    clean, executed = torch.zeros(1, 6), torch.tensor([[.03, .04, 0., 0., 0., 0.]])
    writer.before_action(1, 12, 0, policy_inputs(25), clean, executed_action=executed)
    executed.zero_()
    writer.after_step(1)
    writer.before_action(1, 12, 1, policy_inputs(25), clean, executed_action=clean)
    writer.after_step(2)
    writer.end_episode(completed=True, assessment={"feasible": True})
    with np.load(tmp_path / "data/episode_00001.npz") as shard:
        assert np.count_nonzero(shard["actions"]) == 0
        np.testing.assert_allclose(shard["features"][1, -6:], [.03, .04, 0, 0, 0, 0])
        assert np.count_nonzero(shard["features"][0, -6:]) == 0

