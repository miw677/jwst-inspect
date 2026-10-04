"""Demonstration shards commit only completed control steps and retain verifiable source hashes."""
import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, load_demonstrations
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from tests.autonomous.behavior_cloning.fixtures import policy_inputs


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
