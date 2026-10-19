"""Demonstration shards commit only completed control steps and retain verifiable source hashes."""
import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.bc_model import INPUT_SIZE, FeatureEncoder
from autonomous.behavior_cloning.p2_dataset import DATASET_SCHEMA, DemonstrationWriter, load_demonstrations
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from tests.autonomous.behavior_cloning.fixtures import fixture_dataset, legacy_dataset, policy_inputs


def test_dataset_commit_pairing_partial_exclusion_and_hash_check(tmp_path):
    root = tmp_path / "data"
    writer = DemonstrationWriter(root, FreeFlyerConfig(), ScriptedControllerConfig())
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
    assert manifest["schema"] == DATASET_SCHEMA and manifest["input_size"] == INPUT_SIZE
    assert len(episodes) == 1 and manifest["episodes"][1]["samples"] == 0
    np.testing.assert_array_equal(episodes[0]["actions"], np.ones((1, 6)))
    np.testing.assert_array_equal(episodes[0]["inputs"], FeatureEncoder(FreeFlyerConfig()).pack(policy_inputs()).numpy())
    (root / "episode_00001.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_demonstrations(root)


@pytest.mark.parametrize("schema,history", [("jwst-bc-demonstrations-v1", 1), ("jwst-bc-demonstrations-v2", 4)])
def test_earlier_causal_window_datasets_load_as_stored_policy_inputs(tmp_path, schema, history):
    """v1/v2 shards hold 44-value frames with six command columns; the policy inputs are the newest frame's first 38."""
    fixture_dataset(tmp_path / "current", episodes=3)
    legacy_dataset(tmp_path / "current", tmp_path / "legacy", schema=schema, history_steps=history)
    _, current = load_demonstrations(tmp_path / "current")
    manifest, legacy = load_demonstrations(tmp_path / "legacy")
    assert manifest["schema"] == schema and len(legacy) == len(current)
    for old, new in zip(legacy, current):
        np.testing.assert_array_equal(old["inputs"], new["inputs"])
        np.testing.assert_array_equal(old["actions"], new["actions"])
    with np.load(tmp_path / "legacy/episode_00001.npz") as shard:
        assert shard["features"].shape[1] == 44 * history
