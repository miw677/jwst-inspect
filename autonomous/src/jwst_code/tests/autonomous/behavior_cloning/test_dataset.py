"""Demonstration shards commit only completed control steps and retain verifiable source hashes."""
import hashlib
import json

import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.bc_model import (
    INPUT_SCHEMA, INPUT_SIZE, TOTAL_GUIDANCE_INPUTS, V1_INPUT_SCHEMA, V1_INPUT_SIZE, FeatureEncoder,
)
from autonomous.behavior_cloning.p2_dataset import (
    DATASET_SCHEMA, DemonstrationWriter, load_demonstrations, upgrade_v1_inputs,
)
from autonomous.environment.definitions import FreeFlyerConfig, ScriptedControllerConfig
from autonomous.evaluation.artifact_io import atomic_json
from tests.autonomous.behavior_cloning.data_bc_v3.viewpoint_states import viewpoint_states
from tests.autonomous.behavior_cloning.fixtures import (
    cruise_teacher_config, fixture_dataset, policy_inputs, tensor_body_mission,
)


def rewrite_dataset(source, target, layout, *, history_steps=1):
    """Rewrite a current dataset as an earlier recording: ``v1_inputs`` (dataset v3 with the 38 policy inputs of
    inputs v1, no pole-cap flags) or a causal-window schema (44-value frames: inputs v1 + 6 command columns)."""
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    target.mkdir()
    if layout == "v1_inputs":
        manifest.update(input_schema=V1_INPUT_SCHEMA, input_size=V1_INPUT_SIZE)
    else:
        for key in ("input_schema", "input_size"):
            manifest.pop(key)
        manifest.update(schema=layout, feature_schema="jwst-bc-state-history-v1", frame_size=44,
                        history_steps=history_steps, history_action_source="command_sent_to_actuator")
        if layout == "jwst-bc-demonstrations-v1":
            manifest.pop("admission_policy")
    for entry in manifest["episodes"]:
        with np.load(source / entry["file"]) as shard:
            inputs = shard["inputs"][:, :V1_INPUT_SIZE]
            arrays = {"actions": shard["actions"], "phases": shard["phases"], "steps": shard["steps"]}
        if layout == "v1_inputs":
            arrays["inputs"] = inputs
        else:
            frames = np.concatenate((inputs, np.zeros((len(inputs), 6), np.float32)), axis=1)
            padded = np.pad(frames, ((history_steps - 1, 0), (0, 0)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, history_steps, axis=0)
            arrays["features"] = windows.transpose(0, 2, 1).reshape(len(frames), history_steps * 44)
        np.savez_compressed(target / entry["file"], **arrays)
        entry["sha256"] = hashlib.sha256((target / entry["file"]).read_bytes()).hexdigest()
    atomic_json(target / "manifest.json", manifest, nonfinite="error", sort_keys=True)


def test_dataset_commit_pairing_partial_exclusion_and_hash_check(tmp_path):
    root = tmp_path / "data"
    writer = DemonstrationWriter(root, FreeFlyerConfig(), ScriptedControllerConfig())
    writer.begin_episode(1, 10)
    writer.before_action(1, 10, 0, policy_inputs(), torch.ones(1, 6))
    with pytest.raises(ValueError, match="completed physics"):
        writer.after_step(2)
    writer.after_step(1)
    writer.before_action(1, 10, 1, policy_inputs(), torch.ones(1, 6), polar_cap=torch.tensor([True]))
    writer.after_step(2)
    writer.end_episode(completed=True, assessment={"feasible": True})
    writer.begin_episode(2, 11)
    writer.before_action(2, 11, 0, policy_inputs(), torch.zeros(1, 6))
    writer.close(status="failed")
    manifest, episodes = load_demonstrations(root)
    assert manifest["schema"] == DATASET_SCHEMA and (manifest["input_schema"], manifest["input_size"]) == (
        INPUT_SCHEMA, INPUT_SIZE) == ("jwst-bc-policy-inputs-v2", 44)
    assert len(episodes) == 1 and manifest["episodes"][1]["samples"] == 0
    np.testing.assert_array_equal(episodes[0]["actions"], np.ones((2, 6)))
    expected = FeatureEncoder(FreeFlyerConfig()).pack(policy_inputs()).numpy()
    np.testing.assert_array_equal(episodes[0]["inputs"], np.concatenate((expected, expected)))
    np.testing.assert_array_equal(episodes[0]["polar_cap"], [False, True])
    (root / "episode_00001.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_demonstrations(root)


def test_encoded_blocks_store_viewpoint_rows_and_their_pole_cap_flags(tmp_path):
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    inputs, actions = viewpoint_states(mission, policy, 6, seed=2)
    writer = DemonstrationWriter(tmp_path / "data", mission, policy)
    packed = writer.encoder.pack(inputs).numpy()
    block = dict(inputs=packed[:3], actions=actions[:3].numpy(), phases=inputs["flight_phase"][:3].numpy(),
                 steps=np.arange(3))
    writer.begin_episode(1, 10)
    for bad in (np.zeros(3), np.zeros(2, dtype=bool)):
        with pytest.raises(ValueError, match="shape or step sequence"):
            writer.append_encoded_block(**block, polar_cap=bad)
    writer.append_encoded_block(**block, polar_cap=np.array([True, False, True]))
    writer.append_encoded_block(inputs=packed[3:], actions=actions[3:].numpy(),
                                phases=inputs["flight_phase"][3:].numpy(), steps=np.arange(3, 6))
    writer.end_episode(completed=True, assessment={"feasible": True})
    writer.close(status="completed")
    _, episodes = load_demonstrations(tmp_path / "data")
    np.testing.assert_array_equal(episodes[0]["inputs"], packed)
    np.testing.assert_array_equal(episodes[0]["polar_cap"], [True, False, True, False, False, False])


@pytest.mark.parametrize("layout,history", [("v1_inputs", 1), ("jwst-bc-demonstrations-v1", 1),
                                            ("jwst-bc-demonstrations-v2", 4)])
def test_earlier_datasets_load_as_total_rows_of_the_current_inputs(tmp_path, layout, history):
    """Dataset v3 with inputs v1 (38 values) and the v1/v2 causal windows (44-value frames: the inputs v1 plus six
    command columns) both load as current 44-value Total rows, chosen by schema and not by width."""
    fixture_dataset(tmp_path / "current", episodes=3)
    rewrite_dataset(tmp_path / "current", tmp_path / "earlier", layout, history_steps=history)
    _, current = load_demonstrations(tmp_path / "current")
    manifest, earlier = load_demonstrations(tmp_path / "earlier")
    assert len(earlier) == len(current)
    for old, new in zip(earlier, current):
        assert old["inputs"].shape == (old["samples"], INPUT_SIZE) and old["inputs"].dtype == np.float32
        np.testing.assert_array_equal(old["inputs"], new["inputs"])
        np.testing.assert_array_equal(old["inputs"][:, V1_INPUT_SIZE:],
                                      np.broadcast_to(TOTAL_GUIDANCE_INPUTS, (old["samples"], 6)))
        np.testing.assert_array_equal(old["actions"], new["actions"])
        assert old["polar_cap"].dtype == bool and not old["polar_cap"].any()
    if layout != "v1_inputs":
        assert manifest["schema"] == layout
        with np.load(tmp_path / "earlier/episode_00001.npz") as shard:
            assert shard["features"].shape[1] == 44 * history


def test_input_layout_is_dispatched_by_schema_never_by_width(tmp_path):
    fixture_dataset(tmp_path / "current", episodes=3)
    rewrite_dataset(tmp_path / "current", tmp_path / "v1", "v1_inputs")
    manifest = json.loads((tmp_path / "v1/manifest.json").read_text())
    # 38-wide shards claiming inputs v2, and an unknown input layout, are refused.
    atomic_json(tmp_path / "v1/manifest.json", {**manifest, "input_schema": INPUT_SCHEMA, "input_size": INPUT_SIZE},
                nonfinite="error", sort_keys=True)
    with pytest.raises(ValueError, match="input/action shapes"):
        load_demonstrations(tmp_path / "v1")
    atomic_json(tmp_path / "v1/manifest.json", {**manifest, "input_size": INPUT_SIZE}, nonfinite="error",
                sort_keys=True)
    with pytest.raises(ValueError, match="input dimensions"):
        load_demonstrations(tmp_path / "v1")
    rows = np.arange(2 * V1_INPUT_SIZE, dtype=np.float32).reshape(2, V1_INPUT_SIZE)
    upgraded = upgrade_v1_inputs(rows)
    assert upgraded.shape == (2, INPUT_SIZE) and upgraded.dtype == np.float32
    np.testing.assert_array_equal(upgraded[:, :V1_INPUT_SIZE], rows)
