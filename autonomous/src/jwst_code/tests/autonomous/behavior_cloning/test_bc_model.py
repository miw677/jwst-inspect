"""Causal BC features preserve command context and exclude labels from model inputs."""
import pytest
import torch

from autonomous.behavior_cloning.bc_model import FRAME_SIZE, HistoryEncoder
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from tests.autonomous.behavior_cloning.fixtures import policy_inputs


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
