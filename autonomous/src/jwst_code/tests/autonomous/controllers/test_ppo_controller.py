"""Tests corresponding to autonomous/controllers/ppo_controller.py."""

from autonomous.controllers import ppo_controller as ppo
from interface.isaac import isaac_simulation_adapter as runner
from tests.helpers import checkpoint_bundle
from tests.helpers import install_loader_doubles
from types import SimpleNamespace
import hashlib
import json
import numpy as np
import pytest
import sys


@pytest.mark.parametrize("empty", ["model_18.pt", "params/agent.yaml"])
def test_empty_ppo_artifacts_are_rejected(tmp_path, empty):
    """Empty ppo artifacts are rejected."""
    path = checkpoint_bundle(tmp_path)
    (path.parent / empty).write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        ppo.checkpoint_files(path)


@pytest.mark.parametrize("bad_config", [[], {"class_name": "OtherRunner"}])
def test_loader_rejects_wrong_runner_config(tmp_path, monkeypatch, bad_config):
    """Loader rejects wrong runner config."""
    calls = install_loader_doubles(monkeypatch)
    path = checkpoint_bundle(tmp_path)
    (path.parent / "params/agent.yaml").write_text(json.dumps(bad_config))
    with pytest.raises(ValueError, match="OnPolicyRunner"):
        ppo.PPOFlightController(SimpleNamespace(device="cpu", num_envs=1), path)
    assert "wrapped" not in calls

def test_metadata_carries_the_training_record_or_says_unknown(tmp_path, monkeypatch):
    from autonomous.evaluation.training_provenance import TRAINING_ENV_SCHEMA, write_training_sidecar

    install_loader_doubles(monkeypatch)
    path = checkpoint_bundle(tmp_path)
    environment = SimpleNamespace(device="cpu", num_envs=1)
    assert ppo.PPOFlightController(environment, path).metadata["training_env"]["render_condition"] == "unknown"
    record = {"schema": TRAINING_ENV_SCHEMA, "policy": "ppo", "render_condition": "rasterized",
              "seeds": {"train": [1, 2, 3]}}
    write_training_sidecar(path, record)
    assert ppo.PPOFlightController(environment, path).metadata["training_env"] == record


def test_weight_load_error_is_not_hidden_by_scripted_fallback(tmp_path, monkeypatch):
    """Weight load error is not hidden by scripted fallback."""
    install_loader_doubles(monkeypatch, load_error=RuntimeError("checkpoint shape mismatch"))
    path = checkpoint_bundle(tmp_path)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ppo.PPOFlightController(SimpleNamespace(device="cpu", num_envs=1), path)

def test_actual_torch_inference_uses_supplied_state_and_bounds_all_six_actions():
    """Actual torch inference uses supplied state and bounds all six actions."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensordict")
    class Actor:
        def reset(self, mask):
            """Record the reset mask supplied by the controller."""
            self.mask = mask
        def __call__(self, inputs):
            """Derive fixture actions from the supplied state while checking inference mode."""
            assert not torch.is_grad_enabled()
            return inputs["policy"][:, :6] * 2
    controller = object.__new__(ppo.PPOFlightController)
    controller.maneuver_controller = None
    controller.device, controller.num_envs, controller.policy = "cpu", 1, Actor()
    controller.reset()
    assert controller.policy.mask.tolist() == [True]
    observation = torch.zeros(1, 18)
    observation[0, :6] = torch.tensor([.2, -.3, .8, -2, .1, -.1])
    action = controller.act(observation, navigation_goal=object(),
                            pointing_direction=object(), inspection_enabled=True)
    torch.testing.assert_close(action, torch.tensor([[.4, -.6, 1., -1., .2, -.2]]))
    assert not torch.equal(action, controller.act(torch.zeros_like(observation)))
    torch.testing.assert_close(observation[0, :6], torch.tensor([.2, -.3, .8, -2, .1, -.1]))

def test_actual_torch_inference_rejects_invalid_inputs_and_outputs():
    """Actual torch inference rejects invalid inputs and outputs."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensordict")
    controller = object.__new__(ppo.PPOFlightController)
    controller.maneuver_controller = None
    controller.device, controller.num_envs = "cpu", 1
    for invalid in (torch.zeros(1, 17), torch.full((1, 18), float("nan"))):
        with pytest.raises(ValueError):
            controller.act(invalid)
    with pytest.raises(TypeError):
        controller.act(np.zeros((1, 18)))
    for output in (torch.zeros(1, 5), torch.full((1, 6), float("inf")), np.zeros((1, 6))):
        controller.policy = lambda inputs: output
        with pytest.raises(RuntimeError, match="six-action"):
            controller.act(torch.zeros(1, 18))


@pytest.fixture
def policy_container_double(monkeypatch):
    """Expose the TensorDict mapping boundary without installing the missing external package."""
    class PolicyInputs(dict):
        """Retain the policy state and requested batch shape for the inference boundary test."""
        def __init__(self, values, *, batch_size):
            """Copy the mapping without changing its tensors and record the declared batch size."""
            super().__init__(values)
            self.batch_size = batch_size

    monkeypatch.setitem(sys.modules, "tensordict", SimpleNamespace(TensorDict=PolicyInputs))
    return PolicyInputs


@pytest.mark.parametrize("manual_phase", ["ABORT", "HOVER"])
def test_manual_maneuvers_override_only_selected_ppo_rows(policy_container_double, manual_phase):
    """Keep the learned actor in inspection; explicit maneuvers use the common bounded flight controller."""
    import torch
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
    cfg = FreeFlyerConfig()
    controller = object.__new__(ppo.PPOFlightController)
    controller.device, controller.num_envs = "cpu", 2
    controller.policy = lambda inputs: torch.full((2, 6), 0.25)
    controller.maneuver_controller = ScriptedFlightController(cfg)
    observation = torch.zeros(2, 18)
    observation[:, 0] = cfg.standoff_m / cfg.max_range_m
    observation[:, 6] = 1.0
    phases = torch.tensor([MissionPhase.INSPECT, getattr(MissionPhase, manual_phase)])
    # The environment's command boundary updates the abort flag before actor evaluation.
    from autonomous.environment.definitions import OBS_ABORT_REQUESTED
    observation[1, OBS_ABORT_REQUESTED] = int(manual_phase == "ABORT")
    targets = torch.tensor([[cfg.standoff_m, 1., 0.]]).repeat(2, 1)
    actions = controller.act(observation, flight_phase=phases, orbit_normal=torch.zeros(2, 3), hover_position_m=targets)
    torch.testing.assert_close(actions[0], torch.full((6,), 0.25))
    assert actions[1, 0 if manual_phase == "ABORT" else 1] > 0.25
    assert torch.isfinite(actions).all() and actions.abs().max() <= 1
    # The environment always adds the viewpoint guidance keys; PPO and its Total Scripted maneuvers ignore them.
    guidance = {"region_mode": torch.tensor([True, True]), "target_attitude_valid": torch.tensor([True, True]),
                "target_attitude": torch.tensor([[0., 1., 0., 0.]]).repeat(2, 1)}
    controller.maneuver_controller.reset()
    torch.testing.assert_close(controller.act(observation, flight_phase=phases, orbit_normal=torch.zeros(2, 3),
                                              hover_position_m=targets, **guidance), actions, rtol=0, atol=0)
    phases[:] = MissionPhase.INSPECT
    torch.testing.assert_close(controller.act(observation, flight_phase=phases), torch.full((2, 6), .25))


@pytest.mark.parametrize("num_envs", [1, 4])
@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
def test_torch_batch_inference_keeps_state_and_clamps_actions(policy_container_double, num_envs, dtype_name):
    """Use real Torch to check reset shape, inference mode, batching, clipping and immutable observations."""
    import torch

    class Actor:
        """Produce deterministic actions while exposing reset and inference inputs."""
        def reset(self, mask):
            """Store the batch-wide reset mask for validation."""
            self.mask = mask

        def __call__(self, inputs):
            """Check the container boundary and use the first six state components as actions."""
            assert isinstance(inputs, policy_container_double)
            assert inputs.batch_size == [num_envs]
            assert torch.is_inference_mode_enabled()
            self.observation = inputs["policy"]
            return self.observation[:, :6] * 2

    observation = torch.linspace(-2, 2, num_envs * 18, dtype=getattr(torch, dtype_name)).reshape(num_envs, 18)
    observation.requires_grad_(True)
    original = observation.detach().clone()
    actor = Actor()
    controller = object.__new__(ppo.PPOFlightController)
    controller.maneuver_controller = None
    controller.device, controller.num_envs, controller.policy = "cpu", num_envs, actor
    controller.reset()
    action = controller.act(observation, navigation_goal=object(), pointing_direction=object(), inspection_enabled=False)
    assert actor.mask.dtype == torch.bool and actor.mask.tolist() == [True] * num_envs
    assert actor.mask.device.type == "cpu" and actor.observation is observation
    torch.testing.assert_close(action, (original[:, :6] * 2).clamp(-1, 1))
    torch.testing.assert_close(observation.detach(), original)
    assert not action.requires_grad


@pytest.mark.parametrize("invalid", ["input-type", "input-shape", "input-nan", "output-type", "output-shape", "output-inf"])
def test_torch_contract_validation_precedes_action_use(policy_container_double, invalid):
    """Reject invalid state before inference and reject invalid actor output before clipping."""
    import torch
    from unittest.mock import Mock

    observation = torch.zeros(1, 18)
    output = torch.zeros(1, 6)
    error = RuntimeError
    if invalid == "input-type":
        observation, error = np.zeros((1, 18)), TypeError
    elif invalid == "input-shape":
        observation, error = torch.zeros(1, 17), ValueError
    elif invalid == "input-nan":
        observation, error = torch.full((1, 18), float("nan")), ValueError
    elif invalid == "output-type":
        output = np.zeros((1, 6))
    elif invalid == "output-shape":
        output = torch.zeros(1, 5)
    else:
        output = torch.full((1, 6), float("inf"))
    controller = object.__new__(ppo.PPOFlightController)
    controller.maneuver_controller = None
    controller.num_envs, controller.policy = 1, Mock(return_value=output)
    with pytest.raises(error):
        controller.act(observation)
    assert controller.policy.call_count == (0 if invalid.startswith("input-") else 1)
