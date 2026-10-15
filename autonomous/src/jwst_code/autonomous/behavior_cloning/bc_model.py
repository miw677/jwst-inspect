"""Define one BC feature/action contract, causal input history and the small numerical-state MLP.

The encoder is shared by demonstration recording and inference. It consumes only the policy's current
observation and public mission guidance; it never reads the engine or a teacher's private controller state.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from autonomous.environment.definitions import OBSERVATION_SIZE, ACTION_SIZE, MissionPhase


FEATURE_SCHEMA = "jwst-bc-state-history-v1"
CHECKPOINT_SCHEMA = "jwst-bc-mlp-v1"
FRAME_SIZE = OBSERVATION_SIZE + len(MissionPhase) + 12 + ACTION_SIZE
CONTRACT_FIELDS = (
    "dt_s", "mass_kg", "inertia_kgm2", "inertia_tensor_body_kgm2", "center_of_mass_body_m",
    "camera_up_axis_body", "max_thrust_n", "max_torque_nm", "keepout_m", "standoff_m",
    "standoff_tolerance_m", "abort_clearance_m", "max_range_m", "velocity_limit_mps",
    "angular_velocity_limit_radps", "camera_alignment_tolerance_deg", "latency_steps",
    "maneuver_cruise_speed_mps", "thruster_model",
)


def mission_contract(mission) -> dict:
    """Freeze physics, action scaling and observation units; omit reward weights and episode duration."""
    if mission.inspection_target != "whole" or mission.inspection_mode != "total_nbv":
        raise ValueError("BC currently requires whole-target inspection; regional training is not qualified")
    values = asdict(mission)
    contract = {name: values[name] for name in CONTRACT_FIELDS}
    # Absence means historical directional guidance. Keep old checkpoint fingerprints valid.
    if mission.survey_mode == "regions":
        contract["survey_mode"] = "regions"
    if mission.external_dynamics is not None:
        contract["external_dynamics"] = mission.external_dynamics
    if mission.asset_baseline is not None:
        contract["asset_baseline"] = mission.asset_baseline
    return json.loads(json.dumps(contract, allow_nan=False))


def contract_hash(value: dict) -> str:
    """Hash a JSON-compatible contract deterministically, including nested inertia and axis definitions."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
    ).hexdigest()


class HistoryEncoder:
    """Build oldest-to-newest windows of 38 state/context values plus six previous commanded actions."""

    def __init__(self, mission, history_steps: int = 4, *, validate_on_device=False):
        """Keep physical scaling and a bounded causal window; all state is reset between episodes."""
        if type(history_steps) is not int or not 1 <= history_steps <= 32:
            raise ValueError("history_steps must be an integer in [1, 32]")
        self.mission = mission
        self.history_steps = history_steps
        self.validate_on_device = bool(validate_on_device)
        self.history = self.previous_action = None

    @property
    def input_size(self) -> int:
        """Return the flattened feature size recorded in every dataset and checkpoint."""
        return FRAME_SIZE * self.history_steps

    def reset(self, mask=None) -> None:
        """Clear all episode history or only selected vector-environment rows."""
        if mask is None:
            self.history = self.previous_action = None
        elif self.history is not None:
            selected = torch.as_tensor(mask, dtype=torch.bool, device=self.history.device)
            self.history[selected] = 0
            self.previous_action[selected] = 0

    def encode(self, inputs: dict) -> torch.Tensor:
        """Append current pre-action state/context; include only the preceding command, never the label."""
        obs = torch.as_tensor(inputs["observation"])
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        if obs.ndim != 2 or obs.shape[1] != OBSERVATION_SIZE or not torch.is_floating_point(obs):
            raise ValueError("BC requires a floating (N, 18) observation")
        checks = [(torch.isfinite(obs).all(), "BC observation contains nonfinite values")]
        obs = obs.detach().clone()
        quaternion_norm = obs[:, 3:7].norm(dim=1)
        checks.append((torch.isclose(quaternion_norm, torch.ones_like(quaternion_norm), atol=1e-3).all(),
                       "BC requires normalized XYZW quaternions"))
        # q and -q encode the same rotation; use the same canonical representation in training/inference.
        obs[:, 3:7] *= torch.where(obs[:, 6:7] < 0, -1.0, 1.0)
        phase_value = inputs.get("flight_phase")
        if phase_value is None:
            raise ValueError("BC requires explicit flight_phase and mission guidance")
        phase = torch.as_tensor(phase_value, device=obs.device).reshape(-1)
        if phase.shape != (len(obs),):
            raise ValueError("flight_phase must contain one integer per environment")
        checks.append((torch.isfinite(phase).all() & (phase == phase.long()).all(),
                       "flight_phase must contain one integer per environment"))
        phase = phase.long()
        checks.append((((phase >= 0) & (phase < len(MissionPhase))).all(), "Unknown BC flight phase"))
        vectors = []
        for name in ("navigation_goal", "pointing_direction", "orbit_normal", "hover_position_m"):
            if inputs.get(name) is None:
                raise ValueError(f"BC requires {name}")
            value = torch.as_tensor(inputs[name], device=obs.device, dtype=obs.dtype)
            if value.shape == (3,):
                value = value.unsqueeze(0).expand(len(obs), -1)
            if value.shape != (len(obs), 3):
                raise ValueError(f"{name} must be finite with shape (N, 3)")
            checks.append((torch.isfinite(value).all(), f"{name} must be finite with shape (N, 3)"))
            vectors.append(value)
        self._validate_values(checks)
        hover_error = vectors[-1] / self.mission.max_range_m - obs[:, :3]
        hover_error = torch.where((phase == int(MissionPhase.HOVER))[:, None], hover_error, 0.0)
        vectors[-1] = hover_error
        if self.history is None:
            self.history = obs.new_zeros((len(obs), self.history_steps, FRAME_SIZE))
            self.previous_action = obs.new_zeros((len(obs), ACTION_SIZE))
        if self.history.shape[0] != len(obs) or self.history.device != obs.device:
            raise ValueError("Reset BC history before changing batch size or device")
        frame = torch.cat((obs, F.one_hot(phase, len(MissionPhase)).to(obs), *vectors, self.previous_action), dim=1)
        self.history = torch.cat((self.history[:, 1:], frame[:, None]), dim=1)
        return self.history.flatten(start_dim=1).clone()

    def record_action(self, action: torch.Tensor) -> None:
        """Retain an owned copy of the current command for the following feature frame."""
        if self.history is None:
            raise RuntimeError("encode must precede record_action")
        value = torch.as_tensor(action, device=self.history.device, dtype=self.history.dtype)
        if value.shape != self.previous_action.shape:
            raise ValueError("BC action must be finite (N, 6) in [-1, 1]")
        self._validate_values([(torch.isfinite(value).all() & (value.abs() <= 1.00001).all(),
                               "BC action must be finite (N, 6) in [-1, 1]")])
        self.previous_action = value.detach().clone()

    def _validate_values(self, checks):
        """Keep ordinary validation errors; native batches assert fatal invariants on their CUDA stream.

        CUDA assertion failure requires restarting that native worker. Previously completed case receipts
        remain recoverable; a failed GPU context is never reused or allowed to score unfinished cases.
        """
        if self.validate_on_device and checks[0][0].device.type == "cuda":
            torch._assert_async(torch.stack([condition for condition, _ in checks]).all(),
                                "Invalid BC feature/action contract in native GPU batch")
        else:
            for condition, message in checks:
                if not bool(condition):
                    raise ValueError(message)


class BCNetwork(nn.Module):
    """Regress bounded normalized wrench commands from standardized numerical features."""

    def __init__(self, input_size: int, hidden_sizes=(128, 128)):
        """Construct the MLP and checkpointed training-only normalization buffers."""
        super().__init__()
        if (not 1 <= len(hidden_sizes) <= 5
                or any(type(size) is not int or not 1 <= size <= 1024 for size in hidden_sizes)):
            raise ValueError("Use one to five hidden layers of 1..1024 units")
        layers = []
        previous = input_size
        for size in hidden_sizes:
            layers.extend((nn.Linear(previous, size), nn.ReLU()))
            previous = size
        layers.extend((nn.Linear(previous, ACTION_SIZE), nn.Tanh()))
        self.layers = nn.Sequential(*layers)
        self.register_buffer("feature_mean", torch.zeros(input_size))
        self.register_buffer("feature_std", torch.ones(input_size))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize using training statistics and return six bounded commands per sample."""
        return self.layers((features - self.feature_mean) / self.feature_std)


def read_checkpoint(path: str | Path) -> dict:
    """Read and validate one tensor-only checkpoint on CPU before configuring the flight environment."""
    source = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Not a compatible JWST BC checkpoint")
    if payload.get("feature_schema") != FEATURE_SCHEMA or payload.get("frame_size") != FRAME_SIZE:
        raise ValueError("BC feature schema mismatch")
    history_steps = payload.get("history_steps")
    if type(history_steps) is not int or not 1 <= history_steps <= 32:
        raise ValueError("Invalid checkpoint history length")
    contract = payload.get("mission_contract")
    if (not isinstance(contract, dict)
            or set(contract) - {"survey_mode", "external_dynamics", "asset_baseline"} != set(CONTRACT_FIELDS)
            or contract.get("survey_mode", "directional") not in ("directional", "regions")):
        raise ValueError("Incomplete BC physics/normalization contract")
    if "external_dynamics" in contract and not isinstance(contract["external_dynamics"], dict):
        raise ValueError("Invalid BC external dynamics contract")
    if "asset_baseline" in contract and not isinstance(contract["asset_baseline"], dict):
        raise ValueError("Invalid BC asset baseline contract")
    if payload.get("contract_hash") != contract_hash(contract):
        raise ValueError("BC contract fingerprint mismatch")
    weights = payload.get("state_dict")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Missing BC checkpoint weights")
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("Nonfinite BC checkpoint weights/statistics")
    if "feature_std" not in weights or (weights["feature_std"] <= 0).any():
        raise ValueError("BC normalization standard deviations must be positive")
    return payload


def model_from_checkpoint(payload: dict, *, device="cpu") -> BCNetwork:
    """Construct one inference network from a validated payload and strictly check all tensor shapes."""
    model = BCNetwork(FRAME_SIZE * payload["history_steps"], payload["hidden_sizes"]).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    # A finite higher-precision checkpoint can overflow/underflow when copied into inference weights.
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Nonfinite BC checkpoint weights/statistics after dtype conversion")
    if (model.feature_std <= 0).any():
        raise ValueError("BC normalization standard deviations must be positive after dtype conversion")
    return model.eval()


def load_checkpoint(path: str | Path, *, device="cpu") -> tuple[BCNetwork, dict]:
    """Load a checkpoint for standalone inference/test callers that do not need mission setup first."""
    payload = read_checkpoint(path)
    model = model_from_checkpoint(payload, device=device)
    return model, payload
