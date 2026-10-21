"""Provenance of golden_v2_frames.npz: frames, actions, relabelled copies and probe results of the pre-v3 code.

The arrays were written once by this file run against commit d36a37b (BC inputs v1 / frame v2) on win32 with
torch 2.5.1, with the output path as the only argument. It imports the package and its test fixtures from the
working directory, so regenerating them means running it from a d36a37b checkout of the package (<repo> is any
checkout that contains this file):

    git worktree add <checkout> d36a37b
    cd <checkout>/autonomous/src/jwst_code
    python <repo>/autonomous/src/jwst_code/tests/autonomous/behavior_cloning/data_bc_v3/capture_golden_v2.py out.npz

It cannot run against the current package (it asserts the v2 constants); the tests only read its output. Other
platforms reproduce the arrays within viewpoint_states.GOLDEN_TOLERANCE, not bit for bit.
"""
from dataclasses import asdict
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from autonomous.behavior_cloning import bc_model, expert_relabel, feedback_probes  # noqa: E402
from autonomous.behavior_cloning.bc_model import BCNetwork, FeatureEncoder  # noqa: E402
from autonomous.controllers.bc_controller import BCFlightController  # noqa: E402
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig  # noqa: E402
from tests.autonomous.behavior_cloning.fixtures import cruise_states, cruise_teacher_config, policy_inputs  # noqa: E402

MISSIONS = {
    "simple": FreeFlyerConfig(),
    "tensor": FreeFlyerConfig(mass_kg=162.098477, inertia_kgm2=70.69, max_thrust_n=5.95, max_torque_nm=7.15,
                              inertia_tensor_body_kgm2=((70.69, 0.0, 0.0), (0.0, 47.78, 0.0), (0.0, 0.0, 28.39)),
                              camera_up_axis_body="z", keepout_m=19.69, standoff_m=27.40, max_range_m=41.09,
                              velocity_limit_mps=0.67, angular_velocity_limit_radps=0.166),
}
KEYS = ("observation", "navigation_goal", "pointing_direction", "flight_phase", "orbit_normal", "hover_position_m")


def states(mission, name):
    """Every phase, abort flags, hover anchors, tilted orbit normals, ranges across all bands, fallbacks."""
    policy = cruise_teacher_config() if name == "tensor" else ScriptedControllerConfig()
    inputs, _ = cruise_states(mission, policy, 64, seed=3, tilt_deg=2.0)
    inputs = {key: torch.as_tensor(inputs[key]).clone() for key in KEYS}
    count = len(inputs["observation"])
    generator = torch.Generator().manual_seed(21)
    inputs["flight_phase"] = torch.arange(count) % len(MissionPhase)
    inputs["observation"][::5, 17] = 1.0
    position = inputs["observation"][:, :3] * mission.max_range_m
    inputs["hover_position_m"] = position + torch.randn(count, 3, generator=generator) * 0.8
    normal = torch.tensor([[0.0, 0.0, 1.0]]) + torch.randn(count, 3, generator=generator) * 0.2
    inputs["orbit_normal"] = normal / normal.norm(dim=1, keepdim=True)
    inputs["observation"][:, 7:10] += torch.randn(count, 3, generator=generator) * 0.05
    inputs["observation"][:, 10:13] += torch.randn(count, 3, generator=generator) * 0.05
    inputs["observation"][:, :3] *= 1.0 + torch.linspace(-0.3, 0.4, count)[:, None]
    inputs["pointing_direction"][7] = 0.0
    inputs["navigation_goal"][9] = 0.0
    inputs["navigation_goal"][10] = position[10] / position[10].norm()
    if name == "simple":
        for phase in MissionPhase:
            single = policy_inputs(26.0, phase)
            for key in KEYS:
                value = torch.as_tensor(single[key])
                value = value.reshape(1) if key == "flight_phase" else value.reshape(1, -1)
                inputs[key] = torch.cat((inputs[key], value.to(inputs[key].dtype)))
    return inputs


def main(output):
    assert (bc_model.FEATURE_SCHEMA, bc_model.FRAME_SIZE, bc_model.INPUT_SIZE) == ("jwst-bc-state-error-v2", 53, 38)
    arrays = {}
    for name, mission in MISSIONS.items():
        inputs = states(mission, name)
        encoder = FeatureEncoder(mission)
        frame = encoder.frame(encoder.pack(inputs))
        torch.manual_seed(7)
        network = BCNetwork((16,))
        network.feature_mean.copy_(frame.mean(dim=0))
        network.feature_std.copy_(frame.std(dim=0, unbiased=False).clamp_min(1e-3))
        network.eval()
        with torch.inference_mode():
            actions = network(frame)
        contract = bc_model.mission_contract(mission)
        payload = {"schema": bc_model.CHECKPOINT_SCHEMA, "feature_schema": bc_model.FEATURE_SCHEMA,
                   "frame_size": bc_model.FRAME_SIZE, "hidden_sizes": [16], "mission_contract": contract,
                   "contract_hash": bc_model.contract_hash(contract), "state_dict": network.state_dict()}
        assert torch.equal(BCFlightController(mission, "golden", checkpoint_payload=payload).act(**inputs), actions)
        for key in KEYS:
            arrays[f"{name}__in__{key}"] = inputs[key].numpy()
        arrays[f"{name}__frame"] = frame.numpy()
        arrays[f"{name}__actions"] = actions.numpy()
        arrays[f"{name}__contract_hash"] = np.asarray(bc_model.contract_hash(contract))
        for key, value in network.state_dict().items():
            arrays[f"{name}__weight__{key}"] = value.numpy()
        print(name, frame.shape, actions.shape)

    # Unsaturated Total cruise rows: relabelled copies and the feedback probes of a fixed linear policy.
    mission, policy = MISSIONS["tensor"], cruise_teacher_config()
    inputs, actions = cruise_states(mission, policy, 600, seed=11)
    encoder = FeatureEncoder(mission)
    packed = encoder.pack(inputs)
    phases = inputs["flight_phase"]
    arrays["cruise__packed"] = packed.numpy()
    arrays["cruise__actions"] = actions.numpy()
    rows, labels, kept_phases, report = expert_relabel.relabel_perturbed_rows(
        encoder, asdict(policy), packed, phases, generator=torch.Generator().manual_seed(9),
        exclude=torch.arange(0, len(packed), 7))
    arrays["relabel__rows"] = rows.numpy()
    arrays["relabel__labels"] = labels.numpy()
    arrays["relabel__report"] = np.asarray(json.dumps(report, sort_keys=True))
    print("relabel kept", report["kept"], report["kinds_applied"])
    frame = encoder.frame(packed).double()
    design = torch.cat((frame, torch.ones((len(frame), 1), dtype=frame.dtype)), dim=1)
    coefficients = torch.linalg.pinv(design, rtol=1e-10) @ actions.double()


    def model(features):
        columns = torch.cat((features[:, :53].double(), torch.ones((len(features), 1), dtype=torch.float64)), dim=1)
        return (columns @ coefficients).float()


    result = feedback_probes.probe_feedback_sensitivity(model, encoder, asdict(policy), packed, phases, actions)
    arrays["probe__coefficients"] = coefficients.numpy()
    arrays["probe__result"] = np.asarray(json.dumps(result, sort_keys=True))
    mixed = (torch.arange(5000) * 7) % 8
    arrays["probe__mixed_indices"] = feedback_probes.probe_row_indices(mixed).numpy()
    print("probe", result["status"], result["rows"], len(result["probes"]), result["failures"][:2])

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
