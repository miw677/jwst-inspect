"""Saved BC inference and mission compatibility use the current shared native policy interface."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from autonomous.behavior_cloning.bc_model import FRAME_SIZE, HistoryEncoder, load_checkpoint
from autonomous.controllers.bc_controller import BCFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from tests.autonomous.behavior_cloning.fixtures import policy_inputs


@pytest.mark.parametrize('survey_mode', ['directional', 'regions'])
def test_engine_setup_reads_checkpoint_and_constructs_network_once(tmp_path, monkeypatch, survey_mode):
    from autonomous.behavior_cloning import bc_model
    from interface.isaac.isaac_policy import isaac_bc

    mission = FreeFlyerConfig(survey_mode=survey_mode)
    contract = bc_model.mission_contract(mission)
    network = bc_model.BCNetwork(FRAME_SIZE, (32,))
    path = tmp_path / 'policy.pt'
    payload = {'schema': bc_model.CHECKPOINT_SCHEMA, 'feature_schema': bc_model.FEATURE_SCHEMA,
               'frame_size': FRAME_SIZE, 'history_steps': 1, 'hidden_sizes': [32],
               'mission_contract': contract, 'contract_hash': bc_model.contract_hash(contract),
               'state_dict': network.state_dict()}
    torch.save(payload, path)
    loads, builds = [], []
    original_load, original_network = torch.load, bc_model.BCNetwork

    def load(*args, **kwargs):
        loads.append(args[0])
        return original_load(*args, **kwargs)

    def build(*args, **kwargs):
        builds.append(args)
        return original_network(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', load)
    monkeypatch.setattr(bc_model, 'BCNetwork', build)
    args = SimpleNamespace(checkpoint=str(path))
    restored = isaac_bc.configure_mission(FreeFlyerConfig(), args)
    assert restored.survey_mode == survey_mode
    assert len(loads) == 1 and not builds
    controller, _ = isaac_bc.create_controller(SimpleNamespace(mission_cfg=restored, device='cpu'), args)
    assert len(loads) == len(builds) == 1 and not hasattr(args, '_bc_checkpoint')
    inputs = policy_inputs()
    torch.testing.assert_close(controller.act(**inputs), network(HistoryEncoder(mission, 1).encode(inputs)))
    payload['state_dict']['feature_std'][0] = 0
    torch.save(payload, path)
    with pytest.raises(ValueError, match='standard deviations'):
        isaac_bc.configure_mission(mission, args)
    # Tensor-only deserialization is not enough: finite float64 data may be invalid after float32 conversion.
    payload['state_dict']['feature_std'] = torch.full((FRAME_SIZE,), 1e-300, dtype=torch.float64)
    torch.save(payload, path)
    with pytest.raises(ValueError, match='after dtype conversion'):
        load_checkpoint(path)
    payload['state_dict']['feature_std'] = torch.ones(FRAME_SIZE)
    payload['state_dict']['feature_mean'] = torch.full((FRAME_SIZE,), 1e300, dtype=torch.float64)
    torch.save(payload, path)
    with pytest.raises(ValueError, match='after dtype conversion'):
        load_checkpoint(path)

def test_group1_checkpoint_rejects_valve_dynamics_even_when_command_scales_match(tmp_path):
    """Equal body/limits cannot make an ideal-controller checkpoint valid for delayed pulsed valves."""
    from autonomous.behavior_cloning.bc_model import (
        BCNetwork, CHECKPOINT_SCHEMA, FEATURE_SCHEMA, contract_hash, mission_contract,
    )
    from interface.group1.group1_inspector import inspector_mission

    physical = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    ideal = replace(physical, thruster_model=None)
    contract = mission_contract(ideal)
    model = BCNetwork(FRAME_SIZE, hidden_sizes=(32,))
    path = tmp_path / 'fixture.pt'
    torch.save({'schema': CHECKPOINT_SCHEMA, 'feature_schema': FEATURE_SCHEMA, 'frame_size': FRAME_SIZE,
                'history_steps': 1, 'hidden_sizes': [32], 'mission_contract': contract,
                'contract_hash': contract_hash(contract), 'state_dict': model.state_dict()}, path)
    BCFlightController(ideal, str(path))
    with pytest.raises(ValueError, match='contract differs'):
        BCFlightController(physical, str(path))
    with pytest.raises(ValueError, match='contract differs'):
        BCFlightController(replace(ideal, mass_kg=144.127184), str(path))
    changed_assets = {**ideal.asset_baseline, 'lock_sha256': 'another-asset-generation'}
    with pytest.raises(ValueError, match='contract differs'):
        BCFlightController(replace(ideal, asset_baseline=changed_assets), str(path))


def test_optional_inference_capture_preserves_actions_history_and_forward_count():
    from autonomous.behavior_cloning import bc_model

    mission = FreeFlyerConfig()
    network = bc_model.BCNetwork(FRAME_SIZE * 2, (16,))
    payload = {'feature_schema': bc_model.FEATURE_SCHEMA, 'history_steps': 2, 'hidden_sizes': [16],
               'mission_contract': bc_model.mission_contract(mission), 'frame_size': FRAME_SIZE,
               'state_dict': network.state_dict()}
    plain = BCFlightController(mission, 'fixture', checkpoint_payload=payload)
    captured = BCFlightController(mission, 'fixture', checkpoint_payload=payload, capture_inference=True)
    calls = []
    hook = captured.model.register_forward_pre_hook(lambda model, args: calls.append(args[0].clone()))
    for _ in range(3):
        inputs = policy_inputs()
        assert torch.equal(plain.act(**inputs), captured.act(**inputs))
        assert plain.last_inference is None
        snapshot = captured.last_inference
        assert snapshot['feature_schema'] == bc_model.FEATURE_SCHEMA and snapshot['history_steps'] == 2
        assert snapshot['encoded_features'].dtype == torch.float32
        assert torch.equal(snapshot['encoded_features'], calls[-1])
        with torch.inference_mode():
            snapshot['encoded_features'].zero_()
        assert torch.equal(captured.encoder.history, plain.encoder.history)
        assert torch.equal(captured.encoder.previous_action, plain.encoder.previous_action)
    assert len(calls) == 3
    captured.reset()
    assert captured.last_inference is None
    captured.capture_inference = False
    captured.act(**policy_inputs())
    assert captured.last_inference is None and len(calls) == 4
    hook.remove()
