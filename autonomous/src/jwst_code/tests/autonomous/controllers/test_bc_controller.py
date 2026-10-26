"""Saved BC inference and mission compatibility use the current shared native policy interface."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from autonomous.behavior_cloning.bc_model import FRAME_SIZE, FeatureEncoder, load_checkpoint
from autonomous.controllers.bc_controller import BCFlightController
from autonomous.environment.definitions import FreeFlyerConfig
from tests.autonomous.behavior_cloning.data_bc_v3.viewpoint_states import (
    GOLDEN_MISSIONS, assert_golden, golden, golden_inputs, golden_weights, total_keys, viewpoint_states,
)
from tests.autonomous.behavior_cloning.fixtures import cruise_teacher_config, policy_inputs, tensor_body_mission


def checkpoint_payload(mission, network):
    """A tensor-only payload in the network's own frame layout (v3 by default, v2 for a frame-v2 model)."""
    from autonomous.behavior_cloning import bc_model

    contract = bc_model.mission_contract(mission)
    return {'schema': bc_model.CHECKPOINT_SCHEMA, 'feature_schema': network.feature_schema,
            'frame_size': network.frame_size,
            'hidden_sizes': [layer.out_features for layer in network.force if isinstance(layer, torch.nn.Linear)][:-1],
            'mission_contract': contract, 'contract_hash': bc_model.contract_hash(contract),
            'state_dict': network.state_dict()}


@pytest.mark.parametrize('survey_mode', ['directional', 'regions'])
def test_engine_setup_reads_checkpoint_and_constructs_network_once(tmp_path, monkeypatch, survey_mode):
    from autonomous.behavior_cloning import bc_model
    from interface.isaac.isaac_policy import isaac_bc

    mission = FreeFlyerConfig(survey_mode=survey_mode)
    network = bc_model.BCNetwork((32,))
    path = tmp_path / 'policy.pt'
    payload = checkpoint_payload(mission, network)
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
    torch.testing.assert_close(controller.act(**inputs), network(FeatureEncoder(mission).encode(inputs)))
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
    from autonomous.behavior_cloning.bc_model import BCNetwork, mission_contract
    from interface.group1.group1_inspector import inspector_mission

    physical = inspector_mission(FreeFlyerConfig(), use_published_thrusters=True)
    ideal = replace(physical, thruster_model=None)
    path = tmp_path / 'fixture.pt'
    torch.save(checkpoint_payload(ideal, BCNetwork((32,))), path)
    BCFlightController(ideal, str(path))
    with pytest.raises(ValueError, match='contract differs'):
        BCFlightController(physical, str(path))
    with pytest.raises(ValueError, match='contract differs'):
        BCFlightController(replace(ideal, mass_kg=144.127184), str(path))
    changed_assets = {**mission_contract(ideal)['asset_baseline'], 'lock_sha256': 'another-asset-generation'}
    with pytest.raises(ValueError, match='contract differs'):
        BCFlightController(replace(ideal, asset_baseline=changed_assets), str(path))


def test_optional_inference_capture_preserves_actions_and_forward_count():
    from autonomous.behavior_cloning import bc_model

    mission = FreeFlyerConfig()
    network = bc_model.BCNetwork((16,))
    payload = checkpoint_payload(mission, network)
    plain = BCFlightController(mission, 'fixture', checkpoint_payload=payload)
    captured = BCFlightController(mission, 'fixture', checkpoint_payload=payload, capture_inference=True)
    calls = []
    hook = captured.model.register_forward_pre_hook(lambda model, args: calls.append(args[0].clone()))
    for _ in range(3):
        inputs = policy_inputs()
        assert torch.equal(plain.act(**inputs), captured.act(**inputs))
        assert plain.last_inference is None
        snapshot = captured.last_inference
        assert snapshot['feature_schema'] == bc_model.FEATURE_SCHEMA and snapshot['frame_size'] == FRAME_SIZE
        assert snapshot['feature_groups'][0] == 'phase_one_hot[8]'
        assert len(snapshot['feature_groups']) == len(bc_model.FEATURE_GROUPS)
        assert snapshot['encoded_features'].dtype == torch.float32
        assert torch.equal(snapshot['encoded_features'], calls[-1])
        with torch.inference_mode():
            snapshot['encoded_features'].zero_()
    assert len(calls) == 3
    captured.reset()
    assert captured.last_inference is None
    captured.capture_inference = False
    captured.act(**policy_inputs())
    assert captured.last_inference is None and len(calls) == 4
    hook.remove()


def test_v2_checkpoint_flies_total_rows_exactly_as_before_and_refuses_viewpoint_rows():
    """A frame-v2 (jwst-bc-state-error-v2) checkpoint reads the first 53 columns of the v3 frame: the frozen actions
    (float tolerance across torch builds; with and without explicit Total keys the actions are identical)."""
    from autonomous.behavior_cloning import bc_model

    data = golden()
    for name, mission in GOLDEN_MISSIONS.items():
        network = bc_model.BCNetwork((16,), bc_model.FEATURE_SCHEMA_V2)
        network.load_state_dict(golden_weights(data, name), strict=True)
        controller = BCFlightController(mission, 'golden', checkpoint_payload=checkpoint_payload(mission, network),
                                        capture_inference=True)
        inputs = golden_inputs(data, name)
        expected = torch.from_numpy(data[f'{name}__actions'])
        actions = controller.act(**inputs)
        assert_golden(actions, expected)
        assert torch.equal(controller.act(**total_keys(inputs)), actions)
        assert controller.metadata['bc_feature_schema'] == bc_model.FEATURE_SCHEMA_V2
        assert controller.metadata['bc_frame_size'] == 53
        snapshot = controller.last_inference
        assert snapshot['frame_size'] == 53 and snapshot['encoded_features'].shape == (len(expected), 53)
        assert len(snapshot['feature_groups']) == len(bc_model.FEATURE_GROUPS_V2)
        assert_golden(snapshot['encoded_features'], data[f'{name}__frame'])
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    network = bc_model.BCNetwork((16,), bc_model.FEATURE_SCHEMA_V2)
    controller = BCFlightController(mission, 'golden', checkpoint_payload=checkpoint_payload(mission, network))
    guided, _ = viewpoint_states(mission, policy, 4, seed=1)
    with pytest.raises(ValueError, match='v3 BC policy'):
        controller.act(**guided)


def test_v3_checkpoint_follows_viewpoint_guidance():
    from autonomous.behavior_cloning import bc_model

    mission, policy = tensor_body_mission(), cruise_teacher_config()
    network = bc_model.BCNetwork((16,))
    controller = BCFlightController(mission, 'fixture', checkpoint_payload=checkpoint_payload(mission, network),
                                    capture_inference=True)
    guided, _ = viewpoint_states(mission, policy, 8, seed=1)
    action = controller.act(**guided)
    torch.testing.assert_close(action, network(FeatureEncoder(mission).encode(guided)))
    assert not torch.equal(action, controller.act(**total_keys(guided)))
    assert controller.metadata['bc_frame_size'] == FRAME_SIZE == controller.last_inference['frame_size']
    assert controller.last_inference['feature_groups'][-1] == 'target_attitude_valid[1]'
