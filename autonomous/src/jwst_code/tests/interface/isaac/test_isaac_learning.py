"""DAgger labels are the memoryless teacher's commands, so a BC-flown roll offset adds no unexplained roll torque."""
from dataclasses import asdict
from types import SimpleNamespace

import torch

from autonomous.behavior_cloning import expert_relabel as relabel
from autonomous.behavior_cloning.bc_model import FeatureEncoder
from autonomous.behavior_cloning.feedback_probes import QUIET_FRACTION, channel_reference
from autonomous.controllers.scripted_controller import ScriptedFlightController
from interface.isaac.isaac_learning import FlightLearningHooks
from tests.autonomous.behavior_cloning.fixtures import cruise_states, cruise_teacher_config, tensor_body_mission


def test_dagger_labels_ignore_the_teachers_camera_up_memory():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs, _ = cruise_states(mission, policy, 1, seed=6)
    packed = encoder.pack(inputs)
    rolled = relabel.rotate_attitude(packed, relabel.boresight_axes(packed)[0], 2.0)
    hooks = FlightLearningHooks(SimpleNamespace(runtime_metadata={}), mission)
    labels = []
    hooks.dagger_teacher = ScriptedFlightController(mission, policy)
    hooks.demonstrations = SimpleNamespace(before_action=lambda *values: labels.append(values[4]))
    hooks.record_action(1, 5, 0, encoder.unpack(packed), torch.zeros((1, 6)))
    hooks.record_action(1, 5, 1, encoder.unpack(rolled), torch.zeros((1, 6)))
    expected = relabel.MemorylessTeacher(encoder, asdict(policy)).act(rolled)
    torch.testing.assert_close(labels[1], expected)
    # The label's torque about the boresight does not see the 2 deg roll (it equals the unrolled label's); a stateful
    # teacher, still holding the camera-up reference from the first step, would answer the roll with about 0.4.
    roll_torque = (labels[1][:, 3:] * relabel.boresight_axes(rolled)[0]).sum(dim=1)
    torch.testing.assert_close(roll_torque, (labels[0][:, 3:] * relabel.boresight_axes(packed)[0]).sum(dim=1),
                               atol=QUIET_FRACTION * channel_reference(mission, asdict(policy))["torque"], rtol=0)
    stateful = ScriptedFlightController(mission, policy)
    stateful.act(**encoder.unpack(packed))
    stateful_roll = (stateful.act(**encoder.unpack(rolled))[:, 3:] * relabel.boresight_axes(rolled)[0]).sum(dim=1)
    assert ((stateful_roll - roll_torque).abs() > 0.3).all()
