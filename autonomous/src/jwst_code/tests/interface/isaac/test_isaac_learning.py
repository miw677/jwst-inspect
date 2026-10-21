"""DAgger labels are the memoryless guided teacher's commands: no unexplained roll, viewpoint guidance followed."""
from dataclasses import asdict
from types import SimpleNamespace

import torch

from autonomous.behavior_cloning import expert_relabel as relabel
from autonomous.behavior_cloning.bc_model import FeatureEncoder
from autonomous.behavior_cloning.feedback_probes import QUIET_FRACTION, channel_reference
from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.evaluation.artifact_io import atomic_json
from interface.isaac.isaac_learning import FlightLearningHooks
from tests.autonomous.behavior_cloning.data_bc_v3.viewpoint_states import viewpoint_states
from tests.autonomous.behavior_cloning.fixtures import cruise_states, cruise_teacher_config, tensor_body_mission


def dagger_hooks(mission, policy, labels):
    """Hooks holding the guided DAgger teacher, with a writer double that keeps the stored labels."""
    hooks = FlightLearningHooks(SimpleNamespace(runtime_metadata={}), mission)
    hooks.dagger_teacher = GuidedScriptedFlightController(mission, policy)
    hooks.demonstrations = SimpleNamespace(before_action=lambda *values, **options: labels.append(values[4]))
    return hooks


def test_dagger_labels_ignore_the_teachers_camera_up_memory():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs, _ = cruise_states(mission, policy, 1, seed=6)
    packed = encoder.pack(inputs)
    rolled = relabel.rotate_attitude(packed, relabel.boresight_axes(packed)[0], 2.0)
    labels = []
    hooks = dagger_hooks(mission, policy, labels)
    hooks.record_action(1, 5, 0, encoder.unpack(packed), torch.zeros((1, 6)))
    hooks.record_action(1, 5, 1, encoder.unpack(rolled), torch.zeros((1, 6)))
    expected = relabel.MemorylessTeacher(encoder, asdict(policy)).act(rolled)
    torch.testing.assert_close(labels[1], expected)
    # The label's torque about the boresight does not see the 2 deg roll (it equals the unrolled label's); a stateful
    # teacher, still holding the camera-up reference from the first step, would answer the roll with about 0.4.
    roll_torque = (labels[1][:, 3:] * relabel.boresight_axes(rolled)[0]).sum(dim=1)
    torch.testing.assert_close(roll_torque, (labels[0][:, 3:] * relabel.boresight_axes(packed)[0]).sum(dim=1),
                               atol=QUIET_FRACTION * channel_reference(mission, asdict(policy))["torque"], rtol=0)
    stateful = GuidedScriptedFlightController(mission, policy)
    stateful.act(**encoder.unpack(packed))
    stateful_roll = (stateful.act(**encoder.unpack(rolled))[:, 3:] * relabel.boresight_axes(rolled)[0]).sum(dim=1)
    assert ((stateful_roll - roll_torque).abs() > 0.3).all()


def test_dagger_labels_on_viewpoint_rows_follow_the_guidance_like_the_relabel_teacher():
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    encoder = FeatureEncoder(mission)
    inputs, _ = viewpoint_states(mission, policy, 6, seed=4)
    packed = encoder.pack(inputs)
    labels = []
    dagger_hooks(mission, policy, labels).record_action(1, 5, 0, encoder.unpack(packed), torch.zeros((6, 6)))
    torch.testing.assert_close(labels[0], relabel.MemorylessTeacher(encoder, asdict(policy)).act(packed),
                               atol=0, rtol=0)
    total = ScriptedFlightController(mission, policy).act(**encoder.unpack(packed))
    assert not torch.allclose(labels[0], total, atol=1e-4), "a Scripted teacher would ignore the viewpoint goal"


def test_dagger_recording_builds_the_guided_teacher_from_the_saved_scripted_configuration(tmp_path):
    from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA

    mission, policy = tensor_body_mission(), cruise_teacher_config()
    teacher = tmp_path / "teacher" / "teacher_run_config.json"
    atomic_json(teacher, {"controller": "scripted", "scripted": asdict(policy)})
    atomic_json(teacher.with_name("teacher_experiment.json"), {"schema": EXPERIMENT_SCHEMA, "parameters": {},
                "scenarios": [{"name": "nominal_1", "seed": 1, "commands": [], "base_steps": 100}]})
    args = SimpleNamespace(runtime_metadata={}, bc_dagger_teacher_config=str(teacher), run_id="dagger-fixture",
                           bc_dataset_dir=str(tmp_path / "dataset"), scene_metadata={})
    hooks = FlightLearningHooks(args, mission)
    hooks.start_recording(None, SimpleNamespace(metadata={"source_sha256": {}}), {}, mission=mission)
    try:
        assert type(hooks.dagger_teacher) is GuidedScriptedFlightController
        assert hooks.dagger_teacher.policy_cfg.orbit_speed_mps == policy.orbit_speed_mps
        assert args.runtime_metadata["dagger"]["executed_policy"] == "bc"
    finally:
        hooks.close("failed")
