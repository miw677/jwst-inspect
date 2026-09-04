import json
from pathlib import Path

import numpy as np
import pytest

from autonomous.mission.definitions import (
    OBS_ABORT_REQUESTED,
    OBS_COVERAGE,
    OBS_POSITION,
    OBS_QUATERNION,
    OBS_RANGE,
    FreeFlyerConfig,
    TargetRelativeState,
)
from interface_group2.group2_reader import Group2ContractError, Group2Dataset
from interface_group2.group2_adapter import (
    PERCEPTION_STATE_SCHEMA_VERSION,
    compare_policy_actions,
    prediction_to_policy_observation,
)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _factory_release(tmp_path: Path, *, controls_valid: bool = True) -> Path:
    release = tmp_path / "jwst_synth_v0.1"
    dataset = release / "dataset"
    dataset.mkdir(parents=True)
    _write_json(
        release / "run_manifest.json",
        {"run_id": "run_test", "seed": 50},
    )

    _write_json(
        dataset / "frame_0000.json",
        {
            "experiment": {"run_id": "run_test", "seed": 50},
            "cameras": {
                "/World/Camera": {
                    "target_path": "/World/Target",
                    "position": [-40.0, 50.0, 30.0],
                    "look_at": [0.0, 0.0, 0.0],
                    "intrinsics": {"focal_length": 24.0},
                }
            },
        },
    )
    controls = {
        "same_randomized_state": controls_valid,
        "same_camera": True,
        "same_render_product": True,
        "same_resolution": True,
        "renderer_only_difference": True,
    }
    _write_json(
        dataset / "counterfactual_pair_0000.json",
        {
            "frame_id": 0,
            "camera": "/World/Camera",
            "resolution": [3, 2],
            "controls": controls,
            "realtime": {"rgb": "/remote/release/dataset/rgb_rt_0000.png"},
            "pathtraced": {"rgb": "/remote/release/dataset/rgb_pt_0000.png"},
        },
    )
    _write_json(dataset / "depth_statistics_0000.json", {"finite_fraction": 0.5})
    _write_json(dataset / "segmentation_classes_0000.json", {"1": "target"})
    _write_json(dataset / "bbox_0000.json", {"data": []})
    _write_json(dataset / "refined_bbox_0000.json", {"data": []})
    np.save(dataset / "depth_0000.npy", np.ones((2, 3), dtype=np.float32))
    for name in (
        "rgb_rt_0000.png",
        "rgb_pt_0000.png",
        "semantic_segmentation_0000.png",
    ):
        (dataset / name).write_bytes(b"fixture")
    return release


def _prediction() -> dict:
    return {
        "schema_version": PERCEPTION_STATE_SCHEMA_VERSION,
        "frame_id": 0,
        "renderer": "realtime",
        "coordinate_frame": "target",
        "units": "m-rad-s",
        "quaternion_order": "xyzw",
        "position_target_m": [20.0, 0.0, 0.0],
        "quaternion_target_xyzw": [0.0, 0.0, 0.0, 1.0],
        "linear_velocity_target_mps": [0.25, 0.0, 0.0],
        "angular_velocity_target_radps": [0.0, 0.0, 0.0],
        "confidence": 0.9,
    }


def test_current_factory_release_loads_as_a_paired_frame(tmp_path: Path):
    release = _factory_release(tmp_path)
    dataset = Group2Dataset(release)

    assert dataset.frame_ids() == (0,)
    frame = dataset.load_frame(0)
    assert frame.run_id == "run_test"
    assert frame.resolution == (3, 2)
    assert frame.camera.position_world_m == (-40.0, 50.0, 30.0)
    assert frame.realtime_rgb_path == release / "dataset" / "rgb_rt_0000.png"
    np.testing.assert_array_equal(frame.load_depth(), np.ones((2, 3)))


def test_factory_pair_must_prove_renderer_only_controls(tmp_path: Path):
    dataset = Group2Dataset(_factory_release(tmp_path, controls_valid=False))

    with pytest.raises(Group2ContractError, match="same_randomized_state"):
        dataset.load_frame(0)


def test_complete_future_prediction_builds_shared_observation():
    observation = prediction_to_policy_observation(
        _prediction(),
        coverage_fraction=0.4,
        abort_requested=True,
        cfg=FreeFlyerConfig(),
    )

    assert observation.shape == (1, 18)
    np.testing.assert_allclose(observation[0, OBS_POSITION], (0.4, 0.0, 0.0))
    np.testing.assert_allclose(observation[0, OBS_QUATERNION], (0.0, 0.0, 0.0, 1.0))
    assert observation[0, OBS_COVERAGE] == 0.4
    assert observation[0, OBS_RANGE] == 0.4
    assert observation[0, OBS_ABORT_REQUESTED] == 1.0


def test_prediction_never_invents_missing_velocity():
    prediction = _prediction()
    del prediction["linear_velocity_target_mps"]

    with pytest.raises(
        Group2ContractError,
        match="linear_velocity_target_mps",
    ):
        prediction_to_policy_observation(
            prediction,
            coverage_fraction=0.0,
            abort_requested=False,
            cfg=FreeFlyerConfig(),
        )


def test_same_model_and_policy_compare_rt_pt_and_ground_truth(tmp_path: Path):
    frame = Group2Dataset(_factory_release(tmp_path)).load_frame(0)

    class Model:
        def __init__(self):
            self.renderers = []

        def predict(self, model_input):
            self.renderers.append(model_input.renderer)
            prediction = _prediction()
            prediction["renderer"] = model_input.renderer
            prediction["position_target_m"] = [
                20.0 if model_input.renderer == "realtime" else 30.0,
                0.0,
                0.0,
            ]
            return prediction

    class Policy:
        def act(self, observation):
            return np.concatenate((observation[:, :3], np.zeros((1, 3))), axis=1)

    model = Model()
    result = compare_policy_actions(
        frame,
        perception_model=model,
        controller=Policy(),
        ground_truth_state=TargetRelativeState(
            position_m=np.asarray(((25.0, 0.0, 0.0),)),
            quaternion_xyzw=np.asarray(((0.0, 0.0, 0.0, 1.0),)),
            linear_velocity_mps=np.zeros((1, 3)),
            angular_velocity_radps=np.zeros((1, 3)),
        ),
        coverage_fraction=0.0,
        abort_requested=False,
        cfg=FreeFlyerConfig(),
    )

    assert model.renderers == ["realtime", "pathtraced"]
    assert result.realtime_action[0, 0] == 0.4
    assert result.pathtraced_action[0, 0] == 0.6
    assert result.ground_truth_action[0, 0] == 0.5
