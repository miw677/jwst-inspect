"""Prediction conversion, paired-model identity and isolated capture-state records."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import OBS_ABORT_REQUESTED
from autonomous.environment.definitions import OBS_COVERAGE
from autonomous.environment.definitions import OBS_POSITION
from autonomous.environment.definitions import OBS_QUATERNION
from autonomous.environment.definitions import OBS_RANGE
from autonomous.environment.definitions import TargetRelativeState
from dataclasses import replace
from interface.group2.group2_adapter import PERCEPTION_STATE_SCHEMA_VERSION
from interface.group2.group2_adapter import PerceptionStateEstimate
from interface.group2.group2_adapter import copy_inspector_state
from interface.group2.group2_adapter import predict_frame_states
from interface.group2.group2_adapter import prediction_to_policy_observation
from interface.group2.group2_adapter import serialize_inspector_state
from interface.group2.group2_reader import Group2ContractError
from interface.group2.group2_reader import Group2Dataset
from pathlib import Path
from tests.helpers import state
import json
import numpy as np
import pytest


def _write_json(path: Path, value: dict) -> None:
    """Write one JSON fixture for the flat Factory layout."""
    path.write_text(json.dumps(value), encoding="utf-8")

def _factory_release(tmp_path: Path, *, controls_valid: bool = True) -> Path:
    """Create a minimal paired release with real depth and placeholder RGB artifacts."""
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
    """Return one complete, valid external prediction in the agreed coordinate convention."""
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

def test_complete_future_prediction_builds_shared_observation():
    """Preserve the core observation layout and caller-supplied mission signals."""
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
    """Reject incomplete kinematics rather than substituting zero velocity."""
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
    """Use one model for both images and leave all policy execution to the caller."""
    frame = Group2Dataset(_factory_release(tmp_path)).load_frame(0)

    class Model:
        def __init__(self):
            """Track which renderer inputs the shared model receives."""
            self.renderers = []

        def predict(self, model_input):
            """Return distinguishable RT/PT estimates with matching frame metadata."""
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
            """Return a deterministic action for comparing the three supplied observations."""
            return np.concatenate((observation[:, :3], np.zeros((1, 3))), axis=1)

    model = Model()
    estimates = predict_frame_states(frame, model)
    cfg = FreeFlyerConfig()
    actions = {name: Policy().act(estimate.to_policy_observation(
        coverage_fraction=0.0, abort_requested=False, cfg=cfg))
        for name, estimate in estimates.items()}
    truth = TargetRelativeState(np.array([[25., 0, 0]]), np.array([[0., 0, 0, 1]]),
                                np.zeros((1, 3)), np.zeros((1, 3)))
    truth_action = Policy().act(truth.to_policy_observation(coverage_fraction=0., abort_requested=False, cfg=cfg))
    from autonomous.evaluation.metrics import compare_actions
    differences = compare_actions(actions["realtime"], actions["pathtraced"], truth_action)
    np.testing.assert_allclose(differences["pathtraced_minus_realtime"], [[.2, 0, 0, 0, 0, 0]])
    assert model.renderers == ["realtime", "pathtraced"]
    assert actions["realtime"][0, 0] == 0.4
    assert actions["pathtraced"][0, 0] == 0.6
    assert truth_action[0, 0] == 0.5


def test_complete_state_required_and_inputs_are_copied():
    """Copy valid input arrays and reject missing, nonfinite or unnormalized state components."""
    source = state()
    copied = copy_inspector_state(source)
    copied.position_m[0, 0] = 99
    assert source.position_m[0, 0] == 35
    for invalid in (
        replace(source, linear_velocity_mps=None),
        replace(source, position_m=np.full((1, 3), np.nan)),
        replace(source, quaternion_xyzw=np.zeros((1, 4))),
    ):
        with pytest.raises(ValueError):
            copy_inspector_state(invalid)


@pytest.mark.parametrize("field,value,message", [
    ("schema_version", "other", "schema_version"),
    ("coordinate_frame", "camera", "coordinate_frame"),
    ("units", "cm-deg-s", "units"),
    ("quaternion_order", "wxyz", "quaternion_order"),
    ("frame_id", -1, "non-negative integer"),
    ("frame_id", "bad", "non-negative integer"),
    ("renderer", "other", "renderer must be one"),
    ("confidence", np.nan, "confidence"),
    ("confidence", 1.01, "confidence"),
    ("position_target_m", [1, 2], "position_target_m must contain 3"),
    ("linear_velocity_target_mps", [0, np.inf, 0], "linear_velocity_target_mps must contain 3"),
    ("angular_velocity_target_radps", [0, 0], "angular_velocity_target_radps must contain 3"),
    ("quaternion_target_xyzw", [0, 0, 0, 2], "must be normalized"),
])
def test_prediction_contract_rejects_invalid_declarations_and_state(field, value, message):
    """Reject incompatible external records before constructing a policy observation."""
    prediction = _prediction()
    prediction[field] = value
    with pytest.raises(Group2ContractError, match=message):
        PerceptionStateEstimate.from_mapping(prediction)


def test_estimate_properties_share_core_state_and_keep_prediction_precision():
    """Expose tuples from the single core state without duplicating state storage or reducing precision."""
    prediction = _prediction()
    prediction["position_target_m"] = [20.123456789, 2., 3.]
    estimate = PerceptionStateEstimate.from_mapping(prediction)
    for property_name, state_name in (
        ("position_target_m", "position_m"), ("quaternion_target_xyzw", "quaternion_xyzw"),
        ("linear_velocity_target_mps", "linear_velocity_mps"),
        ("angular_velocity_target_radps", "angular_velocity_radps"),
    ):
        component = getattr(estimate.state, state_name)
        assert component.dtype == np.float64
        assert getattr(estimate, property_name) == tuple(component[0])
    prediction["position_target_m"][0] = 99
    assert estimate.position_target_m[0] == 20.123456789
    estimate.state.position_m[0, 0] = 30
    assert estimate.position_target_m[0] == 30


@pytest.mark.parametrize("coverage", [-0.01, 1.01, np.nan])
def test_estimate_requires_valid_caller_coverage(coverage):
    """Validate the supplied mission signal without computing a second coverage history."""
    estimate = PerceptionStateEstimate.from_mapping(_prediction())
    with pytest.raises(Group2ContractError, match="coverage_fraction"):
        estimate.to_policy_observation(coverage_fraction=coverage, abort_requested=False, cfg=FreeFlyerConfig())


@pytest.mark.parametrize("failed_renderer", ["realtime", "pathtraced"])
@pytest.mark.parametrize("mismatch", ["frame_id", "renderer"])
def test_paired_predictions_stop_at_first_identity_mismatch(tmp_path, failed_renderer, mismatch):
    """Reject a result from the wrong frame/renderer and stop before any later model call."""
    frame = Group2Dataset(_factory_release(tmp_path)).load_frame(0)

    class Model:
        """Inject one wrong identity into an otherwise valid model response."""

        def __init__(self):
            """Store the ordered renderer call trace."""
            self.calls = []

        def predict(self, model_input):
            """Return the requested renderer identity except at the selected failing step."""
            self.calls.append(model_input.renderer)
            prediction = _prediction()
            prediction["renderer"] = model_input.renderer
            if model_input.renderer == failed_renderer:
                prediction[mismatch] = 1 if mismatch == "frame_id" else (
                    "pathtraced" if failed_renderer == "realtime" else "realtime"
                )
            return prediction

    model = Model()
    with pytest.raises(Group2ContractError, match=f"model prediction {mismatch} mismatch"):
        predict_frame_states(frame, model)
    expected_calls = ["realtime"] if failed_renderer == "realtime" else ["realtime", "pathtraced"]
    assert model.calls == expected_calls


def test_capture_snapshot_and_serialization_keep_dtype_order_and_array_isolation():
    """Preserve float32 capture values and JSON field order without modifying any caller-owned array."""
    source = state(position=(35.123456789, 2., 3.))
    copied = copy_inspector_state(source)
    serialized = serialize_inspector_state(source)
    field_names = ("position_m", "quaternion_xyzw", "linear_velocity_mps", "angular_velocity_radps")
    assert tuple(serialized) == field_names
    for name in field_names:
        original = getattr(source, name)
        component = getattr(copied, name)
        assert component.dtype == np.float32
        assert not np.shares_memory(component, original)
        assert serialized[name] == original.astype(np.float32)[0].tolist()
        before = original.copy()
        component[:] = 99
        serialized[name][0] = -99
        np.testing.assert_array_equal(original, before)
    json.dumps(serialize_inspector_state(source), allow_nan=False)


def test_capture_snapshot_rejects_multiple_inspectors():
    """Keep the single-inspector exchange boundary while the core can support larger batches."""
    source = state()
    with pytest.raises(ValueError, match="position_m must have shape"):
        copy_inspector_state(replace(source, position_m=np.repeat(source.position_m, 2, axis=0)))
