"""Factory release reading, metadata validation and lazy artifact access."""

from interface.group2.group2_reader import Group2ContractError
from interface.group2.group2_reader import Group2Dataset
from interface.group2 import group2_reader
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pytest


def _write_json(path: Path, value: dict) -> None:
    """Write one metadata fixture as UTF-8 JSON."""
    path.write_text(json.dumps(value), encoding="utf-8")

def _factory_release(tmp_path: Path, *, controls_valid: bool = True) -> Path:
    """Create a minimal flat release with sidecars, placeholder RGB files and a real depth array."""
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

def test_current_factory_release_loads_as_a_paired_frame(tmp_path: Path):
    """Read matching RT/PT metadata and relocate recorded RGB paths to the local release."""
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
    """Reject a pair whose sidecar does not explicitly attest matching randomized state."""
    dataset = Group2Dataset(_factory_release(tmp_path, controls_valid=False))

    with pytest.raises(Group2ContractError, match="same_randomized_state"):
        dataset.load_frame(0)


@pytest.mark.parametrize("sidecar,keys,value,message", [
    ("counterfactual_pair", ("frame_id",), 1, "frame_id mismatch"),
    ("counterfactual_pair", ("controls",), None, "controls are missing"),
    ("counterfactual_pair", ("controls", "same_camera"), 1, "same_camera"),
    ("counterfactual_pair", ("resolution",), [0, 2], "invalid counterfactual resolution"),
    ("counterfactual_pair", ("resolution",), ["bad", 2], "invalid counterfactual resolution"),
    ("counterfactual_pair", ("realtime",), {}, "missing realtime.rgb"),
    ("frame", ("cameras",), {}, "no camera metadata"),
    ("frame", ("cameras", "/World/Camera"), [], "camera metadata must be an object"),
    ("frame", ("cameras", "/World/Camera", "target_path"), "", "target_path is missing"),
    ("frame", ("cameras", "/World/Camera", "intrinsics"), [], "intrinsics must be an object"),
    ("frame", ("cameras", "/World/Camera", "position"), [1, 2], "position must contain 3"),
    ("frame", ("cameras", "/World/Camera", "look_at"), [0, np.nan, 0], "look_at must contain 3"),
    ("frame", ("experiment",), None, "experiment metadata is missing"),
    ("frame", ("experiment", "run_id"), "other_run", "run_id does not match"),
    ("frame", ("experiment", "seed"), 51, "seed does not match"),
])
def test_invalid_frame_metadata_is_rejected(tmp_path, sidecar, keys, value, message):
    """Reject mismatched pair, camera and experiment records before exposing a model input."""
    release = _factory_release(tmp_path)
    path = release / "dataset" / f"{sidecar}_0000.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    parent = record
    for key in keys[:-1]:
        parent = parent[key]
    parent[keys[-1]] = value
    _write_json(path, record)
    with pytest.raises(Group2ContractError, match=message):
        Group2Dataset(release).load_frame(0)


def test_single_camera_and_manifest_fallbacks_preserve_original_metadata(tmp_path):
    """Use established single-camera/run defaults while retaining untouched source metadata in the bundle."""
    release = _factory_release(tmp_path)
    frame_path = release / "dataset/frame_0000.json"
    frame_record = json.loads(frame_path.read_text(encoding="utf-8"))
    frame_record["experiment"] = {}
    _write_json(frame_path, frame_record)
    pair_path = release / "dataset/counterfactual_pair_0000.json"
    pair_record = json.loads(pair_path.read_text(encoding="utf-8"))
    pair_record["camera"] = "/Old/Camera"
    _write_json(pair_path, pair_record)

    frame = Group2Dataset(release).load_frame(0)
    assert (frame.run_id, frame.seed, frame.camera.camera_path) == ("run_test", 50, "/World/Camera")
    assert frame.frame_metadata == frame_record
    assert frame.pair_metadata == pair_record
    assert asdict(frame)["camera"]["position_world_m"] == (-40., 50., 30.)

    frame_record["cameras"]["/Second/Camera"] = frame_record["cameras"]["/World/Camera"]
    _write_json(frame_path, frame_record)
    with pytest.raises(Group2ContractError, match="does not identify one Factory camera"):
        Group2Dataset(release).load_frame(0)


@pytest.mark.parametrize("renderer", ["realtime", "pathtraced"])
def test_model_input_checks_rgb_access_and_keeps_depth_optional(tmp_path, monkeypatch, renderer):
    """Require the chosen RGB at model handoff; check depth permission only when explicitly requested."""
    frame = Group2Dataset(_factory_release(tmp_path)).load_frame(0)
    checked_paths = []

    def can_read(path, mode):
        """Record read checks and emulate unreadable depth without changing real filesystem permissions."""
        checked_paths.append(path)
        assert mode == group2_reader.os.R_OK
        return path != frame.depth_path

    monkeypatch.setattr(group2_reader.os, "access", can_read)
    model_input = frame.model_input(renderer)
    assert model_input.rgb_path == frame.rgb_path(renderer)
    assert model_input.camera is frame.camera
    assert model_input.frame_metadata is frame.frame_metadata
    assert model_input.depth_path == frame.depth_path
    assert checked_paths == [frame.rgb_path(renderer)]
    with pytest.raises(PermissionError, match="not readable"):
        frame.require_readable_model_inputs(renderer, include_depth=True)
    monkeypatch.setattr(group2_reader.os, "access", lambda path, mode: False)
    with pytest.raises(PermissionError, match="not readable"):
        frame.model_input(renderer)
    with pytest.raises(Group2ContractError, match="renderer must be one"):
        frame.model_input("unknown")


def test_depth_loading_preserves_dtype_and_rejects_wrong_shape_or_pickle(tmp_path):
    """Load actual numeric depth lazily without converting dtype or accepting pickled object arrays."""
    frame = Group2Dataset(_factory_release(tmp_path)).load_frame(0)
    expected = np.arange(6, dtype=np.float64).reshape(2, 3)
    np.save(frame.depth_path, expected)
    np.testing.assert_array_equal(frame.load_depth(), expected)
    assert frame.load_depth().dtype == np.float64
    np.save(frame.depth_path, np.zeros((3, 2)))
    with pytest.raises(Group2ContractError, match="depth shape"):
        frame.load_depth()
    np.save(frame.depth_path, np.array([[{}] * 3] * 2, dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        frame.load_depth()


@pytest.mark.parametrize("contents,message", [("[]", "expected a JSON object"), ("{", "invalid JSON")])
def test_sidecar_errors_precede_later_metadata_validation(tmp_path, contents, message):
    """Finish the ordered sidecar reads before validating pair controls, retaining clear JSON errors."""
    release = _factory_release(tmp_path, controls_valid=False)
    path = release / "dataset/depth_statistics_0000.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(Group2ContractError, match=message):
        Group2Dataset(release).load_frame(0)
    path.unlink()
    with pytest.raises(FileNotFoundError) as error:
        Group2Dataset(release).load_frame(0)
    assert error.value.args == (path,)


def test_numeric_discovery_and_iteration_load_each_frame_in_order(tmp_path):
    """Discover numeric IDs and lazily read copied frame bundles in that order."""
    release = _factory_release(tmp_path)
    directory = release / "dataset"
    originals = tuple(directory.iterdir())
    for frame_id in (10, 2):
        for source in originals:
            target = directory / source.name.replace("0000", f"{frame_id:04d}")
            target.write_bytes(source.read_bytes())
        pair_path = directory / f"counterfactual_pair_{frame_id:04d}.json"
        pair = json.loads(pair_path.read_text(encoding="utf-8"))
        pair["frame_id"] = frame_id
        _write_json(pair_path, pair)
    dataset = Group2Dataset(release)
    assert dataset.frame_ids() == (0, 2, 10)
    assert len(dataset) == 3
    assert [frame.frame_id for frame in dataset] == [0, 2, 10]
    with pytest.raises(Group2ContractError, match="cannot be negative"):
        dataset.load_frame(-1)
    (directory / "frame_invalid.json").write_text("{}", encoding="utf-8")
    with pytest.raises(Group2ContractError, match="invalid Factory frame filename"):
        dataset.frame_ids()
