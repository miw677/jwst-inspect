"""Building a viewpoint atlas: uniform shell poses that aim the camera at the origin, capture rows on a template's
mounts, image features from every model and image variant (a stand-in segmenter on small real files), and the RTX
parity statistics. The Kit, nvdiffrast and pxr steps run on the workstation and are checked there by their own
parity and identity checks."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from autonomous.viewpoint_policy import atlas_features, atlas_raster, atlas_rtx, atlas_truth  # noqa: E402
from autonomous.viewpoint_policy.atlas import (  # noqa: E402
    CLASSES, FEATURE_SIZE, Atlas, default_camera_axes, mask_features, truth_camera_axes)
from G2_benchmark.capture.pose_restore import frame_pose  # noqa: E402
from tests.G2_benchmark.test_render_flight_cpu import CAMERA_IN_BODY, _row  # noqa: E402


class Geometry:
    """The survey geometry's camera mount (as the aim solver reads it) and a visibility rule: a pose sees the
    samples whose direction lies within 60 degrees of its own."""

    camera_rotation = CAMERA_IN_BODY[:3, :3].T
    camera_offset_m = CAMERA_IN_BODY[3, :3]

    def __init__(self, samples=40, seed=1):
        points = np.random.default_rng(seed).normal(size=(samples, 3))
        self.points = points / np.linalg.norm(points, axis=1, keepdims=True)

    def visible_samples(self, position, rotation):
        return self.points @ (position / np.linalg.norm(position)) > math.cos(math.radians(60))


def test_shell_poses_are_uniform_on_the_standoff_and_aim_the_camera_at_the_origin():
    geometry = Geometry()
    directions, positions, rotations = atlas_truth.shell_poses(geometry, 27.4, 64)
    assert directions.shape == (64, 3) and np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(positions, axis=1), 27.4)
    assert len({tuple(np.round(d, 6)) for d in directions}) == 64
    for position, rotation in zip(positions, rotations):
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9) and np.linalg.det(rotation) > 0
        optical = rotation @ geometry.camera_rotation                 # optical frame in the target frame
        centre = position + rotation @ geometry.camera_offset_m
        towards = -centre / np.linalg.norm(centre)
        assert np.allclose(-optical[:, 2], towards, atol=1e-6)        # the optical axis looks at the origin
    # the axes of the solved rotations; without the mount offset (default_camera_axes) they differ by about a degree
    axes = truth_camera_axes(rotations, geometry.camera_rotation)
    assert np.allclose(axes, default_camera_axes(directions), atol=0.03)
    assert Atlas(directions, 27.4, np.ones((64, 2), dtype=bool), np.zeros(2, dtype=int), camera_axes=axes) is not None
    visible = atlas_truth.visibility(geometry, positions, rotations, log=lambda line: None)
    assert visible.shape == (64, 40) and visible.dtype == bool and visible.any(0).all()


def test_atlas_rows_sit_on_the_template_mounts_and_refuse_another_camera():
    template = [_row(0), _row(1)]
    geometry = Geometry()
    _, positions, rotations = atlas_truth.shell_poses(geometry, 27.4, 5)
    truth = {"camera_rotation": geometry.camera_rotation, "camera_offset_m": geometry.camera_offset_m,
             "mission_origin_m": np.array([1.0, -2.0, 0.5]), "positions_m": positions, "rotations": rotations}
    rows = atlas_raster.atlas_rows(truth, template, capture_run_id="atlas_shell5")
    assert [row["frame"]["frame_id"] for row in rows] == list(range(5))
    for row, position, rotation in zip(rows, positions, rotations):
        pose = frame_pose(row)
        assert np.allclose(pose["body_world"][3, :3], truth["mission_origin_m"] + position)
        assert np.allclose(pose["body_world"][:3, :3], rotation.T)
        assert row["frame"]["capture_run_id"] == "atlas_shell5"
    moved = {**truth, "camera_offset_m": geometry.camera_offset_m + [0.0, 0.0, 0.01]}
    with pytest.raises(ValueError, match="camera mount"):
        atlas_raster.atlas_rows(moved, template, capture_run_id="x")


def write_images(atlas_dir, poses, randomized, size=(20, 16)):
    rng = np.random.default_rng(0)
    for pose in range(poses):
        for variant in ("raster", "rt", "pt", *(f"raster_dr{k}" for k in range(1, randomized + 1))):
            path = atlas_features.source_path(atlas_dir, variant, pose)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)).save(path)


def stand_in_segmenter(checkpoint, device):
    """Real masks from the image: class by brightness band (a model's interface: rgb in, {"mask"} out)."""
    offset = 1 if "dr_" in str(checkpoint) else 0

    def segment(rgb):
        return {"mask": ((rgb.mean(axis=2) // 32).astype(np.uint8) + offset) % (len(CLASSES) + 1)}
    return segment


def test_features_cover_every_model_and_image_and_reproduce_the_camera_draws(tmp_path):
    poses, randomized = 6, 2
    directions, _, _ = atlas_truth.shell_poses(Geometry(), 27.4, poses)
    np.savez(tmp_path / "truth.npz", directions=directions, standoff_m=27.4, visible=np.ones((poses, 16), dtype=bool),
             sample_region=np.arange(16) % len(CLASSES), table_sha256="table")
    write_images(tmp_path, poses, randomized)
    result = atlas_features.build(tmp_path, tmp_path / "models", ["base_s50", "dr_s50", "dr_s51"],
                                  randomized=randomized, keep_images=2, device="cpu", segmenter=stand_in_segmenter,
                                  log=lambda line: None)
    assert result["variants"] == ["raster", "rt", "pt", "dr0", "dr1", "dr2"]
    atlas = Atlas.load(tmp_path / "atlas.npz")
    assert sorted(atlas.features) == ["base_s50", "dr_s50", "dr_s51"]
    sensor = json.loads(json.dumps(atlas.provenance["sensor_randomization"]))
    for model in atlas.features:
        segment = stand_in_segmenter(model, "cpu")
        for variant in result["variants"]:
            stored = atlas.features[model][variant]
            assert stored.shape == (poses, FEATURE_SIZE)
            for pose in (0, poses - 1):
                image = atlas_features.atlas_image(tmp_path, variant, pose, sensor=sensor, seed=50)
                assert np.array_equal(stored[pose], mask_features(segment(image)["mask"]))
    # dr0 is the nominal render with a camera draw: a different image, the same draw every time
    nominal = atlas_features.atlas_image(tmp_path, "raster", 3, sensor=sensor, seed=50)
    drawn = atlas_features.atlas_image(tmp_path, "dr0", 3, sensor=sensor, seed=50)
    assert not np.array_equal(nominal, drawn)
    assert np.array_equal(drawn, atlas_features.atlas_image(tmp_path, "dr0", 3, sensor=sensor, seed=50))
    assert not np.array_equal(drawn, atlas_features.atlas_image(tmp_path, "dr0", 3, sensor=sensor, seed=51))
    kept = sorted(p.relative_to(tmp_path / "pred").parts[0] for p in (tmp_path / "pred").rglob("*.png"))
    assert set(kept) == {"base_s50", "dr_s50"} and len(kept) == 2 * 6 * poses       # *_s50 models, every image
    assert sorted(p.name for p in (tmp_path / "dr_images" / "dr1").iterdir()) == ["pose_0000.png", "pose_0001.png"]
    (tmp_path / "rtx" / "pt" / "pose_0002.png").unlink()
    with pytest.raises(FileNotFoundError, match="1 atlas images are missing"):
        atlas_features.build(tmp_path, tmp_path / "models", ["base_s50"], randomized=randomized, device="cpu",
                             segmenter=stand_in_segmenter, log=lambda line: None)


def test_parity_measures_noise_and_shift_and_refuses_another_size():
    rng = np.random.default_rng(3)
    original = rng.integers(20, 230, size=(30, 40, 3), dtype=np.uint8)
    assert atlas_rtx.parity(original.copy(), original) == {"mad": 0.0, "p99_abs": 0.0,
                                                           "mean_render": float(original.mean()),
                                                           "mean_original": float(original.mean())}
    shifted = atlas_rtx.parity(original + np.uint8(5), original)
    assert shifted["mad"] == pytest.approx(5.0) and shifted["mean_render"] - shifted["mean_original"] == \
        pytest.approx(5.0)
    with pytest.raises(ValueError, match="differ in size"):
        atlas_rtx.parity(original[:10], original)
