"""Building a viewpoint atlas: uniform shell poses that aim the camera at the origin, capture rows on a template's
mounts, image features from every model and image variant (a stand-in segmenter on small real files), and the RTX
parity statistics. The Kit, nvdiffrast and pxr steps run on the workstation and are checked there by their own
parity and identity checks."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import time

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


def test_features_of_another_randomized_folder_go_to_another_atlas_file(tmp_path):
    poses, randomized, models = 4, 2, ["base60_s50", "mild60_s50"]
    directions, _, _ = atlas_truth.shell_poses(Geometry(), 27.4, poses)
    np.savez(tmp_path / "truth.npz", directions=directions, standoff_m=27.4, visible=np.ones((poses, 16), dtype=bool),
             sample_region=np.arange(16) % len(CLASSES), table_sha256="table")
    write_images(tmp_path, poses, randomized)
    rng = np.random.default_rng(9)
    for pose in range(poses):
        for k in range(1, randomized + 1):
            path = atlas_features.source_path(tmp_path, f"raster_dr{k}", pose, "raster_mild")
            assert path.parts[-3] == "raster_mild"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)).save(path)

    def build(**options):
        return atlas_features.build(tmp_path, tmp_path / "models", models, randomized=randomized, keep_images=2,
                                    device="cpu", segmenter=stand_in_segmenter, log=lambda line: None, **options)

    build()
    kept = {p: p.read_bytes() for p in (tmp_path / "dr_images").rglob("*.png")}
    first = (tmp_path / "atlas.npz").read_bytes()
    result = build(dr_name="raster_mild", out_name="atlas_mild.npz", snapshot="snapshots/epoch_060_ema.pt")
    assert result["atlas"] == str(tmp_path / "atlas_mild.npz")
    assert (tmp_path / "atlas.npz").read_bytes() == first                   # the default atlas is left as it was
    assert {p: p.read_bytes() for p in (tmp_path / "dr_images").rglob("*.png")} == kept
    assert sorted(p.name for p in (tmp_path / "dr_images_raster_mild" / "dr1").iterdir()) == \
        ["pose_0000.png", "pose_0001.png"]
    summary = json.loads((tmp_path / "atlas_mild_features_summary.json").read_text(encoding="utf-8"))
    assert summary["sha256"] == result["sha256"] and (tmp_path / "atlas_features_summary.json").is_file()
    default, mild = Atlas.load(tmp_path / "atlas.npz"), Atlas.load(tmp_path / "atlas_mild.npz")
    assert mild.provenance["randomized_renders"] == "raster_mild"
    assert mild.provenance["snapshot"] == "snapshots/epoch_060_ema.pt"
    assert default.provenance["randomized_renders"] == "raster_dr"
    sensor = json.loads(json.dumps(mild.provenance["sensor_randomization"]))
    for model in models:
        segment = stand_in_segmenter(model, "cpu")
        for variant in ("raster", "rt", "pt", "dr0"):                     # the same images in both atlases
            assert np.array_equal(mild.features[model][variant], default.features[model][variant])
        for variant in ("dr1", "dr2"):                                    # the mild folder's renders
            assert not np.array_equal(mild.features[model][variant], default.features[model][variant])
            for pose in range(poses):
                image = atlas_features.atlas_image(tmp_path, variant, pose, sensor=sensor, seed=50,
                                                   dr_name="raster_mild")
                assert np.array_equal(mild.features[model][variant][pose], mask_features(segment(image)["mask"]))
    atlas_features.source_path(tmp_path, "raster_dr2", 1, "raster_mild").unlink()
    with pytest.raises(FileNotFoundError, match="raster_mild"):
        build(dr_name="raster_mild", out_name="atlas_mild.npz")


def test_features_stopped_part_way_resume_to_the_same_atlas_and_a_built_atlas_is_not_built_again(tmp_path):
    poses, randomized, models = 7, 1, ["base_s50", "dr_s50"]
    directions, _, _ = atlas_truth.shell_poses(Geometry(), 27.4, poses)
    np.savez(tmp_path / "truth.npz", directions=directions, standoff_m=27.4, visible=np.ones((poses, 16), dtype=bool),
             sample_region=np.arange(16) % len(CLASSES), table_sha256="table")
    write_images(tmp_path, poses, randomized)
    for name in models:                                     # the checkpoints' bytes belong to the settings
        checkpoint = tmp_path / "models" / name / "snapshots" / "epoch_020_ema.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(name.encode())
    per_pose = (3 + randomized + 1) * len(models)            # segmentations of one pose
    segmented = []

    def counting_segmenter(checkpoint, device):
        segment = stand_in_segmenter(checkpoint, device)

        def counted(rgb):
            segmented.append(checkpoint)
            return segment(rgb)
        return counted

    def build(**options):
        return atlas_features.build(tmp_path, tmp_path / "models", models, randomized=randomized, keep_images=2,
                                    device="cpu", segmenter=counting_segmenter, log=lambda line: None, **options)

    whole = build(out_name="whole.npz")                     # the same atlas in one go
    assert len(segmented) == poses * per_pose
    segmented.clear()
    # stopped two images into pose 4, with a partial save every 3 poses: poses 0-3 are kept, pose 4 is done again
    result = build(save_every=3, stop=lambda: len(segmented) >= 4 * per_pose + 2 * len(models))
    assert result["stopped"] and result["done"] == 4 and result["atlas"] is None
    assert not (tmp_path / "atlas.npz").exists() and (tmp_path / "atlas_partial.npz").is_file()
    segmented.clear()
    result = build()
    assert result["resumed_from"] == 4 and len(segmented) == (poses - 4) * per_pose
    assert not (tmp_path / "atlas_partial.npz").exists()
    atlas, reference = Atlas.load(tmp_path / "atlas.npz"), Atlas.load(tmp_path / "whole.npz")
    for name in models:
        for variant in whole["variants"]:
            assert np.array_equal(atlas.features[name][variant], reference.features[name][variant])
    assert atlas.provenance["checkpoint_sha256"] == reference.provenance["checkpoint_sha256"] != {}
    built = (tmp_path / "atlas.npz").read_bytes()
    segmented.clear()
    again = build()                                         # built with these settings: nothing is segmented again
    assert again["already_built"] and again["sha256"] == result["sha256"] and not segmented
    assert (tmp_path / "atlas.npz").read_bytes() == built
    (tmp_path / "models" / "dr_s50" / "snapshots" / "epoch_020_ema.pt").write_bytes(b"retrained")
    assert "already_built" not in build() and len(segmented) == poses * per_pose
    assert build(seed=51, stop=lambda: True)["done"] == 0    # a partial file of other settings ...
    with pytest.raises(ValueError, match="other settings"):  # ... is refused, not mixed in
        build()


def test_an_atlas_file_in_another_folder_keeps_its_partial_file_and_summary_beside_it(tmp_path):
    """--out at an absolute path (an AWS job's declared output folder, which the lane creates as a folder): the partial
    file, the atlas and its summary go there, a stopped run resumes from there, and the atlas folder gets none of
    them."""
    poses, randomized, models = 5, 1, ["base_s50"]
    directions, _, _ = atlas_truth.shell_poses(Geometry(), 27.4, poses)
    atlas_dir, out = tmp_path / "atlas", tmp_path / "out" / "ens" / "atlas_ens.npz"
    atlas_dir.mkdir()
    np.savez(atlas_dir / "truth.npz", directions=directions, standoff_m=27.4, visible=np.ones((poses, 16), dtype=bool),
             sample_region=np.arange(16) % len(CLASSES), table_sha256="table")
    write_images(atlas_dir, poses, randomized)
    checkpoint = tmp_path / "models" / "base_s50" / "snapshots" / "epoch_020_ema.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"base")
    segmented = []

    def counting_segmenter(path, device):
        segment = stand_in_segmenter(path, device)

        def counted(rgb):
            segmented.append(path)
            return segment(rgb)
        return counted

    def build(**options):
        return atlas_features.build(atlas_dir, tmp_path / "models", models, randomized=randomized, keep_images=0,
                                    device="cpu", segmenter=counting_segmenter, log=lambda line: None,
                                    out_name=str(out), **options)

    per_pose = 3 + randomized + 1
    result = build(save_every=2, stop=lambda: len(segmented) >= 2 * per_pose + 1)
    assert result["stopped"] and result["done"] == 2 and (out.parent / "atlas_ens_partial.npz").is_file()
    segmented.clear()
    result = build()
    assert result["resumed_from"] == 2 and len(segmented) == (poses - 2) * per_pose
    assert result["atlas"] == str(out) and out.is_file() and (out.parent / "atlas_ens_features_summary.json").is_file()
    assert not (out.parent / "atlas_ens_partial.npz").exists() and not any(atlas_dir.glob("atlas_ens*"))


def test_sigterm_makes_the_features_command_save_and_exit_75(tmp_path, monkeypatch):
    seen = {}

    def build(atlas_dir, models_dir, models, *, stop, **options):
        os.kill(os.getpid(), signal.SIGTERM)                # as Slurm at a time limit, or scancel
        deadline = time.monotonic() + 5.0
        while not stop() and time.monotonic() < deadline:
            time.sleep(0.01)
        seen["stop"] = stop()
        return {"atlas": None, "partial": str(atlas_dir / "atlas_partial.npz"), "done": 3, "poses": 8,
                "stopped": True}

    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(atlas_features, "build", build)
    try:
        code = atlas_features.main([str(tmp_path), "base_s50", "--models-dir", str(tmp_path), "--device", "cpu"])
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert seen["stop"] is True and code == atlas_features.EXIT_INTERRUPTED == 75


def test_a_complete_render_of_the_same_settings_is_kept_and_one_of_other_settings_refused(tmp_path):
    from G2_benchmark.raster import randomize as R

    defaults, nominal = R.load_randomization(None), R.load_randomization(atlas_raster.NOMINAL)
    mild = R.load_randomization({"base_color_scale": [0.8, 1.25], "base_color_jitter": 0.03,
                                 "metallic_resample_p": 0.0})
    folder = tmp_path / "raster_dr"
    assert not atlas_raster.complete_render(folder, defaults, 4, 50)        # nothing rendered yet
    folder.mkdir()

    def report(status, randomization, variants, seed):
        (folder / "report.json").write_text(json.dumps({"status": status, "randomization": randomization,
                                                        "variants": variants, "seed": seed}), encoding="utf-8")

    report("failed", defaults, 4, 50)
    assert not atlas_raster.complete_render(folder, defaults, 4, 50)        # the renderer refuses it and says so
    report("complete", defaults, 4, 50)
    assert atlas_raster.complete_render(folder, defaults, 4, 50)
    for other in ((mild, 4, 50), (defaults, 2, 50), (defaults, 4, 51)):
        with pytest.raises(ValueError, match="other settings"):
            atlas_raster.complete_render(folder, *other)
    report("complete", nominal, 1, 50)
    assert atlas_raster.complete_render(folder, nominal, 1, 50)
    assert nominal["sha256"] != defaults["sha256"] != mild["sha256"]


def test_pose_rows_are_written_once_and_a_second_run_must_compute_the_same_poses(tmp_path):
    geometry = Geometry()
    _, positions, rotations = atlas_truth.shell_poses(geometry, 27.4, 5)
    truth = {"camera_rotation": geometry.camera_rotation, "camera_offset_m": geometry.camera_offset_m,
             "mission_origin_m": np.array([1.0, -2.0, 0.5]), "positions_m": positions, "rotations": rotations}
    rows = atlas_raster.atlas_rows(truth, [_row(0), _row(1)], capture_run_id="atlas_shell5")
    atlas_raster.write_pose_rows(tmp_path, Path("template"), rows)
    written = (tmp_path / "pose_rows.json").read_bytes()
    assert json.loads(written)["rows"] == json.loads(json.dumps(rows))
    atlas_raster.write_pose_rows(tmp_path, Path("template"), atlas_raster.atlas_rows(
        truth, [_row(0), _row(1)], capture_run_id="atlas_shell5"))         # the same poses again: kept
    assert (tmp_path / "pose_rows.json").read_bytes() == written
    for template, other in ((Path("template"), atlas_raster.atlas_rows(truth, [_row(0)], capture_run_id="other")),
                            (Path("another"), rows)):
        with pytest.raises(ValueError, match="other poses"):
            atlas_raster.write_pose_rows(tmp_path, template, other)
    assert (tmp_path / "pose_rows.json").read_bytes() == written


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


def test_a_model_folder_with_an_ensemble_manifest_is_read_as_that_ensemble(tmp_path):
    poses = 4
    directions, _, _ = atlas_truth.shell_poses(Geometry(), 27.4, poses)
    np.savez(tmp_path / "truth.npz", directions=directions, standoff_m=27.4, visible=np.ones((poses, 16), dtype=bool),
             sample_region=np.arange(16) % len(CLASSES), table_sha256="table")
    write_images(tmp_path, poses, 1)
    manifest = tmp_path / "models" / "ens_s50" / "ensemble.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"schema": "g3-segmenter-ensemble-v1", "members": ["a.pt", "b.pt"]}))
    seen = []

    def recording(checkpoint, device):
        seen.append(checkpoint)
        return stand_in_segmenter(checkpoint, device)

    atlas_features.build(tmp_path, tmp_path / "models", ["base_s50", "ens_s50"], randomized=1, keep_images=0,
                         device="cpu", segmenter=recording, log=lambda line: None)
    assert seen == [tmp_path / "models" / "base_s50" / "snapshots" / "epoch_020_ema.pt", manifest]
    assert sorted(Atlas.load(tmp_path / "atlas.npz").features) == ["base_s50", "ens_s50"]
