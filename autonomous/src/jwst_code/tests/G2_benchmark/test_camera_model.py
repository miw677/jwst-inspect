"""The scoring stress test's fixed camera: loading, a neutral camera that changes nothing, frames reproducible by row
id, each effect, and the scorer's camera path (every image through the camera, its parameters beside the results)."""
import json

import numpy as np
import pytest

from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.images import decode_rgb
from G2_benchmark.dataset.tables import read_dataset, roots
from G2_benchmark.eval import camera_model as C, score
from G2_benchmark.models.taxonomy import class_table
from tests.G2_benchmark.dataset_fixtures import write_g2_root
from tests.G2_benchmark.test_eval_score import _checkpoint


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("camera_model")
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="tiny", workers=2)
    write_dataset(root / "datasets" / "tiny", rows, meta)
    return root / "datasets" / "tiny"


def _energy(a):
    a = a.astype(float)
    return np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean()


def test_a_neutral_camera_keeps_the_image_and_bad_settings_are_refused():
    image = np.random.default_rng(0).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    assert np.array_equal(C.apply(image, "row-1", C.load({})), image)
    for bad, match in (({"exposure": 0}, "> 0"), ({"vignetting": 1.5}, "at most 1"), ({"jpeg_quality": 99}, "1-95"),
                       ({"bloom_threshold": 1.0}, r"\(0, 1\)"), ({"seed": -1}, "non-negative"),
                       ({"iso": 100}, "unknown"), ({"name": ""}, "non-empty"), ({"haze": -0.1}, ">= 0")):
        with pytest.raises(ValueError, match=match):
            C.load(bad)


def test_frames_repeat_by_row_id_and_the_noise_has_the_stated_strength():
    camera = C.load({"name": "noisy", "seed": 7, "read_noise": 0.02, "shot_noise": 0.05})
    image = np.full((60, 60, 3), 120, dtype=np.uint8)
    first, again, other = (C.apply(image, key, camera) for key in ("a", "a", "b"))
    assert np.array_equal(first, again) and not np.array_equal(first, other)
    assert not np.array_equal(first, C.apply(image, "a", {**camera, "seed": 8}))
    measured = (first.astype(float) - 120).std() / 255
    assert measured == pytest.approx(np.sqrt(0.02 ** 2 + 0.05 ** 2 * 120 / 255), rel=0.1)


def test_each_camera_effect_acts():
    image = np.random.default_rng(1).integers(60, 190, (48, 64, 3), dtype=np.uint8)
    src = image.astype(int)

    def through(**settings):
        return C.apply(image, "k", C.load(settings)).astype(int)

    darker = through(exposure=0.5)
    assert (darker <= src).all() and darker.mean() < 0.6 * src.mean()
    vignetted = through(vignetting=0.5)                      # about the frame centre: every corner is the farthest
    assert (vignetted <= src).all() and np.abs(vignetted[0, 0] - 0.5 * src[0, 0]).max() <= 1
    assert np.abs(vignetted[-1, -1] - 0.5 * src[-1, -1]).max() <= 1
    hazy = through(haze=0.1)
    assert (hazy >= src).all() and abs((hazy - src).mean() - 25.5) < 1.0
    assert _energy(through(blur_sigma_px=2.0)) < 0.5 * _energy(src)
    smeared = through(motion_blur_px=9.0, motion_blur_angle_deg=90.0)              # along the columns
    assert np.abs(np.diff(smeared, axis=0)).mean() < 0.4 * np.abs(np.diff(src, axis=0)).mean()
    hot = through(impulse_density=0.05)
    changed = (hot != src).any(2)
    assert 0.02 < changed.mean() < 0.08 and (hot[changed] >= 170).all()
    assert not np.array_equal(through(jpeg_quality=30), src)
    glint = np.full((48, 48, 3), 40, dtype=np.uint8)
    glint[22:26, 22:26] = 255
    bloomed = C.apply(glint, "k", C.load({"bloom_threshold": 0.9, "bloom_radius_px": 3.0, "bloom_strength": 1.0}))
    bloomed = bloomed.astype(int)
    assert (bloomed >= glint).all() and bloomed[22:26, 16:21].mean() > 45 and bloomed[:5, :5].max() == 40


def test_the_scorer_feeds_every_image_through_the_camera(dataset):
    rows, meta = read_dataset(dataset)
    members, data_roots = [row for row in rows if row["eval_set"] == "val"], roots(meta)
    inspector = class_table(meta["classes"])["inspector_id"]
    camera = C.load({"name": "t", "seed": 2, "exposure": 0.5, "read_noise": 0.02})
    plain = score.FrameDataset(members, data_roots, ["native"], {}, inspector)
    through = score.FrameDataset(members, data_roots, ["native"], {}, inspector, camera)
    assert {row["renderer"] for row in members} == {"raster", "rt", "pt"}
    for index, row in enumerate(members):
        decoded = decode_rgb(data_roots[row["image_root"]] / row["image_path"])
        assert np.array_equal(plain[index]["inputs"]["native"], decoded)
        assert np.array_equal(through[index]["inputs"]["native"], C.apply(decoded, row["row_id"], camera))
        assert not np.array_equal(through[index]["inputs"]["native"], decoded)
        assert np.array_equal(through[index]["gt"], plain[index]["gt"])        # targets never change


def test_scoring_through_a_camera_records_it_and_repeats(dataset, tmp_path):
    spec = score.contender_spec("unet_ft", _checkpoint(tmp_path / "best.pt", 1, dataset))
    plain = score.score(dataset, "val", [spec], tmp_path / "plain", "cpu", workers=0, n_boot=50,
                        write_pred=False)["unet_ft"]
    camera = C.load({"name": "harsh-test", "seed": 3, "exposure": 0.4, "read_noise": 0.05, "shot_noise": 0.1,
                     "jpeg_quality": 50})
    stressed, again = (score.score(dataset, "val", [spec], tmp_path / label, "cpu", workers=0, n_boot=50,
                                   write_pred=False, camera=camera)["unet_ft"] for label in ("stressed", "again"))
    assert json.loads((stressed / score.CAMERA_NAME).read_text(encoding="utf-8")) == camera
    assert not (plain / score.CAMERA_NAME).exists()
    before, after, repeat = (score.read_per_frame(folder / score.PER_FRAME_NAME) for folder in (plain, stressed, again))
    assert [row["row_id"] for row in before] == [row["row_id"] for row in after] == [row["row_id"] for row in repeat]
    assert all(np.array_equal(a["matrix"], b["matrix"]) for a, b in zip(after, repeat))       # reproducible
