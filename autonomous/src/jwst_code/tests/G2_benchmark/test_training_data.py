"""Training crops: one window per view for all renderers, independent of workers and resumes; targets; sampler."""
import json

import numpy as np
import pytest
import torch

from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.training import data as D
from G2_benchmark.models.taxonomy import class_table
from tests.G2_benchmark.dataset_fixtures import FAMILY_IDS, write_g2_root


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("training_data")
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root, optionb=False)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="d", workers=2)
    write_dataset(root / "datasets" / "d", rows, meta)
    return root / "datasets" / "d"


def _same(a, b):
    return all(torch.equal(a[key], b[key]) for key in ("images", "targets", "same_label")) and \
        a["renderers"] == b["renderers"] and a["view_id"] == b["view_id"]


def test_views_hold_all_renderers_and_crops_share_one_window(dataset):
    data = D.ViewDataset(dataset, crop=32, seed=50)
    assert len(data) == 13                                         # 14 training views, one duplicate left out
    item = data[(0, 0)]
    assert item["renderers"] == ["rt", "pt", "raster"] and item["images"].shape == (3, 3, 32, 32)
    assert item["images"].dtype == torch.uint8 and item["targets"].shape == (3, 32, 32)
    # RT and PT share the frame's GT; the window is the same for every renderer of the view (no ignore here).
    assert torch.equal(item["targets"][0], item["targets"][1])
    assert torch.equal(item["same_label"].bool(), item["targets"][2] == item["targets"][0])


def test_window_depends_only_on_seed_epoch_and_view(dataset):
    first = D.ViewDataset(dataset, crop=32, seed=50)
    again = D.ViewDataset(dataset, crop=32, seed=50)
    for key in ((0, 0), (5, 3), (12, 7)):
        assert _same(first[key], again[key])
    assert not torch.equal(first[(5, 3)]["images"], first[(5, 4)]["images"]) or \
        not torch.equal(first[(5, 3)]["images"], first[(6, 3)]["images"])
    sampler = D.EpochSampler(len(first), 50)
    sampler.set_epoch(2)
    loader = D.make_loader(first, sampler, workers=4)
    through_workers = list(loader)
    assert [item["view_id"] for item in through_workers] == [first.views[i][0] for i in sampler.order(2)]
    for item, index in zip(through_workers, sampler.order(2)):
        assert _same(item, first[(index, 2)])
    sampler.set_epoch(2, start=5)
    assert [key for key in sampler] == [(i, 2) for i in sampler.order(2)[5:]] and len(sampler) == 8


def test_missing_cache_entries_and_oversized_crops_are_refused_at_start(dataset, tmp_path):
    with pytest.raises(ValueError, match="RGB cache"):
        D.ViewDataset(dataset, crop=32, cache_root=tmp_path / "empty_cache")
    allowed = D.ViewDataset(dataset, crop=32, cache_root=tmp_path / "empty_cache", allow_uncached=True)
    assert _same(allowed[(2, 1)], D.ViewDataset(dataset, crop=32)[(2, 1)])
    with pytest.raises(ValueError, match="does not fit"):
        D.ViewDataset(dataset, crop=32, late_crop=72, late_start=1)          # the synthetic frames are 80x64


def test_make_loader_refuses_fewer_than_four_workers(dataset):
    data = D.ViewDataset(dataset, crop=32)
    with pytest.raises(ValueError, match="at least 4"):
        D.make_loader(data, D.EpochSampler(len(data), 50), workers=2)


def test_targets_ignore_the_rt_unlabelled_band_in_every_renderer(dataset):
    data = D.ViewDataset(dataset, crop=64, seed=1)                 # full height, so the band is in every crop
    index = next(i for i, (view, _) in enumerate(data.views) if view == "capture_aaaa00000002:1")
    item = data[(index, 0)]
    assert (item["targets"][:, 56:60, :] == 255).all()
    assert not (item["targets"][:, :56, :] == 255).any()


def test_crop_centres_favour_small_classes():
    gt = np.zeros((1536, 1536), dtype=np.uint8)
    gt[:, :1000] = 3                                               # a large sunshield
    gt[1000:1016, 1300:1316] = 7                                   # a 256-px sensor
    counts = np.bincount(gt.reshape(-1), minlength=10)
    names = class_table(FAMILY_IDS)["names"]
    rows = [{f"gt_px_{name}": int(counts[i]) for i, name in enumerate(names)}]
    weights = D.centre_weights(rows, class_table(FAMILY_IDS))
    assert weights[7] > weights[3] > 0 and weights[0] == weights[9] == 0 and weights.sum() == pytest.approx(1)
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(300):
        y0, x0 = D.crop_window(gt, counts, weights, rng, 1024, gt.shape)
        assert 0 <= y0 <= 512 and 0 <= x0 <= 512
        hits += bool((gt[y0:y0 + 1024, x0:x0 + 1024] == 7).any())
    assert hits > 300 * 0.65                                       # uniform windows would hold it ~43% of the time


def test_geo_photo_augmentation_moves_images_and_masks_together(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)[(3, 1)]
    augmented = D.ViewDataset(dataset, crop=32, seed=50, aug="geo_photo")[(3, 1)]
    assert augmented["images"].shape == plain["images"].shape
    assert sorted(augmented["targets"].reshape(-1).tolist()) == sorted(plain["targets"].reshape(-1).tolist())


# ========================================================================================================
# DOMAIN RANDOMIZATION: TRAINED RENDERERS, RANDOMIZED RASTER VARIANTS, SENSOR RANDOMIZATION
# ========================================================================================================
SENSOR_IDENTITY = {"gain": [1.0, 1.0], "white_balance": 0.0, "gamma": [1.0, 1.0], "blur_p": 0.0,
                   "blur_sigma_px": [0.5, 0.5], "read_noise": [0.0, 0.0], "shot_noise": [0.0, 0.0]}
KEYS = ((0, 0), (5, 3), (12, 7), (3, 1), (8, 2))


@pytest.fixture(scope="module")
def variants(dataset, tmp_path_factory):
    from G2_benchmark.dataset.variants import read_variants
    from tests.G2_benchmark.dataset_fixtures import write_variant_runs

    runs = write_variant_runs(dataset, tmp_path_factory.mktemp("variants"), variants=3)
    return read_variants(runs)[0]


def test_the_default_item_is_unchanged_when_every_renderer_is_named(dataset):
    plain, named = D.ViewDataset(dataset, crop=32, seed=50), D.ViewDataset(dataset, crop=32, seed=50,
                                                                         train_renderers=["raster", "rt", "pt"])
    assert named.train_renderers == ("rt", "pt", "raster")
    for key in KEYS:
        assert _same(plain[key], named[key])


def test_training_on_one_renderer_keeps_the_window_target_and_ignore_band(dataset):
    full, raster = D.ViewDataset(dataset, crop=32, seed=50), D.ViewDataset(dataset, crop=32, seed=50,
                                                                          train_renderers=["raster"])
    for key in KEYS:
        a, b = full[key], raster[key]
        assert b["renderers"] == ["raster"] and b["images"].shape == (1, 3, 32, 32)
        assert torch.equal(b["images"][0], a["images"][2]) and torch.equal(b["targets"][0], a["targets"][2])
        assert torch.equal(b["same_label"], a["same_label"])
    pt = D.ViewDataset(dataset, crop=64, seed=1, train_renderers=["pt"])
    index = next(i for i, (view, _) in enumerate(pt.views) if view == "capture_aaaa00000002:1")
    assert (pt[(index, 0)]["targets"][:, 56:60, :] == 255).all()       # the RT band still reaches a PT-only item
    with pytest.raises(ValueError, match="train_renderers"):
        D.ViewDataset(dataset, crop=32, train_renderers=["raster"], renderers=("rt", "pt"))


def test_raster_variants_swap_only_the_raster_crop_reproducibly(dataset, variants):
    full = D.ViewDataset(dataset, crop=32, seed=50)
    randomized = D.ViewDataset(dataset, crop=32, seed=50, train_renderers=["raster"], raster_variants=variants)
    again = D.ViewDataset(dataset, crop=32, seed=50, train_renderers=["raster"], raster_variants=variants)
    seen = set()
    for index in range(len(full)):
        for epoch in range(6):
            nominal, item = full[(index, epoch)], randomized[(index, epoch)]
            choice = randomized.raster_choice(full.views[index][0], epoch, index)
            seen.add(choice)
            expected = (nominal["images"][2].long() + 40 * choice) % 256       # write_variant_runs' shift
            assert torch.equal(item["images"][0].long(), expected), (index, epoch, choice)
            assert torch.equal(item["targets"][0], nominal["targets"][2])
            assert _same(item, again[(index, epoch)])
    assert seen == {0, 1, 2, 3}                                              # the nominal render and every variant


def test_raster_variants_must_cover_every_view_and_need_the_raster_lane(dataset, variants):
    partial = dict(variants)
    partial.pop(sorted(partial)[0])
    with pytest.raises(ValueError, match="no randomized Raster variants"):
        D.ViewDataset(dataset, crop=32, train_renderers=["raster"], raster_variants=partial)
    with pytest.raises(ValueError, match="'raster' among"):
        D.ViewDataset(dataset, crop=32, train_renderers=["rt"], raster_variants=variants)


def test_sensor_randomization_changes_images_only_and_repeats(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    identity = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=SENSOR_IDENTITY)
    sensor, again = (D.ViewDataset(dataset, crop=32, seed=50, aug="sensor") for _ in range(2))
    changed = 0
    for key in KEYS:
        assert _same(identity[key], plain[key])
        item = sensor[key]
        assert _same(item, again[key]) and torch.equal(item["targets"], plain[key]["targets"])
        changed += not torch.equal(item["images"], plain[key]["images"])
    assert changed == len(KEYS)
    assert sensor.sensor == D.SENSOR_RANDOMIZATION
    with pytest.raises(ValueError, match="aug 'sensor'"):
        D.ViewDataset(dataset, crop=32, sensor=SENSOR_IDENTITY)


def test_strong_randomization_changes_images_only_and_repeats(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    strong, again = (D.ViewDataset(dataset, crop=32, seed=50, aug="strong") for _ in range(2))
    off = D.ViewDataset(dataset, crop=32, seed=50, aug="strong", sensor=SENSOR_IDENTITY, appearance=APPEARANCE_OFF)
    changed = 0
    for key in KEYS:
        item = strong[key]
        assert _same(item, again[key]) and torch.equal(item["targets"], plain[key]["targets"])
        assert torch.equal(item["same_label"], plain[key]["same_label"])
        assert torch.equal(off[key]["images"], plain[key]["images"])           # everything off: the plain item
        changed += not torch.equal(item["images"], plain[key]["images"])
    assert changed == len(KEYS)
    assert strong.sensor == D.load_sensor(D.STRONG_SENSOR) and strong.appearance == D.STRONG_RANDOMIZATION
    with pytest.raises(ValueError, match="aug 'strong'"):
        D.ViewDataset(dataset, crop=32, aug="sensor", appearance=APPEARANCE_OFF)


APPEARANCE_OFF = {"texture_p": 0.0, "background_p": 0.0, "flare_p": 0.0}


def _scene():
    """A 40 x 40 crop: a shaded sunshield (id 3) on the left, empty background on the right."""
    ids = np.zeros((40, 40), dtype=np.uint8)
    ids[:, :20] = 3
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[:, :20] = np.linspace(40, 220, 40, dtype=np.uint8)[:, None, None] * np.array([1, 1, 1], dtype=np.uint8)
    image[:, 20:] = 3
    return image, ids


def test_appearance_recolours_each_component_keeping_its_shading_and_leaves_the_background():
    image, ids = _scene()
    assert np.array_equal(D._appearance(image, ids, np.random.default_rng(1), D.load_appearance(APPEARANCE_OFF)),
                          image)
    solid = D.load_appearance({**APPEARANCE_OFF, "texture_p": 1.0, "pattern_p": 0.0, "texture_alpha": [1.0, 1.0],
                               "texture_brightness": [1.0, 1.0]})
    out = D._appearance(image, ids, np.random.default_rng(2), solid)
    assert np.array_equal(out[:, 20:], image[:, 20:])                          # background untouched
    region = out[:, :20].reshape(-1, 3).astype(np.float64)
    luma = region @ [0.299, 0.587, 0.114]
    source = image[:, :20].reshape(-1, 3).astype(np.float64) @ [0.299, 0.587, 0.114]
    lit = (source > 60) & (region.max(1) < 250)                                 # away from clipping and rounding
    assert lit.sum() > 20
    assert np.allclose(luma[lit], source[lit], atol=12)                         # the shading is kept
    chroma = region[lit] / region[lit].sum(1, keepdims=True)
    assert np.ptp(chroma, axis=0).max() < 0.05 and not np.allclose(chroma[0], 1 / 3, atol=0.02)   # one new hue
    patterned = D.load_appearance({**APPEARANCE_OFF, "texture_p": 1.0, "pattern_p": 1.0, "texture_alpha": [1.0, 1.0],
                                   "pattern_period_px": [4.0, 4.0]})
    hues = D._appearance(image, ids, np.random.default_rng(3), patterned)[:, :20].reshape(-1, 3).astype(np.float64)
    shown = (source > 60) & (hues.max(1) < 250)
    assert np.ptp(hues[shown] / hues[shown].sum(1, keepdims=True), axis=0).max() > 0.05       # two colours
    speckle = D.load_appearance({**APPEARANCE_OFF, "background_p": 1.0, "background_speckle": [0.05, 0.05]})
    noisy = D._appearance(image, ids, np.random.default_rng(4), speckle)
    assert np.array_equal(noisy[:, :20], image[:, :20]) and (noisy[:, 20:] != image[:, 20:]).any()
    glare = D.load_appearance({**APPEARANCE_OFF, "flare_p": 1.0, "flare_gain": [1.0, 1.0]})
    assert (D._appearance(image, ids, np.random.default_rng(5), glare).astype(int) >= image).all()


def test_appearance_draws_do_not_depend_on_the_crop():
    image, ids = _scene()
    other_ids = np.full_like(ids, 7)
    first, second = np.random.default_rng(9), np.random.default_rng(9)
    D._appearance(image, ids, first, D.load_appearance())
    D._appearance(255 - image, other_ids, second, D.load_appearance())
    assert first.random() == second.random()
    for bad, match in (({"texture_p": 1.5}, r"\[0, 1\]"), ({"texture_alpha": [0.5, 1.5]}, "low <= high"),
                       ({"pattern_period_px": [0.0, 4.0]}, "0 < low"), ({"style": 1}, "unknown")):
        with pytest.raises(ValueError, match=match):
            D.load_appearance(bad)


def test_sensor_draws_stay_in_range():
    rng = np.random.default_rng(0)
    image = np.full((48, 48, 3), 128, dtype=np.uint8)
    means = [D._sensor(image, rng, D.load_sensor()).mean() for _ in range(200)]
    # gain 0.5-2 and gamma 0.8-1.25 move a mid-grey anywhere from dark to clipped, and both ends occur
    assert min(means) < 90 and max(means) > 200
    for bad, match in (({"gain": [0.0, 1.0]}, "0 < low"), ({"read_noise": [0.1, 0.0]}, "low <="),
                       ({"white_balance": 1.0}, r"\[0, 1\)"), ({"blur_p": 1.5}, r"\[0, 1\]"),
                       ({"exposure": [1, 2]}, "unknown"), ({"gamma": [1.0]}, "pair")):
        with pytest.raises(ValueError, match=match):
            D.load_sensor(bad)
