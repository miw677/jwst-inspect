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


# ---- beyond the real renders: camera effects (SENSOR_EXTRAS) and the per-part randomization ----
def _sensor_before_extras(image, rng, config):
    """The camera randomization as it stood before SENSOR_EXTRAS (78526cd), kept to show it is unchanged."""
    import math
    from scipy.ndimage import gaussian_filter

    gain = math.exp(rng.uniform(math.log(config["gain"][0]), math.log(config["gain"][1])))
    balance = 1.0 + config["white_balance"] * (2.0 * rng.random(3) - 1.0)
    gamma = rng.uniform(*config["gamma"])
    blur, sigma = rng.random(), rng.uniform(*config["blur_sigma_px"])
    read, shot = rng.uniform(*config["read_noise"]), rng.uniform(*config["shot_noise"])
    noise = rng.standard_normal(image.shape, dtype=np.float32)
    value = np.clip(image.astype(np.float32) / 255.0 * np.float32(gain) * balance.astype(np.float32), 0.0, 1.0)
    value = value ** np.float32(gamma)
    if blur < config["blur_p"]:
        value = gaussian_filter(value, sigma=(sigma, sigma, 0.0), mode="nearest")
    value = value + noise * np.sqrt(np.float32(read * read) + np.float32(shot * shot) * value)
    return np.clip(np.rint(value * 255.0), 0, 255).astype(np.uint8)


EXTRAS_OFF = {"motion_blur_p": 0.0, "vignetting": [0.0, 0.0], "haze": [0.0, 0.0], "bloom_p": 0.0,
              "row_noise": [0.0, 0.0], "impulse_density": [0.0, 0.0], "jpeg_p": 0.0}


def test_sensor_without_extras_is_the_earlier_model_and_extras_load_only_when_named():
    image = np.random.default_rng(1).integers(0, 256, (40, 48, 3), dtype=np.uint8)
    for config in (D.load_sensor(), D.load_sensor(D.STRONG_SENSOR), D.load_sensor({"blur_p": 1.0})):
        assert not set(D.SENSOR_EXTRAS) & set(config)
        for seed in range(6):
            new, old = np.random.default_rng(seed), np.random.default_rng(seed)
            assert np.array_equal(D._sensor(image, new, config), _sensor_before_extras(image, old, config))
            assert new.random() == old.random()                                # the same draws, none added
    extras = D.load_sensor({"haze": [0.0, 0.1]})
    assert set(D.SENSOR_EXTRAS) <= set(extras) and extras["jpeg_p"] == 0.0 and extras["haze"] == [0.0, 0.1]
    for bad, match in (({"vignetting": [0.0, 1.5]}, "<= 1.0"), ({"jpeg_quality": [0.5, 90]}, r"\[1, 95\]"),
                       ({"bloom_threshold": 1.0}, r"\(0, 1\)"), ({"motion_blur_p": 2}, r"\[0, 1\]"),
                       ({"impulse_density": [0.0, 0.5]}, "<= 0.1"), ({"glow": 1}, "unknown"),
                       ({"black_level": [0.0, 0.6]}, "<= 0.5"), ({"haze_p": 1.5}, r"\[0, 1\]")):
        with pytest.raises(ValueError, match=match):
            D.load_sensor(bad)


def test_sensor_extras_off_keep_the_image_and_each_extra_acts():
    image = np.random.default_rng(2).integers(70, 180, (64, 64, 3), dtype=np.uint8)
    src = image.astype(int)
    assert np.array_equal(D._sensor(image, np.random.default_rng(3), D.load_sensor(SENSOR_IDENTITY)), image)
    assert np.array_equal(D._sensor(image, np.random.default_rng(3), D.load_sensor({**SENSOR_IDENTITY, **EXTRAS_OFF})),
                          image)

    def one(**extras):
        config = D.load_sensor({**SENSOR_IDENTITY, **EXTRAS_OFF, **extras})
        return D._sensor(image, np.random.default_rng(4), config).astype(int)

    vignetted = one(vignetting=[0.6, 0.6])
    assert (vignetted <= src).all() and vignetted[:8, :8].mean() < src[:8, :8].mean() - 5
    hazy = one(haze=[0.1, 0.1])
    assert (hazy >= src).all() and hazy.mean() > src.mean() + 10 and np.array_equal(one(haze=[0.1, 0.1]), hazy)
    assert np.array_equal(one(haze=[0.1, 0.1], haze_p=0.0), src)                 # drawn, not applied
    crushed = one(black_level=[0.1, 0.1])
    assert (crushed <= src).all() and crushed.mean() < src.mean() - 5
    dark = np.full((16, 16, 3), 20, dtype=np.uint8)                              # 0.078: below the black level
    config = D.load_sensor({**SENSOR_IDENTITY, **EXTRAS_OFF, "black_level": [0.1, 0.1]})
    assert not D._sensor(dark, np.random.default_rng(6), config).any()
    hot = one(impulse_density=[0.05, 0.05])
    changed = (hot != src).any(2)
    assert 0.02 < changed.mean() < 0.08 and (hot[changed] >= 170).all()
    banded = one(row_noise=[0.05, 0.05])
    offsets = (banded - src).mean(axis=(1, 2))
    assert offsets.std() > 5 and np.abs((banded - src) - offsets[:, None, None]).max() <= 1
    blurred = one(motion_blur_p=1.0, motion_blur_px=[9.0, 9.0])

    def energy(a):
        return np.abs(np.diff(a.astype(float), axis=0)).mean() + np.abs(np.diff(a.astype(float), axis=1)).mean()

    assert energy(blurred) < 0.7 * energy(src)
    compressed = one(jpeg_p=1.0, jpeg_quality=[20.0, 20.0])
    assert not np.array_equal(compressed, src) and np.abs(compressed - src).mean() < 40
    glint = np.full((64, 64, 3), 40, dtype=np.uint8)
    glint[30:34, 30:34] = 255
    config = D.load_sensor({**SENSOR_IDENTITY, **EXTRAS_OFF, "bloom_p": 1.0, "bloom_radius_px": [3.0, 3.0],
                            "bloom_strength": [1.0, 1.0]})
    bloomed = D._sensor(glint, np.random.default_rng(5), config).astype(int)
    assert (bloomed >= glint).all() and bloomed[30:34, 24:29].mean() > 45 and bloomed[:5, :5].max() == 40


def _parts_scene():
    """A 40 x 40 crop: a shaded, tinted mirror (id 1) on top, the sensor (id 7) below it, background on the right."""
    ids = np.zeros((40, 40), dtype=np.uint8)
    ids[:20, :30], ids[20:, :30] = 1, 7
    image = np.full((40, 40, 3), 5, dtype=np.uint8)
    image[:, :30] = (np.linspace(30, 200, 30)[None, :, None] * np.array([1.0, 0.8, 0.6])).astype(np.uint8)
    return image, ids


def test_parts_scale_each_part_keep_its_hue_and_leave_the_rest():
    image, ids = _parts_scene()
    src = image.astype(float)
    assert np.array_equal(D._parts(image, ids, np.random.default_rng(1), D.load_parts({})), image)
    out = D._parts(image, ids, np.random.default_rng(2), D.load_parts({"mirror_brightness": [2.0, 2.0]})).astype(float)
    assert np.array_equal(out[ids != 1], src[ids != 1])                        # sensor and background untouched
    mirror = (ids == 1) & (src.max(2) < 120)                                   # away from clipping
    assert np.allclose(out[mirror], 2 * src[mirror], atol=1.0)
    assert np.allclose(out[mirror] / out[mirror].sum(1, keepdims=True), src[mirror] / src[mirror].sum(1, keepdims=True),
                       atol=0.02)                                              # the same hue
    out = D._parts(image, ids, np.random.default_rng(3), D.load_parts({"sensor_contrast": [3.0, 3.0]})).astype(float)
    luma_in, luma_out = src[ids == 7] @ [0.299, 0.587, 0.114], out[ids == 7] @ [0.299, 0.587, 0.114]
    kept = (luma_out > 3) & (luma_out < 250)
    assert kept.sum() > 100 and np.log(luma_out[kept]).std() > 2.0 * np.log(luma_in[kept]).std()
    whole = np.ones_like(ids)                                                  # the mirror fills the crop
    shadow = D.load_parts({"mirror_shadow_p": 1.0, "mirror_shadow_depth": [0.8, 0.8], "shadow_share": [0.5, 0.5]})
    out = D._parts(image, whole, np.random.default_rng(4), shadow).astype(float)
    ratio = (out.sum(2) + 1) / (src.sum(2) + 1)
    assert (ratio <= 1.0 + 1e-6).all() and 0.3 < (ratio < 0.5).mean() < 0.7


def test_part_draws_do_not_depend_on_the_crop_and_bad_configurations_are_refused():
    image, ids = _parts_scene()
    config = D.load_parts({"mirror_shadow_p": 1.0, "sensor_brightness": [0.5, 2.0]})
    first, second = np.random.default_rng(9), np.random.default_rng(9)
    D._parts(image, ids, first, config)
    D._parts(255 - image, np.zeros_like(ids), second, config)
    assert first.random() == second.random()
    for bad, match in (({"mirror_brightness": [0.0, 2.0]}, "0 < low"), ({"sensor_shadow_p": 1.5}, r"\[0, 1\]"),
                       ({"bus_shadow_depth": [0.5, 1.5]}, "<= 1.0"), ({"glass_brightness": [1, 2]}, "unknown")):
        with pytest.raises(ValueError, match=match):
            D.load_parts(bad)


def test_part_and_camera_extras_change_images_only_and_repeat(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    parts = {"sunshield_brightness": [1.5, 3.0], "sensor_shadow_p": 1.0, "mirror_contrast": [1.0, 3.0]}
    sensor = {**SENSOR_IDENTITY, "haze": [0.02, 0.05], "impulse_density": [0.001, 0.002]}
    targeted, again = (D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=sensor, parts=parts)
                       for _ in range(2))
    neutral = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=SENSOR_IDENTITY, parts={})
    changed = 0
    for key in KEYS:
        item = targeted[key]
        assert _same(item, again[key]) and torch.equal(item["targets"], plain[key]["targets"])
        assert torch.equal(neutral[key]["images"], plain[key]["images"])      # neutral parts, identity camera
        changed += not torch.equal(item["images"], plain[key]["images"])
    assert changed == len(KEYS)
    assert targeted.parts == D.load_parts(parts) and "haze" in targeted.sensor and plain.parts is None
    with pytest.raises(ValueError, match="aug 'sensor'"):
        D.ViewDataset(dataset, crop=32, parts=parts)


def test_ramp_scales_every_randomization_and_reaches_full_strength():
    ramp = D.load_ramp({"epochs": 10, "start": 0.2})
    assert [D.ramp_strength(e, ramp) for e in (0, 5, 10, 40)] == pytest.approx([0.2, 0.6, 1.0, 1.0])
    assert D.ramp_strength(3, None) == 1.0
    sensor = D.load_sensor({**D.STRONG_SENSOR, "haze": [0.0, 0.1], "jpeg_p": 0.5, "black_level": [0.0, 0.06]})
    parts = D.load_parts({"mirror_brightness": [0.1, 5.0], "sensor_shadow_p": 0.8})
    assert D.scaled_sensor(sensor, 1.0) is sensor and D.scaled_parts(parts, 1.0) is parts
    half, none = D.scaled_sensor(sensor, 0.5), D.scaled_sensor(sensor, 0.0)
    assert half["gain"] == pytest.approx([0.25 ** 0.5, 4.0 ** 0.5]) and none["gain"] == pytest.approx([1.0, 1.0])
    assert half["shot_noise"] == pytest.approx([0.0, 0.05]) and half["jpeg_p"] == pytest.approx(0.25)
    assert half["haze"] == pytest.approx([0.0, 0.05]) and half["black_level"] == pytest.approx([0.0, 0.03])
    assert half["blur_sigma_px"] == sensor["blur_sigma_px"] and half["jpeg_quality"] == sensor["jpeg_quality"]
    image = np.random.default_rng(1).integers(0, 256, (24, 24, 3), dtype=np.uint8)
    assert np.array_equal(D._sensor(image, np.random.default_rng(2), D.scaled_sensor(D.load_sensor(), 0.0)), image)
    scaled = D.scaled_parts(parts, 0.5)
    assert scaled["mirror_brightness"] == pytest.approx([0.1 ** 0.5, 5.0 ** 0.5])
    assert scaled["sensor_shadow_p"] == pytest.approx(0.4)
    assert scaled["sensor_shadow_depth"] == parts["sensor_shadow_depth"]
    for bad, match in (({"epochs": 0}, ">= 1"), ({"epochs": 5, "start": 1.5}, r"\[0, 1\]"), ({"length": 3}, "unknown")):
        with pytest.raises(ValueError, match=match):
            D.load_ramp(bad)


def test_a_ramped_item_reaches_the_unramped_item_and_starts_milder(dataset):
    sensor = {**SENSOR_IDENTITY, "gain": [0.25, 4.0], "shot_noise": [0.05, 0.1]}
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    full = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=sensor)
    ramped = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=sensor, ramp={"epochs": 4, "start": 0.0})
    for index in (0, 5, 12):
        assert _same(ramped[(index, 4)], full[(index, 4)]) and _same(ramped[(index, 7)], full[(index, 7)])
        assert torch.equal(ramped[(index, 0)]["images"], plain[(index, 0)]["images"])     # strength 0: unchanged
        assert torch.equal(ramped[(index, 2)]["targets"], plain[(index, 2)]["targets"])
    with pytest.raises(ValueError, match="aug 'sensor'"):
        D.ViewDataset(dataset, crop=32, ramp={"epochs": 4})


def test_paste_parts_moves_pixels_labels_ids_and_agreement_under_the_mask_only():
    rng = np.random.default_rng(3)
    image, donor_image = (rng.integers(0, 256, (8, 8, 3), dtype=np.uint8) for _ in range(2))
    target, donor_target = np.zeros((8, 8), np.uint8), np.full((8, 8), 6, np.uint8)
    ids, donor_ids = np.zeros((8, 8), np.uint8), np.full((8, 8), 6, np.uint8)
    same, donor_same = np.ones((8, 8), bool), np.zeros((8, 8), bool)
    mask = np.zeros((8, 8), bool)
    mask[2:5, 3:7] = True
    before = image.copy()
    out = D._paste_parts(image, target, ids, same, donor_image, donor_target, donor_ids, donor_same, mask)
    assert out is ids and np.array_equal(image[mask], donor_image[mask])
    assert np.array_equal(image[~mask], before[~mask])
    assert (target[mask] == 6).all() and (target[~mask] == 0).all()
    assert (ids[mask] == 6).all() and (ids[~mask] == 0).all() and not same[mask].any() and same[~mask].all()


def test_copy_paste_needs_raster_only_training_and_changes_only_what_it_pastes(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50, train_renderers=["raster"])
    off = D.ViewDataset(dataset, crop=32, seed=50, train_renderers=["raster"], copy_paste={"p": 0.0})
    pasting, again = (D.ViewDataset(dataset, crop=32, seed=50, train_renderers=["raster"],
                                    copy_paste={"p": 1.0, "max_parts": 3}) for _ in range(2))
    changed = 0
    for key in KEYS:
        base, item = plain[key], pasting[key]
        assert _same(off[key], base) and _same(item, again[key])               # p 0 changes nothing; p 1 repeats
        moved = item["targets"][0] != base["targets"][0]
        labels = item["targets"][0][moved]
        assert ((labels == 255) | ((labels >= 1) & (labels <= 8))).all()     # pasted labels are parts (or ignored)
        changed += bool(moved.any())
    assert changed >= 2                                  # a donor crop without a big enough part pastes nothing
    with pytest.raises(ValueError, match="Raster-only"):
        D.ViewDataset(dataset, crop=32, copy_paste={"p": 0.5})
    for bad, match in (({"p": 2.0}, r"\[0, 1\]"), ({"max_parts": 0}, "1..8"), ({"count": 1}, "unknown")):
        with pytest.raises(ValueError, match=match):
            D.load_copy_paste(bad)


# ========================================================================================================
# FLIPS AND TURNS
# ========================================================================================================
def _turned(tensor, turns, mirrored):
    """An item part (images [R,3,H,W], targets [R,H,W] or same_label [H,W]) turned and mirrored by torch's own
    rot90 and flip over its last two axes, the expectation for a view drawn with that orientation."""
    tensor = torch.rot90(tensor, turns, dims=(-2, -1))
    return torch.flip(tensor, dims=(-1,)) if mirrored else tensor


def test_flips_and_turns_move_the_whole_view_draw_every_orientation_and_repeat(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    off = D.ViewDataset(dataset, crop=32, seed=50, geometry={"p": 0.0})
    turned, again = (D.ViewDataset(dataset, crop=32, seed=50, geometry={"p": 1.0}) for _ in range(2))
    for index in range(len(plain)):
        for epoch in range(4):
            key = (index, epoch)
            base, item, orientation = plain[key], turned[key], turned.orientation(index, epoch)
            assert _same(off[key], base) and _same(item, again[key])         # p 0 changes nothing; p 1 repeats
            for part in ("images", "targets", "same_label"):
                assert torch.equal(item[part], _turned(base[part], *orientation)), (key, part)
    draws = [turned.orientation(index, epoch) for index in range(len(turned)) for epoch in range(40)]
    counts = {orientation: draws.count(orientation) for orientation in set(draws)}
    assert len(counts) == 8 and min(counts.values()) > 40 and max(counts.values()) < 90    # 65 each expected
    half = D.ViewDataset(dataset, crop=32, seed=50, geometry={"p": 0.5})
    kept = [half.orientation(index, epoch) for index in range(len(half)) for epoch in range(40)].count((0, False))
    assert 0.48 < kept / len(draws) < 0.65             # the half that does not fire, plus 1/16 drawing the identity
    assert plain.orientation(3, 1) == (0, False) and plain.geometry is None


def test_flips_and_turns_come_before_the_part_and_camera_randomization(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    parts = {"sunshield_brightness": [2.0, 2.0], "mirror_brightness": [0.5, 0.5]}
    nominal = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=SENSOR_IDENTITY, parts=parts)
    turned = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=SENSOR_IDENTITY, parts=parts,
                           geometry={"p": 1.0})
    banding_only = {**SENSOR_IDENTITY, "row_noise": [0.02, 0.02]}
    banded = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=banding_only, geometry={"p": 1.0})
    telling, checked, banding = 0, 0, 0
    for index in range(len(plain)):
        for epoch in range(4):
            key, orientation = (index, epoch), turned.orientation(index, epoch)
            # Fixed part factors and an identity camera: the turned item is the nominal one turned only if the part
            # changes followed the turned masks.
            assert torch.equal(turned[key]["images"], _turned(nominal[key]["images"], *orientation)), key
            assert torch.equal(turned[key]["targets"], _turned(plain[key]["targets"], *orientation))
            telling += orientation != (0, False) and not torch.equal(nominal[key]["images"], plain[key]["images"])
            if orientation[0] % 2 == 0:
                continue                                 # only an odd number of quarter turns swaps rows and columns
            # Readout banding stays along the camera's rows: one offset per row of the turned crop, wherever the
            # pixel is far enough from 0 and 255 that the offset does not clip.
            base = _turned(plain[key]["images"], *orientation).long()
            residual = banded[key]["images"].long() - base
            clear = ((base >= 20) & (base <= 235)).all(1)                       # [R,H,W]
            for image, mask in zip(residual, clear):
                rows = [image[:, y][:, mask[y]] for y in range(mask.shape[0]) if mask[y].sum() >= 4]
                assert all(int(row.max() - row.min()) <= 1 for row in rows), key
                checked += len(rows)
                offsets = torch.tensor([float(row.float().mean()) for row in rows])
                banding += len(rows) >= 2 and float(offsets.std()) > 1
    assert telling >= 30 and checked >= 200 and banding >= 10


def test_flips_and_turns_carry_pasted_parts_variants_and_recoloured_parts_with_the_view(dataset, variants):
    common = {"crop": 32, "seed": 50, "train_renderers": ["raster"], "raster_variants": variants,
              "copy_paste": {"p": 1.0, "max_parts": 3}}
    pasted, turned = D.ViewDataset(dataset, **common), D.ViewDataset(dataset, **common, geometry={"p": 1.0})
    appearance = {"texture_p": 1.0, "texture_alpha": [1.0, 1.0], "pattern_p": 0.0, "background_p": 0.0,
                  "flare_p": 0.0}                  # every recolouring pixel by pixel from the masks, no positions
    strong = {"crop": 32, "seed": 50, "aug": "strong", "sensor": SENSOR_IDENTITY, "appearance": appearance}
    recoloured, turned_strong = D.ViewDataset(dataset, **strong), D.ViewDataset(dataset, **strong, geometry={"p": 1.0})
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    for index in range(len(pasted)):
        for epoch in range(3):
            key = (index, epoch)
            orientation = turned.orientation(index, epoch)
            for part in ("images", "targets", "same_label"):
                assert torch.equal(turned[key][part], _turned(pasted[key][part], *orientation)), (key, part)
                assert torch.equal(turned_strong[key][part], _turned(recoloured[key][part], *orientation)), key
            assert not torch.equal(recoloured[key]["images"], plain[key]["images"])


def test_flips_and_turns_are_refused_with_geo_photo_and_bad_settings(dataset):
    with pytest.raises(ValueError, match="geo_photo"):
        D.ViewDataset(dataset, crop=32, aug="geo_photo", geometry={"p": 1.0})
    for bad, match in (({"p": 1.5}, r"\[0, 1\]"), ({"p": float("nan")}, r"\[0, 1\]"), ({"p": -0.1}, r"\[0, 1\]"),
                       ({"turns": 2}, "unknown")):
        with pytest.raises(ValueError, match=match):
            D.load_geometry(bad)
    assert D.load_geometry({}) == D.GEOMETRY_DEFAULTS == {"p": 0.0} and D.load_geometry({"p": 1}) == {"p": 1.0}


# ========================================================================================================
# MOVES, BACKGROUND AND REFLECTIONS
# ========================================================================================================
def _channels_last(images):
    return images.permute(0, 2, 3, 1).numpy()


def test_moves_are_exact_for_whole_pixel_shifts_quarter_turns_and_the_identity():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 10, (2, 16, 16)).astype(np.uint8)
    images = rng.integers(0, 256, (1, 16, 16, 3)).astype(np.uint8)
    # Down 3 and left 5 pixels: what comes in from outside is 0 (black space, background).
    expected = np.zeros_like(labels)
    expected[:, 3:, :11] = labels[:, :13, 5:]
    assert np.array_equal(D._move(labels, (3.0, -5.0, 1.0, 0.0)), expected)
    shifted = D._move(images, (3.0, -5.0, 1.0, 0.0), bilinear=True)
    assert np.array_equal(shifted[:, 3:, :11], images[:, :13, 5:]) and not shifted[:, :3].any()
    # A turn by +90 degrees is numpy's clockwise quarter turn; 180 and -90 likewise, for images and labels alike.
    for angle, turns in ((90.0, -1), (180.0, 2), (-90.0, 1)):
        assert np.array_equal(D._move(labels, (0.0, 0.0, 1.0, angle)), np.rot90(labels, turns, axes=(1, 2)))
        assert np.array_equal(D._move(images, (0.0, 0.0, 1.0, angle), bilinear=True),
                              np.rot90(images, turns, axes=(1, 2)))
    assert np.array_equal(D._move(images, (0.0, 0.0, 1.0, 0.0), bilinear=True), images)
    # Half size: the view shrinks about the centre and its rim fills with background.
    halved = D._move(labels, (0.0, 0.0, 0.5, 0.0))
    assert not halved[:, :4].any() and not halved[:, -4:].any() and not halved[:, :, :4].any()
    assert halved[:, 4:12, 4:12].any() and set(np.unique(halved)) <= set(np.unique(labels)) | {0}


def test_moves_carry_every_label_with_the_view_draw_their_share_and_repeat(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    off = D.ViewDataset(dataset, crop=32, seed=50, affine={"p": 0.0})
    moved, again = (D.ViewDataset(dataset, crop=32, seed=50, affine={"p": 1.0}) for _ in range(2))
    still = D.ViewDataset(dataset, crop=32, seed=50,
                          affine={"p": 1.0, "shift": 0.0, "scale": [1.0, 1.0], "rotate_deg": 0.0})
    for index in range(len(plain)):
        for epoch in range(3):
            key = (index, epoch)
            base, item, move = plain[key], moved[key], moved.move(index, epoch, 32)
            assert _same(off[key], base) and _same(item, again[key]) and _same(still[key], base)
            images = D._move(_channels_last(base["images"]), move, bilinear=True)
            assert np.array_equal(_channels_last(item["images"]), images), key
            assert np.array_equal(item["targets"].numpy(), D._move(base["targets"].numpy(), move)), key
            same = 1 - D._move((1 - base["same_label"].numpy())[None], move)[0]
            assert np.array_equal(item["same_label"].numpy(), same), key
            values = set(base["targets"].unique().tolist()) | {0}
            assert set(item["targets"].unique().tolist()) <= values      # labels move, none is invented
    half = D.ViewDataset(dataset, crop=32, seed=50, affine={"p": 0.5})
    fired = [half.move(index, epoch, 32) is not None for index in range(len(half)) for epoch in range(40)]
    assert 0.4 < sum(fired) / len(fired) < 0.6
    angles = [moved.move(index, epoch, 32)[3] for index in range(len(moved)) for epoch in range(40)]
    assert min(angles) < -150 and max(angles) > 150 and plain.move(3, 1, 32) is None


def test_moves_follow_flips_and_turns_and_come_before_the_camera(dataset):
    turned = D.ViewDataset(dataset, crop=32, seed=50, geometry={"p": 1.0})
    both = D.ViewDataset(dataset, crop=32, seed=50, geometry={"p": 1.0}, affine={"p": 1.0})
    banded = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor={**SENSOR_IDENTITY, "row_noise": [0.02, 0.02]},
                           geometry={"p": 1.0}, affine={"p": 1.0})
    flat = D.ViewDataset(dataset, crop=32, seed=50, aug="sensor", sensor=SENSOR_IDENTITY, geometry={"p": 1.0},
                         affine={"p": 1.0})
    checked = 0
    for index in range(len(turned)):
        for epoch in range(3):
            key, move = (index, epoch), both.move(index, epoch, 32)
            images = D._move(_channels_last(turned[key]["images"]), move, bilinear=True)
            assert np.array_equal(_channels_last(both[key]["images"]), images), key
            assert torch.equal(flat[key]["images"], both[key]["images"])             # identity camera: unchanged
            # Banding is drawn after the move: one offset per row of the moved view, where nothing clips.
            residual = banded[key]["images"].long() - both[key]["images"].long()
            clear = ((both[key]["images"] >= 20) & (both[key]["images"] <= 235)).all(1)
            for image, mask in zip(residual, clear):
                rows = [image[:, y][:, mask[y]] for y in range(mask.shape[0]) if mask[y].sum() >= 4]
                assert all(int(row.max() - row.min()) <= 1 for row in rows), key
                checked += len(rows)
    assert checked >= 100


def test_background_adds_stars_and_specks_only_to_background_pixels(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    config = {"p": 1.0, "stars_per_mpix": [2.0e4, 2.0e4], "hot_per_mpix": [2.0e3, 2.0e3], "speckle": [0.02, 0.02]}
    starry, again = (D.ViewDataset(dataset, crop=32, seed=50, background=config) for _ in range(2))
    off = D.ViewDataset(dataset, crop=32, seed=50, background={**config, "p": 0.0})
    lit = 0
    for index in range(len(plain)):
        for epoch in range(3):
            key = (index, epoch)
            base, item = plain[key], starry[key]
            assert _same(off[key], base) and _same(item, again[key])
            assert torch.equal(item["targets"], base["targets"]) and torch.equal(item["same_label"], base["same_label"])
            assert (item["images"] >= base["images"]).all()                         # light is only added
            changed = (item["images"] != base["images"]).any(1)                     # [R,H,W]
            raster = base["targets"][base["renderers"].index("raster")]              # 0 background, 255 ignore
            assert not (changed & ((raster != 0) & (raster != 255))[None]).any(), key
            lit += int(changed.sum())
    assert lit > 1000
    rare = D.ViewDataset(dataset, crop=32, seed=50, background={"p": 0.5})
    fired = sum(not _same(rare[(index, epoch)], plain[(index, epoch)])
                for index in range(len(plain)) for epoch in range(10))
    assert 0.3 < fired / (10 * len(plain)) < 0.7


def test_reflections_change_only_the_named_parts_brighter_or_darker(dataset):
    plain = D.ViewDataset(dataset, crop=32, seed=50)
    common = {"p": 1.0, "strength": [0.6, 0.6], "bands_p": 1.0}
    bright, again = (D.ViewDataset(dataset, crop=32, seed=50, reflection={**common, "dark_p": 0.0}) for _ in range(2))
    dark = D.ViewDataset(dataset, crop=32, seed=50, reflection={**common, "dark_p": 1.0})
    bus = D.ViewDataset(dataset, crop=32, seed=50, reflection={**common, "dark_p": 0.0, "parts": ["bus"]})
    off = D.ViewDataset(dataset, crop=32, seed=50, reflection={**common, "p": 0.0})
    touched = {"bright": 0, "dark": 0, "bus": 0}
    for index in range(len(plain)):
        for epoch in range(3):
            key = (index, epoch)
            base = plain[key]
            assert _same(off[key], base) and _same(bright[key], again[key])
            raster = base["targets"][base["renderers"].index("raster")][None]
            for name, data, allowed in (("bright", bright, (1, 3)), ("dark", dark, (1, 3)), ("bus", bus, (4,))):
                item = data[key]
                assert torch.equal(item["targets"], base["targets"])
                changed = (item["images"] != base["images"]).any(1)
                inside = torch.zeros_like(raster, dtype=torch.bool)
                for component in (*allowed, 255):
                    inside |= raster == component
                assert not (changed & ~inside).any(), (name, key)
                touched[name] += int(changed.sum())
            assert (bright[key]["images"] >= base["images"]).all() and (dark[key]["images"] <= base["images"]).all()
    assert min(touched.values()) > 200


def test_moves_background_and_reflections_with_every_other_option(dataset, variants):
    extras = {"affine": {"p": 1.0}, "background": {"p": 1.0}, "reflection": {"p": 1.0}}
    parts = {"sunshield_brightness": [0.5, 2.0], "mirror_shadow_p": 1.0}
    sets = [{"aug": "sensor", "sensor": {**SENSOR_IDENTITY, "haze": [0.0, 0.05], "jpeg_p": 0.5}, "parts": parts,
             "ramp": {"epochs": 3, "start": 0.25}},
            {"aug": "strong"}, {"aug": "geo_photo"},
            {"train_renderers": ["raster"], "raster_variants": variants, "copy_paste": {"p": 1.0, "max_parts": 2},
             "geometry": {"p": 1.0}, "aug": "sensor", "sensor": SENSOR_IDENTITY, "parts": parts}]
    for options in sets:
        for chosen in ([name] for name in extras) if options.get("aug") != "sensor" else [list(extras)]:
            kwargs = {**options, **{name: extras[name] for name in chosen}}
            data, again = (D.ViewDataset(dataset, crop=32, seed=50, **kwargs) for _ in range(2))
            for key in KEYS[:3]:
                item = data[key]
                assert _same(item, again[key]) and item["images"].shape[-2:] == (32, 32), (options, chosen)
                assert item["targets"].dtype == torch.uint8 and item["same_label"].dtype == torch.uint8


def test_moves_background_and_reflections_refuse_bad_settings():
    cases = ((D.load_affine, {"p": 1.5}, r"\[0, 1\]"), (D.load_affine, {"shift": -0.1}, "shift"),
             (D.load_affine, {"scale": [0.0, 1.0]}, "scale"), (D.load_affine, {"scale": [1.5, 1.0]}, "scale"),
             (D.load_affine, {"rotate_deg": 200}, "rotate_deg"), (D.load_affine, {"zoom": 1.0}, "unknown"),
             (D.load_background, {"p": -0.1}, r"\[0, 1\]"), (D.load_background, {"star_peak": [0.1, 2.0]}, "star_peak"),
             (D.load_background, {"stars_per_mpix": [0.0, 10.0]}, "stars_per_mpix"),
             (D.load_background, {"speckle": [-0.1, 0.0]}, "speckle"), (D.load_background, {"star_tint": 2}, "tint"),
             (D.load_background, {"glow": 1.0}, "unknown"),
             (D.load_reflection, {"parts": ["hull"]}, "parts"), (D.load_reflection, {"parts": []}, "parts"),
             (D.load_reflection, {"parts": ["bus", "bus"]}, "parts"), (D.load_reflection, {"blobs": [0, 2]}, "blobs"),
             (D.load_reflection, {"blobs": [2.5, 3]}, "blobs"), (D.load_reflection, {"strength": [0.5, 1.5]}, "strength"),
             (D.load_reflection, {"dark_p": 1.5}, r"\[0, 1\]"), (D.load_reflection, {"shine": 1.0}, "unknown"))
    for loader, bad, match in cases:
        with pytest.raises(ValueError, match=match):
            loader(bad)
    assert D.load_affine({}) == D.AFFINE_DEFAULTS and D.load_background({}) == D.BACKGROUND_DEFAULTS
    assert D.load_reflection({}) == D.REFLECTION_DEFAULTS and D.load_reflection({"parts": ("bus",)})["parts"] == ["bus"]
    assert all(defaults["p"] == 0.0 for defaults in (D.AFFINE_DEFAULTS, D.BACKGROUND_DEFAULTS, D.REFLECTION_DEFAULTS))


def test_clean_views_keep_the_nominal_rendering_and_leave_every_other_view_unchanged(dataset):
    """A clean view is the crop without photometric randomization (moves and copy-paste still apply); clean views
    draw from their own stream, so every randomized view is the one drawn without the option, and p 0 changes nothing."""
    parts = {"sunshield_brightness": [1.5, 3.0], "mirror_shadow_p": 1.0}
    sensor = {**SENSOR_IDENTITY, "gain": [0.5, 2.0], "read_noise": [0.01, 0.02]}
    randomization = {"train_renderers": ["raster"], "aug": "sensor", "sensor": sensor, "parts": parts,
                     "background": {"p": 1.0}, "reflection": {"p": 1.0}, "geometry": {"p": 1.0},
                     "copy_paste": {"p": 1.0, "max_parts": 2}}
    unrandomized = {"train_renderers": ["raster"], "geometry": {"p": 1.0}, "copy_paste": {"p": 1.0, "max_parts": 2}}
    plain = D.ViewDataset(dataset, crop=32, seed=50, **randomization)
    off = D.ViewDataset(dataset, crop=32, seed=50, **randomization, clean={"p": 0.0})
    nominal = D.ViewDataset(dataset, crop=32, seed=50, **unrandomized)
    every = D.ViewDataset(dataset, crop=32, seed=50, **randomization, clean={"p": 1.0})
    half, again = (D.ViewDataset(dataset, crop=32, seed=50, **randomization, clean={"p": 0.5}) for _ in range(2))
    keys = [(index, epoch) for index in range(len(plain)) for epoch in range(3)]
    flags = []
    for key in keys:
        assert _same(off[key], plain[key]) and off[key]["clean"] is False and plain[key]["clean"] is False
        assert _same(every[key], nominal[key]) and every[key]["clean"] is True
        item = half[key]
        assert _same(item, again[key]) and item["clean"] == again[key]["clean"]
        assert _same(item, nominal[key] if item["clean"] else plain[key])
        assert torch.equal(item["targets"], plain[key]["targets"])          # labels never change
        flags.append(item["clean"])
    assert 0 < sum(flags) < len(flags)                                     # p 0.5 draws both kinds
    assert sum(not _same(plain[key], nominal[key]) for key in keys) == len(keys)   # the randomization acts
    with pytest.raises(ValueError, match="raster"):
        D.ViewDataset(dataset, crop=32, aug="sensor", clean={"p": 0.5})
    with pytest.raises(ValueError, match="geo_photo"):
        D.ViewDataset(dataset, crop=32, train_renderers=["raster"], aug="geo_photo", clean={"p": 0.5})
    for bad, match in (({"p": 1.5}, r"\[0, 1\]"), ({"share": 0.5}, "unknown")):
        with pytest.raises(ValueError, match=match):
            D.load_clean(bad)


# ========================================================================================================
# APPEARANCE MIXING: FOURIER AMPLITUDE MIXING AND RANDOM CONVOLUTION (RASTER-ONLY TRAINING)
# ========================================================================================================
def _textured(seed, shape):
    """uint8 images of grey levels 100 to 156: textured, and far enough from 0 and 255 that no mix here clips."""
    return np.random.default_rng(seed).integers(100, 157, size=shape).astype(np.uint8)


def _spectrum(images):
    return np.fft.fft2(images.astype(np.float64), axes=(-3, -2))


def _phase_agreement(a, b):
    """The amplitude-weighted mean cosine of the phase difference of spectra a and b over every frequency but the
    mean's: 1 for the same phases, near 0 for unrelated ones."""
    weights = np.abs(a) * np.abs(b)
    weights[..., 0, 0, :] = 0.0
    return float((weights * np.cos(np.angle(a) - np.angle(b))).sum() / weights.sum())


def test_amplitude_mixing_keeps_each_images_phase_and_moves_its_amplitude_to_the_donors():
    images, donor = _textured(1, (2, 24, 20, 3)), _textured(2, (24, 20, 3))
    assert np.array_equal(D._amp_mix(images, donor, 0.0), images)               # lambda 0: the image itself
    assert np.array_equal(D._amp_mix(images[:1], images[0], 1.0), images[:1])   # its own amplitude: the image itself
    own, target = _spectrum(images), np.abs(_spectrum(donor))[None]
    assert abs(_phase_agreement(_spectrum(np.stack([donor, donor])), own)) < 0.2   # the measure tells phases apart
    distances = []
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        mixed = D._amp_mix(images, donor, lam)
        assert mixed.dtype == np.uint8 and mixed.shape == images.shape
        spectrum = _spectrum(mixed)
        assert _phase_agreement(spectrum, own) > 0.999, lam               # each image's own phase, but for rounding
        distances.append(float(np.linalg.norm(np.abs(spectrum) - target) / np.linalg.norm(target)))
    assert all(a > b for a, b in zip(distances, distances[1:]))                 # closer to the donor as lambda grows
    assert distances[-1] < 0.01 < distances[0]
    full = D._amp_mix(images, donor, 1.0).astype(float)
    assert np.allclose(full.mean((1, 2)), donor.astype(float).mean((0, 1))[None], atol=0.5)   # the donor's colour


def test_random_convolution_keeps_each_channels_mean_and_spread_and_blends_at_alpha():
    images = _textured(3, (2, 24, 20, 3))
    full, half = ({**D.RANDCONV_DEFAULTS, "p": 1.0, "alpha": [a, a]} for a in (0.0, 0.5))
    assert np.array_equal(D._randconv(images, np.random.default_rng(0), {**full, "alpha": [1.0, 1.0]}), images)
    for seed in range(5):
        out = D._randconv(images, np.random.default_rng(seed), full)
        assert out.dtype == np.uint8 and out.shape == images.shape and not np.array_equal(out, images)
        assert np.array_equal(out, D._randconv(images, np.random.default_rng(seed), full))       # the draw repeats
        for a, b in zip(out.astype(float), images.astype(float)):                                # each image
            assert np.allclose(a.mean((0, 1)), b.mean((0, 1)), atol=0.5)
            assert np.allclose(a.std((0, 1)), b.std((0, 1)), rtol=0.02)
        # alpha is the original's share: the same kernel blended at 0.5 is the mean of the image and its full mix.
        blend = D._randconv(images, np.random.default_rng(seed), half).astype(float)
        assert np.abs(blend - (images.astype(float) + out.astype(float)) / 2).max() <= 1.0
    # A 1 x 1 kernel mixes the colours of each pixel and moves nothing: each image's output is an affine function of
    # its own pixel's three channels.
    out = D._randconv(images, np.random.default_rng(7), {**full, "kernels": [1]}).astype(float)
    for a, b in zip(out, images.astype(float)):
        x = np.concatenate([b.reshape(-1, 3), np.ones((b.shape[0] * b.shape[1], 1))], 1)
        fit = np.linalg.lstsq(x, a.reshape(-1, 3), rcond=None)[0]
        assert np.abs(a.reshape(-1, 3) - x @ fit).max() <= 1.0


APPEARANCE_MIXES = {"amp_mix": {"p": 1.0, "lambda": [0.5, 1.0]}, "randconv": {"p": 1.0, "alpha": [0.0, 0.5]}}


def test_amplitude_mixing_and_random_convolution_change_only_the_images_of_randomized_views(dataset):
    """Each draws from its own stream: with p 0 every item is the item without it, with p 1 every view has new images
    and the same labels, the draw repeats, and p 0.5 draws both."""
    raster = {"train_renderers": ["raster"]}
    plain = D.ViewDataset(dataset, crop=32, seed=50, **raster)
    keys = [(index, epoch) for index in range(len(plain)) for epoch in range(3)]
    for chosen in (["amp_mix"], ["randconv"], ["amp_mix", "randconv"]):
        on = {name: APPEARANCE_MIXES[name] for name in chosen}
        data, again = (D.ViewDataset(dataset, crop=32, seed=50, **raster, **on) for _ in range(2))
        off = D.ViewDataset(dataset, crop=32, seed=50, **raster, **{name: {**on[name], "p": 0.0} for name in on})
        for key in keys:
            base, item = plain[key], data[key]
            assert _same(off[key], base) and _same(item, again[key]), (chosen, key)
            assert torch.equal(item["targets"], base["targets"]) and torch.equal(item["same_label"], base["same_label"])
            assert not torch.equal(item["images"], base["images"]), (chosen, key)
    for name, config in APPEARANCE_MIXES.items():
        rare = D.ViewDataset(dataset, crop=32, seed=50, **raster, **{name: {**config, "p": 0.5}})
        fired = sum(not _same(rare[(index, epoch)], plain[(index, epoch)])
                    for index in range(len(plain)) for epoch in range(10))
        assert 0.3 < fired / (10 * len(plain)) < 0.7, name


def test_amplitude_mixing_and_random_convolution_leave_clean_views_and_need_raster_only_training(dataset):
    raster = {"train_renderers": ["raster"]}
    plain = D.ViewDataset(dataset, crop=32, seed=50, **raster)
    mixed = D.ViewDataset(dataset, crop=32, seed=50, **raster, **APPEARANCE_MIXES)
    every = D.ViewDataset(dataset, crop=32, seed=50, **raster, **APPEARANCE_MIXES, clean={"p": 1.0})
    half = D.ViewDataset(dataset, crop=32, seed=50, **raster, **APPEARANCE_MIXES, clean={"p": 0.5})
    flags = []
    for key in [(index, epoch) for index in range(len(plain)) for epoch in range(3)]:
        assert _same(every[key], plain[key]) and every[key]["clean"] is True
        item = half[key]
        assert _same(item, plain[key] if item["clean"] else mixed[key])
        flags.append(item["clean"])
    assert 0 < sum(flags) < len(flags)
    for name, config in APPEARANCE_MIXES.items():
        for renderers in (None, ["raster", "pt"], ["rt"]):
            with pytest.raises(ValueError, match="raster"):
                D.ViewDataset(dataset, crop=32, train_renderers=renderers, **{name: config})


def test_amplitude_mixing_and_random_convolution_with_every_other_option(dataset, variants):
    """Alone and together, with each other option: the same labels, agreement and clean flags as without them, new
    images on every view that is not clean, the clean views' images unchanged, and the draws repeat."""
    parts = {"sunshield_brightness": [0.5, 2.0], "mirror_shadow_p": 1.0}
    others = [{"aug": "sensor", "sensor": {**SENSOR_IDENTITY, "haze": [0.0, 0.05], "jpeg_p": 0.5}, "parts": parts,
               "ramp": {"epochs": 3, "start": 0.25}},
              {"aug": "strong"}, {"aug": "geo_photo"},
              {"raster_variants": variants, "copy_paste": {"p": 1.0, "max_parts": 2}, "geometry": {"p": 1.0},
               "affine": {"p": 1.0}, "background": {"p": 1.0}, "reflection": {"p": 1.0}, "clean": {"p": 0.5},
               "aug": "sensor", "sensor": SENSOR_IDENTITY, "parts": parts}]
    for options in others:
        kwargs = {"train_renderers": ["raster"], **options}
        without = D.ViewDataset(dataset, crop=32, seed=50, **kwargs)
        for chosen in (["amp_mix"], ["randconv"], ["amp_mix", "randconv"]):
            data, again = (D.ViewDataset(dataset, crop=32, seed=50, **kwargs,
                                         **{name: APPEARANCE_MIXES[name] for name in chosen}) for _ in range(2))
            for key in KEYS:
                item, base = data[key], without[key]
                assert _same(item, again[key]) and item["clean"] == base["clean"], (options, chosen, key)
                assert torch.equal(item["targets"], base["targets"]) and torch.equal(item["same_label"],
                                                                                     base["same_label"])
                assert torch.equal(item["images"], base["images"]) == item["clean"], (options, chosen, key)


def test_amplitude_mixing_and_random_convolution_refuse_bad_settings():
    cases = ((D.load_amp_mix, {"p": 1.5}, r"\[0, 1\]"), (D.load_amp_mix, {"lambda": [0.5, 1.5]}, "lambda"),
             (D.load_amp_mix, {"lambda": [0.8, 0.2]}, "lambda"), (D.load_amp_mix, {"lambda": [-0.1, 0.5]}, "lambda"),
             (D.load_amp_mix, {"lambda": 0.5}, "lambda"), (D.load_amp_mix, {"beta": 1.0}, "unknown"),
             (D.load_randconv, {"p": -0.1}, r"\[0, 1\]"), (D.load_randconv, {"kernels": [2]}, "kernels"),
             (D.load_randconv, {"kernels": []}, "kernels"), (D.load_randconv, {"kernels": [17]}, "kernels"),
             (D.load_randconv, {"kernels": [True]}, "kernels"), (D.load_randconv, {"kernels": 3}, "kernels"),
             (D.load_randconv, {"alpha": [0.0, 2.0]}, "alpha"), (D.load_randconv, {"size": 3}, "unknown"))
    for loader, bad, match in cases:
        with pytest.raises(ValueError, match=match):
            loader(bad)
    assert D.load_amp_mix({}) == D.AMP_MIX_DEFAULTS and D.load_randconv({}) == D.RANDCONV_DEFAULTS
    assert D.load_randconv({"kernels": (3, 5)})["kernels"] == [3, 5]
    assert D.AMP_MIX_DEFAULTS["p"] == D.RANDCONV_DEFAULTS["p"] == 0.0
