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
