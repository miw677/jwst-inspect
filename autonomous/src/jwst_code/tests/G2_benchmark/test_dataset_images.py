"""PNG decoding and the content-addressed RGB cache."""
import json

import numpy as np
import pytest

from G2_benchmark.dataset import images
from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.tables import read_dataset, roots
from tests.G2_benchmark.dataset_fixtures import png_bytes, write_g2_root


@pytest.fixture()
def dataset(tmp_path):
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root, optionb=False)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="d", workers=2)
    write_dataset(root / "datasets" / "d", rows, meta)
    return root / "datasets" / "d"


def test_decoders_drop_alpha_and_check_masks(tmp_path):
    rgba = np.dstack([np.full((4, 8, 3), 77, np.uint8), np.full((4, 8), 10, np.uint8)])
    (tmp_path / "a.png").write_bytes(png_bytes(rgba))
    rgb = images.decode_rgb(tmp_path / "a.png")
    assert rgb.shape == (4, 8, 3) and rgb.dtype == np.uint8 and (rgb == 77).all()
    (tmp_path / "m.png").write_bytes(png_bytes(np.array([[0, 9, 255]], np.uint8)))
    assert images.decode_mask(tmp_path / "m.png").tolist() == [[0, 9, 255]]
    (tmp_path / "bad.png").write_bytes(png_bytes(np.array([[0, 12]], np.uint8)))
    with pytest.raises(ValueError, match="outside"):
        images.decode_mask(tmp_path / "bad.png")
    with pytest.raises(ValueError, match="mode L"):
        images.decode_mask(tmp_path / "a.png")


def test_cache_equals_png_decode_and_is_reused(dataset, tmp_path):
    cache = tmp_path / "cache"
    first = images.build_cache(dataset, cache, workers=2)
    rows, meta = read_dataset(dataset)
    train = [row for row in rows if row["split"] == "train"]
    assert first["entries"] == len({row["image_sha256"] for row in train}) == first["built"] and first["reused"] == 0
    for row in train[:6]:
        cached = images.open_rgb(row, roots(meta), cache)
        assert isinstance(cached, np.memmap) or cached.base is not None
        assert np.array_equal(cached, images.decode_rgb(roots(meta)[row["image_root"]] / row["image_path"]))
    second = images.build_cache(dataset, cache, workers=2)
    assert second["reused"] == first["entries"] and second["built"] == 0
    assert not list(cache.rglob("*.tmp*"))


def test_cache_refuses_a_changed_source(dataset, tmp_path):
    rows, meta = read_dataset(dataset)
    row = next(row for row in rows if row["split"] == "train")
    path = roots(meta)[row["image_root"]] / row["image_path"]
    path.write_bytes(png_bytes(np.zeros((64, 80, 3), np.uint8)))
    with pytest.raises(ValueError, match="sha256 differs"):
        images.build_cache(dataset, tmp_path / "cache", workers=1)


def test_default_cache_root_is_under_the_g2_root(dataset):
    assert images.default_cache_root(dataset) == dataset.parents[1] / "datasets" / "cache"


def test_a_cache_entry_short_for_a_moment_is_read_again_then_decoded(dataset, tmp_path, monkeypatch):
    """An entry rewritten while it is read (the AWS lane re-copying a job's inputs onto a node where a run reads them)
    loads once the copy completes during a wait; one that stays short is decoded from its PNG after every try."""
    cache = tmp_path / "cache"
    images.build_cache(dataset, cache, workers=2)
    rows, meta = read_dataset(dataset)
    row = next(row for row in rows if row["split"] == "train")
    entry = images.cache_file(cache, row["image_sha256"])
    png = images.decode_rgb(roots(meta)[row["image_root"]] / row["image_path"])
    whole = entry.read_bytes()
    entry.write_bytes(whole[:len(whole) // 2])                     # mid-copy
    waits = []

    def copy_completes(seconds):
        waits.append(seconds)
        entry.write_bytes(whole)

    monkeypatch.setattr(images.time, "sleep", copy_completes)
    again = images.open_rgb(row, roots(meta), cache)
    assert waits == [images.CACHE_READ_WAIT_S] and isinstance(again, np.memmap) and np.array_equal(again, png)
    del again
    entry.write_bytes(whole[:len(whole) // 2])                     # a copy that never completes
    waits.clear()
    monkeypatch.setattr(images.time, "sleep", waits.append)
    decoded = images.open_rgb(row, roots(meta), cache)
    assert len(waits) == images.CACHE_READ_TRIES - 1 and not isinstance(decoded, np.memmap)
    assert np.array_equal(decoded, png)
