"""A built dataset re-rendered on another scene version (dataset.scene_version_dataset): the same views and labels
with new images, a new training fingerprint with its parent recorded, kept rows listed, the refusals, and a teacher
trained on the parent's split accepted by the trainer on the new dataset."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.dataset import scene_version_dataset as V
from G2_benchmark.dataset.build import build_dataset, load_split_spec, write_dataset
from G2_benchmark.dataset.images import build_cache, decode_mask, decode_rgb
from G2_benchmark.dataset.tables import read_dataset
from G2_benchmark.models.checkpoints import save_checkpoint
from G2_benchmark.models.group2_nets import UNet
from G2_benchmark.training import train
from tests.G2_benchmark.dataset_fixtures import write_g2_root, write_originals

RUN, RTX = "g3_raster_v4", "scene_versions/v4"


@pytest.fixture
def parent(tmp_path):
    root = tmp_path / "G2_model_output"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(write_g2_root(root, optionb=False)), encoding="utf-8")
    rows, meta = build_dataset(load_split_spec(spec_path), g2_root=root, dataset_id="tiny", workers=2)
    write_dataset(root / "datasets" / "tiny", rows, meta)
    return root, root / "datasets" / "tiny"


def render_version(root, dataset, *, skip=lambda row: False, relabel=lambda row: False):
    """Each row's 'v4 render': its own image with the colours inverted, and for Raster rows the same labels."""
    rows, _ = read_dataset(dataset)
    for row in rows:
        if skip(row):
            continue
        image, label = V.new_paths(row, "v4", RUN, RTX)
        (root / image).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(255 - decode_rgb(root / row["image_path"])).save(root / image)
        if label:
            mask = decode_mask(root / row["gt_path"]).copy()
            if relabel(row):
                mask[0, 0] = 2 if mask[0, 0] == 1 else 1
            Image.fromarray(mask, mode="L").save(root / label)


def test_the_version_keeps_every_view_and_label_and_swaps_every_image(parent, tmp_path):
    root, dataset = parent
    render_version(root, dataset)
    out = tmp_path / "tiny_v4"
    assert V.main([str(dataset), str(out), "--scene-version", "v4", "--raster-run", RUN, "--rtx", RTX]) == 0
    rows, meta = read_dataset(out)
    parent_rows, parent_meta = read_dataset(dataset)
    assert len(rows) == len(parent_rows)
    for row, old in zip(rows, parent_rows):
        for key in ("row_id", "split", "eval_set", "physical_view_id", "capture_run_id", "frame_id", "renderer",
                    "duplicate_of", "gt_rt_path"):
            assert row[key] == old[key]
        assert row["image_path"] == V.new_paths(old, "v4", RUN, RTX)[0] != old["image_path"]
        assert row["image_sha256"] == file_sha256(root / row["image_path"])
        assert np.array_equal(decode_rgb(root / row["image_path"]), 255 - decode_rgb(root / old["image_path"]))
        assert np.array_equal(decode_mask(root / row["gt_path"]), decode_mask(root / old["gt_path"]))
        if row["renderer"] == "raster":
            assert row["gt_path"].startswith(f"raster/{row['capture_run_id']}/{RUN}/") and row["raster_run"] == RUN
        else:
            assert row["gt_path"] == old["gt_path"]
    assert meta["dataset_id"] == "tiny_v4" and meta["train_fingerprint"] != parent_meta["train_fingerprint"]
    assert meta["derived_from"] == {"dataset": str(dataset.resolve()), "dataset_id": "tiny",
                                    "train_fingerprint": parent_meta["train_fingerprint"], "scene_version": "v4",
                                    "raster_run": RUN, "rtx": RTX, "kept": {}}
    with pytest.raises(SystemExit):                                     # never over an existing dataset
        V.main([str(dataset), str(out), "--scene-version", "v4", "--raster-run", RUN, "--rtx", RTX])


def test_unrendered_rows_are_refused_unless_kept_and_then_listed(parent):
    root, dataset = parent
    render_version(root, dataset, skip=lambda row: row["split"] == "train" and row["renderer"] in ("rt", "pt"))
    with pytest.raises(FileNotFoundError, match="missing"):
        V.derive(dataset, "v4", RUN, RTX)
    rows, meta = V.derive(dataset, "v4", RUN, root / RTX, keep=["train:rt", "train:pt"])   # an absolute --rtx too
    parent_rows, _ = read_dataset(dataset)
    for row, old in zip(rows, parent_rows):
        changed = not (row["split"] == "train" and row["renderer"] in ("rt", "pt"))
        assert (row["image_path"] != old["image_path"]) == changed
    counts = {f"train:{r}": sum(1 for row in parent_rows if row["split"] == "train" and row["renderer"] == r)
              for r in ("rt", "pt")}
    assert meta["derived_from"]["kept"] == counts and meta["derived_from"]["rtx"] == RTX


def test_a_render_with_other_labels_is_refused(parent):
    root, dataset = parent
    render_version(root, dataset, relabel=lambda row: row["renderer"] == "raster" and row["split"] == "val")
    with pytest.raises(ValueError, match="labels differ"):
        V.derive(dataset, "v4", RUN, RTX)


def test_a_teacher_trained_on_the_parent_split_teaches_on_the_new_dataset(parent, tmp_path):
    root, dataset = parent
    render_version(root, dataset)
    out = root / "datasets" / "tiny_v4"
    assert V.main([str(dataset), str(out), "--scene-version", "v4", "--raster-run", RUN, "--rtx", RTX]) == 0
    build_cache(out, root / "datasets" / "cache", workers=2)
    write_originals(root, kinds=("unet",), seeds=(3,))
    _, parent_meta = read_dataset(dataset)
    _, meta = read_dataset(out)
    torch.manual_seed(4)
    for name, fingerprint in (("parent.pt", parent_meta["train_fingerprint"]), ("foreign.pt", "another split")):
        save_checkpoint(tmp_path / name, "unet_ft", UNet(10).state_dict(), classes=meta["classes"],
                        provenance={"train_fingerprint": fingerprint, "train_seeds": [1001]})

    def args(run, teacher):
        return train.parse_args(["--model", "unet_ft", "--dataset", str(out), "--out", str(tmp_path / run),
                                 "--device", "cpu", "--crop", "32", "--workers", "4", "--eval-workers", "0",
                                 "--epochs", "1", "--val-every", "0", "--teacher", str(tmp_path / teacher)])

    assert train.train(args("taught", "parent.pt")) == 0
    config = json.loads((tmp_path / "taught" / train.CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["train_fingerprint"] == meta["train_fingerprint"]
    assert config["distill"]["teachers"][0]["path"] == str(tmp_path / "parent.pt")
    with pytest.raises(ValueError, match="another split"):
        train.train(args("refused", "foreign.pt"))
