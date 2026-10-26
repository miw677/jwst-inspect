"""Training data: one view per item, the same native-resolution crop window for every renderer of that view.

Item key (view index, epoch). The window depends only on (seed, epoch, view): the generator is
np.random.default_rng([seed, epoch, view]), so crops are bitwise identical for any number of loader workers and
after a resume. With probability UNIFORM_P (or when no scored class reaches MIN_CLASS_PX in the view) the window is
uniform; otherwise a present class c is drawn with weight w_c ~ (A_c / sum A)^-0.5 over the training pixel totals,
a random pixel of c (from the RT GT subsampled by 8) is the centre, jittered by up to JITTER_PX and clamped. RT and PT
share the frame's GT; the Raster row has its own mask, and its loss target also ignores the RT ignore pixels. Images
travel as uint8 (cast to float /255 on the GPU by models.infer.to_tensor). Augmentation is off by default
(geo_photo: one rot90/flip for the whole view, brightness/gamma/noise per image). With a cache root every training
image must have its cache entry (a PNG decode costs about 120 ms and starves the GPU), unless allow_uncached.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from G2_benchmark.dataset.images import decode_mask, decode_worker_init, open_rgb, uncached_rows
from G2_benchmark.dataset.tables import RENDERERS, read_dataset, roots
from G2_benchmark.models.taxonomy import class_table, loss_target


CROP = 1024
UNIFORM_P = 0.25
JITTER_PX = 256
MIN_CLASS_PX = 64
SUBSAMPLE = 8
MIN_WORKERS = 4
AUGMENTATIONS = ("none", "geo_photo")


# ========================================================================================================
# ORDER AND CROP WINDOW
# ========================================================================================================
class EpochSampler(torch.utils.data.Sampler):
    """Yields (view index, epoch) in a per-epoch permutation of torch.Generator(seed * 1_000_003 + epoch)."""

    def __init__(self, n_views: int, seed: int):
        self.n_views, self.seed, self.epoch, self.start = int(n_views), int(seed), 0, 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        """Select the epoch; start skips the views already done (mid-epoch resume)."""
        self.epoch, self.start = int(epoch), int(start)

    def order(self, epoch: int) -> list[int]:
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch))
        return torch.randperm(self.n_views, generator=generator).tolist()

    def __iter__(self):
        for index in self.order(self.epoch)[self.start:]:
            yield index, self.epoch

    def __len__(self) -> int:
        return self.n_views - self.start


def centre_weights(rt_rows: list[dict], table: dict) -> np.ndarray:
    """Per-class centre weights w_c ~ (A_c / sum A)^-0.5 over the scored classes' training pixels; 0 elsewhere."""
    weights = np.zeros(len(table["names"]), dtype=np.float64)
    area = np.array([sum(row[f"gt_px_{table['id2name'][c]}"] for row in rt_rows) for c in table["scored_ids"]],
                    dtype=np.float64)
    present = area > 0
    if present.any():
        share = area[present] / area[present].sum()
        weights[np.asarray(table["scored_ids"])[present]] = share ** -0.5
        weights /= weights.sum()
    return weights


def crop_window(gt_rt: np.ndarray, counts, weights: np.ndarray, rng: np.random.Generator, crop: int,
                hw: tuple[int, int]) -> tuple[int, int]:
    """Top-left (y0, x0) of one crop: uniform, or centred on a weighted random present class (module docstring)."""
    height, width = hw
    if crop > height or crop > width:
        raise ValueError(f"Crop {crop} exceeds the frame {width}x{height}")
    present = [c for c in range(len(weights)) if weights[c] > 0 and counts[c] >= MIN_CLASS_PX]
    if rng.random() < UNIFORM_P or not present:
        return int(rng.integers(0, height - crop + 1)), int(rng.integers(0, width - crop + 1))
    chance = weights[present] / weights[present].sum()
    target = present[int(rng.choice(len(present), p=chance))]
    ys, xs = np.nonzero(gt_rt[::SUBSAMPLE, ::SUBSAMPLE] == target)
    step = SUBSAMPLE
    if not ys.size:                       # a class thinner than the subsample grid
        (ys, xs), step = np.nonzero(gt_rt == target), 1
    pick = int(rng.integers(ys.size))
    cy = int(ys[pick]) * step + int(rng.integers(-JITTER_PX, JITTER_PX + 1))
    cx = int(xs[pick]) * step + int(rng.integers(-JITTER_PX, JITTER_PX + 1))
    return (int(np.clip(cy - crop // 2, 0, height - crop)), int(np.clip(cx - crop // 2, 0, width - crop)))


# ========================================================================================================
# DATASET AND LOADER
# ========================================================================================================
class ViewDataset(torch.utils.data.Dataset):
    """Deduplicated views of one split; item (i, epoch) -> crops of every renderer of view i.

    Returns {"images": uint8 [R,3,c,c], "targets": uint8 [R,c,c] (loss_target, 255 ignore), "same_label": uint8
    [c,c] (Raster GT == RT GT; all ones without Raster), "renderers": list, "view_id": str}. late_crop (> 0) is
    used from epoch late_start on. Both crop sizes are checked against the first view's frame here, so a late crop
    that does not fit fails at start rather than hours in.
    """

    def __init__(self, dataset_dir, *, split: str = "train", cache_root=None, crop: int = CROP, seed: int = 50,
                 renderers=RENDERERS, late_crop: int = 0, late_start: int | None = None, aug: str = "none",
                 allow_uncached: bool = False):
        if aug not in AUGMENTATIONS:
            raise ValueError(f"Unknown augmentation {aug!r}; expected one of {AUGMENTATIONS}")
        rows, meta = read_dataset(dataset_dir)
        self.table, self.roots, self.cache_root = class_table(meta["classes"]), roots(meta), cache_root
        self.crop, self.seed, self.late_crop, self.late_start, self.aug = crop, seed, late_crop, late_start, aug
        by_view = defaultdict(dict)
        for row in rows:
            if row["split"] == split and row["duplicate_of"] is None and row["renderer"] in renderers:
                by_view[row["physical_view_id"]][row["renderer"]] = row
        self.views = [(view, [by[r] for r in RENDERERS if r in by]) for view, by in sorted(by_view.items())]
        if not self.views or any(view_rows[0]["renderer"] != "rt" for _, view_rows in self.views):
            raise ValueError(f"Split {split!r} needs views that each hold an RT row (the crop window reads its GT)")
        self.weights = centre_weights([view_rows[0] for _, view_rows in self.views], self.table)
        first = self.views[0][1][0]
        height, width = decode_mask(self.roots[first["image_root"]] / first["gt_path"]).shape
        if too_big := [size for size in (crop, late_crop) if size > min(height, width)]:
            raise ValueError(f"Crop {too_big[0]} does not fit the {width}x{height} frames of split {split!r}")
        if cache_root is not None:
            missing = uncached_rows([row for _, view_rows in self.views for row in view_rows], cache_root)
            if missing and not allow_uncached:
                raise ValueError(f"{len(missing)} {split} images have no entry in the RGB cache {cache_root}; fill it "
                                 "with python -m G2_benchmark.dataset.images --dataset <dataset>, or allow uncached")
            if missing:
                print(f"[g3-seg data] {len(missing)} {split} images are not cached and decode from PNG", flush=True)

    def __len__(self) -> int:
        return len(self.views)

    def crop_for(self, epoch: int) -> int:
        return self.late_crop if self.late_crop and self.late_start is not None and epoch >= self.late_start \
            else self.crop

    def __getitem__(self, key):
        index, epoch = key
        view_id, view_rows = self.views[index]
        crop = self.crop_for(epoch)
        rng = np.random.default_rng([self.seed, int(epoch), int(index)])
        rt = view_rows[0]
        gt_rt = decode_mask(self.roots[rt["image_root"]] / rt["gt_path"])
        counts = [rt[f"gt_px_{name}"] for name in self.table["names"]]
        y0, x0 = crop_window(gt_rt, counts, self.weights, rng, crop, gt_rt.shape)
        window = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        rt_crop = gt_rt[window]
        inspector = self.table["inspector_id"]
        crops, targets, raster_gt = [], [], None
        for row in view_rows:
            crops.append(np.array(open_rgb(row, self.roots, self.cache_root)[window], dtype=np.uint8))
            if row["renderer"] == "raster":
                raster_gt = decode_mask(self.roots[row["image_root"]] / row["gt_path"])[window]
                targets.append(loss_target(raster_gt, rt_crop, inspector))
            elif row["gt_path"] == rt["gt_path"]:
                targets.append(loss_target(rt_crop, None, inspector))
            else:
                targets.append(loss_target(decode_mask(self.roots[row["image_root"]] / row["gt_path"])[window],
                                           None, inspector))
        same = (raster_gt == rt_crop) if raster_gt is not None else np.ones_like(rt_crop, dtype=bool)
        images, targets, same = np.stack(crops), np.stack(targets), same.astype(np.uint8)
        if self.aug == "geo_photo":
            images, targets, same = _augment(images, targets, same, rng)
        return {"images": torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))),
                "targets": torch.from_numpy(np.ascontiguousarray(targets)),
                "same_label": torch.from_numpy(np.ascontiguousarray(same)),
                "renderers": [row["renderer"] for row in view_rows], "view_id": view_id}


def make_loader(dataset: ViewDataset, sampler: EpochSampler, workers: int = 8) -> torch.utils.data.DataLoader:
    """One view per item (batch_size None), persistent pinned workers with prefetch 2; at least MIN_WORKERS workers.

    Workers ignore SIGTERM (dataset.images.decode_worker_init); the trainer saves at the next optimizer step.
    """
    if workers < MIN_WORKERS:
        raise ValueError(f"Training loads with at least {MIN_WORKERS} workers, not {workers}")
    return torch.utils.data.DataLoader(dataset, batch_size=None, sampler=sampler, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=True,
                                       prefetch_factor=2, worker_init_fn=decode_worker_init)


# ========================================================================================================
# HELPERS
# ========================================================================================================
def _augment(images: np.ndarray, targets: np.ndarray, same: np.ndarray, rng: np.random.Generator):
    """One rot90/flip for every image and mask of the view; brightness, gamma and noise drawn per image."""
    turns, flip = int(rng.integers(4)), bool(rng.random() < 0.5)

    def geo(array, axes):
        array = np.rot90(array, turns, axes=axes)
        return np.flip(array, axis=axes[1]) if flip else array

    images, targets, same = geo(images, (1, 2)), geo(targets, (1, 2)), geo(same, (0, 1))
    out = np.empty(images.shape, dtype=np.uint8)
    for k, image in enumerate(images):
        value = (image.astype(np.float32) / 255.0) * rng.uniform(0.8, 1.2)
        value = np.clip(value, 0.0, 1.0) ** rng.uniform(0.8, 1.25)
        value = value + rng.normal(0.0, rng.uniform(0.0, 3.0) / 255.0, size=value.shape)
        out[k] = np.clip(np.rint(value * 255.0), 0, 255).astype(np.uint8)
    return out, np.ascontiguousarray(targets), np.ascontiguousarray(same)
