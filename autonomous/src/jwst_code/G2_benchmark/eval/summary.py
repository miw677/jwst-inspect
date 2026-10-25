"""Pooled metrics through Group 2's metrics.py and a cluster block bootstrap; summary.csv rows.

Point values always come from metrics.Confusion/summarize on the pooled 10x10 confusion (sum TP / sum (TP+FP+FN)),
so they stay comparable with Group 2's job 22900: mIoU_8class is summarize's mean over the 8 scored families,
mIoU_core over sunshield/mirror/bus, mIoU_all_g2 is summarize's mIoU_all (every non-background class with support
or predictions, the Inspector included). Classes with a zero union are skipped in those means, as summarize does.
macro_8xR, our headline and selection metric, averages IoU over the (renderer, scored class) cells with GT support
instead: its cells depend on the frames only, so two models scored on the same frames (and the same bootstrap draw)
average over the same cells. A false prediction of an absent class still lowers the true class's IoU.

Confidence intervals resample view clusters (dataset.build leader clusters, about 2 m / 10 deg), never single
frames: neighbouring frames are highly correlated. metrics.bootstrap_ci (frame resampling with random.Random) is not
used. Draws come from np.random.default_rng(seed) over the sorted cluster list of one eval set, model and subset, so
every renderer of a view gets the same draw (joint) and two models scored on the same frames get the same draws
(paired). Duplicate views (duplicate_of set) are left out of every summary.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from G2_benchmark.dataset.tables import RENDERERS
from G2_benchmark.models import metrics as M
from G2_benchmark.models.taxonomy import CORE_NAMES


N_BOOT = 2000
ALPHA = 0.05
RELIABLE_CLUSTERS = 10
GT_STRATA = (64, 256)
SUBSETS = ("all", "seen", "unseen")
METRIC_ROWS = ("mIoU_8class", "mIoU_core", "mIoU_all_g2")
# Model fields copied from the per-frame rows onto every summary row.
HEAD_FIELDS = ("model_id", "model", "variant", "input_mode", "init_seed", "train_fingerprint",
               "dataset_train_fingerprint", "train_match", "eval_set", "split_status")
SUMMARY_FIELDS = (*HEAD_FIELDS, "renderer", "mask_scope", "subset", "metric_row", "iou", "iou_ci_lo", "iou_ci_hi",
                  "recall", "precision", "tp", "fp", "fn", "gt_px", "frames", "frames_gt_ge64", "frames_gt_ge256",
                  "n_clusters", "classes_scored", "renderers", "reliable")


# ========================================================================================================
# POINT METRICS (metrics.py)
# ========================================================================================================
def as_confusion(matrix) -> M.Confusion:
    """A metrics.Confusion holding one 10x10 matrix (rows truth, columns prediction); metrics.py is not modified."""
    matrix = np.asarray(matrix, dtype=np.int64)
    confusion = M.Confusion(matrix.shape[0])
    confusion.m = matrix.tolist()
    return confusion


def frame_metrics(matrix, table: dict) -> dict:
    """mIoU_8class, mIoU_core, mIoU_all_g2 and pixel_accuracy of one confusion through metrics.summarize."""
    confusion = as_confusion(matrix)
    return {"mIoU_8class": M.summarize(confusion, table["id2name"], table["scored_names"])["mIoU_core"],
            "mIoU_core": M.summarize(confusion, table["id2name"], table["core_names"])["mIoU_core"],
            "mIoU_all_g2": M.summarize(confusion, table["id2name"], table["core_names"])["mIoU_all"],
            "pixel_accuracy": confusion.pixel_accuracy()}


def pooled(matrices) -> dict:
    """Per-class pooled tp, fp, fn, gt_px, pred_px, iou, recall and precision of a list of confusions."""
    confusion = as_confusion(np.sum(np.asarray(matrices, dtype=np.int64), axis=0))
    out = {}
    for c in range(confusion.n):
        tp = confusion.m[c][c]
        gt_px, pred_px = confusion.support(c), sum(confusion.m[r][c] for r in range(confusion.n))
        out[c] = {"tp": tp, "fp": pred_px - tp, "fn": gt_px - tp, "gt_px": gt_px, "pred_px": pred_px,
                  "iou": confusion.iou(c), "recall": confusion.recall(c), "precision": confusion.precision(c)}
    return out


def renderer_scores(matrices_by_renderer: dict, table: dict) -> dict:
    """Pooled 8-class and core mIoU plus per-class IoU per renderer, and macro_8xR (cells with GT support)."""
    by_renderer, cells = {}, []
    for renderer, matrices in matrices_by_renderer.items():
        if not len(matrices):
            continue
        matrix = np.sum(np.asarray(matrices, dtype=np.int64), axis=0)
        per_class = pooled([matrix])
        by_renderer[renderer] = {**frame_metrics(matrix, table),
                                 "iou": {table["id2name"][c]: per_class[c]["iou"] for c in table["scored_ids"]}}
        cells += [per_class[c]["iou"] for c in table["scored_ids"] if per_class[c]["gt_px"] > 0]
    return {"by_renderer": by_renderer, "macro_8xR": float(np.mean(cells)) if cells else None}


# ========================================================================================================
# BLOCK BOOTSTRAP OVER VIEW CLUSTERS
# ========================================================================================================
def cluster_matrices(frames: list[dict], clusters: list[str], renderers: list[str]) -> np.ndarray:
    """(K, R, 10, 10) confusions summed per (cluster, renderer) over frames carrying view_cluster and matrix."""
    position = {name: k for k, name in enumerate(clusters)}
    lane = {name: r for r, name in enumerate(renderers)}
    size = frames[0]["matrix"].shape[0]
    stack = np.zeros((len(clusters), len(renderers), size, size), dtype=np.int64)
    for frame in frames:
        stack[position[frame["view_cluster"]], lane[frame["renderer"]]] += frame["matrix"]
    return stack


def bootstrap_sums(stack: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """(n_boot, ...) resampled sums of a (K, ...) cluster stack; the same draws for the same K and seed."""
    k = stack.shape[0]
    draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    weights = np.zeros((n_boot, k), dtype=np.int64)
    np.add.at(weights, (np.repeat(np.arange(n_boot), k), draws.reshape(-1)), 1)
    return np.tensordot(weights, stack, axes=(1, 0))


def iou_array(matrices: np.ndarray) -> np.ndarray:
    """Per-class IoU of (..., C, C) confusions; NaN where the union is zero (summarize skips those classes)."""
    tp = np.diagonal(matrices, axis1=-2, axis2=-1).astype(np.float64)
    union = matrices.sum(-1) + matrices.sum(-2) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, tp / np.where(union > 0, union, 1), np.nan)


def support_iou(matrices: np.ndarray) -> np.ndarray:
    """Per-class IoU of (..., C, C) confusions; NaN where the class has no GT pixels (macro_8xR's cells)."""
    support = matrices.sum(-1)
    return np.where(support > 0, iou_array(matrices), np.nan)


def mean_iou(matrices: np.ndarray, ids) -> np.ndarray:
    """NaN-skipping mean IoU over class ids of (..., C, C) confusions (NaN when no class has support)."""
    return _nanmean_rows(iou_array(matrices)[..., list(ids)])


def percentile_ci(values: np.ndarray, alpha: float = ALPHA) -> tuple[float | None, float | None]:
    """Percentile interval with metrics.bootstrap_ci's index rule, over the finite draws."""
    values = np.sort(np.asarray(values, dtype=np.float64)[np.isfinite(values)])
    if not values.size:
        return None, None
    return (float(values[int((alpha / 2) * values.size)]),
            float(values[min(values.size - 1, int((1 - alpha / 2) * values.size))]))


# ========================================================================================================
# SUMMARY ROWS
# ========================================================================================================
def summary_rows(per_frame: list[dict], table: dict, *, n_boot: int = N_BOOT, seed: int = 0) -> list[dict]:
    """summary.csv rows: model_id x eval_set x renderer (each, all) x mask_scope x subset x metric_row.

    per_frame rows need model fields, eval_set, split_status, renderer, mask_scope, seen, view_cluster,
    duplicate_of and matrix (10x10). Class rows cover background and the 8 scored families; the gt_ge256 subset
    holds class rows only, over frames with at least 256 GT pixels of that class.
    """
    groups = defaultdict(list)
    for frame in per_frame:
        if not frame["duplicate_of"]:
            groups[(frame["model_id"], frame["eval_set"], frame["mask_scope"])].append(frame)
    class_ids = [0, *table["scored_ids"]]
    rows = []
    for (model_id, eval_set, scope), frames in groups.items():
        head = {key: frames[0].get(key) for key in HEAD_FIELDS}
        head["mask_scope"] = scope
        for subset in SUBSETS:
            members = [frame for frame in frames if subset == "all" or frame["seen"] is (subset == "seen")]
            if members:
                rows += _subset_rows(members, table, head, subset, class_ids, n_boot, seed)
        for c in table["scored_ids"]:
            members = [frame for frame in frames if frame["matrix"][c].sum() >= GT_STRATA[1]]
            if members:
                rows += _subset_rows(members, table, head, "gt_ge256", [c], n_boot, seed, class_only=True)
    return rows


def _subset_rows(frames: list[dict], table: dict, head: dict, subset: str, class_ids, n_boot: int, seed: int,
                 class_only: bool = False) -> list[dict]:
    """Rows of one model/eval set/scope/subset: per renderer and pooled over renderers."""
    renderers = [name for name in RENDERERS if any(frame["renderer"] == name for frame in frames)]
    clusters = sorted({frame["view_cluster"] for frame in frames})
    stack = cluster_matrices(frames, clusters, renderers)
    boot = bootstrap_sums(stack, n_boot, seed)
    rows = []
    for lane in [*range(len(renderers)), None]:
        name = renderers[lane] if lane is not None else "all"
        matrix = stack[:, lane].sum(0) if lane is not None else stack.sum((0, 1))
        draws = boot[:, lane] if lane is not None else boot.sum(1)
        members = [frame for frame in frames if lane is None or frame["renderer"] == name]
        base = {**head, "renderer": name, "subset": subset, "frames": len(members),
                "n_clusters": len({frame["view_cluster"] for frame in members}),
                "renderers": "|".join(renderers if lane is None else [name])}
        base["reliable"] = base["n_clusters"] >= RELIABLE_CLUSTERS
        per_class, ious = pooled([matrix]), iou_array(draws)
        for c in class_ids:
            stats = per_class[c]
            lo, hi = percentile_ci(ious[:, c])
            support = [frame["matrix"][c].sum() for frame in members]
            rows.append({**base, "metric_row": table["id2name"][c], "iou": stats["iou"], "iou_ci_lo": lo,
                         "iou_ci_hi": hi, **{key: stats[key] for key in ("recall", "precision", "tp", "fp", "fn",
                                                                         "gt_px")},
                         "frames_gt_ge64": sum(value >= GT_STRATA[0] for value in support),
                         "frames_gt_ge256": sum(value >= GT_STRATA[1] for value in support)})
        if class_only:
            continue
        point = frame_metrics(matrix, table)
        bg = table["id2name"][0]
        means = {"mIoU_8class": (point["mIoU_8class"], table["scored_ids"]),
                 "mIoU_core": (point["mIoU_core"], [c for c, n in table["id2name"].items() if n in CORE_NAMES]),
                 "mIoU_all_g2": (point["mIoU_all_g2"], [c for c, n in table["id2name"].items() if n != bg])}
        for metric, (value, ids) in means.items():
            lo, hi = percentile_ci(mean_iou(draws, ids))
            scored = int(np.isfinite(iou_array(matrix)[list(ids)]).sum())
            rows.append({**base, "metric_row": metric, "iou": value, "iou_ci_lo": lo, "iou_ci_hi": hi,
                         "classes_scored": scored})
        if lane is None:
            cells = support_iou(stack.sum(0))[:, table["scored_ids"]]
            lo, hi = percentile_ci(macro_8xr(boot, table["scored_ids"]))
            rows.append({**base, "metric_row": "macro_8xR",
                         "iou": float(np.nanmean(cells)) if np.isfinite(cells).any() else None,
                         "iou_ci_lo": lo, "iou_ci_hi": hi, "classes_scored": int(np.isfinite(cells).sum())})
    return rows


def macro_8xr(stack: np.ndarray, scored_ids) -> np.ndarray:
    """Mean IoU over the (renderer, scored class) cells with GT support of (..., R, C, C) confusions."""
    cells = support_iou(stack)[..., list(scored_ids)]
    return _nanmean_rows(cells.reshape(*cells.shape[:-2], -1))


def _nanmean_rows(values: np.ndarray) -> np.ndarray:
    counted = np.isfinite(values).sum(-1)
    with np.errstate(invalid="ignore"):
        return np.where(counted > 0, np.nansum(values, -1) / np.maximum(counted, 1), np.nan)
