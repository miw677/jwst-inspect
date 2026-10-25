#!/usr/bin/env python3
"""Shared segmentation metrics for Group 2 (G2-06, G2-09, G2-10, R2P evaluation).

One implementation, imported by every consumer. G2-09's acceptance bar is "Tier 2 beats
Tier 1 on the same splits with non-overlapping confidence intervals", which is only
meaningful if both tiers compute the metric identically and provably score the same
frames. A second copy of this arithmetic would satisfy the bar on paper while comparing
two different things, and nothing would flag it.

Design notes:
  - Everything derives from one confusion matrix, so IoU, precision, recall, F1 and
    pixel accuracy can never disagree with each other.
  - Aggregate means exclude `background`. It is ~85% of pixels and scores ~0.99, so
    including it reports the trivial case. It is returned separately as background_IoU.
  - `classes_scored` is always reported. Averaging over "whatever had support" silently
    compares different class sets between runs; this makes that visible.
  - Split identity is a fingerprint, not a convention. compare_guard() refuses to
    compare runs whose frames differ.
  - Bootstrap CIs are computed per frame and carry `reliable: false` below
    MIN_FRAMES_FOR_CI, because a CI over 2 test frames is decoration.

Taxonomy-agnostic on purpose: callers pass num_classes and id2name.
"""
import hashlib
import json
import math
import os
import random

MIN_FRAMES_FOR_CI = 10
BACKGROUND_ID = 0


class Confusion:
    """Dense confusion matrix accumulator. rows = truth, cols = prediction."""

    def __init__(self, num_classes):
        self.n = num_classes
        self.m = [[0] * num_classes for _ in range(num_classes)]

    def update(self, pred, target):
        """pred/target: equal-length flat integer sequences (numpy arrays welcome)."""
        import numpy as np
        p = np.asarray(pred).reshape(-1)
        t = np.asarray(target).reshape(-1)
        if p.shape != t.shape:
            raise ValueError(f"pred {p.shape} and target {t.shape} differ")
        valid = (t >= 0) & (t < self.n) & (p >= 0) & (p < self.n)
        idx = t[valid].astype(np.int64) * self.n + p[valid].astype(np.int64)
        counts = np.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)
        for i in range(self.n):
            row = self.m[i]
            for j in range(self.n):
                row[j] += int(counts[i][j])
        return self

    def merge(self, other):
        if other.n != self.n:
            raise ValueError("class count mismatch")
        for i in range(self.n):
            for j in range(self.n):
                self.m[i][j] += other.m[i][j]
        return self

    def support(self, c):
        """Pixels of class c in ground truth."""
        return sum(self.m[c])

    def union(self, c):
        tp = self.m[c][c]
        fn = sum(self.m[c]) - tp
        fp = sum(self.m[r][c] for r in range(self.n)) - tp
        return tp + fn + fp

    def iou(self, c):
        u = self.union(c)
        return self.m[c][c] / u if u else None

    def precision(self, c):
        d = sum(self.m[r][c] for r in range(self.n))
        return self.m[c][c] / d if d else None

    def recall(self, c):
        d = sum(self.m[c])
        return self.m[c][c] / d if d else None

    def f1(self, c):
        p, r = self.precision(c), self.recall(c)
        return 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)

    def pixel_accuracy(self):
        tot = sum(sum(row) for row in self.m)
        return sum(self.m[c][c] for c in range(self.n)) / tot if tot else None


def summarize(conf, id2name, core_classes, background_id=BACKGROUND_ID):
    """Per-class metrics plus the two headline means.

    mIoU_core is the G2-06 bar: the ratified core class set only.
    mIoU_all is every non-background class with support, for context.
    """
    per, scored = {}, []
    for c in range(conf.n):
        if conf.union(c) == 0:
            continue
        name = id2name.get(c, str(c))
        scored.append(name)
        per[name] = {"IoU": conf.iou(c), "precision": conf.precision(c),
                     "recall": conf.recall(c), "f1": conf.f1(c),
                     "support_px": conf.support(c)}
    bg = id2name.get(background_id)
    objs = [n for n in scored if n != bg]
    core_present = [c for c in core_classes if c in per]
    core_missing = [c for c in core_classes if c not in per]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    return {
        "mIoU_core": mean([per[c]["IoU"] for c in core_present]),
        "mIoU_all": mean([per[n]["IoU"] for n in objs]),
        "background_IoU": per[bg]["IoU"] if bg in per else None,
        "pixel_accuracy": conf.pixel_accuracy(),
        "core_classes": list(core_classes),
        "core_classes_missing": core_missing,
        "classes_scored": sorted(scored),
        "n_classes_scored": len(scored),
        "per_class": per,
    }


def split_fingerprint(items, split_key):
    """Identify exactly which frames landed in which split.

    Two runs with the same fingerprint provably scored the same frames; G2-09's
    "same splits" bar becomes checkable instead of assumed.
    """
    h = hashlib.sha256(f"split={split_key}|".encode())
    for rgb, _, _, split in sorted(items, key=lambda t: t[0]):
        h.update(f"{split}:{os.path.basename(rgb)}|".encode())
    return h.hexdigest()[:16]


def compare_guard(fp_a, fp_b):
    if fp_a != fp_b:
        raise ValueError(
            f"refusing to compare runs on different splits ({fp_a} vs {fp_b}). "
            "G2-09 requires the same splits; both runs must use the same dataset and its published splits.json.")
    return True


def bootstrap_ci(frame_confusions, id2name, core_classes, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap over test frames for mIoU_core.

    Resamples frames, not pixels: frames are the independent unit. Flagged unreliable
    below MIN_FRAMES_FOR_CI - with 2 test frames there are only 3 distinct resamples and
    the interval is an artifact, not evidence.
    """
    n = len(frame_confusions)
    if n == 0:
        return None
    rng = random.Random(seed)
    nc = frame_confusions[0].n
    vals = []
    for _ in range(n_boot):
        agg = Confusion(nc)
        for _ in range(n):
            agg.merge(frame_confusions[rng.randrange(n)])
        v = summarize(agg, id2name, core_classes)["mIoU_core"]
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    lo = vals[int((alpha / 2) * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return {"metric": "mIoU_core", "lo": lo, "hi": hi, "level": 1 - alpha,
            "n_frames": n, "n_boot": n_boot, "method": "percentile bootstrap over frames",
            "reliable": n >= MIN_FRAMES_FOR_CI,
            "note": None if n >= MIN_FRAMES_FOR_CI else
                    f"only {n} test frames (< {MIN_FRAMES_FOR_CI}); interval is indicative, not evidence"}


def dispersion(values, label="test_mIoU"):
    """Mean and sample sd across seeds, plus a normal-approximation interval.

    Answers a different question from bootstrap_ci: this is model-init variance on fixed
    splits, that is sampling variance of the test set. Both belong in the report.
    """
    n = len(values)
    if n == 0:
        return None
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"metric": label, "mean": mean, "sd": sd, "n_seeds": n,
            "lo": mean - half, "hi": mean + half, "values": list(values),
            "reliable": n >= 3,
            "note": None if n >= 3 else f"only {n} seed(s); dispersion needs at least 3"}


def load_core_classes(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "interface", "class_alias_map.json")
    return json.load(open(path)).get("core_classes", [])
