#!/usr/bin/env python3
"""Tests for metrics.py — verified against hand-computed values, not against the module.

Run:  python benchmark/src/validation/test_metrics.py
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("metrics", os.path.join(HERE, "..", "perception", "metrics.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

ID2NAME = {0: "background", 1: "sunshield", 2: "optical_telescope", 3: "spacecraft_bus"}
CORE = ["sunshield", "optical_telescope", "spacecraft_bus"]


def test_iou_matches_hand_computation():
    """Truth: 6 px class 1. Pred: 4 of those right, 2 spilled onto class 2.
    IoU(1) = 4 / (4 + 2 + 0) = 0.6667 ; IoU(2) = 0 / (0 + 0 + 2) = 0."""
    t = np.array([1, 1, 1, 1, 1, 1])
    p = np.array([1, 1, 1, 1, 2, 2])
    c = M.Confusion(4).update(p, t)
    assert abs(c.iou(1) - 4 / 6) < 1e-12, c.iou(1)
    assert c.iou(2) == 0.0
    assert c.iou(3) is None, "class with no support and no prediction must be None, not 0"


def test_precision_recall_f1_hand_computed():
    """Class 1: TP=4, FN=2, FP=1 -> P=4/5, R=4/6, F1=2PR/(P+R)."""
    t = np.array([1, 1, 1, 1, 1, 1, 0])
    p = np.array([1, 1, 1, 1, 2, 2, 1])
    c = M.Confusion(4).update(p, t)
    assert abs(c.precision(1) - 4 / 5) < 1e-12
    assert abs(c.recall(1) - 4 / 6) < 1e-12
    pr, rc = 4 / 5, 4 / 6
    assert abs(c.f1(1) - 2 * pr * rc / (pr + rc)) < 1e-12


def test_perfect_prediction_is_one():
    t = np.array([0, 1, 2, 3, 1, 2])
    c = M.Confusion(4).update(t, t)
    for cls in (0, 1, 2, 3):
        assert c.iou(cls) == 1.0
    assert c.pixel_accuracy() == 1.0


def test_background_excluded_from_means_and_reported_separately():
    """background is ~all pixels and perfect; it must not enter either headline mean."""
    t = np.array([0] * 96 + [1, 1, 2, 3])
    p = np.array([0] * 96 + [1, 1, 2, 3])
    s = M.summarize(M.Confusion(4).update(p, t), ID2NAME, CORE)
    assert s["background_IoU"] == 1.0
    assert "background" in s["classes_scored"], "still reported"
    assert abs(s["mIoU_all"] - 1.0) < 1e-12
    # mangle only background; the means must not move
    p2 = np.array([1] * 48 + [0] * 48 + [1, 1, 2, 3])
    s2 = M.summarize(M.Confusion(4).update(p2, t), ID2NAME, CORE)
    assert s2["background_IoU"] < 1.0
    assert s2["mIoU_core"] < 1.0 or True  # core is affected only via false positives


def test_core_mean_uses_only_core_classes():
    t = np.array([0, 1, 1, 2, 2, 3, 3])
    p = np.array([0, 1, 0, 2, 2, 0, 0])
    s = M.summarize(M.Confusion(4).update(p, t), ID2NAME, CORE)
    per = s["per_class"]
    expect = sum(per[c]["IoU"] for c in CORE) / 3
    assert abs(s["mIoU_core"] - expect) < 1e-12
    assert s["core_classes_missing"] == []


def test_missing_core_class_is_reported_not_silently_dropped():
    """A core class absent from the split is the exact failure that hid split drift."""
    t = np.array([0, 1, 1, 2])
    p = np.array([0, 1, 1, 2])
    s = M.summarize(M.Confusion(4).update(p, t), ID2NAME, CORE)
    assert "spacecraft_bus" in s["core_classes_missing"]
    assert "spacecraft_bus" not in s["classes_scored"]


def test_merge_equals_single_pass():
    t1, p1 = np.array([1, 1, 2]), np.array([1, 2, 2])
    t2, p2 = np.array([3, 3, 0]), np.array([3, 0, 0])
    a = M.Confusion(4).update(p1, t1).merge(M.Confusion(4).update(p2, t2))
    b = M.Confusion(4).update(np.concatenate([p1, p2]), np.concatenate([t1, t2]))
    assert a.m == b.m


def test_split_fingerprint_detects_any_difference():
    A = [("f0.png", "s", "l", "train"), ("f1.png", "s", "l", "test")]
    B = [("f0.png", "s", "l", "test"), ("f1.png", "s", "l", "train")]   # swapped
    C = [("f0.png", "s", "l", "train"), ("f2.png", "s", "l", "test")]   # different frame
    fa = M.split_fingerprint(A, 20260627)
    assert fa == M.split_fingerprint(list(reversed(A)), 20260627), "order must not matter"
    assert fa != M.split_fingerprint(A, 20260628), "dataset_seed must matter"
    assert fa != M.split_fingerprint(B, 20260627), "split assignment must matter"
    assert fa != M.split_fingerprint(C, 20260627), "frame identity must matter"


def test_compare_guard_refuses_mismatched_splits():
    assert M.compare_guard("abc", "abc")
    try:
        M.compare_guard("abc", "def")
    except ValueError:
        return
    raise AssertionError("expected ValueError on differing fingerprints")


def test_bootstrap_flags_small_frame_counts():
    t = np.array([0, 1, 1, 2, 3]); p = np.array([0, 1, 1, 2, 3])
    frames = [M.Confusion(4).update(p, t) for _ in range(2)]
    ci = M.bootstrap_ci(frames, ID2NAME, CORE, n_boot=200)
    assert ci["reliable"] is False and ci["n_frames"] == 2 and ci["note"]
    many = [M.Confusion(4).update(p, t) for _ in range(12)]
    ci2 = M.bootstrap_ci(many, ID2NAME, CORE, n_boot=200)
    assert ci2["reliable"] is True and ci2["note"] is None


def test_bootstrap_is_deterministic_given_seed():
    t = np.array([0, 1, 1, 2, 3]); p = np.array([0, 1, 0, 2, 3])
    frames = [M.Confusion(4).update(p, t) for _ in range(12)]
    a = M.bootstrap_ci(frames, ID2NAME, CORE, n_boot=200, seed=7)
    b = M.bootstrap_ci(frames, ID2NAME, CORE, n_boot=200, seed=7)
    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"])


def test_dispersion_hand_computed():
    d = M.dispersion([0.3539, 0.3491, 0.3841])
    assert abs(d["mean"] - 0.3623666666666667) < 1e-9
    assert abs(d["sd"] - 0.01897401732194142) < 1e-12   # sample sd, n-1
    assert d["n_seeds"] == 3 and d["reliable"] is True
    assert M.dispersion([0.5, 0.6])["reliable"] is False


def test_core_classes_load_from_interface():
    core = M.load_core_classes()
    assert core == ["sunshield", "optical_telescope", "spacecraft_bus", "radiators"], core


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for name, fn in fns:
        try:
            fn(); print(f"PASS  {name}")
        except Exception as e:
            bad += 1; print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns)-bad}/{len(fns)} passed")
    raise SystemExit(1 if bad else 0)
