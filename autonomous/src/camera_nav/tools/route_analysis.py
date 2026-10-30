"""Landmark observability along a rendered route.

For each rendered frame (from tools/render_route.py): run the detector, project
the landmarks with the truth pose, and count usable landmarks (confidence >= 0.3
and within 4 px of truth). Then list "blind" spans (< min_good usable landmarks)
and their lengths, and draw a timeline PNG.

Usage: python tools/route_analysis.py <render_dir> <out_dir> [--min-good 3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.camera import NavCamera  # noqa: E402
from oa.detector import Detector, load_landmarks  # noqa: E402
from oa.geom import quat_to_R  # noqa: E402


def spans(mask, t):
    out, s = [], None
    for k in range(len(mask)):
        if mask[k] and s is None:
            s = k
        if s is not None and (not mask[k] or k == len(mask) - 1):
            e = k if not mask[k] else k + 1
            out.append((float(t[s]), float(t[e - 1]), e - s))
            s = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render"); ap.add_argument("out")
    ap.add_argument("--min-good", type=int, default=3)
    ap.add_argument("--model", default="data/detector.ts")
    ap.add_argument("--landmarks", default="data/landmarks-v4.json")
    a = ap.parse_args()
    rd, out = Path(a.render), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam = NavCamera(); _, L = load_landmarks(a.landmarks); det = Detector(a.model, sha=None)
    print("detector sha", det.sha[:8], flush=True)
    rows = [json.loads(l) for l in open(rd / "frames.jsonl")]
    T, GOOD, CONF, VIS, MEAN, BAD = [], [], [], [], [], []
    for r in rows:
        rgb = np.asarray(Image.open(rd / r["png"]).convert("RGB"))
        d = det.predict(rgb)
        q = r["q_wxyz"]; R = quat_to_R([q[1], q[2], q[3], q[0]]); p = np.asarray(r["p"])
        P_C = ((L - p) @ R - cam.t_B) @ cam.R_B_C
        uv = cam.project(P_C)
        vis = np.isfinite(uv[:, 0]) & cam.in_image(np.nan_to_num(uv, nan=-1), 0)
        err = np.linalg.norm(d["uv_px"] - np.nan_to_num(uv, nan=1e6), axis=1)
        conf = d["confidence"] >= 0.3
        T.append(r["t"]); GOOD.append(int((conf & vis & (err < 4)).sum())); BAD.append(int((conf & (err >= 16)).sum()))
        CONF.append(int(conf.sum())); VIS.append(int(vis.sum())); MEAN.append(r["mean"])
    T, GOOD, BAD, MEAN = map(np.array, (T, GOOD, BAD, MEAN))
    np.savez_compressed(out / "route.npz", t=T, good=GOOD, bad=BAD, conf=np.array(CONF), vis=np.array(VIS), mean=MEAN)
    blind = spans(GOOD < a.min_good, T)
    long = sorted([s for s in blind if s[2] >= 5], key=lambda s: -s[2])
    summ = {"detector_sha": det.sha[:16], "frames": len(T), "duration_s": float(T[-1] - T[0]),
            "frac_blind": float(np.mean(GOOD < a.min_good)),
            "blind_spans_ge5s": len(long), "longest_blind_s": long[0][2] if long else 0,
            "top_blind_spans": [(round(s0), round(s1), n) for s0, s1, n in long[:15]],
            "good_median": float(np.median(GOOD)), "mean_pixel_median": float(np.median(MEAN))}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    _plot(T, GOOD, BAD, MEAN, out / "timeline.png", a.min_good)


def _plot(T, GOOD, BAD, MEAN, path, min_good):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(T, GOOD, lw=0.6, color="#2a7"); ax[0].plot(T, BAD, lw=0.6, color="#c33", alpha=0.7)
    ax[0].axhline(min_good, color="k", lw=0.5, ls="--")
    ax[0].set_ylabel("landmarks"); ax[0].legend(["usable (<4 px)", "look-alikes (>16 px)"], loc="upper right", fontsize=8)
    ax[1].plot(T, MEAN, lw=0.6, color="#555"); ax[1].set_ylabel("mean pixel"); ax[1].set_xlabel("mission time (s)")
    blind = GOOD < min_good
    for a_ in ax:
        a_.fill_between(T, 0, 1, where=blind, transform=a_.get_xaxis_transform(), color="#f99", alpha=0.3, lw=0)
    fig.suptitle("Landmark observability along the full truth route (shaded = fewer than %d usable landmarks)" % min_good, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=90)


if __name__ == "__main__":
    main()
