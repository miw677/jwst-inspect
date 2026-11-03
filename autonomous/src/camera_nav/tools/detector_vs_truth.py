"""Per-landmark detector error against truth projection, over a recorded mission.

Usage: python -m tools.detector_vs_truth <episode_dir> <out_dir> [--every N] [--overlays t1,t2,...]
Writes <out_dir>/det_vs_truth.npz and a short text summary; overlays as JPEG.
"""
import argparse
from pathlib import Path

import numpy as np

from oa.camera import NavCamera
from oa.detector import Detector, load_landmarks
from oa.episode import Episode


def truth_pixels(cam, L, p, R):
    P_C = ((L - p) @ R - cam.t_B) @ cam.R_B_C   # rows: R_CB (R^T (L-p) - t_B)
    return cam.project(P_C), P_C[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode"); ap.add_argument("out")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--overlays", default="")
    ap.add_argument("--model", default="data/detector.ts")
    ap.add_argument("--landmarks", default="data/landmarks-v4.json")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam = NavCamera(); _, L = load_landmarks(a.landmarks)
    det = Detector(a.model, sha=None)
    ep = Episode(a.episode)
    want = {round(float(x), 1) for x in a.overlays.split(",") if x}
    T, ERR, CONF, SIG, VIS, MEAN, OLD = [], [], [], [], [], [], []
    for k, (t, png) in enumerate(ep.frames):
        if k % a.every:
            continue
        rgb = ep.load_rgb(png)
        d = det.predict(rgb)
        p, v, R, _ = ep.truth_at(t)
        uv_t, z = truth_pixels(cam, L, p, R)
        vis = np.isfinite(uv_t[:, 0]) & cam.in_image(np.nan_to_num(uv_t, nan=-1), 0) & (z > 0)
        err = np.linalg.norm(d["uv_px"] - np.nan_to_num(uv_t, nan=1e6), axis=1)
        T.append(t); ERR.append(err); CONF.append(d["confidence"]); SIG.append(d["sigma_px"]); VIS.append(vis)
        MEAN.append(float(rgb.mean()))
        o = ep.old_nav.get(round(t, 3)); OLD.append(-1 if o is None else int(bool(o["accepted"])))
        if round(t, 1) in want:
            _overlay(rgb, d, uv_t, vis, out / f"overlay_t{t:07.1f}.jpg")
    np.savez_compressed(out / "det_vs_truth.npz", t=np.array(T), err=np.array(ERR), conf=np.array(CONF),
                        sigma=np.array(SIG), vis=np.array(VIS), mean=np.array(MEAN), old_accepted=np.array(OLD))
    ERR, CONF, VIS = np.array(ERR), np.array(CONF), np.array(VIS)
    hi = CONF >= 0.3
    lines = [f"frames={len(T)}  t=[{T[0]:.0f},{T[-1]:.0f}] s",
             f"visible landmarks per frame (truth): median {np.median(VIS.sum(1)):.0f}",
             f"confident (>=0.3) per frame: median {np.median(hi.sum(1)):.0f}",
             f"confident AND visible: error median {np.median(ERR[hi & VIS]):.2f}px, p90 {np.percentile(ERR[hi & VIS], 90):.2f}px, "
             f"frac>8px {np.mean(ERR[hi & VIS] > 8):.3f}, frac>32px {np.mean(ERR[hi & VIS] > 32):.3f}",
             f"confident but NOT visible (false positives): {int((hi & ~VIS).sum())} of {int(hi.sum())}",
             f"frames with >=3 confident landmarks within 4px of truth: {np.mean(((ERR < 4) & hi & VIS).sum(1) >= 3):.3f}",
             f"old pipeline accepted fraction: {np.mean(np.array(OLD) == 1):.3f}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _overlay(rgb, d, uv_t, vis, path):
    import cv2
    img = np.ascontiguousarray(rgb[:, :, ::-1]).copy()
    for i in range(len(vis)):
        if vis[i]:
            cv2.circle(img, tuple(int(x) for x in uv_t[i]), 6, (0, 255, 0), 1)          # truth: green ring
        if d["confidence"][i] >= 0.3:
            u, v = (int(x) for x in d["uv_px"][i])
            cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)            # detection: red cross
            if vis[i]:
                cv2.line(img, (u, v), tuple(int(x) for x in uv_t[i]), (0, 255, 255), 1)
    small = cv2.resize(img, (img.shape[1] // 2 * 1, img.shape[0] // 2 * 1)) if False else img
    cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
