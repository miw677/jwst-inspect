"""Draw detector output against truth on chosen frames of a rendered route.

Green ring = truth landmark (in view, occlusion not checked); red cross = detection
with confidence >= 0.3; yellow line joins a detection to its truth position.
Writes a 2-column JPEG grid at half resolution.

Usage: python tools/overlay_route.py <render_dir> <out.jpg> --times 1000,2300 [--model M]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.camera import NavCamera  # noqa: E402
from oa.detector import Detector, load_landmarks  # noqa: E402
from oa.geom import quat_to_R  # noqa: E402
from tools.detector_vs_truth import _overlay  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render"); ap.add_argument("out")
    ap.add_argument("--times", required=True)
    ap.add_argument("--model", default="data/detector.ts")
    ap.add_argument("--landmarks", default="data/landmarks-v4.json")
    a = ap.parse_args()
    rd = Path(a.render)
    cam = NavCamera(); _, L = load_landmarks(a.landmarks); det = Detector(a.model, sha=None)
    rows = [json.loads(l) for l in open(rd / "frames.jsonl")]
    T = np.array([r["t"] for r in rows])
    tiles = []
    for t in (float(x) for x in a.times.split(",")):
        r = rows[int(np.argmin(np.abs(T - t)))]
        rgb = np.asarray(Image.open(rd / r["png"]).convert("RGB"))
        d = det.predict(rgb)
        q = r["q_wxyz"]; R = quat_to_R([q[1], q[2], q[3], q[0]]); p = np.asarray(r["p"])
        uv = cam.project(((L - p) @ R - cam.t_B) @ cam.R_B_C)
        vis = np.isfinite(uv[:, 0]) & cam.in_image(np.nan_to_num(uv, nan=-1), 0)
        uv = np.nan_to_num(uv, nan=-1e4)
        tmp = Path(a.out).with_suffix(".tile.jpg")
        _overlay(rgb, d, uv, vis, tmp)
        img = cv2.imread(str(tmp)); tmp.unlink()
        err = np.linalg.norm(d["uv_px"] - uv, axis=1); c = d["confidence"] >= 0.3
        label = f"t={r['t']:.0f}s good={int((c & vis & (err < 4)).sum())} conf={int(c.sum())} mean={r['mean']:.0f}"
        cv2.putText(img, label, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    cv2.imwrite(a.out, grid, [cv2.IMWRITE_JPEG_QUALITY, 75])
    print("wrote", a.out, grid.shape)


if __name__ == "__main__":
    main()
