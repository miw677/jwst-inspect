#!/usr/bin/env python3
"""Crop a frame-locked render video to its subject: the union of every rendered frame's labelled pixels, padded, fitted to the video's aspect and cut at native resolution, encoded with NVENC, with a sidecar of the box and the frames behind it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="directory searched for the rendered frames' semantic segmentation images")
    parser.add_argument("--pattern", default="*/f*__semantic_segmentation.png", help="glob under --labels naming the sequence frames, not the still")
    parser.add_argument("--frames-list", type=Path, help="the encoder's concat list of the video's own frames; their segmentation images beside them are read instead of every frame under --labels, so frames of an earlier layout or lighting are never counted")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    if args.frames_list:
        listed = [line.split("'", 2)[1] for line in args.frames_list.read_text().splitlines() if line.startswith("file '")]
        frames = sorted({Path(p.replace("__rgb.png", "__semantic_segmentation.png")) for p in listed})
        missing = [f for f in frames if not f.is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} listed frames have no segmentation image, first {missing[0]}")
    else:
        frames = sorted(args.labels.glob(args.pattern))
    if not frames:
        raise SystemExit(f"no labelled frames under {args.labels} match {args.pattern}")
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "json", str(args.video)], capture_output=True, text=True, check=True).stdout)
    width, height = probe["streams"][0]["width"], probe["streams"][0]["height"]
    print(f"[CROP] start video={args.video} {width}x{height} labelled_frames={len(frames)}", flush=True)
    lo, hi = np.array([height, width]), np.array([0, 0])
    for frame in frames:
        mask = np.asarray(Image.open(frame)) != 0
        if mask.shape[:2] != (height, width):
            raise SystemExit(f"{frame} is {mask.shape[1]}x{mask.shape[0]}, the video is {width}x{height}")
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if rows.size:
            lo, hi = np.minimum(lo, [rows[0], cols[0]]), np.maximum(hi, [rows[-1] + 1, cols[-1] + 1])
    if np.any(hi <= lo):
        raise SystemExit("no frame carries a labelled pixel")
    # pad the subject, grow the short side to the video's aspect, and never cut below the floor fraction of the frame
    margin = knob("BRIEF_CROP_MARGIN_FRAC", 0.06)
    floor = knob("BRIEF_CROP_MIN_FRAC", 0.5)
    box_h, box_w = (hi - lo) * (1 + 2 * margin)
    aspect = width / height
    box_w, box_h = max(box_w, box_h * aspect, width * floor), max(box_h, box_w / aspect, height * floor)
    box_w, box_h = min(box_w, box_h * aspect), min(box_h, box_w / aspect)
    box_w, box_h = int(min(width, round(box_w / 2) * 2)), int(min(height, round(box_h / 2) * 2))
    centre = (lo + hi) / 2
    x = int(np.clip(round(centre[1] - box_w / 2), 0, width - box_w)) // 2 * 2
    y = int(np.clip(round(centre[0] - box_h / 2), 0, height - box_h)) // 2 * 2
    print(f"[CROP] subject rows={lo[0]}..{hi[0]} cols={lo[1]}..{hi[1]} box={box_w}x{box_h}+{x}+{y} fraction={box_w / width:.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(args.video), "-vf", f"crop={box_w}:{box_h}:{x}:{y}", "-c:v", "h264_nvenc", "-preset", "p7", "-cq", str(knob("BRIEF_CROP_CQ", 16)), "-profile:v", "high",
                    "-maxrate", knob("BRIEF_VIDEO_MAXRATE", "24M"), "-bufsize", knob("BRIEF_VIDEO_BUFSIZE", "48M"), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)], check=True)
    temporary.replace(args.out)
    sidecar = {"schema": "brief-subject-crop-v1", "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"), "source": str(args.video), "source_sha256": sha256(args.video),
               "source_size": [width, height], "labelled_frames": len(frames), "subject_px": {"rows": [int(lo[0]), int(hi[0])], "cols": [int(lo[1]), int(hi[1])]}, "box": {"x": x, "y": y, "width": box_w, "height": box_h},
               "margin_frac": margin, "min_frac": floor, "out": args.out.name, "sha256": sha256(args.out), "bytes": args.out.stat().st_size, "elapsed_s": round(time.time() - started, 1)}
    args.out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n")
    print(f"[CROP] wrote {args.out} {box_w}x{box_h} bytes={sidecar['bytes']} elapsed_s={sidecar['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
