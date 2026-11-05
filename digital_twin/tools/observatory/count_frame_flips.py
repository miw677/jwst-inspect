"""Single-frame flips in a native recording: repeated capture frames collapse into rendered frames, and a rendered frame that changes more pixels against both neighbours than they change against each other counts as a flip."""

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import atomic_json, knob, sha256


def knobs():
    return {
        "OBS_FLIP_DOWNSCALE": knob("OBS_FLIP_DOWNSCALE", 2),
        "OBS_FLIP_PIXEL_LEVEL": knob("OBS_FLIP_PIXEL_LEVEL", 24),
        "OBS_FLIP_DUPLICATE_FRACTION": knob("OBS_FLIP_DUPLICATE_FRACTION", 0.0005),
        "OBS_FLIP_MIN_FRACTION": knob("OBS_FLIP_MIN_FRACTION", 0.002),
        "OBS_FLIP_RATIO": knob("OBS_FLIP_RATIO", 3.0),
        "OBS_FLIP_CHUNK_FRAMES": knob("OBS_FLIP_CHUNK_FRAMES", 64),
    }


def decode(path, downscale, crop=None):
    """Grey frames of the recording, cropped to x, y, width, height in capture pixels when given, at 1/downscale resolution, with its frame rate."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", str(path)],
                           capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    numerator, denominator = (int(part) for part in stream["avg_frame_rate"].split("/"))
    filters = []
    full_width, full_height = stream["width"], stream["height"]
    if crop:
        x, y, full_width, full_height = crop
        if x < 0 or y < 0 or x + full_width > stream["width"] or y + full_height > stream["height"]:
            raise ValueError(f"crop {crop} leaves the {stream['width']}x{stream['height']} capture")
        filters.append(f"crop={full_width}:{full_height}:{x}:{y}")
    width, height = full_width // downscale // 2 * 2, full_height // downscale // 2 * 2
    filters.append(f"scale={width}:{height}")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8)
    if frames.size % (width * height):
        raise RuntimeError(f"decoded {frames.size} bytes, not a whole number of {width}x{height} frames")
    return frames.reshape(-1, height, width), numerator / denominator


def changed(xp, first, second, level, chunk):
    """Fraction of pixels whose grey level differs by more than level, frame pair by frame pair."""
    parts = [(xp.abs(first[start:start + chunk].astype(xp.int16) - second[start:start + chunk].astype(xp.int16)) > level).mean(axis=(1, 2)) for start in range(0, len(first), chunk)]
    return xp.concatenate(parts)


def count(path, *, backend, crop=None):
    settings = knobs()
    frames, fps = decode(path, settings["OBS_FLIP_DOWNSCALE"], crop)
    return {**judge(frames, fps, backend=backend, settings=settings, what=str(path)), "crop": list(crop) if crop else None}


def judge(frames, fps, *, backend, settings, what="recording"):
    """Flips among grey capture frames shaped (frames, height, width)."""
    if backend == "cuda":
        import cupy as xp
    elif backend == "cpu":
        xp = np
    else:
        raise ValueError(f"backend must be cuda or cpu, not {backend}")
    level, chunk = settings["OBS_FLIP_PIXEL_LEVEL"], settings["OBS_FLIP_CHUNK_FRAMES"]
    if len(frames) < 3:
        raise RuntimeError(f"{what} has {len(frames)} frames; a flip needs two neighbours")
    device = xp.asarray(frames)
    step = changed(xp, device[1:], device[:-1], level, chunk)
    index = xp.nonzero(xp.concatenate([xp.ones(1, dtype=bool), step > settings["OBS_FLIP_DUPLICATE_FRACTION"]]))[0]
    unique = device[index]
    if len(unique) < 3:
        raise RuntimeError(f"{what} holds {len(unique)} distinct rendered frames; the view did not change")
    previous = changed(xp, unique[1:-1], unique[:-2], level, chunk)
    following = changed(xp, unique[1:-1], unique[2:], level, chunk)
    skip = changed(xp, unique[2:], unique[:-2], level, chunk)
    jump = xp.minimum(previous, following)
    flipped = (jump > settings["OBS_FLIP_MIN_FRACTION"]) & (jump > settings["OBS_FLIP_RATIO"] * xp.maximum(skip, settings["OBS_FLIP_DUPLICATE_FRACTION"]))
    at = index[1:-1][flipped]
    duration = len(frames) / fps
    host = (lambda value: value.get()) if backend == "cuda" else np.asarray
    return {
        "capture_frames": int(len(frames)),
        "capture_fps": fps,
        "duration_s": duration,
        "rendered_frames": int(len(unique)),
        "rendered_fps": len(unique) / duration,
        "flips": int(flipped.sum()),
        "flips_per_s": float(flipped.sum()) / duration,
        "flip_times_s": [round(float(value) / fps, 4) for value in host(at)],
        "flip_changed_fraction": [round(float(value), 5) for value in host(jump[flipped])],
        "change_fraction_median": float(xp.median(previous)),
        "change_fraction_p95": float(xp.percentile(previous, 95)),
        "knobs": settings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path, help="native_film recording directories or video files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), help="judge only this rectangle of the capture, such as the viewport from the session's film_layout.json")
    args = parser.parse_args()
    results = []
    for item in args.recordings:
        video = item / "isaac.mp4" if item.is_dir() else item
        started = time.perf_counter()
        print(f"frame flips counting video={video} backend={args.backend}", flush=True)
        result = {"video": str(video), "sha256": sha256(video), **count(video, backend=args.backend, crop=args.crop)}
        results.append(result)
        print(f"frame flips video={video.parent.name} rendered_frames={result['rendered_frames']} rendered_fps={result['rendered_fps']:.1f} flips={result['flips']} "
              f"flips_per_s={result['flips_per_s']:.2f} change_median={result['change_fraction_median']:.4f} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    atomic_json(args.out, {"schema": "observatory-frame-flips-v1", "utc": datetime.now(UTC).isoformat(), "source_sha256": sha256(Path(__file__)), "backend": args.backend, "recordings": results})
    print(f"frame flips out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
