#!/usr/bin/env python3
"""Measure how evenly a film moves: the mean absolute change of a region between consecutive frames, decoded and reduced on the GPU, and from it the stalls (a frame that repeats while its neighbours move), the jumps (a step several times its neighbourhood's), and the frame-to-frame unevenness of motion, written as a sidecar with the per-frame series."""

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
import torch
import torch.nn.functional as F


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def probe(path: Path) -> dict:
    out = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate", "-show_entries", "format=duration", "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)
    s = out["streams"][0]
    num, den = (int(v) for v in s["avg_frame_rate"].split("/"))
    return {"width": int(s["width"]), "height": int(s["height"]), "fps": num / den, "duration_s": float(out["format"]["duration"])}


def steps(path: Path, region: list[int], scale: int, device: torch.device):
    """Per consecutive frame pair, the mean absolute grey change of the region at a reduced size, in grey levels."""
    x, y, w, h = region
    sw, sh = w // scale, h // scale
    command = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", str(path), "-vf", f"crop={w}:{h}:{x}:{y},scale={sw}:{sh}:flags=area,format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=sw * sh * 64)
    previous, out = None, []
    while True:
        raw = proc.stdout.read(sw * sh)
        if len(raw) < sw * sh:
            break
        frame = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device).view(sh, sw).float()
        if previous is not None:
            out.append(float((frame - previous).abs().mean()))
        previous = frame
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg decode of {path} exited {proc.returncode}")
    return np.array(out)


def flow_steps(path: Path, region: list[int], device: torch.device):
    """Per consecutive frame pair, how far the region's textured content moves, in full-size pixels: RAFT flow at a reduced size, its magnitude taken at the given percentile over pixels with an edge, where flow is defined."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from smooth_recording import Flow

    x, y, w, h = region
    flow = Flow(device, knob("SMOOTHNESS_FLOW_SCALE", 0.5), knob("SMOOTHNESS_FLOW_ITERATIONS", 12))
    edge_level, percentile = knob("SMOOTHNESS_EDGE_LEVEL", 0.04), knob("SMOOTHNESS_FLOW_PERCENTILE", 75.0)
    command = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", str(path), "-vf", f"crop={w}:{h}:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=w * h * 12)
    previous, out, count = None, [], 0
    while True:
        raw = proc.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        frame = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device).view(h, w, 3).permute(2, 0, 1)[None].float() / 255.0
        if previous is not None:
            f01, _ = flow.pair(previous, frame)
            grey = previous.mean(dim=1, keepdim=True)
            edges = (grey[..., 1:, 1:] - grey[..., :-1, 1:]).abs() + (grey[..., 1:, 1:] - grey[..., 1:, :-1]).abs() > edge_level
            magnitude = f01.norm(dim=1, keepdim=True)[..., 1:, 1:][edges]
            out.append(float(torch.quantile(magnitude.float(), percentile / 100.0)) if magnitude.numel() else 0.0)
        previous, count = frame, count + 1
        if count % 900 == 0:
            print(f"[SMOOTHNESS flow] frames={count}", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg decode of {path} exited {proc.returncode}")
    return np.array(out)


def metrics(d: np.ndarray, fps: float) -> dict:
    """Stalls, jumps and unevenness of a per-frame change series against its local median."""
    window, still, jump = knob("SMOOTHNESS_WINDOW", 9), knob("SMOOTHNESS_STILL_LEVEL", 0.05), knob("SMOOTHNESS_JUMP_RATIO", 3.0)
    tensor = torch.tensor(d)[None, None]
    local = F.pad(tensor, (window // 2, window // 2), mode="replicate").unfold(-1, window, 1).median(dim=-1).values[0, 0].numpy()
    moving = local > still
    stalls = moving & (d <= still)
    jumps = moving & (d > jump * local)
    uneven = np.abs(d - local)[moving] / local[moving]
    return {"frames": int(len(d) + 1), "fps": fps, "moving_share": float(moving.mean()), "stalls": int(stalls.sum()), "stall_times_s": [round(float(i + 1) / fps, 2) for i in np.flatnonzero(stalls)[:200]],
            "jumps": int(jumps.sum()), "jump_times_s": [round(float(i + 1) / fps, 2) for i in np.flatnonzero(jumps)[:200]], "unevenness_median": float(np.median(uneven)) if uneven.size else 0.0,
            "unevenness_p90": float(np.percentile(uneven, 90)) if uneven.size else 0.0, "step_median": float(np.median(d)), "window": window, "still_level": still, "jump_ratio": jump}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("film", type=Path)
    parser.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), required=True, help="the moving picture, the viewport")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--flow", action="store_true", help="measure motion by optical flow in pixels rather than by grey-level change")
    args = parser.parse_args()
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in this process; run inside a GPU allocation")
    device = torch.device("cuda")
    info = probe(args.film)
    scale = knob("SMOOTHNESS_SCALE", 4)
    print(f"[SMOOTHNESS start] film={args.film} {info['width']}x{info['height']} fps={info['fps']:.3f} duration_s={info['duration_s']:.1f} region={args.region} scale={scale} device={torch.cuda.get_device_name(device)}", flush=True)
    d = flow_steps(args.film, args.region, device) if args.flow else steps(args.film, args.region, scale, device)
    result = metrics(d, info["fps"])
    digest = hashlib.sha256()
    with args.film.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    record = {"schema": "brief-film-smoothness-v1", "utc": datetime.now(UTC).isoformat(timespec="seconds"), "film": str(args.film), "sha256": digest.hexdigest(), **info, "region": args.region, "scale": scale, "measure": "optical flow pixels (RAFT)" if args.flow else "mean absolute grey change",
              "metrics": result, "series": [round(float(v), 4) for v in d], "elapsed_s": time.perf_counter() - started}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record) + "\n")
    print(f"[SMOOTHNESS done] frames={result['frames']} stalls={result['stalls']} jumps={result['jumps']} unevenness_median={result['unevenness_median']:.3f} p90={result['unevenness_p90']:.3f} step_median={result['step_median']:.3f} elapsed_s={record['elapsed_s']:.0f} out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
