#!/usr/bin/env python3
"""Read the simulation clock a screen recording shows: the clock line is decoded alone on the GPU, every capture frame where it changes is kept, and its digits, which sit in fixed cells, are matched against templates built from samples read by eye, giving the simulation time at each change with each digit's match margin; the read must reproduce every labelled sample and run forward."""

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


def knob(name: str, default):
    return type(default)(os.environ.get(name, default))


def seconds(text: str) -> float:
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--config", type=Path, required=True, help="the clock line's box, its digit cells and the labelled samples")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in this process; run inside a GPU allocation")
    device = torch.device("cuda")
    spec = json.loads(args.config.read_text())
    x, y, w, h = spec["line_box_px"]
    cells = spec["digit_cells_px"]
    order = ["H1", "H2", "M1", "M2", "S1", "S2", "m1", "m2", "m3"]
    level, share = knob("CLOCK_PIXEL_LEVEL", 40), knob("CLOCK_CHANGED_FRACTION", 0.005)
    fps = float(json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate", "-of", "json", str(args.capture)], capture_output=True, text=True, check=True).stdout)["streams"][0]["avg_frame_rate"].split("/")[0])
    print(f"[CLOCK start] capture={args.capture} line_box={spec['line_box_px']} fps={fps} labels={len(spec['labels'])} device={torch.cuda.get_device_name(device)}", flush=True)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", str(args.capture), "-vf", f"crop={w}:{h}:{x}:{y},format=gray", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    lines, changed, previous, index = [], [], None, 0
    while True:
        raw = proc.stdout.read(w * h)
        if len(raw) < w * h:
            break
        line = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device).view(h, w).float()
        lines.append(line)
        if previous is None or float(((line - previous).abs() > level).float().mean()) > share:
            changed.append(index)
        previous, index = line, index + 1
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg decode of {args.capture} exited {proc.returncode}")
    stack = torch.stack(lines)
    print(f"[CLOCK scan] capture_frames={index} clock_changes={len(changed)} elapsed_s={time.perf_counter() - started:.0f}", flush=True)

    def cell_crops(frames: torch.Tensor) -> torch.Tensor:
        return torch.stack([frames[:, :, cells[c][0] : cells[c][1]] for c in order], dim=1)

    # templates: every digit cell of every labelled sample, averaged per digit
    label_frames = [int(round(row["capture_s"] * fps)) for row in spec["labels"]]
    label_digits = [row["utc"].replace(":", "").replace(".", "") for row in spec["labels"]]
    crops = cell_crops(stack[label_frames])
    sums, counts = torch.zeros(10, *crops.shape[2:], device=device), torch.zeros(10, device=device)
    for i, digits in enumerate(label_digits):
        for j, ch in enumerate(digits):
            sums[int(ch)] += crops[i, j]
            counts[int(ch)] += 1
    if bool((counts == 0).any()):
        raise SystemExit(f"the labelled samples lack digits {[d for d in range(10) if counts[d] == 0]}; label a sample showing them")
    templates = sums / counts[:, None, None]

    def read(frames: list[int]) -> tuple[list[str], np.ndarray]:
        c = cell_crops(stack[frames])
        d = ((c[:, :, None] - templates[None, None]) ** 2).mean(dim=(-1, -2))
        best = d.argmin(dim=-1)
        top2 = d.topk(2, dim=-1, largest=False).values
        margin = (top2[..., 1] - top2[..., 0]) / top2[..., 1].clamp_min(1e-6)
        texts = ["".join(str(int(v)) for v in row) for row in best.cpu()]
        return [f"{t[0:2]}:{t[2:4]}:{t[4:6]}.{t[6:9]}" for t in texts], margin.min(dim=-1).values.cpu().numpy()

    check, _ = read(label_frames)
    wrong = [(row["capture_s"], row["utc"], got) for row, got in zip(spec["labels"], check, strict=True) if got != row["utc"]]
    if wrong:
        raise SystemExit(f"the reader does not reproduce {len(wrong)} labelled samples: {wrong}")
    texts, margins = read(changed)
    sim = np.array([seconds(t) for t in texts])
    steps = np.diff(sim)
    backwards = np.flatnonzero(steps < 0)
    floor = knob("CLOCK_MIN_MARGIN", 0.2)
    weak = np.flatnonzero(margins < floor)
    rounded = np.round(steps, 3)
    values, counts_s = np.unique(rounded, return_counts=True)
    common = sorted(zip(counts_s.tolist(), values.tolist(), strict=True), reverse=True)[:8]
    print(f"[CLOCK read] changes={len(changed)} first={texts[0]} last={texts[-1]} backwards={len(backwards)} weak_margins={len(weak)} min_margin={margins.min():.3f} step_median_s={np.median(steps):.3f} common_steps={common}", flush=True)
    if len(backwards):
        raise SystemExit(f"the read clock runs backwards at {[(changed[i + 1] / fps, texts[i], texts[i + 1]) for i in backwards[:10]]}")
    digest = hashlib.sha256()
    with args.capture.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    record = {"schema": "brief-demo-clock-read-v1", "utc": datetime.now(UTC).isoformat(timespec="seconds"), "capture": str(args.capture), "capture_sha256": digest.hexdigest(), "fps": fps, "config": str(args.config),
              "capture_frames": index, "rule": {"pixel_level": level, "changed_fraction": share, "min_margin": floor}, "labels_reproduced": len(spec["labels"]), "weak_margin_changes": [int(changed[i]) for i in weak],
              "common_steps_s": common, "rows": [{"capture_index": int(i), "capture_s": round(i / fps, 4), "utc": t, "sim_s": round(float(s), 3), "margin": round(float(m), 4)} for i, t, s, m in zip(changed, texts, sim, margins, strict=True)],
              "elapsed_s": time.perf_counter() - started}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"[CLOCK done] out={args.out} rows={len(changed)} elapsed_s={record['elapsed_s']:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
