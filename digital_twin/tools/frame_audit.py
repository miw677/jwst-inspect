#!/usr/bin/env python
"""Read the frames of floodlight_attribution_v1 runs from their raw buffers: the spacecraft in each delivered and unclipped frame, matched arm pairs, and agreement with a golden set.

The attribution notebook reports each arm against its reference arm. This reads the same buffers again on the granted
device and adds what a production-settings decision needs: arm pairs at matched sample counts, the gamma-encoded eight-bit
frame a consumer receives, the encoding each capture recorded, and the reference frames against the release's golden set.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from programs.capture_suite import classify_rgb_encoding  # noqa: E402

try:
    import cupy as xp  # device arrays for per-pixel statistics
except ImportError:  # pragma: no cover
    xp = None

# Rec. 709 luma weights, the same the attribution notebook reads luma with
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
# a view is reported as mostly black when at least this share of its spacecraft pixels is exactly zero in the delivered frame
BLACK_SHARE = float(os.environ.get("DT_AUDIT_BLACK_SHARE", "0.75"))
# semantic classes that are not the spacecraft
BACKGROUND_CLASSES = tuple(c for c in os.environ.get("DT_AUDIT_BACKGROUND_CLASSES", "BACKGROUND,UNLABELLED").split(",") if c)


def srgb(x):
    """The sRGB transfer function on linear values in 0 to 1."""
    return xp.where(x <= 0.0031308, 12.92 * x, 1.055 * xp.clip(x, 0, None) ** (1 / 2.4) - 0.055)


def load(path: Path):
    """A buffer's colour channels on the device as float32."""
    return xp.asarray(np.load(path)[..., :3].astype(np.float32))


def subject(folder: Path, stem: str):
    """Labelled, finite-depth pixels of one view, rebuilt from its semantic ids and labels."""
    semantic = xp.asarray(np.load(folder / f"{stem}__semantic_segmentation.npy").astype(np.int64))
    depth = xp.asarray(np.load(folder / f"{stem}__distance_to_camera.npy").astype(np.float32))
    labels = json.loads((folder / f"{stem}.labels.json").read_text(encoding="utf-8"))["annotators"]["semantic_segmentation"]["idToLabels"]
    background = [int(i) for i, entry in labels.items() if entry.get("class", "") in BACKGROUND_CLASSES] or [-1]
    return ~xp.isin(semantic, xp.asarray(background)) & xp.isfinite(depth) & (depth > 0)


def frame_row(folder: Path, stem: str, mask) -> dict[str, Any]:
    """The spacecraft as the delivered eight-bit frame and the unclipped colour show it."""
    weights = xp.asarray(np.array(LUMA_WEIGHTS, dtype=np.float32))
    rgb = load(folder / f"{stem}__rgb.npy")
    luma = (rgb / 255) @ weights
    zero_share = float((rgb[mask].max(axis=-1) == 0).mean())
    row = {"subject_fraction": float(mask.mean()), "delivered_mean_x255": float(luma[mask].mean() * 255), "delivered_zero_share": zero_share,
           "mostly_black": zero_share >= BLACK_SHARE, "delivered_ge10_share": float((luma[mask] >= 10 / 255).mean())}
    hdr_path = folder / f"{stem}__HdrColor.npy"
    if hdr_path.is_file():
        hdr = load(hdr_path)
        row |= {"hdr_mean": float((hdr @ weights)[mask].mean()), "rgb_minus_srgb_hdr_x255": float(xp.abs(rgb - xp.round(srgb(xp.clip(hdr, 0, 1)) * 255))[mask].mean())}
    sidecar = json.loads((folder / f"{stem}.sidecar.json").read_text(encoding="utf-8"))
    row["rgb_encoding"] = (sidecar.get("rgb_encoding") or {}).get("encoding", "not recorded")
    if hdr_path.is_file():
        # the capture's lit-pixel classifier on the stored buffers, so frames recorded before it are judged the same way
        judged = classify_rgb_encoding(rgb, hdr, (sidecar.get("exposure") or {}).get("tonemap_op_name", ""), xp=xp)
        row |= {"rgb_encoding_lit": judged["encoding"], "rgb_encoding_lit_share": judged["lit_share"], "rgb_encoding_lit_reason": judged["reason"]}
    return row


def audit(run: Path, golden: Path | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every launch and view of one attribution run, and its matched arm pairs."""
    renders = run / "renders"
    launches = sorted(p.name for p in renders.iterdir() if p.is_dir() and p.name != "warmup")
    reference = renders / "reference__lights_off"
    stems = sorted(p.name[: -len(".sidecar.json")] for p in reference.glob("*.sidecar.json"))
    frames = []
    for stem in stems:
        view = stem.split("__", 1)[1]
        mask = subject(reference, stem)
        for launch in launches:
            own = subject(renders / launch, stem)
            frames.append({"run": run.name, "launch": launch, "view": view, "mask_matches_reference": bool((own == mask).all()), **frame_row(renders / launch, stem, mask)})
        if golden is not None and (golden / f"{view}__rgb.npy").is_file():
            gold = load(golden / f"{view}__rgb.npy")
            frames.append({"run": run.name, "launch": "golden", "view": view, "mask_matches_reference": True, **frame_row(golden, view, subject(golden, view)),
                           "reference_minus_golden_x255": float(xp.abs(load(reference / f"{stem}__rgb.npy") - gold).mean())})
    by = {(r["launch"], r["view"]): r for r in frames}
    arms = sorted({launch.rsplit("__lights_", 1)[0] for launch in launches if launch.endswith("__lights_off")})
    pairs = []
    for numerator in arms:
        for denominator in arms:
            if numerator == denominator:
                continue
            for stem in stems:
                view = stem.split("__", 1)[1]
                top, bottom = by.get((f"{numerator}__lights_off", view), {}), by.get((f"{denominator}__lights_off", view), {})
                if "hdr_mean" in top and "hdr_mean" in bottom and bottom["hdr_mean"] > 0:
                    pairs.append({"run": run.name, "numerator": numerator, "denominator": denominator, "view": view, "hdr_ratio_minus_1": top["hdr_mean"] / bottom["hdr_mean"] - 1,
                                  "denominator_hdr_mean": bottom["hdr_mean"], "delivered_mean_x255": top["delivered_mean_x255"], "denominator_delivered_mean_x255": bottom["delivered_mean_x255"]})
    return frames, pairs


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, action="append", required=True, help="an attribution run directory (outputs/runs/<run>), repeatable")
    parser.add_argument("--golden", type=Path, action="append", default=[], help="the golden renders directory for the run in the same position, or 'none'")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if xp is None:
        raise RuntimeError("cupy is absent; the per-pixel reading belongs on the granted device")
    goldens = [None if str(g) == "none" else g for g in args.golden] + [None] * (len(args.run) - len(args.golden))
    started = time.perf_counter()
    print(f"[AUDIT start] runs={len(args.run)} device={xp.cuda.runtime.getDeviceProperties(0)['name'].decode()} black_share={BLACK_SHARE} out={args.out}", flush=True)
    frames, pairs = [], []
    for run, golden in zip(args.run, goldens, strict=True):
        f, p = audit(run, golden)
        frames += f
        pairs += p
        encodings = collections.Counter(r["rgb_encoding"] for r in f if r["launch"] != "golden")
        black = collections.Counter(r["launch"] for r in f if r["mostly_black"])
        lit = collections.Counter(r.get("rgb_encoding_lit", "no HdrColor") for r in f if r["launch"] != "golden")
        print(f"[AUDIT run] run={run.name} frames={len(f)} pairs={len(p)} masks_match={all(r['mask_matches_reference'] for r in f)} encodings={dict(encodings)} lit_pixel_encodings={dict(lit)} mostly_black_by_launch={dict(black)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "frames.csv", frames)
    write(args.out / "pairs.csv", pairs)
    print(f"[AUDIT done] frames={len(frames)} pairs={len(pairs)} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
