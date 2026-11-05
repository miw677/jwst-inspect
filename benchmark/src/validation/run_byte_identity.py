"""Compare two Factory dataset runs file-by-file, per channel, for G2-02.

Tier 1 channels are deterministic: exact sha256 match. Tier 2 channels are
RGB or derived from RGB on a stochastic renderer: scored by similarity
tolerance instead. Excluded channels are reported but don't count toward
the gate. Tiering confirmed by Arturo, decisions.md 2026-09-03.
"""
import argparse  # CLI for two run directories and an output report path
import hashlib  # sha256 per file, the same algorithm experiment.py already uses for inputs
import json  # write the machine-readable report, read bbox files
import os  # tolerance knobs, chunk size knob
import re  # split a filename into channel + frame index
import sys  # exit codes
import time  # elapsed timing print
from collections import defaultdict  # per-channel tallies
from pathlib import Path  # filesystem paths

import numpy as np  # PSNR/pixel-diff on RGB, IoU on bbox rows
from PIL import Image  # decode PNG channels for similarity scoring

CHANNEL_PATTERN = re.compile(r"^(?P<channel>[a-z_]+?)_(?P<frame>\d+)\.(?P<ext>[a-z0-9]+)$")

CHUNK_BYTES = int(os.environ.get("BYTE_IDENTITY_CHUNK_BYTES", str(1024 * 1024)))

# Exact match required.
TIER1_CHANNELS = frozenset(
    {"depth", "depth_preview", "depth_statistics", "segmentation_classes", "semantic_segmentation"}
)

# Similarity tolerance instead of exact match. Thresholds are knobs so they
# can be tuned without editing source. Defaults are the measured baseline
# (2026-09-02) plus headroom.
TIER2_CHANNELS = frozenset({"rgb_rt", "rgb_pt", "refined_bbox"})
RGB_PSNR_MIN_DB = float(os.environ.get("BYTE_IDENTITY_RGB_PSNR_MIN_DB", "30.0"))
RGB_MAX_PIXEL_DIFF_FRACTION = float(os.environ.get("BYTE_IDENTITY_RGB_MAX_PIXEL_DIFF_FRACTION", "0.05"))
BBOX_IOU_MIN = float(os.environ.get("BYTE_IDENTITY_BBOX_IOU_MIN", "0.90"))

# Reported but don't count toward the gate. native bbox is here because it's
# computed live by the renderer each frame (unstable), unlike refined_bbox,
# which is computed after the fact from an already-stable saved image.
# Arturo-confirmed, decisions.md 2026-09-03.
EXCLUDED_CHANNELS = frozenset({"bbox", "bbox_preview", "refined_bbox_preview", "counterfactual_pair", "frame"})


def sha256_file(path):
    """Return the hex sha256 digest of a file, read in fixed-size chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def channel_of(filename):
    """Return the channel name a dataset filename belongs to, or 'other' if unrecognized."""
    match = CHANNEL_PATTERN.match(filename)
    return match.group("channel") if match else "other"


def gate_tier(channel):
    """Return 'tier1', 'tier2', 'excluded', or 'ungated' for a channel name."""
    if channel in TIER1_CHANNELS:
        return "tier1"
    if channel in TIER2_CHANNELS:
        return "tier2"
    if channel in EXCLUDED_CHANNELS:
        return "excluded"
    return "ungated"


def rgb_similarity(path_a, path_b):
    """Compare two RGB PNGs by PSNR and pixel-diff fraction, alpha excluded."""
    arr_a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    arr_b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        return {"comparable": False, "reason": f"shape mismatch {arr_a.shape} vs {arr_b.shape}"}
    diff = arr_a - arr_b
    mse = float(np.mean(diff ** 2))
    psnr_db = float("inf") if mse == 0.0 else 20.0 * np.log10(255.0) - 10.0 * np.log10(mse)
    pixel_differs = np.any(diff != 0.0, axis=-1)
    pixel_diff_fraction = float(np.mean(pixel_differs))
    passed = (psnr_db > RGB_PSNR_MIN_DB) or (pixel_diff_fraction < RGB_MAX_PIXEL_DIFF_FRACTION)
    return {
        "comparable": True,
        "mse": mse,
        "psnr_db": psnr_db,
        "pixel_diff_fraction": pixel_diff_fraction,
        "passed": passed,
    }


def box_iou(box_a, box_b):
    """IoU of two [x_min, y_min, x_max, y_max] boxes."""
    x_min = max(box_a[0], box_b[0])
    y_min = max(box_a[1], box_b[1])
    x_max = min(box_a[2], box_b[2])
    y_max = min(box_a[3], box_b[3])
    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def extract_boxes(channel, data):
    """Return (class_key, [x_min, y_min, x_max, y_max]) pairs; bbox and refined_bbox use different JSON shapes."""
    if channel == "bbox":
        return [(row[0], row[1:5]) for row in data["data"]]
    if channel == "refined_bbox":
        return [(box["semantic_class"], [box["x_min"], box["y_min"], box["x_max"], box["y_max"]]) for box in data["boxes"]]
    raise ValueError(f"extract_boxes has no known shape for channel {channel!r}")


def bbox_similarity(channel, path_a, path_b):
    """Greedily pair boxes within each class by descending IoU; unmatched boxes score 0."""
    rows_a = extract_boxes(channel, json.load(open(path_a)))
    rows_b = extract_boxes(channel, json.load(open(path_b)))

    by_class_a, by_class_b = defaultdict(list), defaultdict(list)
    for class_key, box in rows_a:
        by_class_a[class_key].append(box)
    for class_key, box in rows_b:
        by_class_b[class_key].append(box)

    pair_ious = []
    for class_id in set(by_class_a) | set(by_class_b):
        remaining_a = list(by_class_a.get(class_id, []))
        remaining_b = list(by_class_b.get(class_id, []))
        while remaining_a and remaining_b:
            best = max(
                ((i, j, box_iou(a, b)) for i, a in enumerate(remaining_a) for j, b in enumerate(remaining_b)),
                key=lambda t: t[2],
            )
            i, j, iou = best
            pair_ious.append(iou)
            del remaining_a[i]
            del remaining_b[j]
        pair_ious.extend([0.0] * (len(remaining_a) + len(remaining_b)))

    mean_iou = float(np.mean(pair_ious)) if pair_ious else 1.0
    return {
        "comparable": True,
        "box_count_a": len(rows_a),
        "box_count_b": len(rows_b),
        "mean_iou": mean_iou,
        "passed": mean_iou >= BBOX_IOU_MIN,
    }


def compare_pair(channel, path_a, path_b):
    """Score one file pair against its channel's gate: exact match for tier1, tolerance for tier2."""
    hash_a, hash_b = sha256_file(path_a), sha256_file(path_b)
    bit_identical = hash_a == hash_b
    tier = gate_tier(channel)

    if tier == "tier1" or tier in ("excluded", "ungated"):
        return {"tier": tier, "bit_identical": bit_identical, "gate_passed": bit_identical}

    if bit_identical:
        return {"tier": tier, "bit_identical": True, "gate_passed": True}

    if channel in ("rgb_rt", "rgb_pt"):
        detail = rgb_similarity(path_a, path_b)
    else:
        detail = bbox_similarity(channel, path_a, path_b)
    return {"tier": tier, "bit_identical": False, "gate_passed": bool(detail.get("passed", False)), **detail}


def compare_runs(run_a, run_b):
    """Score every common file in two run directories, tallying gate pass/fail per channel."""
    files_a = {p.name: p for p in run_a.iterdir() if p.is_file()}
    files_b = {p.name: p for p in run_b.iterdir() if p.is_file()}

    common = sorted(set(files_a) & set(files_b))
    only_a = sorted(set(files_a) - set(files_b))
    only_b = sorted(set(files_b) - set(files_a))

    per_channel = defaultdict(
        lambda: {"match": 0, "mismatch": 0, "bit_identical": 0, "mismatched_files": [], "tier": None}
    )

    for name in common:
        channel = channel_of(name)
        result = compare_pair(channel, files_a[name], files_b[name])
        per_channel[channel]["tier"] = result["tier"]
        if result["bit_identical"]:
            per_channel[channel]["bit_identical"] += 1
        if result["gate_passed"]:
            per_channel[channel]["match"] += 1
        else:
            per_channel[channel]["mismatch"] += 1
            per_channel[channel]["mismatched_files"].append({"name": name, **{k: v for k, v in result.items() if k not in ("tier", "gate_passed")}})

    return dict(per_channel), only_a, only_b, common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path, help="first run's dataset/ directory")
    parser.add_argument("run_b", type=Path, help="second run's dataset/ directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="path to write the JSON report (default: print only)",
    )
    args = parser.parse_args()

    print(
        f"[byte-identity] comparing run_a={args.run_a} run_b={args.run_b} "
        f"chunk_bytes={CHUNK_BYTES} rgb_psnr_min_db={RGB_PSNR_MIN_DB} "
        f"rgb_max_pixel_diff_fraction={RGB_MAX_PIXEL_DIFF_FRACTION} bbox_iou_min={BBOX_IOU_MIN}"
    )

    if not args.run_a.is_dir():
        raise FileNotFoundError(f"run_a is not a directory: {args.run_a}")
    if not args.run_b.is_dir():
        raise FileNotFoundError(f"run_b is not a directory: {args.run_b}")

    start = time.monotonic()
    per_channel, only_a, only_b, common = compare_runs(args.run_a, args.run_b)
    elapsed = time.monotonic() - start

    gated = {ch: c for ch, c in per_channel.items() if gate_tier(ch) in ("tier1", "tier2")}
    total_gate_match = sum(c["match"] for c in gated.values())
    total_gate_files = sum(c["match"] + c["mismatch"] for c in gated.values())
    gate_rate = total_gate_match / total_gate_files if total_gate_files else 0.0

    total_files = sum(c["match"] + c["mismatch"] for c in per_channel.values())

    print(
        f"[byte-identity] scored {total_files} common files in {elapsed:.2f}s, "
        f"{len(only_a)} only in run_a, {len(only_b)} only in run_b"
    )
    print(
        f"[byte-identity] gate (tier1+tier2, excludes preview/summary channels): "
        f"{total_gate_match}/{total_gate_files} pass ({gate_rate:.1%})"
    )

    for channel in sorted(per_channel):
        counts = per_channel[channel]
        channel_total = counts["match"] + counts["mismatch"]
        channel_rate = counts["match"] / channel_total if channel_total else 0.0
        print(
            f"[byte-identity]   {channel} [{counts['tier']}]: {counts['match']}/{channel_total} "
            f"({channel_rate:.1%})"
        )

    report = {
        "run_a": str(args.run_a),
        "run_b": str(args.run_b),
        "elapsed_seconds": elapsed,
        "thresholds": {
            "rgb_psnr_min_db": RGB_PSNR_MIN_DB,
            "rgb_max_pixel_diff_fraction": RGB_MAX_PIXEL_DIFF_FRACTION,
            "bbox_iou_min": BBOX_IOU_MIN,
        },
        "total_files_compared": total_files,
        "total_bit_identical": sum(c["bit_identical"] for c in per_channel.values()),
        "gate_files_compared": total_gate_files,
        "gate_passed": total_gate_match,
        "overall_match_rate": gate_rate,
        "only_in_run_a": only_a,
        "only_in_run_b": only_b,
        "per_channel": per_channel,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.out.with_suffix(args.out.suffix + ".tmp")
        with open(tmp_path, "w") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        tmp_path.replace(args.out)
        print(f"[byte-identity] report written to {args.out}")

    if only_a or only_b:
        print(
            f"[byte-identity] warning: run directories are not a matched pair "
            f"({len(only_a)} + {len(only_b)} filename mismatches)",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
