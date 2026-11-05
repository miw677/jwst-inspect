"""Read-only comparison of two advanced Factory dataset directories.

Separates run identity, ordering and source-path differences from changes in
scientific arrays. This diagnoses a run pair; it does not replace release gates.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


CHANNELS = (
    "frame", "counterfactual_pair", "bbox", "refined_bbox",
    "segmentation_classes", "depth_statistics", "depth",
    "semantic_segmentation", "rgb_rt", "rgb_pt",
)


def canonical_label(value):
    if not isinstance(value, str) or "," not in value:
        return value
    return ",".join(sorted(part.strip() for part in value.split(",")))


def canonical_labels(value):
    if isinstance(value, dict):
        return {key: canonical_labels(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonical_labels(item) for item in value]
    return canonical_label(value)


def comparable_json(channel, path):
    data = json.loads(path.read_text())
    if channel == "frame":
        data.get("experiment", {}).pop("run_id", None)
    elif channel == "counterfactual_pair":
        for renderer in ("realtime", "pathtraced"):
            record = data.get(renderer, {})
            if "rgb" in record:
                record["rgb"] = Path(record["rgb"]).name
    elif channel == "bbox":
        # Native bbox rows are an unordered collection. The annotator's
        # per-prim info contains process-specific IDs, so score it separately.
        return sorted(data.get("data", []))
    elif channel == "refined_bbox":
        data.pop("source_segmentation", None)
        data.pop("source_classes", None)
        data = canonical_labels(data)
        data["counts_by_class"] = {
            canonical_label(key): count
            for key, count in data.get("counts_by_class", {}).items()
        }
        data["classes_preserved"] = sorted(data.get("classes_preserved", []))
        # IDs are ordinal numbers assigned after sorting class names. A
        # changed token order can renumber identical boxes.
        for box in data.get("boxes", []):
            box.pop("bbox_id", None)
        data["boxes"] = sorted(data.get("boxes", []), key=lambda row: json.dumps(row, sort_keys=True))
    elif channel == "segmentation_classes":
        data = canonical_labels(data)
    return data


def rgb_difference(path_a, path_b):
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape)}
    delta = a - b
    mse = float(np.mean(delta.astype(np.float64) ** 2))
    result = {
        "mse": mse,
        "psnr_db": None if mse == 0 else float(20 * math.log10(255) - 10 * math.log10(mse)),
        "changed_pixel_fraction": float(np.mean(np.any(delta != 0, axis=2))),
        "mean_absolute_difference": float(np.mean(np.abs(delta))),
    }
    frame = path_a.stem.rsplit("_", 1)[-1]
    masks = [path.parent / f"semantic_segmentation_{frame}.png" for path in (path_a, path_b)]
    if all(path.is_file() for path in masks):
        alpha = [np.asarray(Image.open(path).convert("RGBA"))[:, :, 3] for path in masks]
        foreground = (alpha[0] != 0) | (alpha[1] != 0)
        if foreground.shape == delta.shape[:2] and foreground.any():
            foreground_delta = delta[foreground]
            foreground_mse = float(np.mean(foreground_delta.astype(np.float64) ** 2))
            result["foreground_fraction"] = float(foreground.mean())
            result["foreground_psnr_db"] = (
                None if foreground_mse == 0 else
                float(20 * math.log10(255) - 10 * math.log10(foreground_mse))
            )
            result["foreground_changed_pixel_fraction"] = float(
                np.mean(np.any(foreground_delta != 0, axis=1)))
    return result


def first_difference(a, b, path="$"):
    if type(a) is not type(b):
        return path, repr(a)[:160], repr(b)[:160]
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}.{key}", repr(a.get(key, "<missing>"))[:160], repr(b.get(key, "<missing>"))[:160]
            found = first_difference(a[key], b[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}.length", str(len(a)), str(len(b))
        for index, (left, right) in enumerate(zip(a, b)):
            found = first_difference(left, right, f"{path}[{index}]")
            if found:
                return found
        return None
    if a != b:
        return path, repr(a)[:160], repr(b)[:160]
    return None


def compare(run_a, run_b):
    summary = {}
    for channel in CHANNELS:
        suffixes = ("json",) if channel in {
            "frame", "counterfactual_pair", "bbox", "refined_bbox",
            "segmentation_classes", "depth_statistics",
        } else (("npy", "png") if channel == "depth" else ("png",))
        names_a = {
            path.name for suffix in suffixes
            for path in run_a.glob(f"{channel}_[0-9][0-9][0-9][0-9].{suffix}")
        }
        names_b = {
            path.name for suffix in suffixes
            for path in run_b.glob(f"{channel}_[0-9][0-9][0-9][0-9].{suffix}")
        }
        counts = Counter()
        counts["only_a"] = len(names_a - names_b)
        counts["only_b"] = len(names_b - names_a)
        rgb_details = []
        first_mismatch = None
        mismatch_detail = None
        for name in sorted(names_a & names_b):
            a, b = run_a / name, run_b / name
            same_bytes = a.read_bytes() == b.read_bytes()
            counts["byte_same" if same_bytes else "byte_diff"] += 1
            if channel in {"rgb_rt", "rgb_pt"}:
                if not same_bytes:
                    rgb_details.append(rgb_difference(a, b))
                continue
            if name.endswith(".json"):
                left, right = comparable_json(channel, a), comparable_json(channel, b)
                same_payload = left == right
            else:
                same_payload = same_bytes
            counts["payload_same" if same_payload else "payload_diff"] += 1
            if not same_payload and first_mismatch is None:
                first_mismatch = name
                if name.endswith(".json"):
                    mismatch_detail = first_difference(left, right)
        entry = dict(counts)
        if first_mismatch:
            entry["first_payload_mismatch"] = first_mismatch
            if mismatch_detail:
                entry["first_difference"] = mismatch_detail
        if rgb_details:
            scored = [item for item in rgb_details if "mse" in item]
            if scored:
                psnr_values = [item["psnr_db"] for item in scored if item["psnr_db"] is not None]
                entry["rgb_difference"] = {
                    "min_psnr_db": min(psnr_values) if psnr_values else None,
                    "max_changed_pixel_fraction": max(item["changed_pixel_fraction"] for item in scored),
                    "max_mean_absolute_difference": max(item["mean_absolute_difference"] for item in scored),
                }
                foreground_scores = [item for item in scored if "foreground_fraction" in item]
                if foreground_scores:
                    entry["rgb_difference"]["min_foreground_psnr_db"] = min(
                        item["foreground_psnr_db"] for item in foreground_scores
                        if item["foreground_psnr_db"] is not None
                    ) if any(item["foreground_psnr_db"] is not None for item in foreground_scores) else None
                    entry["rgb_difference"]["max_foreground_changed_pixel_fraction"] = max(
                        item["foreground_changed_pixel_fraction"] for item in foreground_scores)
        summary[channel] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    args = parser.parse_args()
    if not args.run_a.is_dir() or not args.run_b.is_dir():
        parser.error("both arguments must be dataset directories")
    print(json.dumps(compare(args.run_a, args.run_b), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
