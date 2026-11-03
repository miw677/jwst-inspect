"""Check the extracted networks and our scoring path against Group 2's job 22900 on the same Option B captures.

Job 22900 (records/g2_flight_captures_optionB_22900/flight_eval/per_capture_stats.npz) holds stats[key, capture,
class, (TP, FP, FN)] for keys tier{1,2}_seed{k}_{rt,pt} (tier1 = UNet, tier2 = DeepLabV3-R50) over 1100 verified
Option B captures named by capture_id. This runs the same six originals under input mode g2_squash (1920x1080 PIL
resize, fp32 (exact on the CPU, the default device; TF32 on a GPU), logits upsampled to the native label, GT 255 ignored) on the first --captures of them that the
dataset holds and compares TP/FP/FN counts. 22900 ran on CUDA, where near-ties can flip a few pixels, and one flipped
pixel moves a 90-pixel antenna's IoU by about 0.01, so the check counts pixels instead of comparing per-capture IoU:
  per capture  sum over classes of |dTP| + |dFP| + |dFN| <= PIXEL_TOLERANCE x the capture's valid pixels;
  pooled       per key (model x renderer) over the checked captures, the 8-class mean IoU within POOLED_TOLERANCE.
A wrong resize filter, class map or ignore rule moves thousands of pixels per frame and fails both. The report also
gives the exact-match rate and the largest per-capture |dIoU| for reference. It validates the extraction and the
scorer only; nothing is selected on Option B. The full GPU run (score --eval-set optionb --models a0_original) must
then reproduce 22900's table to 3 decimals.

Usage from the package root:
    python -m G2_benchmark.eval.check_22900 --stats <22900>/flight_eval/per_capture_stats.npz --dataset <dataset> \
        --captures 20 --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from G2_benchmark.dataset.tables import read_dataset, roots
from G2_benchmark.eval.score import a0_specs, score_frames
from G2_benchmark.models.taxonomy import class_table


PIXEL_TOLERANCE = 1e-4          # per capture: count differences as a fraction of its valid pixels
POOLED_TOLERANCE = 1e-3         # per key: pooled 8-class mean IoU over the checked captures
TIERS = {"unet": "tier1", "deeplabv3_r50": "tier2"}
RENDERERS = ("rt", "pt")


def tp_fp_fn(confusion: np.ndarray) -> np.ndarray:
    """(10, 3) TP, FP, FN per class of one 10x10 confusion (rows truth), 22900's stats layout."""
    tp = np.diag(confusion)
    return np.stack([tp, confusion.sum(0) - tp, confusion.sum(1) - tp], axis=1).astype(np.int64)


def compare_stats(ours: np.ndarray, theirs: np.ndarray) -> dict:
    """One capture: our 10x10 confusion against 22900's (10, 3) TP/FP/FN row.

    Returns exact, count_delta (sum of |dTP| + |dFP| + |dFN| over classes), valid_px (our confusion's pixels) and
    max_abs_iou_delta (over classes with a union on either side).
    """
    mine, theirs = tp_fp_fn(ours), np.asarray(theirs, dtype=np.int64)
    deltas = []
    for (a_tp, a_fp, a_fn), (b_tp, b_fp, b_fn) in zip(mine, theirs):
        a_union, b_union = a_tp + a_fp + a_fn, b_tp + b_fp + b_fn
        if a_union or b_union:
            deltas.append(abs((a_tp / a_union if a_union else 0.0) - (b_tp / b_union if b_union else 0.0)))
    return {"exact": bool(np.array_equal(mine, theirs)), "count_delta": int(np.abs(mine - theirs).sum()),
            "valid_px": int(ours.sum()), "max_abs_iou_delta": float(max(deltas, default=0.0))}


def pooled_mean_iou(stats: np.ndarray, scored_ids) -> float | None:
    """8-class mean IoU of summed (..., 10, 3) TP/FP/FN rows, skipping zero unions as metrics.summarize does."""
    total = np.asarray(stats, dtype=np.int64).reshape(-1, *np.shape(stats)[-2:]).sum(0)
    union = total.sum(1)
    ious = [total[c, 0] / union[c] for c in scored_ids if union[c] > 0]
    return float(np.mean(ious)) if ious else None


def main(argv=None) -> int:
    """Score the first --captures matched captures and print the comparison; exit 1 outside the tolerances."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stats", type=Path, required=True, help="job 22900 per_capture_stats.npz")
    parser.add_argument("--dataset", type=Path, required=True, help="dataset with the optionb eval set")
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    archive = np.load(args.stats, allow_pickle=False)
    keys, captures = [str(key) for key in archive["keys"]], [str(capture) for capture in archive["captures"]]
    stats = archive["stats"]
    rows, meta = read_dataset(args.dataset)
    table = class_table(meta["classes"])
    by_capture = {(row["capture_id"], row["renderer"]): row for row in rows
                  if row["eval_set"] == "optionb" and row["renderer"] in RENDERERS}
    chosen = [capture for capture in captures if all((capture, r) in by_capture for r in RENDERERS)][:args.captures]
    if not chosen:
        raise SystemExit("No 22900 capture is in the dataset's optionb eval set")
    eval_rows = [by_capture[(capture, renderer)] for capture in chosen for renderer in RENDERERS]
    specs = a0_specs(Path(meta["roots"]["g2"]), modes=("g2_squash",))
    results = score_frames(specs, eval_rows, roots(meta), args.device, table=table, workers=args.workers)
    report = {"captures": len(chosen), "comparisons": 0, "exact": 0, "max_count_delta_frac": 0.0,
              "max_abs_iou_delta": 0.0, "pixel_tolerance": PIXEL_TOLERANCE, "pooled_tolerance": POOLED_TOLERANCE,
              "failures": [], "pooled": {}, "gt_inspector_px": 0}
    pooled = {}
    for result in results:
        if result["scope"] != "own":
            continue
        spec, row = specs[result["spec"]], eval_rows[result["row"]]
        kind, seed = spec.kind, spec.variant.rsplit("_s", 1)[1]
        key = f"{TIERS[kind]}_seed{seed}_{row['renderer']}"
        theirs = stats[keys.index(key), captures.index(row["capture_id"])]
        check = compare_stats(result["matrix"], theirs)
        fraction = check["count_delta"] / max(1, check["valid_px"])
        report["comparisons"] += 1
        report["exact"] += check["exact"]
        report["max_count_delta_frac"] = max(report["max_count_delta_frac"], fraction)
        report["max_abs_iou_delta"] = max(report["max_abs_iou_delta"], check["max_abs_iou_delta"])
        report["gt_inspector_px"] += int(row.get("gt_px_inspector") or 0)
        pooled.setdefault(key, ([], []))[0].append(tp_fp_fn(result["matrix"]))
        pooled[key][1].append(np.asarray(theirs, dtype=np.int64))
        if fraction > PIXEL_TOLERANCE:
            report["failures"].append({"capture_id": row["capture_id"], "renderer": row["renderer"],
                                       "model": spec.model_id, "count_delta_frac": fraction, **check})
    for key, (mine, theirs) in sorted(pooled.items()):
        ours_mean, their_mean = (pooled_mean_iou(np.stack(side), table["scored_ids"]) for side in (mine, theirs))
        delta = None if ours_mean is None or their_mean is None else abs(ours_mean - their_mean)
        report["pooled"][key] = {"ours": ours_mean, "22900": their_mean, "abs_delta": delta}
        if delta is None or delta > POOLED_TOLERANCE:
            report["failures"].append({"pooled_key": key, **report["pooled"][key]})
    report["exact_rate"] = report["exact"] / max(1, report["comparisons"])
    report["passed"] = not report["failures"] and report["gt_inspector_px"] == 0
    print(json.dumps(report, indent=1), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
