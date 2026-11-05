"""Card 3.2: the frames where a model's prediction and the truth disagree, by part, renderer and viewing angle, as a
folder Group 2 can read (Group 3, 2026-11-04).

Input: our scorer's per_frame.csv for one model on the Option B captures (one row per frame and renderer, with the
truth, predicted, true-positive, false-positive and false-negative pixel counts and the IoU per family, the frame's
rgb_path and gt_path, its pred_path relative to the scorer's folder, flight, step and range), plus each flight's
telemetry.csv for the camera's position relative to the target at the step, from which the viewing angle is binned
the way Group 2's own coverage report bins it (azimuth in 45-degree bins from -180 to 180; elevation bins at -40, -20,
0, 20 and 45 degrees). Output, a delivery folder: failures.csv (one row per frame, renderer and family with truth
pixels, ranked by IoU), by_view_bin.csv (mean IoU and counts per family, renderer, azimuth and elevation bin),
worst_frames.csv (the N worst frames per family and renderer) and, for each of those, a side-by-side panel
(image | truth | prediction | difference), plus README.md, DELIVERY.json, column dictionaries and MANIFEST.sha256.
numpy and PIL; nothing is re-scored.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from autonomous.evaluation.delivery import sha256_file, write_csv, write_delivery

RENDERERS = ("rt", "pt")
AZIMUTH_EDGES = (-180, -135, -90, -45, 0, 45, 90, 135, 180)
ELEVATION_EDGES = (-90, -40, -20, 0, 20, 45, 90)
MIN_TRUTH_PX = 256                 # a family counts in a frame only with at least this many truth pixels (as Group 2's overlays)
DEFAULT_WORST = 5
FAILURE_COLUMNS = ("rank", "family", "renderer", "iou", "flight", "capture_id", "step", "sim_time_s", "range_m",
                   "azimuth_deg", "elevation_deg", "azimuth_bin", "elevation_bin", "gt_px", "pred_px", "tp", "fp", "fn",
                   "seen", "rgb_path", "gt_path", "pred_path")
FAILURE_MEANINGS = {
    "rank": "1 = the lowest IoU for this family and renderer; ranks are per (family, renderer)",
    "family": "the component family (Group 2's class table)",
    "renderer": "rt = fast-rendered image, pt = path-traced image of the same view",
    "iou": "intersection over union of the prediction and the truth for this family in this frame",
    "flight": "the flight id of the capture archive",
    "capture_id": "the capture id in the archive's pairs.csv",
    "step": "the flight's control step at the capture",
    "sim_time_s": "simulated seconds from take-off at the capture, when the telemetry gives it (empty otherwise)",
    "range_m": "camera-to-target range at the capture, metres (the scorer's range_m)",
    "azimuth_deg": "azimuth of the camera around the target, degrees, atan2(y, x) of the target-relative position",
    "elevation_deg": "elevation of the camera above the target's plane, degrees, asin(z / range)",
    "azimuth_bin": "Group 2's azimuth bin, 45 degrees wide, written (low, high]",
    "elevation_bin": "Group 2's elevation bin, written (low, high]",
    "gt_px": "truth pixels of the family in the frame",
    "pred_px": "predicted pixels of the family in the frame",
    "tp": "pixels predicted as the family that are the family",
    "fp": "pixels predicted as the family that are not",
    "fn": "pixels of the family predicted as something else",
    "seen": "true when the view was in the model's training set (the scorer's flag); empty when the table has none",
    "rgb_path": "the image the model saw (absolute path on the workstation)",
    "gt_path": "the truth family-id mask (absolute path)",
    "pred_path": "the predicted family-id mask (absolute path)",
}
BIN_COLUMNS = ("family", "renderer", "azimuth_bin", "elevation_bin", "frames", "mean_iou", "min_iou", "frames_below_0_5", "seen_frames")
BIN_MEANINGS = {
    "family": "the component family", "renderer": "rt or pt",
    "azimuth_bin": "Group 2's azimuth bin (low, high]", "elevation_bin": "Group 2's elevation bin (low, high]",
    "frames": "frames in the bin with at least the minimum truth pixels of the family",
    "mean_iou": "mean IoU of the family over those frames", "min_iou": "the lowest IoU among them",
    "frames_below_0_5": "frames whose IoU for the family is below 0.5",
    "seen_frames": "frames whose view was in the model's training set (empty when unknown)",
}
PANEL_COLUMNS = ("family", "renderer", "rank", "iou", "flight", "step", "capture_id", "azimuth_bin", "elevation_bin", "panel")
PANEL_MEANINGS = {**{k: FAILURE_MEANINGS[k] for k in ("family", "renderer", "rank", "iou", "flight", "step", "capture_id",
                                                        "azimuth_bin", "elevation_bin")},
                  "panel": "the side-by-side image in this folder: image | truth | prediction | difference"}


# ========================================================================================================
# VIEWING ANGLE: GROUP 2'S BINS FROM OUR TELEMETRY
# ========================================================================================================
def read_positions(telemetry_root, flight) -> dict:
    """{step: (x, y, z, sim_time_s)} from <telemetry_root>/<flight>/metrics/telemetry.csv."""
    path = Path(telemetry_root, flight, "metrics", "telemetry.csv")
    out, t = {}, 0.0
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[int(row["step"])] = (float(row["position_x_m"]), float(row["position_y_m"]), float(row["position_z_m"]), t)
            t += float(row.get("dt_s", 0) or 0)          # the row's own step takes dt_s; its time is what came before
    return out


def view_angles(position) -> tuple[float, float]:
    x, y, z, *_ = position
    r = math.sqrt(x * x + y * y + z * z)
    return math.degrees(math.atan2(y, x)), (math.degrees(math.asin(z / r)) if r > 0 else 0.0)


def bin_label(value: float, edges) -> str:
    for low, high in zip(edges[:-1], edges[1:]):
        if low < value <= high or (value == edges[0] and low == edges[0]):
            return f"({low}, {high}]"
    return "out of range"


def archive_flight(flight_id: str) -> str:
    """The scorer's flight_id carries the scene suffix (…_group1); the archive and telemetry folders do not."""
    for suffix in ("_group1", "_simple", "_roman"):
        if flight_id.endswith(suffix):
            return flight_id[: -len(suffix)]
    return flight_id


# ========================================================================================================
# THE TABLES
# ========================================================================================================
def read_per_frame(path, eval_root=None) -> tuple[list[dict], list[str]]:
    """Rows of the scorer's table (rt/pt only) with absolute pred paths, and the family names it scores."""
    path = Path(path)
    eval_root = Path(eval_root) if eval_root else path.parent
    rows, families = [], []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        families = [c[len("iou_"):] for c in reader.fieldnames if c.startswith("iou_") and c != "iou_background"]
        for row in reader:
            if row.get("renderer") not in RENDERERS:
                continue
            pred = row.get("pred_path", "")
            if pred and not Path(pred).is_absolute():
                row["pred_path"] = str(eval_root / pred)
            rows.append(row)
    return rows, families


def failures(rows: list[dict], families, positions_by_flight: dict, *, min_truth_px: int = MIN_TRUTH_PX) -> list[dict]:
    """One row per (frame, renderer, family with enough truth pixels), ranked by IoU within (family, renderer)."""
    out = []
    for row in rows:
        flight = archive_flight(row["flight_id"])
        step = int(row["step"])
        position = positions_by_flight.get(flight, {}).get(step)
        azimuth, elevation = view_angles(position) if position else (None, None)
        for family in families:
            gt_px = int(float(row.get(f"gt_px_{family}", 0) or 0))
            if gt_px < min_truth_px:
                continue
            iou = row.get(f"iou_{family}", "")
            if iou in ("", None, "nan"):
                continue
            out.append({
                "family": family, "renderer": row["renderer"], "iou": round(float(iou), 4), "flight": flight,
                "capture_id": row["capture_id"], "step": step,
                "sim_time_s": round(position[3], 3) if position else None,
                "range_m": round(float(row["range_m"]), 3) if row.get("range_m") not in ("", None) else None,
                "azimuth_deg": round(azimuth, 2) if azimuth is not None else None,
                "elevation_deg": round(elevation, 2) if elevation is not None else None,
                "azimuth_bin": bin_label(azimuth, AZIMUTH_EDGES) if azimuth is not None else "unknown",
                "elevation_bin": bin_label(elevation, ELEVATION_EDGES) if elevation is not None else "unknown",
                "gt_px": gt_px, "pred_px": int(float(row.get(f"pred_px_{family}", 0) or 0)),
                "tp": int(float(row.get(f"tp_{family}", 0) or 0)), "fp": int(float(row.get(f"fp_{family}", 0) or 0)),
                "fn": int(float(row.get(f"fn_{family}", 0) or 0)),
                "seen": (row.get("seen", "").strip().lower() or None) if row.get("seen", "") != "" else None,
                "rgb_path": row.get("rgb_path", ""), "gt_path": row.get("gt_path", ""), "pred_path": row.get("pred_path", ""),
            })
    out.sort(key=lambda r: (r["family"], r["renderer"], r["iou"], r["flight"], r["step"]))
    rank = defaultdict(int)
    for r in out:
        rank[(r["family"], r["renderer"])] += 1
        r["rank"] = rank[(r["family"], r["renderer"])]
    return out


def by_view_bin(rows: list[dict]) -> list[dict]:
    groups: dict = defaultdict(list)
    for r in rows:
        groups[(r["family"], r["renderer"], r["azimuth_bin"], r["elevation_bin"])].append(r)
    out = []
    for (family, renderer, az, el), members in sorted(groups.items()):
        ious = [m["iou"] for m in members]
        seen = [m["seen"] for m in members if m["seen"] is not None]
        out.append({"family": family, "renderer": renderer, "azimuth_bin": az, "elevation_bin": el, "frames": len(members),
                    "mean_iou": round(float(np.mean(ious)), 4), "min_iou": round(float(np.min(ious)), 4),
                    "frames_below_0_5": int(sum(i < 0.5 for i in ious)),
                    "seen_frames": sum(s == "true" for s in seen) if seen else None})
    return out


def worst(rows: list[dict], n: int) -> list[dict]:
    return [r for r in rows if r["rank"] <= n]


# ========================================================================================================
# THE PANELS: IMAGE | TRUTH | PREDICTION | DIFFERENCE
# ========================================================================================================
def panel(rgb: np.ndarray, truth: np.ndarray, pred: np.ndarray, family_id: int, scale: int = 4) -> np.ndarray:
    """Four tiles side by side, downscaled by an integer factor: the image, the truth of the family (white), the
    prediction of the family (white), and the difference (green agree, red predicted but not true, blue true but not
    predicted, grey ignored truth)."""
    rgb = rgb[::scale, ::scale]
    truth = truth[::scale, ::scale]
    pred = pred[::scale, ::scale]
    t, p = truth == family_id, pred == family_id
    ignored = truth == 255
    tile_t = np.repeat((t * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    tile_p = np.repeat((p * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    diff = np.zeros_like(rgb)
    diff[t & p] = (40, 170, 70)
    diff[p & ~t & ~ignored] = (210, 50, 50)
    diff[t & ~p] = (60, 90, 220)
    diff[ignored] = (110, 110, 110)
    gutter = np.full((rgb.shape[0], 6, 3), 255, dtype=np.uint8)
    return np.concatenate([rgb, gutter, tile_t, gutter, tile_p, gutter, diff], axis=1)


def write_panels(out_dir: Path, worst_rows: list[dict], families, scale: int = 4) -> list[dict]:
    from PIL import Image

    names = list(families)
    written = []
    for r in worst_rows:
        try:
            rgb = np.asarray(Image.open(r["rgb_path"]).convert("RGB"))
            truth = np.asarray(Image.open(r["gt_path"]))
            pred = np.asarray(Image.open(r["pred_path"]))
        except (OSError, ValueError) as err:
            print(f"panel skipped for {r['capture_id']} {r['renderer']} {r['family']}: {err}", file=sys.stderr)
            continue
        if truth.ndim == 3:
            truth = truth[:, :, 0]
        if pred.ndim == 3:
            pred = pred[:, :, 0]
        family_id = names.index(r["family"]) + 1          # families are ids 1..8 in table order (background 0 left out)
        image = panel(rgb, truth, pred, family_id, scale)
        relative = Path("panels") / r["family"] / r["renderer"] / f"{r['rank']:02d}_{r['flight']}_{r['step']:08d}.png"
        (out_dir / relative).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(out_dir / relative, compress_level=3)
        written.append({**{k: r[k] for k in ("family", "renderer", "rank", "iou", "flight", "step", "capture_id",
                                             "azimuth_bin", "elevation_bin")}, "panel": relative.as_posix()})
    return written


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-frame", type=Path, required=True, help="the scorer's per_frame.csv for one model")
    p.add_argument("--eval-root", type=Path, help="folder the table's pred_path is relative to (default: the table's folder)")
    p.add_argument("--telemetry-root", type=Path, required=True, help="the flights' output root holding <flight>/metrics/telemetry.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-label", default="", help="how the README names the model (default: the table's model_id)")
    p.add_argument("--worst", type=int, default=DEFAULT_WORST, help="panels per family and renderer")
    p.add_argument("--min-truth-px", type=int, default=MIN_TRUTH_PX)
    p.add_argument("--panel-scale", type=int, default=4)
    p.add_argument("--no-panels", action="store_true")
    p.add_argument("--code-head", default="")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    rows, families = read_per_frame(args.per_frame, args.eval_root)
    if not rows:
        print(f"{args.per_frame}: no rt/pt rows", file=sys.stderr)
        return 2
    label = args.model_label or rows[0].get("model_id") or "the model"
    flights = sorted({archive_flight(r["flight_id"]) for r in rows})
    positions = {}
    for flight in flights:
        try:
            positions[flight] = read_positions(args.telemetry_root, flight)
        except FileNotFoundError:
            print(f"no telemetry for {flight}: viewing angles unknown for it", file=sys.stderr)
    table = failures(rows, families, positions, min_truth_px=args.min_truth_px)
    bins = by_view_bin(table)
    worst_rows = worst(table, args.worst)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "failures.csv", table, list(FAILURE_COLUMNS))
    write_csv(out / "by_view_bin.csv", bins, list(BIN_COLUMNS))
    write_csv(out / "worst_frames.csv", worst_rows, list(FAILURE_COLUMNS))
    tables = {"failures.csv": FAILURE_MEANINGS, "by_view_bin.csv": BIN_MEANINGS, "worst_frames.csv": FAILURE_MEANINGS}
    figures = []
    if not args.no_panels:
        panels = write_panels(out, worst_rows, families, args.panel_scale)
        write_csv(out / "panels.csv", panels, list(PANEL_COLUMNS))
        tables["panels.csv"] = PANEL_MEANINGS
        figures = [p["panel"] for p in panels]
    worst_bins = sorted(bins, key=lambda b: b["mean_iou"])[:5]
    summary = [
        f"Where {label} and the truth disagree on our Option B captures ({len(flights)} flights, "
        f"{len({r['capture_id'] for r in rows})} captures, both renderers), by component family, renderer and viewing angle.",
        f"A family counts in a frame when the truth has at least {args.min_truth_px} pixels of it. Viewing angles are the "
        "camera's azimuth and elevation around the target from our telemetry, binned as Group 2's coverage report bins them.",
        "Lowest-scoring view bins (mean IoU): " + "; ".join(
            f"{b['family']} {b['renderer']} az {b['azimuth_bin']} el {b['elevation_bin']}: {b['mean_iou']} over {b['frames']} frames"
            for b in worst_bins) + ".",
        f"The {args.worst} worst frames per family and renderer are listed in worst_frames.csv" +
        (" and drawn in panels/ (image | truth | prediction | difference: green agree, red predicted but not true, "
         "blue true but not predicted, grey ignored)." if figures else "."),
    ]
    provenance = {"per_frame": {"path": str(args.per_frame), "sha256": sha256_file(args.per_frame), "model_id": rows[0].get("model_id"),
                                "checkpoint_sha256": rows[0].get("checkpoint_sha256")},
                  "telemetry_root": str(args.telemetry_root), "flights": flights, "code_head": args.code_head,
                  "azimuth_edges": AZIMUTH_EDGES, "elevation_edges": ELEVATION_EDGES, "min_truth_px": args.min_truth_px}
    write_delivery(out, title=f"Recognition failures by part, renderer and viewing angle: {label}", summary=summary,
                   tables=tables, figures=figures, provenance=provenance,
                   notes=["Nothing was re-scored: the counts and IoUs are the scorer's own per-frame values; this folder only sorts, "
                          "bins and draws them.",
                          "A 'seen' frame was in the model's training set; a failure on a seen frame is a fit problem, on an unseen "
                          "frame a generalization problem."])
    print(f"wrote {out}: {len(table)} family-frame rows, {len(bins)} view bins, {len(worst_rows)} worst rows, {len(figures)} panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
