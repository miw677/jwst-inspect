"""Compare Raster frames with the RTX calibration renders and the original live RT/PT photos of the same views.

CPU only (numpy and PIL). A frame is compared when a render_flight output indexes it (raster_index.jsonl,
frame_<id>/rgb_raster.png) and an RTX calibration run holds its 'all' case (frames/<id>/all__ldr.png, also in a frame
the run did not finish; its light toggles are not needed). Both must render the same capture source, which gives the
frame's component GT and, through capture.source_index.archive_files, the live rgb_rt.png and rgb_pt.png. A Raster
output rendered with --lights (a light subset) is refused unless allowed, since it is no full-light image. Per GT
family present ('foreground' pools families 1-9; 255 is ignored) and per pair
  raster_vs_rtx_all, raster_vs_live_rt, raster_vs_live_pt, rtx_all_vs_live_rt
it records the mean 8-bit level of each image (mean over RGB) and their mean signed and absolute difference; per
renderer it records the clipped (a channel at 255) and black (every channel 0) fractions of the foreground.

Writes <output>/compare.csv (one row per frame x class x pair), compare.json and composites/frame_<id:06d>.png
(live RT | RTX all | live PT | Raster, each panel downscaled). A frame whose image is missing, unreadable or of
another size is listed under skipped_frames with the reason; nothing is written when no frame could be compared,
and an output that holds anything is refused. From the package root:
  python -m G2_benchmark.raster.compare_renders --raster <raster>/<capture_run_id>/<run> \
      --rtx <rtx_calibration>/<run> --output DIR
"""
from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture.source_index import archive_files, load_source
from G2_benchmark.raster.families import FAMILY_IDS, IGNORE_ID
from G2_benchmark.raster.fit_light_calibration import read_rtx_run
from G2_benchmark.raster.render_flight import INDEX_NAME, REPORT_NAME


# ========================================================================================================
# CONTRACT: RENDERERS, PAIRS, CLASSES AND OUTPUT FILES
# ========================================================================================================
COMPARE_SCHEMA = "g3-raster-compare-v1"
RENDERERS = ("live_rt", "rtx_all", "live_pt", "raster")   # also the composite's panel order
PAIRS = (("raster", "rtx_all"), ("raster", "live_rt"), ("raster", "live_pt"), ("rtx_all", "live_rt"))
CLASS_NAMES = {class_id: name for name, class_id in FAMILY_IDS.items()}
FOREGROUND = "foreground"   # GT families 1-9 pooled
CSV_FILE, JSON_FILE, COMPOSITE_DIR = "compare.csv", "compare.json", "composites"
CSV_COLUMNS = ("frame_id", "class", "pair", "pixels", "mean_a", "mean_b", "mean_signed_diff", "mean_abs_diff")
RTX_ALL_LDR = "all__ldr.png"
COMPOSITE_PANEL_WIDTH = 480


# ========================================================================================================
# COMPARISON: FRAMES IN BOTH OUTPUTS, PER-CLASS PAIRS, FOREGROUND LEVELS AND FILES
# ========================================================================================================
def compare_renders(raster_dir: Any, rtx_run: Any, output: Any, *, panel_width: int = COMPOSITE_PANEL_WIDTH,
                    allow_light_subset: bool = False) -> dict:
    """Compare every frame present in both the Raster output and the RTX run; write the CSV, JSON and composites.

    A Raster output whose report names a light subset is refused unless allow_light_subset. A frame that cannot be
    compared is recorded under skipped_frames; no frame compared raises ValueError and writes nothing.
    """
    raster_dir, output = Path(raster_dir), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Compare output must be new or empty: {output}")
    report = json.loads((raster_dir / REPORT_NAME).read_text(encoding="utf-8"))
    subset = report.get("light_subset")
    if subset is not None and not allow_light_subset:
        raise ValueError(f"{raster_dir} shades only the lights {subset.get('keys')}, not the full light set RTX 'all' "
                         "and the live photos show; pass --allow-light-subset to compare it anyway")
    raster_frames = {row["frame_id"]: raster_dir / row["files"]["rgb"] for row in _index_rows(raster_dir)}
    run = read_rtx_run(rtx_run, require_toggle=False)
    source = Path(report["source"]["dir"])
    if run["source"].resolve() != source.resolve():
        raise ValueError(f"The Raster rendered {source} but the RTX run {run['run']} rendered {run['source']}")
    manifest, rows = load_source(source)
    by_id = {row["frame"]["frame_id"]: row for row in rows}
    rtx_frames = {frame_id: directory / RTX_ALL_LDR for frame_id, directory in run["frame_dirs"].items()
                  if (directory / RTX_ALL_LDR).is_file()}
    shared = sorted(set(raster_frames) & set(rtx_frames))
    if not shared:
        raise ValueError(f"No frame is in both the Raster output ({sorted(raster_frames)}) and the RTX run "
                         f"({sorted(rtx_frames)})")
    frames, csv_rows, skipped = [], [], []
    for frame_id in shared:
        try:
            paths, images, labels = _frame_inputs(by_id.get(frame_id), source, raster_frames[frame_id],
                                                  rtx_frames[frame_id])
            record = compare_frame(images, labels)
        except (OSError, ValueError) as error:
            skipped.append({"frame_id": frame_id, "reason": f"{type(error).__name__}: {error}"})
            continue
        # The output appears with the first compared frame, so a comparison that compares nothing writes nothing.
        (output / COMPOSITE_DIR).mkdir(parents=True, exist_ok=True)
        composite = output / COMPOSITE_DIR / f"frame_{frame_id:06d}.png"
        write_composite(composite, images, panel_width=panel_width)
        frames.append({"frame_id": frame_id, "files": {name: str(path) for name, path in paths.items()},
                       "composite": composite.relative_to(output).as_posix(), **record})
        csv_rows += [{"frame_id": frame_id, "class": name, "pair": pair, **values}
                     for pair, per_class in record["pairs"].items() for name, values in per_class.items()]
    if not frames:
        raise ValueError(f"No frame could be compared: {skipped}")
    result = {"schema": COMPARE_SCHEMA, "raster": {"dir": str(raster_dir), "status": report.get("status"),
                                                   "calibration_file": report.get("calibration", {}).get("file"),
                                                   "calibration_source": report.get("calibration", {}).get("source"),
                                                   "light_subset": subset},
              "rtx": {"run": str(run["run"]), "finished_frames": sorted(run["frames"])},
              "source": str(source), "capture_run_id": manifest["capture_run_id"], "pairs": [_pair(p) for p in PAIRS],
              "frames": frames, "skipped_frames": skipped, "summary": summarize(frames),
              "unmatched_frames": {"raster_only": sorted(set(raster_frames) - set(rtx_frames)),
                                   "rtx_only": sorted(set(rtx_frames) - set(raster_frames))}}
    write_csv(output / CSV_FILE, csv_rows)
    atomic_json(output / JSON_FILE, result, nonfinite="error")
    return result


def compare_frame(images: dict[str, np.ndarray], labels: np.ndarray) -> dict:
    """Per-class pair statistics and per-renderer foreground levels of one frame's four 8-bit RGB images."""
    shapes = {name: image.shape for name, image in images.items()}
    if len({*shapes.values(), (*labels.shape, 3)}) != 1:
        raise ValueError(f"Image and GT sizes differ: {shapes}, GT {labels.shape}")
    return {"pairs": {_pair(pair): class_comparison(images[pair[0]], images[pair[1]], labels) for pair in PAIRS},
            "foreground": {name: foreground_levels(images[name], labels) for name in RENDERERS}}


def class_comparison(a: np.ndarray, b: np.ndarray, labels: np.ndarray) -> dict[str, dict]:
    """For each GT family present and the pooled foreground: pixels, mean level of a and of b over RGB, and the mean
    signed (a - b) and absolute differences; 255 is ignored."""
    a, b = np.asarray(a, dtype=np.float64)[..., :3], np.asarray(b, dtype=np.float64)[..., :3]
    labels = np.asarray(labels).astype(np.intp)
    per_pixel = {"mean_a": a.mean(axis=-1), "mean_b": b.mean(axis=-1), "mean_signed_diff": (a - b).mean(axis=-1),
                 "mean_abs_diff": np.abs(a - b).mean(axis=-1)}
    groups = {CLASS_NAMES[class_id]: labels == class_id for class_id in CLASS_NAMES if (labels == class_id).any()}
    foreground = (labels != FAMILY_IDS["background"]) & (labels != IGNORE_ID)
    if foreground.any():
        groups[FOREGROUND] = foreground
    return {name: {"pixels": int(selected.sum()),
                   **{key: float(values[selected].mean()) for key, values in per_pixel.items()}}
            for name, selected in groups.items()}


def foreground_levels(image: np.ndarray, labels: np.ndarray) -> dict:
    """Foreground (GT families 1-9) pixel count and the fractions with a channel at 255 and with every channel 0."""
    rgb, labels = np.asarray(image)[..., :3], np.asarray(labels)
    foreground = (labels != FAMILY_IDS["background"]) & (labels != IGNORE_ID)
    pixels = int(foreground.sum())
    if not pixels:
        return {"pixels": 0, "clipped_fraction": None, "black_fraction": None}
    return {"pixels": pixels, "clipped_fraction": float(((rgb == 255).any(axis=-1) & foreground).sum() / pixels),
            "black_fraction": float(((rgb == 0).all(axis=-1) & foreground).sum() / pixels)}


def summarize(frames: Sequence[dict]) -> dict:
    """Per pair, the median over frames of the foreground mean absolute and signed differences."""
    summary = {}
    for pair in map(_pair, PAIRS):
        values = [frame["pairs"][pair][FOREGROUND] for frame in frames if FOREGROUND in frame["pairs"][pair]]
        summary[pair] = {"frames": len(values),
                         "median_foreground_mean_abs_diff": _median([value["mean_abs_diff"] for value in values]),
                         "median_foreground_mean_signed_diff": _median([value["mean_signed_diff"]
                                                                        for value in values])}
    return summary


# ========================================================================================================
# FILES: IMAGES, INDEX ROWS, CSV AND COMPOSITE
# ========================================================================================================
def read_rgb(path: Path) -> np.ndarray:
    """An 8-bit image file as (H, W, 3) uint8 RGB; alpha is dropped and a missing file is refused."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Image is missing: {path}")
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB")).copy()
    return pixels


def read_labels(path: Path) -> np.ndarray:
    """A component GT PNG as its (H, W) uint8 family IDs."""
    with Image.open(path) as image:
        return np.asarray(image).copy()


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    """Write the comparison rows once; an existing file is refused."""
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_composite(path: Path, images: dict[str, np.ndarray], *, panel_width: int = COMPOSITE_PANEL_WIDTH) -> None:
    """Live RT | RTX all | live PT | Raster side by side, each downscaled to panel_width and named in its corner."""
    height, width = images[RENDERERS[0]].shape[:2]
    panel = (min(panel_width, width), max(1, round(height * min(panel_width, width) / width)))
    canvas = Image.new("RGB", (panel[0] * len(RENDERERS), panel[1]))
    draw = ImageDraw.Draw(canvas)
    for index, name in enumerate(RENDERERS):
        canvas.paste(Image.fromarray(images[name]).resize(panel, Image.BILINEAR), (index * panel[0], 0))
        draw.text((index * panel[0] + 4, 4), name, fill=(255, 255, 0))
    canvas.save(path, compress_level=6)


def _frame_inputs(row: dict | None, source: Path, raster_rgb: Path,
                  rtx_rgb: Path) -> tuple[dict[str, Path], dict[str, np.ndarray], np.ndarray]:
    """One frame's four image paths, the images and its component GT; raises OSError or ValueError when it cannot be
    compared (not in the source, archive record mismatch, missing or unreadable file)."""
    if row is None:
        raise ValueError("frame is not in the capture source")
    live = archive_files(row["frame"], source.parent.parent / "raw")
    paths = {"raster": raster_rgb, "rtx_all": rtx_rgb, "live_rt": live["rt_rgb"], "live_pt": live["pt_rgb"]}
    images = {name: read_rgb(path) for name, path in paths.items()}
    return paths, images, read_labels(source / row["source_component_gt"])


def _index_rows(raster_dir: Path) -> list[dict]:
    lines = (raster_dir / INDEX_NAME).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _pair(pair: tuple[str, str]) -> str:
    return f"{pair[0]}_vs_{pair[1]}"


def _median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv: Sequence[str] | None = None) -> int:
    """Compare one Raster output with one RTX run and print where the comparison went."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raster", type=Path, required=True, help="render_flight output directory")
    parser.add_argument("--rtx", type=Path, required=True, help="RTX calibration run directory")
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--panel-width", type=int, default=COMPOSITE_PANEL_WIDTH,
                        help=f"composite panel width in pixels (default {COMPOSITE_PANEL_WIDTH})")
    parser.add_argument("--allow-light-subset", action="store_true",
                        help="also compare a Raster output rendered with --lights (not a full-light image)")
    args = parser.parse_args(argv)
    if args.panel_width < 1:
        parser.error("--panel-width must be at least 1")
    result = compare_renders(args.raster, args.rtx, args.output, panel_width=args.panel_width,
                             allow_light_subset=args.allow_light_subset)
    print(json.dumps({"compare": str(args.output / JSON_FILE),
                      "frames": [frame["frame_id"] for frame in result["frames"]],
                      "skipped_frames": [frame["frame_id"] for frame in result["skipped_frames"]],
                      "summary": result["summary"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
