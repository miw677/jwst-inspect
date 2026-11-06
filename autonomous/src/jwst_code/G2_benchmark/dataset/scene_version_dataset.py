"""A built dataset's views and labels on a later Group 1 scene version: every row keeps its split, view, frame and
labels, and its image becomes that version's render of the same frame.

The scene versions change materials only (capture.scene_versions: normal images read raw, silver MLI rebound to black
Kapton), never geometry, so the labels stay. Images, all under the parent's G2 root:
- Raster rows: raster/<capture>/<raster run>/frame_<id>/rgb_raster.png of a render_flight run on that version's
  material stage (capture.material_stage --scene-version); the run's component_ids.png must hold the parent's labels
  pixel for pixel, and becomes the row's label file;
- real-time and path-traced rows: <rtx>/<capture>/<version>/{rt,pt}/frame_<id>.png from raster.scene_version_check
  --versions <version> --split <split> --every 1.
A row whose new image is missing is refused, unless its split and renderer are kept (--keep train:rt ...): such rows
keep the parent's image, and dataset.json lists them. dataset.json gets the new train_fingerprint and derived_from
(the parent, its train fingerprint, the version and the renders): models trained on the parent's training split saw
the same views and labels, so the trainer accepts them as teachers or starts here (training.train split_family).

    python -m G2_benchmark.dataset.scene_version_dataset PARENT OUT --scene-version v4 --raster-run NAME --rtx DIR \
        [--keep SPLIT:RENDERER ...]
--rtx is relative to the G2 root (or absolute inside it). Then fill the RGB cache for OUT (dataset.images).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.dataset.images import decode_mask
from G2_benchmark.dataset.tables import read_dataset, roots

RTX = ("rt", "pt")


def new_paths(row: dict, version: str, raster_run: str, rtx: str) -> tuple[str, str | None]:
    """(image path, label path or None to keep) of a row's render on the version, relative to the G2 root."""
    capture, frame = row["capture_run_id"], int(row["frame_id"])
    if row["renderer"] == "raster":
        folder = f"raster/{capture}/{raster_run}/frame_{frame:06d}"
        return f"{folder}/rgb_raster.png", f"{folder}/component_ids.png"
    if row["renderer"] in RTX:
        return f"{rtx}/{capture}/{version}/{row['renderer']}/frame_{frame:06d}.png", None
    raise ValueError(f"row {row['row_id']}: renderer {row['renderer']!r} has no scene-version render")


def derive(parent_dir, version: str, raster_run: str, rtx, keep=()) -> tuple[list[dict], dict]:
    """The rows and dataset.json of the parent's views on the version (nothing is written)."""
    from G2_benchmark.dataset.build import train_fingerprint      # build imports the renderers; load it on use

    rows, meta = read_dataset(parent_dir)
    data_roots = roots(meta)
    g2 = data_roots["g2"]
    rtx = Path(rtx)
    rtx = (rtx.relative_to(g2) if rtx.is_absolute() else rtx).as_posix()
    keep = {tuple(item.split(":", 1)) for item in keep}
    out, kept, missing = [], {}, []
    for row in rows:
        row = dict(row)
        if (row["split"], row["renderer"]) in keep or (row["eval_set"], row["renderer"]) in keep:
            kept[f"{row['split']}:{row['renderer']}"] = kept.get(f"{row['split']}:{row['renderer']}", 0) + 1
            out.append(row)
            continue
        if row["image_root"] != "g2":
            raise ValueError(f"row {row['row_id']} reads root {row['image_root']!r}; keep {row['split']}:"
                             f"{row['renderer']} or render it under the G2 root")
        image, label = new_paths(row, version, raster_run, rtx)
        if not (g2 / image).is_file() or (label and not (g2 / label).is_file()):
            missing.append(image)
            continue
        if label is not None:
            if not np.array_equal(decode_mask(g2 / label), decode_mask(g2 / row["gt_path"])):
                raise ValueError(f"{label}: labels differ from the parent's {row['gt_path']}; a scene version may "
                                 "change materials only")
            row.update(gt_path=label, gt_sha256=file_sha256(g2 / label))
        row.update(image_path=image, image_sha256=file_sha256(g2 / image))
        if "raster_run" in row and row["renderer"] == "raster":
            row["raster_run"] = raster_run
        out.append(row)
    if missing:
        raise FileNotFoundError(f"{len(missing)} {version} renders are missing, e.g. {missing[:3]}; render them or "
                                "keep their split and renderer")
    derived = {**meta, "dataset_id": f"{meta.get('dataset_id')}_{version}", "train_fingerprint": train_fingerprint(out),
               "derived_from": {"dataset": str(Path(parent_dir).resolve()), "dataset_id": meta.get("dataset_id"),
                                "train_fingerprint": meta["train_fingerprint"], "scene_version": version,
                                "raster_run": raster_run, "rtx": rtx, "kept": kept}}
    return out, derived


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene-version", required=True)
    parser.add_argument("--raster-run", required=True, help="the version's render_flight run name under raster/<capture>")
    parser.add_argument("--rtx", type=Path, required=True,
                        help="scene_version_check's output folder (relative to the G2 root, or absolute inside it)")
    parser.add_argument("--keep", nargs="*", default=[], metavar="SPLIT:RENDERER",
                        help="rows that keep the parent's image (for example train:rt train:pt optionb:rt optionb:pt)")
    from G2_benchmark.dataset.build import write_dataset

    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    rows, meta = derive(args.parent, args.scene_version, args.raster_run, args.rtx, args.keep)
    write_dataset(args.out, rows, meta)
    print(json.dumps({"dataset": str(args.out), "rows": len(rows), "train_fingerprint": meta["train_fingerprint"],
                      "kept": meta["derived_from"]["kept"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
