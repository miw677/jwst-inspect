"""Render science-camera views of Christian's scene with his fast raster (cnav_raster.SciRaster), with family labels.

Two inputs:
  POSES.jsonl     capture rows from make_poses.py (training and validation sets);
  --fresh ROOT    his 12 fresh-view pairs (pairs/capture_*_repeat0/pair.json): the same registered cameras, so the
                  Raster arm joins his real-time and 128-sample path-traced images of those views; each Raster label
                  mask is also compared with his shared truth (gt_shared/component_ids.png), as a registration check.
Each view gets OUT/frames/<view_id>/ with rgb_raster.png, component_ids.png (uint8 family ids, 255 not scored),
component_labels.json (the team's group3-component-gt-v1 record) and frame.json (the capture row, timing). A view with
a frame.json is finished and skipped, so a part that timed out is completed by running it again. --part k/n renders
every n-th view from the k-th, one process per GPU share. Each part appends to OUT/index-part<k>of<n>.jsonl and writes
OUT/report-part<k>of<n>.json (views, seconds per view, the device's peak memory).

Usage (a Python with torch, nvdiffrast and usd-core; PYTHONPATH = autonomous/src/jwst_code for the family table):
  python render_set.py OUT --poses POSES.jsonl [--part k/n] [--gain 1.0]
  python render_set.py OUT --fresh FRESH12_ROOT
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from cnav_raster import SciRaster, family_table


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels_record(ids: np.ndarray, view_id: str) -> dict:
    family_ids, fine_to_family, ignore = family_table()
    return {"schema": "group3-component-gt-v1", "taxonomy_version": "jwst-component-families-v1",
            "class_ids": family_ids, "ignore_id": ignore, "fine_to_family": fine_to_family, "frame_id": view_id,
            "resolution": [int(ids.shape[1]), int(ids.shape[0])],
            "visible_pixel_count": {name: int(np.count_nonzero(ids == value)) for name, value in family_ids.items()},
            "pixel_coverage_is_not_surface_coverage": True,
            "source": "cnav_raster.SciRaster instance labels (Christian's fixed2k science raster)"}


def fresh_rows(root: Path) -> list[dict]:
    rows = []
    for f in sorted(root.glob("pairs/capture_*_repeat0/pair.json")):
        pair = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"view_id": f.parent.name, "split": "fresh12", "body_state": pair["body_state"],
                     "camera_position_m": pair["camera_position_m"],
                     "camera_to_world_rotation": pair["camera_to_world_rotation"], "intrinsics": pair["intrinsics"],
                     "his_truth": str(f.parent / "gt_shared" / "component_ids.png")})
    if len(rows) != 12:
        raise SystemExit(f"expected 12 fresh pairs under {root}, found {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None, help="render only the first N of this part (a smoke)")
    args = parser.parse_args()
    if (args.poses is None) == (args.fresh is None):
        raise SystemExit("give exactly one of --poses and --fresh")
    import torch

    k, n = map(int, args.part.split("/"))
    rows = fresh_rows(args.fresh) if args.fresh else [json.loads(line) for line in open(args.poses, encoding="utf-8")]
    mine = [row for i, row in enumerate(rows) if i % n == k][:args.limit]
    frames = args.out / "frames"
    todo = [row for row in mine if not (frames / row["view_id"] / "frame.json").exists()]
    print(f"{len(mine)} views in part {k}/{n}, {len(todo)} to render", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / f"report-part{k}of{n}.json"
    if not todo:
        return
    started = time.monotonic()
    raster = SciRaster(args.out / "renderer", gain=args.gain)
    setup_s = time.monotonic() - started
    print(f"renderer ready in {setup_s:.1f} s: {raster.meta['instances']} instances, lights {raster.lights}", flush=True)
    walls, checks = [], []
    with open(args.out / f"index-part{k}of{n}.jsonl", "a", encoding="utf-8") as index:
        for m, row in enumerate(todo):
            t0 = time.monotonic()
            rgb, ids, timing = raster.render(row)
            folder = frames / row["view_id"]
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(folder / "rgb_raster.png", compress_level=1)
            Image.fromarray(ids).save(folder / "component_ids.png")
            labels = labels_record(ids, row["view_id"])
            (folder / "component_labels.json").write_text(json.dumps(labels, indent=1) + "\n", encoding="utf-8")
            entry = {"view_id": row["view_id"], "split": row.get("split"),
                     "rgb_sha256": sha(folder / "rgb_raster.png"), "gt_sha256": sha(folder / "component_ids.png"),
                     "visible_pixel_count": labels["visible_pixel_count"], "rgb_mean": float(rgb.mean()),
                     "black_fraction": float((rgb.max(axis=2) == 0).mean()), "wall_s": time.monotonic() - t0}
            if row.get("his_truth"):
                # Registration: the share of his target pixels (family 1-9 in his truth) given the same family here;
                # over all labelled pixels the background alone would make a misplaced camera look good.
                his = np.asarray(Image.open(row["his_truth"]))
                both = (his != 255) & (ids != 255)
                target = both & (his != 0)
                entry["label_agreement_with_his_truth"] = float((his[both] == ids[both]).mean()) if both.any() else None
                entry["target_agreement_with_his_truth"] = (float((his[target] == ids[target]).mean())
                                                            if target.any() else None)
                entry["his_truth_target_px"] = int(target.sum())
                checks.append(entry["target_agreement_with_his_truth"])
            # frame.json last: its presence marks the view finished
            (folder / "frame.json").write_text(json.dumps({**row, "render": {**timing, "gain": args.gain}}, indent=1)
                                               + "\n", encoding="utf-8")
            index.write(json.dumps(entry) + "\n")
            index.flush()
            walls.append(entry["wall_s"])
            if (m + 1) % 25 == 0 or m + 1 == len(todo) or row.get("his_truth"):
                print(f"{m + 1}/{len(todo)} {row['view_id']}: {entry['wall_s']:.2f} s"
                      + (f", his target pixels labelled alike {entry['target_agreement_with_his_truth']:.4f} "
                         f"(all labelled pixels {entry['label_agreement_with_his_truth']:.4f})"
                         if row.get("his_truth") else ""), flush=True)
    report = {"part": args.part, "views_rendered": len(walls), "setup_s": setup_s,
              "seconds_per_view_median": float(np.median(walls)), "seconds_per_view_max": float(np.max(walls)),
              "torch_peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
              "torch_peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
              "renderer": raster.meta, "target_agreement_with_his_truth": checks or None}
    report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("views_rendered", "setup_s", "seconds_per_view_median",
                                                     "torch_peak_reserved_gb")}), flush=True)


if __name__ == "__main__":
    main()
