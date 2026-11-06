"""Scores for the scene-version check: each model segments the same val frames three ways, Group 2's original capture
(scene v2), our re-render on the capture's own scene (v2) and our re-render with v4's changes (render_v4_check.py),
in real time and path traced, against the frame's own labels (the inspector ignored, as metric_target does).

Reports per model, image set and renderer the pooled 8-family IoU and its mean, and the paired v4 minus v2 difference
of the per-frame 8-family mean with a 95 % bootstrap interval over frames (2,000 draws, project seed 50). The re-render
of v2 against the original shows what re-rendering alone changes; v4 against the v2 re-render is the scene's effect.

Usage (package root, jwst-base python, GPU):
  python -m G2_benchmark.eval.scene_version_score RENDERS OUT.json NAME=SNAPSHOT ... [--device cuda]
RENDERS is the output folder of G2_benchmark.raster.scene_version_check.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

def g2_root() -> Path:
    """The G2_model_output folder under the task storage root (pass --g2-root for another account's outputs)."""
    from interface.task_storage import default_output_root

    return Path(default_output_root()) / "G2_model_output"
FAMILIES = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")


def paired_difference(a, b, draws) -> dict:
    """Mean of the per-frame differences a - b (frames where either is undefined left out) and its 95 % bootstrap
    interval over frames from the (draws, frames) index array."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    ok = ~np.isnan(diff)
    boot = np.nanmean(np.where(ok[draws], diff[draws], np.nan), axis=1)
    return {"mean": float(np.nanmean(diff)), "ci95": np.nanpercentile(boot, [2.5, 97.5]).round(4).tolist(),
            "frames": int(ok.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("renders", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="+", help="NAME=SNAPSHOT")
    parser.add_argument("--g2-root", type=Path, help="G2_model_output folder (default: under default_output_root())")
    parser.add_argument("--dataset", type=Path, help="dataset folder (default: G2_ROOT/datasets/g2seg_v1)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from G2_benchmark.dataset.images import decode_mask, decode_rgb
    from G2_benchmark.dataset.tables import read_dataset, roots
    from G2_benchmark.models.infer import Segmenter
    from G2_benchmark.models.taxonomy import metric_target

    rows, meta = read_dataset(args.dataset or (args.g2_root or g2_root()) / "datasets" / "g2seg_v1")
    data_roots = roots(meta)
    by_view = {}
    for row in rows:
        if row["split"] == "val":
            by_view.setdefault((row["capture_run_id"], int(row["frame_id"])), {})[row["renderer"]] = row
    items = []                                             # (capture, frame, {set: {renderer: image}}, label)
    for capture_dir in sorted(p for p in args.renders.iterdir() if (p / "renders.json").is_file()):
        record = json.loads((capture_dir / "renders.json").read_text(encoding="utf-8"))
        if record.get("status") != "complete":
            raise SystemExit(f"{capture_dir}: renders not complete")
        for frame in record["frames"]:
            view = by_view[(capture_dir.name, frame)]
            label = data_roots[view["rt"]["image_root"]] / view["rt"]["gt_path"]
            images = {"original": {r: data_roots[view[r]["image_root"]] / view[r]["image_path"] for r in ("rt", "pt")},
                      **{v: {r: capture_dir / v / r / f"frame_{frame:06d}.png" for r in ("rt", "pt")}
                         for v in ("v2", "v4")}}
            items.append((capture_dir.name, frame, images, label))
    labels = [metric_target(decode_mask(label)) for *_, label in items]
    # The changes must show in the pixels before the scores mean anything: v4 minus v2 re-render, mean absolute
    # difference (0-255) per renderer over the whole frame and inside each labelled part (empty space is id 0).
    names = list(Segmenter.from_checkpoint(args.models[0].split("=", 1)[1], "cpu").names)
    pixel_change = {}
    for renderer in ("rt", "pt"):
        whole, by_part = [], {name: [] for name in ("background", *FAMILIES)}
        for (_, _, images, _), gt in zip(items, labels):
            a = decode_rgb(images["v2"][renderer]).astype(np.float32)
            b = decode_rgb(images["v4"][renderer]).astype(np.float32)
            delta = np.abs(b - a).mean(2)
            whole.append(float(delta.mean()))
            for name in by_part:
                region = gt == names.index(name)
                if region.sum() >= 64:
                    by_part[name].append(float(delta[region].mean()))
        pixel_change[renderer] = {"whole_frame": float(np.mean(whole)),
                                  **{name: (float(np.mean(v)) if v else None) for name, v in by_part.items()}}
    print("v4 - v2 mean absolute change:", json.dumps(pixel_change), flush=True)
    rng = np.random.default_rng(50)
    draws = rng.integers(0, len(items), size=(2000, len(items)))
    report = {"frames": len(items), "captures": sorted({c for c, *_ in items}), "pixel_change_v4_minus_v2": pixel_change,
              "models": {}}
    for spec in args.models:
        name, path = spec.split("=", 1)
        segmenter = Segmenter.from_checkpoint(path, args.device)
        ids = [segmenter.names.index(f) for f in FAMILIES]
        result = {"checkpoint": path}
        per_frame = {}
        for image_set in ("original", "v2", "v4"):
            for renderer in ("rt", "pt"):
                counts = np.zeros((len(FAMILIES), 3), dtype=np.int64)
                frame_means = []
                for (_, _, images, _), gt in zip(items, labels):
                    pred = segmenter(decode_rgb(images[image_set][renderer]))["mask"]
                    valid = gt != 255
                    frame = np.zeros((len(FAMILIES), 3), dtype=np.int64)
                    for k, family_id in enumerate(ids):
                        t, p = (gt == family_id) & valid, (pred == family_id) & valid
                        frame[k] = [int((t & p).sum()), int((p & ~t).sum()), int((t & ~p).sum())]
                    counts += frame
                    present = frame.sum(1) > 0
                    iou = frame[:, 0] / np.maximum(frame.sum(1), 1)
                    frame_means.append(float(iou[present].mean()) if present.any() else np.nan)
                iou = counts[:, 0] / np.maximum(counts.sum(1), 1)
                key = f"{image_set}_{renderer}"
                result[key] = {"miou8": float(iou.mean()), "core": float(iou[[0, 2, 3]].mean()),
                               "iou": dict(zip(FAMILIES, iou.round(4).tolist()))}
                per_frame[key] = np.array(frame_means)
        for renderer in ("rt", "pt"):
            for a, b in (("v4", "v2"), ("v2", "original")):
                result[f"{a}_minus_{b}_{renderer}"] = paired_difference(per_frame[f"{a}_{renderer}"],
                                                                        per_frame[f"{b}_{renderer}"], draws)
        report["models"][name] = result
        print(name, {k: round(100 * v["miou8"], 1) for k, v in result.items() if isinstance(v, dict) and "miou8" in v},
              {k: round(100 * v["mean"], 2) for k, v in result.items() if isinstance(v, dict) and "mean" in v},
              flush=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
