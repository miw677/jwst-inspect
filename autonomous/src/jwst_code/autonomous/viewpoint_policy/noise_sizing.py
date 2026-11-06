"""Feature noise for policy training (learn.py --feature-noise), sized from one perception model's measured changes
between its Raster and path-traced predictions of the same validation views (never the atlas: its images are the
policies' test set).

Per family, between the Raster and the path-traced prediction of each view (the policies train on Raster-like
features, so this is the change they meet under path tracing), after a floor (a family below that fraction of the
frame reads as absent):
  drop             P(absent under PT | present under Raster)
  extra            P(present under PT | absent under Raster)
  extra_fraction   the 10th and 90th percentiles of a false family's fraction (all families pooled)
  centroid_sd      per-axis standard deviation of the centroid change where both have the family
  fraction_log_sd  standard deviation of log(fraction PT / fraction Raster) where both have the family
The same against real time is reported beside it. Writes OUT_floor<f>.json per floor (the FeatureNoise configuration)
and OUT_report.json.

    python -m autonomous.viewpoint_policy.noise_sizing --dataset DIR --pred DIR --out PREFIX [--floors 0 0.001]
PRED holds the model's masks as <flight_id>/<step:08d>/<renderer>.png (eval.score's pred/<tag> folder of the val set).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from autonomous.viewpoint_policy.atlas import CLASSES

SCHEMA = "jwst-viewpoint-feature-noise-v1"
RENDERERS = ("raster", "rt", "pt")
FLOORS = (0.0, 0.001)
N = len(CLASSES)
_GRID: dict = {}


def features(mask) -> np.ndarray:
    """atlas.mask_features (min_patch_px 0) from three bincounts: the family's fraction and centroid in image units."""
    mask = np.asarray(mask)
    height, width = mask.shape
    if mask.shape not in _GRID:
        ys, xs = np.indices(mask.shape)
        _GRID[mask.shape] = (xs.reshape(-1).astype(np.float64), ys.reshape(-1).astype(np.float64))
    xs, ys = _GRID[mask.shape]
    flat = mask.reshape(-1).astype(np.int64)
    counts = np.bincount(flat, minlength=256)[1:N + 1]
    sx = np.bincount(flat, weights=xs, minlength=256)[1:N + 1]
    sy = np.bincount(flat, weights=ys, minlength=256)[1:N + 1]
    out = np.zeros(3 * N, dtype=np.float64)
    present = counts > 0
    safe = np.where(present, counts, 1)
    out[0::3] = np.where(present, counts / mask.size, 0)
    out[1::3] = np.where(present, 2.0 * (sx / safe + 0.5) / width - 1.0, 0)
    out[2::3] = np.where(present, 2.0 * (sy / safe + 0.5) / height - 1.0, 0)
    return out


def floored(vectors: np.ndarray, floor: float) -> np.ndarray:
    """Families below floor (fraction of the frame) read as absent: their three values become 0."""
    out = np.array(vectors, dtype=np.float64, copy=True)
    if floor > 0:
        out[np.repeat(out[:, 0::3] < floor, 3, axis=1)] = 0.0
    return out


def sizing(raster: np.ndarray, other: np.ndarray) -> dict:
    """The noise that turns Raster features (V, 24) into the other renderer's, per family."""
    fr, fo = raster[:, 0::3], other[:, 0::3]
    has_r, has_o = fr > 0, fo > 0
    both = has_r & has_o
    drop = [float((has_r[:, c] & ~has_o[:, c]).sum() / max(1, has_r[:, c].sum())) for c in range(N)]
    extra = [float((~has_r[:, c] & has_o[:, c]).sum() / max(1, (~has_r[:, c]).sum())) for c in range(N)]
    false = fo[~has_r & has_o]
    low, high = (np.percentile(false, [10, 90]) if false.size else (0.0, 0.0))
    dx, dy = other[:, 1::3] - raster[:, 1::3], other[:, 2::3] - raster[:, 2::3]
    centroid = [float(np.sqrt(np.mean(np.concatenate([dx[both[:, c], c], dy[both[:, c], c]]) ** 2)))
                if both[:, c].any() else 0.0 for c in range(N)]
    ratio = [float(np.std(np.log(fo[both[:, c], c] / fr[both[:, c], c]))) if both[:, c].sum() > 1 else 0.0
             for c in range(N)]
    return {"drop": dict(zip(CLASSES, drop)), "extra": dict(zip(CLASSES, extra)),
            "extra_fraction": [float(low), float(high)], "centroid_sd": dict(zip(CLASSES, centroid)),
            "fraction_log_sd": dict(zip(CLASSES, ratio)),
            "counts": {"views": int(len(raster)), "false_parts": int(false.size),
                       "both_present": dict(zip(CLASSES, [int(v) for v in both.sum(0)]))}}


def config(change: dict, *, floor: float, source: dict) -> dict:
    """A FeatureNoise configuration (learn.py --feature-noise) from one sizing; extra_fraction stays inside (0, 1)."""
    low, high = change["extra_fraction"]
    low = min(max(low, 1e-6), 0.5)
    return {"schema": SCHEMA, "source": {**source, "floor": floor, "change": "raster to pt"},
            **{key: change[key] for key in ("drop", "extra", "centroid_sd", "fraction_log_sd")},
            "extra_fraction": [low, min(max(high, low), 0.5)]}


def _view(job):
    from G2_benchmark.dataset.images import decode_mask

    folder, view = job
    return {renderer: features(decode_mask(folder / flight / f"{step:08d}" / f"{renderer}.png"))
            for renderer, (flight, step) in view.items()}


def views_of(rows: list[dict]) -> list[dict]:
    """{renderer: (flight_id, step)} per physical view of the val set that has all three renderers."""
    by_view: dict = {}
    for row in rows:
        if row["eval_set"] == "val" and row["duplicate_of"] is None:
            by_view.setdefault(row["physical_view_id"], {})[row["renderer"]] = (row["flight_id"], int(row["step"]))
    return [view for _, view in sorted(by_view.items()) if set(RENDERERS) <= set(view)]


def size(rows: list[dict], pred: Path, floors=FLOORS, workers: int = 4) -> dict:
    """{floor: {"pt": sizing, "rt": sizing}} over the views' masks under pred."""
    jobs = [(Path(pred), view) for view in views_of(rows)]
    if not jobs:
        raise ValueError("No val view has Raster, RT and PT rows")
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_view, jobs, chunksize=4))
    else:
        results = [_view(job) for job in jobs]
    stacked = {r: np.stack([v[r] for v in results]) for r in RENDERERS}
    out = {}
    for floor in floors:
        raster = floored(stacked["raster"], floor)
        out[floor] = {r: sizing(raster, floored(stacked[r], floor)) for r in ("pt", "rt")}
    return out


def main(argv=None) -> int:
    from G2_benchmark.dataset.tables import read_dataset

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="the segmentation dataset (rows.csv)")
    parser.add_argument("--pred", type=Path, required=True, help="the model's val masks (eval.score pred/<tag>)")
    parser.add_argument("--out", required=True, help="output prefix: <out>_floor<f>.json and <out>_report.json")
    parser.add_argument("--floors", type=float, nargs="+", default=list(FLOORS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    rows, _ = read_dataset(args.dataset)
    result = size(rows, args.pred, args.floors, args.workers)
    source = {"pred": str(args.pred.resolve()), "dataset": str(args.dataset.resolve())}
    report = {}
    for floor, changes in result.items():
        path = Path(f"{args.out}_floor{floor:g}.json")
        path.write_text(json.dumps(config(changes["pt"], floor=floor, source=source), indent=1) + "\n",
                        encoding="utf-8")
        report[f"{floor:g}"] = changes
        print(json.dumps({"floor": floor, "views": changes["pt"]["counts"]["views"], "wrote": str(path),
                          "drop_pt": {k: round(v, 3) for k, v in changes["pt"]["drop"].items()},
                          "extra_pt": {k: round(v, 3) for k, v in changes["pt"]["extra"].items()}}), flush=True)
    Path(f"{args.out}_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
