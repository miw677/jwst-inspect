"""R2P gap of segmentation models, and how a training change (for example domain randomization) moves it.

The gap of a model is how much its pooled IoU changes from the rasterized image of a view to the path-traced image of
the same view: pt - raster for the Raster lane, rt - raster for the RTX real-time mode, and pt - rt, the harness's own
pair. Inputs are per_frame.csv files written by G2_benchmark.eval.score (own-mask rows, duplicates left out); every
model must have scored the same frames, so each view is paired across renderers and across models.

Arms are named, ordered lists of model ids (for example three training seeds without randomization and the same
three seeds with it). An arm's value is the mean over its models of each model's pooled metric. A comparison
subtracts a reference arm from another arm, for every renderer's score and every gap; the models of two arms are
also paired by position (seed with seed) and each pair's point difference is reported, so one seed cannot carry the
mean unnoticed.

Intervals are eval.summary's cluster block bootstrap: view clusters are resampled, with the same draws for every
renderer, model and arm (bootstrap_sums with one seed over the same sorted clusters), so every difference is paired;
percentile intervals at level 1 - alpha. Metrics: mIoU_8class and mIoU_core (summarize's means, zero-union classes
skipped) and the IoU of each scored class.

Usage from the package root:
    python -m G2_benchmark.eval.r2p_gap --per-frame <eval>/unet_ft/test/per_frame.csv [...] \
        --arm baseline=unet_ft/base_s50,unet_ft/base_s51 --arm randomized=unet_ft/dr_s50,unet_ft/dr_s51 \
        --reference baseline --out <new folder>
Writes r2p_gap.csv (one row per eval set, arm or comparison, model, metric and quantity) and r2p_gap.json (inputs
with their sha256, arms, settings and every row).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np

from G2_benchmark.dataset.tables import RENDERERS, write_csv, write_json
from G2_benchmark.eval import summary as S
from G2_benchmark.eval.score import read_per_frame
from G2_benchmark.models.taxonomy import CORE_NAMES


SCHEMA = "g3-seg-r2p-gap-v1"
CSV_NAME, JSON_NAME = "r2p_gap.csv", "r2p_gap.json"
# (quantity, minuend renderer, subtrahend renderer); a gap is written only when the eval set holds both renderers.
GAPS = (("gap_pt_minus_raster", "pt", "raster"), ("gap_rt_minus_raster", "rt", "raster"), ("gap_pt_minus_rt", "pt", "rt"))
FIELDS = ("eval_set", "row_kind", "arm", "reference_arm", "model_id", "metric", "quantity", "value", "ci_lo", "ci_hi",
          "pair_min", "pair_max", "pairs_same_sign", "n_models", "n_views", "n_clusters", "n_boot")


def load_frames(paths) -> dict[str, dict[str, list[dict]]]:
    """{eval_set: {model_id: own-mask, non-duplicate per-frame rows}} from per_frame.csv files."""
    frames: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for path in paths:
        for row in read_per_frame(path):
            if row["mask_scope"] == "own" and not row["duplicate_of"]:
                frames[row["eval_set"]][row["model_id"]].append(row)
    return {eval_set: dict(models) for eval_set, models in frames.items()}


def metric_ids(table_names: list[str]) -> dict[str, list[int]]:
    """Class ids per metric: mIoU_8class over the scored families, mIoU_core over the core ones, IoU_<class> each."""
    scored = [c for c, name in enumerate(table_names) if name not in ("background", "inspector")]
    out = {"mIoU_8class": scored, "mIoU_core": [c for c in scored if table_names[c] in CORE_NAMES]}
    out.update({f"IoU_{table_names[c]}": [c] for c in scored})
    return out


def model_draws(frames: list[dict], clusters: list[str], renderers: list[str], ids: dict[str, list[int]], *,
                n_boot: int, seed: int) -> dict[str, dict[str, tuple[float, np.ndarray]]]:
    """{metric: {renderer: (pooled value, n_boot draws)}} of one model on one eval set."""
    stack = S.cluster_matrices(frames, clusters, renderers)
    boot = S.bootstrap_sums(stack, n_boot, seed)
    pooled = stack.sum(0)
    out: dict[str, dict[str, tuple[float, np.ndarray]]] = {}
    for metric, class_ids in ids.items():
        out[metric] = {}
        for lane, renderer in enumerate(renderers):
            point = float(S.mean_iou(pooled[lane], class_ids))
            out[metric][renderer] = (point, S.mean_iou(boot[:, lane], class_ids))
    return out


def gap_rows(frames_by_model: dict[str, list[dict]], arms: dict[str, list[str]], reference: str | None,
             eval_set: str, table_names: list[str], *, n_boot: int = S.N_BOOT, seed: int = 0,
             alpha: float = S.ALPHA) -> list[dict]:
    """Every row of one eval set: per model, per arm (mean over its models) and per comparison with the reference."""
    wanted = [model for models in arms.values() for model in models]
    missing = sorted(set(wanted) - set(frames_by_model))
    if missing:
        raise ValueError(f"{eval_set}: no per-frame rows for {missing}")
    keys = {model: sorted(row["row_id"] for row in frames_by_model[model]) for model in wanted}
    first = wanted[0]
    if any(keys[model] != keys[first] for model in wanted):
        raise ValueError(f"{eval_set}: the models did not score the same frames")
    frames = frames_by_model[first]
    renderers = [name for name in RENDERERS if any(row["renderer"] == name for row in frames)]
    clusters = sorted({row["view_cluster"] for row in frames})
    views = len({row["physical_view_id"] for row in frames})
    ids = metric_ids(table_names)
    draws = {model: model_draws(frames_by_model[model], clusters, renderers, ids, n_boot=n_boot, seed=seed)
             for model in wanted}
    head = {"eval_set": eval_set, "n_views": views, "n_clusters": len(clusters), "n_boot": n_boot}
    gaps = [(name, a, b) for name, a, b in GAPS if a in renderers and b in renderers]

    def quantities(per_metric):
        """{quantity: (point, draws)} for one model or arm and one metric."""
        out = {f"score_{renderer}": per_metric[renderer] for renderer in renderers}
        for name, a, b in gaps:
            out[name] = (per_metric[a][0] - per_metric[b][0], per_metric[a][1] - per_metric[b][1])
        return out

    def arm_values(models, metric):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # a class absent from every frame stays NaN
            per_metric = {renderer: (float(np.mean([draws[m][metric][renderer][0] for m in models])),
                                     np.nanmean(np.stack([draws[m][metric][renderer][1] for m in models]), axis=0))
                          for renderer in renderers}
        return quantities(per_metric)

    rows = []
    for arm, models in arms.items():
        for model in models:
            for metric in ids:
                for quantity, (point, boot) in quantities(draws[model][metric]).items():
                    rows.append(_row(head, "model", arm, None, model, metric, quantity, point, boot, alpha, n_models=1))
        for metric in ids:
            for quantity, (point, boot) in arm_values(models, metric).items():
                rows.append(_row(head, "arm", arm, None, "", metric, quantity, point, boot, alpha,
                                 n_models=len(models)))
    if reference is not None:
        base = arms[reference]
        for arm, models in arms.items():
            if arm == reference:
                continue
            if len(models) != len(base):
                raise ValueError(f"arm {arm} has {len(models)} models and the reference {reference} {len(base)}; "
                                 "comparisons pair them by position")
            for metric in ids:
                ours, theirs = arm_values(models, metric), arm_values(base, metric)
                for quantity in ours:
                    pairs = [quantities(draws[m][metric])[quantity][0] - quantities(draws[r][metric])[quantity][0]
                             for m, r in zip(models, base, strict=True)]
                    finite = [float(value) for value in pairs if np.isfinite(value)]
                    rows.append(_row(head, "difference", arm, reference, "", metric, quantity,
                                     ours[quantity][0] - theirs[quantity][0], ours[quantity][1] - theirs[quantity][1],
                                     alpha, n_models=len(models), pair_min=min(finite) if finite else None,
                                     pair_max=max(finite) if finite else None,
                                     pairs_same_sign=len({np.sign(value) for value in finite}) == 1 if finite else None))
    return rows


def write_gaps(per_frame_paths, arms: dict[str, list[str]], reference: str | None, out_dir, *,
               n_boot: int = S.N_BOOT, seed: int = 0, alpha: float = S.ALPHA, table_names: list[str] | None = None) -> dict:
    """Write r2p_gap.csv and r2p_gap.json for every eval set found in the inputs; return {'csv', 'json'} paths."""
    if reference is not None and reference not in arms:
        raise ValueError(f"reference arm {reference!r} is not one of {sorted(arms)}")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"r2p_gap output folder is not empty: {out_dir}")
    frames = load_frames(per_frame_paths)
    if not frames:
        raise ValueError("the per-frame files hold no own-mask rows")
    names = table_names or _class_names(per_frame_paths[0])
    rows = []
    for eval_set in sorted(frames):
        rows += gap_rows(frames[eval_set], arms, reference, eval_set, names, n_boot=n_boot, seed=seed, alpha=alpha)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out_dir / CSV_NAME, "json": out_dir / JSON_NAME}
    write_csv(paths["csv"], rows, FIELDS)
    write_json(paths["json"], {
        "schema": SCHEMA, "inputs": [{"path": str(path), "sha256": _sha256(path)} for path in per_frame_paths],
        "arms": arms, "reference_arm": reference, "n_boot": n_boot, "bootstrap_seed": seed, "alpha": alpha,
        "eval_sets": sorted(frames), "gaps": [name for name, _, _ in GAPS], "classes": names,
        "method": "cluster block bootstrap over view clusters (eval.summary), the same draws for every renderer, "
                  "model and arm; arm value = mean over its models of the pooled metric; percentile intervals",
        "rows": rows})
    return paths


# ========================================================================================================
# HELPERS AND CLI
# ========================================================================================================
def _row(head: dict, kind: str, arm: str, reference, model: str, metric: str, quantity: str, point: float,
         boot: np.ndarray, alpha: float, *, n_models: int, pair_min=None, pair_max=None, pairs_same_sign=None) -> dict:
    low, high = S.percentile_ci(boot, alpha)
    return {**head, "row_kind": kind, "arm": arm, "reference_arm": reference, "model_id": model, "metric": metric,
            "quantity": quantity, "value": point if np.isfinite(point) else None, "ci_lo": low, "ci_hi": high,
            "pair_min": pair_min, "pair_max": pair_max, "pairs_same_sign": pairs_same_sign, "n_models": n_models}


def _class_names(path) -> list[str]:
    """Class names in id order from a per-frame header's gt_px_<name> columns."""
    with Path(path).open(encoding="utf-8") as stream:
        header = stream.readline().strip().split(",")
    return [column[len("gt_px_"):] for column in header if column.startswith("gt_px_")]


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _arm(text: str) -> tuple[str, list[str]]:
    name, _, models = text.partition("=")
    members = [model.strip() for model in models.split(",") if model.strip()]
    if not name or not members or len(set(members)) != len(members):
        raise argparse.ArgumentTypeError(f"--arm takes NAME=model_id[,model_id...] with distinct ids, not {text!r}")
    return name, members


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-frame", type=Path, nargs="+", required=True, help="per_frame.csv files of eval.score")
    parser.add_argument("--arm", type=_arm, action="append", required=True, metavar="NAME=MODEL[,MODEL...]")
    parser.add_argument("--reference", help="arm the others are compared with (default: no comparison)")
    parser.add_argument("--out", type=Path, required=True, help="new or empty output folder")
    parser.add_argument("--n-boot", type=int, default=S.N_BOOT)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument("--alpha", type=float, default=S.ALPHA)
    args = parser.parse_args(argv)
    arms = dict(args.arm)
    if len(arms) != len(args.arm):
        parser.error("arm names must be distinct")
    paths = write_gaps(args.per_frame, arms, args.reference, args.out, n_boot=args.n_boot, seed=args.seed,
                       alpha=args.alpha)
    print(json.dumps({key: str(value) for key, value in paths.items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
