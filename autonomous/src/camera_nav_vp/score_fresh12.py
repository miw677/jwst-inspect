"""Score segmentation checkpoints on Christian's fresh-view pairs: his scene, path traced (and Raster), his metric and ours.

Step 0 of the camera-navigation integration (does our segmenter transfer to his scene?), reusing his finished test
instead of rendering new views. His fresh-view confirmation of 2026-10-18 (fresh-eval016-023-full.tar.gz, extracted
to PAIRS_ROOT) holds 12 views of his scene, each rendered with real-time path tracing (rgb_rt.png) and 128-sample path
tracing (rgb_pt.png) from the same registered camera, one shared family truth per view (gt_shared/component_ids.png
with component_labels.json: the 10-family table, 255 unlabelled), and the prediction masks of his two U-Nets (the
delivered mixed004 and the updated native020, the one his loop flies). With --raster-root (render_set.py --fresh
output) a third arm joins: his own fast science raster at the same cameras (frames/<capture>/rgb_raster.png), scored
against the same shared truth, so every model's Raster-vs-path-traced gap is measured on identical views.

Every model's images are pooled into one 10x10 confusion per arm (rows truth, columns prediction; truth ids remapped
by family name, truth 255 not scored, as his scorer does), and Group 2's metrics.summarize gives:
  mIoU_core    his "core IoU": the mean IoU of mirror, sunshield and bus (union-zero classes omitted);
  bus          his second gate metric;
  mIoU_8class  ours: the mean IoU of the 8 scored families with a nonzero union;
  every family's IoU.
His two models are re-scored from their stored masks (no inference): the values must equal his paired-evaluation.json
pooled results, which checks that this scorer and his agree. On the Raster arm his updated model runs through his own
portable bundle (--his-bundle: inference.Segmenter, 1920x1080 bicubic input), checked first against his stored
masks of one view. Our checkpoints segment every image as in flight (G2_benchmark Segmenter: the full native
2464x2056 frame, fp32, the checkpoint's logit bias). Paired differences between models get a 95% interval from a
view bootstrap (the same view draws for every model and arm).

Usage (jwst-base python, a checkout's autonomous/src/jwst_code on PYTHONPATH):
  python score_fresh12.py PAIRS_ROOT OUT NAME=CHECKPOINT [NAME=CHECKPOINT ...] [--raster-root DIR] [--his-bundle DIR]
         [--device cpu] [--limit N]
Writes OUT/fresh12_scores.json (pooled summaries and confusions per model and arm, the checks against his values,
the paired differences) and OUT/per_view.csv (core and 8-class IoU of every model, view and arm).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PT_ARMS = ("rt", "pt")                               # real-time path tracing, 128-sample path tracing
HIS = ("baseline_mixed004", "candidate_native020")   # delivered, updated (deployed)
HIS_BUNDLE_MODEL = "candidate_native020"
FAMILIES = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")


def views(root: Path, limit: int | None) -> list[Path]:
    found = sorted(p for p in (root / "pairs").glob("capture_*_repeat0") if p.is_dir())
    if not found:
        raise SystemExit(f"no capture_*_repeat0 folders under {root / 'pairs'}")
    return found[:limit] if limit else found


def truth(view: Path, table: dict) -> np.ndarray:
    """The view's family ids in TABLE's ids (remapped by name), 255 where the truth is unlabelled."""
    labels = json.loads((view / "gt_shared" / "component_labels.json").read_text(encoding="utf-8"))
    if labels["ignore_id"] != 255 or not set(labels["class_ids"]) <= set(table):
        raise ValueError(f"{view}: family vocabulary differs from the model table")
    raw = np.asarray(Image.open(view / "gt_shared" / "component_ids.png"))
    if raw.dtype != np.uint8 or raw.ndim != 2:
        raise ValueError(f"{view}: expected a uint8 family-id mask")
    out = np.full(raw.shape, 255, dtype=np.uint8)
    known = raw == 255
    for name, source in labels["class_ids"].items():
        out[raw == source] = table[name]
        known |= raw == source
    if not known.all():
        raise ValueError(f"{view}: unknown family ids in the truth")
    return out


def confusion(target: np.ndarray, pred: np.ndarray, n: int = 10) -> np.ndarray:
    valid = target != 255
    return np.bincount(target[valid].astype(np.int64) * n + pred[valid].astype(np.int64),
                       minlength=n * n).reshape(n, n)


def summary(matrix: np.ndarray, id2name: dict) -> dict:
    from G2_benchmark.models import metrics as M
    from G2_benchmark.models.taxonomy import CORE_NAMES

    conf = M.Confusion(len(matrix))
    conf.m = matrix.tolist()
    out = M.summarize(conf, id2name, CORE_NAMES)
    present = [out["per_class"][f]["IoU"] for f in FAMILIES if f in out["per_class"]]
    out["mIoU_8class"] = float(np.mean(present)) if present else None
    out["bus_IoU"] = out["per_class"].get("bus", {}).get("IoU")
    return out


def mean_iou(matrix: np.ndarray, table: dict, names) -> float | None:
    """summarize's rule in numpy (for the bootstrap): the mean IoU of NAMES with a nonzero union."""
    vals = []
    for name in names:
        c = table[name]
        union = matrix[c].sum() + matrix[:, c].sum() - matrix[c, c]
        if union:
            vals.append(matrix[c, c] / union)
    return float(np.mean(vals)) if vals else None


def core(matrix: np.ndarray, table: dict) -> float | None:
    return mean_iou(matrix, table, ("sunshield", "mirror", "bus"))


def his_segmenter(bundle: Path, device: str):
    """His portable bundle's Segmenter (inference.py beside manifest.json), verified by its own manifest hash."""
    spec = importlib.util.spec_from_file_location("cnav_his_unet_inference", bundle / "inference.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(bundle))                  # his inference imports its unet_model beside it, maybe lazily
    spec.loader.exec_module(module)
    manifest = bundle / "manifest.json"
    return module.Segmenter(manifest, hashlib.sha256(manifest.read_bytes()).hexdigest(), device)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="*", help="NAME=CHECKPOINT of our models")
    parser.add_argument("--raster-root", type=Path, help="render_set.py --fresh output: adds the Raster arm")
    parser.add_argument("--his-bundle", type=Path, help="his updated U-Net's portable bundle (Raster arm inference)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N views (a smoke)")
    parser.add_argument("--boot-n", type=int, default=int(os.environ.get("R2P_BOOTSTRAP_N", "1000")))
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()
    import torch
    from G2_benchmark.dataset.images import decode_rgb
    from G2_benchmark.models.infer import Segmenter, require_device
    from G2_benchmark.models.taxonomy import class_table

    if args.device == "cpu" and os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    device = require_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    chosen = views(args.pairs, args.limit)
    first = json.loads((chosen[0] / "gt_shared" / "component_labels.json").read_text(encoding="utf-8"))
    table = dict(first["class_ids"])
    class_table(table)                                   # refuses anything but the 10-family table
    id2name = {v: k for k, v in table.items()}
    targets = {v.name: truth(v, table) for v in chosen}
    arms = PT_ARMS + (("raster",) if args.raster_root else ())

    def image_path(v: Path, arm: str) -> Path:
        return args.raster_root / "frames" / v.name / "rgb_raster.png" if arm == "raster" else v / f"rgb_{arm}.png"

    per_view, checks, timing = {}, {}, {}           # per_view: model -> arm -> view -> 10x10
    # His two models: their stored masks, in the class table of their own paired-evaluation.json.
    for model in HIS:
        receipt = json.loads((args.pairs / model / "paired-evaluation.json").read_text(encoding="utf-8"))
        to_table = np.full(256, 255, dtype=np.uint8)
        for name, cid in receipt["classes"].items():
            to_table[cid] = table[name]
        per_view[model] = {arm: {} for arm in PT_ARMS}
        for v in chosen:
            for arm in PT_ARMS:
                pred = to_table[np.asarray(Image.open(args.pairs / model / v.name / f"prediction_{arm}.png"))]
                per_view[model][arm][v.name] = confusion(targets[v.name], pred)
        checks[model] = {"his_pooled_mIoU_core": {arm: receipt.get("pooled", {}).get(arm, {}).get("mIoU_core")
                                                  for arm in PT_ARMS}}
    # His updated model on the Raster arm, through his own bundle, after reproducing one stored mask.
    if args.raster_root and args.his_bundle:
        his = his_segmenter(args.his_bundle, args.device)
        v0 = chosen[0]
        stored = np.asarray(Image.open(args.pairs / HIS_BUNDLE_MODEL / v0.name / "prediction_pt.png"))
        again = his.observe(decode_rgb(v0 / "rgb_pt.png"))["ids"]
        agree = float((again == stored).mean())
        checks[HIS_BUNDLE_MODEL]["bundle_reproduces_stored_pt_mask_view0"] = agree
        print(f"his bundle vs his stored mask (view 0, pt): {100 * agree:.3f}% pixels equal", flush=True)
        if agree < 0.99:
            raise SystemExit("his bundle does not reproduce his stored predictions; not scoring it on Raster")
        per_view[HIS_BUNDLE_MODEL]["raster"] = {
            v.name: confusion(targets[v.name], his.observe(decode_rgb(image_path(v, "raster")))["ids"]) for v in chosen}
        del his

    # Ours: segment every image with each checkpoint.
    for spec in args.models:
        name, path = spec.split("=", 1)
        segmenter = Segmenter.from_checkpoint(path, device)
        to_table = np.full(256, 255, dtype=np.uint8)
        for cid, cname in enumerate(segmenter.names):
            to_table[cid] = table[cname]
        per_view[name] = {arm: {} for arm in arms}
        start = time.monotonic()
        for v in chosen:
            for arm in arms:
                pred = to_table[segmenter(decode_rgb(image_path(v, arm)))["mask"]]
                per_view[name][arm][v.name] = confusion(targets[v.name], pred)
            print(f"{name} {v.name}: core " + " ".join(f"{arm} {core(per_view[name][arm][v.name], table):.3f}"
                                                        for arm in arms), flush=True)
        timing[name] = {"checkpoint": path, "images": len(arms) * len(chosen), "wall_s": round(time.monotonic() - start, 1)}
        del segmenter

    names = list(per_view)
    pooled = {m: {arm: sum(per_view[m][arm].values()) for arm in per_view[m]} for m in names}
    result = {"schema": "g3-camera-nav-fresh12-v2", "pairs_root": str(args.pairs), "raster_root": str(args.raster_root)
              if args.raster_root else None, "views": [v.name for v in chosen], "arms": list(arms),
              "device": str(device), "timing": timing, "models": {}}
    for m in names:
        result["models"][m] = {arm: {"summary": summary(pooled[m][arm], id2name),
                                     "pooled_confusion": pooled[m][arm].tolist()} for arm in pooled[m]}
        if m in checks:
            mine = {arm: result["models"][m][arm]["summary"]["mIoU_core"] for arm in PT_ARMS}
            reported = checks[m]["his_pooled_mIoU_core"]
            checks[m].update(this_scorer=mine, equal=all(
                reported[a] is not None and abs(reported[a] - mine[a]) < 1e-12 for a in PT_ARMS)
                if args.limit is None else None)
            result["models"][m]["check_against_his_receipt"] = checks[m]

    # Paired differences of pooled core IoU and 8-class mIoU (each later model minus each earlier one: his two first,
    # then ours in the order given), from a view bootstrap shared by every model and arm.
    rng = np.random.default_rng(args.seed)
    keys = [v.name for v in chosen]
    draws = rng.integers(0, len(keys), size=(args.boot_n, len(keys)))
    stacks = {(m, arm): np.stack([per_view[m][arm][k] for k in keys]) for m in names for arm in per_view[m]}

    def stat(m, arm, idx, which):
        total = stacks[(m, arm)][np.asarray(idx)].sum(axis=0)
        return core(total, table) if which == "core" else mean_iou(total, table, FAMILIES)

    diffs = {}
    for i, a in enumerate(names):
        for b in names[:i]:
            for arm in arms:
                if (a, arm) not in stacks or (b, arm) not in stacks:
                    continue
                for which in ("core", "8class"):
                    point = stat(a, arm, range(len(keys)), which) - stat(b, arm, range(len(keys)), which)
                    boot = [stat(a, arm, d, which) - stat(b, arm, d, which) for d in draws] if args.boot_n else []
                    diffs[f"{a} - {b} | {arm} | {which}"] = {
                        "point": point, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                        if boot else None}
    # Each model's renderer gap on identical views: path traced minus Raster.
    for m in names:
        for arm in PT_ARMS:
            if (m, "raster") in stacks and (m, arm) in stacks:
                for which in ("core", "8class"):
                    point = stat(m, arm, range(len(keys)), which) - stat(m, "raster", range(len(keys)), which)
                    boot = [stat(m, arm, d, which) - stat(m, "raster", d, which) for d in draws] if args.boot_n else []
                    diffs[f"{m} | {arm} - raster | {which}"] = {
                        "point": point, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                        if boot else None}
    result["paired_differences"] = diffs
    result["bootstrap"] = {"unit": "view", "n": args.boot_n, "seed": args.seed}
    (args.out / "fresh12_scores.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    with open(args.out / "per_view.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "arm", "view", "mIoU_core", "mIoU_8class", "bus_IoU"])
        for m in names:
            for arm in per_view[m]:
                for k in keys:
                    s = summary(per_view[m][arm][k], id2name)
                    w.writerow([m, arm, k, s["mIoU_core"], s["mIoU_8class"], s["bus_IoU"]])
    header = "".join(f"  core {arm:6s}" for arm in arms) + "".join(f"  8cls {arm:6s}" for arm in arms)
    print(f"\n{'model':24s}{header}")
    for m in names:
        cells = [result["models"][m].get(arm, {}).get("summary", {}).get(key) for key in ("mIoU_core", "mIoU_8class")
                 for arm in arms]
        print(f"{m:24s}" + "".join(f"  {100 * c:11.1f}" if c is not None else "          n/a" for c in cells))
    for m in HIS:
        print(m, "matches his receipt:", {k: v for k, v in checks[m].items() if k != "his_pooled_mIoU_core"})


if __name__ == "__main__":
    main()
