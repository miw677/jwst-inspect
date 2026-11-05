#!/usr/bin/env python3
"""E2: paired Tier 1 vs Tier 2 interval on the shared test split.

Rescores every checkpoint of both tiers on the same test frames through the trainer's own loader, SegDS and
evaluate() (fp32, labels at native resolution), keeps per-frame TP/FP/FN per class, and bootstraps frames in
pairs: one resample of frame indices is applied to every model, so the interval is on the difference, not on
two independent means. Reported: per matched seed (tier 2 seed k minus tier 1 seed k) and the seed-mean
difference, for mIoU_core and mIoU_all, with percentile intervals.

The two tiers stay separate claims under the alignment (Tier 1 from-scratch UNet, Tier 2 pretrained
DeepLabV3-R50); this measures the size and certainty of the gap on identical frames, nothing more.

    DATASET=... SPLITS=... DATASET_SEED=50 TAXONOMY=group2 RENDERER=rt IMG_W=1920 IMG_H=1080 DEV_ONLY=1 MLFLOW_ENABLED=0 \\
    python paired_tier_interval.py --out <dir> --tier1 1=<ckpt> 2=<ckpt> 3=<ckpt> --tier2 1=<ckpt> 2=<ckpt> 3=<ckpt> \\
        [--tier1-model unet] [--tier2-model deeplabv3_r50] [--n-boot 2000] [--max-frames N] [--workers 4]

Outputs under --out: summary.json, per_frame_stats.npz (frames x models x classes x [TP, FP, FN]), frames.txt,
paired_interval.md.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_trainer():
    for k in ("MODEL", "RESUME", "B3_MANIFEST"):
        os.environ.pop(k, None)
    os.environ.setdefault("MLFLOW_ENABLED", "0")
    os.environ.setdefault("DEV_ONLY", "1")
    spec = importlib.util.spec_from_file_location("perception_baseline_for_paired", os.path.join(HERE, "perception_baseline.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, HERE)
    spec.loader.exec_module(mod)
    return mod


def confusions_to_stats(frame_confs, nc):
    """list of metrics.Confusion -> array (frames, classes, 3) of TP, FP, FN."""
    out = np.zeros((len(frame_confs), nc, 3), dtype=np.int64)
    for i, fc in enumerate(frame_confs):
        m = np.asarray(fc.m, dtype=np.int64)
        tp = np.diag(m)
        out[i, :, 0] = tp
        out[i, :, 1] = m.sum(0) - tp
        out[i, :, 2] = m.sum(1) - tp
    return out


def miou_from_stats(stats, class_ids):
    """stats: (classes, 3) aggregated. Mean IoU over class_ids that have support or predictions; None if none."""
    vals = []
    for c in class_ids:
        tp, fp, fn = stats[c]
        u = tp + fp + fn
        if u > 0:
            vals.append(tp / u)
    return float(np.mean(vals)) if vals else None


def paired_bootstrap(stats, pairs, core_ids, obj_ids, n_boot=2000, alpha=0.05, seed=0):
    """stats: dict name -> (frames, classes, 3). pairs: list of (name_tier2, name_tier1, label).

    One frame resample per draw, shared by every model. Returns point estimates and percentile intervals for
    each pair's difference and for the seed-mean difference, on mIoU_core and mIoU_all.
    """
    names = list(stats)
    n = next(iter(stats.values())).shape[0]
    rng = np.random.default_rng(seed)
    full = {k: stats[k].sum(0) for k in names}

    def metrics(agg):
        return {"mIoU_core": miou_from_stats(agg, core_ids), "mIoU_all": miou_from_stats(agg, obj_ids)}

    point = {k: metrics(full[k]) for k in names}
    draws = {lab: {"mIoU_core": [], "mIoU_all": []} for _, _, lab in pairs}
    draws["seed_mean"] = {"mIoU_core": [], "mIoU_all": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        agg = {k: stats[k][idx].sum(0) for k in names}
        m = {k: metrics(agg[k]) for k in names}
        for metric in ("mIoU_core", "mIoU_all"):
            diffs = []
            for a, b, lab in pairs:
                if m[a][metric] is None or m[b][metric] is None:
                    continue
                d = m[a][metric] - m[b][metric]
                draws[lab][metric].append(d)
                diffs.append(d)
            if diffs:
                draws["seed_mean"][metric].append(float(np.mean(diffs)))

    def interval(vals):
        if not vals:
            return None
        v = np.sort(np.asarray(vals))
        return {"lo": float(v[int(alpha / 2 * len(v))]), "hi": float(v[min(len(v) - 1, int((1 - alpha / 2) * len(v)))]),
                "level": 1 - alpha, "n_boot": len(v), "share_positive": float((v > 0).mean())}

    result = {"n_frames": n, "n_boot": n_boot, "alpha": alpha, "seed": seed, "method": "paired percentile bootstrap over frames (one resample per draw shared by all models)",
              "point": point, "differences": {}}
    for a, b, lab in pairs:
        result["differences"][lab] = {metric: {"point": (point[a][metric] - point[b][metric]) if point[a][metric] is not None and point[b][metric] is not None else None,
                                               "interval": interval(draws[lab][metric])} for metric in ("mIoU_core", "mIoU_all")}
    sm = {}
    for metric in ("mIoU_core", "mIoU_all"):
        pts = [point[a][metric] - point[b][metric] for a, b, _ in pairs if point[a][metric] is not None and point[b][metric] is not None]
        sm[metric] = {"point": float(np.mean(pts)) if pts else None, "interval": interval(draws["seed_mean"][metric])}
    result["differences"]["seed_mean"] = sm
    return result


def parse_ckpts(specs):
    out = {}
    for s in specs:
        k, p = s.split("=", 1)
        out[int(k)] = os.path.abspath(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier1", nargs="+", required=True, metavar="K=CKPT")
    ap.add_argument("--tier2", nargs="+", required=True, metavar="K=CKPT")
    ap.add_argument("--tier1-model", default="unet", choices=("unet", "deeplabv3_r50"))
    ap.add_argument("--tier2-model", default="deeplabv3_r50", choices=("unet", "deeplabv3_r50"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--max-frames", type=int, default=0, help="smoke runs only; the record needs the whole split")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    import torch
    pb = load_trainer()
    M = pb.M
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pb.configure_device(dev)
    items = pb.index_dataset()
    if pb.ROMAN_QUARANTINE:
        raise SystemExit("ROMAN QUARANTINE: this script scores JWST test frames only")
    te = [x for x in items if x[3] == "test"]
    if a.max_frames:
        te = te[: a.max_frames]
    if not te:
        raise SystemExit("no test frames")
    frames = [os.path.basename(x[0]) for x in te]
    loader = torch.utils.data.DataLoader(pb.SegDS(te, native=True), batch_size=1, shuffle=False, num_workers=a.workers, pin_memory=dev == "cuda")
    nc = pb.NUM_CLASSES
    id2name = {v: k for k, v in pb.NAME2ID.items()}
    core_ids = [pb.NAME2ID[c] for c in pb.CORE_CLASSES]
    obj_ids = [i for i, n in id2name.items() if n != id2name.get(M.BACKGROUND_ID)]

    tiers = {"tier1": (a.tier1_model, parse_ckpts(a.tier1)), "tier2": (a.tier2_model, parse_ckpts(a.tier2))}
    stats, models = {}, {}
    for tier, (model, ckpts) in tiers.items():
        for k, ckpt in sorted(ckpts.items()):
            name = f"{tier}_seed{k}"
            t0 = time.time()
            net = pb.UNet(nc) if model == "unet" else pb.DeepLabR50(nc, weights="random_init")
            net.load_state_dict(torch.load(ckpt, map_location="cpu"))
            net.to(dev).eval()
            miou, summary, frame_confs = pb.evaluate(net, loader, dev, full=True)
            stats[name] = confusions_to_stats(frame_confs, nc)
            models[name] = {"tier": tier, "model": model, "seed": k, "checkpoint": ckpt, "checkpoint_sha256": sha256(ckpt),
                            "mIoU_core": summary["mIoU_core"], "mIoU_all": summary["mIoU_all"],
                            "per_class_IoU": {n: v["IoU"] for n, v in summary["per_class"].items()}, "seconds": round(time.time() - t0, 1)}
            pb.log(f"{name}: core={summary['mIoU_core']:.4f} all={summary['mIoU_all']:.4f} frames={len(frame_confs)} {models[name]['seconds']}s")
            del net
            if dev == "cuda":
                torch.cuda.empty_cache()
    seeds = sorted(set(tiers["tier1"][1]) & set(tiers["tier2"][1]))
    pairs = [(f"tier2_seed{k}", f"tier1_seed{k}", f"seed{k}") for k in seeds]
    boot = paired_bootstrap(stats, pairs, core_ids, obj_ids, n_boot=a.n_boot)
    for name, st in stats.items():  # the aggregated stats must reproduce evaluate()'s headline
        assert abs(miou_from_stats(st.sum(0), core_ids) - models[name]["mIoU_core"]) < 1e-9, name

    names = list(stats)
    np.savez_compressed(os.path.join(a.out, "per_frame_stats.npz"), stats=np.stack([stats[n] for n in names]), models=np.array(names), frames=np.array(frames))
    with open(os.path.join(a.out, "frames.txt"), "w") as f:
        f.write("\n".join(frames) + "\n")
    summary = {"schema": "g2-paired-tier-interval-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "dataset_fingerprint": pb.dataset_fingerprint(items), "split_fingerprint": M.split_fingerprint(items, pb.SPLIT_KEY), "split_source": pb.SPLIT_KEY,
               "class_table_digest": pb.class_table_digest(), "core_classes": list(pb.CORE_CLASSES), "img": f"{pb.IMG_W}x{pb.IMG_H}", "taxonomy": pb.TAXONOMY, "renderer": pb.RENDERER,
               "n_test_frames": len(te), "subset": bool(a.max_frames), "device": dev, "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "models": models, "paired_bootstrap": boot}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    lines = ["| pair | core: tier 2 - tier 1 | 95% interval | all: tier 2 - tier 1 | 95% interval |", "| --- | --- | --- | --- | --- |"]
    for lab, d in boot["differences"].items():
        c, al = d["mIoU_core"], d["mIoU_all"]
        fmt = lambda x: "n/a" if x is None else f"{x:+.3f}"
        iv = lambda x: "n/a" if not x else f"{x['lo']:+.3f} to {x['hi']:+.3f}"
        lines.append(f"| {lab} | {fmt(c['point'])} | {iv(c['interval'])} | {fmt(al['point'])} | {iv(al['interval'])} |")
    with open(os.path.join(a.out, "paired_interval.md"), "w") as f:
        f.write(f"Paired bootstrap over {len(te)} test frames, {a.n_boot} draws, one frame resample per draw shared by all six checkpoints.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
