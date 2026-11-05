#!/usr/bin/env python3
"""Paired renderer-fidelity evaluation for the perception baseline (G2-06 -> G3 R2P).

Scores one trained checkpoint on the SAME held-out frames under both renderer arms of
the Factory's counterfactual pair, and reports the per-frame paired difference.

Why paired. rgb_rt and rgb_pt are the same geometry, the same camera and the same frame
ids, so each frame yields a matched observation and the difference cancels frame
difficulty. That matters at this dataset size: comparing two independent means over a
2-frame test split is uninformative, while 20 paired frames from a rotation sweep
support an interval.

Naming. The arms are `realtime` (RealTimePathTracing) and `pathtraced` (PathTracing,
128 spp). Both are path tracers - the first is the fast, low-sample, denoised mode. This
script therefore measures a SAMPLE-BUDGET / FIDELITY gap, not a rasterized-to-path-traced
gap, and the metric is named accordingly. See the open question at the top of
notebooks/fidelity_gap.ipynb before quoting any of this as "the R2P gap".

  CKPT=/path/unet_best.pt DATASET=/data/shared/datasets/jwst_synth_v0.1 \
    DATASET_SEED=20260627 IMG_SIZE=1024 python eval_fidelity_gap.py
"""
import datetime as dt
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# perception_baseline builds its config from the environment at import time, so the
# renderer knob is irrelevant here - both arms are indexed explicitly below.
import perception_baseline as PB  # noqa: E402
import metrics as M  # noqa: E402

CKPT = PB.knob("CKPT", "")
OUT = PB.knob("OUT", os.path.dirname(CKPT) or ".")
ARMS = ("rt", "pt")
ARM_NAME = {"rt": "realtime", "pt": "pathtraced"}


def score_arm(net, items, dev):
    """Per-frame confusion matrices for one renderer arm, in dataset order."""
    id2name = {v: k for k, v in PB.NAME2ID.items()}
    loader = torch.utils.data.DataLoader(PB.SegDS(items), batch_size=1, shuffle=False,
                                         num_workers=PB.knob("WORKERS", 2, int))
    total, per_frame = M.Confusion(PB.NUM_CLASSES), []
    net.eval()
    with torch.no_grad():
        for (rgb_p, _, _, split), (x, y) in zip(items, loader):
            pred = net(x.to(dev)).argmax(1).cpu().numpy()[0]
            conf = M.Confusion(PB.NUM_CLASSES).update(pred, y.numpy()[0])
            total.merge(conf)
            per_frame.append((os.path.basename(rgb_p), split, conf))
    return total, per_frame, id2name


def main():
    if not CKPT or not os.path.exists(CKPT):
        PB.log(f"ERROR: set CKPT to a checkpoint file (got {CKPT!r})")
        return 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)

    held = {}
    for arm in ARMS:
        items = PB.index_factory(renderer=arm)
        held[arm] = [it for it in items if it[3] != "train"]
    n = {a: len(held[a]) for a in ARMS}
    if not all(n.values()) or len(set(n.values())) != 1:
        PB.log(f"ERROR: arms must hold out the same frame count, got {n}")
        return 1
    # pairing is by frame id, not by list position - assert it rather than trust it
    fid = lambda p: os.path.basename(p).rsplit("_", 1)[-1].split(".")[0]
    ids = {a: [fid(it[0]) for it in held[a]] for a in ARMS}
    if ids["rt"] != ids["pt"]:
        PB.log(f"ERROR: held-out frame ids differ between arms: {ids}")
        return 1
    PB.log(f"paired frames: {len(ids['rt'])} held out per arm, ids {ids['rt']}")

    net = PB.UNet(PB.NUM_CLASSES).to(dev)
    net.load_state_dict(torch.load(CKPT, map_location=dev))

    res, frames = {}, {}
    for arm in ARMS:
        total, per_frame, id2name = score_arm(net, held[arm], dev)
        res[arm] = M.summarize(total, id2name, PB.CORE_CLASSES)
        frames[arm] = per_frame
        PB.log(f"{ARM_NAME[arm]:11s} mIoU_core={res[arm]['mIoU_core']:.4f} "
               f"mIoU_all={res[arm]['mIoU_all']:.4f}")

    # per-frame paired deltas: realtime minus pathtraced (positive = pathtraced is harder)
    deltas, rows = [], []
    for (f_rt, split, c_rt), (f_pt, _, c_pt) in zip(frames["rt"], frames["pt"]):
        s_rt = M.summarize(c_rt, id2name, PB.CORE_CLASSES)
        s_pt = M.summarize(c_pt, id2name, PB.CORE_CLASSES)
        if s_rt["mIoU_core"] is None or s_pt["mIoU_core"] is None:
            continue
        d = s_rt["mIoU_core"] - s_pt["mIoU_core"]
        deltas.append(d)
        rows.append({"frame_id": fid(f_rt), "split": split,
                     "mIoU_core_realtime": s_rt["mIoU_core"],
                     "mIoU_core_pathtraced": s_pt["mIoU_core"], "delta": d})

    gap_pooled = res["rt"]["mIoU_core"] - res["pt"]["mIoU_core"]
    paired = M.dispersion(deltas, label="per_frame_delta") if deltas else None
    pt_confs = [c for _, _, c in frames["pt"]]
    boot = M.bootstrap_ci(pt_confs, id2name, PB.CORE_CLASSES) if pt_confs else None

    out = {
        "metric": "renderer_fidelity_gap",
        "arms": {"realtime": "RealTimePathTracing", "pathtraced": "PathTracing@128spp"},
        "not_r2p": ("both arms are path tracers; this is a sample-budget gap, not a "
                    "rasterized-to-path-traced gap - see notebooks/fidelity_gap.ipynb"),
        "checkpoint": CKPT, "dataset": PB.DATASET, "dataset_seed": PB.DATASET_SEED, "split_source": PB.SPLIT_KEY,
        "img_size": PB.IMG, "taxonomy": PB.TAXONOMY, "core_classes": PB.CORE_CLASSES,
        "split_fingerprint_rt": M.split_fingerprint(PB.index_factory(renderer="rt"), PB.SPLIT_KEY),
        "n_paired_frames": len(rows),
        "pooled": {ARM_NAME[a]: {k: res[a][k] for k in
                                 ("mIoU_core", "mIoU_all", "background_IoU", "pixel_accuracy")}
                   for a in ARMS},
        "pooled_gap_mIoU_core": gap_pooled,
        "paired_delta": paired,
        "per_frame": rows,
        "per_class": {ARM_NAME[a]: {k: v["IoU"] for k, v in res[a]["per_class"].items()} for a in ARMS},
        "pathtraced_bootstrap_ci": boot,
        "created_utc": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    dest = os.path.join(OUT, "fidelity_gap.json")
    json.dump(out, open(dest, "w"), indent=2)

    tk = PB.Tracker()
    tk.start(f"fidgap-{os.path.basename(os.path.dirname(CKPT))}-img{PB.IMG}", {
        "checkpoint": CKPT, "dataset": PB.DATASET, "dataset_seed": PB.DATASET_SEED, "split_source": PB.SPLIT_KEY,
        "img_size": PB.IMG, "taxonomy": PB.TAXONOMY, "n_paired_frames": len(rows),
        "arm_realtime": "RealTimePathTracing", "arm_pathtraced": "PathTracing@128spp",
        "metric_note": "sample-budget gap, not rasterized-to-path-traced",
    })
    tk.metrics({
        "mIoU_core_realtime": res["rt"]["mIoU_core"] or 0.0,
        "mIoU_core_pathtraced": res["pt"]["mIoU_core"] or 0.0,
        "mIoU_all_realtime": res["rt"]["mIoU_all"] or 0.0,
        "mIoU_all_pathtraced": res["pt"]["mIoU_all"] or 0.0,
        "pooled_gap_mIoU_core": gap_pooled,
        **({"paired_delta_mean": paired["mean"], "paired_delta_sd": paired["sd"],
            "paired_delta_ci_lo": paired["lo"], "paired_delta_ci_hi": paired["hi"]} if paired else {}),
    })
    tk.artifact(dest)
    tk.end()

    PB.log(f"pooled gap (realtime - pathtraced) mIoU_core = {gap_pooled:+.4f}")
    if paired:
        PB.log(f"paired per-frame delta mean {paired['mean']:+.4f} sd {paired['sd']:.4f} "
               f"n={paired['n_seeds']} 95% CI [{paired['lo']:+.4f}, {paired['hi']:+.4f}]")
    PB.log(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
