#!/usr/bin/env python3
"""C4.1 (G2-25) zero-shot transfer scorer: frozen JWST MVP seeds scored on a quarantined Roman capture.

Protocol (benchmark/docs/c4_roman_transfer.md): predictions and labels are both remapped into the
common classes of interface/roman_jwst_common_classes_v1.json before any confusion is counted.
Roman's instrument_module has no JWST counterpart and is masked out of the confusion; its pixel share
and the unclassified_structure share are reported separately. Floors: the null predictor, the
majority common class, and a Roman-internal per-pixel appearance probe (random forest on colour and
position, grouped folds by frame, nothing retained). Checkpoints are loaded read-only; nothing here
trains or adapts a JWST model, and the Roman frames are read only through the loader guard, which
refuses the dataset unless ROMAN_ROLE=quarantine and then indexes every frame as test.

    ROMAN_ROLE=quarantine DATASET=/data/groups/roman_quarantine/<capture>/dataset \
        python roman_zero_shot.py --out <attempt_root> [--seeds 1 2 3] [--max-frames 16]

Outputs under --out: summary.json (per seed with a percentile bootstrap over frames and per pose family, floors,
shares, D1-rule pose slices, the capture-requirements check), per_frame.csv, slices.csv,
confusion_common_seed<k>.csv, guard_selfcheck.json and pred_common_seed1_<frame>.png (common-class ids).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_PATH = os.path.join(HERE, "..", "..", "interface", "roman_jwst_common_classes_v1.json")
DEFAULT_PACKAGE = "/data/shared/datasets/benchmark_scene_v1_mvp_20261003"
IGNORE = 255


def load_trainer(package, dataset, model="unet"):
    """Import the trainer with the frozen JWST contract as its class table and the Roman capture as DATASET.

    The import indexes nothing; index_dataset() below runs the Roman guard under the caller's ROMAN_ROLE.
    """
    scoring = json.load(open(os.path.join(package, "frozen", "scoring_profile", "scoring.json")))
    w, h = (int(v) for v in scoring["img"].split("x"))
    os.environ.update(CONTRACT_PATH=os.path.join(package, "frozen", "semantic_contract", "semantic_labels_v1.json"),
                      TAXONOMY=scoring["taxonomy"], RENDERER=scoring["renderer"], MLFLOW_ENABLED="0", DEV_ONLY="1",
                      IMG_W=str(w), IMG_H=str(h), SPLITS="", DATASET_LAYOUT="factory", DATASET=dataset)
    for k in ("B3_MANIFEST", "RESUME"):
        os.environ.pop(k, None)
    os.environ["MODEL"] = model  # the trainable network the checkpoints belong to (unet | deeplabv3_r50)
    spec = importlib.util.spec_from_file_location("perception_baseline_for_roman", os.path.join(HERE, "perception_baseline.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, HERE)
    spec.loader.exec_module(mod)
    return mod, scoring, (w, h)


def guard_selfcheck(dataset):
    """Run the loader without ROMAN_ROLE in a subprocess; the quarantine bar requires a refusal."""
    env = {k: v for k, v in os.environ.items() if k != "ROMAN_ROLE"}
    env.update(DATASET=dataset, MLFLOW_ENABLED="0", DEV_ONLY="1", SPLITS="", DATASET_LAYOUT="factory")
    code = "import perception_baseline as PB; PB.index_dataset(); print('INDEXED')"
    r = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True)
    refused = r.returncode != 0 and "INDEXED" not in r.stdout
    return {"refused_without_role": refused, "returncode": r.returncode, "tail": (r.stderr or r.stdout).strip().splitlines()[-1:][:1]}


def roman_label(seg_path, lab_path, class_to_common, common_ids):
    """Decode one Roman semantic PNG into (common-class id map with IGNORE, per-native-class pixel counts)."""
    seg = np.asarray(Image.open(seg_path).convert("RGBA")).astype(np.int64)
    packed = (seg[:, :, 0] << 24) | (seg[:, :, 1] << 16) | (seg[:, :, 2] << 8) | seg[:, :, 3]   # alpha matters: BACKGROUND is (0,0,0,0), UNLABELLED (0,0,0,255)
    target = np.full(packed.shape, IGNORE, dtype=np.uint8)
    counts = {}
    entries = json.load(open(lab_path))
    entries = entries.get("classes", entries)
    for color, e in entries.items():
        name = e.get("class") if isinstance(e, dict) else e
        rgba = [int(v) for v in color.strip("()").split(",")]
        rgba = (rgba + [255])[:4]
        key = (rgba[0] << 24) | (rgba[1] << 16) | (rgba[2] << 8) | rgba[3]
        m = packed == key
        n = int(m.sum())
        if not n:
            continue
        counts[name] = counts.get(name, 0) + n
        if name == "BACKGROUND":
            target[m] = 0
        elif name in class_to_common and class_to_common[name] is not None:
            target[m] = common_ids[class_to_common[name]]
        # UNLABELLED and unsupported classes (instrument_module) stay IGNORE
    return target, counts


def confusion(pred, tgt, nc):
    valid = tgt != IGNORE
    return np.bincount(tgt[valid].astype(np.int64) * nc + pred[valid].astype(np.int64), minlength=nc * nc).reshape(nc, nc)


def ious_from_confusion(cm):
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - np.diag(cm)
    return {c: (tp[c] / denom[c] if denom[c] > 0 else None) for c in range(cm.shape[0])}


def scored_mean(iou_by_id, scored_ids):
    vals = [iou_by_id[c] for c in scored_ids if iou_by_id[c] is not None]
    return (float(np.mean(vals)) if vals else None), [c for c in scored_ids if iou_by_id[c] is None]


def bootstrap_ci(frame_cms, scored_ids, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap over frames of the scored-class mean IoU from summed confusions (MVP scoring profile)."""
    if len(frame_cms) < 2:
        return None
    rng = np.random.default_rng(seed)
    stack = np.stack(frame_cms)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(stack), len(stack))
        mean, _ = scored_mean(ious_from_confusion(stack[pick].sum(0)), scored_ids)
        if mean is not None:
            vals.append(mean)
    return {"low": float(np.percentile(vals, 100 * alpha / 2)), "high": float(np.percentile(vals, 100 * (1 - alpha / 2))), "n_boot": n_boot, "alpha": alpha}


def wrap_azimuth(a):
    return ((float(a) + 180.0) % 360.0) - 180.0


def slice_table(rows, score_cols, min_n=20, flag_drop=0.10):
    """D1 slice rule on the capture's camera knobs: per-bin mean of the per-frame score averaged over seeds,
    bins with n >= min_n, flagged when more than flag_drop below the overall mean."""
    bins = {"cam_azimuth_deg": list(range(-180, 181, 45)), "cam_elevation_deg": [-45, -15, 15, 45], "cam_distance_scale": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]}
    score = np.array([np.mean([r[c] for c in score_cols if r.get(c) is not None]) for r in rows], dtype=float)
    overall = float(np.nanmean(score))
    out = []
    for knob, edges in bins.items():
        vals = np.array([wrap_azimuth(r[knob]) if knob == "cam_azimuth_deg" else r.get(knob, np.nan) for r in rows], dtype=float)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (vals > lo) & (vals <= hi) if lo > edges[0] else (vals >= lo) & (vals <= hi)
            n = int(m.sum())
            if n < min_n:
                continue
            mean = float(np.nanmean(score[m]))
            out.append({"knob": knob, "bin": f"({lo}, {hi}]", "n": n, "mean_score": round(mean, 4), "drop": round(overall - mean, 4), "flag": bool(overall - mean > flag_drop)})
    return overall, out


def requirements_check(present, n_frames, rows, scored_native, aperture_prefix=None):
    """The capture requirements of c4_roman_transfer.md, evaluated on this capture."""
    checks = {"frames_300_to_500": 300 <= n_frames <= 500}
    for cls in scored_native:
        checks[f"{cls}_ge_50_frames_ge_1000px"] = present.get(cls, 0) >= 50
    if aperture_prefix is not None:
        checks["aperture_family_ge_60_frames"] = sum(1 for r in rows if r["frame"].startswith(aperture_prefix)) >= 60
    return checks


def rf_features(rgb, h, w):
    from matplotlib.colors import rgb_to_hsv
    x = rgb.astype(np.float32) / 255.0
    hsv = rgb_to_hsv(x)
    yy, xx = np.mgrid[0:h, 0:w]
    return np.concatenate([x, hsv, (xx / w)[..., None].astype(np.float32), (yy / h)[..., None].astype(np.float32)], axis=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--package", default=DEFAULT_PACKAGE)
    ap.add_argument("--model", default="unet", help="network class of the package checkpoints: unet (default) or deeplabv3_r50")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--rf-px", type=int, default=1500, help="pixels sampled per frame and class group for the appearance probe")
    ap.add_argument("--rf-stride", type=int, default=4)
    ap.add_argument("--rf-folds", type=int, default=10, help="grouped folds by frame for the appearance probe; leave-one-frame-out when the capture has fewer frames")
    ap.add_argument("--no-rf", action="store_true")
    ap.add_argument("--family-rule", default="", help="'<prefix>=<name>,...' maps frame-id prefixes to pose families, e.g. '1=aperture'; unmatched frames are 'nominal'")
    ap.add_argument("--aperture-prefix", default="", help="frame-id prefix of the aperture-facing family for the requirements check")
    a = ap.parse_args()
    dataset = os.environ.get("DATASET")
    if not dataset or os.environ.get("ROMAN_ROLE") != "quarantine":
        sys.exit("set DATASET to the quarantined Roman capture and ROMAN_ROLE=quarantine")
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    pb, scoring, (W, H) = load_trainer(a.package, dataset, a.model)
    m = json.load(open(MAP_PATH))
    common_ids = m["common_classes"]
    id2common = {v: k for k, v in common_ids.items()}
    nc = len(common_ids)
    scored = [common_ids[c] for c in m["scored_common_classes"]]
    jwst_to_common = np.array([common_ids[m["jwst_family_to_common"][name]] for name, cid in sorted(pb.NAME2ID.items(), key=lambda kv: kv[1])], dtype=np.uint8)

    selfcheck = guard_selfcheck(dataset)
    pb.log(f"guard self-check without role: refused={selfcheck['refused_without_role']}")
    items = pb.index_dataset()
    if not pb.ROMAN_QUARANTINE or any(it[3] != "test" for it in items):
        sys.exit("the capture did not index as a Roman quarantine test set; refusing to score")
    if a.max_frames:
        items = items[: a.max_frames]
    pb.log(f"{len(items)} Roman frames, all test; scoring {len(a.seeds)} frozen seeds at {W}x{H} fp32")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {}
    ckpt_sha = {}
    for s in a.seeds:
        p = os.path.join(a.package, "frozen", f"seed_{s}_checkpoint", "unet_best.pt")
        net = pb.build_model(pb.NUM_CLASSES)
        net.load_state_dict(torch.load(p, map_location="cpu"))
        nets[s] = net.to(dev).eval()
        ckpt_sha[s] = hashlib.sha256(open(p, "rb").read()).hexdigest()

    # ---------------------------------------------------------------- per-frame pass
    cms = {s: np.zeros((nc, nc), dtype=np.int64) for s in a.seeds}
    frame_cms = {s: [] for s in a.seeds}
    fam_rule = dict(kv.split("=") for kv in a.family_rule.split(",") if kv)
    cm_null = np.zeros((nc, nc), dtype=np.int64)
    native_counts = {}
    present = {}
    rows = []
    frames = []   # (rgb uint8, target) kept for the majority and RF floors
    for rgb_p, seg_p, lab_p, _ in items:
        fr = os.path.basename(rgb_p).rsplit("_", 1)[-1].split(".")[0]
        rgb = np.asarray(Image.open(rgb_p).convert("RGB"))
        h, w = rgb.shape[:2]
        tgt, counts = roman_label(seg_p, lab_p, m["roman_class_to_common"], common_ids)
        for k, v in counts.items():
            native_counts[k] = native_counts.get(k, 0) + v
            if v >= 1000:
                present[k] = present.get(k, 0) + 1
        total = h * w
        row = {"frame": fr, "lit_fraction": round(float((rgb.max(axis=2) > 0).mean()), 5),
               "instrument_share": round(counts.get("instrument_module", 0) / total, 6),
               "unclassified_structure_share": round(counts.get("unclassified_structure", 0) / total, 6),
               "unlabelled_share": round(counts.get("UNLABELLED", 0) / total, 6), "scored_px": int((tgt != IGNORE).sum())}
        row.update(pb.frame_knobs(rgb_p))
        row["family"] = next((name for pre, name in fam_rule.items() if fr.startswith(pre)), "nominal")
        x = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float().div_(255.0)[None]
        if (w, h) != (W, H):
            x = torch.nn.functional.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        for s, net in nets.items():
            with torch.no_grad():
                logits = net(x.to(dev)).float()
                if logits.shape[-2:] != (h, w):
                    logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                prob = torch.softmax(logits, 1)[0]
                conf, pred = prob.max(0)
            pred_common = jwst_to_common[pred.cpu().numpy()]
            cm = confusion(pred_common, tgt, nc)
            cms[s] += cm
            frame_cms[s].append(cm)
            mean, _ = scored_mean(ious_from_confusion(cm), scored)
            row[f"miou_common_seed{s}"] = None if mean is None else round(mean, 4)
            row[f"mean_conf_seed{s}"] = round(float(conf.mean()), 4)
            row[f"other_jwst_family_share_seed{s}"] = round(float((pred_common == common_ids["other_jwst_family"]).mean()), 5)
            if s == a.seeds[0]:
                Image.fromarray(pred_common).save(os.path.join(a.out, f"pred_common_seed{s}_{fr}.png"))
        cm_null += confusion(np.zeros_like(tgt), tgt, nc)
        rows.append(row)
        frames.append((rgb, tgt))
        pb.log(f"frame {fr}: " + " ".join(f"s{s}={row[f'miou_common_seed{s}']}" for s in a.seeds))

    # ---------------------------------------------------------------- floors
    all_t = np.concatenate([t[t != IGNORE] for _, t in frames])
    maj = int(np.bincount(all_t, minlength=nc).argmax())
    cm_maj = sum(confusion(np.full_like(t, maj), t, nc) for _, t in frames)
    rf = None
    if not a.no_rf:
        from sklearn.ensemble import RandomForestClassifier
        rng = np.random.default_rng(0)
        feats, labs, fid = [], [], []
        for i, (rgb, t) in enumerate(frames):
            f = rf_features(rgb, *t.shape)
            for grp in (t == 0, (t != 0) & (t != IGNORE)):
                idx = np.flatnonzero(grp)
                if len(idx):
                    pick = rng.choice(idx, min(a.rf_px, len(idx)), replace=False)
                    feats.append(f.reshape(-1, f.shape[2])[pick]); labs.append(t.reshape(-1)[pick]); fid.append(np.full(len(pick), i))
        feats, labs, fid = np.concatenate(feats), np.concatenate(labs), np.concatenate(fid)
        cm_rf = np.zeros((nc, nc), dtype=np.int64)
        folds = min(a.rf_folds, len(frames))
        fold_of = np.arange(len(frames)) % folds
        for k in range(folds):
            held = np.flatnonzero(fold_of == k)
            clf = RandomForestClassifier(100, max_depth=20, n_jobs=-1, random_state=0).fit(feats[~np.isin(fid, held)], labs[~np.isin(fid, held)])
            for i in held:
                rgb, t = frames[i]
                f = rf_features(rgb, *t.shape)[:: a.rf_stride, :: a.rf_stride]
                p = clf.predict(f.reshape(-1, f.shape[2])).reshape(f.shape[:2]).astype(np.uint8)
                p = np.asarray(Image.fromarray(p).resize((t.shape[1], t.shape[0]), Image.NEAREST))
                cm_rf += confusion(p, t, nc)
            pb.log(f"appearance probe fold {k + 1}/{folds} done")
        rf_mean, rf_missing = scored_mean(ious_from_confusion(cm_rf), scored)
        rf = {"miou_common": rf_mean, "iou": {id2common[c]: v for c, v in ious_from_confusion(cm_rf).items()},
              "protocol": f"{folds}-fold grouped by frame ({'leave-one-frame-out' if folds == len(frames) else 'frames held out together'}), {a.rf_px} px per frame and group, stride {a.rf_stride}, 100 trees depth 20; Roman-internal appearance floor, nothing retained"}

    # ---------------------------------------------------------------- summary
    seed_summary = {}
    for s in a.seeds:
        iou = ious_from_confusion(cms[s])
        mean, missing = scored_mean(iou, scored)
        seed_summary[f"seed{s}"] = {"miou_common": mean, "missing_scored_classes": [id2common[c] for c in missing],
                                    "iou": {id2common[c]: v for c, v in iou.items()}, "checkpoint_sha256": ckpt_sha[s],
                                    "bootstrap_ci95_over_frames": bootstrap_ci(frame_cms[s], scored)}
        for fam in sorted({r["family"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["family"] == fam]
            fam_iou = ious_from_confusion(np.stack([frame_cms[s][i] for i in idx]).sum(0))
            fm, fmiss = scored_mean(fam_iou, scored)
            seed_summary[f"seed{s}"].setdefault("by_family", {})[fam] = {"n_frames": len(idx), "miou_common": fm, "missing_scored_classes": [id2common[c] for c in fmiss],
                                                                        "iou": {id2common[c]: v for c, v in fam_iou.items()}}
        with open(os.path.join(a.out, f"confusion_common_seed{s}.csv"), "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["label\\pred"] + [id2common[c] for c in range(nc)])
            for r in range(nc):
                wr.writerow([id2common[r]] + cms[s][r].tolist())
    means = [v["miou_common"] for v in seed_summary.values() if v["miou_common"] is not None]
    total_px = sum(native_counts.values())
    summary = {
        "kind": "pipeline smoke, not a result", "task": "G2-25 / CPA C4.1 zero-shot transfer", "dataset": dataset, "n_frames": len(items),
        "package": a.package, "model": a.model, "scoring_profile": scoring["version"], "common_map": os.path.relpath(MAP_PATH, HERE), "common_map_version": m.get("version"),
        "resolution": f"{W}x{H} native fp32", "scored_common_classes": m["scored_common_classes"], "guard_selfcheck": selfcheck,
        "seeds": seed_summary, "across_seeds": {"mean": float(np.mean(means)) if means else None, "sd": float(np.std(means, ddof=1)) if len(means) > 1 else None},
        "floors": {"null_background": {"miou_common": scored_mean(ious_from_confusion(cm_null), scored)[0]},
                   "majority_common_class": {"class": id2common[maj], "miou_common": scored_mean(ious_from_confusion(cm_maj), scored)[0]},
                   "appearance_probe": rf},
        "native_label_pixel_shares": {k: round(v / total_px, 6) for k, v in sorted(native_counts.items(), key=lambda kv: -kv[1])},
        "reported_separately": {"instrument_module_share": round(native_counts.get("instrument_module", 0) / total_px, 6),
                                "unclassified_structure_share": round(native_counts.get("unclassified_structure", 0) / total_px, 6)},
        "frames_with_class_ge_1000px": present,
        "device": dev, "wall_s": round(time.time() - t_start, 1), "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    score_cols = [f"miou_common_seed{s}" for s in a.seeds]
    overall, slices = slice_table(rows, score_cols)
    summary["slices"] = {"rule": "n >= 20 per bin, flagged when more than 0.10 below the overall mean of the seed-averaged per-frame score",
                         "overall_mean_per_frame_score": round(overall, 4), "bins": slices, "flagged": [b for b in slices if b["flag"]]}
    summary["capture_requirements"] = requirements_check(present, len(items), rows, ["primary_mirror", "optical_barrel", "spacecraft_bus", "high_gain_antenna", "solar_array_sunshield"],
                                                         a.aperture_prefix or None)
    with open(os.path.join(a.out, "slices.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["knob", "bin", "n", "mean_score", "drop", "flag"]); wr.writeheader(); wr.writerows(slices)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    json.dump(selfcheck, open(os.path.join(a.out, "guard_selfcheck.json"), "w"), indent=1)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "frame", k))
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    pb.log(f"done: across-seed mIoU_common {summary['across_seeds']['mean']} floors null {summary['floors']['null_background']['miou_common']} "
           f"majority {summary['floors']['majority_common_class']['miou_common']} rf {rf and rf['miou_common']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
