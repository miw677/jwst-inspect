#!/usr/bin/env python3
"""Per-class feedback table for a G2-06 training curve: one row per family, so the loop "what does this class
need" is read off one table instead of four records.

Columns per family: IoU per seed (mean, sd), the appearance-probe IoU (what colour and position alone recover),
the shuffled-label IoU (what framing alone recovers), the shortcut share (probe / model), the consensus
confusion partner (where every model puts the class's pixels when all are wrong), and a verdict:
  shortcut   probe recovers >= 2/3 of the model's IoU             -> the class is learned from colour/position, fix the data
  absent     model IoU < 0.05 and the class has pixels            -> the class is not learned at all, check label and support
  framing    shuffled-label IoU > 0.1                             -> the class is predicted by where it sits, fix the capture
  learning   otherwise                                            -> the model is doing real work on this class
A second curve (e.g. v2-trained seeds) adds a paired column so the two trainings are read side by side.

    python per_class_feedback.py --seeds <curve_root with seed_*/perception_metrics.json> \
        --probes /data/groups/benchmark/records/d1_shortcut_probes_11618 [--compare <other curve_root>] --out table.md
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

CORE = ("sunshield", "mirror", "bus")


def seed_metrics(root):
    rows = {}
    for p in sorted(glob.glob(os.path.join(root, "seed_*", "perception_metrics.json"))):
        m = json.load(open(p))
        rows[m["seed"]] = m["per_class_IoU"]
    if not rows:
        raise SystemExit(f"no seed_*/perception_metrics.json under {root}")
    return rows


def per_class_stats(seeds):
    classes = sorted({c for v in seeds.values() for c in v})
    out = {}
    for c in classes:
        vals = np.array([v.get(c) for v in seeds.values() if v.get(c) is not None], dtype=float)
        out[c] = (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else None, len(vals))
    return out


def probe_rows(probes):
    rf = {}
    with open(os.path.join(probes, "evidence", "probe_models.csv")) as f:
        for r in csv.DictReader(f):
            if r["model"].startswith("rf"):
                rf = {k: float(v) for k, v in r.items() if k not in ("model", "mIoU_core", "mIoU_all", "pixel_accuracy") and v}
    shuf = json.load(open(os.path.join(probes, "shuffle_run", "perception_metrics.json")))["per_class_IoU"]
    partner = {}
    with open(os.path.join(probes, "evidence", "shared_error_xtab.csv")) as f:
        for r in csv.DictReader(f):
            label = r["label"]
            cells = {k: int(v) for k, v in r.items() if k not in ("label", "seeds_disagree") and v}
            total = sum(cells.values())
            if total:
                k, v = max(cells.items(), key=lambda kv: kv[1])
                partner[label] = (k, v / total, total)
    return rf, shuf, partner


def verdict(model, rf, shuf):
    if model is not None and model < 0.05:
        return "absent"
    if shuf is not None and shuf > 0.10:
        return "framing"
    if model and rf is not None and rf >= 2 / 3 * model:
        return "shortcut"
    return "learning"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--compare", help="a second curve root to pair against (e.g. v2-trained seeds)")
    ap.add_argument("--labels", default="v1.1,v2", help="names for the --seeds and --compare curves")
    ap.add_argument("--out", required=True, help="markdown table; a .csv with the same stem is written beside it")
    a = ap.parse_args()
    base = per_class_stats(seed_metrics(a.seeds))
    other = per_class_stats(seed_metrics(a.compare)) if a.compare else None
    rf, shuf, partner = probe_rows(a.probes)
    n1, n2 = a.labels.split(",")
    rows = []
    for c, (mean, sd, n) in base.items():
        if c == "background":
            continue
        row = {"family": c, "core": c in CORE, f"iou_{n1}": round(mean, 3), f"sd_{n1}": None if sd is None else round(sd, 3), "n_seeds": n,
               "probe_iou": None if rf.get(c) is None else round(rf[c], 3), "shuffled_iou": None if shuf.get(c) is None else round(shuf[c], 3),
               "shortcut_share": None if not mean or rf.get(c) is None else round(min(rf[c] / mean, 9.99), 2),
               "confusion_partner": partner.get(c, ("", 0, 0))[0], "partner_share": round(partner.get(c, ("", 0, 0))[1], 2),
               "verdict": verdict(mean, rf.get(c), shuf.get(c))}
        if other is not None:
            om = other.get(c, (None, None, 0))
            row[f"iou_{n2}"] = None if om[0] is None else round(om[0], 3)
            row[f"sd_{n2}"] = None if om[1] is None else round(om[1], 3)
            row["delta"] = None if om[0] is None else round(om[0] - mean, 3)
        rows.append(row)
    rows.sort(key=lambda r: (not r["core"], -r[f"iou_{n1}"]))
    keys = list(rows[0].keys())
    stem = os.path.splitext(a.out)[0]
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(a.out, "w") as f:
        f.write(f"| {' | '.join(keys)} |\n| {' | '.join('---' for _ in keys)} |\n")
        for r in rows:
            f.write(f"| {' | '.join('' if r[k] is None else str(r[k]) for k in keys)} |\n")
        f.write(f"\nSeeds: {a.seeds}" + (f" and {a.compare}" if a.compare else "") + f". Probes: {a.probes}. Verdicts: shortcut = probe recovers >= 2/3 of the model IoU; "
                "absent = model IoU < 0.05; framing = shuffled-label IoU > 0.10; learning = none of these.\n")
    print(open(a.out).read())


if __name__ == "__main__":
    main()
