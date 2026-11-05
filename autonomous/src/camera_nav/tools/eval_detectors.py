"""Per-frame landmark-detector metrics on dataset frames (plan Revision 2, L1 perception 2x2).

Runs each detector exactly as flown (oa.detector.Detector.predict, fp32) on dataset frames
(tools/make_dataset.py or tools/render_poses_pt.py layout: <shard>/labels.jsonl + images).
Correct landmark: confidence >= 0.3 and within 8 px of the labelled visible landmark.
Wrong: confident, visible, > 8 px. False positive: confident on a landmark labelled not visible.
Consensus-ready: >= 6 correct (the navigation fix needs 6).

Writes one JSON line per (detector, data, frame) to <out.jsonl> and prints a summary per cell.
Frames pair across data sets by their image name (same pose in FAST and PT).

Usage: /root/isaacpy.sh tools/eval_detectors.py <out.jsonl> --det NAME=PATH ... --data NAME=SHARD[,SHARD] ...
          [--split DEV] [--limit N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.detector import Detector  # noqa: E402

CONF, PX, CONSENSUS = 0.3, 8.0, 6


def frame_metrics(d, uv, vis):
    c = d["confidence"] >= CONF
    e = np.linalg.norm(d["uv_px"] - uv, axis=1)
    ok = vis & c & (e <= PX)
    return {"n_vis": int(vis.sum()), "n_correct": int(ok.sum()), "n_wrong": int((vis & c & (e > PX)).sum()),
            "n_fp": int((~vis & c).sum()), "consensus_ready": bool(ok.sum() >= CONSENSUS),
            "px_correct": [round(float(x), 3) for x in e[ok]]}


def summary(rows):
    px = [x for r in rows for x in r["px_correct"]]
    vis = sum(r["n_vis"] for r in rows)
    return {"frames": len(rows), "consensus_ready": float(np.mean([r["consensus_ready"] for r in rows])),
            "correct_per_frame": float(np.mean([r["n_correct"] for r in rows])),
            "recall_8px": sum(r["n_correct"] for r in rows) / max(1, vis),
            "wrong_per_frame": float(np.mean([r["n_wrong"] for r in rows])),
            "fp_per_frame": float(np.mean([r["n_fp"] for r in rows])),
            "px_median_correct": float(np.median(px)) if px else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--det", action="append", required=True)
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--split", default="DEV"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    data = {}
    for spec in a.data:
        name, shards = spec.split("=", 1); rows = []
        for sd in shards.split(","):
            for line in open(Path(sd) / "labels.jsonl"):
                r = json.loads(line)
                if a.split and r.get("split") != a.split:
                    continue
                r["path"] = str(Path(sd) / r["image"]); r["key"] = f"{Path(sd).name.split('-')[-1]}/{r['image']}"; rows.append(r)
        rows.sort(key=lambda r: r["key"])
        data[name] = rows[:a.limit] if a.limit else rows
    out = open(a.out, "w"); cells = {}
    for spec in a.det:
        dname, path = spec.split("=", 1)
        det = Detector(path, sha=None)
        for name, rows in data.items():
            res = []
            for r in rows:
                rgb = np.asarray(Image.open(r["path"]).convert("RGB"), dtype=np.uint8)
                m = frame_metrics(det.predict(rgb), np.array(r["uv_px"], float)[:98], np.array(r["visible"][:98]) > 0.5)
                m.update(det=dname, det_sha=det.sha[:8], data=name, key=r["key"]); res.append(m)
                out.write(json.dumps(m) + "\n")
            cells[(dname, name)] = s = summary(res)
            print(json.dumps({"det": dname, "data": name, **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}}), flush=True)
    out.close()
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps([{"det": k[0], "data": k[1], **v} for k, v in cells.items()], indent=1))


if __name__ == "__main__":
    main()
