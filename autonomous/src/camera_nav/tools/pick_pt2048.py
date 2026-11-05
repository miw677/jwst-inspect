"""Pick the L1 PT2048 sensitivity frames (pre-registered 31 Oct) and write them as a render source.

From the PT128 results of detector-dr-v2 (tools/eval_detectors.py JSONL) on the 19 unexposed FINAL starts:
  hard: >= 6 landmarks visible but not consensus-ready (< 6 correct);  easy: >= 20 correct.
100 of each, drawn with numpy.random.default_rng(20261031) from the frames sorted by key.
Writes <out>/labels.jsonl with the FAST source rows of the picked frames (body_state, fl_gain), so
tools/render_poses_pt.py <out> <dst> --profile PT2048 renders the same frames, and <out>/picked.json.

Usage: python3 tools/pick_pt2048.py <eval.jsonl> <fast_l1_dir> <out_dir> [--det dr-v2] [--data PT]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval"); ap.add_argument("fast"); ap.add_argument("out")
    ap.add_argument("--det", default="dr-v2"); ap.add_argument("--data", default="PT")
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--seed", type=int, default=20261031)
    a = ap.parse_args()
    src = {f"{Path(a.fast).name.split('-')[-1]}/{r['image']}": r for r in map(json.loads, open(Path(a.fast) / "labels.jsonl"))}
    rows = [r for r in map(json.loads, open(a.eval)) if r["det"] == a.det and r["data"] == a.data]
    rows = sorted((r for r in rows if src[r["key"]]["start"] != "final000"), key=lambda r: r["key"])
    hard = [r["key"] for r in rows if r["n_vis"] >= 6 and not r["consensus_ready"]]
    easy = [r["key"] for r in rows if r["n_correct"] >= 20]
    rng = np.random.default_rng(a.seed)
    pick = {"hard": sorted(rng.choice(hard, a.n, replace=False).tolist()), "easy": sorted(rng.choice(easy, a.n, replace=False).tolist())}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.jsonl", "w") as f:
        for cls in ("hard", "easy"):
            for k in pick[cls]:
                f.write(json.dumps(dict(src[k], pt2048_class=cls)) + "\n")
    (out / "picked.json").write_text(json.dumps(dict(pick, pool={"hard": len(hard), "easy": len(easy)}, seed=a.seed), indent=1))
    print(f"pool hard {len(hard)} easy {len(easy)}; picked {a.n} + {a.n}")


if __name__ == "__main__":
    main()
