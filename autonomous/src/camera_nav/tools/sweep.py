"""Run several EKF configs over one or more recorded missions, detecting each frame once.

Usage: python -m tools.sweep <out_dir> <episode_dir>... --grid '{"px_sigma_floor":[1,3,4,6],"min_confidence":[0.3,0.5]}' [--star]
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

from oa.camera import NavCamera
from oa.detector import Detector, load_landmarks
from oa.ekf import EkfConfig
from oa.episode import Episode
from tools.replay import run, summarise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("episodes", nargs="+")
    ap.add_argument("--grid", default="{}"); ap.add_argument("--star", action="store_true")
    ap.add_argument("--base", default="{}")
    ap.add_argument("--model", default="data/detector.ts")
    ap.add_argument("--landmarks", default="data/landmarks-v4.json")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam = NavCamera(); _, L = load_landmarks(a.landmarks); det = Detector(a.model, sha=None)
    grid = json.loads(a.grid); keys = list(grid)
    results = []
    for epdir in a.episodes:
        ep = Episode(epdir)
        cache_p = Path(epdir) / "det_cache_e404.pkl"
        cache = pickle.loads(cache_p.read_bytes()) if cache_p.exists() else {}
        for vals in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            over = dict(json.loads(a.base)); over.update(dict(zip(keys, vals)))
            rows = run(ep, det, cam, L, EkfConfig(**over), star=a.star, det_cache=cache)
            s = summarise(rows); s.update(cfg=over, episode=Path(epdir).name, star=a.star)
            results.append(s)
            print(f"{Path(epdir).name:9s} {json.dumps(over):60s} med={s['pos_err_median_m']:.3f} p95={s['pos_err_p95_m']:.3f} "
                  f"max={s['pos_err_max_m']:.3f} NEES={s['nees_pos_mean']:6.1f} danger={s['dangerous_frames']:3d} acc={s['median_accepted']:.0f}", flush=True)
        cache_p.write_bytes(pickle.dumps(cache))
    (out / "sweep.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
