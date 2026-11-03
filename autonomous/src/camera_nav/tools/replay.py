"""Replay a recorded mission through the new navigation loop.

IMU (10 Hz) -> EKF propagate; nav frame (1 Hz) -> GPU detector -> per-landmark
gated updates; optional simulated star tracker (truth attitude + noise).
Compares to truth every frame. The vehicle's motion is the recorded one, so this
tests navigation, not guidance.

Usage: python -m tools.replay <episode_dir> <out_dir> [--star] [--t0 S] [--t1 S]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from oa.camera import NavCamera
from oa.detector import Detector, load_landmarks
from oa.ekf import Ekf, EkfConfig
from oa.episode import Episode
from oa.geom import so3_exp, rot_angle
from oa.nav import Navigator, NavConfig


def run(ep, det, cam, L, cfg, star=False, t0=None, t1=None, seed=0, det_cache=None, nav_cfg=None):
    """Replay through oa.nav.Navigator (same code path the flight runner uses)."""
    rng = np.random.default_rng(seed)
    frames = [(t, p) for t, p in ep.frames if (t0 is None or t >= t0) and (t1 is None or t <= t1)]
    t_start = frames[0][0]
    p, v, R, _ = ep.truth_at(t_start)
    nc = nav_cfg or NavConfig(use_star=star)
    nav = Navigator(cam, L, cfg, nc, seed=seed)
    nav.init(t_start, p + rng.normal(0, cfg.init_sigma_p, 3), v + rng.normal(0, cfg.init_sigma_v, 3),
             R @ so3_exp(rng.normal(0, cfg.init_sigma_th, 3)))
    ekf = nav.ekf
    imu_i = int(np.searchsorted(ep.imu_t, t_start, side="right"))
    rows = []
    for t, png in frames[1:]:
        while imu_i < len(ep.imu_t) and ep.imu_t[imu_i] <= t + 1e-9:
            nav.imu(ep.imu_t[imu_i], ep.imu_acc[imu_i], ep.imu_gyro[imu_i])
            imu_i += 1
        if det_cache is not None and round(t, 3) in det_cache:
            d = det_cache[round(t, 3)]
        else:
            d = det.predict(ep.load_rgb(png))
            if det_cache is not None:
                det_cache[round(t, 3)] = d
        tp, tv, tR, _ = ep.truth_at(t)
        if nc.use_star:
            nav.star(tR @ so3_exp(rng.normal(0, cfg.star_sigma_rad, 3)))
        rec = nav.frame(t, d)
        e = ekf.p - tp
        s = ekf.sigmas()
        nees = float(e @ np.linalg.solve(ekf.P[0:3, 0:3], e))
        rows.append(dict(t=t, pos_err=float(np.linalg.norm(e)), vel_err=float(np.linalg.norm(ekf.v - tv)),
                         att_err=rot_angle(ekf.R, tR), sig_pos=s["pos"], sig_vel=s["vel"], sig_att=s["att"],
                         nees=nees, n_acc=rec["n_acc"], n_gated=rec["n_gated"],
                         since_update=float(t - ekf.last_update_t), reloc=rec["reloc"], lost=int(rec["lost"]),
                         coast=rec.get("coast", ""),
                         e_J=e.tolist(), e_B=(tR.T @ e).tolist(), ev=(ekf.v - tv).tolist()))
    return rows


def summarise(rows):
    a = {k: np.array([r[k] for r in rows]) for k in rows[0] if not isinstance(rows[0][k], list)}
    danger = (a["pos_err"] > 0.25) & (a["pos_err"] > 3 * a["sig_pos"])
    lost = a["lost"] if "lost" in a else np.zeros(len(rows))
    return {
        "frames": len(rows), "t_end": float(a["t"][-1]),
        "pos_err_median_m": float(np.median(a["pos_err"])), "pos_err_p95_m": float(np.percentile(a["pos_err"], 95)),
        "pos_err_max_m": float(a["pos_err"].max()), "att_err_max_mrad": float(a["att_err"].max() * 1e3),
        "nees_pos_mean": float(np.mean(a["nees"])), "nees_pos_frac_gt_chi2_99": float(np.mean(a["nees"] > 11.34)),
        "coverage_95": float(np.mean(a["nees"] <= 7.815)),   # plan gate: within [0.90, 0.99]
        "dangerous_frames": int(danger.sum()),
        "frames_without_update": int((a["n_acc"] == 0).sum()), "longest_no_update_s": float(a["since_update"].max()),
        "median_accepted": float(np.median(a["n_acc"])),
        "frac_lost": float(np.mean(lost)), "dangerous_while_tracking": int((danger & (lost == 0)).sum()),
        "frac_tracking_and_err_lt_035": float(np.mean((lost == 0) & (a["pos_err"] < 0.35))),
        # valid = what the controller may fly on (oa.nav.NavConfig.valid_sigma = 0.25 m)
        "frac_valid": float(np.mean((lost == 0) & (a["sig_pos"] <= 0.25))),
        "dangerous_while_valid": int((danger & (lost == 0) & (a["sig_pos"] <= 0.25)).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode"); ap.add_argument("out")
    ap.add_argument("--star", action="store_true")
    ap.add_argument("--t0", type=float); ap.add_argument("--t1", type=float)
    ap.add_argument("--model", default="data/detector.ts")
    ap.add_argument("--landmarks", default="data/landmarks-v4.json")
    ap.add_argument("--cfg", default="{}", help="JSON overrides for EkfConfig")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam = NavCamera(); _, L = load_landmarks(a.landmarks)
    cfg = EkfConfig(**json.loads(a.cfg))
    rows = run(Episode(a.episode), Detector(a.model, sha=None), cam, L, cfg, star=a.star, t0=a.t0, t1=a.t1)
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = summarise(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    for r in rows[::50] + rows[-3:]:
        print(f"t={r['t']:6.0f} err={r['pos_err']:.3f}m sig={r['sig_pos']:.3f} att={r['att_err']*1e3:.2f}mrad acc={r['n_acc']:2d} gated={r['n_gated']:2d}")




def main_route():
    """python -m tools.replay route <episode_with_imu> <render_dir> <out_dir> [--star] [--cfg JSON]"""
    ap = argparse.ArgumentParser()
    ap.add_argument("episode"); ap.add_argument("render"); ap.add_argument("out")
    ap.add_argument("--star", action="store_true")
    ap.add_argument("--model", default="data/detector.ts")
    ap.add_argument("--landmarks", default="data/landmarks-v4.json")
    ap.add_argument("--cfg", default='{"n_eff": 2}')
    ap.add_argument("--every", type=int, default=1, help="use every k-th nav frame (2 = 0.5 Hz camera)")
    ap.add_argument("--nav-cfg", default="{}", help="JSON overrides for NavConfig")
    a = ap.parse_args(sys.argv[2:])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam = NavCamera(); _, L = load_landmarks(a.landmarks)
    ep = Episode.with_rendered_frames(a.episode, a.render)
    ep.frames = ep.frames[::a.every]
    import pickle
    det = Detector(a.model, sha=None); print("detector sha", det.sha[:8])
    cache_p = Path(a.render) / f"det_cache_{det.sha[:4]}.pkl"
    cache = pickle.loads(cache_p.read_bytes()) if cache_p.exists() else {}
    n0 = len(cache)
    rows = run(ep, det, cam, L, EkfConfig(**json.loads(a.cfg)), star=a.star, det_cache=cache,
               nav_cfg=NavConfig(use_star=a.star, **json.loads(a.nav_cfg)))
    if len(cache) != n0:
        cache_p.write_bytes(pickle.dumps(cache))
    err = np.array([r["pos_err"] for r in rows])
    print(f"fraction of route with position error < 0.35 m: {np.mean(err < 0.35):.3f}; relocalizations: {sum(1 for r in rows if r['reloc'])}")
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = summarise(rows); (out / "summary.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))
    # first time the error exceeds limits that matter for flight
    for lim in (0.25, 0.35, 0.5, 1.0, 2.0):
        k = next((r["t"] for r in rows if r["pos_err"] > lim), None)
        print(f"first time pos error > {lim} m: {k}")


if __name__ == "__main__":
    main_route() if len(sys.argv) > 1 and sys.argv[1] == "route" else main()
