"""Synthetic check of oa.ekf: known trajectory, projected landmarks with noise and outliers.

Pass criteria:
- final position error < 5 cm, attitude error < 2 mrad
- NEES (position) mean within [0.3, 3] * 3 (consistent uncertainty) with the per-frame cap off (n_eff = inf),
  since the synthetic pixel noise is independent; with the flight cap (n_eff 3, a frame counts as at most 3
  landmarks because real detection errors in one frame are correlated) the filter is conservative here by
  design, so only NEES <= 9 (not overconfident) is required
- outliers placed 40 px away are gated at least 95% of the time
Run: python -m tests.test_ekf_synthetic  (from repo root, with landmarks path as arg)
"""
import sys
import numpy as np

from oa.camera import NavCamera
from oa.detector import load_landmarks
from oa.ekf import Ekf, EkfConfig
from oa.geom import so3_exp, rot_angle


def look_at_R(cam_pos, target, cam):
    """Body rotation (body->J) so that the optical axis points at target."""
    z = target - cam_pos; z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_J_C = np.stack([x, y, z], axis=1)
    return R_J_C @ cam.R_B_C.T


def main(lm_path, seed=0, star=False, n_eff=float("inf")):
    rng = np.random.default_rng(seed)
    cam = NavCamera()
    _, L = load_landmarks(lm_path)
    centre = L.mean(axis=0)
    # Circle around the target at 12 m range, slow (about 0.03 m/s).
    T, dt_imu = 300.0, 0.1
    n = int(T / dt_imu)
    ts = np.arange(n + 1) * dt_imu
    rad, om = 12.0, 0.0025
    pos = np.stack([centre + np.array([rad * np.cos(om * t), rad * np.sin(om * t), 1.0]) for t in ts])
    vel = np.gradient(pos, dt_imu, axis=0)
    acc = np.gradient(vel, dt_imu, axis=0)
    Rs = [look_at_R(p, centre, cam) for p in pos]
    ba_true = rng.normal(0, 3e-4, 3); bg_true = rng.normal(0, 1e-5, 3)

    cfg = EkfConfig(n_eff=n_eff)
    ekf = Ekf(cfg, cam, L)
    ekf.init(0.0, pos[0] + rng.normal(0, 0.05, 3), vel[0], Rs[0] @ so3_exp(rng.normal(0, 0.005, 3)))
    nees, n_out, n_out_gated, acc_counts = [], 0, 0, []
    for k in range(1, n + 1):
        Rk = Rs[k - 1]
        w_true = np.zeros(3) if k >= n else _rate(Rs[k - 1], Rs[k], dt_imu)
        f_meas = Rk.T @ acc[k - 1] + ba_true + rng.normal(0, cfg.sigma_acc, 3)
        w_meas = w_true + bg_true + rng.normal(0, cfg.sigma_gyro, 3)
        ekf.propagate(ts[k], f_meas, w_meas)
        if k % 10 == 0:   # 1 Hz camera
            P_C = (cam.R_B_C.T @ (Rs[k].T @ (L - pos[k]).T - cam.t_B[:, None])).T
            uv = cam.project(P_C)
            vis = np.isfinite(uv[:, 0]) & cam.in_image(np.nan_to_num(uv, nan=-1), 0)
            det_uv = uv + rng.normal(0, 1.5, uv.shape)
            outl = vis & (rng.random(len(L)) < 0.1)
            ang = rng.uniform(0, 2 * np.pi, len(L))
            det_uv[outl] += 40 * np.c_[np.cos(ang[outl]), np.sin(ang[outl])]
            conf = np.where(vis, 0.9, 0.0)
            rec = ekf.update_landmarks({"uv_px": np.nan_to_num(det_uv), "confidence": conf,
                                        "sigma_px": np.full(len(L), 1.5)}, t=ts[k])
            n_out += int(outl.sum()); n_out_gated += int((rec["status"][outl] == "gated").sum())
            acc_counts.append(rec["n_accepted"])
            if star:
                ekf.update_star_tracker(Rs[k] @ so3_exp(rng.normal(0, cfg.star_sigma_rad, 3)))
            e = ekf.p - pos[k]
            nees.append(float(e @ np.linalg.solve(ekf.P[0:3, 0:3], e)))
    perr = float(np.linalg.norm(ekf.p - pos[-1])); aerr = rot_angle(ekf.R, Rs[-1])
    nees_mean = float(np.mean(nees[10:]))
    gated = n_out_gated / max(1, n_out)
    print(f"star={star} n_eff={n_eff} pos_err={perr:.4f} m att_err={aerr*1e3:.3f} mrad NEES_pos_mean={nees_mean:.2f} (expect ~3) "
          f"outliers_gated={gated:.3f} median_accepted={np.median(acc_counts):.0f} sigma_pos={ekf.sigmas()['pos']:.4f}")
    nees_lo = 0.9 if n_eff == float("inf") else 0.0
    ok = perr < 0.05 and aerr < 2e-3 and nees_lo <= nees_mean <= 9 and gated >= 0.95
    print("PASS" if ok else "FAIL")
    return ok


def _rate(R0, R1, dt):
    from oa.geom import so3_log
    return so3_log(R0.T @ R1) / dt


if __name__ == "__main__":
    lm = sys.argv[1] if len(sys.argv) > 1 else "data/landmarks-v4.json"
    ok = [main(lm, star=s, n_eff=n) for n in (float("inf"), 3.0) for s in (False, True)]
    sys.exit(0 if all(ok) else 1)
