"""Error-state EKF with per-landmark pixel updates.

Nominal state: p (body origin in JWST frame J, m), v (m/s), R (body->J),
b_a (accel bias, body), b_g (gyro bias, body).
Error state (15): dp, dv, dth (body frame, R = R_hat Exp(dth)), db_a, db_g.

Differences from the iteration-2 estimator that flew:
- Each landmark is its own 2-D pixel measurement. Two or three good landmarks
  still help; nothing waits for six.
- Each landmark is gated against the filter's own prediction (Mahalanobis),
  so a look-alike landmark far from where it should be is ignored.
- Optional star tracker gives attitude directly.
- No hard "camera age" validity flag. Uncertainty grows and the mode logic
  (oa/modes.py) decides what the vehicle may do.
"""
from dataclasses import dataclass
import numpy as np

from .geom import skew, so3_exp, so3_log

CHI2_2DOF = {0.99: 9.21, 0.999: 13.82, 0.9999: 18.42}


@dataclass
class EkfConfig:
    gravity_J: tuple = (0.0, 0.0, 0.0)
    sigma_acc: float = 1e-3        # accel white noise, m/s^2 per sample at the IMU rate
    sigma_gyro: float = 1e-4       # gyro white noise, rad/s per sample
    sigma_ba_rw: float = 1e-6      # accel bias random walk, m/s^2 per sqrt(s)
    sigma_bg_rw: float = 1e-7      # gyro bias random walk, rad/s per sqrt(s)
    imu_dt_nominal: float = 0.1
    px_sigma_floor: float = 1.0    # minimum pixel sigma
    px_sigma_scale: float = 1.0    # multiply detector sigma
    min_confidence: float = 0.3
    gate_prob: float = 0.999
    max_landmarks_per_frame: int = 98
    update_mode: str = "batch"     # "batch" (gate all vs prior, then one update) or "sequential"
    n_eff: float = 4.0             # batch: a frame counts as at most this many independent landmarks
    star_sigma_rad: float = 1e-4   # ~20 arcsec, 1-sigma per axis
    init_sigma_p: float = 0.05
    init_sigma_v: float = 0.005
    init_sigma_th: float = 0.005
    init_sigma_ba: float = 5e-4
    init_sigma_bg: float = 2e-5


class Ekf:
    def __init__(self, cfg: EkfConfig, camera, landmarks_J):
        self.cfg = cfg
        self.cam = camera
        self.L = np.asarray(landmarks_J, dtype=float)
        self.g = np.asarray(cfg.gravity_J, dtype=float)
        self.t = None
        self.p = np.zeros(3); self.v = np.zeros(3); self.R = np.eye(3)
        self.ba = np.zeros(3); self.bg = np.zeros(3)
        self.P = np.eye(15)
        self.last_update_t = None

    # ---------------- setup ----------------
    def init(self, t, p, v, R, ba=None, bg=None):
        c = self.cfg
        self.t = float(t)
        self.p = np.array(p, float); self.v = np.array(v, float); self.R = np.array(R, float)
        self.ba = np.zeros(3) if ba is None else np.array(ba, float)
        self.bg = np.zeros(3) if bg is None else np.array(bg, float)
        s = np.r_[[c.init_sigma_p] * 3, [c.init_sigma_v] * 3, [c.init_sigma_th] * 3,
                  [c.init_sigma_ba] * 3, [c.init_sigma_bg] * 3]
        self.P = np.diag(s ** 2)
        self.last_update_t = self.t

    # ---------------- propagation ----------------
    def propagate(self, t, acc_B, gyro_B):
        """Advance to time t using IMU sample (specific force, angular rate) held over [self.t, t]."""
        dt = float(t) - self.t
        if dt <= 0:
            return
        c = self.cfg
        w = np.asarray(gyro_B, float) - self.bg
        f = np.asarray(acc_B, float) - self.ba
        a_J = self.R @ f + self.g
        R_old = self.R
        self.p = self.p + self.v * dt + 0.5 * a_J * dt * dt
        self.v = self.v + a_J * dt
        self.R = R_old @ so3_exp(w * dt)

        F = np.eye(15)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R_old @ skew(f) * dt
        F[3:6, 9:12] = -R_old * dt
        F[6:9, 6:9] = so3_exp(-w * dt)
        F[6:9, 12:15] = -np.eye(3) * dt
        # Per-sample noise scaled to dt relative to the nominal IMU period.
        k = dt / c.imu_dt_nominal
        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * (c.sigma_acc * dt) ** 2 * k
        Q[6:9, 6:9] = np.eye(3) * (c.sigma_gyro * dt) ** 2 * k
        Q[9:12, 9:12] = np.eye(3) * c.sigma_ba_rw ** 2 * dt
        Q[12:15, 12:15] = np.eye(3) * c.sigma_bg_rw ** 2 * dt
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self.t = float(t)

    # ---------------- measurements ----------------
    def _inject(self, dx):
        self.p += dx[0:3]; self.v += dx[3:6]
        self.R = self.R @ so3_exp(dx[6:9])
        self.ba += dx[9:12]; self.bg += dx[12:15]

    def _joseph(self, H, Rm, r):
        S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ r
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ Rm @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self._inject(dx)
        return dx

    def predict_landmarks(self):
        """Predicted pixels (N,2), optical-frame points (N,3), and helpers for Jacobians."""
        R_CB = self.cam.R_B_C.T
        y = (self.L - self.p) @ self.R          # rows: R^T (P_J - p)
        P_C = (y - self.cam.t_B) @ R_CB.T
        uv = self.cam.project(P_C)
        return uv, P_C, y

    def landmark_jacobian(self, P_C, y):
        R_CB = self.cam.R_B_C.T
        X, Y, Z = P_C
        fx, fy = self.cam.fx, self.cam.fy
        J_proj = np.array([[fx / Z, 0, -fx * X / Z ** 2], [0, fy / Z, -fy * Y / Z ** 2]])
        H = np.zeros((2, 15))
        H[:, 0:3] = J_proj @ (-R_CB @ self.R.T)
        H[:, 6:9] = J_proj @ (R_CB @ skew(y))
        return H

    def update_landmarks(self, det, t=None):
        """Sequential per-landmark update with predicted-window gating.

        det: dict uv_px (N,2), confidence (N,), sigma_px (N,).
        Returns a per-landmark record: status in {'accepted','gated','low_conf','not_visible'}.
        """
        c = self.cfg
        if c.update_mode == "batch":
            return self._update_batch(det, t)
        gate = CHI2_2DOF[c.gate_prob]
        uv_det = np.asarray(det["uv_px"]); conf = np.asarray(det["confidence"]); sig = np.asarray(det["sigma_px"])
        uv_pred, P_C, y = self.predict_landmarks()
        visible = np.isfinite(uv_pred[:, 0]) & self.cam.in_image(np.nan_to_num(uv_pred, nan=-1e9), margin=0)
        order = np.argsort(-conf)
        rec = {"status": np.array(["not_visible"] * len(self.L), dtype=object),
               "d2": np.full(len(self.L), np.nan), "resid_px": np.full(len(self.L), np.nan)}
        n_acc = 0
        for i in order:
            if conf[i] < c.min_confidence:
                rec["status"][i] = "low_conf"; continue
            if not visible[i]:
                continue
            # Recompute prediction after previous updates (sequential EKF).
            uv_p, P_Ci, y_i = self._predict_one(i)
            if not np.isfinite(uv_p).all():
                continue
            H = self.landmark_jacobian(P_Ci, y_i)
            s = max(c.px_sigma_floor, c.px_sigma_scale * sig[i])
            Rm = np.eye(2) * s * s
            r = uv_det[i] - uv_p
            S = H @ self.P @ H.T + Rm
            d2 = float(r @ np.linalg.solve(S, r))
            rec["d2"][i] = d2; rec["resid_px"][i] = float(np.linalg.norm(r))
            if d2 > gate:
                rec["status"][i] = "gated"; continue
            self._joseph(H, Rm, r)
            rec["status"][i] = "accepted"; n_acc += 1
            if n_acc >= c.max_landmarks_per_frame:
                break
        if n_acc and t is not None:
            self.last_update_t = float(t)
        rec["n_accepted"] = n_acc
        return rec

    def _update_batch(self, det, t):
        """Gate every landmark against the prior with the per-landmark pixel noise, then
        make one joint update whose noise is inflated so the frame carries at most
        n_eff landmarks' worth of information (landmark errors in one frame share a
        viewpoint-dependent bias, measured in Stage 0 replay)."""
        c = self.cfg
        gate = CHI2_2DOF[c.gate_prob]
        uv_det = np.asarray(det["uv_px"]); conf = np.asarray(det["confidence"]); sig = np.asarray(det["sigma_px"])
        n = len(self.L)
        rec = {"status": np.array(["not_visible"] * n, dtype=object), "d2": np.full(n, np.nan), "resid_px": np.full(n, np.nan)}
        Hs, rs, ss, idx = [], [], [], []
        for i in range(n):
            if conf[i] < c.min_confidence:
                rec["status"][i] = "low_conf"; continue
            uv_p, P_Ci, y_i = self._predict_one(i)
            if not np.isfinite(uv_p).all() or not self.cam.in_image(uv_p[None], 0)[0]:
                continue
            H = self.landmark_jacobian(P_Ci, y_i)
            s = max(c.px_sigma_floor, c.px_sigma_scale * sig[i])
            r = uv_det[i] - uv_p
            S = H @ self.P @ H.T + np.eye(2) * s * s
            d2 = float(r @ np.linalg.solve(S, r))
            rec["d2"][i] = d2; rec["resid_px"][i] = float(np.linalg.norm(r))
            if d2 > gate:
                rec["status"][i] = "gated"; continue
            Hs.append(H); rs.append(r); ss.append(s); idx.append(i)
        m = len(idx)
        rec["n_accepted"] = m
        if m == 0:
            return rec
        infl = max(1.0, m / c.n_eff)
        H = np.vstack(Hs); r = np.concatenate(rs)
        Rm = np.diag(np.repeat(np.square(ss), 2)) * infl
        self._joseph(H, Rm, r)
        rec["status"][idx] = "accepted"
        if t is not None:
            self.last_update_t = float(t)
        return rec

    def _predict_one(self, i):
        R_CB = self.cam.R_B_C.T
        y = self.R.T @ (self.L[i] - self.p)
        P_C = R_CB @ (y - self.cam.t_B)
        uv = self.cam.project(P_C[None])[0]
        return uv, P_C, y

    def update_star_tracker(self, R_meas_JB, sigma=None):
        s = self.cfg.star_sigma_rad if sigma is None else sigma
        r = so3_log(self.R.T @ R_meas_JB)
        H = np.zeros((3, 15)); H[:, 6:9] = np.eye(3)
        return self._joseph(H, np.eye(3) * s * s, r)

    def reset_position(self, p_meas, sigma_p, sigma_v_floor=0.03):
        """Re-anchor after relocalization: position replaced, cross-terms dropped,
        velocity uncertainty widened so the next frames can correct it."""
        self.p = np.array(p_meas, float)
        self.P[0:3, :] = 0.0; self.P[:, 0:3] = 0.0
        self.P[0:3, 0:3] = np.eye(3) * sigma_p ** 2
        sv = np.sqrt(np.clip(np.diag(self.P)[3:6], 0, None))
        for k in range(3):
            if sv[k] < sigma_v_floor:
                self.P[3 + k, 3 + k] = sigma_v_floor ** 2

    def update_pose(self, p_meas, R_meas, sigma_p, sigma_th):
        """Loosely coupled fallback: a full pose fix (used for re-acquisition)."""
        r = np.r_[p_meas - self.p, so3_log(self.R.T @ R_meas)]
        H = np.zeros((6, 15)); H[0:3, 0:3] = np.eye(3); H[3:6, 6:9] = np.eye(3)
        Rm = np.diag([sigma_p ** 2] * 3 + [sigma_th ** 2] * 3)
        return self._joseph(H, Rm, r)

    # ---------------- reporting ----------------
    def sigmas(self):
        d = np.sqrt(np.clip(np.diag(self.P), 0, None))
        return {"pos": float(np.linalg.norm(d[0:3])), "vel": float(np.linalg.norm(d[3:6])),
                "att": float(np.linalg.norm(d[6:9]))}
