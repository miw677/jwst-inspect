"""Navigator: EKF + star tracker + per-landmark tracking + relocalization, with an
explicit TRACKING / LOST state.

TRACKING: per-landmark gated batch updates (oa/ekf.py). With track_consensus_min > 0 (added 29 Oct,
after the PT replay of the lit route: up to ~90% of confident detections were look-alikes and the few that
passed the gate dragged the filter 1 m off while it stayed confident), a frame updates the filter only from
a RANSAC-consistent landmark set (known-attitude position fit) that also agrees with the filter; otherwise
the filter coasts and its sigma grows honestly until LOST.
LOST (entered when position sigma > lost_sigma or no accepted landmark for
lost_after_s): no per-landmark updates at all, because a wide gate admits
look-alikes and collapses the covariance onto a wrong answer (seen in the
full-route replay, 29 Oct). Only relocalization runs, and a fix is accepted
only when two consecutive frames agree after accounting for the filter's own
predicted motion between them.
"""
from dataclasses import dataclass

import numpy as np

from .ekf import Ekf, EkfConfig
from .reloc import known_attitude_position, pnp_pose


@dataclass
class NavConfig:
    lost_sigma: float = 0.5           # m, norm of the 3 position sigmas
    valid_sigma: float = 0.25         # m; estimate offered to the controller as valid (NOMINAL) only below this
                                      # (limits study 29 Oct). Separate from lost_sigma: a 0.25 m LOST threshold
                                      # made the navigator flip LOST/RELOC (56 relocalizations on the PT replay).
    lost_after_s: float = 1e9         # 29 Oct: coast on IMU+star until sigma says lost (5 s rule fired at 5 cm error)
    reloc_min_inliers: int = 6
    reloc_max_rms: float = 4.0        # px
    reloc_agree_m: float = 0.30       # two consecutive fixes must agree within this
    use_star: bool = True
    track_consensus_min: int = 6      # minimum RANSAC inliers for a TRACKING update (0 = off, the pre-29-Oct behaviour)
    consensus_chi2: float = 16.27     # chi2(3) 0.999: consensus fix vs filter position


class Navigator:
    def __init__(self, cam, L, ekf_cfg: EkfConfig, nav_cfg: NavConfig, seed=0):
        self.cam, self.L = cam, L
        self.ekf = Ekf(ekf_cfg, cam, L)
        self.cfg = nav_cfg
        self.rng = np.random.default_rng(seed)
        self.lost = False
        self._pending = None          # (t, p_fix, ekf_p_at_fix)
        self.events = []

    def init(self, t, p, v, R):
        self.ekf.init(t, p, v, R)

    def imu(self, t, acc_B, gyro_B):
        self.ekf.propagate(t, acc_B, gyro_B)

    def star(self, R_JB_meas):
        self.ekf.update_star_tracker(R_JB_meas)

    def frame(self, t, det):
        """Process one nav frame's detections. Returns a small record."""
        e, c = self.ekf, self.cfg
        since = t - e.last_update_t
        if not self.lost and (e.sigmas()["pos"] > c.lost_sigma or since > c.lost_after_s):
            self.lost = True; self._pending = None
            self.events.append((t, "LOST"))
        rec = {"n_acc": 0, "n_gated": 0, "reloc": 0, "lost": self.lost}
        if self.lost:
            fix = (known_attitude_position(self.cam, e.R, self.L, det, min_inliers=c.reloc_min_inliers, rng=self.rng)
                   if c.use_star else pnp_pose(self.cam, self.L, det, min_inliers=max(6, c.reloc_min_inliers)))
            if fix is None or fix["rms_px"] > c.reloc_max_rms:
                self._pending = None
                return rec
            if self._pending is not None:
                t0, p0, e0 = self._pending
                predicted = p0 + (e.p - e0)          # first fix moved by the filter's own displacement
                if np.linalg.norm(fix["p_body"] - predicted) <= c.reloc_agree_m:
                    e.reset_position(fix["p_body"], fix["sigma_p"])
                    if not c.use_star:
                        e.R = fix["R_JB"]
                    e.last_update_t = t
                    self.lost = False; self._pending = None
                    # Update at once from the RANSAC-consistent landmarks only.
                    only = dict(det); conf = np.zeros_like(np.asarray(det["confidence"]))
                    conf[fix["inliers"]] = np.asarray(det["confidence"])[fix["inliers"]]
                    only["confidence"] = conf
                    r = e.update_landmarks(only, t=t)
                    rec["n_acc"] = int(r["n_accepted"])
                    rec["reloc"] = len(fix["inliers"]); rec["lost"] = False
                    self.events.append((t, "RELOC", len(fix["inliers"])))
                    return rec
            self._pending = (t, fix["p_body"].copy(), e.p.copy())
            return rec
        if c.track_consensus_min:
            fix = known_attitude_position(self.cam, e.R, self.L, det, min_inliers=c.track_consensus_min, rng=self.rng)
            if fix is None or fix["rms_px"] > c.reloc_max_rms:
                rec["coast"] = "no_consensus"
                return rec
            d = fix["p_body"] - e.p
            if d @ np.linalg.solve(e.P[0:3, 0:3] + np.eye(3) * fix["sigma_p"] ** 2, d) > c.consensus_chi2:
                rec["coast"] = "disagree"
                return rec
            only = dict(det); conf = np.zeros_like(np.asarray(det["confidence"]))
            conf[fix["inliers"]] = np.asarray(det["confidence"])[fix["inliers"]]
            only["confidence"] = conf; det = only
        r = e.update_landmarks(det, t=t)
        rec["n_acc"] = int(r["n_accepted"]); rec["n_gated"] = int((r["status"] == "gated").sum())
        return rec
