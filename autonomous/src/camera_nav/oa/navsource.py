"""Camera-arm navigation seam for oa.loop: oa.nav.Navigator (EKF + star tracker + landmarks + reloc).

oa.loop calls   n = source.estimate_step(now, imu, frame, tick)   every 0.1 s tick:
  imu   : None at tick 0, else dict(t_s, acceleration_B_mps2, omega_B_radps, ...) produced by the plant
          (SimulatedIMU.sample + add_indexed_sensor_noise, as native_backend.advance)
  frame : None except tick%10==0: dict(t_s, rgb=uint8 1232x1028 FAST nav frame rendered at the plant state)
Returns navigation.estimate.NavEstimate. valid=True only while the navigator is TRACKING and the
position-sigma norm <= valid_sigma (0.25 m, from the limits study); the loop's fail-soft supervisor (oa.flight_modes) decides what to
do otherwise -- the old 'invalid after first valid => abort' rule is NOT applied in this arm.

Declared star tracker: once per nav frame R_meas = R_JB_truth @ so3_exp(N(0, star_sigma_rad)).
age_s = time since the last processed nav frame (<= 1 s); seconds since the last accepted landmark
update are reported separately as since_update_s.
"""
import numpy as np


class CameraNavSource:
    name = 'camera'

    def __init__(self, *, detector_path, landmarks_path, truth_attitude, init_truth, seed=0, n_eff=3.0, sigma_acc=7e-4,
                 use_star=True):
        # Flight calibration, 29 Oct (DEV replays + five FAST flights): with consensus gating on, n_eff=3 and
        # sigma_acc=0.7e-3 give 95% coverage 0.947 on FAST (gate band 0.90-0.99). sigma_acc is below the IMU's
        # true 1e-3: an empirical setting that absorbs frame-to-frame correlated landmark errors, which made
        # the filter report about twice the real velocity variance and stalled readiness (dev001).
        from oa.camera import NavCamera
        from oa.detector import Detector, load_landmarks
        from oa.ekf import EkfConfig
        from oa.nav import Navigator, NavConfig
        from oa.geom import so3_exp
        import hashlib
        from pathlib import Path
        self.so3_exp = so3_exp
        self.detector_sha = hashlib.sha256(Path(detector_path).read_bytes()).hexdigest()
        self.det = Detector(detector_path, sha=None)
        _, L = load_landmarks(landmarks_path)
        self.cfg = EkfConfig(n_eff=n_eff, sigma_acc=sigma_acc)
        self.nav = Navigator(NavCamera(), L, self.cfg, NavConfig(use_star=use_star), seed=seed)
        self.use_star = use_star
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 77]))
        self.truth_attitude = truth_attitude      # callable -> R_JB truth (declared star-tracker sensor only)
        self.init_truth = init_truth              # callable -> (p, v, R) at t=0 (declared initial knowledge)
        self.gyro = np.zeros(3); self.last_frame_t = 0.; self.sequence = 0; self.last_rec = None

    def status(self):
        e = self.nav.ekf; s = e.sigmas()
        return dict(lost=bool(self.nav.lost), sig_pos=s['pos'], sig_vel=s['vel'], sig_att=s['att'],
                    since_update_s=float(e.t - e.last_update_t), rec=self.last_rec)

    def estimate_step(self, now, imu, frame, tick):
        from navigation.estimate import NavEstimate
        nav, e, c = self.nav, self.nav.ekf, self.cfg
        if tick == 0:
            p, v, R = self.init_truth()
            nav.init(now, p + self.rng.normal(0, c.init_sigma_p, 3), v + self.rng.normal(0, c.init_sigma_v, 3),
                     R @ self.so3_exp(self.rng.normal(0, c.init_sigma_th, 3)))
        if imu is not None:
            self.gyro = np.asarray(imu['omega_B_radps'], float)
            nav.imu(imu['t_s'], np.asarray(imu['acceleration_B_mps2'], float), self.gyro)
        if frame is not None:
            if self.use_star:
                nav.star(self.truth_attitude() @ self.so3_exp(self.rng.normal(0, c.star_sigma_rad, 3)))
            det = self.det.predict(frame['rgb'])
            self.last_rec = nav.frame(now, det)
            self.last_frame_t = now; self.sequence = tick // 10
        P = e.P
        cov = np.zeros((6, 6))
        cov[0:3, 0:3] = P[0:3, 0:3]; cov[0:3, 3:6] = P[0:3, 6:9]; cov[3:6, 0:3] = P[6:9, 0:3]; cov[3:6, 3:6] = P[6:9, 6:9]
        w_cov = P[12:15, 12:15] + np.eye(3)*c.sigma_gyro**2
        s = e.sigmas()
        valid = (not nav.lost) and s['pos'] <= nav.cfg.valid_sigma
        reason = 'oa-nav-tracking' if valid else ('oa-nav-lost' if nav.lost else 'oa-nav-sigma')
        omega_J = e.R @ (self.gyro - e.bg)
        return NavEstimate(e.p.copy(), e.R.copy(), e.v.copy(), omega_J, cov, P[3:6, 3:6].copy(), now,
                           self.last_frame_t, self.last_frame_t, float(now - self.last_frame_t), 0, int(self.sequence),
                           bool(valid), reason, w_cov)
