"""L1 navigation replay along a FINAL truth-arm mission with the L1 frames of one renderer (plan Revision 2, L1/L2).

The truth mission's own IMU samples (oa.loop --log-imu) drive the filter, the L1 frames of that start (one every
5 s: tools/make_dataset.py --states, tools/render_poses_pt.py) are the camera, and truth comes from the mission's
trajectory.jsonl. Same code path as tools/replay.py (oa.nav.Navigator) with the flight filter settings of
oa.navsource.CameraNavSource (n_eff 3, sigma_acc 0.7e-3, star tracker). Flight uses a 1 Hz camera; the L1 frames
are every 5 s, a declared approximation. Writes rows.jsonl (every L1 frame, with the estimate itself for the
L2 decision replay) and summary.json.

Usage: /root/isaacpy.sh tools/l1_replay.py <truth_run_dir> <l1_dir> <out_dir> --model <detector.ts> --start finalNNN
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa.camera import NavCamera  # noqa: E402
from oa.detector import Detector, load_landmarks  # noqa: E402
from oa.ekf import EkfConfig  # noqa: E402
from oa.geom import R_to_quat, quat_to_R  # noqa: E402
from oa.nav import NavConfig, Navigator  # noqa: E402
from tools.replay import run, summarise  # noqa: E402


class LoopEpisode:
    """The Episode interface tools/replay.run needs, built from an oa.loop run and L1 frames."""

    def __init__(self, run_dir, l1_dir, start):
        run_dir, l1_dir = Path(run_dir), Path(l1_dir)
        imu = [json.loads(l) for l in open(run_dir / "imu.jsonl")]
        self.imu_t = np.array([r["t_s"] for r in imu])
        self.imu_acc = np.array([r["acceleration_B_mps2"] for r in imu])
        self.imu_gyro = np.array([r["omega_B_radps"] for r in imu])
        tr = [json.loads(l) for l in open(run_dir / "trajectory.jsonl")]
        self.truth_t = np.array([r["t"] for r in tr])
        self.truth_p = np.array([r["p"] for r in tr])
        self.truth_v = np.array([r["v"] for r in tr])
        self.truth_R = np.array([quat_to_R([q[1], q[2], q[3], q[0]]) for q in (r["q"] for r in tr)])
        rows = [json.loads(l) for l in open(l1_dir / "labels.jsonl")]
        self.frames = sorted((r["t"], l1_dir / r["image"]) for r in rows if r["start"] == start)

    def truth_at(self, t):
        i = int(np.argmin(np.abs(self.truth_t - t)))
        return self.truth_p[i], self.truth_v[i], self.truth_R[i], float(self.truth_t[i])

    def load_rgb(self, path):
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("l1"); ap.add_argument("out")
    ap.add_argument("--model", required=True); ap.add_argument("--start", required=True)
    ap.add_argument("--landmarks", default="/root/v3/data/landmarks-v4.json")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cam = NavCamera(); _, L = load_landmarks(a.landmarks)
    det = Detector(a.model, sha=None)
    est, frame = [], Navigator.frame   # also keep the estimate itself at every frame, for the L2 decision replay

    def frame_and_record(nav, t, d):
        rec = frame(nav, t, d); e = nav.ekf; q = R_to_quat(e.R)   # xyzw
        P = e.P; cov = np.zeros((6, 6))   # position/attitude blocks as oa.navsource.CameraNavSource reports them
        cov[0:3, 0:3] = P[0:3, 0:3]; cov[0:3, 3:6] = P[0:3, 6:9]; cov[3:6, 0:3] = P[6:9, 0:3]; cov[3:6, 3:6] = P[6:9, 6:9]
        est.append(dict(est_p=e.p.tolist(), est_v=e.v.tolist(), est_q_wxyz=[q[3], q[0], q[1], q[2]], est_cov6=cov.tolist(),
                        est_vcov=P[3:6, 3:6].tolist(), est_lost=bool(nav.lost)))
        return rec
    Navigator.frame = frame_and_record
    rows = run(LoopEpisode(a.run, a.l1, a.start), det, cam, L, EkfConfig(n_eff=3.0, sigma_acc=7e-4), star=True,
               nav_cfg=NavConfig(use_star=True))
    rows = [dict(r, **e) for r, e in zip(rows, est)]
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = dict(summarise(rows), start=a.start, detector_sha256=det.sha, l1=str(a.l1))
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
