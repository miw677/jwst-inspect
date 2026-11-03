"""Reader for a recorded iteration-2 mission export (the `episode/` folder).

Layout (verified on FAST1555, exec611-s15401):
  public/frames.jsonl            one row per nav frame: PNG_path, identity.capture_t_s
  public/rgb/NNNNNN.png          1232x1028 nav frames
  public/IMU.jsonl               10 Hz: t_s, acceleration_B_mps2, omega_B_radps
  private/physical-states.jsonl  10 Hz truth: body.actual_position_m, actual_quaternion_wxyz, velocity_m_s
  public/NAV-CAMERA.jsonl        old pipeline per-frame accepted / rejection_reason, C_J_m, R_Ccv_J
"""
import json
from pathlib import Path

import numpy as np

from .geom import quat_to_R


def _rows(p):
    with open(p) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


class Episode:
    def __init__(self, root):
        root = Path(root)
        if (root / "public").is_dir():
            self.ep = root
        else:
            self.ep = next(root.glob("resources/*/LIVE*/episode"))
        pub, priv = self.ep / "public", self.ep / "private"
        self.frames = [(r["identity"]["capture_t_s"], pub / r["PNG_path"]) for r in _rows(pub / "frames.jsonl")]
        imu = list(_rows(pub / "IMU.jsonl"))
        self.imu_t = np.array([r["t_s"] for r in imu])
        self.imu_acc = np.array([r["acceleration_B_mps2"] for r in imu])
        self.imu_gyro = np.array([r["omega_B_radps"] for r in imu])
        tr = [r["body"] for r in _rows(priv / "physical-states.jsonl")]
        self.truth_t = np.array([b["t_s"] for b in tr])
        self.truth_p = np.array([b["actual_position_m"] for b in tr])
        self.truth_v = np.array([b["velocity_m_s"] for b in tr])
        q = np.array([b["actual_quaternion_wxyz"] for b in tr])
        self.truth_R = np.array([quat_to_R([w[1], w[2], w[3], w[0]]) for w in q])
        self.truth_clear = np.array([b.get("clearance_lower_bound_m", np.nan) for b in tr])
        self.old_nav = {round(r["capture_t_s"], 3): r for r in _rows(pub / "NAV-CAMERA.jsonl")}

    @classmethod
    def with_rendered_frames(cls, episode_root, render_dir):
        """Use a recorded episode's IMU and truth, but nav frames rendered by tools/render_route*.py."""
        ep = cls.__new__(cls)
        root = Path(episode_root)
        ep.ep = root if (root / "private").is_dir() else next(root.glob("resources/*/LIVE*/episode"))
        pub, priv = ep.ep / "public", ep.ep / "private"
        rd = Path(render_dir)
        ep.frames = [(r["t"], rd / r["png"]) for r in _rows(rd / "frames.jsonl")]
        imu = list(_rows(pub / "IMU.jsonl"))
        ep.imu_t = np.array([r["t_s"] for r in imu])
        ep.imu_acc = np.array([r["acceleration_B_mps2"] for r in imu])
        ep.imu_gyro = np.array([r["omega_B_radps"] for r in imu])
        tr = [r["body"] for r in _rows(priv / "physical-states.jsonl")]
        ep.truth_t = np.array([b["t_s"] for b in tr])
        ep.truth_p = np.array([b["actual_position_m"] for b in tr])
        ep.truth_v = np.array([b["velocity_m_s"] for b in tr])
        q = np.array([b["actual_quaternion_wxyz"] for b in tr])
        ep.truth_R = np.array([quat_to_R([w[1], w[2], w[3], w[0]]) for w in q])
        ep.truth_clear = np.array([b.get("clearance_lower_bound_m", np.nan) for b in tr])
        ep.old_nav = {}
        return ep

    def truth_at(self, t):
        i = int(np.argmin(np.abs(self.truth_t - t)))
        return self.truth_p[i], self.truth_v[i], self.truth_R[i], float(self.truth_t[i])

    def load_rgb(self, path):
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))
