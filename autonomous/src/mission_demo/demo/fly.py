"""One continuous camera-navigated mission for the demo video: coverage, damage revisits, a hover at a confirmed site, HOME.

  python -m demo.fly --frames <dir> [--hover-s 120] [--hover-family F | --hover-key K] [--nav-every-s 2] <dmg.mission arguments>

Runs the unchanged mission loop (dmg/mission.py) with two additions from outside, so the study code stays as tagged:
  - the revisit phase is demo.hover.HoverRevisitPhase;
  - what the flight already computes is written out for the video, read-only: navigation camera frames with the
    detector's landmarks, and each science capture with the U-Net's flown prediction.
Nothing written here feeds back into the flight. Without the hover the mission is the study's mission.

Writes <frames>/nav/tNNNNNNN.jpg, <frames>/nav.jsonl, <frames>/sci/NNN_{rgb.jpg,mask.png}, <frames>/sci.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oa import oldstack as S

S.setup_paths()

# U-Net class ids to the display colours of the earlier mission video: mirror, sunshield, body; the rest is grey.
PALETTE = np.full((256, 3), 145, np.uint8)
PALETTE[0], PALETTE[1], PALETTE[3], PALETTE[4] = (20, 25, 32), (87, 181, 245), (240, 184, 62), (230, 87, 92)


class FrameLog:
    def __init__(self, root, nav_every_s, landmarks):
        from oa.camera import NavCamera
        from oa.detector import load_landmarks
        self.root = Path(root); (self.root / 'nav').mkdir(parents=True, exist_ok=True); (self.root / 'sci').mkdir(exist_ok=True)
        self.every = int(round(nav_every_s * 10)); self.pending = None; self.cam = NavCamera(); _, self.L = load_landmarks(landmarks)
        self.nav_rows = open(self.root / 'nav.jsonl', 'w'); self.sci_rows = open(self.root / 'sci.jsonl', 'w'); self.n_sci = 0

    def nav_frame(self, rgb, state):
        from PIL import Image
        tick = int(round(state['t_s'] * 10))
        if tick % self.every:
            return
        name = f't{tick:07d}'
        Image.fromarray(rgb).resize((616, 514), Image.BILINEAR).save(self.root / 'nav' / f'{name}.jpg', quality=88)
        self.pending = (name, state)

    def detections(self, d):
        if self.pending is None:
            return
        from oa.reloc import known_attitude_position
        from render.cached_raster import rotation
        name, state = self.pending; self.pending = None
        conf, uv = np.asarray(d['confidence']), np.asarray(d['uv_px']); R = rotation(state['actual_quaternion_wxyz'])
        fix = known_attitude_position(self.cam, R, self.L, d, min_inliers=6, rng=np.random.default_rng(0))     # own rng: the flight's stays untouched
        used = np.zeros(len(conf), bool)
        if fix is not None:
            Pc = ((self.L - np.asarray(fix['p_body'])) @ R - self.cam.t_B) @ self.cam.R_B_C; uvp = self.cam.project(Pc)
            used = (conf >= .5) & (np.linalg.norm(uv - np.nan_to_num(uvp, nan=1e6), axis=1) < 6)
        keep = np.flatnonzero(conf >= .5)
        self.nav_rows.write(json.dumps(dict(name=name, t=state['t_s'], uv=np.round(uv[keep], 1).tolist(), used=used[keep].astype(int).tolist())) + '\n')
        self.nav_rows.flush()

    def science(self, rgb, ids, obs):
        from PIL import Image
        i = self.n_sci; self.n_sci += 1
        Image.fromarray(rgb).resize((616, 514), Image.BILINEAR).save(self.root / 'sci' / f'{i:03d}_rgb.jpg', quality=90)
        Image.fromarray(PALETTE[np.asarray(ids, np.uint8)]).resize((616, 514), Image.NEAREST).save(self.root / 'sci' / f'{i:03d}_mask.png')
        self.sci_rows.write(json.dumps(dict(index=i, t=obs['capture_time_s'], frame_id=obs['frame_id'], fraction=obs['component_fraction'],
                                            foreground=obs['foreground_fraction'])) + '\n')
        self.sci_rows.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--frames', required=True); ap.add_argument('--nav-every-s', type=float, default=2.0)
    ap.add_argument('--hover-s', type=float, default=120.0)
    ap.add_argument('--hover-family', default='micrometeoroid_crater'); ap.add_argument('--hover-key', default=None)
    a, rest = ap.parse_known_args(argv)
    landmarks = next((rest[i + 1] for i, x in enumerate(rest) if x == '--nav-landmarks'), '/root/v3/data/landmarks-v4.json')
    log = FrameLog(a.frames, a.nav_every_s, landmarks)

    from dmg import revisit as R
    from demo.hover import HoverRevisitPhase
    HoverRevisitPhase.hover_s, HoverRevisitPhase.hover_family, HoverRevisitPhase.hover_key = a.hover_s, a.hover_family, a.hover_key
    R.RevisitPhase = HoverRevisitPhase                  # dmg.mission imports it inside main()

    from oa.detector import Detector
    nav0, sci0, predict0, unet0 = S.SharedRaster.nav, S.SharedRaster.sci, Detector.predict, S.load_unet

    def nav(self, body_state, K=None):
        rgb = nav0(self, body_state, K); log.nav_frame(rgb, body_state); return rgb

    def predict(self, rgb):
        d = predict0(self, rgb); log.detections(d); return d

    def load_unet():
        adapter, semantic = unet0(); observe = adapter.observe

        def tee(rgb, *, frame_id, capture_time_s):
            ids, obs = observe(rgb, frame_id=frame_id, capture_time_s=capture_time_s); log.science(rgb, ids, obs); return ids, obs
        adapter.observe = tee
        return adapter, semantic

    S.SharedRaster.nav, Detector.predict, S.load_unet = nav, predict, load_unet
    from dmg import mission
    return mission.main(rest)


if __name__ == '__main__':
    sys.exit(main())
