"""Video frames for one recorded mission: what the nav camera saw and a third-person chase view, one RTX pass.

The nav view is re-rendered at the logged TRUE pose with the PT arm's own stage, settings and floodlights
(oa/pt_sensor.py), so it shows what the camera saw. The chase camera is a second render product in the same
stage, outside the vehicle: radially outward from the inspector, slightly up and to the side, looking past the
inspector toward the telescope. Its path is a moving average of the logged trajectory (no jitter).

Usage (Isaac Sim 6.1 python, /root layout of the container runtime):
  /root/isaacpy.sh tools/render_video_frames.py <run_dir> <out_dir> [--every 4] [--t0 0] [--t1 1e9]
      [--floods 1e8] [--chase-w 1280 --chase-h 720] [--back 7 --up 2 --side 2.5] [--chase-gain 1.0]
Writes out_dir/nav/tNNNNNNN.png, out_dir/chase/tNNNNNNN.jpg, out_dir/frames.jsonl. Resumable: frames already
on disk are skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
CENTER = np.array([-3.9768, 5.2e-6, 5.2436])


def chase_path(T, back, up, side, window_s=20.):
    """Eye and look-at per trajectory row: outward from the telescope centre behind the inspector."""
    p = np.array([r['p'] for r in T]); t = np.array([r['t'] for r in T])
    eye, look = [], []
    for i in range(len(T)):
        m = np.abs(t - t[i]) <= window_s
        ps = p[m].mean(0)
        out = ps - CENTER; out /= np.linalg.norm(out)
        lat = np.cross(out, [0., 0., 1.])
        lat = lat / np.linalg.norm(lat) if np.linalg.norm(lat) > 1e-3 else np.array([1., 0., 0.])
        upv = np.cross(lat, out)
        eye.append(ps + back * out + side * lat + up * upv)
        look.append(ps + 0.35 * (CENTER - ps))
    return np.array(eye), np.array(look)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run'); ap.add_argument('out')
    ap.add_argument('--every', type=float, default=4.0)
    ap.add_argument('--t0', type=float, default=0.0); ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--floods', type=float, default=1e8)
    ap.add_argument('--chase-w', type=int, default=1280); ap.add_argument('--chase-h', type=int, default=720)
    ap.add_argument('--back', type=float, default=7.0); ap.add_argument('--up', type=float, default=2.0)
    ap.add_argument('--side', type=float, default=2.5)
    ap.add_argument('--chase-gain', type=float, default=1.0)
    ap.add_argument('--hfov', type=float, default=60.0)
    a = ap.parse_args()
    out = Path(a.out).resolve(); (out / 'nav').mkdir(parents=True, exist_ok=True); (out / 'chase').mkdir(exist_ok=True)
    T = [json.loads(l) for l in open(Path(a.run) / 'trajectory.jsonl')]
    eye, look = chase_path(T, a.back, a.up, a.side)
    sel, next_t = [], a.t0
    for i, r in enumerate(T):
        if r['t'] + 1e-6 < next_t or r['t'] > a.t1: continue
        next_t = round(r['t'] + a.every, 6); sel.append(i)
    name = lambda i: f"t{int(round(T[i]['t'] * 10)):07d}"
    todo = [i for i in sel if not (out / 'chase' / (name(i) + '.jpg')).exists()]
    print(f'{len(sel)} frames selected, {len(todo)} to render', flush=True)
    if not todo: return

    from oa.pt_sensor import start_app, PTNavSensor, shared_reinhard_srgb
    app = start_app()
    from PIL import Image
    from pxr import Gf, UsdGeom
    log = lambda s: print(s, flush=True)
    t_start = time.time()
    body = lambda r: {'t_s': r['t'], 'actual_position_m': r['p'], 'actual_quaternion_wxyz': r['q']}
    s = PTNavSensor(app, out / f'stage-{a.t0:.0f}', floods=a.floods, log=log)   # one stage dir per parallel job
    # Chase camera: a second render product in the same stage.
    cam = UsdGeom.Camera.Define(s.stage, '/World/OAChaseCam')
    ha = 0.036; cam.CreateHorizontalApertureAttr(ha); cam.CreateVerticalApertureAttr(ha * a.chase_h / a.chase_w)
    cam.CreateFocalLengthAttr(ha / 2 / np.tan(np.radians(a.hfov) / 2)); cam.CreateClippingRangeAttr(Gf.Vec2f(.05, 1e6))
    cam_op = UsdGeom.Xformable(cam).MakeMatrixXform()

    def set_chase(i):
        v = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye[i]), Gf.Vec3d(*look[i]), Gf.Vec3d(0, 0, 1))
        cam_op.Set(v.GetInverse())
    set_chase(todo[0])
    prod = s.rep.create.render_product('/World/OAChaseCam', (a.chase_w, a.chase_h))
    ann = s.rep.AnnotatorRegistry.get_annotator('HdrColor'); ann.attach([prod])
    for k in range(200):   # the new product needs its own warm-up
        s.rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
        if np.asarray(ann.get_data()).size > 0: break
    log(f'chase product ready after {k + 1} steps')
    s.prime(body(T[todo[0]]))
    log(f'renderer ready in {time.time() - t_start:.0f}s')
    fo = open(out / 'frames.jsonl', 'a'); tw = time.time()
    for n, i in enumerate(todo):
        r = T[i]; t0 = time.time()
        set_chase(i)
        nav = s.capture_at(body(r))
        hdr = np.array(ann.get_data(), dtype=np.float32, copy=True)
        chase = shared_reinhard_srgb(hdr * a.chase_gain)
        Image.fromarray(nav).save(out / 'nav' / (name(i) + '.png'), compress_level=1)
        Image.fromarray(chase).save(out / 'chase' / (name(i) + '.jpg'), quality=92)
        fo.write(json.dumps({'t': r['t'], 'name': name(i), 'nav_mean': float(nav.mean()), 'chase_mean': float(chase.mean()),
                             'eye': eye[i].tolist(), 'look': look[i].tolist(), 'wall_s': round(time.time() - t0, 2)}) + '\n')
        fo.flush()
        if (n + 1) % 25 == 0:
            log(f'{n + 1}/{len(todo)} frames, t={r["t"]:.0f}s, {(time.time() - tw) / (n + 1):.2f}s/frame')
    fo.close()
    log(f'done: {len(todo)} frames, {(time.time() - tw) / len(todo):.2f}s/frame')
    app.close()


if __name__ == '__main__':
    main()
