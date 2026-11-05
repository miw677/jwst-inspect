"""Telephoto frames at the flown poses: path-traced in Group 1's damage stage, damaged and healthy, with the site pixel.

  /root/isaacpy.sh tools/site_frames.py shots <run_dir> <out_dir> [--hover-every 10]     list the shots from the mission log
  /root/isaacpy.sh tools/site_frames.py render <shots.json> <out_dir> --stage <usda>     render them (resumable)
  /root/isaacpy.sh tools/site_frames.py check <out_dir> <g1_pair_dir> --stage <usda>     re-render one Group 1 pose and compare

The stage is Group 1's aim candidate from damage_detection_v2: the mission scene with the combined_full damage and the
healthy scene as scenario variants, the v3 inspector with its spots. The inspector is placed at the logged TRUE pose
(the camera really was there); a shot's lighting preset is the fault pack's preset for the site's family. Damage is
not scaled and lighting is not tuned (D-apmc5-502). Only the scenario variant differs inside a damaged/healthy pair.

Writes <out>/<shot>__{d,h}.npy (linear HdrColor, float16) and <out>/shots.json with pose, site pixel and range.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
W, H, FOCAL_MM, PITCH_UM = 2464, 2056, 150.0, 3.45
FX = FOCAL_MM * 1e3 / PITCH_UM; CX, CY = W / 2, H / 2
TELE_MOUNT_B = np.array([-0.015, 0.423, -0.006])             # dmg/instruments.py TELEPHOTO
PRESET = {'micrometeoroid_crater': 'mirror_specular', 'film_perforation': 'sunshield_backlit', 'membrane_or_panel_tear': 'sunshield_backlit'}


def rot(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def site_pixel(p_body, q, site):
    """Pixel (x, y) of a world point in the telephoto at this body pose, and its range. Image x = +X_B, image up = +Z_B, forward = +Y_B."""
    R = rot(q); eye = np.asarray(p_body) + R @ TELE_MOUNT_B; d = R.T @ (np.asarray(site) - eye)
    return float(CX + FX * d[0] / d[1]), float(CY - FX * d[2] / d[1]), float(np.linalg.norm(d))


def list_shots(a):
    run = Path(a.run); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T = [json.loads(l) for l in open(run / 'trajectory.jsonl')]; tt = np.array([r['t'] for r in T])
    ev = [json.loads(l) for l in open(run / 'events.jsonl')]
    cfg = json.loads((run / 'config.json').read_text()); cand = {c['key']: c for c in json.loads(Path(cfg['candidates'] or cfg['targets']).read_text())}
    import csv
    labels = {r['anomaly_key']: r for r in csv.DictReader(open(a.labels)) if r['scene'] == 'combined_full' and r.get('drawn', 'True') in ('True', 'true', '1')}
    shots = []

    def add(name, t, key, kind):
        r = T[int(np.argmin(np.abs(tt - t)))]; L = labels.get(key)
        site = [float(L['x_m']), float(L['y_m']), float(L['z_m'])] if L else list(cand[key]['aim'])
        family = L['family_class'] if L else 'healthy'
        preset = PRESET.get(family) or ('mirror_specular' if cand[key].get('region') == 'mirror' else 'sunshield_backlit')
        u, v, rng = site_pixel(r['p'], r['q'], site)
        shots.append(dict(shot=name, t=r['t'], key=key, kind=kind, family=family, preset=preset, p=r['p'], q=r['q'], site=site, u=u, v=v, range_m=rng))

    n = 0
    for e in ev:
        if e.get('event') == 'revisit_capture':
            add(f'c{n:02d}_{e["key"]}', e['t'], e['key'], 'capture'); n += 1
    start = next((e for e in ev if e.get('event') == 'hover_start'), None); end = next((e for e in ev if e.get('event') == 'hover_end'), None)
    if start and end:
        for k, t in enumerate(np.arange(start['t'] + a.hover_every, end['t'] + 1e-6, a.hover_every)):
            add(f'h{k:02d}_{start["key"]}', float(t), start['key'], 'hover')
    (out / 'shots.json').write_text(json.dumps(shots, indent=1))
    print(len(shots), 'shots;', sum(s['kind'] == 'capture' for s in shots), 'captures;', 'in frame', sum(0 <= s['u'] < W and 0 <= s['v'] < H for s in shots))


class StageRenderer:
    def __init__(self, stage_path, log=print):
        from oa.pt_sensor import start_app, pt_settings
        self.app = start_app(); self.log = log
        import carb, omni.usd, omni.replicator.core as rep
        from pxr import Gf, UsdGeom
        self.Gf = Gf; self.rep = rep
        ctx = omni.usd.get_context(); ctx.open_stage(str(stage_path)); self.app.update()
        self.stage = ctx.get_stage(); self.world = self.stage.GetPrimAtPath('/World')
        self.env = self.stage.GetPrimAtPath('/World/Environment'); self.body = self.stage.GetPrimAtPath('/World/Inspector')
        self.select(self.world, 'target', 'jwst'); self.select(self.body, 'lamps', 'off'); self.select(self.body, 'spots', 'on')
        cam = UsdGeom.Camera.Define(self.stage, '/World/CaptureCamera')
        cam.CreateFocalLengthAttr(FOCAL_MM); cam.CreateHorizontalApertureAttr(W * PITCH_UM * 1e-3); cam.CreateVerticalApertureAttr(H * PITCH_UM * 1e-3)
        cam.CreateClippingRangeAttr(Gf.Vec2f(1., 1e6)); self.cam_op = UsdGeom.Xformable(cam).MakeMatrixXform()
        for _ in range(10): self.app.update()
        while True:
            _, loaded, total = ctx.get_stage_loading_status()
            if total == 0 or loaded >= total: break
            self.app.update()
        self.product = rep.create.render_product('/World/CaptureCamera', (W, H))
        self.ann = rep.AnnotatorRegistry.get_annotator('HdrColor'); self.ann.attach([self.product])
        rep.orchestrator.set_capture_on_play(False)
        self.settings = carb.settings.get_settings(); self.expected = pt_settings('PT128')
        # Group 1's telephoto exposure: HdrColor carries it, and with it this pipeline reproduces their frames (check).
        self.expected['/rtx/post/tonemap/exposureTime'] = 0.001953125; self.expected['/rtx/post/tonemap/responsivity'] = 1.0
        for k, v in self.expected.items(): self.settings.set(k, v)
        t0 = time.time()
        while np.asarray(self.ann.get_data()).size == 0:
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
            assert time.time() - t0 < 1500, 'renderer never produced data'
        for k, v in self.expected.items(): self.settings.set(k, v)
        self.steps = 3; self.pose_set = False
        log(f'renderer ready in {time.time() - t0:.0f}s')

    @staticmethod
    def select(prim, vset, value):
        prim.GetVariantSet(vset).SetVariantSelection(value)

    def set_pose(self, p, q, pose_variant=None):
        from pxr import UsdGeom
        Gf = self.Gf; R = rot(q); eye = np.asarray(p) + R @ TELE_MOUNT_B
        if pose_variant: self.select(self.body, 'inspector_pose', pose_variant)
        self.body.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float, p)))
        self.body.GetAttribute('xformOp:orient:aim').Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
        x, z, back = R[:, 0], R[:, 2], -R[:, 1]
        self.cam_op.Set(Gf.Matrix4d(*x, 0, *z, 0, *back, 0, *eye, 1))

    def render(self, preset, scenario):
        self.select(self.env, 'lighting', preset); self.select(self.world, 'scenario', scenario)
        for _ in range(4): self.app.update()
        s = self.settings; spp = self.expected['/rtx/pathtracing/spp']
        s.set('/rtx/pathtracing/spp', 1); s.set('/rtx/pathtracing/spp', spp)
        for _ in range(self.steps):
            self.rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)
        hdr = np.array(self.ann.get_data(), np.float32, copy=True)[..., :3]
        assert hdr.shape[:2] == (H, W) and np.isfinite(hdr).all(), hdr.shape
        return hdr

    def prime(self, s):
        """As the flight's renderer: frames stay black until the camera has moved after the first render."""
        for k in range(6):
            self.set_pose(np.asarray(s['p']) + np.array([0, 0, .01 * (k + 1)]), s['q'], s.get('variant'))
            hdr = self.render(s['preset'], 'dd_healthy')
            if hdr.mean() > 0 and k >= 2: break
        self.log(f'primed after {k + 1} frames, mean {hdr.mean():.4f}')


def render_shots(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    shots = json.loads(Path(a.shots).read_text()); (out / 'shots.json').write_text(json.dumps(shots, indent=1))
    todo = [s for s in shots if not (out / f"{s['shot']}__d.npy").exists() or (s['kind'] != 'hover' and not (out / f"{s['shot']}__h.npy").exists())]
    print(len(shots), 'shots,', len(todo), 'to render', flush=True)
    if not todo: return
    r = StageRenderer(a.stage); r.prime(todo[0]); t0 = time.time()
    for n, s in enumerate(todo):
        r.set_pose(s['p'], s['q'], s.get('variant'))
        for tag, scenario in (('d', 'dd_damaged'), ('h', 'dd_healthy')):
            if tag == 'h' and s['kind'] == 'hover': continue
            hdr = r.render(s['preset'], scenario)
            np.save(out / f"{s['shot']}__{tag}.npy", hdr.astype(np.float16))
        print(f"{n + 1}/{len(todo)} {s['shot']} {s['preset']} range {s['range_m']:.1f} m px ({s['u']:.0f},{s['v']:.0f}) {(time.time() - t0) / (n + 1):.1f} s/shot", flush=True)
    r.app.close()


def check(a):
    """Re-render a Group 1 pose in this pipeline and compare with their frames (same stage, same pose)."""
    pair = Path(a.pair); name = pair.name; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    side = json.loads((pair / f'{name}__d.sidecar.json').read_text()); aux = {v['set']: v['selection'] for v in side['auxiliary_variants']}
    ref = {t: np.load(pair / f'{name}__{t}__HdrColor.npy', mmap_mode='r') for t in 'dh'}
    r = StageRenderer(a.stage)
    pose = r.stage.GetPrimAtPath('/World/Inspector'); r.select(pose, 'inspector_pose', aux['inspector_pose'])
    for _ in range(3): r.app.update()
    p = np.array(pose.GetAttribute('xformOp:translate').Get()); qq = pose.GetAttribute('xformOp:orient:aim').Get(); q = [qq.GetReal(), *qq.GetImaginary()]
    eye = p + rot(q) @ TELE_MOUNT_B; print('eye error vs sidecar', np.linalg.norm(eye - np.array(side['position'])), flush=True)
    r.prime(dict(p=p, q=q, preset=aux['lighting'], variant=aux['inspector_pose'])); r.set_pose(p, q, aux['inspector_pose'])
    res = {}
    for tag, scenario in (('d', 'dd_damaged'), ('h', 'dd_healthy')):
        hdr = r.render(aux['lighting'], scenario); np.save(out / f'check_{name}__{tag}.npy', hdr.astype(np.float16))
        g = np.asarray(ref[tag], np.float32)[..., :3]
        res[tag] = dict(mean_ours=float(hdr.mean()), mean_g1=float(g.mean()), mae=float(np.abs(hdr - g).mean()), ratio_median=float(np.median((hdr + 1e-6) / (g + 1e-6))))
    print(json.dumps(res, indent=1), flush=True); (out / f'check_{name}.json').write_text(json.dumps(res, indent=1))
    r.app.close()


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('shots'); s.add_argument('run'); s.add_argument('out'); s.add_argument('--labels', default='/pack/labels/damage_labels.csv'); s.add_argument('--hover-every', type=float, default=10.0)
    r = sub.add_parser('render'); r.add_argument('shots'); r.add_argument('out'); r.add_argument('--stage', required=True)
    c = sub.add_parser('check'); c.add_argument('out'); c.add_argument('pair'); c.add_argument('--stage', required=True)
    a = ap.parse_args()
    {'shots': list_shots, 'render': render_shots, 'check': check}[a.cmd](a)


if __name__ == '__main__':
    main()
