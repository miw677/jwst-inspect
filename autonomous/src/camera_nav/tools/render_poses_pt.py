"""Render the frames of a FAST training dataset again with the PT nav sensor: matched data for the R2P 2x2.

Plan Revision 2, L1 (31 Oct): a FAST-trained and a PT-trained detector must see the same poses, the same
floodlight gain per frame, the same labels and the same TRAIN/DEV split, so only the renderer differs.
Source rows come from tools/make_dataset.py (31 Oct or later: rows carry body_state and fl_gain). Labels are
geometry only (projected landmarks, visibility from the raster distance buffer), so they carry over unchanged.
PT floodlight intensity = --floods-pt x fl_gain (FAST 3e6 <-> PT 1e8, as in flight).

Usage (one process per GPU):
  CUDA_VISIBLE_DEVICES=g /root/isaacpy.sh tools/render_poses_pt.py <fast_dataset> <out> --part g/8 [--profile PT128]
then: cat <out>/labels-part*.jsonl > <out>/labels.jsonl
Writes <out>/img/<same names>.png and <out>/labels-part<k>of<n>.jsonl (source row + pt_mean, pt_profile).
Resumable.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--part', default='0/1'); ap.add_argument('--profile', default='PT128')
    ap.add_argument('--floods-pt', type=float, default=1e8); ap.add_argument('--flood-cone', type=float, default=35.0)
    a = ap.parse_args()
    k, n = map(int, a.part.split('/'))
    src, out = Path(a.src).resolve(), Path(a.out).resolve(); (out / 'img').mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(src / 'labels.jsonl')]
    assert all('body_state' in r and 'fl_gain' in r for r in rows), 'source rows lack body_state/fl_gain'
    mine = [r for i, r in enumerate(rows) if i % n == k]
    lab = out / f'labels-part{k}of{n}.jsonl'
    done = {json.loads(l)['image'] for l in open(lab)} if lab.exists() else set()
    todo = [r for r in mine if r['image'] not in done]
    print(f'{len(mine)} rows in part {k}/{n}, {len(todo)} to render', flush=True)
    if not todo: return

    from oa.pt_sensor import start_app, PTNavSensor
    app = start_app()
    from PIL import Image
    from pxr import UsdLux
    s = PTNavSensor(app, out / f'stage-{k}', profile=a.profile, floods=a.floods_pt, flood_cone=a.flood_cone)
    lights = [UsdLux.SphereLight(s.stage.GetPrimAtPath(f'/World/Inspector/OAFlood{j}')).GetIntensityAttr() for j in range(4)]
    s.prime(todo[0]['body_state'])
    fo = open(lab, 'a'); tw = time.time()
    for m, r in enumerate(todo):
        for at in lights: at.Set(float(a.floods_pt * r['fl_gain']))
        rgb = s.capture_at(r['body_state'])
        Image.fromarray(rgb).save(out / r['image'], compress_level=1)
        fo.write(json.dumps(dict(r, pt_mean=round(float(rgb.mean()), 2), pt_profile=a.profile)) + '\n'); fo.flush()
        if (m + 1) % 100 == 0:
            print(f'{m + 1}/{len(todo)} frames, {(time.time() - tw) / (m + 1):.2f}s/frame', flush=True)
    fo.close()
    print('done', len(todo), flush=True)
    app.close()


if __name__ == '__main__':
    main()
