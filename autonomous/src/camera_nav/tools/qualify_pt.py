"""Renderer check (plan Revision 2, L0): is the PT128 nav camera stable enough, against PT2048 and a reset repeat?

render:  one process per condition renders the same fixed poses with the PT nav sensor (flight stage, floods)
         and saves sRGB PNG + HDR (float16 npz). Run three times: --profile PT128 --tag a, --profile PT128 --tag b
         (independent reset), --profile PT2048 --tag ref.
compare: per pose, a vs ref and a vs b:
  image (Option B criteria, AMENDMENT-012, reported): body = reference pixels with any sRGB channel > 2;
    body HDR = |mean body radiance - ref| / ref (criterion <= 5%); body RGB MAE (<= 2 counts) and P99 abs diff (<= 20).
  detector (the gate for this study, decided 31 Oct): detector outputs on each image; correct = confidence
    >= 0.3 and within 8 px of the projected truth landmark (in front, in image); usable count, the overlap of
    correct sets (Jaccard), median pixel shift of landmarks correct in both, consensus-ready (>= 6 correct).
Poses: --poses run_dir:t[,run_dir:t...] (body pose from that flight's trajectory.jsonl at time t).

Usage: /root/isaacpy.sh tools/qualify_pt.py render <out> --poses ... --profile PT128 --tag a
       /root/isaacpy.sh tools/qualify_pt.py compare <out> [--detector data/detector-dr-v2.ts]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
CONF, PX, CONSENSUS = 0.3, 8.0, 6


def poses(spec):
    out = []
    for item in spec.split(','):
        run, t = item.rsplit(':', 1); t = float(t)
        rows = [json.loads(l) for l in open(Path(run) / 'trajectory.jsonl')]
        r = min(rows, key=lambda x: abs(x['t'] - t))
        out.append(dict(name=f'{Path(run).name}@{r["t"]:.0f}', body={'actual_position_m': r['p'], 'actual_quaternion_wxyz': r['q']}))
    return out


def render(a):
    from oa.pt_sensor import start_app, PTNavSensor
    app = start_app()
    from PIL import Image
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = poses(a.poses)
    s = PTNavSensor(app, out / f'stage-{a.tag}', profile=a.profile, floods=a.floods_pt)
    s.prime(P[0]['body'])
    for p in P:
        rgb = s.capture_at(p['body'])
        Image.fromarray(rgb).save(out / f'{a.tag}-{p["name"]}.png')
        np.savez_compressed(out / f'{a.tag}-{p["name"]}.npz', hdr=s.last_hdr[..., :3].astype(np.float16))
        print(a.tag, a.profile, p['name'], 'mean', round(float(rgb.mean()), 2), flush=True)
    (out / f'{a.tag}-meta.json').write_text(json.dumps(dict(profile=a.profile, poses=P, settings=s.expected, floods_pt=a.floods_pt), default=str))
    app.close()


def compare(a):
    from PIL import Image
    from oa.camera import NavCamera
    from oa.detector import Detector, load_landmarks
    from oa.plant import rotation
    from tools.detector_vs_truth import truth_pixels
    out = Path(a.out); cam = NavCamera(); _, L = load_landmarks(a.landmarks); det = Detector(a.detector, sha=None)
    P = json.loads((out / 'ref-meta.json').read_text())['poses']
    rows = []
    for p in P:
        img = {t: np.asarray(Image.open(out / f'{t}-{p["name"]}.png').convert('RGB')) for t in ('a', 'b', 'ref')}
        hdr = {t: np.load(out / f'{t}-{p["name"]}.npz')['hdr'].astype(np.float32) for t in ('a', 'b', 'ref')}
        body = img['ref'].max(axis=2) > 2
        uv_t, z = truth_pixels(cam, L, np.asarray(p['body']['actual_position_m']), rotation(p['body']['actual_quaternion_wxyz']))
        inview = np.isfinite(uv_t[:, 0]) & cam.in_image(np.nan_to_num(uv_t, nan=-1), 0) & (z > 0)
        correct, uv = {}, {}
        for t in img:
            d = det.predict(img[t]); uv[t] = d['uv_px']
            err = np.linalg.norm(d['uv_px'] - np.nan_to_num(uv_t, nan=1e6), axis=1)
            correct[t] = (d['confidence'] >= CONF) & inview & (err < PX)
        row = dict(pose=p['name'], body_frac=round(float(body.mean()), 3), ref_mean=round(float(img['ref'].mean()), 2),
                   correct_ref=int(correct['ref'].sum()))
        for t in ('a', 'b'):
            href, hx = hdr['ref'][body].mean(), hdr[t][body].mean()
            dif = np.abs(img[t].astype(int) - img['ref'].astype(int)).max(axis=2)[body] if body.any() else np.zeros(1)
            both = correct[t] & correct['ref']; union = correct[t] | correct['ref']
            row.update({f'{t}_body_hdr_rel': round(float(abs(hx - href) / max(href, 1e-12)), 4),
                        f'{t}_body_rgb_mae': round(float(dif.mean()), 2), f'{t}_body_rgb_p99': round(float(np.percentile(dif, 99)), 1),
                        f'{t}_correct': int(correct[t].sum()),
                        f'{t}_jaccard': round(float(both.sum() / max(union.sum(), 1)), 3),
                        f'{t}_px_shift_med': round(float(np.median(np.linalg.norm(uv[t][both] - uv['ref'][both], axis=1))), 2) if both.any() else None,
                        f'{t}_consensus_ready_same': bool((correct[t].sum() >= CONSENSUS) == (correct['ref'].sum() >= CONSENSUS))})
        # a vs b (reset repeat, same profile): the PT128 noise floor
        both = correct['a'] & correct['b']; union = correct['a'] | correct['b']
        row['ab_jaccard'] = round(float(both.sum() / max(union.sum(), 1)), 3)
        row['ab_body_rgb_mae'] = round(float(np.abs(img['a'].astype(int) - img['b'].astype(int)).max(axis=2)[body].mean()), 2) if body.any() else 0.0
        rows.append(row); print(json.dumps(row), flush=True)
    (out / 'qualify.json').write_text(json.dumps(rows, indent=1))
    ok = [r['a_body_hdr_rel'] <= .05 and r['a_body_rgb_mae'] <= 2 and r['a_body_rgb_p99'] <= 20 for r in rows]
    print(f'image criteria (Option B) pass {sum(ok)}/{len(rows)} poses; detector: median Jaccard a-ref '
          f'{np.median([r["a_jaccard"] for r in rows]):.3f}, a-b {np.median([r["ab_jaccard"] for r in rows]):.3f}; '
          f'consensus-ready agrees {sum(r["a_consensus_ready_same"] for r in rows)}/{len(rows)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('render'); r.add_argument('out'); r.add_argument('--poses', required=True)
    r.add_argument('--profile', default='PT128'); r.add_argument('--tag', required=True); r.add_argument('--floods-pt', type=float, default=1e8)
    c = sub.add_parser('compare'); c.add_argument('out'); c.add_argument('--detector', default='/root/v3/data/detector-dr-v2.ts')
    c.add_argument('--landmarks', default='/root/v3/data/landmarks-v4.json')
    a = ap.parse_args()
    render(a) if a.cmd == 'render' else compare(a)
