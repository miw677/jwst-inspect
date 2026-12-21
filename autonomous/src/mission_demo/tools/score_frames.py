"""Run the Stage 2 detector on the telephoto frames rendered at the flown poses (tools/site_frames.py).

  python tools/score_frames.py <frames_dir> <folds_dir> [--stride 6] [--detector-tool path]

For a damage site the model is the fold that never saw that site; for a healthy decoy the score is the mean of all
folds. Three outputs per shot:
  p_site        score of the 48 px patch at the site's pixel (best of the small pointing-jitter window, as in training);
  p_site_h      the same pixel in the healthy render;
  heat          score of every patch on a stride grid over the frame, the detector looking without being told where
                to look; peak_p, peak_uv and peak_dist_px say where it fired hardest.
Writes <frames_dir>/scores.json and <frames_dir>/<shot>__heat.npy.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from detector_folds import load_detector

SIZE, JITTER = 48, 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('frames'); ap.add_argument('folds')
    ap.add_argument('--stride', type=int, default=6); ap.add_argument('--detector-tool', default='/root/dmg/tools/detector.py')
    a = ap.parse_args(); D = load_detector(a.detector_tool); dev = D.DEV
    fr, fo = Path(a.frames), Path(a.folds)
    shots = json.loads((fr / 'shots.json').read_text()); fold_of = json.loads((fo / 'fold_of.json').read_text()); pl = json.loads((fo / 'platt.json').read_text())
    nets = []
    for path in sorted(fo.glob('fold-*.pt')):
        n = D.Net().to(dev); n.load_state_dict(torch.load(path, map_location=dev)); nets.append(n.eval())
    h = SIZE // 2

    def models(key):
        return [nets[fold_of[key]]] if key in fold_of else nets

    @torch.no_grad()
    def score(patches, ms):
        X = D.prep(patches); out = []
        for i in range(0, len(X), 512):
            b = X[i:i + 512].to(dev); out.append(sum(m(b) for m in ms).cpu().numpy() / len(ms))
        return 1 / (1 + np.exp(-(pl['a'] * np.concatenate(out) + pl['b'])))

    def site_patches(img, u, v):
        rows = []
        for dv in range(-JITTER, JITTER + 1, JITTER):
            for du in range(-JITTER, JITTER + 1, JITTER):
                y0, x0 = int(round(v)) + dv - h, int(round(u)) + du - h
                if y0 >= 0 and x0 >= 0 and y0 + SIZE <= img.shape[0] and x0 + SIZE <= img.shape[1]:
                    rows.append(np.asarray(img[y0:y0 + SIZE, x0:x0 + SIZE, :3], np.float32))
        return np.stack(rows) if rows else None

    rows = []
    for s in shots:
        d = np.load(fr / f"{s['shot']}__d.npy", mmap_mode='r'); ms = models(s['key'])
        pd = site_patches(d, s['u'], s['v'])
        rec = dict(shot=s['shot'], key=s['key'], kind=s['kind'], family=s['family'], t=s['t'], range_m=s['range_m'], u=s['u'], v=s['v'],
                   in_frame=pd is not None, fold=fold_of.get(s['key']), p_site=None if pd is None else float(score(pd, ms).max()))
        hp = fr / f"{s['shot']}__h.npy"
        if hp.exists() and pd is not None:
            rec['p_site_h'] = float(score(site_patches(np.load(hp, mmap_mode='r'), s['u'], s['v']), ms).max())
        ys = np.arange(h, d.shape[0] - h, a.stride); xs = np.arange(h, d.shape[1] - h, a.stride); heat = np.zeros((len(ys), len(xs)), np.float32)
        for iy, y in enumerate(ys):
            row = np.stack([np.asarray(d[y - h:y + h, x - h:x + h, :3], np.float32) for x in xs]); heat[iy] = score(row, ms)
        np.save(fr / f"{s['shot']}__heat.npy", heat.astype(np.float16))
        iy, ix = np.unravel_index(int(np.argmax(heat)), heat.shape); uv = (int(xs[ix]), int(ys[iy]))
        rec.update(peak_p=float(heat.max()), peak_uv=uv, peak_dist_px=float(np.hypot(uv[0] - s['u'], uv[1] - s['v'])), frac_over_half=float((heat > .5).mean()))
        rows.append(rec)
        print(f"{s['shot']:18s} {s['family'][:10]:10s} p_site {rec['p_site'] if rec['p_site'] is None else round(rec['p_site'], 3)} healthy {round(rec.get('p_site_h', -1), 3)} "
              f"peak {rec['peak_p']:.3f} at {rec['peak_dist_px']:.0f} px from the site, >0.5 on {100 * rec['frac_over_half']:.2f} %", flush=True)
    (fr / 'scores.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
