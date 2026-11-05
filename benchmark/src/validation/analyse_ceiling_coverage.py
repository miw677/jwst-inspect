#!/usr/bin/env python3
"""Per-component channel-ceiling coverage, contiguous-region sizes, and review overlays.

The pooled "N% of the subject is saturated" figure hides the thing that matters. Ceiling
pixels are not spread evenly over the spacecraft: they concentrate on a few components,
so a number that looks small against the whole subject can be a large fraction of one
component's visible area. A threshold argued from the pooled fraction is therefore an
argument about the wrong denominator.

This tool reports, per frame and per render mode:

  * for every semantic class present, the affected pixel count divided by **that class's
    own visible area** in that frame, alongside the pooled subject-relative figure;
  * the largest contiguous affected regions, with the class each sits on, because one
    solid blob and the same number of scattered pixels are not equivalent damage;
  * overlays for chosen frames, so the numbers can be looked at rather than trusted.

Everything measured here is an image-space proxy: an 8-bit tone-mapped PNG cannot say how
much radiance exceeded the container. See check_image_quality.py for the full caveat.

Denominators, all stated in the output:
  component_ratio = affected_px_in_class / visible_px_of_class   (per class, per frame)
  subject_ratio   = affected_px_in_class / visible_px_of_subject (pooled, for comparison)
"""
import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

BACKGROUND_TOKENS = {'BACKGROUND', 'background', 'UNLABELLED', 'unlabelled'}
MODES = ('rt', 'pt')


def class_map(dataset, frame):
    """RGBA tuple -> class name, and the mask as an index array."""
    sidecar = json.loads((dataset / f'segmentation_classes_{frame}.json').read_text())
    colours = {}
    for key, value in sidecar['classes'].items():
        name = value['class'] if isinstance(value, dict) else value
        colours[tuple(int(x) for x in key.strip('()').split(','))] = name
    with Image.open(dataset / f'semantic_segmentation_{frame}.png') as image:
        mask = np.array(image.convert('RGBA'))
    return colours, mask


def ceiling(rgb):
    """Any channel at the 8-bit ceiling."""
    return np.any(rgb >= 255, axis=2)


def measure(dataset, frame, mode):
    colours, mask = class_map(dataset, frame)
    with Image.open(dataset / f'rgb_{mode}_{frame}.png') as image:
        rgb = np.array(image.convert('RGB'))
    hit = ceiling(rgb)

    flat = mask.reshape(-1, 4)
    uniq, inverse = np.unique(flat, axis=0, return_inverse=True)
    names = [colours.get(tuple(int(x) for x in c), 'UNMAPPED') for c in uniq]
    idx = inverse.reshape(mask.shape[:2])

    fg = np.zeros(mask.shape[:2], bool)
    for i, name in enumerate(names):
        if name not in BACKGROUND_TOKENS and name != 'UNMAPPED':
            fg |= (idx == i)
    subject_px = int(fg.sum())

    per_class = {}
    for i, name in enumerate(names):
        if name in BACKGROUND_TOKENS or name == 'UNMAPPED':
            continue
        sel = (idx == i)
        visible = int(sel.sum())
        if not visible:
            continue
        affected = int((sel & hit).sum())
        per_class[name] = {
            'visible_px': visible,
            'affected_px': affected,
            'component_ratio': affected / visible,
            'subject_ratio': affected / subject_px if subject_px else 0.0,
        }

    # Contiguous affected regions, attributed to the class they mostly sit on.
    lab, n = ndimage.label(hit & fg)
    blobs = []
    if n:
        sizes = ndimage.sum(hit & fg, lab, range(1, n + 1))
        order = np.argsort(sizes)[::-1][:10]
        for b in order:
            sel = (lab == b + 1)
            vals, counts = np.unique(idx[sel], return_counts=True)
            blobs.append({'size_px': int(sizes[b]),
                          'class': names[int(vals[np.argmax(counts)])]})
    return {'frame': frame, 'mode': mode, 'subject_px': subject_px,
            'affected_px': int((hit & fg).sum()),
            'subject_ceiling_ratio': float((hit & fg).sum() / subject_px) if subject_px else 0.0,
            'largest_regions': blobs, 'per_class': per_class}


def overlay(dataset, frame, mode, out):
    """RGB with ceiling pixels marked, beside the mask, for visual review."""
    with Image.open(dataset / f'rgb_{mode}_{frame}.png') as image:
        rgb = np.array(image.convert('RGB'))
    _, mask = class_map(dataset, frame)
    hit = ceiling(rgb)
    marked = rgb.copy()
    marked[hit] = (255, 0, 255)          # magenta: nothing in this scene is magenta
    strip = np.concatenate([rgb, marked, mask[..., :3]], axis=1)
    Image.fromarray(strip).save(out)
    return out


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', type=Path)
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--overlay-dir', type=Path, default=None)
    args = ap.parse_args()

    rows = []
    for i in range(args.frames):
        frame = f'{i:04d}'
        if not (args.dataset / f'rgb_rt_{frame}.png').exists():
            continue
        for mode in MODES:
            rows.append(measure(args.dataset, frame, mode))

    agg = defaultdict(lambda: {'visible_px': 0, 'affected_px': 0, 'frames': 0,
                               'worst_component_ratio': 0.0, 'worst_frame': None})
    for r in rows:
        for name, d in r['per_class'].items():
            a = agg[name]
            a['visible_px'] += d['visible_px']
            a['affected_px'] += d['affected_px']
            a['frames'] += 1
            if d['component_ratio'] > a['worst_component_ratio']:
                a['worst_component_ratio'] = d['component_ratio']
                a['worst_frame'] = f"{r['frame']}/{r['mode']}"
    for name, a in agg.items():
        a['pooled_component_ratio'] = a['affected_px'] / a['visible_px'] if a['visible_px'] else 0.0

    biggest = sorted((b['size_px'], b['class'], r['frame'], r['mode'])
                     for r in rows for b in r['largest_regions'])[::-1][:15]

    provenance = {
        'analysis_code': str(Path(__file__).name),
        'analysis_code_sha256_16': file_hash(__file__),
        'dataset': str(args.dataset),
        'frames_scored': len({r['frame'] for r in rows}),
        'modes': list(MODES),
        'proxy_caveat': ('Image-space proxy on 8-bit tone-mapped PNGs; does not measure '
                         'radiance lost and is not invertible to scene radiance.'),
        'denominators': {
            'component_ratio': 'affected_px_in_class / visible_px_of_that_class_in_that_frame',
            'subject_ratio': 'affected_px_in_class / visible_px_of_whole_subject_in_that_frame'},
    }
    for name, cmd in (('git_commit', ['git', 'rev-parse', 'HEAD']),
                      ('git_dirty', ['git', 'status', '--porcelain'])):
        try:
            provenance[name] = subprocess.run(cmd, capture_output=True, text=True,
                                              cwd=Path(__file__).resolve().parent
                                              ).stdout.strip()[:400]
        except Exception as exc:
            provenance[name] = f'unavailable: {exc}'
    for cfg in ('run_config.json', 'provenance.json', 'manifest.json'):
        f = args.dataset / cfg
        if f.exists():
            provenance[f'{cfg}_sha256_16'] = file_hash(f)

    args.out.write_text(json.dumps(
        {'provenance': provenance, 'per_component': dict(agg),
         'largest_regions_overall': [
             {'size_px': s, 'class': c, 'frame': f, 'mode': m} for s, c, f, m in biggest],
         'frames': rows}, indent=2))

    if args.overlay_dir:
        args.overlay_dir.mkdir(parents=True, exist_ok=True)
        rt = sorted((r for r in rows if r['mode'] == 'rt'),
                    key=lambda r: r['subject_ceiling_ratio'])
        picks = {'good': rt[0], 'p25': rt[len(rt) // 4], 'borderline': min(
            rt, key=lambda r: abs(r['subject_ceiling_ratio'] - 0.02)), 'bad': rt[-1]}
        made = {}
        for label, r in picks.items():
            name = f"{label}_{r['frame']}_{r['mode']}_{r['subject_ceiling_ratio']:.4f}.png"
            overlay(args.dataset, r['frame'], r['mode'], args.overlay_dir / name)
            made[label] = name
        (args.overlay_dir / 'index.json').write_text(json.dumps(made, indent=2))
        print('overlays:', json.dumps(made, indent=2))

    print(f"scored {provenance['frames_scored']} frames x {len(MODES)} modes")
    print(f"{'component':<30} {'pooled':>9} {'worst':>9}  worst frame")
    for name, a in sorted(agg.items(), key=lambda kv: -kv[1]['pooled_component_ratio']):
        print(f"{name:<30} {a['pooled_component_ratio']:>8.3%} "
              f"{a['worst_component_ratio']:>8.2%}  {a['worst_frame']}")


if __name__ == '__main__':
    main()
