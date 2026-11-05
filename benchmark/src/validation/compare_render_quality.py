#!/usr/bin/env python3
"""Compare render settings against a reference for equal-cost-equal-quality decisions.

A render setting that is faster is only useful if the image it produces is still the
image we meant to ship. Sample count, bounce depth and the denoiser all change pixels,
so each is a scientific change and not merely a speed knob. This scores a candidate
render against a reference render of the *same seed and frame*, so like is compared with
like: frame N is the same camera pose in both.

Metrics, per render mode:
  PSNR      dB against the reference. Above ~40 dB differences are invisible in 8-bit;
            30-40 dB is small but real; below 30 dB is visible.
  SSIM      structural similarity, global, on luma. 1.0 is identical.
  max/mean absolute difference, in 0-255 code values.
  changed   fraction of pixels differing by more than 1 code value, which separates
            "dithering noise" from "actually a different image".
  subject-only variants of the above, using the segmentation mask, because the
  background is empty space and will flatter every comparison.

scikit-image is not installed in any environment on this box, so SSIM is implemented
here directly (Wang et al. 2004, gaussian-weighted, on luma).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

BACKGROUND_TOKENS = {'BACKGROUND', 'background', 'UNLABELLED', 'unlabelled'}


def luma(rgb):
    return rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114


def ssim(a, b, sigma=1.5, L=255.0):
    """Gaussian-weighted SSIM on a single channel, returned as the global mean."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mu_a = ndimage.gaussian_filter(a, sigma)
    mu_b = ndimage.gaussian_filter(b, sigma)
    saa = ndimage.gaussian_filter(a * a, sigma) - mu_a * mu_a
    sbb = ndimage.gaussian_filter(b * b, sigma) - mu_b * mu_b
    sab = ndimage.gaussian_filter(a * b, sigma) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2)
    return float(np.mean(num / den))


def psnr(a, b, L=255.0):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float('inf')
    return float(10 * np.log10(L * L / mse))


def subject_mask(dataset, frame):
    sidecar = json.loads((dataset / f'segmentation_classes_{frame}.json').read_text())
    names = {}
    for key, value in sidecar['classes'].items():
        nm = value['class'] if isinstance(value, dict) else value
        names[tuple(int(x) for x in key.strip('()').split(','))] = nm
    with Image.open(dataset / f'semantic_segmentation_{frame}.png') as im:
        mask = np.array(im.convert('RGBA'))
    flat = mask.reshape(-1, 4)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    keep = np.zeros(len(uniq), bool)
    for i, c in enumerate(uniq):
        keep[i] = names.get(tuple(int(x) for x in c), 'UNMAPPED') not in (
            BACKGROUND_TOKENS | {'UNMAPPED'})
    return keep[inv].reshape(mask.shape[:2])


def compare_frame(ref, cand, frame, mode):
    f = f'rgb_{mode}_{frame}.png'
    with Image.open(ref / f) as im:
        a = np.array(im.convert('RGB'))
    with Image.open(cand / f) as im:
        b = np.array(im.convert('RGB'))
    if a.shape != b.shape:
        return {'frame': frame, 'mode': mode, 'error': f'shape {a.shape} vs {b.shape}'}
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    row = {'frame': frame, 'mode': mode,
           'psnr_db': psnr(a, b),
           'ssim': ssim(luma(a), luma(b)),
           'mean_abs_diff': float(diff.mean()),
           'max_abs_diff': int(diff.max()),
           'changed_frac': float((diff.max(axis=2) > 1).mean())}
    try:
        fg = subject_mask(ref, frame)
        if fg.any():
            row['subject_psnr_db'] = psnr(a[fg], b[fg])
            row['subject_mean_abs_diff'] = float(diff[fg].mean())
            row['subject_changed_frac'] = float((diff.max(axis=2)[fg] > 1).mean())
    except Exception as exc:
        row['subject_error'] = f'{type(exc).__name__}: {exc}'
    return row


def find_dataset(root):
    hits = sorted(Path(root).rglob('rgb_rt_0000.png'))
    return hits[0].parent if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference', required=True, help='root of the reference arm')
    ap.add_argument('--candidate', required=True, help='root of the candidate arm')
    ap.add_argument('--label', default='candidate')
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()

    ref, cand = find_dataset(args.reference), find_dataset(args.candidate)
    if ref is None or cand is None:
        raise SystemExit(f'no dataset found (ref={ref}, cand={cand})')

    rows = []
    for i in range(args.frames):
        frame = f'{i:04d}'
        if not (ref / f'rgb_rt_{frame}.png').exists():
            continue
        if not (cand / f'rgb_rt_{frame}.png').exists():
            continue
        for mode in ('rt', 'pt'):
            if (ref / f'rgb_{mode}_{frame}.png').exists() and (cand / f'rgb_{mode}_{frame}.png').exists():
                rows.append(compare_frame(ref, cand, frame, mode))

    summary = {}
    for mode in ('rt', 'pt'):
        sel = [r for r in rows if r['mode'] == mode and 'psnr_db' in r]
        if not sel:
            continue
        finite = [r['psnr_db'] for r in sel if np.isfinite(r['psnr_db'])]
        summary[mode] = {
            'frames': len(sel),
            'identical': sum(1 for r in sel if r['max_abs_diff'] == 0),
            'psnr_db_mean': float(np.mean(finite)) if finite else float('inf'),
            'psnr_db_min': float(np.min(finite)) if finite else float('inf'),
            'ssim_mean': float(np.mean([r['ssim'] for r in sel])),
            'ssim_min': float(np.min([r['ssim'] for r in sel])),
            'subject_psnr_db_mean': float(np.mean(
                [r['subject_psnr_db'] for r in sel
                 if np.isfinite(r.get('subject_psnr_db', np.inf))] or [np.inf])),
            'mean_abs_diff': float(np.mean([r['mean_abs_diff'] for r in sel])),
            'max_abs_diff': int(max(r['max_abs_diff'] for r in sel)),
            'changed_frac_mean': float(np.mean([r['changed_frac'] for r in sel])),
        }

    out = {'label': args.label, 'reference': str(ref), 'candidate': str(cand),
           'summary': summary, 'frames': rows}
    if args.out:
        args.out.write_text(json.dumps(out, indent=2))
    for mode, s in summary.items():
        print(f"  {args.label:<20} {mode}: PSNR {s['psnr_db_mean']:6.2f} dB "
              f"(min {s['psnr_db_min']:6.2f})  SSIM {s['ssim_mean']:.4f} "
              f"(min {s['ssim_min']:.4f})  subj PSNR {s['subject_psnr_db_mean']:6.2f} dB  "
              f"changed {s['changed_frac_mean']:.1%}  identical {s['identical']}/{s['frames']}")


if __name__ == '__main__':
    main()
