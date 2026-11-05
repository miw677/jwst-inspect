"""Mask-aware image-quality acceptance for rendered frames.

The inherited nominal check measures non-black pixels across the whole frame against a
flat 0.5% floor. The subject occupies only a few percent of a frame, so that number is
dominated by empty space and cannot distinguish "the render failed" from "the subject is
under-exposed". Frame 0025 of the September 15 Group 1 run passed the inherited floor at
0.52% non-black while 92% of its subject rendered to pure black.

This module measures exposure where the subject actually is, using the segmentation mask
to define it, and fails in both directions: too dark to carry signal, and clipped to
white. Thresholds are arguments rather than constants so they can be derived from known
good and bad frames with --report-only before they are used to gate anything.

All saturation figures here are **image-space proxies**, not measurements of radiance
lost. The renderer writes 8-bit LdrColor PNGs after tone mapping, so by the time this
module sees a pixel the mapping from scene radiance to code value has already been applied
and is not invertible. A pixel at 255 tells us the encoded value reached the top of the
container; it does not tell us by how much the incident radiance exceeded it, nor whether
a different exposure or tone curve would have retained it. Quantities named "ceiling" or
"near-white" should be read as "how much of the subject is pinned at the top of the 8-bit
range", which is a statement about the delivered image, not about the physics.

Three separate fractions are recorded because they answer different questions and can
disagree by a factor of two on the same frame:

  near_white       luma >= 254. Perceptual: how much of the subject reads as white.
                   Rec. 601 weights the channels, so a pixel with one channel railed but
                   the others low (255, 0, 0 -> luma 76) is NOT counted.
  channel_ceiling  any channel == 255. The closest available proxy for information
                   destroyed by the container: at least one channel can no longer
                   represent a larger value.
  near_ceiling     any channel >= 254. channel_ceiling plus the pixels one quantisation
                   step below it, which catches values pushed to the top by dithering or
                   tone mapping rather than landing there exactly.

Denominator for all three is the number of foreground (subject) pixels, as defined by the
segmentation mask with background and unmapped colours excluded. It is recorded per frame
as `subject_pixels`, with the frame total as `frame_pixels`, so no ratio in this report
has to be taken on trust. Background pixels are never in the denominator.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

# Provisional. Derived from the stub-scene 10k and the 30-frame Group 1 sample, not yet
# ratified against a Crystal-labelled good/bad set. --report-only measures without
# applying them, which is how the ratified values should be chosen.
MIN_SUBJECT_NONBLACK = 0.80   # fraction of subject pixels with any non-zero channel
MIN_SUBJECT_MEDIAN_LUMA = 16  # 0-255; below this the subject is present but unreadable
MAX_SUBJECT_CLIPPED = 0.02    # fraction of subject at luma >= 254; the whitewash side
MAX_BACKGROUND_NONBLACK = 0.02  # space should be black; flare or fog shows up here
MIN_SUBJECT_COVERAGE = 0.005  # the subject must be in frame at all

# Bumped whenever the set of recorded measurements or the meaning of one changes, so a
# stored report can never be compared against one computed under different definitions.
#   1  nonblack, median_luma, p99_luma, clipped (luma >= 254), background_nonblack
#   2  adds near_white (an explicit name for the v1 `clipped` measure, which is retained
#      unchanged), channel_ceiling, near_ceiling, and the explicit pixel denominators
METRIC_VERSION = 2

# Provisional and NOT gating. The luma-based `max_subject_clipped` remains the only
# saturation limit applied, so this change adds diagnostics without moving the pass/fail
# line. Leave these at None until a limit has been chosen from component detail, damage
# observability and repeated-render variation.
MAX_SUBJECT_CHANNEL_CEILING = None
MAX_SUBJECT_NEAR_CEILING = None

BACKGROUND_TOKENS = {'BACKGROUND', 'background', 'UNLABELLED', 'unlabelled'}
MODES = ('rt', 'pt')


def luma(rgb):
    """Rec. 601 luma as float, matching how the eye weights the channels."""
    return rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114


def foreground_mask(mask, sidecar):
    """Subject pixels, from the sidecar's colour -> class map.

    Anything a sidecar entry names as background is excluded; so is any colour the
    sidecar does not mention, since an unmapped colour is not evidence of subject.
    """
    channels = mask.shape[2] if mask.ndim == 3 else 1
    fg = np.zeros(mask.shape[:2], dtype=bool)
    for key, info in sidecar['classes'].items():
        parts = [int(x.strip()) for x in key.strip('()[]').split(',')]
        if len(parts) != channels:
            raise ValueError('Sidecar key and mask channel count differ')
        tokens = {x.strip() for x in str(info['class']).split(',') if x.strip()}
        if tokens and tokens <= BACKGROUND_TOKENS:
            continue
        selection = np.all(mask == parts, axis=2) if mask.ndim == 3 else mask == parts[0]
        fg |= selection
    return fg


def measure_frame(dataset, frame):
    """Per-frame exposure measurements. Raises on unreadable or malformed inputs."""
    dataset = Path(dataset)
    with Image.open(dataset / f'semantic_segmentation_{frame}.png') as image:
        mask = np.array(image)
    sidecar = json.loads((dataset / f'segmentation_classes_{frame}.json').read_text())
    fg = foreground_mask(mask, sidecar)
    pixels = fg.size
    row = {'frame': frame, 'subject_coverage': float(fg.mean()),
           # Explicit denominators: every fraction below divides by subject_pixels.
           'subject_pixels': int(fg.sum()), 'frame_pixels': int(fg.size),
           'metric_version': METRIC_VERSION}
    if not fg.any():
        row['error'] = 'segmentation mask contains no subject pixels'
        return row
    for mode in MODES:
        with Image.open(dataset / f'rgb_{mode}_{frame}.png') as image:
            rgb = np.array(image.convert('RGB')).astype(np.float32)
        if rgb.shape[:2] != fg.shape:
            raise ValueError(f'{mode} RGB and mask dimensions differ')
        nonblack = np.any(rgb > 0, axis=2)
        subject = luma(rgb)[fg]
        row[f'{mode}_subject_nonblack'] = float(nonblack[fg].mean())
        row[f'{mode}_subject_median_luma'] = float(np.median(subject))
        row[f'{mode}_subject_p99_luma'] = float(np.percentile(subject, 99))
        # v1 measurement, retained unchanged and still the only one that gates.
        row[f'{mode}_subject_clipped'] = float((subject >= 254).mean())
        # v2 diagnostics. Denominator is fg.sum() for all three; see the module docstring
        # on why these are image-space proxies rather than radiance measurements.
        row[f'{mode}_subject_near_white'] = float((subject >= 254).mean())
        row[f'{mode}_subject_channel_ceiling'] = float(np.any(rgb >= 255, axis=2)[fg].mean())
        row[f'{mode}_subject_near_ceiling'] = float(np.any(rgb >= 254, axis=2)[fg].mean())
        row[f'{mode}_background_nonblack'] = float(nonblack[~fg].mean()) if (~fg).any() else 0.
        # Kept so a run can be compared against the floor it is replacing.
        row[f'{mode}_frame_nonblack'] = float(nonblack.sum() / pixels)
    return row


def judge(row, limits):
    """Reasons this frame is unacceptable. Empty list means it passes."""
    reasons = []
    if 'error' in row:
        return [row['error']]
    if row['subject_coverage'] < limits['min_subject_coverage']:
        reasons.append(f'subject covers {row["subject_coverage"]:.4%} of the frame, '
                       f'below {limits["min_subject_coverage"]:.4%}')
    for mode in MODES:
        nonblack = row[f'{mode}_subject_nonblack']
        median = row[f'{mode}_subject_median_luma']
        clipped = row[f'{mode}_subject_clipped']
        background = row[f'{mode}_background_nonblack']
        if nonblack < limits['min_subject_nonblack']:
            reasons.append(f'{mode}: {1 - nonblack:.1%} of the subject is pure black '
                           f'(floor {1 - limits["min_subject_nonblack"]:.1%})')
        if median < limits['min_subject_median_luma']:
            reasons.append(f'{mode}: subject median luma {median:.1f} below '
                           f'{limits["min_subject_median_luma"]}')
        if clipped > limits['max_subject_clipped']:
            reasons.append(f'{mode}: {clipped:.1%} of the subject is clipped white '
                           f'(limit {limits["max_subject_clipped"]:.1%})')
        # Diagnostics only unless a limit has been set explicitly. None means "measure
        # and report", which is how these should stay until a value is ratified.
        for key, lim_key, label in (
                ('channel_ceiling', 'max_subject_channel_ceiling',
                 'has at least one channel at the 255 ceiling'),
                ('near_ceiling', 'max_subject_near_ceiling',
                 'has at least one channel at or above 254')):
            limit = limits.get(lim_key)
            if limit is None:
                continue
            value = row[f'{mode}_subject_{key}']
            if value > limit:
                reasons.append(f'{mode}: {value:.1%} of the subject {label} '
                               f'(limit {limit:.1%})')
        if background > limits['max_background_nonblack']:
            reasons.append(f'{mode}: {background:.1%} of the background is non-black '
                           f'(limit {limits["max_background_nonblack"]:.1%})')
    return reasons


def check(dataset, frames, limits, report_only=False):
    dataset = Path(dataset)
    rows, failures = [], []
    for index in range(frames):
        frame = f'{index:04d}'
        try:
            row = measure_frame(dataset, frame)
            reasons = judge(row, limits)
        except Exception as exc:                      # unreadable frame is a failure
            row, reasons = {'frame': frame}, [f'{type(exc).__name__}: {exc}']
        row['status'] = 'pass' if not reasons else 'fail'
        if reasons:
            row['reasons'] = reasons
            failures.append(f'{frame}: {"; ".join(reasons)}')
        rows.append(row)
    status = 'pass' if not failures else 'fail'
    return {'status': 'report_only' if report_only else status,
            'metric_version': METRIC_VERSION,
            'metric_notes': {
                'proxy': ('Saturation figures are image-space proxies measured on 8-bit '
                          'tone-mapped PNGs. They do not measure radiance lost and are '
                          'not invertible to scene radiance.'),
                'denominator': ('All subject_* fractions divide by subject_pixels, the '
                                'foreground pixel count from the segmentation mask with '
                                'background and unmapped colours excluded.'),
                'near_white': 'fraction of subject pixels with Rec.601 luma >= 254',
                'channel_ceiling': 'fraction of subject pixels with any RGB channel == 255',
                'near_ceiling': 'fraction of subject pixels with any RGB channel >= 254',
                'gating': ('Only max_subject_clipped (luma >= 254) gates. '
                           'channel_ceiling and near_ceiling are provisional diagnostics '
                           'and gate only if their limits are set explicitly.')},
            'scope': 'Mask-aware exposure acceptance; not schema, replay or semantic acceptance',
            'limits': limits, 'report_only': report_only, 'expected_frames': frames,
            'dataset': str(dataset), 'frames': rows, 'failures': failures}


def summarise(report):
    rows = [r for r in report['frames'] if 'rt_subject_nonblack' in r]
    if not rows:
        return 'no frame could be measured'
    lines = []
    for field in ('subject_coverage', 'rt_subject_nonblack', 'rt_subject_median_luma',
                  'rt_subject_clipped'):
        values = sorted(r[field] for r in rows)
        lines.append(f'  {field:26} min={values[0]:.4f} median={values[len(values)//2]:.4f} '
                     f'max={values[-1]:.4f}')
    failed = sum(1 for r in report['frames'] if r['status'] == 'fail')
    lines.append(f'  {failed} of {len(report["frames"])} frames unacceptable')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', type=Path)
    p.add_argument('--frames', type=int, default=30)
    p.add_argument('--output', type=Path, default=None,
                   help='default: image_quality.json beside the dataset')
    p.add_argument('--report-only', action='store_true',
                   help='measure and always exit 0, for deriving thresholds')
    p.add_argument('--min-subject-nonblack', type=float, default=MIN_SUBJECT_NONBLACK)
    p.add_argument('--min-subject-median-luma', type=float, default=MIN_SUBJECT_MEDIAN_LUMA)
    p.add_argument('--max-subject-clipped', type=float, default=MAX_SUBJECT_CLIPPED)
    p.add_argument('--max-background-nonblack', type=float, default=MAX_BACKGROUND_NONBLACK)
    p.add_argument('--min-subject-coverage', type=float, default=MIN_SUBJECT_COVERAGE)
    # Default None: measured and reported, never gating, until a value is ratified.
    p.add_argument('--max-subject-channel-ceiling', type=float,
                   default=MAX_SUBJECT_CHANNEL_CEILING)
    p.add_argument('--max-subject-near-ceiling', type=float,
                   default=MAX_SUBJECT_NEAR_CEILING)
    args = p.parse_args()
    if args.frames < 1:
        p.error('--frames must be positive')
    limits = {'min_subject_nonblack': args.min_subject_nonblack,
              'min_subject_median_luma': args.min_subject_median_luma,
              'max_subject_clipped': args.max_subject_clipped,
              'max_subject_channel_ceiling': args.max_subject_channel_ceiling,
              'max_subject_near_ceiling': args.max_subject_near_ceiling,
              'max_background_nonblack': args.max_background_nonblack,
              'min_subject_coverage': args.min_subject_coverage}
    report = check(args.dataset, args.frames, limits, report_only=args.report_only)
    output = args.output or args.dataset.parent / 'image_quality.json'
    output.write_text(json.dumps(report, indent=2))
    print(f'{report["status"]}: {output}')
    print(summarise(report))
    for line in report['failures'][:10]:
        print(f'  FAIL {line}')
    raise SystemExit(0 if args.report_only or report['status'] == 'pass' else 1)


if __name__ == '__main__':
    main()
