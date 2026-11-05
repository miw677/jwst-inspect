#!/usr/bin/env python3
"""Validate a generated dataset against the production output specification.

A frame count alone says nothing about whether a dataset is usable. This checks the
things that would silently poison training: a frame missing one of its outputs, a
segmentation mask whose dimensions do not match the image it labels, a frame rendered at
the wrong resolution, or a gap or duplicate in the frame sequence left by a retry.

Intended for the 1000-frame pilots, but it takes any dataset directory.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

# Every frame must have all of these. Preview artefacts are deliberately absent: they are
# not required outputs and a production run may skip them.
REQUIRED = [
    'rgb_rt_{id}.png',
    'rgb_pt_{id}.png',
    'semantic_segmentation_{id}.png',
    'segmentation_classes_{id}.json',
    'depth_{id}.npy',
    'depth_statistics_{id}.json',
    'bbox_{id}.json',
    'frame_{id}.json',
    'counterfactual_pair_{id}.json',
]
IMAGE_OUTPUTS = ['rgb_rt_{id}.png', 'rgb_pt_{id}.png', 'semantic_segmentation_{id}.png']
FRAME_RE = re.compile(r'^rgb_rt_(\d{4})\.png$')
BACKGROUND_TOKENS = {'BACKGROUND', 'UNLABELLED', 'background', 'unlabelled'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--expect-frames', type=int, default=None)
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--sample-dims', type=int, default=50,
                    help='how many frames to open and dimension-check (0 = all)')
    ap.add_argument('--contract', type=Path, default=None,
                    help='semantic adapter yaml; every class it defines must appear')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()

    ds = args.dataset
    ids = sorted(int(m.group(1)) for m in
                 (FRAME_RE.match(p.name) for p in ds.iterdir()) if m)
    report = {'dataset': str(ds), 'frames_found': len(ids), 'failures': []}
    back = report['failures']

    def fail(kind, detail):
        back.append({'check': kind, 'detail': detail})

    # 1. sequence integrity
    if ids:
        expected = list(range(min(ids), min(ids) + len(ids)))
        if ids != expected:
            missing = sorted(set(range(min(ids), max(ids) + 1)) - set(ids))
            fail('frame_sequence', f'gaps at {missing[:20]} (showing <=20 of {len(missing)})')
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    if dupes:
        fail('duplicate_frames', str(dupes[:20]))
    if args.expect_frames is not None and len(ids) != args.expect_frames:
        fail('frame_count', f'expected {args.expect_frames}, found {len(ids)}')

    # 2. required outputs, present and non-empty
    missing_outputs = Counter()
    for i in ids:
        tag = f'{i:04d}'
        for pat in REQUIRED:
            p = ds / pat.format(id=tag)
            if not p.exists() or p.stat().st_size == 0:
                missing_outputs[pat] += 1
    for pat, n in missing_outputs.items():
        fail('missing_output', f'{pat}: {n} frame(s) missing or empty')

    # 3. dimensions, and mask/image alignment
    check_ids = ids if args.sample_dims == 0 else ids[:: max(1, len(ids) // args.sample_dims or 1)]
    dims = Counter()
    for i in check_ids:
        tag = f'{i:04d}'
        sizes = {}
        for pat in IMAGE_OUTPUTS:
            p = ds / pat.format(id=tag)
            if p.exists():
                with Image.open(p) as im:
                    sizes[pat] = im.size
        for pat, sz in sizes.items():
            dims[(pat, sz)] += 1
            if sz != (args.width, args.height):
                fail('resolution', f'frame {tag} {pat} is {sz}, expected {(args.width, args.height)}')
        if len(set(sizes.values())) > 1:
            fail('label_alignment', f'frame {tag} output sizes disagree: {sizes}')
        dp = ds / f'depth_{tag}.npy'
        if dp.exists():
            shape = np.load(dp, mmap_mode='r').shape
            if tuple(shape[:2]) != (args.height, args.width):
                fail('depth_shape', f'frame {tag} depth is {shape}, expected {(args.height, args.width)}')

    report['dimension_census'] = {f'{k[0]} {k[1]}': v for k, v in dims.items()}
    report['frames_dimension_checked'] = len(check_ids)

    # 4. class coverage across the whole run
    classes = Counter()
    for i in ids:
        p = ds / f'segmentation_classes_{i:04d}.json'
        if not p.exists():
            continue
        try:
            blob = json.loads(p.read_text())
        except Exception as exc:
            fail('unreadable_json', f'{p.name}: {exc}')
            continue
        for name in iter_class_names(blob):
            classes[name] += 1
    report['classes_seen'] = dict(sorted(classes.items(), key=lambda kv: -kv[1]))
    report['class_count'] = len(classes)

    # Background tokens are labels, not object classes, and are not part of the contract.
    seen_objects = {c for c in classes if c not in BACKGROUND_TOKENS}
    report['object_class_count'] = len(seen_objects)
    if args.contract:
        defined = set(re.findall(r'class:\s*([a-z_]+)', args.contract.read_text()))
        report['contract_classes'] = len(defined)
        absent = sorted(defined - seen_objects)
        if absent:
            fail('class_coverage', f'contract classes never rendered: {absent}')
        report['classes_absent'] = absent
        report['classes_unexpected'] = sorted(seen_objects - defined)
        # A class present in only a handful of frames trains badly even though it is
        # "covered", so surface the thin tail rather than only the empty set.
        thin = {c: classes[c] for c in sorted(seen_objects & defined)
                if classes[c] < 0.25 * len(ids)}
        report['classes_under_quarter_coverage'] = thin

    # 5. stray files that match no frame pattern
    known = set()
    for i in ids:
        known.update(pat.format(id=f'{i:04d}') for pat in REQUIRED)
    stray = [p.name for p in ds.iterdir() if p.is_file() and p.name not in known]
    report['stray_files'] = stray[:20]
    report['stray_file_count'] = len(stray)

    report['passed'] = not back
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text)
    print(f"frames={report['frames_found']} classes={report['class_count']} "
          f"dim_checked={report['frames_dimension_checked']} "
          f"stray={report['stray_file_count']} failures={len(back)}")
    for f in back[:20]:
        print(f"  FAIL {f['check']}: {f['detail']}")
    print('PASS' if report['passed'] else 'FAIL')
    return 0 if report['passed'] else 1


def iter_class_names(blob):
    """Class names from a segmentation_classes sidecar, whatever shape it takes."""
    if isinstance(blob, dict):
        for k, v in blob.items():
            if isinstance(v, str):
                yield v
            elif isinstance(v, dict):
                for key in ('class', 'class_name', 'name', 'semanticLabel'):
                    if isinstance(v.get(key), str):
                        yield v[key]
                        break
                else:
                    yield from iter_class_names(v)
            else:
                yield from iter_class_names(v)
    elif isinstance(blob, list):
        for v in blob:
            yield from iter_class_names(v)


if __name__ == '__main__':
    raise SystemExit(main())
