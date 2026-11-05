"""Validate a nominal Group 1 run; this is not the full G2-03 schema/replay gate."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def validate(dataset, contract, frames, width=1024, height=1024, min_height=None):
    dataset = Path(dataset)
    labels = json.loads(Path(contract).read_text())
    if width < 1 or height < 1:
        raise ValueError('Expected image dimensions must be positive')
    if min_height is not None and height < min_height:
        raise ValueError(f'Configured height {height} is below required {min_height}')
    image_shape = (height, width)
    expected = {f'{i:04d}' for i in range(frames)}
    rows, failures = [], []
    patterns = ['rgb_rt_{}.png', 'rgb_pt_{}.png', 'bbox_{}.json',
                'semantic_segmentation_{}.png', 'segmentation_classes_{}.json',
                'depth_{}.npy', 'frame_{}.json', 'counterfactual_pair_{}.json']
    for pattern in patterns:
        prefix, suffix = pattern.split('{}')
        actual = {p.name[len(prefix):-len(suffix)] for p in dataset.glob(prefix + '*' + suffix)}
        if actual != expected:
            failures.append(f'{pattern}: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    for frame in sorted(expected):
        row = {'frame': frame}
        try:
            rgb = {}
            for mode in ('rt', 'pt'):
                with Image.open(dataset / f'rgb_{mode}_{frame}.png') as image:
                    rgb[mode] = np.array(image.convert('RGB'))
                if rgb[mode].shape != (*image_shape, 3):
                    raise ValueError(f'{mode} RGB resolution mismatch')
                row[f'{mode}_nonblack_fraction'] = float(np.any(rgb[mode] > 0, axis=2).mean())
                if row[f'{mode}_nonblack_fraction'] < .005:
                    raise ValueError(f'{mode} RGB below inherited 0.5% content floor')
            with Image.open(dataset / f'semantic_segmentation_{frame}.png') as image:
                mask = np.array(image)
            if mask.shape[:2] != image_shape or mask.ndim not in (2, 3):
                raise ValueError('Semantic mask dimensions unsupported')
            mapping = json.loads((dataset / f'segmentation_classes_{frame}.json').read_text())['classes']
            decoded = np.full(image_shape, -1, dtype=np.int32)
            unused = []
            for key, info in mapping.items():
                parts = [int(x.strip()) for x in key.strip('()[]').split(',')]
                if len(parts) != (mask.shape[2] if mask.ndim == 3 else 1):
                    raise ValueError('Sidecar key and mask channel count differ')
                selection = np.all(mask == parts, axis=2) if mask.ndim == 3 else mask == parts[0]
                if not selection.any():
                    unused.append(info['class'])
                    continue
                tokens = {x.strip() for x in str(info['class']).split(',') if x.strip()}
                if tokens and tokens <= {'BACKGROUND', 'background'}:
                    value = labels['background_id']
                elif len(tokens) == 1 and tokens <= set(labels['classes']):
                    value = labels['classes'][next(iter(tokens))]['id']
                else:
                    raise ValueError(f'Used unknown/conflicting label: {info["class"]}')
                if np.any((decoded[selection] >= 0) & (decoded[selection] != value)):
                    raise ValueError('Conflicting pixel assignments')
                decoded[selection] = value
            foreground = decoded != labels['background_id']
            if np.any(decoded < 0) or not foreground.any():
                raise ValueError('Unmapped pixels or all-background mask')
            row['class_pixels'] = {name: int((decoded == meta['id']).sum()) for name, meta in labels['classes'].items()}
            row['unused_sidecar_entries'] = unused
            depth = np.load(dataset / f'depth_{frame}.npy', allow_pickle=False)
            if depth.shape != decoded.shape:
                raise ValueError('Depth dimensions differ from mask')
            finite = np.isfinite(depth)
            row['finite_depth_fraction'] = float(finite.mean())
            row['foreground_with_finite_depth_fraction'] = float(finite[foreground].mean())
            if finite.mean() < .005 or np.isnan(depth).any() or np.isneginf(depth).any() or (depth[finite] <= 0).any():
                raise ValueError('Depth fails nominal content/positive-value checks')
            row['depth_range'] = [float(depth[finite].min()), float(depth[finite].max())]
            for pattern in ('frame_{}.json', 'counterfactual_pair_{}.json', 'bbox_{}.json'):
                record = json.loads((dataset / pattern.format(frame)).read_text())
                if pattern.startswith('bbox') and not record.get('data'):
                    raise ValueError('Empty bounding boxes')
            row['status'] = 'pass'
        except Exception as exc:
            row['status'] = 'fail'
            row['error'] = str(exc)
            failures.append(f'{frame}: {exc}')
        rows.append(row)
    return {'status': 'pass' if not failures else 'fail', 'scope': 'Nominal artifact and semantic checks; not schema/replay/visual acceptance',
            'expected_frames': frames, 'dataset': str(dataset), 'frames': rows, 'failures': failures}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--frames', type=int, default=30)
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--height', type=int, default=1024)
    p.add_argument('--min-height', type=int, default=None,
                   help='Optional publication floor; nominal review does not set one')
    args = p.parse_args()
    if args.frames < 1:
        p.error('--frames must be positive')
    report = validate(args.dataset, args.contract, args.frames,
                      width=args.width, height=args.height, min_height=args.min_height)
    output = args.dataset.parent / 'nominal_validation.json'
    output.write_text(json.dumps(report, indent=2))
    print(f'{report["status"]}: {output}')
    raise SystemExit(0 if report['status'] == 'pass' else 1)


if __name__ == '__main__':
    main()
