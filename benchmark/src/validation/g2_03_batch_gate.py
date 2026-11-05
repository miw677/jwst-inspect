"""Audit every retained B1 sample without regenerating or modifying its dataset."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import yaml

from g2_03_fixture_gate import atomic_json
from validate_schema_v2 import validate as validate_schema
from image_quality_limits import POLICY_VERSION, quality_limits
from g2_03_identity import identity, cache_key, require_identity


def knob(name, default):
    return os.environ.get('G2_03_' + name, str(default))


def load_frame(dataset, tag, seal=None):
    """Decode file formats on the host and leave pixel arithmetic for CUDA."""
    checkpoint = json.loads((dataset / f'checkpoint_{tag}.json').read_text())
    if checkpoint['frame_id'] != int(tag):
        raise ValueError('Checkpoint frame identity differs from filename')
    required = [f'{kind}_{tag}{suffix}' for kind, suffix in (('rgb_rt', '.png'), ('rgb_pt', '.png'), ('semantic_segmentation', '.png'), ('segmentation_classes', '.json'), ('depth', '.npy'), ('depth_statistics', '.json'), ('bbox', '.json'), ('frame', '.json'), ('counterfactual_pair', '.json'))]
    if seal is not None:
        required = sorted(set(required) | set(seal['by_frame'][tag]))
    for name in required:
        path = dataset / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing or empty output: {name}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in checkpoint['artifacts'] and digest != checkpoint['artifacts'][name]:
            raise ValueError(f'Checkpoint hash mismatch: {name}')
        if seal is not None:
            entry = seal['files']['run/dataset/' + name]
            if digest != entry['sha256'] or path.stat().st_size != entry['bytes']:
                raise ValueError(f'Sealed manifest mismatch: {name}')
    result = {'id': tag}
    for kind in ('rgb_rt', 'rgb_pt', 'semantic_segmentation'):
        with Image.open(dataset / f'{kind}_{tag}.png') as image:
            result[kind] = np.asarray(image).copy()
    result['depth'] = np.load(dataset / f'depth_{tag}.npy', allow_pickle=False)
    for kind in ('segmentation_classes', 'bbox', 'frame', 'counterfactual_pair'):
        result[kind] = json.loads((dataset / f'{kind}_{tag}.json').read_text())
    return result


def audit_frame(frame, width, height):
    """Check array integrity and image-space quality on the allocated device."""
    import cupy as cp
    failures = []
    row = {'frame': frame['id']}
    shape = (height, width)
    mask = cp.asarray(frame['semantic_segmentation'])
    if mask.shape[:2] != shape or mask.ndim != 3 or mask.shape[2] != 4:
        raise ValueError('Expected full-resolution RGBA semantic mask')
    packed = mask.view(cp.uint32).reshape(shape)
    mapping = frame['segmentation_classes']['classes']
    values, flags = [], []
    for key, info in mapping.items():
        rgba = [int(x.strip()) for x in key.strip('()[]').split(',')]
        if len(rgba) != 4 or any(x < 0 or x > 255 for x in rgba):
            raise ValueError('Invalid semantic color')
        values.append(sum(value << (8 * channel) for channel, value in enumerate(rgba)))
        flags.append(not set(info['class'].split(',')) <= {'BACKGROUND', 'UNLABELLED', 'background', 'unlabelled'})
    keys = cp.asarray(values, dtype=cp.uint32)
    order = cp.argsort(keys)
    keys, foreground_flags = keys[order], cp.asarray(flags)[order]
    location = cp.searchsorted(keys, packed)
    bounded = cp.minimum(location, len(values) - 1)
    if bool(((location >= len(values)) | (keys[bounded] != packed)).any().item()):
        raise ValueError('Semantic pixels missing from sidecar')
    fg = foreground_flags[bounded]
    count = int(fg.sum().item())
    if not count:
        raise ValueError('No labeled foreground')
    row['foreground_pixels'] = count
    row['foreground_fraction'] = count / fg.size
    depth = cp.asarray(frame['depth'])
    if depth.shape != shape:
        raise ValueError('Depth resolution mismatch')
    finite = cp.isfinite(depth)
    invalid = ~finite | (depth <= 0)
    row['invalid_foreground_depth'] = int((invalid & fg).sum().item())
    row['background_infinite_depth'] = int((~fg & cp.isposinf(depth)).sum().item())
    row['background_zero_depth'] = int((~fg & (depth == 0)).sum().item())
    row['background_finite_depth'] = int((~fg & finite & (depth > 0)).sum().item())
    if row['invalid_foreground_depth'] or bool(cp.isnan(depth).any().item()) or bool(cp.isneginf(depth).any().item()):
        failures.append('invalid_depth_returns')
    limits = quality_limits()
    nominal_floor = limits['min_subject_coverage']
    nonblack_floor = limits['min_subject_nonblack']
    median_floor = limits['min_subject_median_luma']
    white_ceiling = limits['max_subject_clipped']
    background_ceiling = float(knob('BACKGROUND_NONBLACK', 0.02))
    for mode in ('rt', 'pt'):
        rgb = cp.asarray(frame['rgb_' + mode])[..., :3]
        if rgb.shape != (*shape, 3):
            raise ValueError(f'{mode}: RGB resolution mismatch')
        nonblack = cp.any(rgb > 0, axis=2)
        row[mode + '_nonblack_fraction'] = float(nonblack.mean().item())
        row[mode + '_subject_nonblack'] = float(nonblack[fg].mean().item())
        row[mode + '_background_nonblack'] = float(nonblack[~fg].mean().item()) if bool((~fg).any().item()) else 0.0
        if row[mode + '_nonblack_fraction'] < nominal_floor:
            failures.append(mode + '_nominal_content')
        if row[mode + '_subject_nonblack'] < nonblack_floor:
            failures.append(mode + '_subject_nonblack')
        if row[mode + '_background_nonblack'] > background_ceiling:
            failures.append(mode + '_background_nonblack')
        if frame.get('radiometric_audit', False):
            luma = rgb.astype(cp.float64) @ cp.asarray([0.299, 0.587, 0.114])
            row[mode + '_subject_median_luma'] = float(cp.median(luma[fg]).item())
            row[mode + '_subject_near_white'] = float((luma[fg] >= float(knob('NEAR_WHITE_CODE', 254))).mean().item())
            if row[mode + '_subject_median_luma'] < median_floor:
                failures.append(mode + '_subject_brightness')
            if row[mode + '_subject_near_white'] > white_ceiling:
                failures.append(mode + '_subject_clipping')
    if row['foreground_fraction'] < nominal_floor:
        failures.append('subject_coverage')
    boxes = frame['bbox']['data']
    if not boxes:
        failures.append('empty_boxes')
    for box in boxes:
        _, left, top, right, bottom, *_ = box
        if not (0 <= left <= right < width and 0 <= top <= bottom < height):
            failures.append('box_outside_image')
            break
    row['failures'] = sorted(set(failures))
    row['status'] = 'fail' if failures else 'pass'
    return row


def run(pilot, output):
    """Freeze a distance-stratified audit and validate all required sample records."""
    import cupy as cp
    from tqdm import tqdm
    if not os.environ.get('SLURM_JOB_ID') or cp.cuda.runtime.getDeviceCount() != int(knob('EXPECTED_GPUS', 1)):
        raise RuntimeError('Expected scheduled CUDA device is unavailable')
    pilot, output = Path(pilot), Path(output)
    evaluation = identity(pilot)
    completed = output / 'batch_report.json'
    if completed.exists():
        cached = json.loads(completed.read_text())
        require_identity(cached, evaluation)
        print(f'cache hit path={completed} age_s={time.time()-completed.stat().st_mtime:.3f} wall_s_saved={cached["elapsed_s"]:.3f}', flush=True)
        return cached
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((pilot / 'bundle/b1_pilot.yaml').read_text())
    dataset = pilot / 'run/dataset'
    seal = json.loads((pilot / 'manifest.json').read_text())
    seal['by_frame'] = {}
    for name in seal['files']:
        path = Path(name)
        if path.parent == Path('run/dataset'):
            tag = path.stem.rsplit('_', 1)[-1]
            seal['by_frame'].setdefault(tag, []).append(path.name)
    started = time.monotonic()
    frames = sorted(dataset.glob('frame_*.json'))
    expected = int(knob('EXPECTED_FRAMES', 1000))
    if len(frames) != expected:
        raise ValueError(f'Frame count detected={len(frames)} expected={expected}')
    distances = []
    for path in frames:
        record = json.loads(path.read_text())
        camera = next(iter(record['cameras'].values()))
        distances.append((camera['distance'], path.stem.removeprefix('frame_')))
    distances.sort()
    strata = int(knob('AUDIT_STRATA', 4))
    per_stratum = int(knob('AUDIT_PER_STRATUM', 4))
    audit = []
    for index in range(strata):
        segment = distances[len(distances) * index // strata:len(distances) * (index + 1) // strata]
        selected = sorted(segment, key=lambda item: hashlib.sha256((knob('SEED', 50) + ':' + item[1]).encode()).hexdigest())[:per_stratum]
        audit.extend({'stratum': index, 'distance_m': distance, 'frame': tag} for distance, tag in selected)
    atomic_json(output / 'radiometric_audit.json', {'rule': 'Equal-count distance strata, seeded SHA256 rank within stratum; frozen before pixel inspection', 'selection': audit, 'strata': strata, 'per_stratum': per_stratum})
    selected = {item['frame'] for item in audit}
    tags = [path.stem.removeprefix('frame_') for path in frames]
    if tags != [f'{i:04d}' for i in range(expected)]:
        raise ValueError('Frame IDs do not match the full declared sequence')
    width, height = int(knob('WIDTH', 1920)), int(knob('HEIGHT', 1080))
    workers = int(knob('PREP_WORKERS', 1))
    queue_depth = int(knob('QUEUE_DEPTH', 2))
    rows = []
    print(f'batch start pilot={pilot} frames={len(tags)} prep_workers={workers} queue_depth={queue_depth} output={output}', flush=True)
    # A bounded queue overlaps PNG decoding with device reductions without duplicate frame ownership.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {}
        iterator = iter(tags)
        for _ in range(min(queue_depth, len(tags))):
            tag = next(iterator)
            pending[tag] = executor.submit(load_frame, dataset, tag, seal)
        for tag in tqdm(tags):
            try:
                frame = pending.pop(tag).result()
                frame['radiometric_audit'] = tag in selected
                row = audit_frame(frame, width, height)
            except (OSError, ValueError, KeyError) as exc:
                row = {'frame': tag, 'status': 'fail', 'failures': [f'{type(exc).__name__}: {exc}']}
            rows.append(row)
            successor = next(iterator, None)
            if successor is not None:
                pending[successor] = executor.submit(load_frame, dataset, successor, seal)
            if len(rows) % int(knob('HEARTBEAT_FRAMES', 25)) == 0:
                atomic_json(output / 'heartbeat.json', {'frames': len(rows), 'elapsed_s': time.monotonic()-started, 'last_frame': tag})
                print(f'batch progress frames={len(rows)}/{len(tags)} elapsed_s={time.monotonic()-started:.3f}', flush=True)
    print(f'batch schema validation pilot={pilot}', flush=True)
    original = json.loads((pilot / 'run/run_manifest.json').read_text())['dataset_directory']
    schema_report = validate_schema(dataset, config, artifact_paths={'semantic_contract': pilot / 'bundle/semantic_labels_v1.json', 'material_library': pilot / 'bundle/material_library_v1.json'}, original_dataset=original)
    atomic_json(output / 'schema_report.json', schema_report)
    report = {'status': 'fail' if any(row['status'] != 'pass' for row in rows) or schema_report['status'] != 'pass' else 'pass', 'pilot': str(pilot), 'frames': rows, 'expected_frames': expected, 'radiometric_audit': audit, 'schema_status': schema_report['status'], 'elapsed_s': time.monotonic()-started, 'job_id': os.environ['SLURM_JOB_ID'], 'prep_workers': workers, 'queue_depth': queue_depth, 'scope': 'Full retained nominal B1 profile with explicit quality failures; expanded missing sensor channels remain unavailable'}
    report['identity'] = evaluation
    report['cache_key'] = cache_key(evaluation)
    report['quality_policy_version'] = POLICY_VERSION
    report['quality_limits'] = quality_limits()
    report['quality_scope'] = 'Retained V1 criteria; any applicable test failure rejects the capture; inspector-lighting correction is deferred to V2. Brightness and clipping cover only the frozen audit.'
    columns = sorted(set().union(*(row.keys() for row in rows)))
    with (output / 'metrics.csv.tmp').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({**row, 'failures': json.dumps(row['failures'])} for row in rows)
    (output / 'metrics.csv.tmp').replace(output / 'metrics.csv')
    atomic_json(output / 'batch_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pilot', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.pilot, args.out)
    print(f'batch complete status={report["status"]} elapsed_s={report["elapsed_s"]:.3f} report={args.out / "batch_report.json"}', flush=True)
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
