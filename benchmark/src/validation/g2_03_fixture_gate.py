"""Reject incomplete or numerically incorrect rendered analytic fixture bundles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image


class FixtureRejected(ValueError):
    """Identify invalid fixture inputs without hiding implementation errors."""


def knob(name, default):
    return os.environ.get('G2_03_' + name, str(default))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def validate(root):
    """Evaluate recorded render buffers on the allocated CUDA device."""
    import cupy as cp
    root = Path(root)
    started = time.monotonic()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Sensor validation requires a Slurm GPU allocation')
    if cp.cuda.runtime.getDeviceCount() != int(knob('EXPECTED_GPUS', 1)):
        raise RuntimeError('Detected CUDA device count differs from G2_03_EXPECTED_GPUS')
    preset = json.loads((root / 'preset.json').read_text())
    manifest = json.loads((root / 'manifest.json').read_text())
    failures, metrics = [], []
    for entry in manifest['files']:
        path = (root / entry['path']).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            failures.append(f'missing or unsafe artifact: {entry["path"]}')
        elif path.stat().st_size != entry['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            failures.append(f'artifact integrity: {entry["path"]}')
    if failures:
        return {'status': 'fail', 'failures': failures, 'metrics': [], 'job_id': os.environ['SLURM_JOB_ID']}
    width, height = preset['width'], preset['height']
    focal = width * preset['focal_mm'] / preset['aperture_mm']
    distance, radius = preset['distance_m'], preset['sphere_radius_m']
    depth_abs = float(knob('DEPTH_ABS_M', 0.001))
    depth_rel = float(knob('DEPTH_REL', 0.001))
    pixel_tol = float(knob('REPROJECTION_PX', 0.5))
    edge_margin = int(knob('EDGE_MARGIN_PX', 2))
    corner_window = int(knob('CORNER_WINDOW_PX', 5))
    yy, xx = cp.mgrid[:height, :width].astype(cp.float64)
    rx, ry = (xx + 0.5 - width / 2) / focal, -(yy + 0.5 - height / 2) / focal
    norm = cp.sqrt(1 + rx * rx + ry * ry)

    def record(kind, check, value, limit, passed):
        metrics.append({'fixture': kind, 'check': check, 'value': float(value), 'limit': float(limit), 'passed': bool(passed)})
        if not passed:
            failures.append(f'{kind}: {check} detected={value} limit={limit}')
        print(f'fixture={kind} check={check} detected={value} configured={limit} passed={bool(passed)}', flush=True)

    for kind in ('plane', 'sphere', 'checkerboard', 'translated'):
        folder = root / kind
        axial = cp.asarray(np.load(folder / 'distance_to_image_plane.npy', allow_pickle=False))
        radial = cp.asarray(np.load(folder / 'distance_to_camera.npy', allow_pickle=False))
        mask = cp.asarray(np.load(folder / 'mask.npy', allow_pickle=False)).reshape(height, width)
        with Image.open(folder / 'rgb.png') as image:
            rgb = cp.asarray(np.asarray(image))[:, :, :3].astype(cp.float64)
        if axial.shape != (height, width) or radial.shape != (height, width) or rgb.shape != (height, width, 3):
            raise FixtureRejected(f'{kind}: buffer shape mismatch')
        labels = json.loads((folder / 'mask_labels.json').read_text())['idToLabels']
        case = preset['cases'][kind]
        ids = [int(key) for key, value in labels.items() if value.get('class') == case['object']]
        if not ids:
            raise FixtureRejected(f'{kind}: required semantic label absent')
        foreground = cp.isin(mask, cp.asarray(ids))
        valid = cp.isfinite(radial) & (radial > 0) & cp.isfinite(axial) & (axial > 0)
        count = int(foreground.sum().item())
        record(kind, 'foreground_pixels', count, 0, count > 0)
        missed = int((foreground & ~valid).sum().item())
        record(kind, 'invalid_foreground_returns', missed, 0, missed == 0)
        unknown = (~foreground) & valid
        record(kind, 'unexplained_background_returns', int(unknown.sum().item()), 0, not bool(unknown.any().item()))
        # Exclude only raster boundary pixels from numerical geometry comparisons.
        interior = foreground.copy()
        for shift in range(1, edge_margin + 1):
            interior &= cp.roll(foreground, shift, 0) & cp.roll(foreground, -shift, 0) & cp.roll(foreground, shift, 1) & cp.roll(foreground, -shift, 1)
        if kind == 'sphere':
            direction_z = 1 / norm
            discriminant = radius * radius - distance * distance * (1 - direction_z * direction_z)
            expected_range = distance * direction_z - cp.sqrt(cp.maximum(discriminant, 0))
            interior &= discriminant > 0
        else:
            expected_range = distance * norm
        if not bool(interior.any().item()):
            raise FixtureRejected(f'{kind}: no interior pixels to validate')
        tolerance = cp.maximum(depth_abs, depth_rel * expected_range[interior])
        error = cp.abs(radial[interior] - expected_range[interior])
        maximum = float(cp.max(error / tolerance).item())
        record(kind, 'radial_error_over_budget', maximum, 1, maximum <= 1)
        expected_axial = expected_range / norm
        axial_error = cp.abs(axial[interior] - expected_axial[interior])
        maximum = float(cp.max(axial_error / cp.maximum(depth_abs, depth_rel * expected_axial[interior])).item())
        record(kind, 'axial_error_over_budget', maximum, 1, maximum <= 1)
        relation = float(cp.max(cp.abs(radial[interior] / axial[interior] - norm[interior])).item())
        record(kind, 'radial_axial_relation', relation, depth_rel, relation <= depth_rel)
        boxes = json.loads((folder / 'bounding_box_2d_tight.json').read_text())
        box_rows = boxes['data']
        record(kind, 'box_count', len(box_rows), 0, len(box_rows) > 0)
        ys, xs = cp.nonzero(foreground)
        bounds = [int(xs.min().item()), int(ys.min().item()), int(xs.max().item()), int(ys.max().item())]
        box_error = min(max(abs(a - b) for a, b in zip(box[1:5], bounds)) for box in box_rows)
        record(kind, 'mask_box_edge_error_px', box_error, pixel_tol, box_error <= pixel_tol)
        camera = json.loads((folder / 'camera_params.json').read_text())
        resolution = camera['renderProductResolution']
        record(kind, 'camera_resolution', int(resolution == [width, height]), 1, resolution == [width, height])
        metadata_tol = float(knob('METADATA_TOL', 0.000001))
        expected_view = cp.eye(4, dtype=cp.float64)
        expected_view[3, :3] = -cp.asarray(case['translation'])
        transform_error = float(cp.abs(cp.asarray(camera['cameraViewTransform']).reshape(4, 4) - expected_view).max().item())
        record(kind, 'world_to_camera_error', transform_error, metadata_tol, transform_error <= metadata_tol)
        calibration_error = max(abs(camera['cameraFocalLength'] - preset['focal_mm']), abs(camera['cameraAperture'][0] - preset['aperture_mm']), abs(camera['metersPerSceneUnit'] - 1))
        record(kind, 'camera_calibration_error', calibration_error, metadata_tol, calibration_error <= metadata_tol)
        if case['object'] == 'checkerboard':
            gray = rgb.mean(axis=-1)
            saddle = cp.abs(gray[1:, 1:] - gray[:-1, 1:] - gray[1:, :-1] + gray[:-1, :-1])
            errors = []
            for row in range(1, preset['board_rows']):
                for col in range(1, preset['board_cols']):
                    u = width / 2 + focal * ((col - preset['board_cols'] / 2) * preset['square_m'] - case['translation'][0]) / distance
                    v = height / 2 - focal * ((row - preset['board_rows'] / 2) * preset['square_m'] - case['translation'][1]) / distance
                    left, top = int(u) - corner_window, int(v) - corner_window
                    patch = saddle[top:top + 2 * corner_window, left:left + 2 * corner_window]
                    mass = patch.sum()
                    if float(mass.item()) <= 0:
                        raise FixtureRejected(f'checkerboard: no observed corner near {(u, v)}')
                    py, px = cp.mgrid[:patch.shape[0], :patch.shape[1]]
                    observed_u = float(((px + left + 1) * patch).sum().item() / mass.item())
                    observed_v = float(((py + top + 1) * patch).sum().item() / mass.item())
                    errors.append((observed_u - u) ** 2 + (observed_v - v) ** 2)
            rmse = float(cp.sqrt(cp.asarray(errors).mean()).item())
            record(kind, 'observed_corner_reprojection_rmse_px', rmse, pixel_tol, rmse <= pixel_tol)
        print(f'fixture validated kind={kind} elapsed_s={time.monotonic()-started:.3f}', flush=True)
    exposure = {}
    for kind in ('exposure_low', 'exposure_high'):
        with Image.open(root / kind / 'rgb.png') as image:
            rgb = cp.asarray(np.asarray(image))[..., :3].astype(cp.float64)
        mask = cp.asarray(np.load(root / kind / 'mask.npy', allow_pickle=False)).reshape(height, width)
        labels = json.loads((root / kind / 'mask_labels.json').read_text())['idToLabels']
        ids = [int(key) for key, value in labels.items() if value.get('class') == 'checkerboard']
        foreground = cp.isin(mask, cp.asarray(ids))
        exposure[kind] = float(rgb[foreground].mean().item())
    record('exposure', 'brightness_increase', exposure['exposure_high'] - exposure['exposure_low'], 0, exposure['exposure_high'] > exposure['exposure_low'])
    clipped = cp.asarray(np.load(root / 'clipped/distance_to_image_plane.npy', allow_pickle=False))
    hits = int((cp.isfinite(clipped) & (clipped > 0)).sum().item())
    record('clipped', 'valid_returns', hits, 0, hits == 0)
    from g2_03_noise import preset as noise_preset, measure, validate as validate_noise
    clean = cp.asarray(np.load(root / 'plane/distance_to_camera.npy', allow_pickle=False))
    config = noise_preset()
    observed, valid, eligible = measure(clean, cp.isfinite(clean) & (clean > 0), config)
    noise = validate_noise(clean, observed, valid, eligible, config)
    record('noise', 'distribution_checks', sum(noise['checks'].values()), len(noise['checks']), noise['status'] == 'pass')
    return {'schema': 'g2-03-fixture-gate-v1', 'noise': noise, 'exposure': exposure, 'status': 'fail' if failures else 'pass', 'metrics': metrics, 'failures': failures, 'elapsed_s': time.monotonic()-started, 'job_id': os.environ['SLURM_JOB_ID'], 'preset': preset, 'thresholds': {'depth_abs_m': depth_abs, 'depth_rel': depth_rel, 'reprojection_px': pixel_tol, 'edge_margin_px': edge_margin}, 'scope': 'Rendered analytic geometry, camera, exposure, clipping and synthetic noise proxy; full batch acceptance is separate'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = validate(args.root)
    except Exception as exc:
        report = {'status': 'fail', 'failures': [f'{type(exc).__name__}: {exc}']}
    atomic_json(args.out, report)
    print(f'fixture_gate status={report["status"]} report={args.out}', flush=True)
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
