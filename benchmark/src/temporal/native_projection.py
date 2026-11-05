"""Measure pixel residuals from renderer world-position hits on the granted GPU."""
import os
from pathlib import Path

from capture_native_projection import verify_capture
from handoff import EventJournal, digest, install, load_json
from retained_quality import write_csv


def project(points, world_to_camera, projection, resolution):
    """Project independent world hits using USD row-vector matrices and top-left pixels."""
    import torch
    homogeneous = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
    clip = homogeneous @ world_to_camera @ projection
    ndc = clip[:, :2] / clip[:, 3:4]
    scale = points.new_tensor([resolution[0], -resolution[1]]) / 2
    return ndc * scale + points.new_tensor(resolution) / 2


def rounding_bound(value):
    """Bound round-to-nearest storage error by half the larger adjacent representable gap."""
    import torch
    precise = value.to(torch.float64)
    upper = torch.nextafter(value, torch.full_like(value, float('inf'))).to(torch.float64)
    lower = torch.nextafter(value, torch.full_like(value, -float('inf'))).to(torch.float64)
    return torch.maximum(upper-precise, precise-lower) / 2


def residuals(directory, tolerance):
    """Compare every finite foreground hit against its original pixel footprint."""
    import numpy as np
    import torch
    camera = load_json(directory / 'camera.json')
    width, height = camera['resolution']
    geometric = camera['geometry_pass']
    if geometric.get('coverage_source') != 'EmissionAndForegroundMask.alpha':
        raise ValueError('Projection audit requires the direct native foreground mask; HDR alpha is composited')
    if geometric['sampling_radius_px'] != 0 or geometric['samples_per_pixel'] != camera['renderers'][-1]['settings']['/rtx/pathtracing/totalSpp']:
        raise ValueError('Point-sampled geometry changed sample count or retained nonzero footprint')
    for record in [item['camera_params'] for item in camera['renderers']] + [geometric['camera_params']]:
        if record['renderProductResolution'] != [width, height] or record['cameraModel'] != 'pinhole' or record['metersPerSceneUnit'] != camera['meters_per_unit']:
            raise ValueError('Effective camera model, dimensions or units differ')
    raw = np.load(directory / 'world_positions.npy', allow_pickle=False)
    stored = torch.as_tensor(raw, device='cuda')
    values = stored.to(torch.float64)
    rgba = torch.as_tensor(np.load(directory / 'geometry_rgba.npy', allow_pickle=False), device='cuda')
    foreground = torch.as_tensor(np.load(directory / 'geometry_foreground.npy', allow_pickle=False), device='cuda')
    if values.shape != (height, width, 4):
        raise ValueError(f'World-position buffer shape differs: {values.shape}')
    points = values[..., :3].reshape(-1, 3)
    if foreground.shape != values.shape or rgba.shape != values.shape:
        raise ValueError('Native foreground and HDR buffer dimensions differ')
    stored_alpha = foreground[..., 3].reshape(-1)
    alpha = stored_alpha.to(torch.float64)
    if not bool(torch.isfinite(alpha).all()) or not bool(((alpha >= 0) & (alpha <= 1)).all()):
        raise ValueError('Geometry coverage alpha is invalid')
    if bool(((alpha == 0) & (points != 0).any(dim=1)).any()):
        raise ValueError('Native foreground mask omits nonzero world-position hits')
    alpha_error = rounding_bound(stored_alpha)
    alpha_floor = (alpha-alpha_error).clamp_min(torch.finfo(torch.float64).tiny)
    position_error = rounding_bound(stored[..., :3]).reshape(-1, 3)
    world_error = (points.abs()*alpha_error[:, None]/alpha.clamp_min(torch.finfo(torch.float64).tiny)[:, None]+position_error)/alpha_floor[:, None]
    points = points / alpha.clamp_min(torch.finfo(torch.float64).tiny)[:, None]
    matrix = torch.tensor(camera['frame']['camera_world_transform_gt'], dtype=torch.float64, device='cuda')
    world_to_camera = torch.linalg.inv(matrix)
    for record in [item['camera_params'] for item in camera['renderers']] + [geometric['camera_params']]:
        rendered = torch.tensor(record['cameraViewTransform'], dtype=torch.float64, device='cuda').reshape(4, 4)
        if not torch.allclose(rendered, world_to_camera, atol=camera['view_matrix_atol'], rtol=0):
            raise ValueError('Annotation camera differs from the recorded native pose')
    local = points @ world_to_camera[:3, :3] + world_to_camera[3, :3]
    local_error = world_error @ world_to_camera[:3, :3].abs()
    near, far = camera['frame']['camera_calibration']['clipping_range']
    valid = (alpha > 0) & torch.isfinite(points).all(dim=1) & (points != 0).any(dim=1) & (-local[:, 2] >= near) & (-local[:, 2] <= far)
    count = int(valid.sum().item())
    if not count:
        raise ValueError('World-position buffer has no finite in-range scene hits')
    indices = torch.arange(height*width, device='cuda')[valid]
    grid = torch.stack((indices % width, indices // width), dim=1).to(torch.float64) + 0.5
    selected = points[valid]
    depth = -local[valid, 2]
    uncertainty = local_error[valid]
    precise_enough = (alpha[valid] > alpha_error[valid]) & (depth > uncertainty[:, 2])
    reports = {}
    effective = geometric['camera_params']['cameraProjection']
    effective = [effective[index:index+4] for index in range(0, len(effective), 4)]
    hdr_alpha = rgba[..., 3].reshape(-1).to(torch.float64)
    if not bool(torch.isfinite(hdr_alpha).all()) or not bool((hdr_alpha[valid] > 0).all()):
        raise ValueError('Composited HDR alpha cannot support the paired diagnostic')
    hdr_points = values[..., :3].reshape(-1, 3)[valid] / hdr_alpha[valid, None]
    hdr_pixels = project(hdr_points, world_to_camera, torch.tensor(effective, dtype=torch.float64, device='cuda'), (width, height))
    hdr_error = (hdr_pixels-grid).abs().max(dim=1).values
    for name, source in (('effective', effective), ('viewport_ui', camera['renderers'][-1]['viewport_projection']), ('authored', camera['usd_projection'])):
        projection = torch.tensor(source, dtype=torch.float64, device='cuda')
        if projection.shape != (4, 4) or not bool(torch.isfinite(projection).all()):
            raise ValueError('Projection matrix is invalid')
        pixels = project(selected, world_to_camera, projection, (width, height))
        delta = pixels-grid
        maximum_axis = delta.abs().max(dim=1).values
        denominator = (depth-uncertainty[:, 2]).clamp_min(torch.finfo(torch.float64).tiny)
        quotient_bound = uncertainty[:, :2]/depth[:, None] + (local[valid, :2].abs()+uncertainty[:, :2])*uncertainty[:, 2:3]/(depth*denominator)[:, None]
        pixel_bound = quotient_bound * projection.diagonal()[:2].abs() * points.new_tensor([width, height])/2
        outside = ((delta.abs() > tolerance+pixel_bound).any(dim=1) | ~precise_enough)
        reports[name] = {'max_axis_px': maximum_axis.max().item(), 'median_axis_px': maximum_axis.median().item(),
                         'p95_axis_px': torch.quantile(maximum_axis, 0.95).item(), 'rms_px': delta.square().mean().sqrt().item(),
                         'raw_outside_footprint': int((maximum_axis > tolerance).sum().item()),
                         'outside_footprint': int(outside.sum().item()), 'max_storage_rounding_bound_px': pixel_bound.max().item(),
                         'max_excess_after_rounding_px': (delta.abs()-pixel_bound).clamp_min(0).max().item(),
                         'mean_xy_px': delta.mean(dim=0).tolist()}
    projection = effective
    declared = camera['frame']['camera_calibration']
    expected_focal = width * declared['focal_length'] / declared['horizontal_aperture']
    return {'directory': directory.name, 'frame_sha256': camera['frame_sha256'], 'pixels': width*height,
            'valid_hits': count, 'excluded_nonfinite_background_or_clipped': width*height-count,
            'fractional_coverage_pixels': int(((alpha > 0) & (alpha < 1)).sum().item()),
            'coverage_dtype': str(foreground.dtype), 'coverage_source': geometric['coverage_source'],
            'coverage_comparison': {'hdr_alpha_max_difference': (alpha-hdr_alpha).abs().max().item(),
                                    'hdr_projection_max_axis_px': hdr_error.max().item(),
                                    'hdr_raw_outside_footprint': int((hdr_error > tolerance).sum().item())},
            'position_dtype': str(stored.dtype), 'insufficient_precision_pixels': int((~precise_enough).sum().item()),
            'effective_intrinsics': {'fx_px': projection[0][0]*width/2, 'fy_px': projection[1][1]*height/2,
                                     'cx_px': (1-projection[2][0])*width/2, 'cy_px': (1+projection[2][1])*height/2},
            'horizontal_fit_focal_px': expected_focal,
            'horizontal_fit_difference_px': max(abs(projection[0][0]*width/2-expected_focal), abs(projection[1][1]*height/2-expected_focal)),
            'residuals': reports, 'passed': reports['effective']['raw_outside_footprint'] == 0 and bool(precise_enough.all()),
            'acceptance_basis': 'Raw pixel residual within the unchanged budget; storage-rounding allowance is diagnostic only'}


def run(capture_root, output):
    """Retain the complete projection census without promoting a probe into calibration."""
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Projection residuals require one scheduled GPU')
    capture_root, output = Path(capture_root), Path(output)
    result = load_json(capture_root / 'result.json')
    verify_capture(capture_root, result)
    tolerance = float(os.environ.get('G2_NATIVE_PROJECTION_PIXEL_TOLERANCE', '1.0'))
    if not 0 < tolerance < float('inf'):
        raise ValueError('Pixel tolerance must be finite and positive')
    identity = {'schema': 'g2_native_projection_audit_v2', 'capture_sha256': digest(capture_root / 'result.json'),
                'capture_identity_sha256': digest(capture_root / 'identity.json'), 'implementation_sha256': digest(__file__),
                'pixel_tolerance': tolerance, 'tolerance_basis': 'One pixel per axis bounds the sampled pixel footprint plus numerical/readback error; diagnostic budget, not optical calibration accuracy'}
    with EventJournal(output, identity):
        if (output / 'completion.json').exists():
            completion = load_json(output / 'completion.json')
            for name, expected in completion['artifacts'].items():
                if digest(output / name) != expected:
                    raise ValueError('Projection audit cache changed')
            return load_json(output / 'summary.json')
        rows = []
        for item in result['frames']:
            path = output / f'{item["directory"]}.json'
            receipt = path.with_suffix('.sha256')
            if path.exists() and receipt.exists():
                if digest(path) != receipt.read_text().strip():
                    raise ValueError('Projection audit checkpoint changed')
                row = load_json(path)
            else:
                row = residuals(capture_root / item['directory'], tolerance)
                install(path, row)
                temporary = receipt.with_suffix('.tmp')
                temporary.write_text(digest(path) + '\n')
                temporary.replace(receipt)
            rows.append(row)
            print(f'Projection audit view={row["directory"]} hits={row["valid_hits"]} residual_px={row["residuals"]["effective"]["max_axis_px"]} tolerance_px={tolerance} passed={row["passed"]}', flush=True)
        summary = {'schema': 'g2_native_projection_summary_v2', 'frames': rows, 'capture_sha256': identity['capture_sha256'],
                   'complete_input': result['complete_input'], 'passed': bool(rows) and all(row['passed'] for row in rows),
                   'pixel_tolerance': tolerance, 'renderer': 'PathTracing', 'scope': 'Same-viewport static scene replay; original flight RGB was not retroactively calibrated',
                   'coverage_source': 'EmissionAndForegroundMask.alpha', 'acceptance_basis': 'raw_pixel_residual',
                   'sensor_calibrated': False, 'operational_ready': False}
        install(output / 'summary.json', summary)
        write_csv(output / 'pixel_residuals.csv', [{'frame_sha256': row['frame_sha256'], 'directory': row['directory'],
                   'valid_hits': row['valid_hits'], 'projection': name, **{key: value for key,value in values.items() if key != 'mean_xy_px'}}
                   for row in rows for name, values in row['residuals'].items()])
        install(output / 'completion.json', {'artifacts': {path.name: digest(path) for path in output.iterdir() if path.suffix in ('.json', '.csv') and path.name != 'completion.json'}})
        return summary


def attach_profile(profile, capture_root, audit_root):
    """Attach hash-bound replay findings without claiming live sensor or dynamics acceptance."""
    import copy
    capture_root, audit_root = Path(capture_root), Path(audit_root)
    capture = load_json(capture_root / 'result.json')
    verify_capture(capture_root, capture)
    completion = load_json(audit_root / 'completion.json')
    if not {'summary.json', 'identity.json', 'pixel_residuals.csv'} <= completion['artifacts'].keys():
        raise ValueError('Projection audit completion omits required evidence')
    for name, expected in completion['artifacts'].items():
        path = (audit_root / name).resolve()
        if not path.is_relative_to(audit_root.resolve()) or digest(path) != expected:
            raise ValueError('Projection audit evidence changed')
    summary = load_json(audit_root / 'summary.json')
    expected = {value for item in profile['profiles'].values() for value in item['frame_evidence']}
    detected = [row['frame_sha256'] for row in summary['frames']]
    if not capture['complete_input'] or not summary['complete_input'] or set(detected) != expected or len(detected) != len(expected):
        raise ValueError('Projection replay must cover the complete native profile')
    if summary['capture_sha256'] != digest(capture_root / 'result.json') or {row['frame_sha256'] for row in capture['frames']} != expected:
        raise ValueError('Projection audit refers to another native capture')
    if summary['passed'] != all(row['passed'] for row in summary['frames']):
        raise ValueError('Projection summary disagrees with its per-view gates')
    if summary['schema'] == 'g2_native_projection_summary_v2' and any(row['passed'] != (row['residuals']['effective']['raw_outside_footprint'] == 0 and row['insufficient_precision_pixels'] == 0) for row in summary['frames']):
        raise ValueError('Projection acceptance disagrees with its raw pixel budget')
    result = copy.deepcopy(profile)
    for item in result['profiles'].values():
        rows = [row for row in summary['frames'] if row['frame_sha256'] in item['frame_evidence']]
        item['projection_validation'] = {'kind': 'static_native_camera_replay', 'renderer': summary['renderer'],
                                         'passed': all(row['passed'] for row in rows), 'views': len(rows),
                                         'max_axis_residual_px': max(row['residuals']['effective']['max_axis_px'] for row in rows),
                                         'coverage_source': summary.get('coverage_source', 'legacy_composited_hdr_alpha'),
                                         'acceptance_basis': summary.get('acceptance_basis', 'legacy_storage_allowance'),
                                         'intrinsics_by_frame': {row['frame_sha256']: row['effective_intrinsics'] for row in rows},
                                         'evidence': {'path': str(audit_root / 'summary.json'), 'sha256': digest(audit_root / 'summary.json')},
                                         'live_capture_calibrated': False}
    return result
