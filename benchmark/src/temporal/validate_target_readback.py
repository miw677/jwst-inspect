"""Audit the complete restricted target-readback census against real native captures."""
import copy
import hashlib
from pathlib import Path

from group3_capture import capture_identity
from group3_frame_timing import audit_clock
from handoff import canonical, digest, install, load_json, verify_reference
from native_target_binding import inputs
from native_target_readback import check_interval
from validate_live_delivery import epoch


def check_record(row, frame, root, clock, config, identity):
    """Bind source identity, capture identity, frozen epochs and monotonic readbacks."""
    canonical(row)
    for key, value in identity.items():
        if row.get(key) != value:
            raise ValueError(f'Target readback identity differs: {key}')
    if row['identity'] != capture_identity(frame) or not row['per_acquisition_readback']:
        raise ValueError('Target readback belongs to another acquisition')
    if row['physical_sensor_calibrated'] or row['pose_estimate_available']:
        raise ValueError('Target truth was promoted to sensor calibration or an estimate')
    check_interval(row['before'], row['after'], row['acquired'], row['returned'], frame)
    for boundary in ('before', 'after'):
        validation = row[boundary]['static_scene_validation']
        if (validation['mode'] not in ('full', 'changed', 'reuse') or not validation['notices_active']
                or any(validation['initial_census'][key] <= 0 or validation[key] < 0 for key in ('prims', 'attributes'))):
            raise ValueError('Target readback lacks a successful change-aware scene validation')
    if row['before']['static_scene_validation']['revision'] > row['after']['static_scene_validation']['revision']:
        raise ValueError('Target scene notice revision regressed across acquisition')
    begin = epoch(row['acquired'], root, clock)
    end = epoch(row['returned'], root, clock)
    if not begin['wall_monotonic_ns'] <= row['before']['wall_monotonic_ns'] <= row['after']['wall_monotonic_ns'] <= end['wall_monotonic_ns']:
        raise ValueError('Target readbacks lie outside the recorded native callback interval')
    if begin['physics_step'] != end['physics_step'] or begin['sequence'] >= end['sequence']:
        raise ValueError('Target readbacks do not bracket one frozen native acquisition')
    for phase in ('acquisition', 'arrival'):
        path = root/'source_camera'/f'group3_{row["image_id"]}_{phase}.json'
        if not path.is_file():
            raise ValueError('Target readback has no matching native camera callback')
        callback = load_json(path)
        if callback['capture'] != row['capture'] or hashlib.sha256(canonical(callback['identity'])).hexdigest() != row['image_id']:
            raise ValueError('Target readback names a different camera callback')
        event = epoch(callback['epoch'], root, clock)
        if not begin['sequence'] < event['sequence'] < end['sequence'] or event['physics_step'] != begin['physics_step']:
            raise ValueError('Target readbacks do not bracket the native camera callbacks')
    comparison = row['comparison']
    if not comparison['passed'] or comparison['limits'] != config['limits']:
        raise ValueError('Target readback changed the native comparison or its tolerances')
    for name, value in comparison['maxima'].items():
        if name.startswith('asset_as_body'):
            continue
        if value < 0 or value > config['limits']['position' if name.endswith('_m') else 'rotation']:
            raise ValueError('Target readback numerical residual is outside its declared limit')


def run(native, config_path, harness, output):
    """Check every new capture and compare its restricted pose conversion in one CUDA batch."""
    import torch
    from frame_transforms import camera_in_target, quaternion_rotation
    native, config_path, harness, output = (Path(p).resolve() for p in (native, config_path, harness, output))
    config = load_json(config_path)
    _, calibration, _ = inputs(config)
    manifest = load_json(harness/'harness.json')
    for name in ('native_target_readback.py', 'group3_capture.py'):
        field = 'target_readback_sha256' if name.startswith('native') else 'capture_hook_sha256'
        if manifest[field] != digest(Path(__file__).with_name(name)):
            raise ValueError('Native harness used another target acquisition implementation')
    records, refusals, sources = [], [], {}
    for role in load_json(native/'result.json')['arms']:
        root = native/role
        clock, _, _ = audit_clock(root)
        identity = load_json(root/'target-readback/identity.json')
        expected = {'schema': 'g2_native_target_readback_v1', 'config_sha256': digest(config_path),
                    'implementation_sha256': digest(Path(__file__).with_name('native_target_readback.py')),
                    'scene_validation_sha256': digest(Path(__file__).with_name('static_scene_validation.py')),
                    'calibration_sha256': digest(config['calibration']), 'target_frame': 'JWST_BODY',
                    'asset_frame': 'JWST_ASSET', 'world_frame': 'native_usd_stage',
                    'privilege': 'restricted_evaluation_truth_only', 'model_input_permitted': False}
        if identity != expected:
            raise ValueError('Native target source or privilege changed')
        paths = sorted((root/'group3_captures').glob('*/receipt.json'))
        used = set()
        for path in paths:
            receipt = load_json(path)
            frame_path = verify_reference(receipt['restricted_frame'], root)
            frame = load_json(frame_path)
            target = root/'target-readback'/f'{path.parent.name}.json'
            if target.parent != root/'target-readback' or target in used:
                raise ValueError('Target readback escaped its role or was reused for another capture')
            used.add(target)
            row = load_json(target)
            if verify_reference(row['capture'], root) != path:
                raise ValueError('Target readback belongs to another retained capture receipt')
            if row['frame_sha256'] != digest(frame_path):
                raise ValueError('Target readback frame digest changed')
            check_record(row, frame, root, clock, config, identity)
            records.append((row, frame))
            for item in (path, target, frame_path):
                sources[str(item.relative_to(native))] = digest(item)
        if not used or used != set((root/'target-readback').glob('*.json'))-{root/'target-readback/identity.json'}:
            raise ValueError('Native target and camera acquisition censuses differ')
        row, frame = records[-1]
        variants = {}
        changed = copy.deepcopy(row); changed['identity']['control_step'] += 1; variants['other_capture'] = changed
        changed = copy.deepcopy(row); changed['after']['world_from_asset'][3][0] += 1; variants['target_moved'] = changed
        changed = copy.deepcopy(row); changed['returned']['mission_ns'] += 1; variants['future_epoch'] = changed
        changed = copy.deepcopy(row); changed['model_input_permitted'] = True; variants['truth_as_observation'] = changed
        changed = copy.deepcopy(row); changed['image_id'] = 'missing'; variants['missing_camera_callback'] = changed
        for case, changed in variants.items():
            try:
                check_record(changed, frame, root, clock, config, identity)
            except ValueError as error:
                refusals.append({'role': role, 'case': case, 'refused': True, 'error': str(error)})
            else:
                raise ValueError(f'Target readback mutation was accepted: {case}')
    tensor = lambda value: torch.tensor(value, dtype=torch.float64, device='cuda')
    world_asset = tensor([r['before']['world_from_asset'] for r,f in records]).transpose(-1,-2)
    r_ba, com = tensor(calibration['r_ba_rows']), tensor(calibration['com_m'])
    r_wb = world_asset[:,:3,:3] @ r_ba.T
    t_wb = (world_asset[:,:3,:3] @ com.unsqueeze(-1)).squeeze(-1) + world_asset[:,:3,3]
    camera = tensor([f['camera_world_transform_gt'] for r,f in records]).transpose(-1,-2)
    r_cj, p_j = camera_in_target(camera[:,:3,:3], camera[:,:3,3], r_wb, t_wb)
    position = (p_j-tensor([r['camera_pose']['camera_position_body_m'] for r,f in records])).abs().max().item()
    orientation = (r_cj-quaternion_rotation(tensor([r['camera_pose']['target_to_optical_xyzw'] for r,f in records]))).abs().max().item()
    if position > config['limits']['position'] or orientation > config['limits']['rotation']:
        raise ValueError('Retained acquisition pose differs from the calibrated batch conversion')
    result = {'schema': 'g2_target_readback_acceptance_v1', 'passed': True, 'captures': len(records),
              'max_position_residual_m': position, 'max_orientation_residual': orientation,
              'refusals': refusals, 'sources': sources, 'config_sha256': digest(config_path),
              'harness_sha256': digest(harness/'harness.json'), 'implementation_sha256': digest(__file__),
              'per_acquisition_readback': True, 'model_input_permitted': False,
              'physical_sensor_calibrated': False, 'full_mission_accepted': False}
    output.mkdir(parents=True, exist_ok=True)
    install(output/'receipt.json', result)
    print(f'Target acquisition audit captures={len(records)} refused={len(refusals)} position_m={position} orientation={orientation} output={output}', flush=True)
    return result
