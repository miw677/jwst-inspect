"""Validate the published asset/body relationship on the actual native mounted scene."""
import argparse
import copy
import csv
import gc
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import site
import subprocess
import sys
import time

from handoff import digest, install, load_json
from group3_capture import audit_source


def verified(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError(f'Target binding source changed: {path}')
    return path


def inputs(config):
    """Bind retained captures and mount receipts to their sealed manifest."""
    root = Path(config['record'])
    for name, expected in config.get('implementation', {}).items():
        verified(Path(__file__).with_name(name), expected)
    dependency = load_json(verified(Path(config['runtime'])/'dependency.json', config['runtime_receipt_sha256']))
    for name, expected in dependency['files'].items():
        verified(Path(config['runtime'])/name, expected)
    seal = load_json(verified(root / 'retention_receipt.json', config['record_receipt_sha256']))
    manifest = verified(root / seal['manifest']['path'], seal['manifest']['sha256'])
    with manifest.open() as stream:
        inventory = {row['path']: row for row in csv.DictReader(stream)}
    prefix = config['native_relative'] + '/'
    frames = []
    for name, row in sorted(inventory.items()):
        if name.startswith(prefix) and '/group3_captures/' in name and name.endswith('/frame.json'):
            frame = load_json(verified(root / name, row['sha256']))
            role = name[len(prefix):].split('/')[0]
            binding_name = prefix + role + '/frame-binding.json'
            binding = load_json(verified(root / binding_name, inventory[binding_name]['sha256']))
            if binding['native_scene'] != frame['scene'] or frame['freeze_check'] != 'passed':
                raise ValueError('Capture scene does not match its retained native mount')
            frames.append({'path': name, 'sha256': row['sha256'], 'role': role, 'frame': frame, 'binding': binding})
    if not frames:
        raise ValueError('The sealed record has no retained native captures')
    admitted = set()
    for entry in config['published'].values():
        publication = load_json(Path(entry['root']) / 'PUBLICATION.json')
        manifest = verified(Path(entry['root']) / 'PUBLICATION_MANIFEST.csv', entry['manifest_sha256'])
        if publication['manifest_sha256'] != entry['manifest_sha256'] or publication['candidate']:
            raise ValueError('Published target frame identity differs')
        if Path(entry['current']).resolve() != Path(entry['root']):
            raise ValueError('Target frame input is no longer current')
        with manifest.open() as stream:
            members = {row['path']: row for row in csv.DictReader(stream)}
        for name, expected in entry['members'].items():
            if members[name]['sha256'] != expected:
                raise ValueError('Target frame member is not bound to its publication')
            verified(Path(entry['root']) / name, expected)
            admitted.add(str(Path(entry['root']) / name))
    if not {config['calibration'], config['frame_graph']} <= admitted:
        raise ValueError('Calibration and frame graph must be verified publication members')
    calibration = load_json(config['calibration'])
    if calibration.get('schema') != 'digital-twin-mission-frames-v1' or calibration.get('craft') != 'JWST':
        raise ValueError('Target calibration must use the published JWST mission-frame schema')
    scene = Path(calibration['scene_package'])
    verified(scene, calibration['scene_package_sha256'])
    if any(Path(row['frame']['scene']['source_usd']) != scene or row['frame']['scene']['target_override_usd'] is not None for row in frames):
        raise ValueError('Retained target scene differs from the calibrated asset')
    graph = load_json(config['frame_graph'])
    if graph.get('schema') != 'dt-frame-graph-v1':
        raise ValueError('Target frame graph has an unsupported schema')
    definitions = {row['name']: row for row in graph['frames']}
    if definitions['JWST_ASSET']['parent'] != 'JWST_BODY' or 'centre of mass' not in definitions['JWST_BODY']['origin']:
        raise ValueError('Published body/asset frame semantics differ')
    audit_source(Path(config['runtime']))
    return frames, calibration, definitions


def geometry(stage, rows, calibration, limits):
    """Compare CUDA frame conversion with native USD composition and Gf point transforms."""
    import torch
    from pxr import Gf, Usd, UsdGeom
    from frame_transforms import camera_in_target, quaternion_rotation, quaternion_xyzw
    tensor = lambda value: torch.tensor(value, device='cuda', dtype=torch.float64)
    r_ba = tensor(calibration['r_ba_rows'])
    com = tensor(calibration['com_m'])
    if r_ba.shape != (3, 3) or com.shape != (3,) or not bool(torch.isfinite(r_ba).all() and torch.isfinite(com).all()):
        raise ValueError('Calibration must have finite rotation and centre of mass')
    rigid = max((r_ba.T @ r_ba-torch.eye(3, device='cuda')).abs().max().item(), abs(torch.linalg.det(r_ba).item()-1))
    if rigid > limits['rotation']:
        raise ValueError('Calibration is not a proper rotation')
    paths = {row['frame']['scene']['source_contract']['mounted_world_prim'] for row in rows}
    if len(paths) != 1:
        raise ValueError('Capture set has multiple mount paths')
    mount_path = paths.pop()
    mount = UsdGeom.Xformable(stage.GetPrimAtPath(mount_path))
    if not mount:
        raise ValueError('Native mount prim is missing')
    native_matrix = mount.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    world_asset = tensor([list(row) for row in native_matrix]).T
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise ValueError('Native target requires the declared metre and Z-up stage')
    if not bool(torch.isfinite(world_asset).all()):
        raise ValueError('Native mount transform is nonfinite')
    rotation = world_asset[:3, :3]
    if max((rotation.T @ rotation-torch.eye(3, device='cuda')).abs().max().item(), abs(torch.linalg.det(rotation).item()-1)) > limits['rotation']:
        raise ValueError('Native mount has scale, reflection or shear')
    if (world_asset[-1]-tensor([0, 0, 0, 1])).abs().max().item() > limits['rotation']:
        raise ValueError('Native mount is not affine')
    expected = tensor([row['binding']['mount_world_matrix'] for row in rows]).transpose(-1, -2)
    mount_error = (expected-world_asset).abs().amax((-1, -2))
    body_world = torch.eye(4, device='cuda', dtype=torch.float64)
    body_world[:3, :3] = rotation @ r_ba.T
    body_world[:3, 3] = rotation @ com + world_asset[:3, 3]
    q = calibration['alignment_quat_wxyz']
    alignment = Gf.Matrix4d(1)
    alignment.SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*q[1:])))
    translation = Gf.Matrix4d(1)
    translation.SetTranslate(Gf.Vec3d(*[-v for v in calibration['com_m']]))
    asset_body = translation * alignment
    native_body_world = asset_body.GetInverse() * native_matrix
    body_error = (tensor([list(row) for row in native_body_world]).T-body_world).abs().max().item()
    camera_world = tensor([row['frame']['camera_world_transform_gt'] for row in rows]).transpose(-1, -2)
    if camera_world.shape != (len(rows), 4, 4) or not bool(torch.isfinite(camera_world).all()):
        raise ValueError('Camera transforms must be finite homogeneous matrices')
    cam_rotation = camera_world[:, :3, :3]
    cam_rigid = (cam_rotation.transpose(-1, -2) @ cam_rotation-torch.eye(3, device='cuda')).abs().amax((-1,-2))
    cam_det = (torch.linalg.det(cam_rotation)-1).abs()
    cam_affine = (camera_world[:, -1]-tensor([0, 0, 0, 1])).abs().amax(-1)
    if max(cam_rigid.max().item(), cam_det.max().item(), cam_affine.max().item()) > limits['rotation']:
        raise ValueError('Camera transform is not a proper rigid transform')
    optical = torch.diag(tensor([1, -1, -1]))
    eye = camera_world[:, :3, 3]
    r_cj, p_j = camera_in_target(cam_rotation, eye, body_world[:3, :3].expand(len(rows), -1, -1), body_world[:3, 3].expand(len(rows), -1))
    native_positions = [list(native_body_world.GetInverse().Transform(Gf.Vec3d(*point))) for point in eye.cpu().tolist()]
    position_error = (p_j-tensor(native_positions)).abs().amax(-1)
    native_r_cj = []
    for row in rows:
        world_camera = Gf.Matrix4d(*[v for line in row['frame']['camera_world_transform_gt'] for v in line]).GetInverse()
        body_camera = native_body_world * world_camera
        native_r_cj.append([[body_camera[col][axis] * (1 if axis == 0 else -1) for col in range(3)] for axis in range(3)])
    orientation_error = (r_cj-tensor(native_r_cj)).abs().amax((-1, -2))
    quaternion = quaternion_xyzw(r_cj)
    quaternion_error = (quaternion_rotation(quaternion)-r_cj).abs().amax((-1, -2))
    eye_back = (body_world[:3, :3] @ p_j.unsqueeze(-1)).squeeze(-1)+body_world[:3, 3]
    roundtrip = (eye_back-eye).abs().amax(-1)
    mistaken_asset_position = (rotation.T @ (eye-world_asset[:3, 3]).unsqueeze(-1)).squeeze(-1)
    alias_position_error = torch.linalg.vector_norm(mistaken_asset_position-p_j, dim=-1)
    alias_rotation_error = (optical @ cam_rotation.transpose(-1, -2) @ rotation-r_cj).abs().amax((-1, -2))
    values = {'mount_matrix': mount_error, 'position_m': position_error, 'orientation_matrix': orientation_error, 'quaternion_matrix': quaternion_error, 'roundtrip_m': roundtrip, 'asset_as_body_position_error_m': alias_position_error, 'asset_as_body_rotation_error': alias_rotation_error}
    maxima = {name: value.max().item() for name, value in values.items()}
    maxima['native_body_matrix'] = body_error
    passed = body_error <= limits['position'] and all(maxima[name] <= limits['position' if name.endswith('_m') else 'rotation'] for name in values if not name.startswith('asset_as_body'))
    numbers = {name: value.cpu().tolist() for name, value in values.items()}
    positions, quaternions = p_j.cpu().tolist(), quaternion.cpu().tolist()
    result_rows = [{'role': row['role'], 'capture': row['path'], 'frame_sha256': row['sha256'], 'control_step': row['frame']['control_step'], 'sim_time_s': row['frame']['sim_time_s'], **{name: value[index] for name, value in numbers.items()}, 'camera_position_body_m': positions[index], 'target_to_optical_xyzw': quaternions[index]} for index, row in enumerate(rows)]
    return {'passed': passed, 'maxima': maxima, 'limits': limits, 'world_from_asset_column': world_asset.cpu().tolist(), 'world_from_body_column': body_world.cpu().tolist(), 'calibration_rotation_residual': rigid}, result_rows


def run(config_path, output):
    """Mount the complete published scene once and audit every retained camera on CUDA."""
    started = time.monotonic()
    config = load_json(config_path)
    if not config.get('implementation'):
        raise ValueError('Target binding requires a complete implementation identity')
    output = Path(output)
    rows, calibration, definitions = inputs(config)
    limits = config['limits']
    if any(not math.isfinite(value) or value <= 0 for value in limits.values()):
        raise ValueError('Target tolerances must be finite and positive')
    if output.exists():
        completion = load_json(output/'completion.json')
        if completion['native_exit_code'] != 0 or completion['telemetry_exit_code'] != 0:
            raise ValueError('Cached native lifecycle did not complete successfully')
        if completion['config_sha256'] != digest(config_path) or completion['implementation_sha256'] != digest(__file__):
            raise ValueError('Completed target binding has a different source identity')
        for name, expected in completion['artifacts'].items():
            verified(output/name, expected)
        print(f'Target binding cache hit path={output} age_s={time.time()-(output/"completion.json").stat().st_mtime} saved_s={completion["elapsed_s"]}', flush=True)
        return load_json(output/'result.json')
    output.mkdir(parents=True)
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Native target audit requires Slurm')
    visible = os.environ['CUDA_VISIBLE_DEVICES']
    uuid = subprocess.check_output(['nvidia-smi', '-i', visible, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    if ',' in visible or not uuid.startswith('GPU-') or uuid != config['device_uuid']:
        raise ValueError('Target audit allocation UUID differs from the sourced plan')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    budget = float(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True))
    install(output/'identity.json', {'config_sha256': digest(config_path), 'implementation_sha256': digest(__file__), 'job': os.environ['SLURM_JOB_ID'], 'uuid': uuid, 'budget_mib': budget, 'effective_gpu_processes': 1, 'effective_capture_batch': len(rows), 'definitions': {name: definitions[name] for name in ('JWST_ASSET', 'JWST_BODY')}})
    environment = load_json(Path(__file__).resolve().parents[2]/'configs/g2_native_projection_environment.json')
    if digest(environment['container']) != environment['container_sha256']:
        raise ValueError('Pinned native container changed')
    site.addsitedir(environment['isaaclab_site_packages'])
    actual = {'python': sys.version.split()[0], 'packages': {name: version(name) for name in environment['observed_environment']['packages']}}
    if actual != environment['observed_environment']:
        raise ValueError(f'Native target environment differs: {actual}')
    sys.path.insert(0, str(Path(config['runtime'])/'autonomous/src/jwst_code'))
    app = None
    stage = source = scene = None
    try:
        print(f'Target binding start captures={len(rows)} uuid={uuid} budget_mib={budget} output={output}', flush=True)
        import torch
        print(f'Target binding runtime torch={torch.__version__} cuda={torch.version.cuda}', flush=True)
        from isaacsim import SimulationApp
        app = SimulationApp({'headless': True, 'multi_gpu': False, 'fast_shutdown': True, 'limit_cpu_threads': int(os.environ['SLURM_CPUS_PER_TASK']), 'extra_args': ['--/UJITSO/geometry=false', '--portable-root', os.environ['KIT_PORTABLE_ROOT']]})
        import omni.usd
        from pxr import Usd, UsdGeom
        from interface.group1.group1_adapter import mount_group1_scene
        if torch.cuda.device_count() != 1:
            raise ValueError('Target audit requires one CUDA device')
        stage = omni.usd.get_context().get_stage()
        source = Usd.Stage.Open(calibration['scene_package'])
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
        source_root = Path(config['runtime'])/'autonomous/src/jwst_code'
        scene = mount_group1_scene(stage, source_usd_path=calibration['scene_package'], inspector_template_usd=source_root/'autonomous/scenes/simple_scene.usd')
        if any(json.loads(json.dumps(scene.as_metadata())) != row['frame']['scene']['source_contract'] for row in rows):
            raise ValueError('Remounted native scene contract differs from the retained flight')
        sampled = [str(attr.GetPath()) for prim in stage.Traverse() for attr in prim.GetAttributes() if attr.GetNumTimeSamples()]
        if sampled:
            raise ValueError(f'Static target binding refuses animated scene attributes: {sampled}')
        print(f'Target binding mounted scene={calibration["scene_package"]} prims={sum(1 for _ in stage.Traverse())} captures={len(rows)}', flush=True)
        result, records = geometry(stage, rows, calibration, limits)
        refusals = []
        wrong_calibration = copy.deepcopy(calibration)
        wrong_calibration['r_ba_rows'] = [list(row) for row in zip(*calibration['r_ba_rows'])]
        wrong_result, _ = geometry(stage, rows, wrong_calibration, limits)
        if wrong_result['passed']:
            raise ValueError('A reversed asset/body rotation escaped native comparison')
        refusals.append({'case': 'reversed_asset_body_rotation', 'refused': True, 'maxima': wrong_result['maxima']})
        malformed = copy.deepcopy(rows)
        malformed[0]['frame']['camera_world_transform_gt'][0][0] += 1
        try:
            geometry(stage, malformed, calibration, limits)
        except ValueError as error:
            refusals.append({'case': 'nonrigid_camera_transform', 'refused': True, 'error': str(error)})
        else:
            raise ValueError('A nonrigid camera escaped native comparison')
        install(output/'refusals.json', refusals)
        install(output/'capture_poses.json', {'privilege': 'restricted_evaluation_truth_only', 'model_input_permitted': False, 'rows': records})
        from retained_quality import write_csv
        write_csv(output/'residuals.csv', records)
        torch.cuda.synchronize()
        result.update(schema='g2_native_target_binding_v1', captures=len(rows), native_static_mount_validated=result['passed'], per_acquisition_target_readback=False, physical_sensor_calibrated=False, full_mission_accepted=False, model_input_permitted=False, elapsed_s=time.monotonic()-started, peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(), job=os.environ['SLURM_JOB_ID'], uuid=uuid, torch=torch.__version__, cuda=torch.version.cuda, usd_version=Usd.GetVersion(), environment=actual, refusal_cases=len(refusals), qualification='Actual native static scene remount plus complete retained-camera conversion using the published asset/body calibration; no new flight, per-acquisition target readback, estimated pose or physical sensor calibration.')
        install(output/'result.json', result)
        print(f'Target binding finished passed={result["passed"]} maxima={result["maxima"]} elapsed_s={result["elapsed_s"]}', flush=True)
        if not result['passed']:
            raise ValueError('Native target binding residuals exceed the declared tolerances')
    except BaseException as error:
        install(output/'failure.json', {'error': repr(error), 'job': os.environ['SLURM_JOB_ID']})
        raise
    finally:
        if app is not None:
            # Release external USD handles before Kit unloads their native plugins.
            scene = source = stage = None
            gc.collect()
            try:
                app.close()
            except SystemExit as shutdown:
                if shutdown.code not in (None, 0):
                    raise
                print(f'Target binding native shutdown exit={shutdown.code}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)
