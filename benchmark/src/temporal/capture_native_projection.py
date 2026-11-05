"""Replay retained native cameras on the released scene and retain renderer projection evidence."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

from group3_frame_timing import collect, native_tolerance
from camera_timing import sourced_value
from native_projection_telemetry import NativeTelemetry
from handoff import EventJournal, digest, install, load_json
from pilot_assets import current_assets


def serial(value):
    if isinstance(value, dict):
        return {key: serial(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(item) for item in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    if value is not None and not isinstance(value, (str, bytes, int, float, bool)):
        return [serial(item) for item in value]
    return value


def run(args):
    """Use one native viewport owner and checkpoint each full-resolution paired view."""
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Projection capture requires a Slurm GPU allocation')
    visible = os.environ['CUDA_VISIBLE_DEVICES']
    uuid = subprocess.check_output(['nvidia-smi', '-i', visible, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    if ',' in visible or not uuid.startswith('GPU-'):
        raise ValueError('Projection capture requires one allocated device')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    rows, provenance = collect(args.input_root, args.source_root)
    environment_path = Path(__file__).resolve().parents[2] / 'configs/g2_native_projection_environment.json'
    environment = load_json(environment_path)
    actual = {'python': sys.version.split()[0], 'packages': {name: version(name) for name in environment['observed_environment']['packages']}}
    if actual != environment['observed_environment'] or digest(environment['container']) != environment['container_sha256']:
        raise ValueError(f'Native projection environment differs: {actual}')
    publication = current_assets(args.assets, ['jwst_inspect_scene'])['assets']['jwst_inspect_scene']
    if not publication['admitted']:
        raise ValueError('Current scene publication failed inventory validation')
    scene = Path(publication['root'])
    if any(Path(row['frame']['scene']['source_usd']).parent != scene for row in rows):
        raise ValueError('Retained native cameras use a different scene from current')
    admission = load_json(args.input_root / 'admission.json')
    for name in ('resolution', 'pt_spp', 'seed'):
        if sourced_value(admission['settings_evidence'][name])['value'] != admission['settings'][name]:
            raise ValueError(f'Native projection setting differs from source: {name}')
    if int(os.environ.get('G2_NATIVE_PROJECTION_WORKERS', '1')) != 1:
        raise ValueError('This viewport owns one scene; multiple owners require a separate measured worker implementation')
    width, height = admission['settings']['resolution']
    spp = admission['settings']['pt_spp']
    geometry_radius = float(os.environ.get('G2_NATIVE_PROJECTION_GEOMETRY_RADIUS', '0.0'))
    if geometry_radius != 0:
        raise ValueError('Point correspondence requires zero-radius auxiliary sampling')
    source = args.source_root / 'autonomous/src/jwst_code'
    sizing = load_json(os.environ['G2_NATIVE_PROJECTION_SIZING']) if args.probe_items is None else None
    if sizing is not None and (sizing['device_uuid'] != uuid or sizing['capture_sha256'] != digest(__file__)):
        raise ValueError('Full projection run differs from its measured sizing identity')
    identity = {'schema': 'g2_native_projection_capture_v1', 'inputs': provenance, 'publication': publication,
                'resolution': [width, height], 'samples_per_pixel': spp, 'probe_items': args.probe_items,
                'geometry_radius_pixels': geometry_radius,
                'implementation': {path.name: digest(path) for path in Path(__file__).parent.glob('*.py')},
                'environment': environment, 'factory_sha256': digest(args.factory / 'factory/replicator.py'),
                'sizing': sizing,
                'runtime_source': {str(path.relative_to(source)): digest(path) for path in sorted(source.rglob('*')) if path.suffix in ('.py', '.usd')},
                'device_uuid': uuid, 'scope': 'Static replay of recorded native poses; no new flight or timing qualification'}
    with EventJournal(args.output, identity):
        if (args.output / 'result.json').exists():
            result = load_json(args.output / 'result.json')
            verify_capture(args.output, result)
            return result
        sys.path.insert(0, str(source))
        import torch
        print(f'Projection CUDA runtime torch={torch.__version__} cuda={torch.version.cuda}', flush=True)
        from isaacsim import SimulationApp
        started = time.monotonic()
        budget = float(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
        telemetry = NativeTelemetry(uuid, args.output / f'gpu-{os.environ["SLURM_JOB_ID"]}.jsonl', budget)
        app = None
        exit_code = 0
        try:
            telemetry.__enter__()
            app = SimulationApp({'headless': True, 'width': width, 'height': height, 'multi_gpu': False,
                                 'limit_cpu_threads': int(os.environ['SLURM_CPUS_PER_TASK']),
                                 'extra_args': ['--/UJITSO/geometry=false', '--portable-root', os.environ['KIT_PORTABLE_ROOT']]})
            result = capture(app, args, rows, source, width, height, spp, admission['settings']['seed'])
            result.update(elapsed_s=time.monotonic()-started, job_id=os.environ['SLURM_JOB_ID'], device_uuid=uuid)
            install(args.output / 'result.json', result)
            return result
        except BaseException as error:
            exit_code = 1
            traceback.print_exc()
            install(args.output / 'failure.json', {'error': repr(error), 'job_id': os.environ['SLURM_JOB_ID']})
            raise
        finally:
            try:
                telemetry.__exit__(*sys.exc_info())
            except BaseException:
                exit_code = 1
                raise
            finally:
                if app is not None:
                    app.close(exit_code=exit_code)


def verify_capture(root, result):
    if result.get('schema') not in (None, 'g2_native_projection_result_v1'):
        raise ValueError('Unsupported projection capture schema')
    if not result['frames'] or len({item['frame_sha256'] for item in result['frames']}) != len(result['frames']):
        raise ValueError('Projection capture is empty or repeats a frame')
    for item in result['frames']:
        required = {'world_positions.npy', 'filtered_world_positions.npy', 'geometry_rgba.npy', 'camera.json', 'realtime.png', 'pathtraced.png'}
        if set(item['artifacts']) not in (required, required | {'geometry_foreground.npy'}):
            raise ValueError('Projection capture omits required buffers or paired RGB')
        for name, expected in item['artifacts'].items():
            path = (root / item['directory'] / name).resolve()
            if not path.is_relative_to(root.resolve()) or digest(path) != expected:
                raise ValueError(f'Projection evidence changed: {name}')
        metadata = load_json(root / item['directory'] / 'camera.json')
        if metadata['geometry_pass'].get('coverage_source') == 'EmissionAndForegroundMask.alpha' and 'geometry_foreground.npy' not in item['artifacts']:
            raise ValueError('Projection capture omits required foreground mask')


def capture(app, args, rows, source, width, height, spp, seed):
    """Retain the actual viewport projection and independent path-traced world-position AOV."""
    import numpy as np
    import torch
    import carb
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    import omni.kit.viewport.utility as vp
    from omni.kit.widget.viewport import ViewportWidget
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from interface.group1.group1_adapter import mount_group1_scene
    from interface.group2.group2_capture import build_viewport_factory_class, load_verified_factory_class
    from interface.isaac.isaac_camera_display import CaptureCamera, drive_updates, hide_flight_guides
    view_tolerance = native_tolerance(source, 'interface/isaac/isaac_camera_display.py', 'validate_rendered_view')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Expected one CUDA device for pixel validation')
    rep.set_global_seed(seed)
    torch.manual_seed(seed)
    stage = omni.usd.get_context().get_stage()
    released = Usd.Stage.Open(rows[0]['frame']['scene']['source_usd'])
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(released))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(released))
    mount_group1_scene(stage, source_usd_path=rows[0]['frame']['scene']['source_usd'],
                       inspector_template_usd=source / 'autonomous/scenes/simple_scene.usd')
    sampled = [str(attribute.GetPath()) for prim in stage.Traverse() for attribute in prim.GetAttributes() if attribute.GetNumTimeSamples()]
    if sampled:
        raise ValueError(f'Static projection replay refuses animated scene attributes: {sampled}')
    camera = CaptureCamera(stage, rows[0]['frame']['scene'])
    body = UsdGeom.Xformable(stage.GetPrimAtPath(rows[0]['frame']['scene']['inspector_prim']))
    UsdPhysics.RigidBodyAPI(body.GetPrim()).GetRigidBodyEnabledAttr().Set(False)
    body.ClearXformOpOrder()
    body_transform = body.AddTransformOp()
    overview = vp.get_active_viewport()
    if overview:
        overview.updates_enabled = False
    widget = ViewportWidget(usd_context_name='', camera_path=camera.path, resolution=(width, height), visible=False)
    viewport = widget.viewport_api
    viewport.lock_to_render_result = True
    base = load_verified_factory_class(args.factory)
    factory_type = build_viewport_factory_class(base, viewport=viewport, capture_to_file=vp.capture_viewport_to_file,
                                                validate_view=camera.validate_rendered_view)
    factory = factory_type({'project': {'root': str(args.output)}, 'output': {'directory': '.'},
                            'camera': {'resolution': {'width': width, 'height': height}}, 'dataset': {'sensors': {}},
                            'renderer': {'mode': 'counterfactual', 'pathtraced': {'samples_per_pixel': spp}}})
    params = rep.annotators.get('CameraParams')
    position = rep.annotators.get('PtWorldPos', device='cuda')
    colour = rep.annotators.get('HdrColor', device='cuda')
    foreground = rep.annotators.get('EmissionAndForegroundMask', device='cuda')
    params.attach(viewport.render_product_path)
    position.attach(viewport.render_product_path)
    colour.attach(viewport.render_product_path)
    foreground.attach(viewport.render_product_path)
    settings = carb.settings.get_settings()
    timeline = omni.timeline.get_timeline_interface()
    annotation_step = 1 / timeline.get_time_codes_per_seconds()
    def dispatch():
        epoch = timeline.get_current_time() + annotation_step
        timeline.set_current_time(epoch)
        timeline.commit()
        app.update()
        rep.orchestrator.step(delta_time=0.0, pause_timeline=True)
        if timeline.get_current_time() < epoch:
            raise ValueError('Renderer annotation clock did not advance')
    results = []
    selected = rows if args.probe_items is None else rows[:args.probe_items]
    try:
        with hide_flight_guides(stage):
            for row in selected:
                name = f'{row["role"]}_{row["frame"]["control_step"]}'
                receipt = args.output / f'{name}.json'
                if receipt.exists():
                    item = load_json(receipt)
                    verify_capture(args.output, {'frames': [item]})
                    results.append(item)
                    continue
                directory = Path(tempfile.mkdtemp(prefix=name+'_', dir=args.output))
                frame = row['frame']
                print(f'Projection capture start view={name} resolution={width}x{height} spp={spp}', flush=True)
                detected = camera.sync_from_body_pose(frame['body_world_pose_xyzw_gt'])
                if detected != frame['camera_world_transform_gt']:
                    raise ValueError('Replayed camera pose differs from the retained native pose')
                optics = camera.camera
                declared = frame['camera_calibration']
                actual = (optics.GetFocalLengthAttr().Get(), optics.GetHorizontalApertureAttr().Get(), optics.GetVerticalApertureAttr().Get(), list(optics.GetClippingRangeAttr().Get()))
                if actual != tuple(declared[key] for key in ('focal_length', 'horizontal_aperture', 'vertical_aperture', 'clipping_range')):
                    raise ValueError('Replayed optics differ from the retained native camera')
                body_transform.Set(camera.camera_in_body.GetInverse() * Gf.Matrix4d(*[value for matrix_row in detected for value in matrix_row]))
                viewport.updates_enabled = True
                viewport.freeze_frame = False
                dispatch()
                print(f'Projection pose view={name} expected={detected} rendered={[list(x) for x in viewport.transform]}', flush=True)
                factory.initialize(camera.path)
                factory.output_dir = str(directory)
                modes = []
                for mode, image, count in ((factory.realtime_renderer, 'realtime', None), (factory.pathtraced_renderer, 'pathtraced', spp)):
                    drive_updates(factory._capture_renderer_steps(camera.path, mode, image, count), app.update)
                    dispatch()
                    observed = serial(params.get_data())
                    modes.append({'mode': mode, 'camera_params': observed, 'viewport_projection': [list(x) for x in viewport.projection],
                                  'viewport_transform': [list(x) for x in viewport.transform],
                                  'settings': {key: settings.get(key) for key in ('/rtx/rendermode', '/rtx/pathtracing/spp', '/rtx/pathtracing/totalSpp', '/rtx/pathtracing/maxBounces', '/rtx/pathtracing/aa/filterRadius', '/rtx/pathtracing/aa/op', '/rtx/pathtracing/optixDenoiser/enabled')}})
                filtered = position.get_data().numpy()
                prior_radius = settings.get('/rtx/pathtracing/aa/filterRadius')
                reset_key = '/rtx-transient/resetPtAccumOnlyWhenExternalFrameCounterChanges'
                prior_reset = settings.get(reset_key)
                alpha_settings = {'/rtx/post/backgroundZeroAlpha/enabled': True,
                                  '/rtx/post/backgroundZeroAlpha/backgroundComposite': False,
                                  '/rtx/post/backgroundZeroAlpha/outputAlphaInComposite': True}
                prior_alpha = {key: settings.get(key) for key in alpha_settings}
                try:
                    for key, value in alpha_settings.items():
                        settings.set(key, value)
                    settings.set(reset_key, True)
                    settings.set('/rtx/pathtracing/aa/filterRadius', float(os.environ.get('G2_NATIVE_PROJECTION_GEOMETRY_RADIUS', '0.0')))
                    settings.set('/rtx/externalFrameCounter', settings.get('/rtx/externalFrameCounter') + 1)
                    dispatch()
                    positions = position.get_data().numpy()
                    rgba = colour.get_data().numpy()
                    foregrounds = foreground.get_data().numpy()
                    geometric = {'sampling_radius_px': settings.get('/rtx/pathtracing/aa/filterRadius'),
                                 'coverage_source': 'EmissionAndForegroundMask.alpha',
                                 'samples_per_pixel': settings.get('/rtx/pathtracing/totalSpp'), 'camera_params': serial(params.get_data()),
                                 'annotation_time_s': timeline.get_current_time(), 'annotation_clock': 'Renderer dispatch only; not native mission time',
                                 'alpha_settings': {key: settings.get(key) for key in alpha_settings},
                                 'scope': 'Additional point-sampled geometry diagnostic; paired RGB retains native antialiasing'}
                finally:
                    settings.set('/rtx/pathtracing/aa/filterRadius', prior_radius)
                    settings.set(reset_key, prior_reset)
                    for key, value in prior_alpha.items():
                        settings.set(key, value)
                print(f'Projection AOV view={name} type={type(positions).__name__} shape={getattr(positions,"shape",None)} dtype={getattr(positions,"dtype",None)} params={list(observed)}', flush=True)
                if positions.shape != (height, width, 4):
                    raise ValueError('Native world-position AOV is empty or has different dimensions')
                if foregrounds.shape != positions.shape:
                    raise ValueError('Native foreground mask dimensions differ from world-position AOV')
                for filename, buffer in (('world_positions.npy', positions), ('filtered_world_positions.npy', filtered), ('geometry_rgba.npy', rgba), ('geometry_foreground.npy', foregrounds)):
                    with (directory / f'{filename}.tmp').open('wb') as stream:
                        np.save(stream, buffer, allow_pickle=False)
                    (directory / f'{filename}.tmp').replace(directory / filename)
                metadata = {'frame_sha256': row['frame_sha256'], 'frame': frame, 'renderers': modes,
                            'view_matrix_atol': view_tolerance,
                            'geometry_pass': geometric,
                            'meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage),
                            'usd_projection': [list(x) for x in camera.camera.GetCamera(omni.usd.get_context().get_stage().GetStartTimeCode()).frustum.ComputeProjectionMatrix()],
                            'camera_attributes': {attr.GetName(): serial(attr.Get()) for attr in camera.camera.GetPrim().GetAttributes() if attr.GetName() in UsdGeom.Camera.GetSchemaAttributeNames()},
                            'resolution': [width, height]}
                install(directory / 'camera.json', metadata)
                item = {'directory': directory.name, 'frame_sha256': row['frame_sha256'],
                        'artifacts': {name: digest(directory / name) for name in ('world_positions.npy', 'filtered_world_positions.npy', 'geometry_rgba.npy', 'geometry_foreground.npy', 'camera.json', 'realtime.png', 'pathtraced.png')}}
                install(receipt, item)
                results.append(item)
                print(f'Projection capture complete views={len(results)}/{len(selected)} output={directory}', flush=True)
    finally:
        position.detach(viewport.render_product_path)
        colour.detach(viewport.render_product_path)
        foreground.detach(viewport.render_product_path)
        params.detach(viewport.render_product_path)
        widget.destroy()
        camera.close()
    return {'schema': 'g2_native_projection_result_v1', 'frames': results, 'complete_input': args.probe_items is None,
            'qualified': False, 'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'replicator': rep.__file__}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input-root', 'source-root', 'factory', 'assets', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--probe-items', type=int)
    arguments = parser.parse_args()
    if arguments.probe_items is not None and arguments.probe_items <= 0:
        parser.error('probe-items must be positive')
    run(arguments)
