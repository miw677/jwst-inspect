"""Prepare a shared Group 1 scene smoke run on the workstation. No job submitted."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import yaml


def snapshot_sources(repo, work):
    """Copy the candidate layout into a self-contained, immutable run bundle."""
    source = work / 'source/benchmark'
    for relative in ('src/generation', 'src/validation', 'configs', 'interface'):
        shutil.copytree(repo / 'benchmark' / relative, source / relative,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'sbatch').mkdir(parents=True)
    shutil.copy2(repo / 'benchmark/sbatch/group1_review.sbatch', source / 'sbatch/group1_review.sbatch')
    return source / 'src/generation'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-registry', type=Path, help='Versioned B3 registry bound before launch')
    parser.add_argument('--split-family', help='Registered causal family for this capture')
    parser.add_argument('--inspector-spec', type=Path, help='Opt-in published inspector camera optics; does not implement flight poses or temporal episodes')
    parser.add_argument('--capture-experiment', type=Path, help='Opt-in diagnostic capture settings JSON; defaults remain unchanged')
    parser.add_argument('--attempt', default=None)
    parser.add_argument('--work-root', type=Path, default=Path('/data/scratch') / os.environ['USER'] / 'benchmark' / 'scene_check')
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--profile', choices=('d1-nominal', 'd2-smoke'), default='d1-nominal',
                        help='D2 smoke uses 1080x1080 and per-frame reseeding; it is not a release')
    parser.add_argument('--sun-intensity-scale', type=float, default=1.0,
                        help='D2 lighting probe: scale the Group 1 Sun light in the local overlay only')
    parser.add_argument('--fill-intensity-scale', type=float, default=0.0,
                        help='D2 lighting probe: add opposite-side white fill as a fraction of source Sun intensity')
    parser.add_argument('--output-root', default=None,
                        help='Dataset output root within an allowed run root (BENCHMARK_RUN_ROOTS: private scratch or /data/groups/benchmark/runs); defaults to <work-dir>/outputs.')
    parser.add_argument('--work-dir', default=None,
                        help='Exact bundle directory within an allowed run root (BENCHMARK_RUN_ROOTS); overrides --work-root/--attempt.')
    parser.add_argument('--resolution', default=None, metavar='WIDTHxHEIGHT',
                        help='Explicit render resolution, e.g. 1920x1080. Overrides the profile default. Non-square has never been exercised in this camera path; verify aspect handling before trusting a run that uses it.')
    parser.add_argument('--lighting-scenario', default=None,
                        help='Simple scenario label recorded in the experiment config and provenance')
    parser.add_argument('--capture', choices=('viewport', 'annotator'), default='viewport',
                        help='How the RT/PT pair is captured: per-frame viewport capture, or the persistent RGB annotator')
    parser.add_argument('--seed', type=int, default=50,
                        help='Fixed random seed for controlled D2 comparisons (default: 50)')
    parser.add_argument('--isaac-image', default='/data/shared/containers/isaac-sim-6.0.1.sqsh',
                        help='Immutable Isaac Sim container path, recorded in config and provenance')
    parser.add_argument('--ingestion-only', action='store_true', help='Run live load/semantic comparison then exit before rendering')
    args = parser.parse_args()
    if args.attempt is None:
        args.attempt = 'smoke_01' if args.profile == 'd2-smoke' else 'attempt_04'
    minimum_frames = 30 if args.profile == 'd1-nominal' else 1
    if args.frames < minimum_frames or not args.attempt.replace('_', '').replace('-', '').isalnum():
        parser.error(f'Use at least {minimum_frames} frames and a simple attempt name')
    if not 0 < args.sun_intensity_scale <= 1:
        parser.error('--sun-intensity-scale must be in (0, 1]')
    if not 0 <= args.fill_intensity_scale <= 1:
        parser.error('--fill-intensity-scale must be in [0, 1]')
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.lighting_scenario is not None and not args.lighting_scenario.replace('_', '').replace('-', '').isalnum():
        parser.error('--lighting-scenario must be a simple name')
    image_path = Path(args.isaac_image)
    if not image_path.is_absolute() or image_path.suffix != '.sqsh' or not image_path.is_file():
        parser.error('--isaac-image must name an existing absolute .sqsh file')
    if args.profile != 'd2-smoke' and (args.sun_intensity_scale != 1 or args.fill_intensity_scale != 0):
        parser.error('lighting probes apply only to the D2 smoke profile')
    scenario = args.lighting_scenario or (
        'source_lighting' if args.sun_intensity_scale == 1 and args.fill_intensity_scale == 0 else
        'diagnostic_fill' if args.fill_intensity_scale else 'sun_probe'
    )
    from pxr import Gf, Usd, UsdGeom, UsdLux
    repo = Path(__file__).resolve().parents[3]
    roots_spec = importlib.util.spec_from_file_location('run_roots', Path(__file__).resolve().parent / 'run_roots.py')
    run_roots = importlib.util.module_from_spec(roots_spec)
    roots_spec.loader.exec_module(run_roots)
    work = (Path(args.work_dir) if args.work_dir else args.work_root / args.attempt).resolve()
    output_root = (Path(args.output_root) if args.output_root else work / 'outputs').resolve()
    for label, path in (('Run bundle', work), ('Output root', output_root)):
        problem = run_roots.refusal(path)
        if problem:
            parser.error(f'{label} refused: {problem}')
    release = Path('/data/shared/assets/jwst_inspect_scene_v1_1')
    scene = release / 'jwst_inspect_scene_v1_1.usda'
    contract = release / 'semantic_labels_v1.json'
    if work.exists():
        raise ValueError(f'Refusing to overwrite {work}')
    # Team-readable files; inherited group/ACL ownership must still be checked.
    os.umask(0o002)
    work.mkdir(parents=True, exist_ok=False)
    factory = snapshot_sources(repo, work)
    # Copied checkout files can have restrictive source modes.
    for path in [work, *work.rglob('*')]:
        if path.is_dir(): path.chmod(path.stat().st_mode | 0o770)
        elif path.is_file(): path.chmod(path.stat().st_mode | 0o660)
    adapter_source = factory / 'semantic_contract_adapter.py'
    spec = importlib.util.spec_from_file_location('group1_adapter', adapter_source)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    adapter.SCENE_USD, adapter.LABELS_JSON = str(scene), str(contract)
    adapter.OUTPUT_PATH = str(work / 'semantic_adapter.yaml')
    artifact = adapter.main()
    overlay = work / 'group1_camera.usda'
    stage = Usd.Stage.CreateNew(str(overlay))
    stage.GetRootLayer().subLayerPaths.append(str(scene))
    source_stage = Usd.Stage.Open(str(scene))
    if source_stage is None or not source_stage.GetDefaultPrim():
        raise ValueError('Group 1 scene has no valid default prim')
    stage.SetDefaultPrim(stage.GetPrimAtPath(source_stage.GetDefaultPrim().GetPath()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source_stage))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source_stage))
    camera_path = '/World/CameraRig/Camera'
    if source_stage.GetPrimAtPath('/World/CameraRig'):
        raise ValueError('CameraRig already exists in the source scene')
    UsdGeom.Xform.Define(stage, '/World/CameraRig')
    UsdGeom.Camera.Define(stage, camera_path).ClearXformOpOrder()
    inspector = None
    if args.inspector_spec:
        from inspector_camera_contract import load_contract, apply_camera
        inspector = load_contract(args.inspector_spec, UsdGeom.GetStageMetersPerUnit(stage))
        if args.resolution and args.resolution != 'x'.join(map(str,inspector['resolution'])):
            raise ValueError('Inspector profile requires native specification resolution')
        apply_camera(stage, camera_path, inspector)
        shutil.copy2(args.inspector_spec, work/'inspector_spec.yaml')
        (work/'inspector_camera_mapping.json').write_text(json.dumps(inspector,indent=2))
    sun_path = '/World/Environment/Sun'
    source_sun = UsdLux.DistantLight(source_stage.GetPrimAtPath(sun_path))
    source_sun_intensity = source_sun.GetIntensityAttr().Get() if source_sun else None
    if args.sun_intensity_scale != 1:
        if source_sun_intensity is None or source_sun_intensity <= 0:
            raise ValueError(f'Cannot scale missing/nonpositive Group 1 Sun intensity at {sun_path}')
        sun_override = stage.OverridePrim(sun_path)
        UsdLux.LightAPI(sun_override).GetIntensityAttr().Set(
            float(source_sun_intensity) * args.sun_intensity_scale)
    fill_path = '/World/Environment/D2FillProbe'
    if args.fill_intensity_scale:
        if source_sun_intensity is None or source_sun_intensity <= 0:
            raise ValueError(f'Cannot add fill without a positive Group 1 Sun intensity at {sun_path}')
        sun_orient_ops = [op for op in UsdGeom.Xformable(source_sun.GetPrim()).GetOrderedXformOps()
                          if op.GetOpName() == 'xformOp:orient']
        if len(sun_orient_ops) != 1:
            raise ValueError('Expected one Sun orientation for the opposite-side fill probe')
        fill = UsdLux.DistantLight.Define(stage, fill_path)
        fill.CreateIntensityAttr(float(source_sun_intensity) * args.fill_intensity_scale)
        fill.CreateColorAttr(Gf.Vec3f(1, 1, 1))
        fill.CreateAngleAttr(source_sun.GetAngleAttr().Get())
        UsdGeom.Xformable(fill.GetPrim()).AddOrientOp().Set(
            sun_orient_ops[0].Get() * Gf.Quatf(0, Gf.Vec3f(0, 1, 0)))
    if stage.GetCompositionErrors():
        raise ValueError(str(stage.GetCompositionErrors()))
    stage.GetRootLayer().Save()
    if args.sun_intensity_scale != 1:
        check_stage = Usd.Stage.Open(str(overlay))
        actual_sun = UsdLux.LightAPI(check_stage.GetPrimAtPath(sun_path)).GetIntensityAttr().Get()
        expected_sun = float(source_sun_intensity) * args.sun_intensity_scale
        if actual_sun is None or abs(actual_sun - expected_sun) > max(1e-3, expected_sun * 1e-5):
            raise ValueError(f'Sun override failed: expected {expected_sun}, got {actual_sun}')
    if args.fill_intensity_scale:
        check_stage = Usd.Stage.Open(str(overlay))
        actual_fill = UsdLux.LightAPI(check_stage.GetPrimAtPath(fill_path)).GetIntensityAttr().Get()
        expected_fill = float(source_sun_intensity) * args.fill_intensity_scale
        if actual_fill is None or abs(actual_fill - expected_fill) > max(1e-3, expected_fill * 1e-5):
            raise ValueError(f'Fill override failed: expected {expected_fill}, got {actual_fill}')
    config = yaml.safe_load((factory.parents[1] / 'configs/jwst_advanced_engineering.yaml').read_text())
    config['project']['root'] = str(factory)
    config['scene']['usd'] = str(overlay)
    config['experiment_name'] = (
        'g2_04_2_group1_1080_smoke' if args.profile == 'd2-smoke' else
        'g2_04_1_ingestion' if args.ingestion_only else 'g2_04_1_group1_nominal_30'
    )
    config['ingestion_check'] = {'enabled': True, 'only': args.ingestion_only, 'source_scene': str(scene), 'contract': str(contract)}
    config['camera']['path'] = camera_path
    if args.profile == 'd2-smoke':
        config['camera']['resolution'] = {'width': 1080, 'height': 1080}
        config['randomization']['frame_indexed_reseed'] = True
    config['randomization']['frame_indexed_reseed'] = True
    if args.resolution:
        try:
            width, height = (int(v) for v in args.resolution.lower().split('x'))
        except ValueError:
            raise SystemExit('--resolution must look like 1920x1080, got %r' % args.resolution)
        if width <= 0 or height <= 0:
            raise SystemExit('--resolution must be positive, got %r' % args.resolution)
        config['camera']['resolution'] = {'width': width, 'height': height}
    if inspector:
        config['camera']['resolution'] = dict(zip(('width','height'),inspector['resolution']))
        config['inspector_camera_contract'] = {'mapping':str(work/'inspector_camera_mapping.json'),'spec_sha256':inspector['source_sha256'],'scope':inspector['pose_scope']}
    config['dataset']['frames'] = args.frames
    if args.capture != 'viewport':
        config['renderer']['capture'] = args.capture
    config['randomization']['seed'] = args.seed
    config['randomization']['cameras']['enabled'] = True
    config['randomization']['cameras']['camera']['path'] = camera_path
    config['randomization']['cameras']['target']['prim'] = '/World'
    config['randomization']['materials']['enabled'] = False
    config['randomization']['lights']['enabled'] = False
    config['lighting']['enabled'] = False
    config['semantics'] = artifact['semantics']
    config['semantics']['canonical_colors'] = True
    if args.profile == 'd2-smoke':
        config['semantics']['canonical_colors'] = True
        config['experiment_controller'] = {
            'lighting_scenario': scenario,
            'sun_intensity_scale': args.sun_intensity_scale,
            'fill_intensity_scale': args.fill_intensity_scale,
            'fill_light_kind': 'opposite_distant_light_probe' if args.fill_intensity_scale else 'none',
            'physical_fixture_verified': False,
        }
    config['output'] = {'mode': 'dev', 'root': str(output_root), 'directory': 'output'}
    pinned_contract = work / 'semantic_labels_v1.json'
    shutil.copy2(contract, pinned_contract)
    pinned_materials = work / 'material_library_v1.json'
    shutil.copy2(release / 'material_library_v1.json', pinned_materials)
    config['dataset_contract'] = {
        'scene_version': release.name,
        'scene_sha256': hashlib.sha256(scene.read_bytes()).hexdigest(),
        'semantic_version': json.loads(contract.read_text())['schema_version'],
        'semantic_sha256': hashlib.sha256(contract.read_bytes()).hexdigest(),
        'semantic_contract': str(pinned_contract),
        'source_scene': str(scene),
        'seed_strategy': 'frame_indexed_v1',
        'material_library': str(pinned_materials),
        'material_version': json.loads(pinned_materials.read_text())['schema'],
        'material_sha256': hashlib.sha256(pinned_materials.read_bytes()).hexdigest(),
    }
    config['experiment_name'] = 'scene_check' if args.profile == 'd1-nominal' else 'lighting_check'
    image_stat = image_path.stat()
    config['runtime'] = {'container_image': str(image_path),
                         'container_image_size_bytes': image_stat.st_size,
                         'container_image_mtime_ns': image_stat.st_mtime_ns}
    if args.capture_experiment:
        from factory.capture_diagnostics import validate_options
        config['renderer']['capture_experiment'] = validate_options(json.loads(args.capture_experiment.read_text()))
    if inspector:
        options = config['renderer'].setdefault('capture_experiment', {'enabled':True})
        options['enabled'] = True
        for key,value in inspector['capture_settings'].items():
            if key in options.get('settings',{}) and options['settings'][key] != value:
                raise ValueError('Capture experiment conflicts with inspector specification')
        options.setdefault('settings',{}).update(inspector['capture_settings'])
    if bool(args.split_registry) != bool(args.split_family):
        raise ValueError('Provide both --split-registry and --split-family')
    if args.split_registry:
        from split_registry import bind_config
        bind_config(config, json.loads(args.split_registry.read_text()), args.split_family)
    text = yaml.safe_dump(config, sort_keys=False)
    if '/home/' in text or '/Users/' in text:
        raise ValueError('Config still contains a private path; inspect before launching')
    (work / 'group1_smoke.yaml').write_text(text)
    shutil.copy2(factory.parents[1] / 'sbatch/group1_review.sbatch', work / 'run_shared.sbatch')
    copied = [p for p in (work / 'source').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    copied += [pinned_contract, pinned_materials, overlay, work / 'semantic_adapter.yaml', work / 'group1_smoke.yaml', work / 'run_shared.sbatch']
    if inspector:
        copied += [work/'inspector_spec.yaml',work/'inspector_camera_mapping.json']
    hashes = {str(p.relative_to(work)): hashlib.sha256(p.read_bytes()).hexdigest() for p in copied}
    (work / 'source_hashes.json').write_text(json.dumps(hashes, indent=2))
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    changes = subprocess.check_output(['git', '-C', str(repo), 'status', '--short'], text=True)
    (work / 'provenance.json').write_text(json.dumps({'commit': commit, 'working_tree_changes': changes,
        'profile': args.profile,
        # A run whose resolution is absent from its own record cannot be reproduced
        # from that record.
        'render_resolution': config['camera']['resolution'],
        'lighting_scenario': scenario,
        'seed': config['randomization']['seed'],
        'split_binding': config.get('split_binding'),
        'sun_intensity_scale': args.sun_intensity_scale,
        'fill_intensity_scale': args.fill_intensity_scale,
        'source_sun_intensity': source_sun_intensity,
        'container_image': str(image_path),
        'container_image_size_bytes': image_stat.st_size,
        'container_image_mtime_ns': image_stat.st_mtime_ns,
        'snapshot': str(factory), 'source_hashes': 'source_hashes.json', 'contract': str(contract),
        'contract_sha256': hashlib.sha256(contract.read_bytes()).hexdigest(),
        'note': 'Prepared source snapshot; launcher verifies hashes before generation. D2 smoke is not a release.'}, indent=2))
    print(f'Prepared shared input/source bundle: {work}')
    print('Ask a teammate to confirm read access before handoff; no job submitted.')
    print(f'sbatch --output={work}/slurm-%j.out --error={work}/slurm-%j.out {work}/run_shared.sbatch {work}/group1_smoke.yaml')


if __name__ == '__main__':
    main()
