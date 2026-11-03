"""Run a saved categorical policy in native physics; never replace its tour.

View actions invoke the same bounded transport controller for every planner.
Capture and return remain explicit policy decisions. No nominal atlas mask is
used to credit native-flight coverage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import shutil
import random


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_public_prior(atlas, image_config, path):
    """Bind the declared shared estimate; no prior bitmap credits either ledger."""
    import numpy as np
    if image_config['prior_kind'] == 'upper_bound_only':
        if path is not None: raise ValueError('Upper-bound prior must not bind a nominal artifact')
        return None
    if image_config['prior_kind'] != 'declared_nominal_estimate' or path is None:
        raise ValueError('Declared nominal prior requires its public artifact')
    digest = sha(path)
    if digest != image_config['prior_sha256']: raise ValueError('Public prior hash differs from image config')
    prior = json.loads(Path(path).read_text())
    if prior.get('schema') != 'nominal-public-image-planning-prior-v1': raise ValueError('Unknown public prior schema')
    if prior.get('planning_only') is not True or prior.get('supplies_ledger_credit') is not False or prior.get('uses_other_conditions') is not False:
        raise ValueError('Public prior must be nominal planning evidence only')
    if prior.get('component_ids') != list(atlas.component_ids): raise ValueError('Public prior component order mismatch')
    ids = prior.get('view_ids')
    if not isinstance(ids, list) or any(type(v) is not int for v in ids) or ids != list(range(atlas.n_views)):
        raise ValueError('Public prior view order mismatch')
    matrix = np.asarray(prior['predicted_acceptance_fraction'], dtype=np.float64)
    copied = np.asarray(image_config['unobserved_quality_prior'], dtype=np.float64)
    if matrix.shape != (atlas.n_views, atlas.n_groups) or not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)) or not np.array_equal(matrix, copied):
        raise ValueError('Public prior matrix differs from image config')
    hashes = prior.get('source_hashes', {})
    if hashes.get('atlas_sha256') != sha(atlas.path/'atlas.npz') or hashes.get('atlas_config_sha256') != sha(atlas.path/'config.json'):
        raise ValueError('Public prior atlas/config mismatch')
    return digest


def validate_checkpoint(saved, *, task_kind, controller, atlas, observation_version,
                        image_config_sha256=None, assessment_bindings=None, public_prior_sha256=None):
    if saved.get('atlas_sha256') != sha(atlas.path/'atlas.npz'):
        raise ValueError('Checkpoint atlas differs from native mission atlas')
    if task_kind == 'image':
        if saved.get('config_sha256') != sha(atlas.path/'config.json'):
            raise ValueError('Checkpoint atlas config hash differs from native mission')
        if saved.get('image_config_sha256') != image_config_sha256:
            raise ValueError('Checkpoint image task configuration differs from native mission')
        if saved.get('assessment_bindings') != assessment_bindings:
            raise ValueError('Checkpoint assessor source/config bindings differ from native mission')
        if 'public_prior_sha256' not in saved or saved['public_prior_sha256'] != public_prior_sha256:
            raise ValueError('Checkpoint public prior binding differs from native mission')
        fresh_ppo = saved.get('stage') == 'fresh_on_policy_PPO' and saved.get('update', 0) > 0
    else:
        if saved.get('config') != atlas.config:
            raise ValueError('Checkpoint task configuration differs from native mission')
        fresh_ppo = saved.get('kind') == 'PPO' and saved.get('update', 0) > 0
    if saved.get('observation_version', None if task_kind == 'image' else observation_version) != observation_version:
        raise ValueError('Checkpoint observation feature schema differs from native mission')
    if controller == 'ppo' and not fresh_ppo:
        raise ValueError('PPO label requires checkpoint with fresh PPO updates')


def validate_image_inference_sources(saved, task, campaign, policy, loader):
    """Bind actual imported inference modules, not just files beside the runner."""
    import inspect
    expected = {name: Path(task)/(name+'.py') for name in
                ('environment', 'geometry', 'policy', 'image_environment', 'image_policy', 'image_ablation')}
    expected['contracts'] = Path(campaign)/'contracts.py'
    records = []
    for name, path in expected.items():
        module = sys.modules.get(name)
        actual = Path(getattr(module, '__file__', '')).resolve()
        if actual != path.resolve(): raise ValueError('Imported inference source path differs: '+name)
        digest = sha(actual)
        if saved.get('source_hashes', {}).get(path.name) != digest:
            raise ValueError('Checkpoint inference source differs: '+path.name)
        records.append({'module': name, 'path': actual.as_posix(), 'sha256': digest})
    model_source = Path(inspect.getsourcefile(type(policy))).resolve()
    loader_source = Path(inspect.getsourcefile(loader)).resolve()
    if model_source != expected['image_policy'].resolve() or loader_source != model_source:
        raise ValueError('Actual policy class or loader source differs from frozen image policy')
    return {'modules': records, 'model_class': type(policy).__qualname__,
            'model_source': model_source.as_posix(), 'loader_source': loader_source.as_posix(),
            'checkpoint_architecture': saved['architecture'], 'loaded_architecture': policy.architecture()}


def initial_home_position(atlas, start_view, explicit_home=None):
    import numpy as np
    if not 0 <= start_view < atlas.n_views: raise ValueError('Invalid start view')
    home = atlas.positions[start_view].copy() if explicit_home is None else np.asarray(explicit_home, dtype=float)
    if home.shape != (3,) or not np.isfinite(home).all(): raise ValueError('Initial home must be three finite coordinates')
    if explicit_home is not None and np.linalg.norm(home-atlas.center) < float(atlas.radius)-1e-6:
        raise ValueError('Explicit home lies inside the declared safe planning shell')
    return home.copy()


def main():
    parser = argparse.ArgumentParser()
    for name in ('source', 'scene', 'spec', 'atlas', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--controller', choices=['ppo', 'starting_policy', 'scripted'], required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--action-selection', choices=['argmax', 'sample'], default='argmax')
    parser.add_argument('--start-view', type=int, default=0)
    parser.add_argument('--initial-home', type=float, nargs=3, help='Exact declared development home coordinates; start-view still selects initial physical aim')
    parser.add_argument('--scenario', default='nominal-development')
    parser.add_argument('--seed', type=int, default=20261016)
    parser.add_argument('--action-seed', type=int)
    parser.add_argument('--initial-known-fraction', type=float, default=0.)
    parser.add_argument('--initial-coverage', help='Exact declared development reset bitmap NPZ; key initial_seen')
    parser.add_argument('--wall-limit-s', type=float, default=3600.)
    parser.add_argument('--quality-config', required=True)
    parser.add_argument('--lighting-config')
    parser.add_argument('--assessment-version', choices=['v1','v2'], default='v1')
    parser.add_argument('--quality-v2-config')
    parser.add_argument('--task-kind', choices=['geometry','image'], default='geometry')
    parser.add_argument('--image-config')
    parser.add_argument('--public-prior')
    parser.add_argument('--feedback-mode', choices=['enabled', 'local_quality_history_hidden'], default='enabled')
    parser.add_argument('--scripted-strategy', choices=['greedy', 'global_reference', 'global_reference_guarded'], default='greedy')
    parser.add_argument('--aa-mode', type=int, choices=[0,1,2,3,4])
    parser.add_argument('--acquisition-steps', type=int, default=1)
    parser.add_argument('--depth-storage', choices=['npz','delta_byte_zlib_v1'], default='npz')
    parser.add_argument('--semantic-model', choices=['disabled', 'legacy', 'gn', 'adapted'], default='disabled')
    parser.add_argument('--semantic-device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--semantic-root')
    parser.add_argument('--perception-root')
    args = parser.parse_args()
    if args.semantic_model != 'disabled' and (args.task_kind != 'image' or args.controller == 'scripted' or args.feedback_mode != 'enabled' or not args.semantic_root or not args.perception_root):
        parser.error('Semantic feedback requires learned image control, enabled feedback and explicit adapter roots')
    if args.controller != 'scripted' and not args.checkpoint:
        parser.error('A saved checkpoint is required for policy control')
    if args.assessment_version == 'v2' and not args.quality_v2_config:
        parser.error('V2 requires an explicit frozen --quality-v2-config')
    if args.task_kind == 'image' and not args.image_config:
        parser.error('Image task requires an explicit frozen --image-config')
    if args.task_kind == 'image' and args.assessment_version != 'v2':
        parser.error('Integrated image task requires the declared depth-supported v2 assessment')
    if args.task_kind == 'image' and (args.aa_mode != 4 or args.acquisition_steps != 4):
        parser.error('Image task requires frozen DLAA4 and four acquisition steps of four subframes')
    if args.feedback_mode != 'enabled' and (args.task_kind != 'image' or args.controller == 'scripted'):
        parser.error('Partial quality-history ablation requires a learned image policy')
    if args.scripted_strategy != 'greedy' and args.controller != 'scripted':
        parser.error('Global route reference is a scripted comparator only; learned action order is unchanged')
    if args.scripted_strategy == 'global_reference_guarded' and args.task_kind != 'image':
        parser.error('Guarded global reference requires the declared image task')
    if args.acquisition_steps < 1: parser.error('Acquisition steps must be positive')
    if not 0 <= args.initial_known_fraction <= .1:
        parser.error('Prior known area must be between zero and ten percent')
    if args.public_prior and args.task_kind != 'image': parser.error('Public image prior is image-task only')
    for name in ('source', 'scene', 'spec', 'atlas', 'output', 'checkpoint', 'quality_config', 'lighting_config', 'quality_v2_config', 'image_config', 'public_prior', 'initial_coverage'):
        value = getattr(args, name)
        if value is not None: setattr(args, name, str(Path(value).resolve()))
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    source = Path(args.source).resolve(); task = Path(__file__).resolve().parents[1]/'task'
    sys.path.insert(0, str(source)); sys.path.insert(0, str(task))
    campaign = task.parent
    sys.path.insert(0, str(campaign.parent))
    snapshot = out/'source-snapshot'; snapshot.mkdir()
    files = [Path(__file__), Path(__file__).with_name('control.py'), Path(__file__).with_name('native_plant.py')]
    files += [task/name for name in ('environment.py', 'geometry.py', 'policy.py')]
    files += [Path(__file__).with_name('live_capture.py'), campaign/'contracts.py', campaign/'feedback/quality.py', Path(args.quality_config)]
    if args.assessment_version == 'v2': files += [campaign/'feedback/quality_v2.py', Path(args.quality_v2_config)]
    if args.lighting_config: files += [Path(args.lighting_config)]
    if args.task_kind == 'image': files += [task/'image_environment.py', task/'image_policy.py', task/'image_ablation.py', Path(args.image_config)]
    if args.public_prior: files += [Path(args.public_prior)]
    if args.initial_coverage: files += [Path(args.initial_coverage)]
    if args.depth_storage != 'npz': files += [campaign/'depth_storage.py']
    if args.scripted_strategy in ('global_reference', 'global_reference_guarded'): files += [task/'global_reference.py']
    files += [source/name for name in ('native_scene.py', 'native_physics.py', 'cuda_geometry.py', 'contact_tensor.py', 'mission_core.py')]
    if args.semantic_model != 'disabled':
        files += [Path(__file__).with_name('native_semantic_hook.py'), Path(args.semantic_root)/'semantic_adapter.py', Path(args.perception_root)/'rgb_adapter.py']
    manifest = []
    for file in files:
        shutil.copy2(file, snapshot/file.name)
        if file.is_relative_to(campaign): relative = Path('campaign')/file.relative_to(campaign)
        elif file.is_relative_to(source): relative = Path('source')/file.relative_to(source)
        else: relative = Path('config')/file.name
        packaged = snapshot/relative; packaged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, packaged)
        manifest.append({'name': file.name, 'path': relative.as_posix(), 'sha256': sha(file)})
    if args.checkpoint:
        shutil.copy2(args.checkpoint, snapshot/'executed-checkpoint.pt')
    (snapshot/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (out/'arguments.json').write_text(json.dumps(vars(args), indent=2))
    checkpoint_hash = sha(args.checkpoint) if args.checkpoint else None
    begin = time.monotonic(); trace = []; decisions = []; captures = []; coverage = []
    failed = True; error = None; plant = None; state = None; capture_masks = []; public_prior_hash = None
    policy_source_binding = None
    semantic_hook = None
    controller_wall_s = 0.0
    accepted_masks = []; uncertain_masks = []; rejected_masks = []
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'multi_gpu': False})
    try:
        import numpy as np
        import torch
        from native_plant import NativePlant
        from control import shell_route, rotation, pointing
        from environment import Atlas
        if args.task_kind == 'image':
            from image_environment import ImageTaskState as TaskState, image_reference_action as reference_action
            from image_policy import load_policy
            from image_ablation import partial_quality_history, ABLATION_VERSION
        else:
            from environment import TaskState, reference_action
            from policy import load_policy
        reference_binding = None
        if args.scripted_strategy == 'global_reference':
            from global_reference import global_reference_action as reference_action, REFERENCE_VERSION
            reference_binding = {'version': REFERENCE_VERSION, 'source_sha256': sha(task/'global_reference.py')}
        elif args.scripted_strategy == 'global_reference_guarded':
            from global_reference import guarded_global_reference_action as reference_action, GUARDED_REFERENCE_VERSION
            reference_binding = {'version': GUARDED_REFERENCE_VERSION, 'source_sha256': sha(task/'global_reference.py')}
        reference_wall_s = 0.
        from geometry import visibility_mask
        from live_capture import LiveCapture
        from campaign.feedback.quality import assess_capture
        if args.assessment_version == 'v2':
            from campaign.feedback.quality_v2 import assess_capture_v2 as assess_capture
        quality_config = json.loads(Path(args.quality_config).read_text())
        assessment_bindings = {'v1_source_sha256': sha(campaign/'feedback/quality.py'),
            'v1_config_sha256': sha(args.quality_config)}
        if args.assessment_version == 'v2':
            assessment_bindings.update(v2_source_sha256=sha(campaign/'feedback/quality_v2.py'),
                                       v2_config_sha256=sha(args.quality_v2_config))
        atlas = Atlas(args.atlas); cfg = atlas.config['flight']
        # Camera scoring must use the same physical optics as the native scene.
        import yaml
        sensor_spec = yaml.safe_load(Path(args.spec).read_text())['camera']
        sensor_intrinsics = sensor_spec['intrinsics_pixels']
        expected_camera = {'fx': sensor_intrinsics[0][0], 'fy': sensor_intrinsics[1][1],
                           'width': sensor_spec['resolution_pixels'][0], 'height': sensor_spec['resolution_pixels'][1]}
        if any(not np.isclose(atlas.meta['camera'][key], value, rtol=0, atol=1e-9)
               for key, value in expected_camera.items()):
            raise ValueError('Atlas scoring optics differ from the physical camera specification')
        expected_mount = next(m for m in sensor_spec['mounts'] if m['name'] == 'PortNavigation')
        for key in ('camera_to_body_rotation', 'position_body_m'):
            if not np.allclose(atlas.meta['camera_mount'][key], expected_mount[key], rtol=0, atol=1e-9):
                raise ValueError('Atlas camera mount differs from the physical camera specification')
        home = initial_home_position(atlas, args.start_view, args.initial_home)
        rng = np.random.default_rng(args.seed)
        initial = (rng.random(len(atlas.points)) < args.initial_known_fraction) & atlas.external
        if args.initial_coverage:
            with np.load(args.initial_coverage, allow_pickle=False) as reset_file:
                initial = reset_file['initial_seen'].copy()
            if initial.dtype != np.bool_ or initial.shape != atlas.external.shape or np.any(initial & ~atlas.external):
                raise ValueError('Explicit initial coverage must be an exterior-only boolean sample bitmap')
        image_config = json.loads(Path(args.image_config).read_text()) if args.image_config else None
        if args.task_kind == 'image': public_prior_hash = validate_public_prior(atlas, image_config, args.public_prior)
        state = (TaskState(atlas, home, initial, image_config=image_config) if args.task_kind == 'image'
                 else TaskState(atlas, home, initial))
        policy = None
        action_seed = args.seed if args.action_seed is None else args.action_seed
        action_rng = random.Random(action_seed)
        if args.controller != 'scripted':
            saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            validate_checkpoint(saved, task_kind=args.task_kind, controller=args.controller, atlas=atlas,
                observation_version=state.observation_version,
                image_config_sha256=sha(args.image_config) if args.image_config else None,
                assessment_bindings=assessment_bindings, public_prior_sha256=public_prior_hash)
            if args.task_kind == 'image':
                inference_sources = [task/name for name in ('environment.py', 'geometry.py', 'policy.py',
                    'image_environment.py', 'image_policy.py', 'image_ablation.py')] + [campaign/'contracts.py']
                for inference_source in inference_sources:
                    if saved.get('source_hashes', {}).get(inference_source.name) != sha(inference_source):
                        raise ValueError('Checkpoint inference source differs: '+inference_source.name)
            policy = load_policy(args.checkpoint, device='cpu'); policy.eval()
            if args.task_kind == 'image':
                policy_source_binding = validate_image_inference_sources(saved, task, campaign, policy, load_policy)
        if args.semantic_model != 'disabled':
            from native_semantic_hook import NativeSemanticHook
            semantic_hook = NativeSemanticHook(state, out, args.semantic_root, args.perception_root, args.semantic_model, args.semantic_device)
        plant = NativePlant(app, out, args.scene, args.spec, home, atlas.aims[args.start_view],
                            minimum_clearance=cfg['clearance_m'], cruise=cfg['cruise_mps'],
                            acceleration=cfg['max_acceleration_mps2'])
        if atlas.radius < plant.safe_radius+.3:
            raise RuntimeError('Atlas shell does not contain actual probe clearance margin')
        lighting_config = json.loads(Path(args.lighting_config).read_text()) if args.lighting_config else 'fixed_2k'
        camera = LiveCapture(plant, out/'live-rgb', lighting=lighting_config,
                             aa_mode=args.aa_mode, acquisition_steps=args.acquisition_steps,
                             depth_storage=args.depth_storage)
        assessment_dir = out/'assessments'; assessment_dir.mkdir()
        initial_row = plant.state(); trace.append(initial_row)
        initial_row['phase'] = 'initial'
        state.sync(initial_row['actual_position_m'], initial_row['velocity_m_s'], plant.time)
        if semantic_hook: semantic_hook.state.sync(initial_row['actual_position_m'], initial_row['velocity_m_s'], plant.time)
        last_aim = atlas.aims[args.start_view].copy()
        phase = 'initial'

        def sync_readiness():
            if args.task_kind != 'image' or state.last_view < 0:
                return None
            # Recompute against the selected target: the preceding transport
            # trace can refer to a different aim after an arrival action.
            row = plant.state()
            desired = rotation(pointing(np.asarray(row['actual_position_m']),
                                        atlas.aims[state.last_view], plant.camera_to_body))
            actual = rotation(row['actual_quaternion_wxyz'])
            angle = float(np.arccos(np.clip((np.trace(desired @ actual.T)-1)/2, -1, 1)))
            if semantic_hook:
                semantic_hook.state.sync_capture_readiness(state.last_view, angle, float(np.linalg.norm(row['omega_world_rad_s'])))
            return state.sync_capture_readiness(state.last_view, angle,
                float(np.linalg.norm(row['omega_world_rad_s'])))

        def record_coverage():
            coverage.append({'t_s': plant.time, 'covered_area_m2': state.summary()['covered_area_m2'],
                             'accepted_area_m2': state.summary()['accepted_area_m2']})

        def sync_step(goal, aim):
            if time.monotonic()-begin > args.wall_limit_s: raise TimeoutError('wall_time_limit')
            if plant.time >= cfg['max_time_s']: raise TimeoutError('mission_time_limit')
            row = plant.step(goal, aim); trace.append(row)
            row['phase'] = phase
            stream.write(json.dumps(row)+'\n')
            state.sync(row['actual_position_m'], row['velocity_m_s'], plant.time)
            if semantic_hook: semantic_hook.state.sync(row['actual_position_m'], row['velocity_m_s'], plant.time)
            if row['hard_events']: raise RuntimeError('Native safety event: '+str(row['hard_events']))
            if len(trace) % 100 == 0:
                stream.flush()
                (out/'progress.json').write_text(json.dumps({'wall_s': time.monotonic()-begin,
                    'native_steps': len(trace)-1, **state.summary()}))
            return row

        def travel(goal, aim, tolerance, speed):
            route = shell_route(state.position, goal, plant.center, plant.safe_radius)
            for i, waypoint in enumerate(route):
                final = i == len(route)-1
                # Intermediate points are transport only. No view/capture
                # decisions or inspection credits happen along this path.
                for _ in range(int(cfg['max_time_s']/plant.dt)):
                    distance = np.linalg.norm(state.position-waypoint)
                    if distance < (tolerance if final else .5) and (not final or np.linalg.norm(state.velocity) <= speed):
                        break
                    sync_step(waypoint, aim)

        def raycast(origins, directions):
            d, f, _ = plant.geometry.rays(torch.as_tensor(np.array(origins), device='cuda', dtype=torch.float32),
                                         torch.as_tensor(np.array(directions), device='cuda', dtype=torch.float32))
            return d.cpu().numpy(), f.cpu().numpy()

        def do_capture():
            nonlocal last_aim
            if state.last_view < 0:
                for _ in range(round(cfg['capture_dwell_s']/plant.dt)): sync_step(state.position, last_aim)
                return {'intervention_reason': 'capture before viewpoint arrival; no area credited', 'new_samples': 0}
            goal = atlas.positions[state.last_view]; aim = atlas.aims[state.last_view]
            stable_since = None; qualified = None; dwell_start = None
            while True:
                row = sync_step(goal, aim)
                stable = (np.linalg.norm(state.position-goal) <= min(.05, cfg['capture_position_tolerance_m'])
                          and np.linalg.norm(state.velocity) <= min(.003, cfg['capture_speed_max_mps'])
                          and row['pointing_error_rad'] <= .003
                          and np.linalg.norm(row['omega_world_rad_s']) <= .003)
                if not stable:
                    stable_since = None; qualified = None
                    continue
                if stable_since is None: stable_since = plant.time; dwell_start = plant.time
                camera_position, _, _ = plant.camera_pose()
                camera_rotation = rotation(row['actual_quaternion_wxyz']) @ plant.camera_to_body
                actual_mask = visibility_mask(atlas.points, atlas.normals, camera_position, camera_rotation,
                                               atlas.meta['camera'], atlas.config['view_quality'], raycast) & atlas.external
                qualified = actual_mask if qualified is None else qualified & actual_mask
                if plant.time-stable_since >= cfg['capture_dwell_s']-1e-7: break
            # Qualified is the intersection of actual native camera ray tests
            # over every stable dwell substep, never a cached viewpoint mask.
            # Synchronous actual-pose image acquisition and assessment happen
            # before any ledger commit or subsequent policy decision. Errors
            # propagate to the retained failure result; no fallback credit.
            capture_id = len(captures)
            capture_readiness = sync_readiness()
            rgb, frame = camera.capture(capture_id=capture_id, view_id=state.last_view,
                                       assessment_version=args.assessment_version,
                                       assessor_uses_depth=args.assessment_version == 'v2')
            depth_kwargs = {}
            if args.assessment_version == 'v2':
                if args.depth_storage == 'npz':
                    assessment_depth = np.load(out/'live-rgb'/frame['depth'])['depth_m']
                else:
                    from campaign.depth_storage import load_depth
                    assessment_depth = load_depth(out/'live-rgb'/frame['depth'])
                depth_kwargs = {'depth_image_plane_m': assessment_depth,
                                'depth_source_sha256': frame['depth_sha256'],
                                'config_v2': json.loads(Path(args.quality_v2_config).read_text())}
            assessment = assess_capture(rgb, camera_position_m=frame['camera_position_m'],
                camera_rotation=frame['camera_to_world_rotation'], intrinsics=frame['intrinsics'],
                sample_positions_m=atlas.points, sample_normals=atlas.normals,
                sample_groups=atlas.sample_groups, sample_weights_m2=atlas.sample_weights,
                geometric_eligible=qualified, component_ids=[c['id'] for c in atlas.meta['components']],
                capture_id=capture_id, t_s=plant.time, view_id=state.last_view,
                source_png_sha256=frame['image_sha256'], config=quality_config, **depth_kwargs)
            assessment.validate(qualified)
            provenance = {'source': 'native_live_rgb', 'image_sha256': frame['image_sha256'],
                'frame_id': f'live-rgb/{frame["capture_index"]:06d}', 'mission_time_s': plant.time,
                'camera_position_m': frame['camera_position_m'],
                'camera_rotation': frame['camera_to_world_rotation'],
                'assessment_version': assessment.diagnostics.get('schema', 'frozen-image-quality-v1')}
            np.savez_compressed(assessment_dir/f'{capture_id:06d}.npz', geometric_eligible=qualified,
                accepted=assessment.accepted, uncertain=assessment.uncertain, rejected=assessment.rejected,
                quality=assessment.quality, reason_codes=assessment.reason_codes)
            (assessment_dir/f'{capture_id:06d}.json').write_text(json.dumps({
                'provenance': provenance, 'diagnostics': assessment.diagnostics,
                'last_readiness': capture_readiness}, indent=2))
            semantic_receipt = (semantic_hook.capture(state, qualified, assessment, provenance, rgb, frame)
                                if semantic_hook else None)
            receipt = state.capture_feedback(qualified, assessment, provenance)
            result = {**receipt['geometric'], 'feedback_receipt': receipt, 'semantic_feedback': semantic_receipt}
            capture_masks.append(qualified.copy())
            accepted_masks.append(assessment.accepted.copy()); uncertain_masks.append(assessment.uncertain.copy())
            rejected_masks.append(assessment.rejected.copy())
            result.update(t_s=plant.time, dwell_start_s=dwell_start, view=state.last_view,
                          last_readiness=capture_readiness,
                          actual_camera_position_m=camera_position.tolist(),
                          actual_camera_rotation=camera_rotation.tolist(),
                          settling_position_tolerance_m=min(.05, cfg['capture_position_tolerance_m']),
                          settling_pointing_tolerance_rad=.003,
                          qualification='Actual native dwell intersection, followed synchronously by mounted live RGB assessment',
                          image='live-rgb/'+frame['image'], image_sha256=frame['image_sha256'])
            captures.append(result); record_coverage()
            (out/'captures.json').write_text(json.dumps(captures))
            return result

        record_coverage()
        with (out/'physical-trace.jsonl').open('w') as stream:
            stream.write(json.dumps(initial_row)+'\n')
            while not state.terminated:
                if state.decisions >= cfg['max_decisions']: raise TimeoutError('decision_budget')
                last_readiness = sync_readiness()
                controller_begin = time.monotonic()
                raw_obs = (semantic_hook.state.observation() if semantic_hook else state.observation())
                obs = (partial_quality_history(raw_obs, n_views=atlas.n_views, n_groups=atlas.n_groups,
                        observation_version=state.observation_version)
                       if args.feedback_mode == 'local_quality_history_hidden' else raw_obs.copy())
                if policy is None:
                    previous_plan = getattr(state, '_global_reference_plan', None)
                    reference_begin = time.monotonic()
                    proposal = reference_action(state); probabilities = None; uniform_draw = None
                    decision_reference_wall_s = time.monotonic()-reference_begin
                    reference_wall_s += decision_reference_wall_s
                    current_plan = getattr(state, '_global_reference_plan', None)
                    reference_plan = current_plan['report'] if current_plan is not None and current_plan is not previous_plan else None
                else:
                    with torch.no_grad():
                        distribution, _ = policy.distribution(torch.as_tensor(obs)[None])
                        probabilities = distribution.probs[0].cpu().numpy()
                        uniform_draw = action_rng.random() if args.action_selection == 'sample' else None
                        proposal = (int(probabilities.argmax()) if uniform_draw is None else
                                    min(len(probabilities)-1, int(np.searchsorted(np.cumsum(probabilities.astype(float)), uniform_draw))))
                decision_controller_wall_s = time.monotonic()-controller_begin
                decision = {'t_s': plant.time, 'proposed_action': state.action_name(proposal),
                            'executed_action': state.action_name(proposal), 'proposed_action_index': proposal,
                            'executed_action_index': proposal, 'intervention_reason': None,
                            'observation': obs.tolist(), 'checkpoint_sha256': checkpoint_hash,
                            'raw_observation': raw_obs.tolist(), 'feedback_mode': args.feedback_mode,
                            'semantic_feedback_binding': semantic_hook.binding if semantic_hook else None,
                            'historical_quality_observation': state.observation().tolist() if semantic_hook else None,
                            'feedback_ablation': ({'version': ABLATION_VERSION, 'source_sha256': sha(task/'image_ablation.py')}
                                                  if args.feedback_mode != 'enabled' else None),
                            'observation_transform_version': ABLATION_VERSION if args.feedback_mode != 'enabled' else None,
                            'observation_transform_source_sha256': sha(task/'image_ablation.py') if args.feedback_mode != 'enabled' else None,
                            'last_readiness': last_readiness,
                            'feedback_observation': state.feedback_observation().tolist(),
                            'policy_consumes_rgb_feedback': args.task_kind == 'image' and policy is not None,
                            'controller_consumes_image_feedback': args.task_kind == 'image',
                            'action_selection': args.action_selection if policy is not None else 'scripted',
                            'uniform_draw': uniform_draw,
                            'probabilities': None if probabilities is None else probabilities.tolist()}
                if policy is None:
                    decision.update(scripted_strategy=args.scripted_strategy, reference_binding=reference_binding,
                                    reference_computation_wall_s=decision_reference_wall_s, reference_plan=reference_plan)
                decision['controller_computation_wall_s'] = decision_controller_wall_s
                controller_wall_s += decision_controller_wall_s
                decisions.append(decision); state.decisions += 1
                if semantic_hook: semantic_hook.state.decisions += 1
                (out/'decisions.json').write_text(json.dumps(decisions))
                if proposal < atlas.n_views:
                    phase = 'travel'
                    last_aim = atlas.aims[proposal]
                    travel(atlas.positions[proposal], last_aim, cfg['capture_position_tolerance_m'], cfg['capture_speed_max_mps'])
                    state.arrive(proposal)
                    if semantic_hook: semantic_hook.state.arrive(proposal)
                elif proposal == state.capture_action:
                    phase = 'capture'
                    info = do_capture(); decision['intervention_reason'] = info.get('intervention_reason')
                elif proposal == state.return_action:
                    phase = 'return'
                    travel(state.home, last_aim, cfg['home_radius_m'], cfg['home_speed_max_mps'])
                    state.finish_return()
                    if semantic_hook: semantic_hook.state.finish_return()
                else: raise ValueError('Checkpoint proposed unknown action')
                decision['end_t_s'] = plant.time
        failed = not state.success
    except BaseException as exc:
        error = {'error': str(exc), 'traceback': traceback.format_exc()}
        (out/'failure.json').write_text(json.dumps(error, indent=2))
        if state is not None:
            state.reason = str(exc); state.truncated = isinstance(exc, TimeoutError); state.success = False
    finally:
        (out/'physical-trace.json').write_text(json.dumps(trace))
        (out/'decisions.json').write_text(json.dumps(decisions))
        (out/'captures.json').write_text(json.dumps(captures))
        if state is not None:
            if not coverage or state.t_s > coverage[-1]['t_s']:
                coverage.append({'t_s': state.t_s, 'covered_area_m2': state.summary()['covered_area_m2']})
            (out/'coverage.json').write_text(json.dumps(coverage))
            np.savez_compressed(out/'coverage-samples.npz', initial_seen=state.initial_seen, final_seen=state.seen,
                                initial_accepted_seen=state.initial_accepted_seen,
                                capture_masks=np.asarray(capture_masks, dtype=bool),
                                final_accepted_seen=state.accepted_seen,
                                accepted_masks=np.asarray(accepted_masks, dtype=bool),
                                uncertain_masks=np.asarray(uncertain_masks, dtype=bool),
                                rejected_masks=np.asarray(rejected_masks, dtype=bool),
                                sample_weights=state.atlas.sample_weights, sample_groups=state.atlas.sample_groups)
            result = {**state.summary(), 'semantic_controller_result': semantic_hook.finish() if semantic_hook else None,
                      'controller': args.controller, 'checkpoint_sha256': checkpoint_hash,
                      'policy_source_binding': policy_source_binding,
                      'wall_s': time.monotonic()-begin, 'error': error,
                      'task_kind': args.task_kind,
                      'initial_coverage_sha256': sha(args.initial_coverage) if args.initial_coverage else None,
                      'initial_home_m': state.home.tolist(),
                      'scripted_strategy': args.scripted_strategy if args.controller == 'scripted' else None,
                      'reference_binding': reference_binding, 'reference_computation_wall_s': reference_wall_s,
                      'capture_protocol': {'aa_mode_requested': args.aa_mode, 'acquisition_render_steps': args.acquisition_steps, 'rt_subframes': 4},
                      'feedback_mode': args.feedback_mode,
                      'feedback_ablation': ({'version': ABLATION_VERSION, 'source_sha256': sha(task/'image_ablation.py')}
                                            if args.feedback_mode != 'enabled' else None),
                      'observation_transform_version': ABLATION_VERSION if args.feedback_mode != 'enabled' else None,
                      'observation_transform_source_sha256': sha(task/'image_ablation.py') if args.feedback_mode != 'enabled' else None,
                      'image_config_sha256': sha(args.image_config) if args.image_config else None,
                      'public_prior_sha256': public_prior_hash,
                      'depth_storage': args.depth_storage,
                      'depth_storage_source_sha256': sha(campaign/'depth_storage.py') if args.depth_storage != 'npz' else None,
                      'assessment_bindings': assessment_bindings,
                      'policy_consumes_rgb_feedback': args.task_kind == 'image' and policy is not None,
                      'controller_consumes_image_feedback': args.task_kind == 'image',
                      'assessment_version': args.assessment_version,
                      'assessor_uses_simulator_depth': args.assessment_version == 'v2',
                      'completion_scope': ('Both geometric and accepted image-proxy targets plus safe return' if args.task_kind == 'image'
                                           else 'Geometry navigation completion only; accepted image targets not yet frozen'),
                      'native': None if plant is None else plant.metadata()}
            result['controller_computation_wall_s'] = controller_wall_s
            result['controller_computation_scope'] = 'Observation construction, optional local-history transform and controller selection through proposed action; includes script plan bookkeeping. Excludes readiness sync, logging, physics, RGB acquisition and assessment. Total sums recorded decisions only; not added to simulated mission time.'
            (out/'mission-result.json').write_text(json.dumps(result, indent=2))
            components = [dict(id=c['id'], label=c['id'].replace('_', ' ').title(),
                               external_area_m2=c['external_area_m2'], target_fraction=c['target_fraction'],
                               scope='Declared exterior mesh group; finite area sample. '+state.atlas.meta['denominator_method'])
                          for c in state.atlas.meta['components']]
            safe_return = bool(state.terminated and state.summary()['home_error_m'] <= cfg['home_radius_m']
                               and state.summary()['speed_mps'] <= cfg['home_speed_max_mps'] and error is None)
            metadata = {'title': 'Full-JWST inspection and return', 'scenario': args.scenario,
                        'scripted_strategy': args.scripted_strategy if args.controller == 'scripted' else None,
                        'reference_binding': reference_binding,
                        'capture_protocol': {'aa_mode_requested': args.aa_mode, 'acquisition_render_steps': args.acquisition_steps, 'rt_subframes': 4},
                        'feedback_mode': args.feedback_mode,
                        'feedback_ablation': ({'version': ABLATION_VERSION, 'source_sha256': sha(task/'image_ablation.py')}
                                              if args.feedback_mode != 'enabled' else None),
                        'observation_transform_version': ABLATION_VERSION if args.feedback_mode != 'enabled' else None,
                        'observation_transform_source_sha256': sha(task/'image_ablation.py') if args.feedback_mode != 'enabled' else None,
                        'task_kind': args.task_kind, 'image_config_sha256': sha(args.image_config) if args.image_config else None,
                        'initial_coverage_sha256': sha(args.initial_coverage) if args.initial_coverage else None,
                        'initial_home_m': state.home.tolist(),
                        'public_prior_sha256': public_prior_hash,
                        'depth_storage': args.depth_storage,
                        'depth_storage_source_sha256': sha(campaign/'depth_storage.py') if args.depth_storage != 'npz' else None,
                        'assessment_bindings': assessment_bindings,
                        'controller_kind': args.controller, 'dynamics_kind': 'native',
                        'policy_source_binding': policy_source_binding,
                        'checkpoint_sha256': checkpoint_hash, 'components': components,
                        'action_selection': args.action_selection, 'action_seed': action_seed,
                        'coverage_method': 'Separate geometric native-dwell and synchronous live RGB accepted ledgers. Image quality is a conservative evidence proxy, not defect detection.',
                        'home_condition': f"Within {cfg['home_radius_m']} m and at most {cfg['home_speed_max_mps']} m/s",
                        'assumptions': ['Known geometry and ideal simulator navigation state.',
                                        'Bounded ideal force/torque actuation; no flight-readiness claim.',
                                        ('Image controller receives measured assessment history; no hidden lighting or future quality table.' if args.task_kind == 'image'
                                         else 'Old geometry policy does not consume the separately logged image-feedback observation.'),
                                        f'Initial prior known area fraction requested: {args.initial_known_fraction}; retained bitmap records exact area.'],
                        'result': {'status': 'success' if state.success else 'timeout' if state.truncated else 'failure',
                                   'safe_return': safe_return, 'notes': [state.reason or 'incomplete']},
                        'synthetic_fixture': False, 'atlas_sha256': sha(Path(args.atlas)/'atlas.npz'),
                        'config_sha256': sha(Path(args.atlas)/'config.json')}
            (out/'replay-metadata.json').write_text(json.dumps(metadata, indent=2))
        app.close(exit_code=1 if failed else 0)


if __name__ == '__main__': main()
