"""Extend native verification with image reassessment and synchronous ledger replay.

This does not replace the existing independent native-ray/safety audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert sha(Path(__file__).with_name('semantic_replay.py'))=='a7223bfb3536e419282626af1d0baace5434293a7a240ccbe44b76638e2d0af5'
    from semantic_replay import SemanticReplay
    assert Path(sys.modules['semantic_replay'].__file__).resolve()==Path(__file__).with_name('semantic_replay.py').resolve()
    executed_audit_source_sha256 = sha(Path(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from case_guard import validate_case
    validate_case(args.run)
    run = args.run.resolve(); snapshot = run/'source-snapshot'
    manifest = read(snapshot/'manifest.json')
    for item in manifest:
        assert sha(snapshot/item['path']) == item['sha256'], item['path']
        if (snapshot/item['name']).exists():assert sha(snapshot/item['name']) == item['sha256'], item['name']
    # Import the run's immutable package-shaped source, not live development files.
    sys.path.insert(0, str(snapshot))
    sys.path.insert(0, str(snapshot/'campaign/task'))
    from environment import Atlas, TaskState, reference_action
    from policy import load_policy
    from campaign.feedback.quality import assess_capture
    from campaign.native.live_capture import validate_camera_parameters
    from campaign.native.control import rotation
    import torch
    torch.set_num_threads(2)
    arguments = read(run/'arguments.json'); metadata = read(run/'replay-metadata.json')
    result = read(run/'mission-result.json')
    image_task = arguments.get('task_kind', 'geometry') == 'image'
    image_config = None
    if image_task:
        assert arguments['assessment_version'] == 'v2'
        sys.path.append(str(Path(__file__).resolve().parents[1]/'task'))
        from audit_native_original import audit_capture_readiness, compare_readiness, audit_public_prior, audit_initial_coverage, audit_initial_home
        import audit_native_original as audit_native
        assert Path(audit_native.__file__).resolve()==Path(__file__).with_name('audit_native_original.py').resolve()
        assert sha(Path(audit_native.__file__))=='19562bc3d1676432b46869615bb7771d6d213a153f4711661df5695967b9839b'
        native_audit_source_sha256=sha(Path(audit_native.__file__))
        from image_environment import ImageTaskState as TaskState, image_reference_action as reference_action
        from image_policy import load_policy
        config_entry = next(item for item in manifest if item['name'] == Path(arguments['image_config']).name)
        config_path = snapshot/config_entry['path']
        image_config = read(config_path)
        assert sha(config_path) == metadata['image_config_sha256']
        expected_bindings = {}
        for key, name in [('v1_source_sha256','quality.py'), ('v1_config_sha256',Path(arguments['quality_config']).name),
                          ('v2_source_sha256','quality_v2.py'), ('v2_config_sha256',Path(arguments['quality_v2_config']).name)]:
            entry = next(item for item in manifest if item['name'] == name)
            expected_bindings[key] = sha(snapshot/entry['path'])
        assert metadata['assessment_bindings'] == result['assessment_bindings'] == expected_bindings
    if arguments.get('assessment_version', 'v1') == 'v2':
        from campaign.feedback.quality_v2 import assess_capture_v2 as assess_capture
    if arguments.get('scripted_strategy') in ('global_reference','global_reference_guarded'):
        assert arguments['controller'] == 'scripted'
        if arguments['scripted_strategy']=='global_reference_guarded':
            assert image_task
            from global_reference import guarded_global_reference_action as reference_action, GUARDED_REFERENCE_VERSION as REFERENCE_VERSION
        else:
            from global_reference import global_reference_action as reference_action, REFERENCE_VERSION
        binding = {'version': REFERENCE_VERSION, 'source_sha256': sha(snapshot/'global_reference.py')}
        assert metadata['reference_binding'] == result['reference_binding'] == binding
    feedback_mode = arguments.get('feedback_mode', 'enabled')
    assert feedback_mode in ('enabled', 'local_quality_history_hidden')
    if feedback_mode != 'enabled':
        assert image_task and arguments['controller'] != 'scripted'
        from image_ablation import partial_quality_history, ABLATION_VERSION
        expected_ablation = {'version': ABLATION_VERSION, 'source_sha256': sha(snapshot/'campaign/task/image_ablation.py')}
    else:expected_ablation = None
    if image_task:
        assert metadata['feedback_mode'] == result['feedback_mode'] == feedback_mode
        assert metadata['feedback_ablation'] == result['feedback_ablation'] == expected_ablation
    assert sha(args.atlas/'atlas.npz') == metadata['atlas_sha256']
    assert sha(args.atlas/'config.json') == metadata['config_sha256']
    atlas = Atlas(args.atlas)
    saved = np.load(run/'coverage-samples.npz')
    if image_task:audit_initial_coverage(arguments,manifest,snapshot,atlas,metadata,result,saved['initial_seen'])
    initial_accepted = saved['initial_accepted_seen'] if 'initial_accepted_seen' in saved else np.zeros_like(saved['initial_seen'])
    trace = read(run/'physical-trace.json'); lookup = {round(row['t_s'], 5): row for row in trace}
    home = audit_initial_home(arguments,atlas,metadata,result,trace) if image_task else atlas.positions[arguments['start_view']]
    state = TaskState(atlas, home, saved['initial_seen'],
                      initial_accepted_coverage=initial_accepted, image_config=image_config) if image_task else TaskState(atlas, home, saved['initial_seen'])
    assert np.array_equal(initial_accepted, state.accepted_seen), 'Initial accepted state needs explicit constructor support'
    assert image_task and arguments['semantic_model']=='legacy' and feedback_mode=='enabled'
    semantic=SemanticReplay(state,run,audit_capture_readiness,compare_readiness)
    decisions = read(run/'decisions.json'); captures = read(run/'captures.json')
    quality_file = next(item for item in manifest if item['name'] == Path(arguments['quality_config']).name)
    quality_config = read(snapshot/quality_file['path'])
    policy = None; checkpoint = None
    if arguments['controller'] != 'scripted':
        assert sha(snapshot/'executed-checkpoint.pt') == result['checkpoint_sha256']
        if image_task:
            checkpoint = torch.load(snapshot/'executed-checkpoint.pt', map_location='cpu', weights_only=False)
            assert checkpoint['atlas_sha256'] == sha(args.atlas/'atlas.npz')
            assert checkpoint['config_sha256'] == sha(args.atlas/'config.json')
            assert checkpoint['image_config_sha256'] == sha(config_path)
            assert checkpoint['assessment_bindings'] == expected_bindings
            if arguments['controller']=='ppo':assert checkpoint['stage']=='fresh_on_policy_PPO' and checkpoint['update']>0
        policy = load_policy(snapshot/'executed-checkpoint.pt', device='cpu'); policy.eval()
    if image_task:audit_public_prior(arguments,manifest,snapshot,atlas,image_config,metadata,result,checkpoint)
    begin = time.monotonic(); checked = 0; frame_ids = set(); rows = []
    max_probability_error = 0.; feedback_seen_by_next_decision = 0
    max_quality_error = 0.
    for decision_index, decision in enumerate(decisions):
        before = lookup[round(decision['t_s'], 5)]
        state.sync(before['actual_position_m'], before['velocity_m_s'], before['t_s'])
        if image_task:compare_readiness(audit_capture_readiness(state,before),decision['last_readiness'])
        observation = semantic.observation(state,before,decision)
        if image_task:
            np.testing.assert_allclose(observation, decision['raw_observation'], rtol=0, atol=1e-7)
            assert decision['feedback_mode'] == feedback_mode and decision['feedback_ablation'] == expected_ablation
        if feedback_mode != 'enabled':observation = partial_quality_history(observation, atlas.n_views, atlas.n_groups, state.observation_version)
        np.testing.assert_allclose(observation, decision['observation'], rtol=0, atol=1e-7)
        np.testing.assert_allclose(state.feedback_observation(), decision['feedback_observation'], rtol=0, atol=1e-7)
        if state.feedback_history:
            feedback_seen_by_next_decision += 1
        action = decision['proposed_action_index']
        assert action == decision['executed_action_index'], 'Action substitution'
        if policy is not None:
            with torch.no_grad():
                dist, _ = policy.distribution(torch.as_tensor(observation)[None])
            probabilities = dist.probs[0].numpy()
            max_probability_error = max(max_probability_error, float(np.max(np.abs(probabilities-decision['probabilities']))))
            np.testing.assert_allclose(probabilities, decision['probabilities'], rtol=1e-5, atol=1e-6)
            draw = decision['uniform_draw']
            proposal = int(probabilities.argmax()) if draw is None else min(len(probabilities)-1, int(np.searchsorted(np.cumsum(probabilities.astype(float)), draw)))
            assert proposal == action, 'Saved policy does not reproduce decision'
        else:
            assert reference_action(state) == action, 'Adaptive reference does not reproduce decision'
            if arguments.get('scripted_strategy') in ('global_reference','global_reference_guarded'):assert decision['reference_binding'] == binding
        state.decisions += 1;semantic.increment()
        if 'end_t_s' not in decision:
            assert decision_index==len(decisions)-1 and not result['success'];continue
        end = lookup[round(decision['end_t_s'], 5)]
        state.sync(end['actual_position_m'], end['velocity_m_s'], end['t_s'])
        if action < atlas.n_views:
            state.arrive(action);semantic.arrive(action)
        elif action == state.return_action:
            state.finish_return();semantic.returned(end)
        else:
            if image_task:readiness=audit_capture_readiness(state,end)
            capture = captures[checked]
            assert abs(capture['t_s']-state.t_s) < 1e-6
            assert capture['view'] == state.last_view
            image_path = run/capture['image']
            frame = read(image_path.with_suffix('.json'))
            record = read(run/'assessments'/f'{checked:06d}.json')
            if image_task:
                compare_readiness(readiness,capture['last_readiness'])
                compare_readiness(readiness,record['last_readiness'])
            arrays = np.load(run/'assessments'/f'{checked:06d}.npz')
            provenance = record['provenance']
            assert provenance['source'] == 'native_live_rgb'
            assert provenance['frame_id'] not in frame_ids
            frame_ids.add(provenance['frame_id'])
            digest = sha(image_path)
            assert digest == capture['image_sha256'] == frame['image_sha256'] == provenance['image_sha256']
            assert frame['native_state_before'] == frame['native_state_after']
            assert frame['physical_state_unchanged'] and not frame['synthetic_fixture']
            if arguments.get('aa_mode') is not None:
                assert frame['anti_aliasing_mode'] == arguments['aa_mode']
            if 'acquisition_steps' in arguments:
                assert frame['acquisition_render_steps'] == arguments['acquisition_steps']
            assert abs(frame['t_s']-state.t_s) < 1e-6
            assert provenance['mission_time_s'] == frame['t_s']
            assert provenance['frame_id'] == str(Path(capture['image']).with_suffix('')).replace('\\', '/')
            np.testing.assert_array_equal(provenance['camera_position_m'], frame['camera_position_m'])
            np.testing.assert_array_equal(provenance['camera_rotation'], frame['camera_to_world_rotation'])
            assert frame['timeline_before_s'] == frame['timeline_after_s']
            for key in ('actual_position_m', 'actual_quaternion_wxyz', 'velocity_m_s'):
                np.testing.assert_array_equal(frame['native_state_before'][key], end[key])
            body_rotation = rotation(end['actual_quaternion_wxyz'])
            expected_position = np.asarray(end['actual_position_m']) + body_rotation @ np.asarray(frame['camera_mount']['position_body_m'])
            expected_rotation = body_rotation @ np.asarray(frame['camera_mount']['camera_to_body_rotation'])
            np.testing.assert_allclose(frame['camera_position_m'], expected_position, rtol=0, atol=1e-7)
            np.testing.assert_allclose(frame['camera_to_world_rotation'], expected_rotation, rtol=0, atol=1e-7)
            assert validate_camera_parameters(frame['render_camera_parameters'], expected_position, expected_rotation, frame['intrinsics'])['passed']
            rgb = np.asarray(Image.open(image_path).convert('RGB'))
            depth_kwargs = {}
            if arguments.get('assessment_version') == 'v2':
                depth_path = image_path.parent/frame['depth']
                assert sha(depth_path) == frame['depth_sha256']
                if 'depth_storage' in frame:
                    # The package source was independently hash-checked above.
                    # Storage is lossless; this does not alter assessor inputs.
                    from campaign.depth_storage import load_depth, FORMAT
                    depth = load_depth(depth_path)
                    storage = frame['depth_storage']
                    assert storage['format'] == FORMAT
                    assert frame['depth_in_memory_roundtrip_verified'] is True
                    assert storage['encoded_sha256'] == frame['depth_sha256'] == sha(depth_path)
                    assert storage['encoded_bytes'] == depth_path.stat().st_size
                    assert storage['dtype'] == depth.dtype.str and storage['shape'] == list(depth.shape)
                    assert storage['raw_bytes'] == depth.nbytes
                    assert storage['raw_sha256'] == hashlib.sha256(depth.tobytes(order='C')).hexdigest()
                else:
                    depth = np.load(depth_path)['depth_m']
                depth_kwargs = {'depth_image_plane_m': depth, 'depth_source_sha256': frame['depth_sha256']}
                if arguments.get('quality_v2_config'):
                    v2_entry = next(item for item in manifest if item['name'] == Path(arguments['quality_v2_config']).name)
                    depth_kwargs['config_v2'] = read(snapshot/v2_entry['path'])
            assessment = assess_capture(rgb, camera_position_m=frame['camera_position_m'],
                camera_rotation=frame['camera_to_world_rotation'], intrinsics=frame['intrinsics'],
                sample_positions_m=atlas.points, sample_normals=atlas.normals,
                sample_groups=atlas.sample_groups, sample_weights_m2=atlas.sample_weights,
                geometric_eligible=arrays['geometric_eligible'], component_ids=atlas.component_ids,
                capture_id=checked, t_s=state.t_s, view_id=state.last_view,
                source_png_sha256=digest, config=quality_config, **depth_kwargs)
            assert assessment.diagnostics['schema'] == provenance['assessment_version']
            recomputed_diagnostics = assessment.diagnostics.get('v1', assessment.diagnostics)
            saved_diagnostics = record['diagnostics'].get('v1', record['diagnostics'])
            for key in ('source_png_sha256', 'rgb_pixel_sha256', 'geometric_mask_sha256', 'accepted_mask_sha256', 'config_sha256'):
                assert recomputed_diagnostics[key] == saved_diagnostics[key], key
            assert assessment.diagnostics['config_sha256'] == record['diagnostics']['config_sha256']
            if arguments.get('assessment_version') == 'v2':
                assert assessment.diagnostics['depth_source_sha256'] == frame['depth_sha256']
            for key in ('accepted', 'uncertain', 'rejected', 'reason_codes'):
                np.testing.assert_array_equal(getattr(assessment, key), arrays[key])
            # NumPy float32 luminance/reduction arithmetic can differ between the
            # native Linux and audit Windows builds. No discrete credit or reason
            # tolerance is allowed. Bound and report diagnostic margin drift,
            # then replay the exact saved numeric input seen by the native policy.
            max_quality_error = max(max_quality_error, float(np.max(np.abs(assessment.quality-arrays['quality']))))
            np.testing.assert_allclose(assessment.quality, arrays['quality'], rtol=0, atol=2e-5)
            assessment.quality = arrays['quality'].copy()
            np.testing.assert_array_equal(arrays['geometric_eligible'], saved['capture_masks'][checked])
            semantic.capture(checked,arrays['geometric_eligible'],assessment,provenance,capture,end)
            receipt = state.capture_feedback(arrays['geometric_eligible'], assessment, provenance)
            np.testing.assert_array_equal(receipt['accepted_coverage_after'], capture['feedback_receipt']['accepted_coverage_after'])
            assert receipt['new_accepted_samples'] == capture['feedback_receipt']['new_accepted_samples']
            rows.append({'capture': checked, 't_s': state.t_s, 'view': state.last_view,
                         'image_sha256': digest, 'new_accepted_samples': receipt['new_accepted_samples']})
            checked += 1
    assert checked == len(captures)
    np.testing.assert_array_equal(state.seen, saved['final_seen'])
    np.testing.assert_array_equal(state.accepted_seen, saved['final_accepted_seen'])
    assert state.success == result['success']
    report = {'passed': True, 'run': str(run), 'scope': 'Immutable source/checkpoint, actual image and pose provenance, exact image status/reason reassessment with bounded diagnostic float margin drift, monotone geometric/accepted ledger and every subsequent observation/action replay. Existing native-ray and safety audit remains separately required.',
              'audit_runtime': {'python': sys.version, 'executable': sys.executable, 'numpy': np.__version__, 'numpy_path': np.__file__, 'torch': torch.__version__, 'audit_source_sha256': executed_audit_source_sha256, 'native_audit_source_sha256':native_audit_source_sha256 if image_task else None},
              'initial_home_m':home.tolist(),
              'task_kind': 'image' if image_task else 'geometry', 'feedback_mode': feedback_mode, 'decisions': len(decisions), 'captures': checked, 'feedback_present_in_subsequent_decisions': feedback_seen_by_next_decision,
              'policy_consumes_rgb_feedback': sorted({d['policy_consumes_rgb_feedback'] for d in decisions}),
              'max_probability_error': max_probability_error, 'geometric_coverage': state.coverage().tolist(),
              'max_quality_margin_error': max_quality_error, 'quality_margin_absolute_tolerance': 2e-5,
              'accepted_proxy_coverage': state.accepted_coverage().tolist(), 'mission_success': state.success,
              'wall_s': time.monotonic()-begin, 'capture_rows': rows}
    report.update(semantic_extension=semantic.report(),original_auditor_sha256='38c87e3767e4004a3d31c2c0e2e7ffe8c1715dd2a07dc61fe19239e6573c20f7',original_auditor_pass_claimed=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='capture_rows'}, indent=2))


if __name__ == '__main__':
    main()
