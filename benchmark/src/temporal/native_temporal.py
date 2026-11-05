"""Enroll native mission families and export receipt-bound observation sequences."""
import argparse
import copy
import hashlib
from pathlib import Path

from camera_events import read_camera_receipt, reference
from dataset import TemporalDataset, audit_splits, load_dataset, registry_assignments, validate_registry_episodes
from group3_frame_timing import journal
from handoff import canonical, digest, install, load_json, packet_at, verify_reference
from sensor_operating_profile import absolute_reference, read_operating_profile
from split_registry import build_registry, resolve, validate_registry
from telemetry_events import read_telemetry_receipt
from validate_g2_16_contract import find_forbidden, forbidden_keys


def enroll(profile_path, protocol_path, native_root, output, policy_path, *, controls=None):
    """Allocate the complete paired family before any native capture exists."""
    profile_path, protocol_path, native_root, output = map(lambda p: Path(p).resolve(), (profile_path, protocol_path, native_root, output))
    if native_root.exists():
        raise ValueError('Temporal enrollment must precede native output creation')
    profile = read_operating_profile(profile_path)
    admission = load_json(profile['source_admission']['path'])
    if load_json(protocol_path) != admission['protocol']:
        raise ValueError('Temporal enrollment changed the source-bound native protocol')
    scene_manifest = Path(admission['scene']['root'])/'PUBLICATION_MANIFEST.csv'
    if digest(scene_manifest) != admission['scene']['manifest_sha256']:
        raise ValueError('Temporal scene manifest differs from native admission')
    identity = {'profile': absolute_reference(profile_path), 'protocol': absolute_reference(protocol_path),
                'scene': absolute_reference(scene_manifest), 'runtime': admission['runtime'],
                'seed': admission['settings']['seed']}
    content = {key: identity[key]['sha256'] for key in ('profile', 'protocol', 'scene')}
    content.update(runtime=identity['runtime'], seed=identity['seed'])
    if controls is not None:
        from independent_controls import binding, checked, read_plan
        controls = binding(checked(controls['plan']), controls['case'])
        plan = read_plan(controls['plan']['path'])
        if plan['sources']['profile'] != identity['profile'] or plan['sources']['protocol'] != identity['protocol']:
            raise ValueError('Independent controls changed their native profile or protocol')
        if not native_root.is_relative_to(Path(controls['plan']['path']).parent/controls['case']):
            raise ValueError('Native control attempt differs from its enrolled case')
        content['control_cohort'] = controls['cohort']
    family_hash = hashlib.sha256(canonical(content)).hexdigest()
    family_id = f'native:{family_hash}'
    lineage = {'anomaly_realization': None, 'damage_history': None,
               'trajectory_family': hashlib.sha256(canonical([content['runtime'], content['protocol'], content['seed']])).hexdigest(),
               'environment_realization': hashlib.sha256(canonical([content['scene'], admission['protocol']['arms']])).hexdigest(),
               'capture_session': family_hash}
    if controls is not None:
        lineage.update(anomaly_realization=controls['cohort'], damage_history=controls['cohort'])
    settings = load_json(policy_path)
    catalogue = copy.deepcopy(settings['catalogue'])
    catalogue['families'].append({'family_id': family_id, 'target': 'jwst', 'assignment_timing': 'pre_generation',
        'eligibility': 'eligible', 'evidence': f'{profile_path} sha256={digest(profile_path)}',
        'asset_sha256': identity['scene']['sha256'], 'generation_profile_sha256': identity['profile']['sha256'],
        'lineage': lineage, 'null_reasons': {'anomaly_realization': 'Undamaged native illumination nuisance pair; no radiation or damage injection',
                                          'damage_history': 'No evolving damage in the admitted source protocol'}})
    registry = build_registry(catalogue, settings['policy'])
    resolve(registry, family_id, purpose='development')
    output.mkdir(parents=True, exist_ok=True)
    install(output/'registry.json', registry)
    receipt = {'schema': 'g2_native_temporal_enrollment_v1', 'native_root': str(native_root),
               'family_id': family_id, 'registry': absolute_reference(output/'registry.json'),
               'identity': identity, 'implementation_sha256': digest(__file__),
               'qualification': 'Development nuisance sequences; registry policy retains its original acceptance status'}
    if controls is not None:
        receipt['controls'] = controls
        receipt['qualification'] = controls['qualification']
    install(output/'enrollment.json', receipt)
    print(f'Temporal family enrolled family={family_id} split={resolve(registry, family_id, purpose="development")["role"]} native={native_root}', flush=True)
    return receipt


def admit(enrollment_path, native_root, profile_path, admission):
    """Bind pre-generation lineage to the exact launch without reassigning its split."""
    enrollment = load_json(enrollment_path)
    if 'controls' in enrollment:
        from independent_controls import binding, checked
        controls = enrollment['controls']
        if controls != binding(checked(controls['plan']), controls['case']):
            raise ValueError('Independent control enrollment changed')
        if not Path(native_root).resolve().is_relative_to(Path(controls['plan']['path']).parent/controls['case']):
            raise ValueError('Native control attempt differs from its enrolled case')
    if enrollment['schema'] != 'g2_native_temporal_enrollment_v1' or Path(enrollment['native_root']).resolve() != Path(native_root).resolve():
        raise ValueError('Temporal enrollment belongs to another native attempt')
    for ref in (enrollment['registry'], *[enrollment['identity'][name] for name in ('profile', 'protocol', 'scene')]):
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Temporal enrollment source changed')
    identity = enrollment['identity']
    if identity['profile'] != absolute_reference(profile_path) or load_json(identity['protocol']['path']) != admission['protocol'] or identity['runtime'] != admission['runtime'] or identity['seed'] != admission['settings']['seed'] or identity['scene']['sha256'] != admission['scene']['manifest_sha256']:
        raise ValueError('Native launch differs from its enrolled family')
    registry = load_json(enrollment['registry']['path'])
    validate_registry(registry)
    family = resolve(registry, enrollment['family_id'], purpose='development')
    expected_profile = identity['profile']['sha256']
    if 'exposure' in enrollment:
        from native_exposure import verify
        verify(enrollment)
        expected_profile = enrollment['exposure']['configuration']['sha256']
        settings = load_json(enrollment['exposure']['settings']['path'])['settings']
        if (admission['settings_evidence'] != settings or admission['settings'] != {k: v['value'] for k, v in settings.items()}
                or admission['settings_sha256'] != enrollment['exposure']['settings']['sha256']):
            raise ValueError('Native exposure launch changed its sourced settings')
    if family['assignment_timing'] != 'pre_generation' or family['asset_sha256'] != identity['scene']['sha256'] or family['generation_profile_sha256'] != expected_profile:
        raise ValueError('Temporal enrollment changed source identity or assignment timing')
    return enrollment


def export_arm(arm, *, base, output, contract, sensor, channels, registry):
    """Preserve actual native selections without interpolation or privileged features."""
    decisions = journal(arm/'delivery/decisions')
    proxy = journal(arm/'sensor_proxy/decisions')
    if len(decisions) != len(proxy) or not decisions:
        raise ValueError('Camera and proxy decision censuses differ')
    result = load_json(arm/'sensor_proxy/result.json')
    native_channels = result['channels']
    clock = contract['clock']
    samples = []
    for ref in load_json(arm/'sensor_proxy/mission/receipt.json')['events']:
        event = load_json(verify_reference(ref, arm))
        if event['kind'] == 'telemetry':
            receipt = read_telemetry_receipt(event['evidence'], root=arm, clock=clock, channels=native_channels, target_enabled=False)
            if receipt['sample'] != event['payload']:
                raise ValueError('Native telemetry mission payload changed')
            samples.append(receipt['sample'])
    packets, assets, rows = [], {}, []
    camera_binding = sensor['camera_bindings'][0]
    for decision, telemetry in zip(decisions, proxy, strict=True):
        stamp = decision['decision_epoch']['mission_ns']
        if decision['step'] != len(packets) or telemetry['step'] != decision['step'] or telemetry['epoch']['mission_ns'] != stamp:
            raise ValueError('Native camera and proxy have different decision epochs')
        capture = None
        if decision['belief_receipt'] is not None:
            capture = copy.deepcopy(read_camera_receipt(decision['belief_receipt'], root=arm, clock=clock))
            if capture['image_id'] != decision['received_image_id']:
                raise ValueError('Native received image differs from its camera receipt')
            asset = verify_reference(capture['asset'], arm)
            capture['asset'] = reference(asset, base)
            assets[capture['asset']['path']] = capture['asset']['sha256']
        elif decision['received_image_id'] is not None:
            raise ValueError('Native received image lacks completed inference evidence')
        packets.append(packet_at(contract, sensor, camera_binding, capture, stamp, len(packets)))
        rows.append({'step': decision['step'], 'camera': reference(arm/'delivery/decisions'/f'event_{decision["sequence"]}.json', base),
                     'telemetry': reference(arm/'sensor_proxy/decisions'/f'event_{telemetry["sequence"]}.json', base)})
    episode = {'version': 'g2_18_episode_v1', 'provenance': contract['provenance'], 'lineage': contract['lineage'],
               'packets': packets, 'assets': assets, 'telemetry': {'target_enabled': False,
               'samples': sorted(samples, key=lambda row: (row['channel'], row['acquisition_ns']))},
               'labels': {'event_status': 'not_emitted', 'events': []}}
    control_decisions = None
    if (arm/'controls/result.json').exists():
        from native_independent_controls import append_episode
        control_decisions = append_episode(arm, base, episode, channels)
    if (arm/'healthy/result.json').exists():
        if control_decisions is not None:
            raise ValueError('Native arm mixes healthy and factorial telemetry')
        from native_healthy import append_episode
        control_decisions = append_episode(arm, base, episode, channels)
    validate_registry_episodes([episode], registry)
    splits = registry_assignments(registry, reference(output.parent/'registry.json', base))
    policy = load_json(arm/'delivery/policy.json')
    dataset = TemporalDataset([episode], sensor_reference=sensor, channels=channels, splits=splits,
                              camera_timing_policies={episode['lineage']['episode_id']: policy})
    for index, (decision, telemetry) in enumerate(zip(decisions, proxy, strict=True)):
        observations = dataset[index]['observations']
        if find_forbidden(observations, forbidden_keys()):
            raise ValueError('Temporal window contains forbidden inference fields')
        latest = observations[-1]
        if control_decisions is not None:
            from native_independent_controls import CHANNEL
            actual = latest['telemetry'][CHANNEL]
            recorded = control_decisions[index]
            if recorded['step'] != index or recorded['epoch']['mission_ns'] != decision['decision_epoch']['mission_ns'] or actual['valid'] != recorded['valid'] or actual['values'] != recorded['values']:
                raise ValueError('Export changed native independent-control selections')
        if latest['rgb_valid'] != (decision['received_image_id'] is not None):
            raise ValueError('Export changed native camera availability')
        for name, observed in telemetry['observation'].items():
            actual = latest['telemetry'][name]
            if actual['valid'] != observed['valid'] or actual['values'] != observed['values']:
                raise ValueError('Export changed native telemetry values or masks')
    output.mkdir(parents=True, exist_ok=True)
    install(output/'episode.json', episode)
    install(output/'channels.json', channels)
    install(output/'decision_receipts.json', rows)
    install(output/'camera_policy.json', policy)
    print(f'Temporal native export role={arm.name} decisions={len(dataset)} images={len(assets)} output={output}', flush=True)
    return episode


def export(native_root, output):
    """Require prospective admission and retain all roles in one causal family."""
    from native_operating_profile import audit_native
    native_root, output = Path(native_root).resolve(), Path(output).resolve()
    base = native_root.parent
    output.relative_to(base)
    if output.is_relative_to(native_root):
        raise ValueError('Temporal export must not alter the immutable native input tree')
    operating = load_json(native_root/'operating-admission.json')
    if not operating.get('temporal_enrollment'):
        raise ValueError('Native run has no prospective temporal enrollment; retrospective relabeling is refused')
    ref = operating['temporal_enrollment']
    if digest(ref['path']) != ref['sha256']:
        raise ValueError('Native enrollment receipt changed')
    admission = load_json(native_root/'admission.json')
    enrollment = admit(ref['path'], native_root, operating['profile']['path'], admission)
    if 'controls' in enrollment:
        for role in admission['protocol']['arms']:
            completed = load_json(native_root/role/'controls/result.json')
            if completed['controls'] != enrollment['controls']:
                raise ValueError('Native run omitted its enrolled independent controls')
    if 'healthy_telemetry' in enrollment:
        from healthy_realization import inputs
        inputs(enrollment)
        for role in admission['protocol']['arms']:
            completed = load_json(native_root/role/'healthy/result.json')
            if completed['healthy_telemetry']['plan'] != enrollment['healthy_telemetry']['plan']:
                raise ValueError('Native run omitted its enrolled healthy telemetry')
    audit = audit_native(native_root, operating['profile']['path'])
    audit_root = base/'audit'
    complete = load_json(audit_root/'complete.json')
    for name, checksum in complete['files'].items():
        if digest(audit_root/name) != checksum:
            raise ValueError('Completed operating audit changed before temporal export')
    audited = load_json(audit_root/'identity.json')['source_files']
    actual = {str(path.relative_to(native_root)): digest(path) for path in native_root.rglob('*') if path.is_file()}
    summary = load_json(audit_root/'summary.json')
    if audited != actual or not summary['native_policy_executed'] or not summary['retrospective_policy_passed']:
        raise ValueError('Temporal export requires a complete passing audit of these native bytes')
    registry = load_json(enrollment['registry']['path'])
    family = resolve(registry, enrollment['family_id'], purpose='development')
    output.mkdir(parents=True, exist_ok=True)
    install(output/'registry.json', registry)
    scene = Path(enrollment['identity']['scene']['path'])
    local_scene = output/'scene_manifest.csv'
    from group3_capture import retain_file
    retain_file(scene, local_scene)
    profile = read_operating_profile(operating['profile']['path'])
    install(output/'operating_profile.json', profile)
    episodes = []
    for role, declared in profile['roles'].items():
        arm, target = native_root/role, output/role
        target.mkdir(parents=True, exist_ok=True)
        binding = declared['binding']
        sensor = {'version': 'g2_native_rendered_sensor_reference_v1', 'camera_bindings': [{'camera_id': binding['source_camera_prim'],
                  'mount_name': 'native_fixed_mount', 'camera_frame': 'native_camera_optical'}],
                  'spec': {'camera': {'mounts': [{'name': 'native_fixed_mount', 'transform': binding['camera_in_body_transform']}],
                                      'calibration': binding['camera_calibration']}},
                  'source': reference(native_root/'operating-admission.json', base),
                  'qualification': 'Actual rendered camera identity and optics; no detector calibration claim'}
        install(target/'sensor.json', sensor)
        channels = copy.deepcopy(load_json(arm/'sensor_proxy/result.json')['channels'])
        for channel in channels['channels'].values():
            channel['source'] = reference(verify_reference(channel['source'], arm), base)
        policy = load_json(arm/'delivery/policy.json')
        stream = [family['family_id'], role]
        if 'controls' in enrollment:
            stream.insert(1, enrollment['controls']['case'])
        episode_id = '/'.join(stream)
        contract = {'clock': policy['clock'], 'camera_id': binding['source_camera_prim'],
            'lineage': {'episode_id': episode_id, 'scenario_family_id': family['family_id'], 'split': family['role'],
                       'parent_ids': sorted(set(value for value in family['lineage'].values() if value is not None)),
                       'renderer': {'realtime': 'rt', 'pathtraced': 'pt'}[admission['protocol']['renderer']], 'renderer_pair_id': episode_id},
            'provenance': {'dynamics': {'source_kind': 'simulated_physics', 'source': reference(native_root/'admission.json', base),
                           'fidelity': 'Pinned Group 3 native PhysX rigid-body trajectory; original controller has privileged state; learned observations are RGB only; no Group 1 force-model equivalence claim'},
                           'scene': reference(local_scene, base), 'target_frame': {'name': 'target_relative_world_axes', 'binding': reference(arm/'frame-binding.json', base)},
                           'sensor_reference': reference(target/'sensor.json', base),
                           'timing_budget': {'status': 'frozen', 'max_age_ns': declared['budget']['alignment_budget_ns'],
                                             'evidence': reference(output/'operating_profile.json', base)},
                           'limitations': profile['assumptions']+profile['unresolved']+['Only the declared native inference renderer is exported; no R2P policy comparison.',
                           'Healthy illumination nuisance and diagnostic RGB effects only; no radiation/damage events or detector calibration.']}}
        if 'controls' in enrollment:
            contract['provenance']['limitations'][-1] = enrollment['controls']['qualification']
        episodes.append(export_arm(arm, base=base, output=target, contract=contract, sensor=sensor, channels=channels, registry=registry))
        load_dataset([target/'episode.json'], target/'sensor.json', target/'channels.json', None, base,
                     registry_path=output/'registry.json', camera_timing_policies={episode_id: policy})
    audit_splits(episodes)
    receipt = {'schema': 'g2_native_temporal_export_v1', 'native': absolute_reference(native_root/'result.json'),
               'enrollment': ref, 'native_policy_audit': audit, 'implementation_sha256': digest(__file__),
               'operating_audit': reference(audit_root/'summary.json', base),
               'episodes': {role: reference(output/role/'episode.json', base) for role in profile['roles']},
               'decisions': sum(len(row['packets']) for row in episodes), 'forbidden_fields_in_windows': 0,
               'scientific_pilot_accepted': False, 'qualification': 'Receipt-equivalent conditional development sequences; limitations remain attached'}
    install(output/'receipt.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    enroll_parser = sub.add_parser('enroll')
    for name in ('profile', 'protocol', 'native-root', 'output', 'policy'):
        enroll_parser.add_argument(f'--{name}', type=Path, required=True)
    export_parser = sub.add_parser('export')
    for name in ('native-root', 'output'):
        export_parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'enroll':
        enroll(args.profile, args.protocol, args.native_root, args.output, args.policy)
    else:
        export(args.native_root, args.output)
