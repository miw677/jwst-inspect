"""Export retained factorial sequences with an explicit recovery reference root."""
import copy
import os
from pathlib import Path

from native_temporal import admit, export_arm
from dataset import audit_splits, load_dataset
from camera_events import reference
from handoff import digest, install, load_json, verify_reference
from sensor_operating_profile import absolute_reference, read_operating_profile
from split_registry import resolve


def export(native_root, output):
    """Require prospective admission and retain all roles in one causal family."""
    from native_operating_profile import audit_native
    native_root, output = Path(native_root).resolve(), Path(output).resolve()
    audit_root = output.parent/'audit'
    base = Path(os.path.commonpath([native_root, output, audit_root])).resolve()
    if base == Path(base.anchor):
        raise ValueError('Recovered export needs a shared working reference root')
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
               'reference_root':str(base), 'native_export_source_sha256':digest(Path(__file__).resolve().parents[1]/'temporal/native_temporal.py'),
               'episodes': {role: reference(output/role/'episode.json', base) for role in profile['roles']},
               'decisions': sum(len(row['packets']) for row in episodes), 'forbidden_fields_in_windows': 0,
               'scientific_pilot_accepted': False, 'qualification': 'Receipt-equivalent conditional development sequences; limitations remain attached'}
    install(output/'receipt.json', receipt)
    return receipt

