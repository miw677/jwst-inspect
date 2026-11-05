"""Family-scoped split assignment and immutable observation lineage for B3."""
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from factory.checkpoints import atomic_json, digest

VERSION = 'split_registry_v1'
ROLES = ('train', 'validation', 'final_hidden', 'quarantine', 'roman_quarantine')
GROUP_FIELDS = ('anomaly_realization', 'damage_history', 'trajectory_family', 'environment_realization', 'capture_session')


def identity(value):
    """Hash a canonical JSON value without path or serialization ambiguity."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_catalogue(catalogue):
    """Reject incomplete lineage before allocating families."""
    require(catalogue.get('schema_version') == 'split_catalogue_v1', 'Unknown catalogue version')
    require(set(catalogue) == {'schema_version', 'families'}, 'Unknown catalogue fields')
    require(isinstance(catalogue.get('families'), list) and catalogue['families'], 'Empty catalogue')
    seen = set()
    for family in catalogue['families']:
        require(set(family) <= {'family_id', 'target', 'assignment_timing', 'eligibility', 'evidence', 'asset_sha256', 'generation_profile_sha256', 'lineage', 'null_reasons', 'quarantine_reason'}, 'Unknown or preassigned family fields')
        fid = family.get('family_id')
        require(text(fid) and fid not in seen, 'Missing or duplicate family ID')
        seen.add(fid)
        require(family.get('target') in ('jwst', 'roman'), f'{fid}: unknown target')
        require(family.get('assignment_timing') in ('pre_generation', 'retrospective'), f'{fid}: missing timing')
        require(family.get('eligibility') in ('eligible', 'quarantine'), f'{fid}: missing eligibility')
        require(text(family.get('evidence')), f'{fid}: missing evidence')
        require(isinstance(family.get('asset_sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', family['asset_sha256']), f'{fid}: missing asset digest')
        require(isinstance(family.get('generation_profile_sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', family['generation_profile_sha256']), f'{fid}: missing generation profile')
        lineage = family.get('lineage', {})
        require(set(lineage) == set(GROUP_FIELDS), f'{fid}: incomplete lineage fields')
        require(all(v is None or text(v) for v in lineage.values()), f'{fid}: malformed lineage')
        require(text(lineage['capture_session']), f'{fid}: missing capture session')
        require(isinstance(family.get('null_reasons'), dict), f'{fid}: missing null reasons')
        for key, value in lineage.items():
            if value is None:
                require(text(family['null_reasons'].get(key)), f'{fid}: unexplained null {key}')
        if family['eligibility'] == 'quarantine':
            require(text(family.get('quarantine_reason')), f'{fid}: unexplained quarantine')
    return catalogue


def components(families):
    """Co-locate families joined by any concrete causal lineage identifier."""
    parent = {f['family_id']: f['family_id'] for f in families}
    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    owners = {}
    for family in families:
        for field, value in family['lineage'].items():
            if value is None:
                continue
            token = (field, value)
            if token in owners:
                a, b = sorted((root(family['family_id']), root(owners[token])))
                parent[b] = a
            owners[token] = family['family_id']
    return {fid: root(fid) for fid in parent}


def component_role(policy, component_id):
    """Deterministic eligible JWST allocation; quarantine is applied by the caller."""
    draw = int(identity([policy['version'], policy['seed'], component_id]), 16) / (1 << 256)
    if draw < policy['weights']['train']:
        return 'train'
    if draw < policy['weights']['train'] + policy['weights']['validation']:
        return 'validation'
    return 'final_hidden'


def same_family_or_relocated_evidence(current, previous):
    """Allow only a verified relocation of otherwise unchanged family evidence."""
    if current == previous:
        return True
    if current is None or {k: v for k, v in current.items() if k != 'evidence'} != {
            k: v for k, v in previous.items() if k != 'evidence'}:
        return False
    old = re.fullmatch(r'(.+) sha256=([0-9a-f]{64})', previous.get('evidence', ''))
    new = re.fullmatch(r'(.+) sha256=([0-9a-f]{64})', current.get('evidence', ''))
    if old is None or new is None or old[2] != new[2]:
        return False
    # The old locator can be private or retired; its pinned digest remains authoritative.
    destination = Path(new[1])
    return destination.is_file() and digest(destination) == old[2]


def build_registry(catalogue, policy, previous=None):
    """Allocate connected families deterministically from a declared policy."""
    validate_catalogue(catalogue)
    require(set(policy) == {'version', 'seed', 'weights', 'status', 'acceptance_reference'}, 'Unknown policy fields')
    require(text(policy.get('version')) and type(policy.get('seed')) is int, 'Policy needs version and integer seed')
    weights = policy.get('weights', {})
    require(set(weights) == {'train', 'validation', 'final_hidden'}, 'Policy must allocate train/validation/final_hidden')
    require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in weights.values()), 'Invalid weights')
    require(math.isclose(sum(weights.values()), 1.0), 'Weights must sum to one')
    require(policy.get('status') in ('proposed', 'accepted'), 'Policy needs explicit acceptance status')
    require(text(policy.get('acceptance_reference')), 'Policy needs acceptance reference or pending reason')
    families = sorted(copy.deepcopy(catalogue['families']), key=lambda f: f['family_id'])
    groups = components(families)
    related_groups = {}
    for family in families:
        related_groups.setdefault(groups[family['family_id']], []).append(family)
    for family in families:
        related = related_groups[groups[family['family_id']]]
        require(len({f['target'] for f in related}) == 1, 'Mixed-target causal component')
        role = component_role(policy, groups[family['family_id']])
        if family['target'] == 'roman':
            role = 'roman_quarantine'
        elif any(f['eligibility'] == 'quarantine' for f in related):
            role = 'quarantine'
        family['role'] = role
        family['component_id'] = groups[family['family_id']]
        family['split_seed'] = int(identity([policy['seed'], role, family['family_id']])[:8], 16)
    result = {'schema_version': VERSION, 'catalogue_sha256': identity({'schema_version': 'split_catalogue_v1', 'families': sorted(catalogue['families'], key=lambda f: f['family_id'])}), 'policy': copy.deepcopy(policy), 'families': families}
    result['registry_id'] = identity(result)
    if previous:
        validate_registry(previous)
        old = {f['family_id']: f for f in previous['families']}
        current = {f['family_id']: f for f in families}
        for fid, family in old.items():
            require(same_family_or_relocated_evidence(current.get(fid), family), f'{fid}: published family cannot be removed or reassigned')
    return result


def validate_registry(registry):
    """Recompute assignments to reject forged or inconsistent registries."""
    require(registry.get('schema_version') == VERSION, 'Unknown registry version')
    catalogue = {'schema_version': 'split_catalogue_v1', 'families': []}
    for family in registry.get('families', []):
        catalogue['families'].append({k: v for k, v in family.items() if k not in ('role', 'component_id', 'split_seed')})
    # Catalogue order is canonical, so registry creation requires the same ordering.
    expected = build_registry(catalogue, registry.get('policy', {}))
    require(registry == expected, 'Registry identity or assignment mismatch')
    return registry


def resolve(registry, family_id, purpose='development'):
    validate_registry(registry)
    family = next((f for f in registry['families'] if f['family_id'] == family_id), None)
    require(family is not None, f'Unregistered family: {family_id}')
    require(purpose in ('development', 'audit', 'generation'), 'Final/transfer evaluation requires the separate steward protocol')
    if purpose == 'development':
        require(family['target'] == 'jwst' and family['role'] in ('train', 'validation'), f'{family_id}: role {family["role"]} forbidden for development')
    if purpose == 'generation':
        require(family['assignment_timing'] == 'pre_generation', 'Retrospective family cannot prove pre-generation assignment')
        require(family['role'] != 'quarantine', 'Incomplete lineage cannot be generated as registered production')
    return family


def generation_profile(config):
    """Identify physical generation settings independently of run locations and seed."""
    randomization = copy.deepcopy(config.get('randomization', {}))
    randomization.pop('seed', None)
    contract = config.get('dataset_contract', {})
    return identity({'camera': config.get('camera'), 'randomization': randomization,
                     'lighting': config.get('lighting'), 'renderer': config.get('renderer'),
                     'controller': config.get('experiment_controller'),
                     'asset_sha256': contract.get('scene_sha256'),
                     'semantic_sha256': contract.get('semantic_sha256'),
                     'material_sha256': contract.get('material_sha256'),
                     'inspector_spec_sha256': config.get('inspector_camera_contract', {}).get('spec_sha256')})


def bind_config(config, registry, family_id):
    """Bind an already prepared physical configuration before its first launch."""
    family = resolve(registry, family_id, 'generation')
    require(config.get('dataset_contract', {}).get('scene_sha256') == family['asset_sha256'], 'Registry asset mismatch')
    require(generation_profile(config) == family['generation_profile_sha256'], 'Registry generation profile mismatch')
    config['randomization']['seed'] = family['split_seed']
    config['split_binding'] = {'registry': copy.deepcopy(registry), 'family_id': family_id}
    return check_binding(config)


def check_binding(config):
    """Validate embedded registry content before renderer startup and on resume."""
    binding = config.get('split_binding')
    if binding is None:
        require(config.get('output', {}).get('mode') != 'prod', 'Production generation requires a split registry')
        return None
    family = resolve(binding['registry'], binding['family_id'], 'generation')
    if config.get('output', {}).get('mode') == 'prod':
        require(binding['registry']['policy']['status'] == 'accepted', 'Production requires an accepted split policy')
    require(config.get('randomization', {}).get('seed') == family['split_seed'], 'Split seed mismatch')
    require(config.get('randomization', {}).get('frame_indexed_reseed') is True, 'Registered generation requires frame-indexed reseeding')
    require(config.get('dataset_contract', {}).get('scene_sha256') == family['asset_sha256'], 'Registry asset mismatch')
    require(generation_profile(config) == family['generation_profile_sha256'], 'Registry generation profile mismatch')
    return {'registry_id': binding['registry']['registry_id'], 'family_id': family['family_id'], 'role': family['role'], 'split_seed': family['split_seed']}


def frame_lineage(config, run_id, frame):
    binding = check_binding(config)
    if binding is None:
        return None
    require(type(frame) is int and frame >= 0, 'Invalid frame index')
    return dict(binding, record_id=f'{run_id}:frame:{frame}', parents=[],
                observation_id=identity([binding['family_id'], binding['split_seed'], frame]),
                realization_id=identity([binding['family_id'], binding['split_seed'], frame]),
                temporal_window=None)


def audit_lineage(registry, records):
    """Reject correlated records assigned to different families or partitions."""
    validate_registry(registry)
    owners, by_id = {}, {}
    families = {f['family_id']: f for f in registry['families']}
    for record in records:
        rid = record.get('record_id')
        require(text(rid) and rid not in by_id, 'Missing or duplicate record ID')
        by_id[rid] = record
        require(record.get('registry_id') == registry['registry_id'], f'{rid}: registry mismatch')
        family = families.get(record.get('family_id'))
        require(family is not None and record.get('role') == family['role'], f'{rid}: family/role mismatch')
        require(record.get('split_seed') == family['split_seed'], f'{rid}: seed mismatch')
        require(isinstance(record.get('parents'), list) and all(text(p) for p in record['parents']) and len(record['parents']) == len(set(record['parents'])), f'{rid}: invalid parents')
        for key in ('observation_id', 'realization_id'):
            require(text(record.get(key)), f'{rid}: missing {key}')
            token = (key, record[key])
            require(token not in owners or owners[token] == family['role'], f'{rid}: cross-split {key}')
            owners[token] = family['role']
        window = record.get('temporal_window')
        if window is not None:
            require(isinstance(window, dict) and text(window.get('trajectory_id')), f'{rid}: invalid temporal window')
            require(type(window.get('start')) is int and type(window.get('end')) is int and window['start'] <= window['end'], f'{rid}: invalid temporal bounds')
            token = ('trajectory', window['trajectory_id'])
            require(token not in owners or owners[token] == family['role'], f'{rid}: cross-split temporal trajectory')
            owners[token] = family['role']
    visiting, complete = set(), set()
    def visit(rid):
        require(rid not in visiting, f'{rid}: cyclic lineage')
        if rid in complete:
            return
        visiting.add(rid)
        for parent in by_id[rid]['parents']:
            require(parent in by_id, f'{rid}: missing parent {parent}')
            require(by_id[parent]['family_id'] == by_id[rid]['family_id'], f'{rid}: parent crosses family')
            visit(parent)
        visiting.remove(rid)
        complete.add(rid)
    for rid in by_id:
        visit(rid)
    return {'status': 'pass', 'records': len(records), 'families': len({r['family_id'] for r in records}), 'registry_id': registry['registry_id']}


def export_run(config, run):
    """Export hashed RGB membership and lineage from completed real frame outputs."""
    run = Path(run)
    launch = json.loads((run / 'launch_result.json').read_text())
    require(launch.get('renderer_exit') == 0 and launch.get('schema_validator_exit') == 0, 'Incomplete or schema-invalid generation cannot become a consumer manifest')
    binding = check_binding(config)
    require(binding is not None, 'Run has no split binding')
    records, images, artifacts = [], [], []
    from factory.checkpoints import complete_frame
    for frame in range(config['dataset']['frames']):
        require(complete_frame(run / 'dataset', frame), f'Incomplete frame {frame}')
        metadata = json.loads((run / 'dataset' / f'frame_{frame:04d}.json').read_text())
        expected = frame_lineage(config, run.name, frame)
        require(metadata.get('lineage') == expected, f'Frame lineage mismatch: {frame}')
        pair = json.loads((run / 'dataset' / f'counterfactual_pair_{frame:04d}.json').read_text())
        require(pair.get('lineage') == expected, f'Renderer pair lineage mismatch: {frame}')
        records.append(expected)
        checkpoint = json.loads((run / 'dataset' / f'checkpoint_{frame:04d}.json').read_text())
        for name, sha256 in checkpoint['artifacts'].items():
            path = run / 'dataset' / name
            artifacts.append({'path': f'dataset/{name}', 'sha256': sha256,
                              'bytes': path.stat().st_size, 'record_id': expected['record_id']})
        for renderer in ('rt', 'pt'):
            relative = f'dataset/rgb_{renderer}_{frame:04d}.png'
            path = run / relative
            images.append({'path': relative, 'sha256': digest(path), 'bytes': path.stat().st_size,
                           'record_id': expected['record_id'], 'renderer': renderer})
    registry = config['split_binding']['registry']
    receipt = audit_lineage(registry, records)
    manifest = {'schema_version': 'split_lineage_v1', 'registry': registry, 'records': records, 'images': images, 'artifacts': artifacts,
                'upstream_validation': {'launch_status': launch['status'], 'nominal_validator_exit': launch['validator_exit'],
                                        'schema_validator_exit': launch['schema_validator_exit'], 'renderer_exit': launch['renderer_exit'],
                                        'dataset_acceptance': 'not_claimed_by_split_validation'},
                'feature_policy': {'model_inputs': ['rgb_pixels'], 'routing_only': ['path', 'record_id', 'family_id', 'role']}}
    manifest['manifest_id'] = identity(manifest)
    atomic_json(run / 'split_lineage.json', manifest)
    atomic_json(run / 'splits.json', {r['record_id']: r['role'] for r in records})
    return receipt


def load_consumer(manifest_path, purpose='development'):
    """Verify membership and pixel provenance before the real loader indexes data."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    return validate_consumer(manifest, manifest_path.parent, purpose)


def validate_consumer(manifest, root, purpose='development'):
    """Validate an in-memory manifest against an immutable artifact root."""
    root = Path(root).resolve()
    require(manifest.get('schema_version') == 'split_lineage_v1', 'Unknown lineage manifest')
    require(manifest.get('manifest_id') == identity({k: v for k, v in manifest.items() if k != 'manifest_id'}), 'Manifest digest mismatch')
    require(manifest.get('feature_policy', {}).get('model_inputs') == ['rgb_pixels'], 'Forbidden model input')
    upstream = manifest.get('upstream_validation', {})
    require(upstream.get('renderer_exit') == 0 and upstream.get('schema_validator_exit') == 0, 'Consumer requires complete, schema-valid generation')
    audit_lineage(manifest['registry'], manifest['records'])
    records = {r['record_id']: r for r in manifest['records']}
    paths, artifact_paths = {}, {}
    require(isinstance(manifest.get('artifacts'), list) and manifest['artifacts'], 'Missing full-output artifact manifest')
    for item in manifest['artifacts']:
        require(item.get('record_id') in records, 'Artifact references unknown observation')
        path = (root / item['path']).resolve()
        require(not Path(item['path']).is_absolute() and path.is_relative_to(root), 'Artifact escapes manifest root')
        require(str(path) not in artifact_paths, 'Duplicate artifact identity')
        require(path.stat().st_size == item['bytes'] and digest(path) == item['sha256'], f'Artifact hash mismatch: {path}')
        artifact_paths[str(path)] = item
    from factory.checkpoints import PATTERNS
    for rid, record in records.items():
        members = [Path(path) for path, item in artifact_paths.items() if item['record_id'] == rid]
        frames = [path for path in members if re.fullmatch(r'frame_\d+\.json', path.name)]
        require(len(frames) == 1, f'{rid}: missing or ambiguous frame provenance')
        metadata = json.loads(frames[0].read_text())
        require(metadata.get('lineage') == record, f'{rid}: record differs from generated provenance')
        frame = metadata['frame_id']
        require({p.name for p in members} == {pattern.format(frame) for pattern in PATTERNS}, f'{rid}: incomplete required-output membership')
        pair = json.loads((frames[0].parent / f'counterfactual_pair_{frame:04d}.json').read_text())
        require(pair.get('lineage') == record, f'{rid}: renderer pair differs from lineage')
    for image in manifest['images']:
        require(image.get('record_id') in records, 'Image references unknown observation')
        record = records[image['record_id']]
        resolve(manifest['registry'], record['family_id'], purpose)
        path = (root / image['path']).resolve()
        require(not Path(image['path']).is_absolute() and path.is_relative_to(root), 'Image escapes manifest root')
        require(str(path) not in paths, 'Duplicate image identity')
        require(str(path) in artifact_paths and artifact_paths[str(path)]['record_id'] == image['record_id'], 'Image absent from full-output provenance')
        require(re.fullmatch(r'rgb_(rt|pt)_\d+\.png', path.name), 'Unreviewed feature filename')
        require(path.stat().st_size == image['bytes'] and digest(path) == image['sha256'], f'Image hash mismatch: {path}')
        paths[str(path)] = record['role']
    require(paths, 'Empty consumer manifest')
    require({i['record_id'] for i in manifest['images']} == set(records), 'Observation missing image membership')
    return paths, manifest['manifest_id']
