"""Compile split settings, inspect provenance and verify registry/consumer evidence."""
import argparse
import copy
import csv
import importlib.util
import shutil
import subprocess
import json
import os
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'generation'))
from split_registry import audit_lineage, bind_config, build_registry, digest, generation_profile, identity, load_consumer, require, validate_consumer, validate_registry
from factory.checkpoints import atomic_json, verify_resume
from split_registry import check_binding, export_run, component_role
from audit_split_images import audit


def proposed_policy():
    train = float(os.environ.get('B3_TRAIN_FRACTION', '0.70'))
    validation = float(os.environ.get('B3_VALIDATION_FRACTION', '0.15'))
    return {'version': 'g2-17-initial-proposal-v1', 'seed': int(os.environ.get('B3_SEED', '50')),
            'weights': {'train': train, 'validation': validation, 'final_hidden': 1 - train - validation},
            'status': 'proposed', 'acceptance_reference': 'Pending owner/reviewer acceptance; alignment G2-17'}


def inventory(pilots, output):
    """Derive conservative retrospective families from sealed pilot configurations."""
    families, records, images, sources = [], [], [], []
    for pilot in pilots:
        pilot = Path(pilot).resolve()
        sealed = json.loads((pilot / 'manifest.json').read_text())['files']
        def verify(path):
            entry = sealed[str(path.relative_to(pilot))]
            require(path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], f'Sealed input changed: {path}')
        # Select the generator configuration, not the semantic adapter.
        configs = [(p, yaml.safe_load(p.read_text())) for p in (pilot / 'bundle').glob('*.yaml')]
        configs = [(p, c) for p, c in configs if isinstance(c, dict) and 'randomization' in c and 'dataset' in c]
        require(len(configs) == 1, f'Expected one generator config: {pilot}')
        config_path, config = configs[0]
        verify(config_path)
        run = pilot / 'run'
        verify(run / 'run_manifest.json')
        manifest = json.loads((run / 'run_manifest.json').read_text())
        profile = generation_profile(config)
        same_experiment = identity([profile, manifest['seed']])
        fid = f'pilot:{manifest["run_id"]}'
        family = {'family_id': fid, 'target': 'jwst', 'assignment_timing': 'retrospective',
                  'eligibility': 'quarantine', 'quarantine_reason': 'Retrospective nominal pilot; no approved pre-generation scenario catalogue',
                  'evidence': str(pilot / 'manifest.json'), 'asset_sha256': config['dataset_contract']['scene_sha256'],
                  'generation_profile_sha256': profile,
                  'lineage': {'anomaly_realization': None, 'damage_history': None,
                              'trajectory_family': same_experiment, 'environment_realization': same_experiment,
                              'capture_session': manifest['run_id']},
                  'null_reasons': {'anomaly_realization': 'Nominal pilot has no anomaly-realization contract',
                                   'damage_history': 'Nominal pilot has no damage-history contract'}}
        families.append(family)
        for path in sorted((run / 'dataset').glob('frame_*.json')):
            verify(path)
            frame = json.loads(path.read_text())
            number = frame['frame_id']
            # Same settings and seed across independent reruns denote the same realization.
            records.append({'record_id': f'{manifest["run_id"]}:frame:{number}', 'family_id': fid,
                            'parents': [], 'observation_id': identity([same_experiment, number]),
                            'realization_id': identity([same_experiment, number]), 'temporal_window': None})
            for renderer in ('rt', 'pt'):
                image = run / 'dataset' / f'rgb_{renderer}_{number:04d}.png'
                require(image.is_file(), f'Missing image: {image}')
                verify(image)
                images.append({'path': str(image), 'record_id': records[-1]['record_id'], 'renderer': renderer,
                               'sha256': digest(image), 'bytes': image.stat().st_size})
        sources.append({'path': str(config_path), 'sha256': digest(config_path),
                        'sealed_manifest': str(pilot / 'manifest.json'), 'sealed_manifest_sha256': digest(pilot / 'manifest.json')})
        print(f'Inventoried real pilot={pilot} frames={config["dataset"]["frames"]} accumulated_records={len(records)}', flush=True)
    catalogue = {'schema_version': 'split_catalogue_v1', 'families': sorted(families, key=lambda f: f['family_id'])}
    policy = proposed_policy()
    registry = build_registry(catalogue, policy)
    by_family = {f['family_id']: f for f in registry['families']}
    for record in records:
        family = by_family[record['family_id']]
        record.update(registry_id=registry['registry_id'], role=family['role'], split_seed=family['split_seed'])
    audit = audit_lineage(registry, records)
    report = {'schema_version': 'b3_pilot_inventory_v1', 'sources': sources, 'catalogue': catalogue,
              'registry': registry, 'records': records, 'images': images, 'audit': audit,
              'closure_status': 'not_accepted', 'scope': 'Retrospective metadata/hash inventory; images not decoded'}
    atomic_json(output, report)
    return report


def prepare_registry(config_path, output):
    """Create a proposed pre-generation capture family from a real prepared config."""
    config = yaml.safe_load(Path(config_path).read_text())
    profile = generation_profile(config)
    capture = identity([profile, str(Path(config_path).resolve())])
    family = {'family_id': f'capture:{capture}', 'target': 'jwst', 'assignment_timing': 'pre_generation',
              'eligibility': 'eligible', 'evidence': f'{Path(config_path).resolve()} sha256={digest(config_path)}',
              'asset_sha256': config['dataset_contract']['scene_sha256'], 'generation_profile_sha256': profile,
              'lineage': {'anomaly_realization': None, 'damage_history': None, 'trajectory_family': capture,
                          'environment_realization': capture, 'capture_session': capture},
              'null_reasons': {'anomaly_realization': 'Published nominal scene; no injected anomaly',
                               'damage_history': 'Independent nominal camera views; no damage evolution'}}
    catalogue = {'schema_version': 'split_catalogue_v1', 'families': [family]}
    policy = proposed_policy()
    registry = build_registry(catalogue, policy)
    atomic_json(output, registry)
    return registry


def collect(manifests, output):
    """Audit ownership across complete manifests before joint image screening."""
    records, images, sources, owners, ids = [], [], [], {}, set()
    for path in manifests:
        path = Path(path).resolve()
        manifest = json.loads(path.read_text())
        validate_consumer(manifest, path.parent, 'audit')
        family_map = {f['family_id']: f for f in manifest['registry']['families']}
        for record in manifest['records']:
            require(record['record_id'] not in ids, 'Duplicate observation across manifests')
            ids.add(record['record_id'])
            tokens = [('observation', record['observation_id']), ('realization', record['realization_id'])]
            tokens += [(key, value) for key, value in family_map[record['family_id']]['lineage'].items() if value is not None]
            for token in tokens:
                require(token not in owners or owners[token] == record['role'], f'Cross-manifest split overlap: {token}')
                owners[token] = record['role']
        records.extend(manifest['records'])
        images.extend([dict(image, path=str(path.parent / image['path'])) for image in manifest['images']])
        sources.append({'path': str(path), 'sha256': digest(path)})
    result = {'schema_version': 'b3_collection_v1', 'records': records, 'images': images, 'sources': sources,
              'audit': {'status': 'pass', 'records': len(records), 'roles': sorted({r['role'] for r in records})}}
    atomic_json(output, result)
    return result


def compile_settings(settings, previous=None):
    """Compile only real catalogue rows; proposals are deliberately non-executable."""
    require(settings.get('schema_version') == 'split_registry_settings_v1', 'Unsupported settings schema')
    require(settings['proposals'].get('executable') is False, 'Proposals must remain non-executable')
    require(all(p.get('executable') is False for p in settings['proposals']['scenario_placeholders']),
            'Scenario placeholders must remain non-executable')
    if 'campaign_proposal' in settings:
        require(settings['campaign_proposal'].get('executable') is False, 'Campaign proposal must remain non-executable')
    return build_registry(settings['catalogue'], settings['policy'], previous=previous)


def campaign_plan(settings):
    """Preview budgets and split routing without manufacturing eligible ancestry."""
    compile_settings(settings)
    plan = settings['campaign_proposal']
    require(plan.get('schema_version') == 'split_campaign_proposal_v1' and plan.get('status') == 'proposed',
            'Expected a proposed campaign')
    require(type(plan['target_valid_frames']) is int and plan['target_valid_frames'] > 0, 'Invalid campaign target')
    families = plan['families']
    require(families and len({f['family_id'] for f in families}) == len(families), 'Empty or duplicate planned families')
    existing = {f['family_id'] for f in settings['catalogue']['families']}
    require(not existing.intersection(f['family_id'] for f in families), 'Plan must not relabel existing families')
    groups = {}
    for family in families:
        require(isinstance(family['family_id'], str) and family['family_id'].strip(), 'Missing planned family ID')
        require(isinstance(family['planning_group'], str) and family['planning_group'].strip(), 'Missing planning group')
        groups.setdefault(family['planning_group'], []).append(family['family_id'])
    rows = []
    counts = {role: {'families': 0, 'valid_frames': 0} for role in ('train', 'validation', 'final_hidden')}
    policy = settings['policy']
    for family in sorted(families, key=lambda f: f['family_id']):
        component = min(groups[family['planning_group']])
        role = component_role(policy, component)
        budget = family.get('valid_frames', plan['default_valid_frames_per_family'])
        require(type(budget) is int and budget > 0, 'Invalid family budget')
        rows.append({'family_id': family['family_id'], 'assumed_component': component,
                     'preview_role': role, 'preview_split_seed': int(identity([policy['seed'], role, family['family_id']])[:8], 16),
                     'target_valid_frames': budget, 'executable': False})
        counts[role]['families'] += 1
        counts[role]['valid_frames'] += budget
    require(sum(r['target_valid_frames'] for r in rows) == plan['target_valid_frames'], 'Family budgets must equal campaign target')
    missing = [role for role, value in counts.items() if not value['families']]
    return {'schema_version': 'split_campaign_preview_v1', 'campaign_id': plan['campaign_id'],
            'proposal_sha256': identity(plan), 'policy': policy, 'executable': False,
            'target_valid_frames': plan['target_valid_frames'], 'counts': counts, 'families': rows,
            'scope': plan['scope'], 'output_proposal': plan['output_proposal'],
            'family_defaults': plan['family_defaults'], 'unresolved': plan['unresolved'], 'operations': plan['operations'],
            'missing_partitions': missing, 'planning_coverage': 'incomplete' if missing else 'all_three_partitions',
            'production_ready': False,
            'limitations': ['Planning groups assume independence; resolve and validate actual causal ancestry before generation.',
                           'Preview is not an accepted registry; unknown fields cannot be sent to generation.',
                           'Policy weights are targets, not exact frame quotas. Do not change IDs/seeds to force proportions.',
                           'Historical pilot/smoke frames do not contribute to the 10000 new valid-frame budget.']}


def check_consumer(config_path, run_path, output):
    config_path, run_path, output = Path(config_path), Path(run_path), Path(output)
    config = yaml.safe_load(config_path.read_text())
    manifest_path = run_path / 'split_lineage.json'
    export_receipt = export_run(config, run_path)
    manifest = json.loads(manifest_path.read_text())
    role = manifest['records'][0]['role']
    checks = {}
    def reject(name, changed):
        changed['manifest_id'] = identity({k: v for k, v in changed.items() if k != 'manifest_id'})
        try:
            validate_consumer(changed, run_path)
        except (ValueError, KeyError, OSError) as error:
            checks[name] = {'status': 'rejected', 'reason': str(error)}
        else:
            raise AssertionError(f'Invalid manifest accepted: {name}')
    if role in ('final_hidden', 'roman_quarantine', 'quarantine'):
        try:
            load_consumer(manifest_path)
        except ValueError as error:
            checks['restricted_role'] = {'status': 'rejected', 'reason': str(error)}
        else:
            raise AssertionError('Restricted observations reached the development loader')
    else:
        paths, manifest_id = load_consumer(manifest_path)
        checks['valid_consumer'] = {'status': 'pass', 'images': len(paths), 'manifest_id': manifest_id}
    bad = copy.deepcopy(manifest)
    bad['feature_policy']['model_inputs'].append('truth_pose')
    reject('forbidden_feature', bad)
    bad = copy.deepcopy(manifest)
    bad['records'][0]['role'] = 'final_hidden'
    reject('split_reassignment', bad)
    bad = copy.deepcopy(manifest)
    bad['records'][0]['parents'] = ['unknown-parent']
    reject('missing_parent', bad)
    bad = copy.deepcopy(manifest)
    bad['records'].append(copy.deepcopy(bad['records'][0]))
    reject('duplicate_observation', bad)
    bad = copy.deepcopy(manifest)
    bad['images'][0]['path'] = '../outside.png'
    reject('path_escape', bad)
    bad = copy.deepcopy(manifest)
    bad['artifacts'][0]['sha256'] = '0' * 64
    reject('artifact_corruption', bad)
    bad = copy.deepcopy(manifest)
    bad['artifacts'] = [a for a in bad['artifacts'] if 'semantic_segmentation_' not in a['path']]
    reject('missing_supervision_provenance', bad)
    bad_config = copy.deepcopy(config)
    bad_config['randomization']['seed'] += 1
    try:
        check_binding(bad_config)
    except ValueError as error:
        checks['seed_mutation'] = {'status': 'rejected', 'reason': str(error)}
    else:
        raise AssertionError('Seed mutation accepted')
    saved = json.loads((run_path / 'run_manifest.json').read_text())
    verify_resume(run_path, saved['experiment_id'], saved['config_sha256'], saved['scene_sha256'], config)
    checks['resume_identity'] = {'status': 'pass'}
    try:
        verify_resume(run_path, saved['experiment_id'], saved['config_sha256'], saved['scene_sha256'], bad_config)
    except ValueError as error:
        checks['resume_mutation'] = {'status': 'rejected', 'reason': str(error)}
    else:
        raise AssertionError('Resume mutation accepted')
    require(os.environ.get('SLURM_JOB_ID'), 'Consumer proof requires a scheduled allocation')
    os.environ.update(DATASET=str(run_path), B3_MANIFEST=str(manifest_path), DEV_ONLY='1', DATASET_LAYOUT='factory', MLFLOW_ENABLED='0')
    baseline = Path(__file__).resolve().parents[1] / 'perception/perception_baseline.py'
    spec = importlib.util.spec_from_file_location('b3_baseline', baseline)
    module = importlib.util.module_from_spec(spec)
    if role in ('final_hidden', 'roman_quarantine', 'quarantine'):
        try:
            spec.loader.exec_module(module)
        except ValueError as error:
            checks['perception_loader'] = {'status': 'rejected', 'reason': str(error)}
        else:
            raise AssertionError('Actual trainer accepted restricted observations')
    else:
        spec.loader.exec_module(module)
        items = module.index_dataset()
        require(len(items) == len(manifest['records']), 'Actual loader omitted registered observations')
        # Indexing the production loader proves routing without a training or image-quality run.
        checks['perception_loader'] = {'status': 'pass', 'frames': len(items), 'roles': sorted({item[3] for item in items}),
                                       'model_features': 'SegDS.__getitem__ returns decoded RGB; supervision is separate'}
    # Import the actual baseline with nearby registered metadata but no opt-in.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='split-opt-in-') as temporary:
        sandbox = Path(temporary)
        dataset = sandbox / 'dataset'
        dataset.mkdir()
        command = [sys.executable, '-c',
                   'import runpy,sys; scope=runpy.run_path(sys.argv[1],run_name="manifest_probe"); assert not scope["B3_MANIFEST"]',
                   str(baseline)]
        env = dict(os.environ, DATASET=str(dataset), B3_MANIFEST='', SPLITS='', DEV_ONLY='1', MLFLOW_ENABLED='0')
        clean = subprocess.run(command, env=env, capture_output=True, text=True)
        require(clean.returncode == 0, 'Legacy dataset import without registered metadata failed')
        checks['legacy_without_manifest'] = {'status': 'pass'}
        for location in (dataset, sandbox):
            nearby = location / 'split_lineage.json'
            nearby.write_text(json.dumps(manifest))
            process = subprocess.run(command, env=env, capture_output=True, text=True)
            require(process.returncode != 0 and 'set B3_MANIFEST explicitly' in process.stderr,
                    'Nearby manifest was silently adopted or bypassed')
            checks['explicit_opt_in_' + ('dataset' if location == dataset else 'parent')] = {
                'status': 'rejected', 'exit': process.returncode, 'reason': 'set B3_MANIFEST explicitly'}
            nearby.unlink()
    result = {'schema_version': 'b3_consumer_evidence_v1', 'status': 'pass', 'job_id': os.environ['SLURM_JOB_ID'],
              'source_sha256': digest(__file__), 'registry_source_sha256': digest(Path(__file__).resolve().parents[1] / 'generation/split_registry.py'),
              'baseline_sha256': digest(baseline), 'config_sha256': digest(config_path),
              'manifest_sha256': digest(manifest_path), 'role': role, 'export': export_receipt, 'checks': checks,
              'upstream_validation': manifest['upstream_validation'],
              'scope': 'Producer-side loader and rejection evidence; no receiving-owner acceptance or model training'}
    atomic_json(output, result)
    print(f'Consumer evidence saved={output} checks={checks}', flush=True)
    return result


def check_image_leakage(inventory_path, candidates_path, output):
    inventory = json.loads(Path(inventory_path).read_text())
    by_path = {image['path']: image for image in inventory['images']}
    with Path(candidates_path).open() as stream:
        candidates = [row for row in csv.DictReader(stream) if row['same_realization'] == 'True'
                      and by_path[row['left']]['record_id'] != by_path[row['right']]['record_id']]
    require(candidates, 'No known correlated control was detected')
    pair = max(candidates, key=lambda row: (float(row['cosine']), row['left'], row['right']))
    records = {record['record_id']: record for record in inventory['records']}
    selected = [copy.deepcopy(by_path[pair[key]]) for key in ('left', 'right')]
    selected_records = [copy.deepcopy(records[image['record_id']]) for image in selected]
    require(selected_records[0]['record_id'] != selected_records[1]['record_id'], 'Negative control needs distinct observations')
    selected_records[0]['role'], selected_records[1]['role'] = 'train', 'validation'
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in ('near_duplicate', 'exact_duplicate'):
        images = copy.deepcopy(selected)
        if name == 'exact_duplicate':
            images[1].update(path=images[0]['path'], sha256=images[0]['sha256'], bytes=images[0]['bytes'])
        path = output / f'{name}_deliberately_leaked.json'
        atomic_json(path, {'schema_version': 'b3_adversarial_image_fixture_v1', 'records': selected_records,
                           'images': images, 'source_inventory_sha256': digest(inventory_path),
                           'purpose': 'Intentionally corrupt split ownership; real image bytes are unchanged'})
        report = audit(path, output / name, len(images), min(len(images), int(os.environ.get('B3_DECODE_WORKERS', '4'))),
                       int(os.environ.get('B3_DESCRIPTOR_SIDE', '32')), float(os.environ.get('B3_NEAR_COSINE', '0.999')))
        require(report['status'] == 'review_required', f'Leaked image fixture accepted: {name}')
        require(report['cross_split_candidates'] > 0, f'Near-duplicate control missed: {name}')
        if name == 'exact_duplicate':
            require(report['cross_split_exact_groups'] > 0, 'Exact-duplicate control missed')
        command = [sys.executable, str(Path(__file__).with_name('audit_split_images.py')), '--inventory', str(path),
                   '--output', str(output / name), '--batch-size', str(len(images)), '--workers', str(min(len(images), int(os.environ.get('B3_DECODE_WORKERS', '4'))))]
        process = subprocess.run(command, check=False)
        require(process.returncode == 1, f'Leaked image CLI did not fail: {name}')
        results[name] = {'status': 'rejected_for_review', 'validator_exit': process.returncode, 'command': command,
                         'report': str(output / name / 'image_audit.json'), 'report_sha256': digest(output / name / 'image_audit.json')}
    atomic_json(output / 'negative_evidence.json', {'status': 'pass', 'job_id': os.environ.get('SLURM_JOB_ID'),
                'selection': 'Highest-cosine known correlated pair, with lexical path tie-break', 'checks': results})
    print(f'Image negative controls passed={results}', flush=True)


def check_audit_cache(inventory_path, output):
    inventory_path, output = Path(inventory_path).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    inventory = json.loads(inventory_path.read_text())
    item = copy.deepcopy(inventory['images'][0])
    source = Path(item['path'])
    if not source.is_absolute():
        source = inventory_path.parent / source
    require(digest(source) == item['sha256'] and source.stat().st_size == item['bytes'], 'Source image changed')
    image = output / 'rgb_rt_0000.png'
    shutil.copyfile(source, image)
    item['path'] = image.name
    record = next(r for r in inventory['records'] if r['record_id'] == item['record_id'])
    fixture = output / 'inventory.json'
    atomic_json(fixture, {'records': [record], 'images': [item],
                         'source_inventory_sha256': digest(inventory_path), 'source_image': str(source)})
    command = [sys.executable, str(Path(__file__).with_name('audit_split_images.py')), '--inventory', str(fixture),
               '--batch-size', '1', '--workers', '1', '--descriptor-side', '32', '--threshold', '0.999']
    results = {}

    def invoke(name, target, pattern, expected, message):
        env = dict(os.environ, B3_FILENAME_PATTERN=pattern)
        actual = [*command, '--output', str(target)]
        process = subprocess.run(actual, env=env, capture_output=True, text=True)
        log = output / (name + '.log')
        log.write_text(process.stdout + process.stderr)
        require(process.returncode == expected and message in log.read_text(), f'{name}: unexpected CLI result; inspect {log}')
        results[name] = {'exit': process.returncode, 'expected_message': message, 'command': actual,
                         'filename_pattern': pattern, 'log': str(log), 'log_sha256': digest(log)}
        print(f'Cache control={name} exit={process.returncode}', flush=True)

    baseline = output / 'baseline'
    invoke('initial', baseline, r'(?!)', 0, 'Image audit complete=')
    report_digest = digest(baseline / 'image_audit.json')
    invoke('unchanged', baseline, r'(?!)', 0, 'Audit cache hit=')
    require(digest(baseline / 'image_audit.json') == report_digest, 'Cache reuse rewrote the original receipt')
    invoke('changed_pattern', baseline, r'rgb', 1, 'different inputs or settings')
    invoke('fresh_pattern', output / 'new-rule', r'rgb', 1, 'Image audit complete=')
    require(json.loads((output / 'new-rule/image_audit.json').read_text())['filename_findings'] == [image.name], 'New filename rule was not evaluated')
    original = image.read_bytes()
    changed = bytearray(original)
    changed[-1] ^= 1
    try:
        image.write_bytes(changed)
        invoke('changed_same_size_image', baseline, r'(?!)', 1, 'Image changed:')
    finally:
        image.write_bytes(original)
    try:
        image.unlink()
        invoke('missing_image', baseline, r'(?!)', 1, 'FileNotFoundError')
    finally:
        image.write_bytes(original)
    for name, filename, message in (('changed_candidates', 'near_duplicate_candidates.csv', 'Cached candidates changed'),
                                     ('changed_exact_groups', 'exact_duplicates.json', 'Cached duplicates changed')):
        path = baseline / filename
        content = path.read_bytes()
        try:
            path.write_bytes(content + b' ')
            invoke(name, baseline, r'(?!)', 1, message)
        finally:
            path.write_bytes(content)
    invoke('restored', baseline, r'(?!)', 0, 'Audit cache hit=')
    require(digest(source) == item['sha256'], 'Original pilot image changed')
    atomic_json(output / 'cache_evidence.json', {'status': 'pass', 'job_id': os.environ.get('SLURM_JOB_ID'),
                'audit_source_sha256': digest(Path(__file__).with_name('audit_split_images.py')),
                'evidence_source_sha256': digest(__file__), 'source_inventory_sha256': digest(inventory_path),
                'source_image_sha256': item['sha256'], 'checks': results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    inv = sub.add_parser('inventory')
    inv.add_argument('--pilot', type=Path, action='append', required=True)
    inv.add_argument('--output', type=Path, required=True)
    prep = sub.add_parser('prepare-registry')
    prep.add_argument('--config', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    collection = sub.add_parser('collection')
    collection.add_argument('--manifest', type=Path, action='append', required=True)
    collection.add_argument('--output', type=Path, required=True)
    val = sub.add_parser('check')
    val.add_argument('--registry', type=Path, required=True)
    val.add_argument('--manifest', type=Path)
    compiled = sub.add_parser('compile')
    compiled.add_argument('--settings', type=Path, required=True)
    compiled.add_argument('--previous', type=Path, action='append', default=[])
    compiled.add_argument('--output', type=Path, required=True)
    consumer = sub.add_parser('consumer')
    consumer.add_argument('--config', type=Path, required=True)
    consumer.add_argument('--run', type=Path, required=True)
    consumer.add_argument('--output', type=Path, required=True)
    leakage = sub.add_parser('image-leakage')
    leakage.add_argument('--inventory', type=Path, required=True)
    leakage.add_argument('--candidates', type=Path, required=True)
    leakage.add_argument('--output', type=Path, required=True)
    cache = sub.add_parser('cache')
    cache.add_argument('--inventory', type=Path, required=True)
    cache.add_argument('--output', type=Path, required=True)
    planning = sub.add_parser('campaign-plan')
    planning.add_argument('--settings', type=Path, required=True)
    planning.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'inventory':
        result = inventory(args.pilot, args.output)
        print(f'Inventory saved={args.output} audit={result["audit"]}')
    elif args.command == 'prepare-registry':
        registry = prepare_registry(args.config, args.output)
        print(f'Registry saved={args.output} families={[(f["family_id"], f["role"]) for f in registry["families"]]}')
    elif args.command == 'collection':
        result = collect(args.manifest, args.output)
        print(f'Collection audit={result["audit"]} output={args.output}')
    elif args.command == 'compile':
        settings = json.loads(args.settings.read_text())
        registry = compile_settings(settings)
        for previous in args.previous:
            compile_settings(settings, json.loads(previous.read_text()))
        atomic_json(args.output, registry)
        print(f'Registry saved={args.output} id={registry["registry_id"]}; owner acceptance remains separate')
    elif args.command == 'campaign-plan':
        result = campaign_plan(json.loads(args.settings.read_text()))
        atomic_json(args.output, result)
        print(f'Campaign preview saved={args.output} counts={result["counts"]} production_ready=False')
    elif args.command == 'consumer':
        check_consumer(args.config, args.run, args.output)
    elif args.command == 'image-leakage':
        check_image_leakage(args.inventory, args.candidates, args.output)
    elif args.command == 'cache':
        check_audit_cache(args.inventory, args.output)
    else:
        registry = validate_registry(json.loads(args.registry.read_text()))
        if args.manifest:
            require(json.loads(args.manifest.read_text())['registry']['registry_id'] == registry['registry_id'], 'Manifest uses a different registry')
            paths, manifest_id = load_consumer(args.manifest)
            print(f'Consumer accepted images={len(paths)} manifest={manifest_id}')
        print(f'Registry valid={registry["registry_id"]}; owner acceptance remains separate')


if __name__ == '__main__':
    main()
