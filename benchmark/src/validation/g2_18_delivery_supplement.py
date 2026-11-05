"""Prepare additive observable-time and clean-recipient custody without rewriting prior proof."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

import jupytext
from tqdm import tqdm

from g2_18_acceptance_review import BENCHMARK, checked_reference, digest, load_json, notebook, reference, refusal, successful_job, write
from g2_18_delivery_prepare import files, inventory, stamp, write_csv
from g2_retained_delivery_verify import verify as verify_retained


def sources():
    """Bind the request builder and complete percent-notebook source."""
    paths = [Path(__file__), Path(__file__).with_name('g2_18_delivery_prepare.py'),
             Path(__file__).with_name('g2_18_acceptance_review.py'),
             Path(__file__).with_name('g2_clean_recipient.py'),
             Path(__file__).with_name('g2_retained_delivery_verify.py'),
             BENCHMARK/'notebooks/g2_18_delivery_supplement.py',
             BENCHMARK/'notebooks/g2_18_delivery_supplement_requirements.txt']
    return {str(path.relative_to(BENCHMARK.parent)): reference(path) for path in paths}


def relative(name):
    """Reject ambiguous or escaping custody member names."""
    path = Path(name)
    if not name or path.is_absolute() or '..' in path.parts or str(path) != name:
        raise ValueError(f'Invalid custody relative path: {name}')
    return path


def requirement_path(path):
    """Resolve local requirement includes within Benchmark without following symlinks."""
    path = Path(path).absolute()
    if any(member.is_symlink() for member in (path, *path.parents)):
        raise ValueError(f'Requirements input contains a symlink: {path}')
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(BENCHMARK.resolve()) or not resolved.is_file():
        raise ValueError(f'Requirements input escapes Benchmark or is not a file: {path}')
    return resolved


def original_dependency(path):
    """Recheck the existing inventory while retaining it as a separate custody dependency."""
    path = Path(path).resolve()
    original = load_json(path)
    if original.get('schema') != 'g2_18_delivery_preparation_v1' or original.get('copied_files') != 0:
        raise ValueError('Supplement requires the unchanged original delivery preparation')
    inventory_path = checked_reference(original['inventory'])
    mapping_path = checked_reference(original['original_path_mapping'])
    with inventory_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    with mapping_path.open(newline='') as stream:
        mappings = list(csv.DictReader(stream))
    if not rows or len(rows) != original['files'] or sum(int(row['bytes']) for row in rows) != original['bytes']:
        raise ValueError('Original custody census differs from its prepared request')
    expected_mapping = [{'original_path': row['source'], 'retained_relative_path': row['retained_relative_path'],
                         'sha256': row['sha256'], 'bytes': row['bytes']} for row in rows]
    if mappings != expected_mapping or len({row['source'] for row in rows}) != len(rows) or len({row['retained_relative_path'] for row in rows}) != len(rows):
        raise ValueError('Original custody mapping is duplicate or disagrees with its inventory')
    signatures = {}
    for row in tqdm(rows, desc='Original custody dependency'):
        relative(row['retained_relative_path'])
        source = Path(row['source'])
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'Original custody member is not a regular file: {source}')
        before = stamp(source)
        if before[2] != int(row['bytes']) or digest(source) != row['sha256'] or stamp(source) != before:
            raise ValueError(f'Original custody member changed: {source}')
        signatures[str(source)] = before
    for export in original['exports']:
        checked_reference(export['notebook'])
        checked_reference(export['html'])
    for value in original['external_sealed_dependencies'].values():
        checked_reference(value)
    print(f'Original custody verified files={len(rows)} bytes={original["bytes"]} copying={False} request={path}', flush=True)
    return original, rows, signatures


def completed_notebook(root, expected_source):
    """Verify executed notebook parity without generating another export."""
    proof = notebook(root)
    authored = jupytext.read(root/'evidence.py', fmt='py:percent')
    document = load_json(root/'evidence.ipynb')
    actual = [cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source']) for cell in document['cells']]
    if [cell['source'] for cell in authored.cells] != actual or digest(root/'evidence.py') != expected_source:
        raise ValueError(f'Delivery notebook source differs from the completed run: {root}')
    return proof


def observable_proof(attempt, output):
    """Verify both GPU measurement stages and preserve their explicit claim boundaries."""
    sys.path.insert(0, str(BENCHMARK/'src/experiments'))
    from observable_measurements import verify_result
    if not output.is_relative_to(attempt):
        raise ValueError('Observable result must belong to the inventoried executed attempt')
    result, radiation, geometry = verify_result(output)
    proof_path = output/'notebook-proof.json'
    proof = load_json(proof_path)
    if proof.get('schema') != 'g2_observable_notebook_proof_v1' or proof.get('job_id') != result['job_id'] or not proof.get('all_declared_inputs_processed'):
        raise ValueError('Observable notebook lacks its complete declared-input proof')
    for name in ('manifest', 'measurement', 'radiation', 'geometry', 'compute'):
        checked_reference(proof[name])
    if proof['measurement'] != reference(output/'receipt.json') or proof['radiation'] != result['radiation'] or proof['geometry'] != result['geometry']:
        raise ValueError('Observable notebook and native stage identities disagree')
    plan = load_json(result['manifest']['path'])
    source = BENCHMARK/'notebooks/g2_observable_measurements.py'
    expected_source = plan['source'][str(source)]['sha256']
    evidence = completed_notebook(attempt, expected_source)
    accounting = successful_job(result['job_id'])
    status = {'radiation_operational_observability_measured': result['radiation_operational_observability_measured'],
              'rendered_damage_observability_measured': result['rendered_damage_observability_measured'],
              'damage_per_acquisition_mount_verified': geometry['per_acquisition_mount_verified'],
              'damage_original_live_rgb_calibrated': geometry['original_live_rgb_calibrated'],
              'geometry_status_counts': geometry['status_counts'],
              'radiation_event_measurements': radiation['event_measurements'],
              'full_trajectory_acceptance': result['full_trajectory_acceptance']}
    if proof['radiation_operational_observability_measured'] != status['radiation_operational_observability_measured'] or proof['rendered_damage_observability_measured'] != status['rendered_damage_observability_measured']:
        raise ValueError('Observable notebook summary differs from the native measurement scope')
    return {'receipt': reference(output/'receipt.json'), 'proof': reference(proof_path),
            'notebook': evidence, 'accounting': accounting, 'measured_scope': status}


def clean_recipient_proof(path, original):
    """Bind D112 clean execution without treating account independence as acceptance."""
    path = Path(path).resolve()
    receipt = load_json(path)
    if receipt.get('schema') != 'g2_clean_recipient_verification_v1' or not all(receipt.get(name) is True for name in ('d112_clean_execution_qualified', 'compatibility_verified', 'execution_verified')):
        raise ValueError('Delivery requires completed D112 clean-recipient verification')
    if receipt['bundle_manifest_sha256'] != original['bundle']['manifest_sha256']:
        raise ValueError('Clean recipient consumed another portable bundle')
    execution_path = checked_reference(receipt['execution'])
    config_path = checked_reference(receipt['configuration'])
    attempt = execution_path.parent.parent
    if config_path != attempt/'configuration.json':
        raise ValueError('Clean-recipient configuration does not belong to its executed attempt')
    from g2_clean_recipient import configuration
    run = load_json(execution_path)
    config = configuration(attempt)
    if run.get('schema') != 'g2_clean_recipient_execution_v1' or run['configuration'] != reference(config_path):
        raise ValueError('Clean-recipient execution differs from its prepared configuration')
    if receipt['windows'] != run['windows'] or receipt['streams'] != run['streams']:
        raise ValueError('Clean-recipient terminal and execution window counts differ')
    for value in run['files'].values():
        checked_reference(value)
    child = load_json(run['files']['recipient.json']['path'])
    context_path = checked_reference(receipt['isolated_context'])
    if receipt['isolated_context'] != run['files']['context.json']:
        raise ValueError('Clean-recipient terminal context differs from its execution')
    context = load_json(context_path)
    for name in ('isolated', 'ignore_environment', 'no_user_site', 'bytecode_disabled', 'empty_cwd_before_and_after', 'pythonpath_absent', 'pythonhome_absent'):
        if context[name] is not True:
            raise ValueError(f'Clean-recipient isolation no longer verifies: {name}')
    if context['export_files'] != config['export_files'] or context['source_commit'] != config['commit'] or context['denied_roots'] != config['denied_roots']:
        raise ValueError('Clean-recipient isolated source or denied-root binding differs')
    if context['recipient'] != run['files']['recipient.json'] or child['denied_producer_roots'] != len(config['denied_roots']):
        raise ValueError('Clean-recipient output identity or denied-root coverage changed')
    if not child['matched_original'] or child['manifest_sha256'] != receipt['bundle_manifest_sha256']:
        raise ValueError('Clean recipient did not reproduce the retained window fingerprints')
    expected = load_json(checked_reference(config['inputs']['expected.json']))
    if child['streams'] != expected or receipt['windows'] != sum(value['windows'] for value in expected.values()) or receipt['streams'] != len(expected):
        raise ValueError('Clean-recipient proof is incomplete or changed its expected window census')
    accounting = successful_job(run['job'])
    if receipt['accounting']['job'] != accounting['job'] or context['job'] != accounting['job'] or child['job'] != accounting['job']:
        raise ValueError('Clean-recipient terminal accounting belongs to another execution')
    source_key = 'benchmark/notebooks/g2_clean_recipient.py'
    source_sha = config['sources'][source_key]
    if isinstance(source_sha, dict):
        source_sha = source_sha['sha256']
    evidence = completed_notebook(attempt, source_sha)
    return attempt, {'receipt': reference(path), 'execution': reference(execution_path), 'isolated_context': reference(context_path), 'notebook': evidence,
                     'accounting': accounting, 'windows': receipt['windows'], 'streams': receipt['streams'],
                     'd112_clean_execution_qualified': True, 'compatibility_verified': True,
                     'different_account': receipt['different_account'],
                     'scope': 'Independent clean-process loader execution under D112; no human review or merge approval claim'}


def measurement_inventory(measurements, recipient, prior_rows, rows, signatures):
    """Retain calculation inputs once and map every original input path to verified bytes."""
    locations, hashes, purposes, external, publications, raw_bindings = {}, {}, {}, {}, {}, {}
    for group, entries in (('original_dependency', prior_rows), ('new_supplement', rows)):
        for row in entries:
            location = {'custody_group': group, 'retained_relative_path': row['retained_relative_path'],
                        'sha256': row['sha256'], 'bytes': int(row['bytes'])}
            locations[row['source']] = location
            hashes.setdefault((row['sha256'], int(row['bytes'])), location)
    initial = set(locations)
    aliases = []
    asset_root = Path('/data/shared/assets')

    def add(path, expected=None, size=None, purpose='measurement_input'):
        path = Path(path).absolute()
        if path.is_symlink():
            raise ValueError(f'Measurement input is not a regular file: {path}')
        path = path.resolve()
        key = str(path)
        purposes.setdefault(key, set()).add(purpose)
        if key in locations:
            location = locations[key]
            if (expected is not None and location['sha256'] != expected) or (size is not None and location['bytes'] != int(size)):
                raise ValueError(f'Measurement input binding differs from custody inventory: {path}')
            return location
        if not path.is_file():
            candidates = [location for (checksum, count), location in hashes.items() if checksum == expected and (size is None or count == int(size))]
            if len(candidates) != 1:
                raise ValueError(f'Measurement input has no readable source or unique verified retained copy: {path}')
            location = candidates[0]
            locations[key] = location
            aliases.append({'original_path': key, **location})
            print(f'Measurement input uses retained hash alias original={key} sha256={expected} target={location["retained_relative_path"]}', flush=True)
            return location
        before = stamp(path)
        checksum = digest(path)
        if stamp(path) != before or (expected is not None and checksum != expected) or (size is not None and before[2] != int(size)):
            raise ValueError(f'Measurement input changed or differs from its source binding: {path}')
        signatures[key] = before
        if path.is_relative_to(asset_root):
            parts = path.relative_to(asset_root).parts
            if len(parts) < 5 or parts[2] != 'versions' or 'current' in parts:
                raise ValueError(f'Measurement asset is not a pinned released version: {path}')
            version = asset_root.joinpath(*parts[:4])
            publication, manifest = version/'PUBLICATION.json', version/'PUBLICATION_MANIFEST.csv'
            if version not in publications:
                if not publication.is_file() or not manifest.is_file():
                    raise ValueError(f'Measurement asset lacks publication metadata: {version}')
                with manifest.open(newline='') as stream:
                    members = {item['path']: item for item in csv.DictReader(stream)}
                publications[version] = {'publication': reference(publication), 'manifest': reference(manifest), 'members': members}
                add(publication, purpose='published_asset_record')
                add(manifest, purpose='published_asset_manifest')
            if path not in (publication, manifest):
                declared = publications[version]['members'].get(str(path.relative_to(version)))
                if declared is None or declared['sha256'] != checksum or int(declared['bytes']) != before[2]:
                    raise ValueError(f'Measurement asset is absent or changed in its publication: {path}')
            location = {'custody_group': 'published_asset', 'path': key, 'sha256': checksum, 'bytes': before[2],
                        'version_root': str(version), 'publication': publications[version]['publication'],
                        'publication_manifest': publications[version]['manifest']}
            external[key] = location
        elif path.is_relative_to(Path('/data/shared/raw')):
            binding = raw_bindings.get(key)
            if binding is None or binding['sha256'] != checksum:
                raise ValueError(f'Shared raw measurement input lacks a verified publication reproduction binding: {path}')
            location = {'custody_group': 'shared_raw', 'path': key, 'sha256': checksum, 'bytes': before[2],
                        'reproduce': binding['reproduce']}
            external[key] = location
        elif path.is_relative_to(Path('/data/shared/containers')):
            location = {'custody_group': 'pinned_environment', 'path': key, 'sha256': checksum, 'bytes': before[2]}
            external[key] = location
        else:
            location = hashes.get((checksum, before[2]))
            if location is None:
                name = str(Path('measurement_inputs')/checksum/path.name)
                location = {'custody_group': 'new_supplement', 'retained_relative_path': name, 'sha256': checksum, 'bytes': before[2]}
                rows.append({'package': 'measurement_inputs', 'source': key, 'retained_relative_path': name, 'sha256': checksum, 'bytes': before[2]})
                hashes[(checksum, before[2])] = location
            else:
                aliases.append({'original_path': key, **location})
        locations[key] = location
        return location

    def refs(value, purpose):
        if isinstance(value, dict):
            if isinstance(value.get('path'), str) and Path(value['path']).is_absolute() and isinstance(value.get('sha256'), str):
                add(value['path'], value['sha256'], value.get('bytes'), purpose)
            else:
                for child in value.values():
                    refs(child, purpose)
        elif isinstance(value, list):
            for child in value:
                refs(child, purpose)

    receipt = load_json(measurements['receipt']['path'])
    plan_path = Path(receipt['manifest']['path'])
    add(plan_path, receipt['manifest']['sha256'], purpose='measurement_plan')
    plan = load_json(plan_path)
    refs(plan, 'measurement_plan_dependency')
    refs(sources(), 'delivery_implementation')
    stage = load_json(plan['radiation']['path'])
    geometry = load_json(plan['geometry']['path'])
    refs(stage, 'radiation_input')
    for ref in geometry['sources'].values():
        path = Path(ref['path'])
        if path.name == 'REPRODUCE.json' and path.is_relative_to(asset_root):
            add(path, ref['sha256'], ref.get('bytes'), 'published_reproduction_record')
            reproduction = load_json(path)
            if reproduction.get('schema') != 'jwst-asset-reproduce-v1':
                raise ValueError('Raw archive dependency has an unsupported reproduction record')
            for item in reproduction['inputs']:
                source = str(Path(item['path']).resolve())
                if not Path(source).is_relative_to('/data/shared/raw'):
                    raise ValueError('Published scene raw dependency lies outside the shared raw archive')
                bound = {'sha256': item['sha256'], 'reproduce': reference(path)}
                if source in raw_bindings and raw_bindings[source]['sha256'] != bound['sha256']:
                    raise ValueError('Published reproduction records disagree on a shared raw input')
                raw_bindings[source] = bound
    refs(geometry, 'geometry_input')
    recipient_receipt = load_json(recipient['receipt']['path'])
    refs(recipient_receipt, 'clean_recipient_proof')
    recipient_config = load_json(recipient_receipt['configuration']['path'])
    refs(recipient_config['inputs'], 'clean_recipient_input')
    for name, checksum in recipient_config['sources'].items():
        add(Path(recipient_config['repo'])/relative(name), checksum, purpose='clean_recipient_implementation')
    sizing_receipt = load_json(plan['sizing']['path'])
    refs(sizing_receipt.get('allocation', {}).get('scheduler_readback'), 'sizing_scheduler_readback')
    requirement_paths = [Path(ref['path']) for ref in plan['source'].values() if ref['path'].endswith('_requirements.txt')]
    seen_requirements = set()
    while requirement_paths:
        path = requirement_path(requirement_paths.pop())
        if path in seen_requirements:
            continue
        seen_requirements.add(path)
        add(path, purpose='pinned_python_requirements')
        for line in path.read_text().splitlines():
            if line.strip().startswith('-r '):
                included = line.strip()[3:].strip()
                if not included or Path(included).is_absolute():
                    raise ValueError(f'Requirements include must name a local relative path: {included}')
                requirement_paths.append(requirement_path(path.parent/included))
    source_root = BENCHMARK/'src/experiments'
    for name, checksum in stage['sources'].items():
        add(source_root/relative(name), checksum, purpose='radiation_implementation')
    protocol = load_json(stage['protocol']['path'])
    for name, checksum in protocol['freeze']['sources'].items():
        add(source_root/relative(name), checksum, purpose='frozen_detector_implementation')
    exports = {'calibration': [], 'evaluation': []}
    for purpose, entries in stage['inputs'].items():
        for entry in tqdm(entries, desc=f'Retained {purpose} inputs'):
            root = Path(entry['root']).resolve()
            source_receipt = root/'receipt.json'
            add(source_receipt, entry['receipt_sha256'], purpose=purpose+'_receipt')
            exported = load_json(source_receipt)
            report_path, resolver_path = root/'acceptance/report.json', root/'asset_resolver.json'
            add(report_path, exported['acceptance_sha256'], purpose=purpose+'_admission')
            add(resolver_path, exported['asset_resolver_sha256'], purpose=purpose+'_asset_resolver')
            report = load_json(report_path)
            for name, checksum in report.get('sources', {}).items():
                add(name, checksum, purpose=purpose+'_admission_support')
            for name, ref in report.get('external_sources', {}).items():
                add(name, ref['sha256'], purpose=purpose+'_admission_support')
            for name, ref in report.get('verified_links', {}).items():
                if ref['actual_sha256'] != ref['expected_sha256']:
                    raise ValueError('Observation admission contains a differing receipt link')
                add(Path(report['attempt'])/relative(name), ref['actual_sha256'], purpose=purpose+'_admission_support')
            roles = {}
            for role, ref in exported['roles'].items():
                path = (root/relative(ref['path'])).resolve()
                if not path.is_relative_to(root):
                    raise ValueError('Scoring window reference escapes its export')
                add(path, ref['sha256'], purpose=purpose+'_scorer_windows')
                roles[role] = {'original_path': str(path), 'decisions': ref['decisions'], 'window_steps': ref['window_steps']}
            resolver = load_json(resolver_path)
            for checksum, paths in tqdm(resolver.items(), desc=f'{purpose} RGB identities'):
                if not paths:
                    raise ValueError('Observation asset resolver has an empty source list')
                for path in paths:
                    add(path, checksum, purpose=purpose+'_rgb_identity')
            exports[purpose].append({'original_root': str(root), 'receipt': str(source_receipt), 'acceptance': str(report_path),
                                     'asset_resolver': str(resolver_path), 'roles': roles, 'condition': entry['condition']})
    sizing = Path(plan['sizing']['path']).parent
    for root in (sizing, sizing.parent):
        if all((root/f'evidence.{suffix}').is_file() for suffix in ('py', 'ipynb', 'html')):
            for name in ('evidence.py', 'evidence.ipynb', 'evidence.html', 'job_id.txt', 'submission.json', 'job.sbatch', 'notebook.log'):
                path = root/name
                if path.is_file():
                    add(path, purpose='completed_sizing_notebook')
            break
    result = {'schema': 'g2_retained_measurement_inputs_v1', 'measurement_plan': str(plan_path),
              'radiation_stage': plan['radiation']['path'], 'radiation_protocol': stage['protocol']['path'],
              'geometry_manifest': plan['geometry']['path'], 'sizing_receipt': plan['sizing']['path'],
              'radiation_exports': exports, 'event_streams': stage['event_streams'],
              'locations': {key: {**value, 'purposes': sorted(purposes.get(key, {'retained_evidence'}))} for key, value in sorted(locations.items())},
              'aliases': aliases, 'external_dependencies': external,
              'new_input_paths': len(set(locations)-initial), 'deduplicated_input_paths': len(aliases),
              'source_bytes_unchanged': True, 'offline_measurement_execution_verified': False,
              'scope': 'Every input read by the radiation scorer and event calculation and the bounded damage projection is mapped to retained bytes or a verified pinned shared dependency; historic provenance paths remain uninterpreted metadata',
              'resolution': 'Resolve each original path through locations and explicit original_dependency/new_supplement roots; never fall back to original private paths'}
    print(f'Measurement inputs inventoried paths={len(purposes)} aliases={len(aliases)} external={len(external)} private_fallback={False}', flush=True)
    return result


def resolve_retained(index, original_path, custody_roots):
    """Resolve a retained calculation input without opening the producer's original path."""
    location = index['locations'][str(original_path)]
    group = location['custody_group']
    if group in ('published_asset', 'pinned_environment', 'shared_raw'):
        path = Path(location['path'])
    else:
        root = Path(custody_roots[group]).resolve()
        path = (root/relative(location['retained_relative_path'])).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Retained input escapes the supplied custody root')
    if path.is_symlink() or path.stat().st_size != location['bytes'] or digest(path) != location['sha256']:
        raise ValueError(f'Retained measurement input changed: {path}')
    return path


def retained_radiation_inputs(index, custody_roots):
    """Load the exact scorer inputs through custody mappings without private-path fallback."""
    import json
    protocol = load_json(resolve_retained(index, index['radiation_protocol'], custody_roots))
    for purpose, entries in index['radiation_exports'].items():
        for number, entry in enumerate(entries):
            for role, value in entry['roles'].items():
                path = resolve_retained(index, value['original_path'], custody_roots)
                with path.open() as stream:
                    records = [json.loads(line) for line in stream if line.strip()]
                if len(records) != value['decisions']:
                    raise ValueError('Retained radiation input omitted declared decisions')
                print(f'Retained radiation loaded purpose={purpose} source={number} role={role} decisions={len(records)} path={path}', flush=True)
                yield protocol, purpose, number, role, records


def retained_event_streams(index, custody_roots):
    """Resolve evaluator-only event inputs for the unchanged CUDA timing calculation."""
    result = []
    for original in index['event_streams']:
        stream = dict(original)
        for name in ('episode', 'channels', 'applied', 'plan', 'realization', 'counts'):
            ref = original[name]
            stream[name] = {**ref, 'path': str(resolve_retained(index, ref['path'], custody_roots))}
        result.append(stream)
    return result


def retained_geometry_inputs(index, custody_roots, implementation):
    """Derive relocated geometry references while preserving every measured input byte."""
    original = load_json(resolve_retained(index, index['geometry_manifest'], custody_roots))
    implementation = Path(implementation).resolve()
    if digest(implementation) != original['implementation']['sha256']:
        raise ValueError('Recipient geometry implementation differs from measured source')
    def relocate(value):
        if isinstance(value, dict):
            if isinstance(value.get('path'), str) and Path(value['path']).is_absolute() and isinstance(value.get('sha256'), str):
                return {**value, 'path': str(resolve_retained(index, value['path'], custody_roots))}
            return {key: relocate(child) for key, child in value.items()}
        if isinstance(value, list):
            return [relocate(child) for child in value]
        return value
    result = relocate(original)
    result['sources'] = {ref['path']: ref for ref in result['sources'].values()}
    result['implementation'] = reference(implementation)
    return result


def prepare(original_request, observable_attempt, observable_output, recipient_receipt, output, destination=None, *, provenance=()):
    """Request standard exports and additive custody for verified task-scoped proof."""
    started = time.monotonic()
    job = os.environ['SLURM_JOB_ID']
    original_request, observable_attempt, observable_output, recipient_receipt, output = [Path(path).resolve() for path in (original_request, observable_attempt, observable_output, recipient_receipt, output)]
    if not job.isdecimal() or output.exists() or refusal(output):
        raise ValueError('Delivery supplement requires scheduled execution and a new authorized output')
    records = Path('/data/groups/benchmark/records').resolve()
    destination = Path(destination).resolve() if destination is not None else None
    if destination is not None and (destination == records or not destination.is_relative_to(records) or destination.exists()):
        raise ValueError('Supplement destination must be a new directory beneath Benchmark records')
    implementation = sources()
    original, prior_rows, original_signatures = original_dependency(original_request)
    measurements = observable_proof(observable_attempt, observable_output)
    recipient_attempt, recipient = clean_recipient_proof(recipient_receipt, original)
    roots = {'observable_measurements': observable_attempt, 'clean_recipient': recipient_attempt}
    prior_roots = [Path(path).resolve() for path in original['roots'].values()]
    all_roots = [*roots.values(), *prior_roots]
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in all_roots):
        raise ValueError('Supplement output overlaps an existing proof root')
    if any(left != right and (left.is_relative_to(right) or right.is_relative_to(left)) for left in all_roots for right in all_roots) or len(set(all_roots)) != len(all_roots):
        raise ValueError('Supplement proof roots overlap prior retained proof')
    rows, signatures = inventory(roots)
    metadata = {'dependency_request.json': original_request, 'dependency_inventory.csv': checked_reference(original['inventory']),
                'dependency_original_path_mapping.csv': checked_reference(original['original_path_mapping']),
                'clean_recipient_verification.json': recipient_receipt}
    indexed = {row['source'] for row in rows}
    for name, path in metadata.items():
        if str(path) in indexed:
            continue
        before = stamp(path)
        ref = reference(path)
        if stamp(path) != before:
            raise ValueError(f'Supplement metadata changed while hashing: {path}')
        rows.append({'package': 'delivery_metadata', 'source': str(path), 'retained_relative_path': str(Path('delivery_metadata')/name),
                     'bytes': ref['bytes'], 'sha256': ref['sha256']})
        signatures[str(path)] = before
        indexed.add(str(path))
    provenance_refs, provenance_aliases = [], []
    known = {(row['sha256'], int(row['bytes'])): {'custody_group': group, 'retained_relative_path': row['retained_relative_path'],
             'sha256': row['sha256'], 'bytes': int(row['bytes'])} for group, entries in (('new_supplement', rows), ('original_dependency', prior_rows)) for row in entries}
    for source in provenance:
        path = Path(source).absolute()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Supplemental preservation must name a regular file explicitly: {path}')
        path = path.resolve()
        before, ref = stamp(path), reference(path)
        if stamp(path) != before:
            raise ValueError(f'Supplemental preserved file changed: {path}')
        signatures[str(path)] = before
        provenance_refs.append(ref)
        if str(path) in indexed:
            continue
        existing = known.get((ref['sha256'], ref['bytes']))
        if existing is not None:
            provenance_aliases.append({'original_path': str(path), **existing})
            continue
        name = str(Path('supplemental_preserved_files')/ref['sha256']/path.name)
        rows.append({'package': 'supplemental_preserved_files', 'source': str(path), 'retained_relative_path': name,
                     'sha256': ref['sha256'], 'bytes': ref['bytes']})
        known[(ref['sha256'], ref['bytes'])] = {'custody_group': 'new_supplement', 'retained_relative_path': name, 'sha256': ref['sha256'], 'bytes': ref['bytes']}
        indexed.add(str(path))
    calculation_inputs = measurement_inventory(measurements, recipient, prior_rows, rows, signatures)
    indexed = {row['source'] for row in rows}
    if len(indexed) != len(rows) or len({row['retained_relative_path'] for row in rows}) != len(rows):
        raise ValueError('Supplement inventory repeats a source or custody member')
    total = sum(row['bytes'] for row in rows)
    threshold = int(os.environ.get('G2_CUSTODY_REVIEW_BYTES', str(100*1024*1024)))
    if threshold <= 0:
        raise ValueError('Custody review threshold must be positive')
    output.mkdir(parents=True)
    write(output/'measurement-inputs.json', calculation_inputs)
    write_csv(output/'custody_inventory.csv', ['package', 'source', 'retained_relative_path', 'bytes', 'sha256'], rows)
    mappings = [{'custody_group': group, 'original_path': row['source'], 'retained_relative_path': row['retained_relative_path'],
                 'sha256': row['sha256'], 'bytes': row['bytes']} for group, entries in (('original_dependency', prior_rows), ('new_supplement', rows)) for row in entries]
    mappings.extend(calculation_inputs['aliases'])
    mappings.extend(provenance_aliases)
    unique_mappings = {}
    for row in mappings:
        prior = unique_mappings.setdefault(row['original_path'], row)
        if prior['sha256'] != row['sha256'] or int(prior['bytes']) != int(row['bytes']):
            raise ValueError('Original-path mapping binds one source path to differing bytes')
    mappings = list(unique_mappings.values())
    write_csv(output/'original-path-mapping.csv', ['custody_group', 'original_path', 'retained_relative_path', 'sha256', 'bytes'], mappings)
    exports = [{'custody_group': 'original_dependency', **entry} for entry in original['exports']]
    for label, proof in (('observable_measurements', measurements), ('clean_recipient', recipient)):
        exports.append({'custody_group': 'new_supplement', 'package': label, 'notebook': proof['notebook']['files']['ipynb'],
                        'html': proof['notebook']['files']['html'], 'proposed_pdf_relative_path': str(Path('export')/label/'evidence.pdf'),
                        'pdf': None, 'status': 'pending_administrator_supported_export_and_page_review'})
    measured = measurements['measured_scope']
    pending = {'radiation_observable_time': not measured['radiation_operational_observability_measured'],
               'd112_clean_recipient_execution': False, 'standard_pdf_and_visual_review': True, 'sealed_custody': True}
    request = {'schema': 'g2_18_delivery_supplement_v1', 'tasks': ['G2-16', 'G2-18'], 'job': job,
               'status': 'prepared_not_exported_or_sealed', 'proposed_records_root': str(destination) if destination else None,
               'classification': 'CPU metadata, scheduler accounting and streamed hashes only; no image decoding or array computation',
               'files': len(rows), 'bytes': total, 'copied_files': 0, 'original_dependency_files': original['files'],
               'original_dependency_bytes': original['bytes'], 'combined_requested_bytes': original['bytes']+total,
               'inventory': reference(output/'custody_inventory.csv'), 'original_path_mapping': reference(output/'original-path-mapping.csv'),
               'measurement_inputs': reference(output/'measurement-inputs.json'),
               'external_measurement_dependencies': calculation_inputs['external_dependencies'],
               'supplemental_preserved_files': {'files': provenance_refs, 'acceptance_evidence': False,
                   'scope': 'Explicit additional files preserved verbatim; no source, failure or acceptance classification is inferred from the selection or filename'},
               'request_proof': {'retained_relative_path': 'request_proof',
                   'required_files': ['delivery_request.json', 'manifest.json', 'custody_inventory.csv', 'original-path-mapping.csv', 'measurement-inputs.json'],
                   'copy_rule': 'Retain this complete preparation output directory at request_proof in addition to every inventory member; bind manifest.json by its terminal proof digest',
                   'size_accounting': 'Inventory bytes exclude these control metadata files and PDFs; the final custody manifest must include their exact final sizes'},
               'roots': {label: str(root) for label, root in roots.items()},
               'retention_dependencies': {'original_delivery': {'request': reference(original_request), 'inventory': original['inventory'],
                   'original_path_mapping': original['original_path_mapping'], 'proposed_records_root': original['proposed_records_root'],
                   'files': original['files'], 'bytes': original['bytes'], 'must_be_retained_before_combined_delivery': True,
                   'copy_in_this_supplement': False}, 'g2_16_existing_seals': original['external_sealed_dependencies']},
               'observable_measurements': measurements, 'clean_recipient': recipient, 'exports': exports,
               'pending': pending, 'historical_pending_labels_preserved': original['pending_science_and_delivery'],
               'broader_follow_up': {'g2_19_rendered_damage_visibility': not measured['rendered_damage_observability_measured'],
                                     'scope': 'Narrow G2-18 preserves explicit unknown observable times; rendered visibility and physical detectability remain broader G2-19 measurement claims'},
               'task_accepted': False, 'scientific_acceptance': False, 'sealed_custody': False, 'pdf_exported': False,
               'administrator_size_review_required': total+original['bytes'] > threshold, 'size_review_threshold_bytes': threshold,
               'implementation': implementation,
               'custody_method': 'Retain the original dependency and this additive supplement with unchanged bytes; verify both inventories and resolve the explicit custody-group path mapping; do not rewrite historical acceptance receipts',
               'administrative_actions': ['standard PDF export from each executed notebook and visual review of every page',
                                          'authorize the recorded retention size and new records destinations',
                                          'verify both custody inventories and reproduce the portable loader at its sealed location'],
               'scope': 'G2-16 specification and guards plus G2-18 temporal observations; geometry diagnostics do not establish rendered damage visibility or whole-mission acceptance',
               'authority': 'Request preparation only; prior one-time G2-16 export and retention approval does not authorize new G2-18 writes',
               'elapsed_s': time.monotonic()-started}
    if sources() != implementation or (destination is not None and destination.exists()):
        raise ValueError('Delivery implementation changed or proposed custody destination appeared')
    expected_files = {row['source'] for row in rows if row['package'] in roots}
    if {str(path) for root in roots.values() for path in files(root)} != expected_files:
        raise ValueError('Supplement proof membership changed before finalization')
    if any(stamp(Path(path)) != value for path, value in {**original_signatures, **signatures}.items()):
        raise ValueError('Original or supplement evidence changed before request finalization')
    write(output/'delivery_request.json', request)
    manifest = {path.name: {key: value for key, value in reference(path).items() if key != 'path'} for path in sorted(output.iterdir())}
    write(output/'manifest.json', manifest)
    print(f'Delivery supplement prepared new_files={len(rows)} new_bytes={total} dependency_bytes={original["bytes"]} pending={pending} output={output}', flush=True)
    return request


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-request', required=True, type=Path)
    parser.add_argument('--observable-attempt', required=True, type=Path)
    parser.add_argument('--observable-output', required=True, type=Path)
    parser.add_argument('--recipient-receipt', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--provenance-file', type=Path, action='append', default=[])
    args = parser.parse_args()
    prepare(args.original_request, args.observable_attempt, args.observable_output, args.recipient_receipt, args.output, args.destination, provenance=args.provenance_file)
