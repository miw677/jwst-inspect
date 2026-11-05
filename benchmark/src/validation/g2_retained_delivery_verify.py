"""Verify retained delivery chains using custody mappings without producer-path fallback."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import time

import jupytext
from tqdm import tqdm


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def relative(value):
    path = Path(value)
    if not value or path.is_absolute() or '..' in path.parts or str(path) != value:
        raise ValueError(f'Unsafe retained member: {value}')
    return path


def member(root, name):
    root, path = Path(root).resolve(), relative(name)
    for count in range(1, len(path.parts)+1):
        if (root/Path(*path.parts[:count])).is_symlink():
            raise ValueError(f'Retained member contains a symlink: {root/path}')
    result = (root/path).resolve()
    if not result.is_relative_to(root) or not stat.S_ISREG(result.stat().st_mode):
        raise ValueError(f'Retained member is not an ordinary contained file: {result}')
    return result


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


class Resolver:
    """Open only inventoried custody members and explicitly pinned shared dependencies."""

    def __init__(self, index, mapping, roots, external_seals):
        self.locations = dict(index['locations'])
        self.roots = roots
        self.verified = {}
        self.active = set()
        for row in mapping:
            location = {key: row[key] for key in ('custody_group', 'retained_relative_path', 'sha256')}
            location['bytes'] = int(row['bytes'])
            prior = self.locations.setdefault(row['original_path'], location)
            if prior['sha256'] != location['sha256'] or int(prior['bytes']) != location['bytes']:
                raise ValueError('Retained path mapping disagrees with the input index')
        for ref in external_seals.values():
            self.locations.setdefault(ref['path'], {**ref, 'custody_group': 'existing_seal'})

    def check(self, path, checksum, size=None):
        path = Path(path)
        before = path.stat()
        signature = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        if path.is_symlink() or not stat.S_ISREG(before.st_mode) or (size is not None and before.st_size != int(size)):
            raise ValueError(f'Retained file type or size differs: {path}')
        prior = self.verified.get(str(path))
        if prior is None:
            if digest(path) != checksum:
                raise ValueError(f'Retained file hash differs: {path}')
            self.verified[str(path)] = (signature, checksum)
        elif prior != (signature, checksum):
            raise ValueError(f'Retained file changed or has contradictory hashes: {path}')
        after = path.stat()
        if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError(f'Retained file changed during verification: {path}')
        return path

    def file(self, original, checksum=None, size=None):
        original = str(original)
        if original not in self.locations:
            raise ValueError(f'Retained path has no declared mapping; private fallback refused: {original}')
        location = self.locations[original]
        if checksum is not None and checksum != location['sha256'] or size is not None and int(size) != int(location['bytes']):
            raise ValueError(f'Retained reference differs from its mapping: {original}')
        group = location['custody_group']
        if group in self.roots:
            path = member(self.roots[group], location['retained_relative_path'])
        else:
            path = Path(location['path'])
            allowed = {'published_asset': '/data/shared/assets', 'pinned_environment': '/data/shared/containers',
                       'shared_raw': '/data/shared/raw', 'existing_seal': '/data/groups/benchmark/records'}
            if group not in allowed or not path.is_relative_to(allowed[group]):
                raise ValueError(f'External dependency is outside its declared shared class: {original}')
            path = member(Path(allowed[group]), str(path.relative_to(allowed[group])))
        self.check(path, location['sha256'], location['bytes'])
        if group not in self.roots and original not in self.active:
            self.active.add(original)
            if group == 'published_asset':
                version = Path(location['version_root'])
                if 'versions' not in version.parts or 'current' in version.parts or not path.is_relative_to(version):
                    raise ValueError('External asset is not a pinned publication version')
                self.ref(location['publication'])
                manifest = self.ref(location['publication_manifest'])
                if str(path) not in (location['publication']['path'], location['publication_manifest']['path']):
                    rows = {row['path']: row for row in csv_rows(manifest)}
                    row = rows.get(str(path.relative_to(version)))
                    if row is None or row['sha256'] != location['sha256'] or int(row['bytes']) != int(location['bytes']):
                        raise ValueError('External asset differs from its published member census')
            if group == 'shared_raw':
                reproduction = self.document(location['reproduce'])
                if reproduction.get('schema') != 'jwst-asset-reproduce-v1' or not any(row.get('path') == original and row.get('sha256') == location['sha256'] for row in reproduction['inputs']):
                    raise ValueError('Raw dependency lacks its published reproduction binding')
        return path

    def ref(self, value):
        return self.file(value['path'], value['sha256'], value.get('bytes'))

    def document(self, value):
        return load(self.ref(value))

    def refs(self, value):
        if isinstance(value, dict):
            if isinstance(value.get('path'), str) and Path(value['path']).is_absolute() and isinstance(value.get('sha256'), str):
                self.ref(value)
            else:
                for child in value.values():
                    self.refs(child)
        elif isinstance(value, list):
            for child in value:
                self.refs(child)

    def at(self, original_root, name, checksum=None):
        return self.file(str(Path(original_root)/relative(name)), checksum)

    def unchanged(self):
        for name, (expected, checksum) in self.verified.items():
            self.check(Path(name), checksum, expected[2])


def accounting(value, job=None):
    """Require stored successful accounting and additionally inspect live records when present."""
    if isinstance(value, list):
        rows = value
        job = str(job)
    else:
        job = str(value['job'])
        command = value['command']
        columns = next(part.split('=', 1)[1].split(',') for part in command if part.startswith('--format='))
        text = value.get('accounting', value.get('raw', ''))
        parsed = [dict(zip(columns, line.split('|'), strict=False)) for line in text.splitlines() if line.strip()]
        rows = [[row['JobID'], row['State'], row['ExitCode']] for row in parsed]
    if not job.isdecimal() or not any(row[0] == job for row in rows) or not any(row[0] == job+'.batch' for row in rows) or any(row[1:3] != ['COMPLETED', '0:0'] for row in rows):
        raise ValueError(f'Retained accounting is not successful for every job step: {job}')
    command = ['sacct', '-j', job, '--noheader', '--parsable2', '--format=JobID,State,ExitCode']
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        current = [line.split('|')[:3] for line in result.stdout.splitlines() if line.strip()]
        if result.returncode == 0 and current:
            if not any(row[0] == job for row in current) or any(row[1:3] != ['COMPLETED', '0:0'] for row in current):
                raise ValueError(f'Current accounting contradicts retained success: {job}: {result.stdout}')
            return {'job': job, 'mode': 'retained_and_current', 'command': command, 'accounting': result.stdout}
        reason = result.stderr or 'No current scheduler rows'
    except FileNotFoundError as error:
        reason = str(error)
    return {'job': job, 'mode': 'retained_success_only', 'current_unavailable_reason': reason, 'retained': value}


def notebook(resolver, proof, source_sha=None):
    paths = {name: resolver.ref(ref) for name, ref in proof['files'].items()}
    authored = jupytext.read(paths['py'], fmt='py:percent')
    executed = load(paths['ipynb'])
    cells = [cell for cell in executed['cells'] if cell['cell_type'] == 'code']
    if not cells or any(cell['execution_count'] is None or not cell['outputs'] or any(out['output_type'] == 'error' for out in cell['outputs']) for cell in cells):
        raise ValueError('Retained notebook has incomplete execution or error outputs')
    actual = [cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source']) for cell in executed['cells']]
    if actual != [cell['source'] for cell in authored.cells] or not paths['html'].stat().st_size:
        raise ValueError('Retained notebook source parity or HTML export failed')
    if len(cells) != proof['code_cells'] or source_sha is not None and digest(paths['py']) != source_sha:
        raise ValueError('Retained notebook differs from its source-bound proof')
    return {'code_cells': len(cells), 'source_parity': True, 'complete_outputs': True}


def runtime(resolver, original_output, record):
    root = Path(original_output)/relative(record['path'])
    sealed = load(resolver.at(root, 'runtime_receipt.json', record['receipt_sha256']))
    if sealed != {key: value for key, value in record.items() if key != 'receipt_sha256'} or sealed.get('schema') != 'g2_radiation_runtime_v1' or sealed['status'] != 'completed':
        raise ValueError('Retained runtime did not complete or differs from its enclosing receipt')
    required = {'allocation.json', 'progress.jsonl', 'telemetry.jsonl'}
    if set(sealed['files']) != required or sealed['sampler_error'] is not None or sealed['failure'] is not None:
        raise ValueError('Retained runtime contains failure or incomplete evidence')
    paths = {name: resolver.at(root, name, checksum) for name, checksum in sealed['files'].items()}
    if load(paths['allocation.json']) != sealed['allocation']:
        raise ValueError('Retained runtime allocation changed')
    samples = [json.loads(line) for line in paths['telemetry.jsonl'].read_text().splitlines()]
    for row in samples:
        value = row['process_mib']
        available = row['process_memory_available']
        if type(available) is not bool or available and (type(value) not in (int, float) or not math.isfinite(value) or value < 0) or not available and value is not None:
            raise ValueError('Retained runtime memory availability is inconsistent')
    available = sum(row['process_memory_available'] is True for row in samples)
    if not samples or len(samples) != sealed['samples'] or available != sealed['process_memory_samples'] or len(samples)-available != sealed['process_memory_unavailable_samples'] or sealed['process_memory_coverage_complete'] != (available == len(samples)):
        raise ValueError('Retained runtime sample census differs')
    progress = [json.loads(line) for line in paths['progress.jsonl'].read_text().splitlines()]
    if not progress or progress[-1]['phase'] != 'complete':
        raise ValueError('Retained runtime progress never completed')
    return {'samples': len(samples), 'process_memory_unavailable_samples': len(samples)-available, 'completed': True}


def measurement(resolver, request):
    proof = request['observable_measurements']
    result = resolver.document(proof['receipt'])
    if result.get('schema') != 'g2_observable_measurements_v1' or result['status'] != 'completed' or not result['all_pilot_windows_scored'] or not result['all_delivered_damage_views_measured']:
        raise ValueError('Retained observable measurement is incomplete')
    plan = resolver.document(result['manifest'])
    resolver.refs(plan)
    radiation = resolver.document(result['radiation'])
    geometry = resolver.document(result['geometry'])
    stage = resolver.document(plan['radiation'])
    protocol = resolver.document(stage['protocol'])
    resolver.refs(stage)
    geometry_inputs = resolver.document(plan['geometry'])
    resolver.refs(geometry_inputs)
    for name, checksum in radiation['files'].items():
        resolver.at(Path(result['radiation']['path']).parent, name, checksum)
    resolver.refs(geometry)
    identity = radiation['identity']
    expected = {'stage_sha256': plan['radiation']['sha256'], 'protocol_sha256': stage['protocol']['sha256'],
                'sources': stage['sources'], 'frozen_sources': protocol['freeze']['sources'],
                'torch': plan['native_torch'], 'cuda': plan['native_cuda'], 'batch_rows': plan['selected_batch_rows']}
    if identity != expected or geometry['inputs']['sha256'] != plan['geometry']['sha256'] or geometry['frames'] != plan['geometry_frames'] or geometry['batch_frames'] != plan['geometry_batch']['value']:
        raise ValueError('Retained stage identity, geometry census or selected operating point differs')
    if any(value['job_id'] != result['job_id'] for value in (radiation, geometry)):
        raise ValueError('Retained measurement stages belong to different jobs')
    totals = {'calibration': 0, 'evaluation': 0}
    for purpose, entries in stage['inputs'].items():
        for entry in entries:
            root = Path(entry['root'])
            exported = load(resolver.at(root, 'receipt.json', entry['receipt_sha256']))
            resolver.at(root, 'acceptance/report.json', exported['acceptance_sha256'])
            resolver.at(root, 'asset_resolver.json', exported['asset_resolver_sha256'])
            for ref in exported['roles'].values():
                path = resolver.at(root, ref['path'], ref['sha256'])
                with path.open() as stream:
                    count = sum(bool(line.strip()) for line in stream)
                if count != ref['decisions']:
                    raise ValueError('Retained scorer input decision census differs')
                totals[purpose] += count
    if totals != {'calibration': radiation['calibration_decisions'], 'evaluation': radiation['evaluation_decisions']}:
        raise ValueError('Retained scoring outputs omit declared decisions')
    threshold = load(resolver.at(Path(result['radiation']['path']).parent, 'threshold.json', radiation['files']['threshold.json']))
    if threshold['identity'] != identity or threshold['inputs'] != stage['bindings']['calibration'] or not radiation['threshold_frozen_before_evaluation']:
        raise ValueError('Retained threshold is not bound to the independent frozen calibration')
    if stage['original_full_evaluation_admitted'] != radiation['original_full_evaluation_admitted'] or stage['original_full_evaluation_reasons'] != radiation['original_full_evaluation_reasons']:
        raise ValueError('Retained measurements changed the original full-evaluation decision')
    native = runtime(resolver, Path(proof['receipt']['path']).parent, result['runtime'])
    sizing = resolver.document(plan['sizing'])
    resolver.refs(sizing.get('allocation', {}))
    if sizing.get('schema') != 'g2_observable_cuda_sizing_v1' or not sizing['measurement_qualified'] or not sizing['checks'] or not all(sizing['checks'].values()):
        raise ValueError('Retained sizing qualification failed')
    points = sizing['points']
    if not points or len({row['batch_rows'] for row in points}) != len(points) or len({row['scores_sha256'] for row in points}) != 1:
        raise ValueError('Retained sizing ladder is incomplete or changes score bytes')
    sizing_root = Path(plan['sizing']['path']).parent
    for point in points:
        base = sizing_root/f'batch_{point["batch_rows"]}'
        if load(resolver.at(base, 'point.json')) != point or not point['process_memory_available'] or point['rows'] <= 0 or point['elapsed_s'] <= 0 or point['valid_output_rows_s'] != point['rows']/point['elapsed_s']:
            raise ValueError('Retained sizing point lacks matching throughput and memory evidence')
        resolver.at(base, 'scores.json', point['scores_sha256'])
    best = max(points, key=lambda row: (row['valid_output_rows_s'], row['batch_rows']))
    if sizing['selected_batch_rows'] != best['batch_rows'] or plan['selected_batch_rows'] != best['batch_rows'] or sizing['allocation']['expected_uuid'] != plan['device']['uuid']:
        raise ValueError('Retained operating point differs from the measured best point or device')
    runtime(resolver, sizing_root, sizing['runtime'])
    scheduler = {'measurement': accounting(proof['accounting']), 'sizing': accounting(plan['sizing_accounting'], sizing['job'])}
    evidence = resolver.document(proof['proof'])
    if evidence['measurement'] != proof['receipt'] or evidence['radiation'] != result['radiation'] or evidence['geometry'] != result['geometry'] or evidence['job_id'] != result['job_id'] or not evidence['all_declared_inputs_processed']:
        raise ValueError('Retained notebook summary differs from its complete measurements')
    resolver.refs(evidence)
    source = next(ref['sha256'] for name, ref in plan['source'].items() if name.endswith('/notebooks/g2_observable_measurements.py'))
    notebook(resolver, proof['notebook'], source)
    if bool(result.get('radiation_cache_import')) != bool(plan.get('radiation_cache')):
        raise ValueError('Retained radiation cache recovery evidence is missing')
    if result.get('radiation_cache_import'):
        imported = resolver.document(result['radiation_cache_import'])
        resolver.refs(imported)
        if imported['source'] != plan['radiation_cache'] or imported['job_id'] != result['job_id'] or imported['reports_reused'] is not False or set(imported['copied']) != set(imported['source']['files']):
            raise ValueError('Retained cache recovery lost original checkpoint provenance')
        if any(ref['sha256'] != imported['source']['files'][name]['sha256'] for name, ref in imported['copied'].items()):
            raise ValueError('Retained recovered checkpoints differ from original bytes')
    return {'job': result['job_id'], 'decisions': totals, 'runtime': native, 'accounting': scheduler,
            'radiation_operational_observability_measured': result['radiation_operational_observability_measured'],
            'rendered_damage_observability_measured': result['rendered_damage_observability_measured'],
            'full_trajectory_acceptance': result['full_trajectory_acceptance']}


def clean_recipient(resolver, request):
    proof = request['clean_recipient']
    terminal = resolver.document(proof['receipt'])
    if terminal.get('schema') != 'g2_clean_recipient_verification_v1' or not all(terminal.get(key) is True for key in ('d112_clean_execution_qualified', 'compatibility_verified', 'execution_verified')):
        raise ValueError('Retained clean recipient did not qualify')
    execution, config = resolver.document(terminal['execution']), resolver.document(terminal['configuration'])
    context = resolver.document(terminal['isolated_context'])
    resolver.refs(execution)
    resolver.refs(config['inputs'])
    if execution['configuration'] != terminal['configuration'] or execution['files']['context.json'] != terminal['isolated_context']:
        raise ValueError('Retained clean execution references changed')
    for name, checksum in config['sources'].items():
        resolver.at(config['repo'], name, checksum)
    for name, checksum in config['export_files'].items():
        resolver.at(config['source_export'], name, checksum)
    for ref in context['consumer_modules'].values():
        resolver.ref(ref)
    for key in ('isolated', 'ignore_environment', 'no_user_site', 'bytecode_disabled', 'empty_cwd_before_and_after', 'pythonpath_absent', 'pythonhome_absent'):
        if context[key] is not True:
            raise ValueError(f'Retained isolated consumer check failed: {key}')
    if context['export_files'] != config['export_files'] or context['source_commit'] != config['commit'] or execution['source_commit'] != config['commit'] or context['denied_roots'] != config['denied_roots']:
        raise ValueError('Retained clean source export or producer-denial identity differs')
    if {name: row['version'] for name, row in context['packages'].items()} != config['environment']:
        raise ValueError('Retained clean interpreter package versions differ from pins')
    child = resolver.document(execution['files']['recipient.json'])
    expected = resolver.document(config['inputs']['expected.json'])
    producer = resolver.document(config['inputs']['verification.json'])
    bundle = resolver.document(config['inputs']['bundle.json'])
    if child['streams'] != expected or not child['matched_original'] or child['denied_producer_roots'] != len(config['denied_roots']):
        raise ValueError('Retained clean replay differs from the complete original fingerprints')
    count = sum(row['windows'] for row in expected.values())
    if any(row['windows'] != count or row['streams'] != len(expected) for row in (execution, terminal, producer)):
        raise ValueError('Retained clean recipient window census differs from original proof')
    if child['manifest_sha256'] != config['inputs']['bundle.json']['sha256'] or terminal['bundle_manifest_sha256'] != child['manifest_sha256'] or producer['bundle_manifest_sha256'] != child['manifest_sha256']:
        raise ValueError('Retained clean recipient used another portable bundle')
    bundle_root = Path(config['inputs']['bundle.json']['path']).parent
    for name, ref in bundle['files'].items():
        resolver.file(str(bundle_root/relative(name)), ref['sha256'], ref['bytes'])
    if bundle['implementation'] != config['consumer'] or producer['implementation'] != config['consumer']:
        raise ValueError('Retained portable consumer implementation changed')
    live = resolver.document(execution['files']['allocation.json'])
    if live['state'] != 'RUNNING' or live['job'] != execution['job'] or any(live[key] != execution['receiver'][key] or context[key] != execution['receiver'][key] for key in ('account', 'uid')):
        raise ValueError('Retained receiving account differs from the actual allocated owner')
    if any(row['job'] != execution['job'] for row in (context, child, terminal['accounting'])) or context['process_id'] != child['process_id']:
        raise ValueError('Retained clean process and terminal scheduler identity differ')
    if terminal['different_account'] != (execution['receiver']['account'] != config['producer']['account']):
        raise ValueError('Retained clean proof changed its truthful account distinction')
    notebook(resolver, proof['notebook'], config['sources']['benchmark/notebooks/g2_clean_recipient.py'])
    return {'job': execution['job'], 'windows': count, 'streams': len(expected), 'fingerprints_match': True,
            'd112_clean_execution_qualified': True, 'different_account': terminal['different_account'],
            'accounting': accounting(terminal['accounting']), 'new_consumer_execution': False}


def verify(request_path, manifest_sha256, original_root, supplement_root):
    """Verify complete retained inventories and claim chains without reopening private producers."""
    started = time.monotonic()
    roots = {'original_dependency': Path(original_root).resolve(), 'new_supplement': Path(supplement_root).resolve()}
    if any(a != b and (left.is_relative_to(right) or right.is_relative_to(left)) for a, left in roots.items() for b, right in roots.items()) or len(set(roots.values())) != len(roots):
        raise ValueError('Original and supplemental retained roots overlap')
    request_path = Path(request_path).resolve()
    control = roots['new_supplement']/'request_proof'
    if request_path != member(control, 'delivery_request.json') or digest(member(control, 'manifest.json')) != manifest_sha256:
        raise ValueError('Retained request or externally supplied control manifest hash differs')
    manifest = load(control/'manifest.json')
    required = {'delivery_request.json', 'custody_inventory.csv', 'original-path-mapping.csv', 'measurement-inputs.json'}
    if set(manifest) != required:
        raise ValueError('Retained request control manifest has an incomplete or ambiguous census')
    for name, ref in manifest.items():
        path = member(control, name)
        if digest(path) != ref['sha256'] or path.stat().st_size != ref['bytes']:
            raise ValueError('Retained request control file differs from its trusted manifest')
    request = load(request_path)
    if request.get('schema') != 'g2_18_delivery_supplement_v1':
        raise ValueError('Unsupported retained delivery request')
    index = load(control/'measurement-inputs.json')
    if index.get('schema') != 'g2_retained_measurement_inputs_v1':
        raise ValueError('Unsupported retained measurement input index')
    resolver = Resolver(index, csv_rows(control/'original-path-mapping.csv'), roots, request['retention_dependencies']['g2_16_existing_seals'])
    for key, name in (('inventory', 'custody_inventory.csv'), ('original_path_mapping', 'original-path-mapping.csv'), ('measurement_inputs', 'measurement-inputs.json')):
        ref = request[key]
        if ref['sha256'] != manifest[name]['sha256'] or ref['bytes'] != manifest[name]['bytes']:
            raise ValueError('Request controls disagree with their own references')
        resolver.locations[ref['path']] = {'custody_group': 'new_supplement', 'retained_relative_path': str(Path('request_proof')/name), **manifest[name]}
    prior_ref = request['retention_dependencies']['original_delivery']
    prior = resolver.document(prior_ref['request'])
    census = {}
    for group, ref, expected in (('original_dependency', prior['inventory'], prior), ('new_supplement', request['inventory'], request)):
        rows = csv_rows(resolver.ref(ref))
        if not rows or len({row['source'] for row in rows}) != len(rows) or len({row['retained_relative_path'] for row in rows}) != len(rows):
            raise ValueError('Retained inventory is empty or duplicates members')
        total = sum(int(row['bytes']) for row in rows)
        if len(rows) != expected['files'] or total != expected['bytes']:
            raise ValueError('Retained inventory census differs from the prepared request')
        for row in tqdm(rows, desc=f'Verify {group}'):
            path = member(roots[group], row['retained_relative_path'])
            resolver.check(path, row['sha256'], row['bytes'])
            resolver.file(row['source'], row['sha256'], row['bytes'])
        census[group] = {'files': len(rows), 'bytes': total}
        print(f'Retained inventory complete group={group} files={len(rows)} bytes={total}', flush=True)
    for name in index['locations']:
        resolver.file(name)
    for ref in request['retention_dependencies']['g2_16_existing_seals'].values():
        resolver.ref(ref)
    for proof in prior['notebooks'].values():
        notebook(resolver, proof)
    original_accounting = {key: accounting(value) for key, value in prior['accounting'].items()}
    measured = measurement(resolver, request)
    recipient = clean_recipient(resolver, request)
    resolver.unchanged()
    result = {'schema': 'g2_retained_delivery_verification_v1', 'verified': True, 'request_manifest_sha256': manifest_sha256,
              'request_sha256': manifest['delivery_request.json']['sha256'], 'roots': {key: str(value) for key, value in roots.items()},
              'inventories': census, 'verified_unique_files': len(resolver.verified), 'original_private_fallback': False,
              'observable_measurements': measured, 'clean_recipient': recipient, 'original_accounting': original_accounting,
              'current_job': os.environ.get('SLURM_JOB_ID'), 'elapsed_s': time.monotonic()-started,
              'new_consumer_execution': False, 'cuda_measurements_recomputed': False, 'pdf_visual_review_verified': False,
              'sealed_custody': False, 'task_accepted': False,
              'scope': 'Complete retained byte and source-bound evidence verification; unchanged historical claims, no new inference, consumer execution, PDF review or sealing claim'}
    print(f'Retained delivery verified files={result["verified_unique_files"]} windows={recipient["windows"]} private_fallback={False} elapsed_s={result["elapsed_s"]}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--original-root', required=True, type=Path)
    parser.add_argument('--supplement-root', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.request, args.manifest_sha256, args.original_root, args.supplement_root), sort_keys=True), flush=True)
