"""Prepare additive G2-18 export and custody requests without copying retained bytes."""
import argparse
import csv
import os
from pathlib import Path
import stat
import time

from tqdm import tqdm

from g2_18_acceptance_review import BENCHMARK, checked_reference, digest, implementation, load_json, member, notebook, reference, refusal, successful_job, write


def files(root):
    """Reject symlinks and special files before enumerating a complete source root."""
    result = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Custody source contains a symlink: {path}')
        if path.is_file():
            result.append(path)
        elif not path.is_dir():
            raise ValueError(f'Custody source contains a special file: {path}')
    return result


def stamp(path):
    """Detect concurrent source changes while streaming an unchanged custody inventory."""
    value = path.stat()
    if not stat.S_ISREG(value.st_mode):
        raise ValueError(f'Custody member is not a regular file: {path}')
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def inventory(roots):
    """Hash every file once and refuse a changing source tree."""
    cadence = int(os.environ.get('G2_DELIVERY_PROGRESS_FILES', '500'))
    if cadence <= 0:
        raise ValueError('Delivery progress cadence must be positive')
    rows, signatures, original = [], {}, {}
    for label, root in roots.items():
        original[label] = files(root)
        print(f'Custody inventory start package={label} root={root} files={len(original[label])}', flush=True)
        for path in tqdm(original[label], desc=label):
            before = stamp(path)
            checksum = digest(path)
            if stamp(path) != before:
                raise ValueError(f'Custody source changed while hashing: {path}')
            signatures[str(path)] = before
            rows.append({'package': label, 'source': str(path),
                         'retained_relative_path': str(Path(label)/path.relative_to(root)),
                         'bytes': before[2], 'sha256': checksum})
            if len(rows) % cadence == 0:
                print(f'Custody inventory progress files={len(rows)} latest={path}', flush=True)
    for label, root in roots.items():
        if files(root) != original[label]:
            raise ValueError(f'Custody source membership changed: {root}')
    if any(stamp(Path(path)) != value for path, value in signatures.items()):
        raise ValueError('Custody source changed before inventory completion')
    print(f'Custody inventory complete files={len(rows)} bytes={sum(row["bytes"] for row in rows)}', flush=True)
    return rows, signatures


def verify_manifest(root, path, indexed):
    """Bind nested proof manifests to the complete original-byte inventory."""
    manifest = load_json(path)
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError(f'Custody proof manifest is empty or malformed: {path}')
    for name, ref in manifest.items():
        candidate = member(root, name)
        row = indexed.get(str(candidate))
        if row is None or row['sha256'] != ref['sha256'] or row['bytes'] != ref['bytes']:
            raise ValueError(f'Custody proof member differs from its manifest: {candidate}')
    return {'manifest': reference(path), 'verified_members': len(manifest)}


def write_csv(path, fields, rows):
    """Atomically retain a complete inventory or original-path mapping."""
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare(review, portable, acceptance, output, destination=None):
    """Verify completed proof and prepare a new administrative request only."""
    started = time.monotonic()
    job = os.environ['SLURM_JOB_ID']
    roots = {'temporal_review': Path(review).resolve(), 'portable_proof': Path(portable).resolve(),
             'acceptance_review': Path(acceptance).resolve()}
    output = Path(output).resolve()
    destination = Path(destination).resolve() if destination is not None else None
    records = Path('/data/groups/benchmark/records').resolve()
    if destination is not None and (destination == records or not destination.is_relative_to(records) or destination.exists()):
        raise ValueError('Proposed custody destination must be a new directory beneath Benchmark records')
    if output.exists() or refusal(output) or any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots.values()):
        raise ValueError('Delivery request must be fresh, authorized and separate from unchanged proof roots')
    if any(a != b and (first.is_relative_to(second) or second.is_relative_to(first)) for a, first in roots.items() for b, second in roots.items()):
        raise ValueError('Custody proof roots overlap and would duplicate retained packages')
    receipt_path = roots['acceptance_review']/'result/receipt.json'
    accepted = load_json(receipt_path)
    expected_checks = {'g2_16_specification_and_guard', 'g2_16_existing_export_and_custody',
                       'g2_18_temporal_pilot_and_event_coverage', 'g2_18_conditional_timing_and_residuals',
                       'g2_18_current_consumer_replay'}
    if accepted.get('schema') != 'g2_task_acceptance_review_v1' or set(accepted.get('checks', {})) != expected_checks or not all(value is True for value in accepted['checks'].values()):
        raise ValueError('Delivery preparation requires the successful task evidence audit')
    if accepted['task_accepted'] is not False or accepted['complete_delivery'] is not False:
        raise ValueError('Source audit unexpectedly upgrades task or delivery acceptance')
    if accepted['consumer'] != implementation():
        raise ValueError('Task audit consumer source changed before delivery preparation')
    for name, checksum in accepted['implementation'].items():
        if digest(member(BENCHMARK.parent, name)) != checksum:
            raise ValueError(f'Task audit implementation changed: {name}')
    for ref in accepted['inputs'].values():
        checked_reference(ref)
    required_inputs = {'review': roots['temporal_review']/'result/receipt.json',
                       'review_manifest': roots['temporal_review']/'proof_manifest.json',
                       'portable': roots['portable_proof']/'result/verification.json',
                       'portable_manifest': roots['portable_proof']/'proof_manifest.json',
                       'bundle': roots['portable_proof']/'result/recipient_bundle/bundle.json'}
    if any(Path(accepted['inputs'][name]['path']).resolve() != path for name, path in required_inputs.items()):
        raise ValueError('Requested custody roots do not belong to the accepted replay')
    summary = load_json(roots['acceptance_review']/'summary.json')
    if summary['receipt_sha256'] != digest(receipt_path) or summary['job'] != accepted['job'] or summary['checks'] != accepted['checks'] or summary['pending'] != accepted['pending']:
        raise ValueError('Acceptance notebook summary differs from its completed audit')
    review_receipt = load_json(required_inputs['review'])
    portable_receipt = load_json(required_inputs['portable'])
    jobs = {'temporal_review': review_receipt['job'], 'portable_proof': portable_receipt['job'], 'acceptance_review': accepted['job']}
    accounting = {label: successful_job(identifier) for label, identifier in jobs.items()}
    notebooks = {label: notebook(root) for label, root in roots.items()}
    rows, signatures = inventory(roots)
    indexed = {row['source']: row for row in rows}
    manifests = {}
    for label in ('temporal_review', 'portable_proof'):
        root = roots[label]
        manifests[label] = verify_manifest(root, root/'proof_manifest.json', indexed)
    root = roots['acceptance_review']
    manifests['acceptance_result'] = verify_manifest(root/'result', root/'result/manifest.json', indexed)
    if (root/'proof_manifest.json').exists():
        manifests['acceptance_proof'] = verify_manifest(root, root/'proof_manifest.json', indexed)
    bundle_root = roots['portable_proof']/'result/recipient_bundle'
    bundle = load_json(bundle_root/'bundle.json')
    if bundle['schema'] != 'g2_18_portable_bundle_v1' or bundle['implementation'] != implementation() or digest(bundle_root/'bundle.json') != portable_receipt['bundle_manifest_sha256']:
        raise ValueError('Portable custody bundle identity changed')
    actual = {str(path.relative_to(bundle_root)) for path in files(bundle_root)}
    if actual != set(bundle['files'])|{'bundle.json'}:
        raise ValueError('Portable custody bundle has missing or unlisted members')
    for name, ref in bundle['files'].items():
        row = indexed[str(member(bundle_root, name))]
        if row['sha256'] != ref['sha256'] or row['bytes'] != ref['bytes']:
            raise ValueError(f'Portable custody bundle member changed: {name}')
    output.mkdir(parents=True)
    fields = ['package', 'source', 'retained_relative_path', 'bytes', 'sha256']
    write_csv(output/'custody_inventory.csv', fields, rows)
    mapping = [{'original_path': row['source'], 'retained_relative_path': row['retained_relative_path'],
                'sha256': row['sha256'], 'bytes': row['bytes']} for row in rows]
    write_csv(output/'original-path-mapping.csv', ['original_path', 'retained_relative_path', 'sha256', 'bytes'], mapping)
    threshold = int(os.environ.get('G2_CUSTODY_REVIEW_BYTES', str(100*1024*1024)))
    if threshold <= 0:
        raise ValueError('Custody review threshold must be positive')
    total = sum(row['bytes'] for row in rows)
    exports = [{'package': label, 'notebook': evidence['files']['ipynb'], 'html': evidence['files']['html'],
                'proposed_pdf_relative_path': str(Path('export')/label/'evidence.pdf'),
                'pdf': None, 'status': 'pending_administrator_supported_export_and_page_review'} for label, evidence in notebooks.items()]
    request = {'schema': 'g2_18_delivery_preparation_v1', 'task': 'G2-18', 'job': job,
               'status': 'prepared_not_exported_or_sealed', 'proposed_records_root': str(destination) if destination else None,
               'classification': 'CPU metadata, scheduler accounting and streamed file hashes only; no image decoding or array work',
               'files': len(rows), 'bytes': total, 'copied_files': 0, 'inventory': reference(output/'custody_inventory.csv'),
               'original_path_mapping': reference(output/'original-path-mapping.csv'), 'roots': {label: str(root) for label, root in roots.items()},
               'proof_manifests': manifests, 'notebooks': notebooks, 'accounting': accounting, 'exports': exports,
               'acceptance_receipt': reference(receipt_path), 'pending_science_and_delivery': accepted['pending'],
               'task_accepted': False, 'acceptance_unchanged': True, 'sealed_custody': False, 'pdf_exported': False,
               'administrator_size_review_required': total > threshold, 'size_review_threshold_bytes': threshold,
               'bundle': {'retained_relative_path': 'portable_proof/result/recipient_bundle',
                          'manifest_sha256': portable_receipt['bundle_manifest_sha256'],
                          'consumer': implementation(), 'members': len(bundle['files']),
                          'qualification': 'Preserve the complete relative-path loader bundle unchanged; historical private paths remain provenance and are not opened by its verified consumer'},
               'external_sealed_dependencies': {name: accepted['inputs'][name] for name in ('seal', 'supplement')},
               'implementation': {str(Path(__file__).relative_to(BENCHMARK.parent)): digest(Path(__file__)),
                                  'benchmark/src/validation/g2_18_acceptance_review.py': digest(Path(__file__).with_name('g2_18_acceptance_review.py'))},
               'custody_method': 'Preserve every source byte and nested manifest; verify hashes before and after copying into a new records directory; record an outer retention receipt without rewriting historical statuses',
               'administrative_actions': ['supported notebook PDF export and visual review of every page',
                                          'review retained byte count and authorize additive retention',
                                          'verify copied inventory and recipient loading at the retained location before sealing'],
               'authority': 'Preparation only; earlier G2-16 export and retention exceptions do not authorize this delivery',
               'publication_scope': 'Retained proof and loader handoff only; not a /data/shared/assets publication, simulator replay or new dataset acceptance',
               'elapsed_s': time.monotonic()-started}
    if destination is not None and destination.exists():
        raise ValueError('Proposed custody destination appeared during preparation')
    if {str(path) for root in roots.values() for path in files(root)} != set(signatures):
        raise ValueError('Custody source membership changed before request finalization')
    if any(stamp(Path(path)) != value for path, value in signatures.items()):
        raise ValueError('Custody input changed before request finalization')
    write(output/'delivery_request.json', request)
    print(f'G2-18 delivery prepared files={len(rows)} bytes={total} size_review={request["administrator_size_review_required"]} copied={request["copied_files"]} request={output/"delivery_request.json"}', flush=True)
    return request


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', required=True, type=Path)
    parser.add_argument('--portable', required=True, type=Path)
    parser.add_argument('--acceptance', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    prepare(args.review, args.portable, args.acceptance, args.output, args.destination)
