"""Prepare immutable PDF-export inputs and a PR84-style custody inventory."""
import csv
import json
import os
from pathlib import Path

from validate_g2_handover import digest, write_receipt
from g2_16_native_proof import checked_native_proof


def prepare(handoff, native_attempt, output, destination, *, guard_attempt=None, benchmark=None):
    """Inventory original bytes without exporting PDFs or writing retained records."""
    handoff, native_attempt, output, destination = (Path(path).resolve() for path in (handoff, native_attempt, output, destination))
    if destination.exists() or not destination.is_relative_to('/data/groups/benchmark/records'):
        raise ValueError('Proposed custody must be a new Benchmark records directory')
    if output.exists() or output.is_relative_to('/data/groups/benchmark/records') or any(output.is_relative_to(p) or p.is_relative_to(output) for p in (handoff, native_attempt)):
        raise ValueError('Preparation needs a fresh working directory separate from the evidence')
    manifest = json.loads((handoff/'proof_manifest.json').read_text())
    for name, ref in manifest.items():
        path = (handoff/name).resolve()
        if not path.is_relative_to(handoff) or digest(path) != ref['sha256'] or path.stat().st_size != ref['bytes']:
            raise ValueError(f'Handoff proof changed: {name}')
    prior = json.loads((handoff/'result/package/retained_proof/result/receipt.json').read_text())
    if Path(prior['native_root']).resolve() != native_attempt/'run/native':
        raise ValueError('Native attempt does not belong to the packaged model proof')
    package = json.loads((handoff/'result/package/handoff.json').read_text())
    guard_report = handoff/'result/package/native_guard_proof'
    sources = [('handoff', handoff), ('native_attempt', native_attempt)]
    export_sources = [('g2_16_receiving_handoff', handoff), ('g2_16_native_observation', handoff/'result/package/retained_proof')]
    lineage = None
    if 'native_guard' in package:
        if guard_attempt is None or benchmark is None:
            raise ValueError('Guarded handoff requires its native attempt and current Benchmark source')
        guard_attempt = Path(guard_attempt).resolve()
        if output.is_relative_to(guard_attempt) or guard_attempt.is_relative_to(output):
            raise ValueError('Preparation must be separate from native guard evidence')
        _, lineage = checked_native_proof(guard_report, guard_attempt, benchmark)
        if lineage != package['native_guard']:
            raise ValueError('Packaged native guard lineage differs')
        sources.append(('native_guard_attempt', guard_attempt))
        export_sources.append(('g2_16_native_guard', guard_report))
    elif guard_attempt is not None:
        raise ValueError('Native guard attempt lacks a packaged successful report')
    output.mkdir(parents=True)
    rows = []
    for label, source in sources:
        for path in sorted(source.rglob('*')):
            if path.is_symlink():
                raise ValueError(f'Custody input contains a symlink: {path}')
            if path.is_file():
                rows.append({'package': label, 'source': str(path), 'retained_relative_path': str(Path(label)/path.relative_to(source)),
                             'bytes': path.stat().st_size, 'sha256': digest(path)})
    inventory = output/'custody_inventory.csv'
    with inventory.with_suffix('.csv.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['package', 'source', 'retained_relative_path', 'bytes', 'sha256'])
        writer.writeheader()
        writer.writerows(rows)
    inventory.with_suffix('.csv.tmp').replace(inventory)
    exports = []
    for stem, source in export_sources:
        notebook = json.loads((source/'evidence.ipynb').read_text())
        code = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
        if not code or any(cell['execution_count'] is None or any(item['output_type'] == 'error' for item in cell['outputs']) for cell in code):
            raise ValueError('Standard export requires a successfully executed notebook')
        exports.append({'stem': stem, 'notebook': {'path': str(source/'evidence.ipynb'), 'sha256': digest(source/'evidence.ipynb')},
                        'html': {'path': str(source/'evidence.html'), 'sha256': digest(source/'evidence.html')},
                        'pdf': None, 'status': 'prepared_for_standard_export'})
    total = sum(row['bytes'] for row in rows)
    review_bytes = int(os.environ.get('G2_CUSTODY_REVIEW_BYTES', str(100*1024*1024)))
    request = {'schema': 'g2_16_delivery_preparation_v1', 'task': 'G2-16', 'status': 'prepared_not_exported_or_sealed',
               'proposed_records_root': str(destination), 'inventory': {'path': inventory.name, 'sha256': digest(inventory)},
               'files': len(rows), 'bytes': total, 'administrator_size_review_required': total > review_bytes,
               'size_review_threshold_bytes': review_bytes, 'exports': exports,
               'custody_method': 'Preserve original bytes and nested manifests; verify all hashes before and after copying; use an outer retention receipt like G2-03/PR84. Never rewrite old acceptance labels.',
               'external_dependencies': 'Original metadata retains references to published assets, pinned git exports and the model package. This is a retained evidence record, not a self-contained asset release or a new-run portability claim.',
               'administrative_actions': ['standard PDF export and visual review', 'authorize large retention and create the new records directory through the supported process'],
               'acceptance_unchanged': True, 'sealed_custody': False}
    if lineage is not None:
        request['native_guard'] = lineage
        request['failed_notebook_retention'] = 'Retain the native attempt notebook as failure provenance only; export the successful recovered report.'
    write_receipt(output/'delivery_request.json', request)
    print(f'G2-16 delivery prepared files={len(rows)} bytes={total} size_review={request["administrator_size_review_required"]} destination={destination} request={output/"delivery_request.json"}', flush=True)
    return request
