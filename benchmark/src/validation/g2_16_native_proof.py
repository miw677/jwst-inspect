"""Verify native guard evidence while preserving separate process and scheduler outcomes."""
import csv
from pathlib import Path
import subprocess

import measurement_register as register
from validate_g2_handover import digest


def checked_manifest(root, required):
    """Require complete regular-file evidence with contained paths and unchanged bytes."""
    root = Path(root).resolve()
    manifest = register.load(root/'proof_manifest.json')
    if not required.issubset(manifest):
        raise ValueError('Native proof omits required evidence')
    for name, ref in manifest.items():
        path = root/name
        if not path.resolve().is_relative_to(root) or any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError(f'Native proof path escapes or links: {name}')
        if not path.is_file() or register.digest(path) != ref['sha256'] or path.stat().st_size != ref['bytes']:
            raise ValueError(f'Native proof artifact differs: {name}')
    return manifest


def accounting(job, retained):
    """Compare live terminal accounting to the original recorded scheduler outcome."""
    text = subprocess.check_output(['sacct', '-j', str(job), '--parsable2', '--format=JobID,State,Elapsed,ExitCode'], text=True)
    rows = {row['JobID']: row for row in csv.DictReader(text.splitlines(), delimiter='|')}
    prior = {row['JobID']: row for row in csv.DictReader(Path(retained).read_text().splitlines(), delimiter='|')}
    if str(job) not in rows or set(rows) != set(prior):
        raise ValueError('Native proof scheduler census differs')
    if any(rows[key]['State'] != prior[key]['State'] or rows[key]['ExitCode'] != prior[key]['ExitCode'] for key in rows):
        raise ValueError('Native proof scheduler outcome differs')
    return rows[str(job)], text


def checked_native_proof(root, attempt, benchmark):
    """Bind a successful recovered report to its actual native run without upgrading acceptance."""
    root, attempt, benchmark = (Path(p).resolve() for p in (root, attempt, benchmark))
    required = {'evidence.py', 'evidence.ipynb', 'evidence.html', 'verification.json', 'accounting.txt',
                'native-accounting.txt', 'run/native-inputs.json', 'run/compute.sidecar.json',
                'run/guard-audit/receipt.json', 'run/guard-audit/delivery/summary.json'}
    manifest = checked_manifest(root, required)
    verification = register.load(root/'verification.json')
    receipt = register.load(root/'run/guard-audit/receipt.json')
    delivery = register.load(root/'run/guard-audit/delivery/summary.json')
    if Path(verification['native_attempt']).resolve() != attempt:
        raise ValueError('Native report belongs to another attempt')
    native = attempt/'run/native'
    started = register.load(native/'started.json')
    process_exit = register.load(attempt/'run/native-exit.json')['returncode']
    if process_exit != 0 or verification['native_process_exit'] != process_exit or str(started['job_id']) != str(verification['native_job_id']):
        raise ValueError('Native process exit or allocation identity differs')
    if register.load(native/'result.json')['runtime_executed'] is not True:
        raise ValueError('Native runtime was not executed')
    report_job, report_accounting = accounting(verification['job_id'], root/'accounting.txt')
    native_job, native_accounting = accounting(verification['native_job_id'], root/'native-accounting.txt')
    if report_job['State'] != 'COMPLETED' or report_job['ExitCode'] != '0:0' or native_job['State'] not in ('COMPLETED', 'FAILED'):
        raise ValueError('Native proof requires a completed report and terminal native attempt')
    if register.digest(root/'run/native-inputs.json') != register.digest(attempt/'run/native-inputs.json'):
        raise ValueError('Recovery used different native execution inputs')
    if not verification['source_files']:
        raise ValueError('Native proof lacks executed source bindings')
    for name, checksum in verification['source_files'].items():
        path = (benchmark.parent/name).resolve()
        snapshot = f'sources/{name}'
        if not path.is_relative_to(benchmark) or snapshot not in manifest or register.digest(path) != checksum or register.digest(root/snapshot) != checksum:
            raise ValueError(f'Native proof source differs: {name}')
    for references in (receipt['source_files'], delivery['input_files']):
        for name, checksum in references.items():
            path = (native/name).resolve()
            if not path.is_relative_to(native) or register.digest(path) != checksum:
                raise ValueError(f'Native run evidence differs: {name}')
    if set(receipt['source_files']) != {str(p.relative_to(native)) for p in native.rglob('*.json')}:
        raise ValueError('Native JSON evidence census differs')
    if register.digest(native/'result.json') != receipt['native_result_sha256'] or register.digest(root/'run/guard-audit/delivery/summary.json') != receipt['delivery_sha256']:
        raise ValueError('Native audit receipt binding differs')
    if any(record['passed'] is not True for record in (verification, receipt, delivery)) or delivery['forbidden_input_fields'] != 0 or delivery['premature_model_calls'] != 0:
        raise ValueError('Native inference boundary did not pass')
    count = receipt['model_calls']
    if count <= 0 or count != receipt['guarded_requests'] or count != verification['model_calls'] or count != verification['guarded_requests'] or count != delivery['model_calls'] or count != sum(len(rows) for rows in receipt['roles'].values()):
        raise ValueError('Native guarded model census differs')
    ledger = sorted((native/'model-ledger').glob('*.json'))
    if len(ledger) != count:
        raise ValueError('Native model ledger census differs')
    for path in ledger:
        call = register.load(path)
        image = call['request']['image']
        capture = Path(image['path']).resolve()
        if call['finish_reason'] != 'completed' or not capture.is_relative_to(native) or capture.stat().st_size != image['bytes'] or digest(capture) != image['sha256']:
            raise ValueError('Native model capture bytes differ from its recorded request')
    compute = register.load(root/'run/compute.sidecar.json')
    if digest(native/'gpu_samples.jsonl') != compute['telemetry_sha256'] or digest(root/'run/guard-audit/receipt.json') != compute['receipt_sha256']:
        raise ValueError('Native compute sidecar differs from its telemetry or audit')
    if any(record['full_mission_accepted'] is not False for record in (receipt, verification)):
        raise ValueError('Bounded guard evidence cannot establish full mission acceptance')
    cells = [cell for cell in register.load(root/'evidence.ipynb')['cells'] if cell['cell_type'] == 'code']
    if len(cells) != verification['executed_code_cells'] or not cells or any(cell['execution_count'] is None or not cell['outputs'] or any(item['output_type'] == 'error' for item in cell['outputs']) for cell in cells):
        raise ValueError('Recovered native notebook is incomplete or failed')
    lineage = {'report_job': report_job, 'native_job': native_job, 'native_process_exit': process_exit,
               'report_accounting': report_accounting, 'native_accounting': native_accounting,
               'native_attempt': str(attempt), 'guarded_requests': count, 'roles': verification['roles'],
               'forbidden_fields': delivery['forbidden_input_fields'], 'premature_calls': delivery['premature_model_calls'],
               'proof_manifest_sha256': register.digest(root/'proof_manifest.json'),
               'unavailable_samples': compute['unavailable_samples'],
               'full_mission_accepted': False, 'sealed_custody': False, 'pdf_exported': False}
    return manifest, lineage
