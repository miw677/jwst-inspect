"""Assemble verified G2-16 contracts and retained proof without upgrading acceptance."""
import csv
import json
from pathlib import Path
import shutil
import subprocess

import measurement_register as register
import mission_information as mission
from g2_receiving_compatibility import verify
from g2_16_native_proof import checked_native_proof


def checked_proof(root, benchmark):
    """Verify the complete retained artifact manifest, executed notebook and current code binding."""
    root = Path(root).resolve()
    manifest = register.load(root/'proof_manifest.json')
    required = {'evidence.py', 'evidence.ipynb', 'evidence.html', 'verification.json',
                'result/receipt.json', 'result/run_measurement_register.json', 'result/audit/summary.json'}
    if not required.issubset(manifest):
        raise ValueError('Retained proof omits a required source, notebook or receipt')
    for name, ref in manifest.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or (root/name).is_symlink() or register.digest(path) != ref['sha256'] or path.stat().st_size != ref['bytes']:
            raise ValueError(f'Retained proof artifact differs: {name}')
    receipt = register.load(root/'result/receipt.json')
    verification = register.load(root/'verification.json')
    audit = register.load(root/'result/audit/summary.json')
    native = Path(receipt['native_root']).resolve()
    if register.digest(root/'result/audit/summary.json') != receipt['audit_sha256'] or audit['passed'] is not True or audit['forbidden_input_fields'] != 0 or audit['premature_model_calls'] != 0:
        raise ValueError('Retained observation-boundary acceptance differs from its receipt')
    for name, checksum in audit['input_files'].items():
        path = (native/name).resolve()
        if not path.is_relative_to(native) or register.digest(path) != checksum:
            raise ValueError(f'Original native evidence changed: {name}')
    if receipt['run_mode'] != 'full' or receipt['job_id'] != verification['job_id'] or not verification['source_matches_executed_inputs']:
        raise ValueError('Proof lacks a full-mode source-bound execution')
    for name, checksum in receipt['sources'].items():
        path = (Path(benchmark).parent/name).resolve()
        if not path.is_relative_to(Path(benchmark).resolve()) or register.digest(path) != checksum:
            raise ValueError(f'Retained execution no longer verifies current code: {name}')
    notebook = register.load(root/'evidence.ipynb')
    cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    if not cells or any(cell['execution_count'] is None or not cell['outputs'] or any(output['output_type'] == 'error' for output in cell['outputs']) for cell in cells):
        raise ValueError('Retained notebook has missing execution or errors')
    if len(cells) != verification['code_cells_executed']:
        raise ValueError('Executed-cell census differs from proof verification')
    for name, suffix in (('notebook', 'ipynb'), ('html', 'html')):
        if verification[name]['sha256'] != register.digest(root/f'evidence.{suffix}'):
            raise ValueError('Proof exports differ from verified execution')
    accounting = subprocess.check_output(['sacct', '-j', receipt['job_id'], '--parsable2', '--format=JobID,State,Elapsed,ExitCode'], text=True)
    if not any(row.split('|')[0] == receipt['job_id'] and row.split('|')[1] == 'COMPLETED' and row.split('|')[3] == '0:0' for row in accounting.splitlines()[1:]):
        raise ValueError('Retained proof job lacks successful terminal accounting')
    return manifest, receipt, accounting


def assemble(benchmark, retained, output, *, native_report=None, native_attempt=None):
    """Recheck compatibility first, then retain contracts, original proof and explicit gaps together."""
    benchmark, retained, output = (Path(path).resolve() for path in (benchmark, retained, output))
    if output.is_relative_to(benchmark) or output.is_relative_to(retained) or retained.is_relative_to(output):
        raise ValueError('Handoff output must be separate from source and retained proof')
    if output.exists():
        raise ValueError('Use a fresh handoff directory; completed proof is immutable')
    compatibility = verify(benchmark)
    manifest, receipt, accounting = checked_proof(retained, benchmark)
    if (native_report is None) != (native_attempt is None):
        raise ValueError('Native guard packaging requires both report and attempt')
    native_manifest, lineage = None, None
    if native_report is not None:
        native_report, native_attempt = Path(native_report).resolve(), Path(native_attempt).resolve()
        if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (native_report, native_attempt)):
            raise ValueError('Handoff output must be separate from native guard evidence')
        native_manifest, lineage = checked_native_proof(native_report, native_attempt, benchmark)
    inventory = register.load(benchmark/'interface/measurement_register_v2.json')
    coverage = register.validate(inventory, benchmark)
    published = register.verify_published(benchmark)
    priors = mission.build(benchmark)
    context = mission.consumer_context(priors, root=benchmark)
    output.mkdir(parents=True)
    register.write(output/'compatibility.json', compatibility)
    register.write(output/'coverage.json', coverage)
    register.write(output/'mission_information.json', priors)
    register.write(output/'mission_context.json', context)
    for name in [*manifest, 'proof_manifest.json']:
        target = output/'retained_proof'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name+'.tmp')
        shutil.copyfile(retained/name, temporary)
        temporary.replace(target)
    if native_manifest is not None:
        for name in [*native_manifest, 'proof_manifest.json']:
            target = output/'native_guard_proof'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+'.tmp')
            shutil.copyfile(native_report/name, temporary)
            temporary.replace(target)
        register.write(output/'native_guard_lineage.json', lineage)
    names = set(register.SOURCES.values()) | {'interface/measurement_register_v2.json',
        'interface/g2_16_receiving_mapping_v1.json', mission.POLICY,
        'interface/fixtures/g2_16_example_mission_packet.json'}
    mapping = register.load(benchmark/'interface/g2_16_receiving_mapping_v1.json')
    names.update(pin['path'] for pin in mapping['inputs'].values())
    for name in sorted(names):
        target = output/'contracts'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(benchmark/name, target.with_suffix(target.suffix+'.tmp'))
        target.with_suffix(target.suffix+'.tmp').replace(target)
    checks = [
        {'criterion': 'field_sources_units_permissions_and_scopes', 'status': 'verified_specification', 'evidence': 'coverage.json'},
        {'criterion': 'mission_priors_and_target_switch', 'status': 'verified_default_profile', 'evidence': 'mission_information.json'},
        {'criterion': 'recorded_inference_privilege_and_causality', 'status': 'verified_retained_run', 'evidence': 'retained_proof/result/audit/summary.json'},
        {'criterion': 'camera_inspector_environment_target_inventory', 'status': 'verified_retained_run', 'evidence': 'retained_proof/result/run_measurement_register.json'},
        {'criterion': 'published_receiving_metadata', 'status': compatibility['status'], 'evidence': 'compatibility.json'},
        {'criterion': 'physical_calibration_and_native_frame_binding', 'status': 'unresolved_separate_validation', 'evidence': 'compatibility.json'},
        {'criterion': 'standard_pdf_export_and_sealed_custody', 'status': 'pending', 'evidence': 'retained_proof/verification.json'}]
    if lineage is not None:
        checks.append({'criterion': 'prospective_native_inference_guard', 'status': 'verified_bounded_native_run', 'evidence': 'native_guard_lineage.json'})
    with (output/'acceptance.csv.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['criterion', 'status', 'evidence'])
        writer.writeheader()
        writer.writerows(checks)
    (output/'acceptance.csv.tmp').replace(output/'acceptance.csv')
    report = {'schema': 'g2_16_handoff_v1', 'task': 'G2-16', 'status': 'review_package_with_explicit_gaps',
              'acceptance': checks, 'source_proof_job': receipt['job_id'], 'proof_accounting': accounting,
              'source_proof_manifest_sha256': register.digest(retained/'proof_manifest.json'),
              'contracts': {name: register.digest(benchmark/name) for name in sorted(names)},
              'published_sources': published, 'sensor_calibrated': False, 'operational_ready': False,
              'sealed_custody': False, 'pdf_export': 'pending_standard_export',
              'qualification': 'Specification and retained RGB model boundary evidence; no whole-controller observation-only, native geometry, physical calibration or complete G2-18 mission claim'}
    if lineage is not None:
        report['native_guard'] = lineage
    register.write(output/'handoff.json', report)
    register.write(output/'manifest.json', {str(path.relative_to(output)): {'sha256': register.digest(path), 'bytes': path.stat().st_size} for path in sorted(output.rglob('*')) if path.is_file()})
    print(f'G2-16 handoff output={output} contracts={len(names)} proof_files={len(manifest)} compatibility={compatibility["status"]} acceptance_rows={len(checks)} sealed={False}', flush=True)
    return report
