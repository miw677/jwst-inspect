"""Compare complete arms using the original recovery verifier and explicit source compatibility."""
import ast
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import jupytext

from full_flight_launch import digest, load, write, refusal
from independent_arm_pair import run as strict_pair
import independent_arm_validation
from separate_arm_compatibility import run as compatibility


def checked(path, checksum, references):
    """Bind actual retained bytes without substituting a newer implementation."""
    path = Path(path).resolve(strict=True)
    if digest(path) != checksum:
        raise ValueError(f'Retained pair dependency changed: {path}')
    references[str(path)] = checksum
    return path


def proof_root(receipt, output_key, role):
    """Locate the original executed job through its explicit submission output binding."""
    receipt = Path(receipt).resolve(strict=True)
    for root in receipt.parents:
        submission = root/'submission.json'
        if submission.is_file():
            env = load(submission).get('environment', {})
            if output_key in env and (Path(env[output_key])/role/'receipt.json').resolve() == receipt:
                return root
    raise ValueError(f'Retained receipt has no matching original submission: {receipt}')


def executed(root, references):
    """Require successful original accounting and a complete source-matched proof notebook."""
    job = (root/'job_id.txt').read_text().strip()
    if not job.isdecimal():
        raise ValueError('Retained proof job identity is invalid')
    command = ['sacct', '-j', job, '--parsable2', '--format=JobID,State,ExitCode']
    accounting = subprocess.check_output(command, text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    if not {job, job+'.batch'} <= {row['JobID'] for row in rows} or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows):
        raise ValueError(f'Retained verification job did not complete successfully: {job}')
    notebook, source = load(root/'evidence.ipynb'), jupytext.read(root/'evidence.py')
    shape = lambda cells: [(cell['cell_type'], ''.join(cell['source'])) for cell in cells]
    code = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    if shape(notebook['cells']) != shape(source['cells']) or not code or any(cell['execution_count'] is None or not cell['outputs'] or any(row['output_type'] == 'error' for row in cell['outputs']) for cell in code):
        raise ValueError(f'Retained verification notebook is incomplete or changed: {root}')
    if (root/'evidence.html').stat().st_size <= 0:
        raise ValueError('Retained verification HTML is empty')
    for name in ('submission.json', 'job_id.txt', 'evidence.py', 'evidence.ipynb', 'evidence.html'):
        path = root/name
        checked(path, digest(path), references)
    return {'job': job, 'command': command, 'accounting': accounting, 'code_cells': len(code)}


def source_closure(repo, manifest, recovery_checksum, references):
    """Verify every local archived import against its original manifest or recovery receipt."""
    pending, seen = ['scoped_arm_recovery'], {}
    roots = [repo/'benchmark/src/experiments', repo/'benchmark/src/temporal']
    recovery = roots[0]/'scoped_arm_recovery.py'
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        paths = [root/(name+'.py') for root in roots if (root/(name+'.py')).is_file()]
        if not paths:
            continue
        path = paths[0]
        expected = recovery_checksum if path == recovery else manifest.get(str(path))
        if expected is None:
            raise ValueError(f'Archived recovery imports an unbound local dependency: {path}')
        checked(path, expected, references)
        seen[name] = {'path': str(path), 'sha256': expected,
                      'source': 'original_recovery_receipt' if path == recovery else 'original_validation_source_manifest'}
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                pending.extend(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                pending.append(node.module.split('.')[0])
    return seen


def recovery_sources(repo, manifest, validation_root, retained_recovery, references):
    """Bind the one pairing update through both its validation commit and later recovery proof."""
    pair = repo/'benchmark/src/experiments/independent_arm_pair.py'
    original_checksum = manifest.get(str(pair))
    if original_checksum is None:
        raise ValueError('Original validation manifest omitted its pairing implementation')
    allocation_path = validation_root/'result/allocation.json'
    allocation = load(checked(allocation_path, digest(allocation_path), references))
    if str(allocation['job']) != (validation_root/'job_id.txt').read_text().strip():
        raise ValueError('Original validation allocation belongs to another job')
    commit = allocation['source_commit']
    resolved = subprocess.check_output(['git', 'rev-parse', commit+'^{commit}'], cwd=repo, text=True).strip()
    if resolved != commit:
        raise ValueError('Original validation requires its complete recorded commit')
    command = ['git', 'show', commit+':'+str(pair.relative_to(repo))]
    blob = subprocess.check_output(command, cwd=repo)
    if hashlib.sha256(blob).hexdigest() != original_checksum:
        raise ValueError('Original pairing blob differs from the validation source manifest')
    original_pair_path = validation_root/'result/pair/receipt.json'
    original_pair = load(checked(original_pair_path, digest(original_pair_path), references)) if original_pair_path.exists() else None
    if original_pair is not None and original_pair['implementation_sha256'] != original_checksum:
        raise ValueError('Original pairing receipt differs from its executed source manifest')
    retained = load(retained_recovery)
    recovered_pair_path = Path(retained_recovery).parent/'input-check/receipt.json'
    expected_receipt = retained['dependencies'].get(str(recovered_pair_path))
    if expected_receipt is None:
        raise ValueError('Retained recovery omitted its pairing input-check dependency')
    recovered_pair = load(checked(recovered_pair_path, expected_receipt, references))
    if (recovered_pair['schema'] != 'g2_independent_arm_pair_v1'
            or recovered_pair['receipts'].get(retained['original_validation']['path']) != retained['original_validation']['sha256']):
        raise ValueError('Recovery pairing proof belongs to another original validation')
    recovery_checksum = recovered_pair['implementation_sha256']
    checked(pair, recovery_checksum, references)
    effective = dict(manifest)
    effective[str(pair)] = recovery_checksum
    for path, checksum in effective.items():
        checked(path, checksum, references)
    provenance = {'path': str(pair), 'validation': {'sha256': original_checksum, 'commit': commit,
                  'allocation': str(allocation_path), 'git_blob_command': command,
                  'pair_receipt': str(original_pair_path) if original_pair is not None else None},
                  'recovery': {'sha256': recovery_checksum, 'pair_receipt': str(recovered_pair_path),
                               'pair_receipt_sha256': expected_receipt},
                  'original_manifest_modified': False, 'allowed_override': 'independent_arm_pair.py'}
    return effective, provenance


def run(recovered_validation, complete_validation, retained_recovery, output):
    """Reverify scoped recovery and complete counterpart without changing either monitoring policy."""
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Retained pair comparison requires a scheduled metadata job')
    recovered_validation, complete_validation, retained_recovery, output = [Path(path).resolve() for path in (recovered_validation, complete_validation, retained_recovery, output)]
    old, new, retained = [load(path) for path in (recovered_validation, complete_validation, retained_recovery)]
    validation_root = proof_root(recovered_validation, 'G2_ARM_VALIDATION_OUTPUT', old['role'])
    recovery_root = proof_root(retained_recovery, 'G2_RECOVERY_OUTPUT', old['role'])
    complete_root = proof_root(complete_validation, 'G2_ARM_VALIDATION_OUTPUT', new['role'])
    protected = [validation_root, recovery_root, complete_root, *[Path(row['native']).parents[1] for row in (old, new)]]
    if refusal(output) or any(output == root or root in output.parents or output in root.parents for root in protected):
        raise ValueError('Retained pair output must be a new authorized working directory')
    if old['schema'] != 'g2_independent_arm_validation_v1' or new['schema'] != old['schema'] or retained['schema'] != 'g2_scoped_arm_recovery_v1':
        raise ValueError('Unsupported retained arm or scoped recovery receipt')
    if retained['original_validation'] != {'path': str(recovered_validation), 'sha256': digest(recovered_validation)} or retained['role'] != old['role'] or retained['job'] != old['job']:
        raise ValueError('Retained scoped recovery belongs to another original validation')
    if retained['scoped_capture_reuse_accepted'] is not True or not retained['checks'] or not all(value is True for value in retained['checks'].values()):
        raise ValueError('Original scoped recovery did not accept the completed captured arm')
    if new['implementation_sha256'] != digest(independent_arm_validation.__file__) or set(new['checks']) != independent_arm_validation.REQUIRED_CHECKS:
        raise ValueError('Complete counterpart requires the current independent validator and every check')
    if new['validation_stage'] != 'complete' or new['pending_checks'] or new['capture_reuse_accepted'] is not True or not all(value is True for value in new['checks'].values()):
        raise ValueError('Complete counterpart has unresolved independent validation failures')
    if new['scheduler']['JobID'] != new['job'] or new['scheduler']['State'] != 'COMPLETED' or new['scheduler']['ExitCode'] != '0:0':
        raise ValueError('Complete counterpart does not retain successful native scheduler accounting')
    references = {}
    for path, document in ((recovered_validation, old), (complete_validation, new), (retained_recovery, retained)):
        checked(path, digest(path), references)
        for dependency, checksum in document['dependencies'].items():
            checked(dependency, checksum, references)
    validation_proof, recovery_proof = [executed(root, references) for root in (validation_root, recovery_root)]
    complete_proof = executed(complete_root, references)
    complete_env = load(complete_root/'submission.json')['environment']
    complete_repo = Path(complete_env['G2_ARM_VALIDATION_REPO']).resolve(strict=True)
    if complete_repo != Path(independent_arm_validation.__file__).resolve().parents[3] or Path(complete_env['G2_ARM_VALIDATION_ATTEMPT']).resolve() != Path(new['native']).parents[1]:
        raise ValueError('Completed validation source or native attempt differs from its executed job')
    complete_manifest_path = Path(complete_env['G2_ARM_VALIDATION_SOURCE_MANIFEST']).resolve(strict=True)
    complete_manifest = load(complete_manifest_path)
    checked(complete_manifest_path, digest(complete_manifest_path), references)
    if complete_manifest.get(str(complete_repo/'benchmark/src/experiments/independent_arm_validation.py')) != new['implementation_sha256']:
        raise ValueError('Completed validator is absent from its executed source manifest')
    for path, checksum in complete_manifest.items():
        checked(path, checksum, references)
    original_env = load(validation_root/'submission.json')['environment']
    recovery_env = load(recovery_root/'submission.json')['environment']
    repo = Path(recovery_env['G2_RECOVERY_REPO']).resolve(strict=True)
    if Path(original_env['G2_ARM_VALIDATION_REPO']).resolve() != repo or Path(recovery_env['G2_RECOVERY_VALIDATION']).resolve() != recovered_validation.parent.parent:
        raise ValueError('Archived validation and scoped recovery source roots differ')
    manifest_path = Path(original_env['G2_ARM_VALIDATION_SOURCE_MANIFEST']).resolve(strict=True)
    manifest = load(manifest_path)
    checked(manifest_path, digest(manifest_path), references)
    recovery_manifest, pair_versions = recovery_sources(repo, manifest, validation_root, retained_recovery, references)
    validator = repo/'benchmark/src/experiments/independent_arm_validation.py'
    if manifest.get(str(validator)) != old['implementation_sha256']:
        raise ValueError('Original independent validator is not bound by its executed source manifest')
    closure = source_closure(repo, recovery_manifest, retained['implementation_sha256'], references)
    closure['independent_arm_pair']['source'] = 'original_recovery_input_check_receipt'
    summary_path = recovery_root/'result/summary.json'
    summary = load(summary_path)
    if summary['job'] != recovery_proof['job'] or summary['accepted'][old['role']] is not True:
        raise ValueError('Original executed recovery summary disagrees with its accepted arm')
    checked(summary_path, digest(summary_path), references)
    output.mkdir(parents=True, exist_ok=False)
    current_strict = None
    try:
        current_strict = strict_pair([recovered_validation, complete_validation], output/'original-strict')
        strict_record = {'state': 'evaluated', 'result': current_strict}
    except ValueError as error:
        if old['implementation_sha256'] == digest(independent_arm_validation.__file__) or str(error) != 'Unknown or changed independent-arm validator':
            raise
        strict_record = {'state': 'refused', 'type': type(error).__name__, 'message': str(error),
                         'original_validator_sha256': old['implementation_sha256'],
                         'current_validator_sha256': digest(independent_arm_validation.__file__)}
    strict_record['same_native_sources'] = old['identity']['native_sources'] == new['identity']['native_sources']
    strict_record['same_harness'] = old['identity']['harness_sha256'] == new['identity']['harness_sha256']
    strict_record['original_activity_accepted'] = old['checks']['original_activity']
    write(output/'original-strict.json', strict_record)
    complete_check = strict_pair([complete_validation], output/'complete-input-check')
    if not complete_check['checks']['all_arm_checks'] or not complete_check['checks']['complete_horizons']:
        raise ValueError('Counterpart changed during its retained inventory recheck')
    script = "import sys; from pathlib import Path; repo=Path(sys.argv[1]); sys.path[:0]=[str(repo/'benchmark/src/experiments'),str(repo/'benchmark/src/temporal')]; from scoped_arm_recovery import run; run(sys.argv[2],sys.argv[3])"
    command = [sys.executable, '-B', '-c', script, str(repo), str(recovered_validation), str(output/'archived-recovery')]
    child_env = {key: value for key, value in os.environ.items() if not key.startswith(('G2_', 'GPU_PREFLIGHT_'))}
    child_env.update(recovery_env, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=':'.join((str(repo/'benchmark/src/experiments'), str(repo/'benchmark/src/temporal'))))
    print(f'Archived scoped recovery start original_job={old["job"]} verifier={repo} output={output/"archived-recovery"}', flush=True)
    with (output/'archived-recovery.log').open('x') as stream:
        replay = subprocess.run(command, cwd=repo, env=child_env, stdout=stream, stderr=subprocess.STDOUT)
    write(output/'archived-execution.json', {'command': command, 'returncode': replay.returncode,
          'environment': recovery_env, 'ambient_monitoring_overrides_removed': True, 'source_closure': closure,
          'pairing_implementation_versions': pair_versions})
    if replay.returncode:
        raise RuntimeError(f'Archived scoped recovery failed; inspect {output/"archived-recovery.log"}')
    recovered = load(output/'archived-recovery/receipt.json')
    stable = {key: value for key, value in retained.items() if key != 'dependencies'}
    if {key: value for key, value in recovered.items() if key != 'dependencies'} != stable:
        raise ValueError('Archived recovery replay changed the original scoped verdict or policy')
    if load(output/'archived-recovery/activity.json') != load(retained_recovery.parent/'activity.json'):
        raise ValueError('Archived recovery replay changed the original monitoring measurements')
    print(f'Archived scoped recovery retained original_job={old["job"]} accepted={recovered["scoped_capture_reuse_accepted"]} sampler_failure={recovered["original_sampler_failure"]}', flush=True)
    original, candidate = [Path(row['native']).parents[1] for row in (old, new)]
    size = load(candidate/'configuration/sizing.json')
    binding_ref = size['monitoring_binding']
    binding = load(checked(binding_ref['path'], binding_ref['sha256'], references))
    environment = {**binding['nvml_sampler_environment'],
                   'GPU_PREFLIGHT_LADDER_FLAT_FRAC': str(binding['flatness_fraction']),
                   'G2_SEPARATE_SAMPLER_NORMAL': binding['selected'],
                   'G2_SEPARATE_SAMPLER_FAULT': binding['fault_attempt'],
                   'G2_SEPARATE_MONITORING_CLOSURE': binding['closure']['path']}
    previous = {key: os.environ.get(key) for key in environment}
    try:
        os.environ.update(environment)
        source = compatibility(original, candidate, output/'compatibility')
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    science = lambda row: {key: value for key, value in row['identity'].items() if key not in ('native_sources', 'harness_sha256')}
    roles = [old['role'], new['role']]
    checks = {'exact_roles': len(roles) == len(set(roles)) and set(roles) == set(old['identity']['protocol']['arms']),
              'complete_horizons': old['checks']['full_horizon'] is True and new['checks']['full_horizon'] is True,
              'scoped_recovery': recovered['scoped_capture_reuse_accepted'] is True,
              'new_arm_complete': complete_check['checks']['all_arm_checks'],
              'scientific_identity': science(old) == science(new), 'compatible_source': source['compatible_source'] is True}
    for name in ('original-strict.json', 'complete-input-check/receipt.json', 'archived-recovery/receipt.json', 'archived-recovery/activity.json', 'archived-execution.json', 'archived-recovery.log', 'compatibility/receipt.json'):
        path = output/name
        checked(path, digest(path), references)
    checked(__file__, digest(__file__), references)
    result = {'schema': 'g2_retained_recovered_pair_v1', 'checks': checks, 'pair_ready': all(checks.values()),
              'original_strict_pair_ready': current_strict['pair_ready'] if current_strict else False,
              'original_job_success': False, 'original_failures': old['failures'],
              'original_sampler_failure': recovered['original_sampler_failure'],
              'roles': roles, 'jobs': [old['job'], new['job']],
              'original_validation_proof': validation_proof, 'original_recovery_proof': recovery_proof,
              'complete_validation_proof': complete_proof,
              'pairing_implementation_versions': pair_versions,
              'dependencies': references, 'implementation_sha256': digest(__file__),
              'full_mission_accepted': False, 'continuous_safety_proven': False,
              'qualification': 'Original frozen scoped recovery and current independent counterpart validation with exact scientific source compatibility; original job, sampler and mission outcomes remain unchanged.'}
    write(output/'receipt.json', result)
    print(f'Retained recovered pair ready={result["pair_ready"]} checks={checks} jobs={result["jobs"]} output={output}', flush=True)
    return result
