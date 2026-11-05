"""Exercise review regressions using retained real-run reports and corrupt copies."""
import ast
import copy
import subprocess
import json
import os
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation'))
from g2_03_fixture_gate import atomic_json
from g2_03_identity import digest, identity, require_identity, cache_key
from g2_03_release_gate import evaluate, check
from image_quality_limits import quality_limits
import check_image_quality as standalone


def require(condition, message):
    """Keep review checks active when Python optimization is enabled."""
    if not condition:
        raise RuntimeError(message)


def main():
    """Record positive validation and fail-closed evidence/cache checks."""
    root = Path(os.environ['G2_03_REVISION_ROOT'])
    proof = root / 'proof'
    output = root / 'review_checks'
    output.mkdir(exist_ok=True)
    summary = json.loads((proof / 'summary.json').read_text())
    result = evaluate(proof)
    require(result['suite_checks_passed'] and not result['validation_passed'] and not check(proof), 'Real V1 proof must pass suite checks and refuse dataset release')
    rows = [{'case': 'complete_real_evidence', 'passed': True}, {'case': 'failed_v1_release_hold', 'passed': True}]
    portable = copy.deepcopy(summary)
    require(all(not Path(item['path']).is_absolute() and '..' not in Path(item['path']).parts for item in portable['evidence']), 'Proof evidence must be self-contained and relative')
    relocated = output / 'relocated_proof'
    relocated.mkdir(exist_ok=True)
    for entry in portable['evidence']:
        target = relocated / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(proof / entry['path'], target)
    atomic_json(relocated / 'summary.json', portable)
    clean_env = {key: value for key, value in os.environ.items() if not key.startswith('G2_03_')}
    gate = Path(__file__).resolve().parents[1] / 'validation/g2_03_release_gate.py'
    completed = subprocess.run([sys.executable, str(gate), str(relocated)], capture_output=True, text=True, env=clean_env, cwd=relocated)
    require(completed.returncode == 1 and 'validation_passed=False release_accepted=False' in completed.stdout and 'release refused:' not in completed.stdout, f'Relocated proof did not reach the intended release hold: {completed.stdout} {completed.stderr}')
    rows.append({'case': 'relocated_proof_without_environment', 'passed': True, 'exit_code': completed.returncode, 'stdout': completed.stdout})
    old_policy = os.environ.pop('G2_03_QUALITY_POLICY', None)
    try:
        require(evaluate(relocated) == result, 'Relocated evidence changed its verdict')
    finally:
        if old_policy is not None:
            os.environ['G2_03_QUALITY_POLICY'] = old_policy
    rows.append({'case': 'portable_verdict_equivalence', 'passed': True})
    # Preserve valid evidence references when exercising a different summary directory.
    for entry in summary['evidence']:
        entry['path'] = str((proof / entry['path']).resolve())
    variants = {}
    empty = copy.deepcopy(summary)
    empty['evidence'] = []
    variants['empty_evidence'] = empty
    missing = copy.deepcopy(summary)
    missing['evidence'] = missing['evidence'][1:]
    variants['missing_report'] = missing
    failing = copy.deepcopy(summary)
    failed_path = proof / 'corruptions/depth/report.json'
    require(json.loads(failed_path.read_text())['status'] == 'fail', 'Real corrupted fixture must fail')
    entry = next(item for item in failing['evidence'] if item['role'] == 'fixtures')
    entry.update(path=str(failed_path), sha256=digest(failed_path), bytes=failed_path.stat().st_size)
    variants['hash_valid_failing_fixture'] = failing
    contradicted = copy.deepcopy(summary)
    contradicted['gates']['pilot_1'] = 'pass'
    variants['contradictory_summary'] = contradicted
    for name, value in variants.items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        atomic_json(directory / 'summary.json', value)
        try:
            evaluate(directory)
        except (ValueError, KeyError, TypeError) as exc:
            rows.append({'case': name, 'passed': True, 'rejection': str(exc)})
        else:
            raise AssertionError(f'Invalid evidence accepted: {name}')
    for name, directory in [('real_failed_v1_cli', proof), ('empty_evidence_cli', output / 'empty_evidence')]:
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'validation/g2_03_release_gate.py'), str(directory)]
        completed = subprocess.run(command, capture_output=True, text=True)
        require(completed.returncode == 1, f'{name}: unexpected exit {completed.returncode}: {completed.stdout} {completed.stderr}')
        rows.append({'case': name, 'passed': True, 'command': command, 'exit_code': completed.returncode, 'stdout': completed.stdout, 'stderr': completed.stderr})
    report = json.loads((root / 'pilot_1/batch_report.json').read_text())
    expected = identity(Path(os.environ['G2_03_PILOT_ROOT']) / 'pilot_1')
    require_identity(report, expected)
    rows.append({'case': 'matching_cache', 'passed': True})
    for name, key in [('policy_mismatch', 'limits'), ('source_mismatch', 'source'), ('input_mismatch', 'inputs')]:
        changed = copy.deepcopy(expected)
        changed[key] = {}
        try:
            require_identity(report, changed)
        except ValueError as exc:
            rows.append({'case': name, 'passed': True, 'rejection': str(exc)})
        else:
            raise AssertionError(f'Mismatched cache accepted: {name}')
    consistent = copy.deepcopy(failing)
    consistent['gates']['fixtures'] = 'fail'
    consistent['validation_passed'] = False
    consistent['suite_checks_passed'] = False
    directory = output / 'consistent_failed_fixture'
    directory.mkdir(exist_ok=True)
    atomic_json(directory / 'summary.json', consistent)
    require(evaluate(directory)['validation_passed'] is False, 'Consistent failed fixture was accepted')
    rows.append({'case': 'derived_failed_fixture', 'passed': True})
    old = os.environ.pop('G2_03_QUALITY_POLICY')
    try:
        try:
            quality_limits()
        except ValueError as exc:
            rows.append({'case': 'explicit_policy_required', 'passed': True, 'rejection': str(exc)})
        else:
            raise AssertionError('Absent batch policy accepted')
    finally:
        os.environ['G2_03_QUALITY_POLICY'] = old
    legacy = os.environ['G2_03_QUALITY_POLICY']
    os.environ['G2_03_QUALITY_POLICY'] = 'g2-03-quality-v6'
    try:
        try:
            quality_limits()
        except ValueError as exc:
            rows.append({'case': 'legacy_relaxed_policy_refused', 'passed': True, 'rejection': str(exc)})
        else:
            raise AssertionError('Relaxed legacy policy accepted')
    finally:
        os.environ['G2_03_QUALITY_POLICY'] = legacy
    old_floor = os.environ.get('G2_03_SUBJECT_MEDIAN')
    os.environ['G2_03_SUBJECT_MEDIAN'] = '0'
    try:
        try:
            quality_limits()
        except ValueError as exc:
            rows.append({'case': 'disabled_brightness_refused', 'passed': True, 'rejection': str(exc)})
        else:
            raise AssertionError('Disabled brightness accepted')
    finally:
        if old_floor is None:
            os.environ.pop('G2_03_SUBJECT_MEDIAN')
        else:
            os.environ['G2_03_SUBJECT_MEDIAN'] = old_floor
    mislabeled = copy.deepcopy(report)
    victim = next(row for row in mislabeled['frames'] if row['failures'] and 'rt_subject_nonblack' in row)
    victim['failures'], victim['status'] = [], 'pass'
    path = output / 'mislabeled_batch.json'
    atomic_json(path, mislabeled)
    altered = copy.deepcopy(summary)
    entry = next(item for item in altered['evidence'] if item['role'] == 'pilot_1.batch')
    entry.update(path=str(path), sha256=digest(path), bytes=path.stat().st_size)
    directory = output / 'numerical_contradiction'
    directory.mkdir(exist_ok=True)
    atomic_json(directory / 'summary.json', altered)
    try:
        evaluate(directory)
    except ValueError as exc:
        rows.append({'case': 'numerical_failure_cannot_be_relabelled', 'passed': True, 'rejection': str(exc)})
    else:
        raise AssertionError('Measured failure relabelled as pass')
    for case, key in [('receipt_legacy_policy', 'policy'), ('receipt_relaxed_limits', 'limits')]:
        altered = copy.deepcopy(summary)
        bound = altered['pilot_identities']['pilot_1']
        bound[key] = 'g2-03-quality-v6' if key == 'policy' else {**bound['limits'], 'min_subject_median_luma': 0}
        changed_report = copy.deepcopy(report)
        changed_report.update(identity=bound, cache_key=cache_key(bound), quality_policy_version=bound['policy'], quality_limits=bound['limits'])
        path = output / (case + '.json')
        atomic_json(path, changed_report)
        entry = next(item for item in altered['evidence'] if item['role'] == 'pilot_1.batch')
        entry.update(path=str(path), sha256=digest(path), bytes=path.stat().st_size)
        directory = output / case
        directory.mkdir(exist_ok=True)
        atomic_json(directory / 'summary.json', altered)
        try:
            evaluate(directory)
        except ValueError as exc:
            require('retained V1 policy' in str(exc), f'Wrong rejection reason for {case}: {exc}')
            rows.append({'case': case, 'passed': True, 'rejection': str(exc)})
        else:
            raise RuntimeError(f'Unapproved receipt policy accepted: {case}')
    # Compare the standalone defaults with recorded original-policy limits, not new literals.
    baseline = Path(os.environ['G2_03_BASELINE_SOURCE'])
    canonical = baseline.read_text()
    constants = {}
    for node in ast.parse(canonical).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.startswith(('MIN_', 'MAX_')):
            constants[node.targets[0].id] = ast.literal_eval(node.value)
    require(bool(constants) and all(getattr(standalone, name) == value for name, value in constants.items()), 'Standalone defaults differ from the supplied reviewed baseline')
    rows.append({'case': 'standalone_defaults_unchanged', 'passed': True, 'baseline_sha256': digest(baseline)})
    original_root = Path(os.environ['G2_03_ORIGINAL_AUDIT'])
    census = []
    for directory in sorted(original_root.glob('pilot_*')):
        original = json.loads((directory / 'batch_report.json').read_text())
        census.append({'pilot': directory.name, 'frames': len(original['frames']), 'failed_frames': sum(row['status'] == 'fail' for row in original['frames']), 'report_sha256': digest(directory / 'batch_report.json'), 'failure_census': {reason: sum(reason in row['failures'] for row in original['frames']) for reason in sorted({reason for row in original['frames'] for reason in row['failures']})}})
    atomic_json(output / 'original_census.json', {'source': str(original_root), 'pilots': census})
    atomic_json(output / 'checks.json', {'checks': rows, 'real_proof_summary_sha256': digest(proof / 'summary.json'), 'standalone_defaults': {'coverage': standalone.MIN_SUBJECT_COVERAGE, 'nonblack': standalone.MIN_SUBJECT_NONBLACK, 'median_luma': standalone.MIN_SUBJECT_MEDIAN_LUMA, 'clipping': standalone.MAX_SUBJECT_CLIPPED}, 'retained_batch_limits': quality_limits()})
    print(f'review checks passed={len(rows)} receipt={output / "checks.json"} census={census}', flush=True)


if __name__ == '__main__':
    main()
