"""Exercise the real Slurm launcher with an isolated post-render metadata fault."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

import yaml


def atomic_json(path, record):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--fault', choices=('none', 'missing-frame-id'), required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run this integration test inside a Slurm GPU allocation')
    if os.environ.get('FACTORY_RESUME_RUN_ID'):
        parser.error('This test requires a fresh run, not resume')
    config_path = args.config.resolve()
    cfg = yaml.safe_load(config_path.read_text())
    roots_spec = importlib.util.spec_from_file_location(
        'run_roots', Path(__file__).resolve().parents[1] / 'src/generation/run_roots.py')
    run_roots = importlib.util.module_from_spec(roots_spec)
    roots_spec.loader.exec_module(run_roots)
    output = Path(cfg['output']['root']).resolve()
    report_path = args.report.resolve()
    for path in (config_path, output, report_path):
        problem = run_roots.refusal(path)
        if problem:
            parser.error(f'Test inputs and outputs refused: {problem}')
    if report_path.exists():
        parser.error(f'Refusing to overwrite evidence: {report_path}')
    factory = Path(cfg['project']['root']).resolve()
    if not factory.is_relative_to(config_path.parent):
        parser.error('Use the prepared immutable source bundle')
    launcher = factory / 'run_shared_job.py'
    existing = set(output.glob('experiments/*/runs/run_*'))
    record = {'job_id': os.environ['SLURM_JOB_ID'], 'fault': args.fault,
              'config': str(config_path), 'launcher': str(launcher),
              'launcher_sha256': hashlib.sha256(launcher.read_bytes()).hexdigest(),
              'test_verdict': 'fail', 'scope': 'Actual launcher and validators; nominal G1 output profile only'}
    original_run = subprocess.run
    run_dir = None
    renderer_calls = 0

    def execute_then_inject(command, *positional, **keywords):
        nonlocal run_dir, renderer_calls
        result = original_run(command, *positional, **keywords)
        if isinstance(command, (list, tuple)) and str(command[0]) == 'srun':
            renderer_calls += 1
            if renderer_calls != 1 or result.returncode != 0:
                raise RuntimeError('Expected one successful real renderer invocation')
            created = set(output.glob('experiments/*/runs/run_*')) - existing
            if len(created) != 1:
                raise RuntimeError(f'Expected one fresh run, found {len(created)}')
            run_dir = created.pop()
            record.update(run=str(run_dir), renderer_exit=result.returncode)
            checker_path = factory.parent / 'validation/validate_schema_v2.py'
            spec = importlib.util.spec_from_file_location('smoke_schema_checker', checker_path)
            checker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(checker)
            baseline = checker.validate(run_dir / 'dataset', cfg)
            record['before_injection_schema'] = baseline
            if baseline['status'] != 'pass':
                raise RuntimeError('Baseline schema failed before fault injection')
            if args.fault == 'missing-frame-id':
                target = run_dir / 'dataset/frame_0000.json'
                raw = target.read_bytes()
                metadata = json.loads(raw)
                record['original_frame_id'] = metadata.pop('frame_id')
                record['original_sha256'] = hashlib.sha256(raw).hexdigest()
                backup = report_path.with_suffix('.original_frame.json')
                if backup.exists():
                    raise RuntimeError(f'Backup already exists: {backup}')
                backup.write_bytes(raw)
                atomic_json(target, metadata)
                record.update(injected_file=str(target), removed_field='frame_id',
                              modified_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                              original_backup=str(backup))
                print(f'Injected missing frame_id in fresh test output: {target}', flush=True)
        return result

    exception = None
    old_argv = sys.argv
    try:
        sys.argv = [str(launcher), str(config_path)]
        with patch.object(subprocess, 'run', side_effect=execute_then_inject):
            runpy.run_path(str(launcher), run_name='__main__')
    except Exception as exc:
        exception = f'{type(exc).__name__}: {exc}'
        print(f'Launcher raised: {exception}', file=sys.stderr, flush=True)
    finally:
        sys.argv = old_argv
    record['launcher_exception'] = exception
    if run_dir:
        for key, name in [('launch_result', 'launch_result.json'),
                          ('schema_validation', 'schema_validation.json')]:
            path = run_dir / name
            if path.is_file():
                record[key] = json.loads(path.read_text())
    launch = record.get('launch_result', {})
    schema = record.get('schema_validation', {})
    baseline_ok = record.get('before_injection_schema', {}).get('status') == 'pass'
    common = renderer_calls == 1 and baseline_ok and launch.get('renderer_exit') == 0 and launch.get('validator_exit') == 0
    if args.fault == 'none':
        passed = common and exception is None and launch.get('status') == 'pass' and launch.get('schema_validator_exit') == 0
    else:
        expected_message = "'frame_id' is a required property"
        reasons = schema.get('failures', [])
        passed = (common and exception is not None and launch.get('status') == 'fail'
                  and launch.get('schema_validator_exit') == 1
                  and schema.get('status') == 'fail' and len(reasons) == 1
                  and 'frame_0000.json' in reasons[0] and expected_message in reasons[0]
                  and record.get('removed_field') == 'frame_id')
    record['test_verdict'] = 'pass' if passed else 'fail'
    record['expected_slurm_exit'] = 1 if args.fault != 'none' else 0
    atomic_json(report_path, record)
    print(f'Test verdict={record["test_verdict"]}; fault={args.fault}; evidence={report_path}', flush=True)
    return record['expected_slurm_exit'] if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
