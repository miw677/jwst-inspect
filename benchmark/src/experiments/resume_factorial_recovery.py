"""Resume a completed operating audit into separate temporal and safety exports."""
import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest, install, load_json
from factorial_recovery import isolate_execution_records, verify


def prepare(root):
    """Preserve the failed continuation and reuse its verified complete audit cache."""
    root = Path(root).resolve()
    repo = Path(__file__).resolve().parents[3]
    config = load_json(root/'recovery-config.json')
    name = os.environ.get('G2_RECOVERY_RESUME_NAME','resume')
    if not name.replace('_','').isalnum():
        raise ValueError('Resume name must contain only letters, digits and underscores')
    attempt = Path(config['attempt'])
    complete = load_json(root/'run/audit/complete.json')
    for relative, checksum in complete['files'].items():
        if digest(root/'run/audit'/relative) != checksum:
            raise ValueError('Completed recovery audit changed')
    if not load_json(root/'run/audit/summary.json')['retrospective_policy_passed']:
        raise ValueError('Operating audit did not pass')
    verify(attempt, repo)
    if (root/(name+'.py')).exists():
        raise ValueError('Resume already prepared; inspect its scheduler record')
    source = (root/'recovery.py').read_text()
    source = source.replace("sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))", "sys.path.insert(0, str(ROOT/'benchmark/src/temporal'))\nsys.path.insert(0, str(ROOT/'benchmark/src/experiments'))",1)
    source = source.replace('from native_temporal import export', 'from factorial_recovery_export import export',1)
    if 'from native_temporal import export' in source:
        raise ValueError('Resume still uses the original-directory exporter')
    source = isolate_execution_records(source)
    (root/(name+'.py')).write_text(source)
    subprocess.run(['jwst-nb','check',str(root/(name+'.py'))],check=True)
    subprocess.run(['jwst-nb','build',str(root/(name+'.py'))],check=True)
    notebook = load_json(Path(config['reference'])/'evidence.ipynb')
    remaining, active = [], False
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        active = active or '# Validate real receiving windows' in ''.join(cell['source'])
        if active:
            stamps = cell['metadata']['execution']
            remaining.append((datetime.fromisoformat(stamps['iopub.status.idle'])-datetime.fromisoformat(stamps['iopub.status.busy'])).total_seconds())
    decisions = sum(r['decisions'] for r in load_json(root/'run/audit/summary.json')['native_execution']['roles'].values())
    prefix = load_json(Path(config['reference'])/'run/temporal/receipt.json')['decisions']
    def audit_seconds(book):
        cells = [c for c in book['cells'] if c['cell_type']=='code' and '# Measure the real full-input audit' in ''.join(c['source'])]
        if len(cells) != 1:
            raise ValueError('Missing measured operating-audit interval')
        stamps = cells[0]['metadata']['execution']
        return (datetime.fromisoformat(stamps['iopub.status.idle'])-datetime.fromisoformat(stamps['iopub.status.busy'])).total_seconds()
    full_audit_s = audit_seconds(load_json(root/'recovery.ipynb'))
    scale = max(1,full_audit_s/(audit_seconds(notebook)*decisions/prefix))
    expected = sum(remaining)*decisions/prefix*scale+config['integrity_scan_s']*4
    config = dict(config, expected_s=expected, measured_full_audit_s=full_audit_s, measured_scaling_correction=scale, original_recovery=str(root/'recovery.ipynb'),original_recovery_sha256=digest(root/'recovery.ipynb'),completed_audit_sha256=digest(root/'run/audit/complete.json'),export_implementation_sha256=digest(Path(__file__).with_name('factorial_recovery_export.py')))
    install(root/(name+'-config.json'),config)
    plan = load_json(root/'plan.json')
    plan['expected_wall_s'] = {'value':expected,'source':str(root/(name+'-config.json'))}
    plan['single_worker_profile']['unit_wall_s'] = plan['expected_wall_s']
    install(root/(name+'-plan.json'),plan)
    comment = subprocess.check_output(['jwst-gpu-plan','comment',str(root/(name+'-plan.json'))],text=True).strip()
    spec = load_json(root/'submission.json')
    headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
    if not headroom > 0 or expected >= float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S','1800')):
        raise ValueError('Resume needs a new long-run measurement')
    spec['command'] = [v for v in spec['command'] if not v.startswith(('--time=','--comment=','--output='))]
    spec['command'][1:1] = ['--time='+str(math.ceil(expected*(1+headroom)/60)),'--comment='+comment,'--output='+str(root/(name+'.log'))]
    spec['environment'].update(G2_OPERATING_NOTEBOOK=str(root/(name+'.ipynb')),G2_RECOVERY_CONFIG=str(root/(name+'-config.json')))
    spec.update(expected_s=expected,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip())
    install(root/(name+'-submission.json'),spec)
    print(f'Resume prepared root={root} expected_s={expected} completed_audit_reused={True}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    prepare(parser.parse_args().root)
