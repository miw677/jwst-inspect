"""Bind monitoring-only source changes to completed native success and fault proof."""
import ast
import csv
from pathlib import Path
import subprocess

from full_flight_launch import digest, load


def verify(original, candidate, normal, fault, changed):
    """Keep scientific callback work identical and require actual sampler verification."""
    expected = {'native_factorial_activity.py', 'native_process_activity.py', 'native_pmon_stream.py'}
    if set(changed) != expected:
        raise ValueError(f'Unverified runtime changes outside the sampler: {changed}')
    repo = Path(__file__).resolve().parents[3]
    old_repo = Path(load(original/'submission.json')['environment']['G2_OPERATING_REPO'])
    before = load(original/'run/native-inputs.json')['source']
    after = load(candidate/'configuration/sizing.json')['source_tree']
    references = []
    for name in expected:
        old_path, new_path = [r/'benchmark/src/temporal'/name for r in (old_repo, repo)]
        if digest(old_path) != before[name] or digest(new_path) != after['benchmark/src/temporal/'+name]:
            raise ValueError('Sampler source bytes no longer match their execution binding')
        references.extend((old_path, new_path))
    name = 'native_factorial_activity.py'
    source = (old_repo/'benchmark/src/temporal'/name).read_text()
    replacements = {
        'from native_independent_controls import ControlCallbacks': 'from native_independent_controls import ControlCallbacks\nfrom native_process_activity import check_active',
        '            result = super().before_step(**kwargs)': "            check_active('callback_start')\n            result = super().before_step(**kwargs)\n            check_active('callback_end')",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Original callback structure differs from reviewed boundary checks')
        source = source.replace(old, new)
    if ast.dump(ast.parse(source)) != ast.dump(ast.parse((repo/'benchmark/src/temporal'/name).read_text())):
        raise ValueError('Sampler patch changes scientific callback work')
    trees = [ast.parse((r/'benchmark/src/temporal/native_process_activity.py').read_text()) for r in (old_repo, repo)]
    for name in ('digest', 'host', 'sample', 'pmon_row', 'parse_sample'):
        definitions = [[n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == name] for t in trees]
        if any(len(d) != 1 for d in definitions) or ast.dump(definitions[0][0]) != ast.dump(definitions[1][0]):
            raise ValueError(f'Sampler counter decoding changed: {name}')
    normal, fault = Path(normal), Path(fault)
    for root in (normal, fault):
        source_map = load(root/'configuration/sizing.json')['source_tree']
        if source_map != after:
            raise ValueError('Native sampler proof uses another source tree')
        for name, checksum in source_map.items():
            if digest(repo/name) != checksum:
                raise ValueError('Native sampler proof source changed')
        job = (root/'job_id.txt').read_text().strip()
        rows = list(csv.DictReader(subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State,ExitCode'],text=True).splitlines(),delimiter='|'))
        if not {job,job+'.batch',job+'.0'} <= {r['JobID'] for r in rows} or any(r['State']!='COMPLETED' or r['ExitCode']!='0:0' for r in rows):
            raise ValueError('Sampler proof lacks successful scheduler completion')
        cells = [c for c in load(root/'evidence.ipynb')['cells'] if c['cell_type']=='code']
        if not cells or any(c['execution_count'] is None or not c['outputs'] or any(o['output_type']=='error' for o in c['outputs']) for c in cells):
            raise ValueError('Sampler proof lacks a complete executed notebook')
        references.extend((root/'configuration/sizing.json',root/'job_id.txt',root/'evidence.ipynb'))
    measurement = load(normal/'run/arm-measurement/receipt.json')
    if not measurement['qualified'] or not all(measurement['checks'].values()):
        raise ValueError('Normal native sampler measurement did not qualify')
    native = normal/'run/native'
    if measurement['native_files'] != {str(p.relative_to(native)):digest(p) for p in native.rglob('*') if p.is_file()}:
        raise ValueError('Normal native sampler evidence changed')
    diagnostic = load(fault/'run/sampler-failure-verification.json')
    if not diagnostic['passed'] or not all(diagnostic['checks'].values()) or diagnostic['long_run_admission']:
        raise ValueError('Sampler fault proof failed or claims full-run admission')
    for name, checksum in diagnostic['sources'].items():
        path = fault/'run'/name
        if digest(path) != checksum:
            raise ValueError('Native fault evidence changed')
        references.append(path)
    references.extend((normal/'run/arm-measurement/receipt.json',fault/'run/sampler-failure-verification.json'))
    return {'modules':sorted(expected), 'normal':str(normal), 'fault':str(fault), 'scientific_callback_unchanged':True,
            'counter_decoder_unchanged':True, 'native_success_and_refusal_verified':True,
            'dependencies':{str(p):digest(p) for p in references}, 'implementation_sha256':digest(__file__),
            'qualification':'Monitoring lifecycle differs; native success and injected refusal verified. No equivalence of GPU activity or capture wall time is asserted.'}
