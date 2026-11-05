"""Bind completed monitoring and ladder proof before preparing a full capture."""
import csv
import math
import os
from pathlib import Path
import subprocess

import jupytext

from bind_native_monitoring import measured
from full_flight_launch import digest, load
from native_nvml_activity import verify as verify_activity
from separate_arm_capture import runtime_bindings
from verify_monitoring_candidate import fault_evidence, require


def accounting(root, *, native):
    """Require successful terminal accounting without starting another job."""
    job = (root/'job_id.txt').read_text().strip()
    require(job.isdecimal(), f'Invalid proof job identity: {root}')
    result = subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State,ExitCode'], text=True)
    rows = list(csv.DictReader(result.splitlines(), delimiter='|'))
    expected = {job, job+'.batch'} | ({job+'.0'} if native else set())
    require(expected <= {row['JobID'] for row in rows}
            and all(row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0' for row in rows),
            f'Monitoring proof did not complete successfully: {root}')
    return job, rows


def notebook(root):
    """Check complete executed cells against their actual percent-format source."""
    actual, source = load(root/'evidence.ipynb'), jupytext.read(root/'evidence.py')
    shape = lambda cells: [(cell['cell_type'], ''.join(cell['source'])) for cell in cells]
    cells = [cell for cell in actual['cells'] if cell['cell_type'] == 'code']
    require(shape(actual['cells']) == shape(source['cells']) and cells
            and all(cell['execution_count'] is not None and cell['outputs']
                    and not any(out['output_type'] == 'error' for out in cell['outputs']) for cell in cells)
            and (root/'evidence.html').stat().st_size > 0, f'Monitoring notebook proof is incomplete: {root}')
    return len(cells)


def verify(closure_receipt, attempts, selected=None):
    """Verify retained evidence and prospective controls without admitting or submitting a flight."""
    repo = Path(__file__).resolve().parents[3]
    closure_receipt = Path(closure_receipt).resolve()
    closure_root = closure_receipt.parent.parent
    references, checked, total_bytes = {}, {}, 0

    def check(path, checksum=None, size=None, *, retain=True):
        nonlocal total_bytes
        path = Path(path).resolve()
        before = path.stat()
        stamp = (before.st_size, before.st_mtime_ns, before.st_ino)
        if path in checked:
            prior, value = checked[path]
            require(prior == stamp, f'Monitoring evidence changed during verification: {path}')
        else:
            value = {'path':str(path), 'sha256':digest(path), 'bytes':before.st_size}
            after = path.stat()
            require(stamp == (after.st_size, after.st_mtime_ns, after.st_ino), f'Monitoring evidence changed during hashing: {path}')
            checked[path] = stamp, value
            total_bytes += before.st_size
        require((checksum is None or value['sha256'] == checksum) and (size is None or value['bytes'] == size),
                f'Bound monitoring evidence differs: {path}')
        if retain:
            references[str(path)] = value
        return value

    def reference(value):
        return check(value['path'], value['sha256'], value.get('bytes'))

    report = load(closure_receipt)
    check(closure_receipt)
    required = {'terminal_evidence_verified', 'normal_points_qualified', 'fault_verified',
                'production_source_matches', 'policy_matches', 'flatness_pinned'}
    require(report['schema'] == 'g2_monitoring_ladder_closure_v1' and required <= set(report['checks'])
            and all(value is True for value in report['checks'].values())
            and report['gate']['state'] == 'evaluated' and report['gate']['eligible'] is True,
            'Full preparation requires an eligible completed monitoring closure')
    closure_job, closure_accounting = accounting(closure_root, native=False)
    require(closure_job == report['job'], 'Monitoring closure job identity differs')
    closure_cells = notebook(closure_root)
    for name in ('evidence.py', 'evidence.ipynb', 'evidence.html', 'submission.json', 'job_id.txt'):
        check(closure_root/name)
    for key in ('admission', 'ladder', 'points', 'inputs', 'evaluator'):
        reference(report[key])
    evaluator = repo/'benchmark/src/experiments/separate_arm_ladder.py'
    check(evaluator, report['evaluator']['sha256'])
    inputs, admission = load(report['inputs']['path']), load(report['admission']['path'])
    for value in inputs['files'].values():
        reference(value)
    reference(inputs['index'])
    index = load(inputs['index']['path'])
    roots = [Path(row['attempt']).resolve() for row in report['normal']]
    requested = list(map(lambda path:Path(path).resolve(), attempts))
    require(len(roots) == len(set(roots)) == len(requested) and set(roots) == set(requested)
            and {Path(row['attempt']).resolve() for row in index} == set(roots)
            and all(row['prepared'] for row in index), 'Full preparation must retain every closure ladder point')
    chosen = Path(report['gate']['selected']).resolve()
    require(chosen in roots and (selected is None or Path(selected).resolve() == chosen)
            and Path(admission['selected']).resolve() == chosen and admission['eligible'] is True
            and {'flat', 'memory_headroom', 'one_native_owner_fits'} <= set(admission['checks'])
            and all(value is True for value in admission['checks'].values()), 'Selected operating point or admission differs')
    policy, flatness = report['policy'], report['flatness_fraction']
    require(math.isfinite(flatness) and 0 <= flatness < 1 and inputs['policy'] == policy
            and inputs['flatness_fraction'] == admission['flat_tolerance'] == report['gate']['flat_tolerance'] == flatness
            and float(os.environ.get('GPU_PREFLIGHT_LADDER_FLAT_FRAC', '0.05')) == flatness,
            'Prospective monitoring policy or flatness differs from the completed closure')
    for path, checksum in admission['dependencies'].items():
        check(path, checksum)
    reference(admission['policy'])
    baseline_sources, baseline_harness, selected_environment = None, None, None
    summaries, performance = [], []
    for point in [*report['normal'], report['fault']]:
        root = Path(point['attempt']).resolve()
        mode, native = point['mode'], root/'run/native'
        require(mode in ('normal', 'fault') and (mode == 'normal') == (root in roots), 'Closure proof mode differs')
        job, rows = accounting(root, native=True)
        cells = notebook(root)
        require(job == point['job'], 'Native monitoring proof job differs')
        for value in point['references'].values():
            reference(value)
        identity, spec = load(root/'probe-identity.json'), load(root/'submission.json')
        size = load(root/'configuration/sizing.json')
        candidate = load(root/'run/monitoring-candidate-verification.json')
        sampler = load(native/'process-activity/receipt.json')
        for path, checksum in identity['files'].items():
            if Path(path).resolve() != root/'evidence.ipynb':
                check(path, checksum)
        for value in candidate['references'].values():
            reference(value)
        for path, checksum in runtime_bindings(repo, identity['repo']).items():
            check(path, checksum)
        bound = measured(root, size, spec['environment'])
        require(bound is not None and bound['nvml_policy'] == policy == candidate['policy'] == point['policy']
                and candidate['passed'] is True and candidate['mode'] == mode and candidate['job'] == job
                and candidate['flatness_fraction'] == flatness
                and candidate['ladder_admitted'] is False and candidate['full_flight_admitted'] is False,
                'Native proof policy or declared scope differs from the closure')
        sources = size['source_tree']
        current = {str(path.relative_to(repo)) for path in (repo/'benchmark/src/temporal').glob('*.py')}
        require(set(sources) == current, 'Full capture production source census differs from measurement')
        for name, checksum in sources.items():
            check(repo/name, checksum)
        if baseline_sources is None:
            baseline_sources, baseline_harness = sources, size['native_harness']['sha256']
        require(sources == baseline_sources == point['source_tree'] and size['native_harness']['sha256'] == baseline_harness == point['harness_sha256'],
                'Normal and fault production sources or harness differ')
        reference(size['native_harness'])
        harness = load(size['native_harness']['path'])
        for name, checksum in harness['files'].items():
            check(Path(size['native_harness']['path']).parent/name, checksum)
        inventory = {str(path.relative_to(native)):path for path in native.rglob('*') if path.is_file()}
        require(set(inventory) == set(candidate['native_files']), 'Native proof inventory census differs')
        for name, path in inventory.items():
            require(not path.is_symlink(), f'Native proof contains a symlink: {path}')
            check(path, candidate['native_files'][name], retain=False)
        if mode == 'normal':
            measurement = load(root/'run/arm-measurement/receipt.json')
            require(measurement['qualified'] is True and all(value is True for value in measurement['checks'].values())
                    and measurement['checks'] == candidate['normal']['checks'] == point['checks']
                    and measurement['native_files'] == candidate['native_files']
                    and sampler['completed'] is True and sampler['failure'] is None, 'Normal operating point no longer qualifies')
            require(all(measurement[key] == point[key] for key in ('threads', 'decisions', 'elapsed_s', 'throughput'))
                    and measurement['elapsed_s'] > 0 and measurement['throughput'] == measurement['decisions']/measurement['elapsed_s'],
                    'Closure throughput differs from the measured native point')
            performance.append((measurement['threads'], measurement['throughput'], str(root)))
            nvml = measurement['activity']['nvml']
            windows = [{key:phase[key] for key in ('role', 'first_callback_ns', 'begin_ns', 'end_ns', 'warmup_s')} for phase in nvml['phases']]
            actual = verify_activity(native/'process-activity', sampler, min(w['begin_ns'] for w in windows), max(w['end_ns'] for w in windows),
                                     policy['collector_gap_limit_s'], nvml['collector_coverage']['minimum_queries'], windows=windows)
            require(actual == nvml and actual['qualified'] is True, 'Normal monitoring verdict does not reproduce')
            if root == chosen:
                selected_environment = bound['nvml_sampler_environment']
        else:
            require(root == Path(inputs['fault']).resolve() and point['fault_verified'] is True,
                    'Closure fault source differs')
            actual = fault_evidence(native, root/'run', spec['environment']['G2_NATIVE_ARM'], harness, sampler, candidate['native_files'])
            require(actual == candidate['fault'] == point['fault'], 'Actual paused-collector refusal proof differs')
        summaries.append({'attempt':str(root), 'job':job, 'mode':mode, 'accounting':rows,
                          'code_cells':cells, 'native_files':len(inventory)})
        print(f'Full monitoring proof verified mode={mode} job={job} native_files={len(inventory)}', flush=True)
    check(__file__)
    require(selected_environment is not None, 'Selected normal monitoring policy was not verified')
    performance.sort()
    require(len(performance) >= int(os.environ.get('GPU_PREFLIGHT_LADDER_POINTS', '3'))
            and len({point[0] for point in performance}) == len(performance)
            and max(performance, key=lambda point:(point[1], -point[0]))[2] == str(chosen)
            and abs(performance[-1][1]/performance[-2][1]-1) == admission['relative_change'] == report['gate']['relative_change']
            and admission['relative_change'] <= flatness, 'Closure selection or unchanged flatness does not reproduce')
    result = {'schema':'g2_full_monitoring_binding_v1', 'closure':references[str(closure_receipt)], 'closure_job':closure_job,
              'closure_accounting':closure_accounting, 'closure_code_cells':closure_cells, 'selected':str(chosen),
              'normal_attempts':list(map(str, roots)), 'fault_attempt':report['fault']['attempt'], 'policy':policy,
              'nvml_sampler_environment':selected_environment, 'flatness_fraction':flatness, 'proofs':summaries,
              'references':references, 'files_verified':len(checked), 'bytes_verified':total_bytes,
              'full_flight_admitted':False, 'fault_mode_propagated':False,
              'qualification':'Completed monitoring proof and unchanged production sources; fresh capture preparation and terminal scientific validation remain required.'}
    print(f'Full monitoring binding selected={chosen} files_verified={len(checked)} full_flight_admitted={False}', flush=True)
    return result
