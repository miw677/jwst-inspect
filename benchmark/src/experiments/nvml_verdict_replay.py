"""Replay retained NVML decisions through frozen verifiers and a separate verdict classifier."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest, install, load_json
from native_nvml_verdicts import classify


BASELINE = '''import hashlib,json,sys
from pathlib import Path
request=json.loads(sys.argv[1])
for name,expected in request['sources'].items():
    with Path(name).open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected: raise ValueError(f'Frozen replay source changed: {name}')
sys.path.insert(0,str(Path(request['repo'])/'benchmark/src/temporal'))
from native_nvml_activity import verify,reading
root=Path(request['root'])
receipt=json.loads((root/'receipt.json').read_text())
result=verify(root,receipt,request['begin_ns'],request['end_ns'],request['limit'],request['minimum'],windows=request['windows'])
raw=[json.loads(line) for line in (root/'nvml.jsonl').read_text().splitlines()]
print(json.dumps({'nvml':result,'driver_readings':[reading(row,request['limit']) for row in raw]},allow_nan=False))
'''


def reference(path):
    """Bind scalar evidence without copying or editing the original artifact."""
    path = Path(path)
    return {'path':str(path), 'sha256':digest(path), 'bytes':path.stat().st_size}


def checked(ref):
    """Refuse input bytes that differ from the supplied provenance manifest."""
    path = Path(ref['path'])
    if not path.is_absolute() or digest(path) != ref['sha256']:
        raise ValueError(f'NVML replay input is relative or changed: {path}')
    return path


def load_inputs(manifest, expected):
    """Validate an explicitly bound selection without reducing its case census."""
    manifest = Path(manifest).resolve()
    if digest(manifest) != expected:
        raise ValueError('NVML replay input manifest changed')
    value = load_json(manifest)
    cases = value['cases']
    if value['schema'] != 'g2_nvml_verdict_replay_inputs_v1' or not cases:
        raise ValueError('NVML replay requires a nonempty versioned case manifest')
    names = [case['name'] for case in cases]
    if len(set(names)) != len(names) or any(not isinstance(name,str) or not name or Path(name).name != name or name in ('.','..') for name in names):
        raise ValueError('NVML replay case names must be unique directory basenames')
    return manifest, cases


def bindings(case):
    """Bind the original implementation, limits and complete raw retry ancestry."""
    attempt = Path(case['attempt']).resolve()
    identity_path = checked({'path':str(attempt/'probe-identity.json'), 'sha256':case['probe_identity_sha256']})
    identity = load_json(identity_path)
    repo = Path(identity['repo'])
    activity_path = checked(case['activity'])
    activity_path.relative_to(attempt)
    activity = load_json(activity_path)
    original = activity['nvml']
    root = attempt/'run/native/process-activity'
    receipt_path = checked(activity['sampler'])
    if receipt_path != root/'receipt.json' or checked(original['source']) != root/'nvml.jsonl':
        raise ValueError('NVML baseline points outside its original native sampler')
    receipt = load_json(receipt_path)
    if activity['job'] != receipt['job'] or receipt['job'] != (attempt/'job_id.txt').read_text().strip():
        raise ValueError('NVML baseline scheduler identity differs')
    sources = {}
    for name, field in (('native_nvml_activity.py','nvml_implementation_sha256'), ('native_nvml_retry.py','nvml_retry_implementation_sha256')):
        path = repo/'benchmark/src/temporal'/name
        if identity['files'].get(str(path)) != receipt[field] or digest(path) != receipt[field]:
            raise ValueError(f'NVML baseline implementation is no longer source-bound: {path}')
        sources[str(path)] = receipt[field]
    minimum = case['minimum']
    evidence = checked(minimum['evidence'])
    if evidence != repo/'benchmark/src/experiments/factorial_activity_admission.py' or digest(evidence) != activity['implementation_sha256']:
        raise ValueError('NVML minimum-sample source differs from the retained admission implementation')
    defaults = [ast.literal_eval(node.args[1]) for node in ast.walk(ast.parse(evidence.read_text()))
                if isinstance(node,ast.Call) and ast.unparse(node.func) == 'os.environ.get' and len(node.args) >= 2
                and isinstance(node.args[0],ast.Constant) and node.args[0].value == 'G2_ACTIVITY_MIN_STEADY_SAMPLES']
    submission_path = attempt/'submission.json'
    if digest(submission_path) != identity['files'][str(submission_path)] or len(set(defaults)) != 1:
        raise ValueError('NVML replay cannot establish the original minimum-sample setting')
    configured = int(load_json(submission_path)['environment'].get('G2_ACTIVITY_MIN_STEADY_SAMPLES',defaults[0]))
    if type(minimum['value']) is not int or minimum['value'] != configured or not minimum['source']:
        raise ValueError('NVML replay minimum differs from the original recorded policy')
    windows = [{key:phase[key] for key in ('role','first_callback_ns','begin_ns','end_ns','warmup_s')} for phase in original['phases']]
    limit = original['age_limit_s']
    if not windows or receipt['nvml_retry']['gap_limit_s'] != limit:
        raise ValueError('NVML baseline lacks bound phase windows or unchanged retry limits')
    paths = [identity_path, activity_path, receipt_path, root/'identity.json', root/'nvml.jsonl', evidence,
             submission_path, attempt/'job_id.txt', *(Path(name) for name in sources)]
    for name, checksum in receipt['nvml_evidence'].items():
        paths.append(checked({'path':str(root/name), 'sha256':checksum}))
    for ref in activity['callback_bindings'].values():
        callback_path = checked(ref)
        callback = load_json(callback_path)
        paths.extend((callback_path, checked({'path':str(callback_path.parent/'spans.jsonl'), 'sha256':callback['trace_sha256']})))
    request = {'repo':str(repo), 'root':str(root), 'sources':sources, 'windows':windows,
               'begin_ns':min(w['first_callback_ns'] for w in windows), 'end_ns':max(w['end_ns'] for w in windows),
               'limit':limit, 'minimum':configured}
    return original, request, {str(path):reference(path) for path in paths}


def replay(case, output):
    """Require exact original recomputation and preserve every verdict before comparison."""
    started = time.monotonic()
    output.mkdir()
    original, request, evidence = bindings(case)
    print(f'NVML verdict replay starting case={case["name"]} original_repo={request["repo"]} queries={len(original["readings"])} limit_s={request["limit"]}',flush=True)
    command = [sys.executable,'-I','-B','-c',BASELINE,json.dumps(request,allow_nan=False)]
    child = subprocess.run(command,capture_output=True,text=True,check=False)
    install(output/'baseline-execution.json', {'command':command,'returncode':child.returncode,'stdout':child.stdout,
        'stderr':child.stderr,'interpreter':reference(sys.executable), 'worker_source_sha256':hashlib.sha256(BASELINE.encode()).hexdigest()})
    child.check_returncode()
    baseline = json.loads(child.stdout)
    if baseline['nvml'] != original:
        raise ValueError(f'Frozen original verifier does not reproduce retained NVML evidence: {case["name"]}')
    install(output/'baseline.json',baseline)
    independent = classify(original['readings'],baseline['driver_readings'],request['windows'],
        collector_gap_limit_s=request['limit'],driver_age_limit_s=request['limit'],minimum=request['minimum'],retry=original['retry'])
    new_verdict = independent['collector_coverage']['qualified'] and independent['driver_freshness']['qualified']
    parity = new_verdict == original['qualified']
    phases = []
    for before, after in zip(original['phases'],independent['phases'],strict=True):
        collector, driver = after['collector_coverage'], after['driver_freshness']
        equal = before['qualified'] == (collector['qualified'] and driver['qualified'])
        parity &= equal and before['queries'] == collector['queries'] == driver['queries'] and before['max_gap_s'] == collector['max_gap_s']
        phases.append({'role':before['role'],'legacy_qualified':before['qualified'],'conjunction_parity':equal,
            'collector_coverage':collector,'driver_freshness':driver})
    for ref in evidence.values():
        checked(ref)
    raw_readings = original['retry']['attempt_readings']
    status_counts = {label:dict(sorted(Counter(row['status'] for row in values).items())) for label,values in
        (('selected',original['readings']),('steady_selected',original['active']),('raw_attempts',raw_readings))}
    observed = set(status_counts['raw_attempts'])
    unexercised = [status for status in ('clock_discontinuity','driver_error','process_absent','stale_or_future') if status not in observed]
    if not any(row['age_s'] is not None and row['age_s'] < 0 for row in raw_readings):
        unexercised.append('future_timestamp')
    result = {'schema':'g2_nvml_verdict_replay_case_v1','case':case['name'],'legacy_qualified':original['qualified'],
        'collector_coverage':independent['collector_coverage'],'driver_freshness':independent['driver_freshness'],
        'conjunction_parity':parity,'phases':phases,'statuses':status_counts,'queries':len(original['readings']),
        'raw_attempts':len(raw_readings),'extra_retry_queries':original['retry']['extra_queries'],'unexercised':unexercised,
        'sources':evidence,'baseline':reference(output/'baseline.json'),'execution':reference(output/'baseline-execution.json'),
        'elapsed_s':time.monotonic()-started,'implementation_sha256':digest(__file__),
        'classifier_sha256':digest(Path(__file__).resolve().parents[1]/'temporal/native_nvml_verdicts.py'),
        'qualification':'Retained-data metadata replay only; original driver responses, retries, limits and acceptance are unchanged.'}
    install(output/'receipt.json',result)
    if not parity:
        raise ValueError(f'NVML independent verdicts changed admission: {case["name"]}')
    print(f'NVML verdict replay finished case={case["name"]} legacy={original["qualified"]} collector={independent["collector_coverage"]["qualified"]} driver={independent["driver_freshness"]["qualified"]} parity={parity} elapsed_s={result["elapsed_s"]}',flush=True)
    return result


def run(manifest_path, output, *, manifest_sha256):
    """Replay every selected real run and retain provenance in a new audit root."""
    started = time.monotonic()
    manifest, cases = load_inputs(manifest_path,manifest_sha256)
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    results = [replay(case,output/case['name']) for case in cases]
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {'schema':'g2_nvml_verdict_replay_v1','job':os.environ.get('SLURM_JOB_ID'),'cases':results,
        'input_manifest':reference(manifest),'all_conjunctions_preserved':all(row['conjunction_parity'] for row in results),
        'case_count':len(results),'elapsed_s':time.monotonic()-started,'process_user_s':usage.ru_utime,
        'process_system_s':usage.ru_stime,'child_user_s':children.ru_utime,'child_system_s':children.ru_stime,
        'peak_process_rss_kib':usage.ru_maxrss,'read_blocks':usage.ru_inblock,'write_blocks':usage.ru_oublock,
        'implementation_sha256':digest(__file__),'classifier_sha256':digest(Path(__file__).resolve().parents[1]/'temporal/native_nvml_verdicts.py'),
        'native_confirmation_pending':True,'admission_changed':False,
        'qualification':'CPU exception: hashes, JSON scalar records and scheduler provenance only; no images, tensors, renderer, GPU workload or full-trajectory acceptance.'}
    install(output/'receipt.json',result)
    print(f'NVML verdict replay complete cases={len(results)} parity={result["all_conjunctions_preserved"]} elapsed_s={result["elapsed_s"]} output={output}',flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','output','manifest-sha256'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    run(args.manifest,args.output,manifest_sha256=args.manifest_sha256)
