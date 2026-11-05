"""Load source-bound retained monitoring cases without changing their original admission."""
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from nvml_verdict_replay import BASELINE, bindings, checked, reference
from handoff import digest, install, load_json
from native_nvml_policy import validate


BASELINE_V2 = '''import hashlib,json,sys
from pathlib import Path
request=json.loads(sys.argv[1])
for name,expected in request['sources'].items():
    with Path(name).open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected: raise ValueError(f'Frozen sensitivity source changed: {name}')
sys.path.insert(0,str(Path(request['repo'])/'benchmark/src/temporal'))
from native_nvml_activity import verify,reading
from native_nvml_policy import recorded,parameters
root=Path(request['root'])
receipt=json.loads((root/'receipt.json').read_text())
policy=recorded(receipt)
if policy!=request['policy'] or parameters(receipt['cadence_s'],request['environment'])!=policy:
    raise ValueError('Frozen collection policy differs from its bound submission environment')
result=verify(root,receipt,request['begin_ns'],request['end_ns'],policy['collector_gap_limit_s'],request['minimum'],windows=request['windows'])
raw=[json.loads(line) for line in (root/'nvml.jsonl').read_text().splitlines()]
print(json.dumps({'nvml':result,'driver_readings':[reading(row,policy['driver_age_limit_s']) for row in raw]},allow_nan=False))
'''


def identity_digest(value):
    """Hash exact structured identities independently of dictionary insertion order."""
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def retain(path, provenance, expected=None):
    """Check an available original binding and retain a reference for the final recheck."""
    path = Path(path)
    ref = reference(path)
    if expected is not None and ref['sha256'] != expected:
        raise ValueError(f'Retained sensitivity input changed: {path}')
    if str(path) in provenance and provenance[str(path)] != ref:
        raise ValueError(f'Sensitivity input changed while loading: {path}')
    provenance[str(path)] = ref
    return path


def monitoring_sources(identity, receipt, original, provenance):
    """Bind the recorded sampler implementation and every monitoring dependency it names."""
    repo = Path(identity['repo'])
    declarations = (
        ('native_process_activity.py', receipt.get('implementation_sha256')),
        ('native_pmon_stream.py', receipt.get('stream_implementation_sha256')),
        ('native_nvml_activity.py', receipt['nvml_implementation_sha256']),
        ('native_nvml_retry.py', receipt['nvml_retry_implementation_sha256']),
        ('native_nvml_policy.py', receipt.get('nvml_policy_implementation_sha256')),
        ('native_nvml_verdicts.py', original.get('verdict_implementation_sha256')),
    )
    sources = {}
    for name, expected in declarations:
        if expected is None:
            sources[name] = None
            continue
        path = repo/'benchmark/src/temporal'/name
        if identity['files'].get(str(path)) != expected:
            raise ValueError(f'Monitoring source lacks its original launch binding: {path}')
        retain(path,provenance,expected)
        sources[name] = expected
    return sources


def v2_bindings(case):
    """Bind a native independent-policy receipt to its untouched original verifier."""
    attempt = Path(case['attempt']).resolve()
    identity_path = checked({'path':str(attempt/'probe-identity.json'),'sha256':case['probe_identity_sha256']})
    identity = load_json(identity_path)
    repo, root = Path(identity['repo']), attempt/'run/native/process-activity'
    activity_path = checked(case['activity'])
    activity_path.relative_to(attempt)
    activity = load_json(activity_path)
    original = activity['nvml']
    receipt_path = checked(activity['sampler'])
    if receipt_path != root/'receipt.json' or checked(original['source']) != root/'nvml.jsonl':
        raise ValueError('Independent-policy evidence points outside its original sampler')
    receipt = load_json(receipt_path)
    if receipt['nvml_collection_schema'] != 'g2_nvml_bounded_attempts_v2':
        raise ValueError('Unknown native independent-policy collection schema')
    if activity['job'] != receipt['job'] or receipt['job'] != (attempt/'job_id.txt').read_text().strip():
        raise ValueError('Independent-policy scheduler identities differ')
    submission_path = attempt/'submission.json'
    checked({'path':str(submission_path),'sha256':identity['files'][str(submission_path)]})
    environment = load_json(submission_path)['environment']
    minimum = case['minimum']
    evidence = checked(minimum['evidence'])
    if evidence != repo/'benchmark/src/experiments/factorial_activity_admission.py' or digest(evidence) != activity['implementation_sha256']:
        raise ValueError('Independent-policy minimum-sample implementation differs')
    defaults = [ast.literal_eval(node.args[1]) for node in ast.walk(ast.parse(evidence.read_text()))
        if isinstance(node,ast.Call) and ast.unparse(node.func) == 'os.environ.get' and len(node.args) >= 2
        and isinstance(node.args[0],ast.Constant) and node.args[0].value == 'G2_ACTIVITY_MIN_STEADY_SAMPLES']
    if len(set(defaults)) != 1:
        raise ValueError('Cannot establish the original minimum-sample default')
    configured = int(environment.get('G2_ACTIVITY_MIN_STEADY_SAMPLES',defaults[0]))
    if type(minimum['value']) is not int or minimum['value'] != configured or not minimum['source']:
        raise ValueError('Minimum-sample declaration differs from original collection')
    windows = [{key:phase[key] for key in ('role','first_callback_ns','begin_ns','end_ns','warmup_s')} for phase in original['phases']]
    if not windows:
        raise ValueError('Independent-policy case has no original phase windows')
    policy = validate(receipt['nvml_retry'],receipt['cadence_s'])
    if original['policy'] != policy:
        raise ValueError('Original verdict and native collection policies differ')
    paths = [identity_path, activity_path, receipt_path, root/'identity.json', root/'nvml.jsonl',
             evidence, submission_path, attempt/'job_id.txt']
    for name, checksum in receipt['nvml_evidence'].items():
        paths.append(checked({'path':str(root/name),'sha256':checksum}))
    for ref in activity['callback_bindings'].values():
        callback = checked(ref)
        paths.extend((callback,checked({'path':str(callback.parent/'spans.jsonl'),
            'sha256':load_json(callback)['trace_sha256']})))
    provenance = {str(path):reference(path) for path in paths}
    sources = monitoring_sources(identity,receipt,original,provenance)
    request = {'repo':str(repo), 'root':str(root), 'environment':environment, 'policy':policy,
        'sources':{str(repo/'benchmark/src/temporal'/name):value for name,value in sources.items() if value is not None},
        'windows':windows, 'begin_ns':min(w['first_callback_ns'] for w in windows),
        'end_ns':max(w['end_ns'] for w in windows), 'limit':policy['collector_gap_limit_s'], 'minimum':configured}
    return original, request, provenance


def measurement_metadata(attempt, identity, activity, provenance):
    """Read throughput only when its native outcome, thread settings and sources agree."""
    path = attempt/'run/arm-measurement/receipt.json'
    if not path.exists():
        return None, None, 'No separate-arm throughput receipt is present'
    point = load_json(retain(path,provenance))
    if point['activity'] != activity or point['qualified'] != all(point['checks'].values()):
        raise ValueError('Throughput receipt differs from its original activity or checks')
    repo, native = Path(identity['repo']), attempt/'run/native'
    implementation = repo/'benchmark/src/experiments/separate_arm_measurement.py'
    if identity['files'].get(str(implementation)) != point['implementation_sha256']:
        raise ValueError('Separate-arm measurement implementation is not launch-bound')
    retain(implementation,provenance,point['implementation_sha256'])
    for name, checksum in point['sources'].items():
        source = repo/name
        if identity['files'].get(str(source)) != checksum:
            raise ValueError('Throughput source differs from its original launch identity')
        retain(source,provenance,checksum)
    metadata = {}
    for name in ('admission.json','arm-result.json','threading.json'):
        metadata[name] = load_json(retain(native/name,provenance,point['native_files'][name]))
    result, threading = metadata['arm-result.json'], metadata['threading.json']
    checked(activity['native_result'])
    if Path(activity['native_result']['path']) != native/'arm-result.json':
        raise ValueError('Activity is bound to a different native outcome')
    elapsed, decisions = result['native_outcome']['elapsed_s'], result['decisions']
    if (not math.isfinite(elapsed) or elapsed <= 0 or point['elapsed_s'] != elapsed or point['decisions'] != decisions
            or point['throughput'] != decisions/elapsed or point['role'] != result['role']):
        raise ValueError('Throughput does not reproduce native count and elapsed time')
    if threading['requested'] != point['threads'] or not all(value == point['threads'] for value in threading['detected'].values()):
        raise ValueError('Requested and detected native threads differ')
    size_path = attempt/'configuration/sizing.json'
    size = load_json(retain(size_path,provenance,identity['files'][str(size_path)]))
    submission = load_json(attempt/'submission.json')
    environment = submission['environment']
    if size['task_threads']['value'] != point['threads'] or int(environment['G2_NATIVE_TASK_THREADS']) != point['threads']:
        raise ValueError('Measured thread setting differs from its pinned preparation')
    if size['probe_steps']['value'] != decisions or size['source_tree'] != point['sources']:
        raise ValueError('Measured horizon or source inventory differs from its sizing identity')
    harness = Path(environment['G2_OPERATING_HARNESS'])
    harness_path = harness/'harness.json'
    if point['harness_sha256'] != size['native_harness']['sha256']:
        raise ValueError('Measured and prepared harness identities differ')
    harness_record = load_json(retain(harness_path,provenance,point['harness_sha256']))
    for name, checksum in harness_record['files'].items():
        retain(harness/name,provenance,checksum)
    inputs = load_json(retain(attempt/'run/native-inputs.json',provenance))
    if inputs['harness_sha256'] != point['harness_sha256']:
        raise ValueError('Executed harness differs from the measured harness')
    for name, checksum in inputs['source'].items():
        if point['sources'].get('benchmark/src/temporal/'+name) != checksum:
            raise ValueError('Executed native source differs from its measurement inventory')
    enrollment_path = attempt/'enrollment/enrollment.json'
    enrollment = load_json(retain(enrollment_path,provenance,identity['files'][str(enrollment_path)]))
    admission = metadata['admission.json']
    if size['device_uuid'] != activity['uuid'] or size['resolution']['value'] != admission['settings']['resolution'] or size['samples_per_pixel']['value'] != admission['settings']['pt_spp']:
        raise ValueError('Captured device or fidelity differs from the measured operating point')
    normalized = {key:value.replace(str(attempt),'{attempt}').replace(str(harness),'{harness}')
        for key,value in environment.items() if key != 'G2_NATIVE_TASK_THREADS'}
    ranking = {'sources':point['sources'], 'harness':point['harness_sha256'], 'role':point['role'],
        'environment':normalized, 'enrollment':enrollment['identity'], 'controls':enrollment['controls'],
        'settings':{key:size[key] for key in ('resolution','samples_per_pixel','probe_steps','cpus','ram_gib','gres','device_uuid')},
        'native_scene':admission['scene'], 'native_protocol':admission['protocol'],
        'native_settings':admission['settings'], 'native_runtime':admission['runtime'], 'native_model':admission['model_sha256']}
    measurement = {key:point[key] for key in ('threads','throughput','qualified','checks','decisions','elapsed_s')}
    measurement['receipt'] = provenance[str(path)]
    measurement['qualification'] = 'Retained measured count, elapsed time and thread readbacks only; original acceptance checks remain unchanged.'
    return measurement, ranking, None


def prepare_case(case):
    """Bind real case inputs for isolated replay without writing output or collecting samples."""
    attempt = Path(case['attempt']).resolve()
    activity = load_json(checked(case['activity']))
    receipt = load_json(checked(activity['sampler']))
    version = receipt['nvml_collection_schema']
    if version == 'g2_nvml_bounded_attempts_v1':
        original, request, provenance = bindings(case)
        policy = {'schema':'g2_nvml_policy_v1', 'cadence_s':receipt['cadence_s'],
            'retry_interval_s':receipt['nvml_retry']['retry_interval_s'],
            **{key:receipt['nvml_retry']['gap_limit_s'] for key in ('collector_gap_limit_s','driver_age_limit_s','retry_budget_s')},
            'sources':{'retry_interval_s':'Original receipt nvml_retry.retry_interval_s',
                **{key:'Original shared receipt nvml_retry.gap_limit_s' for key in ('collector_gap_limit_s','driver_age_limit_s','retry_budget_s')}}}
        validate(policy,receipt['cadence_s'])
        script = BASELINE
    elif version == 'g2_nvml_bounded_attempts_v2':
        original, request, provenance = v2_bindings(case)
        policy, script = receipt['nvml_retry'], BASELINE_V2
    else:
        raise ValueError('Unsupported retained collection schema')
    identity = load_json(attempt/'probe-identity.json')
    submission = load_json(attempt/'submission.json')
    if identity['commit'] != submission['commit']:
        raise ValueError('Original source cohort commit differs from its submission')
    request['environment'] = submission['environment']
    monitoring = monitoring_sources(identity,receipt,original,provenance)
    request['sources'].update({str(Path(identity['repo'])/'benchmark/src/temporal'/name):value
        for name,value in monitoring.items() if value is not None})
    measurement, ranking, reason = measurement_metadata(attempt,identity,activity,provenance)
    source_identity = {'commit':identity['commit'], 'monitoring_sources':monitoring}
    source_id = identity_digest(source_identity)
    if ranking is not None:
        ranking = {'source_cohort':source_identity, **ranking}
    cohort = {'source_id':source_id, **source_identity, 'ranking_id':identity_digest(ranking) if ranking else None,
        'ranking_identity':ranking, 'ranking_unavailable_reason':reason}
    root = Path(request['root'])
    rows = [json.loads(line) for line in (root/'nvml.jsonl').read_text().splitlines()]
    raw = [json.loads(line) for line in (root/'nvml-attempts.jsonl').read_text().splitlines()]
    data = {'case':case['name'], 'original':original, 'rows':rows, 'raw_attempts':raw, 'policy':policy,
        'windows':request['windows'], 'minimum':request['minimum'], 'job':receipt['job'], 'attempt':str(attempt),
        'original_activity':activity, 'measurement':measurement, 'cohort':cohort, 'provenance':provenance,
        'collection_schema':version, 'policy_qualification':'Original shared limit represented as independent fields for metadata analysis only' if version.endswith('_v1') else 'Exact recorded native independent policy'}
    return data, request, script


def load_case(case, output):
    """Reproduce a frozen original result before exposing retained inputs for sensitivity analysis."""
    data, request, script = prepare_case(case)
    output = Path(output).resolve()
    attempt = Path(data['attempt'])
    if output == attempt or attempt in output.parents or output in attempt.parents:
        raise ValueError('Sensitivity output must be separate from retained native evidence')
    output.mkdir(parents=True,exist_ok=False)
    print(f'NVML sensitivity baseline starting case={data["case"]} job={data["job"]} collection={data["collection_schema"]} selected={len(data["rows"])} raw={len(data["raw_attempts"])} output={output}',flush=True)
    for ref in data['provenance'].values():
        checked(ref)
    command = [sys.executable,'-I','-B','-c',script,json.dumps(request,allow_nan=False)]
    child = subprocess.run(command,env=request['environment'],capture_output=True,text=True,check=False)
    install(output/'original-execution.json', {'command':command, 'environment':request['environment'],
        'returncode':child.returncode, 'stdout':child.stdout, 'stderr':child.stderr,
        'interpreter':reference(sys.executable), 'worker_sha256':hashlib.sha256(script.encode()).hexdigest()})
    child.check_returncode()
    baseline = json.loads(child.stdout)
    if baseline['nvml'] != data['original']:
        raise ValueError(f'Original verifier differs from retained NVML result: {data["case"]}')
    install(output/'original.json',baseline)
    for ref in data['provenance'].values():
        checked(ref)
    report = {'schema':'g2_nvml_sensitivity_input_v1', 'case':data['case'], 'job':data['job'],
        'attempt':data['attempt'], 'exact_original_reproduced':True, 'collection_schema':data['collection_schema'],
        'policy':data['policy'], 'policy_qualification':data['policy_qualification'], 'cohort':data['cohort'],
        'provenance_scope':'Frozen monitoring inputs and implementations, bound submission environment, and matching throughput metadata only; full native artifacts, captures and scientific acceptance are not revalidated.',
        'measurement':data['measurement'], 'sources':data['provenance'], 'original':reference(output/'original.json'),
        'execution':reference(output/'original-execution.json'), 'implementation_sha256':digest(__file__),
        'admission_changed':False, 'native_collection_executed':False}
    install(output/'receipt.json',report)
    data['baseline_receipt'] = reference(output/'receipt.json')
    print(f'NVML sensitivity baseline verified case={data["case"]} source_cohort={data["cohort"]["source_id"]} ranking_cohort={data["cohort"]["ranking_id"]} original_qualified={data["original"]["qualified"]}',flush=True)
    return data
