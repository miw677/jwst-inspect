"""Assess completed-arm reuse without changing the interrupted job's verdict."""
import csv
import json
import os
from pathlib import Path
import subprocess

from independent_arm_pair import run as verify_inputs
from independent_arm_validation import digest, install, load_json
from native_nvml_activity import verify, steady_windows
from native_nvml_policy import recorded


def run(validation, output):
    """Require complete science and monitoring before a later scheduler interruption."""
    validation, output = Path(validation).resolve(), Path(output).resolve()
    arm = load_json(validation)
    native = Path(arm['native'])
    if output == native or native in output.parents:
        raise ValueError('Recovery cannot write into retained native evidence')
    verify_inputs([validation], output/'input-check')
    required = {'full_horizon','causal_delivery_and_guard','controls','sampled_state'}
    checks = {'scientific_checks':arm['validation_stage']=='complete' and not arm['pending_checks'] and all(arm['checks'].get(k) is True for k in required),
              'only_cleanup_candidate':set(arm['failures'])=={'original_activity'} and arm['checks']['original_activity'] is False}
    root = native/'process-activity'
    receipt, identity = load_json(root/'receipt.json'), load_json(root/'identity.json')
    started = load_json(native/'started.json')
    source = Path(__file__).resolve().parents[1]/'temporal'
    spans = [json.loads(line) for line in (native/arm['role']/'factorial-activity/spans.jsonl').read_text().splitlines()]
    callback = load_json(native/arm['role']/'factorial-activity/receipt.json')
    begin, end = min(s['start_ns'] for s in spans), max(s['end_ns'] for s in spans)
    count = arm['identity']['settings']['max_steps']
    checks['completed_callbacks'] = (not callback['failed'] and callback['trace_sha256']==digest(native/arm['role']/'factorial-activity/spans.jsonl') and callback['spans']==len(spans)==count and [s['step'] for s in spans]==list(range(count)) and all(s['role']==arm['role'] and s['status']=='completed' and s['end_ns']>s['start_ns'] for s in spans) and all(a['end_ns']<=b['start_ns'] for a,b in zip(spans,spans[1:])))
    rows = [json.loads(line) for line in (root/'samples.jsonl').read_text().splitlines()]
    checks['sampler_identity'] = (receipt['samples']==len(rows) and receipt['samples_sha256']==digest(root/'samples.jsonl') and all(receipt[k]==v for k,v in identity.items()) and receipt['implementation_sha256']==digest(source/'native_process_activity.py') and receipt['stream_implementation_sha256']==digest(source/'native_pmon_stream.py') and receipt['uuid']==started['gpu_uuid'] and receipt['job']==started['job_id']==arm['job'] and all(r['parent_pid']==receipt['parent_pid'] and r['uuid']==receipt['uuid'] and r['returncode']==0 and receipt['start_ns']<=r['start_ns']<r['end_ns']<=receipt['end_ns'] for r in rows) and all(a['end_ns']<=b['start_ns'] for a,b in zip(rows,rows[1:])))
    selected = [r for r in rows if r['start_ns']<=end and r['end_ns']>=begin]
    gap = receipt['cadence_s']*float(os.environ.get('G2_ACTIVITY_MAX_GAP_CADENCES','2'))
    checks['memory_coverage'] = bool(selected) and selected[0]['start_ns']<=begin and selected[-1]['end_ns']>=end and all(r['fb_mib'] is not None for r in selected) and max((max(0,b['start_ns']-a['end_ns'])/1e9 for a,b in zip(selected,selected[1:])),default=0)<=gap
    activity = verify(root,receipt,begin,end,recorded(receipt)['collector_gap_limit_s'],int(os.environ.get('G2_ACTIVITY_MIN_STEADY_SAMPLES','2')),windows=steady_windows(spans,float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))))
    checks['fresh_activity'] = activity['qualified']
    after = [r for r in rows if r['start_ns']>end+gap*1e9]
    checks['monitor_continued_after_arm'] = bool(after) and receipt['end_ns']>after[-1]['end_ns']
    later = []
    for role in arm['identity']['protocol']['arms']:
        path=native/role/'factorial-activity/spans.jsonl'
        if role!=arm['role'] and path.exists():
            later.extend(json.loads(line) for line in path.read_text().splitlines())
    checks['interruption_in_later_arm'] = any(s['start_ns']>end and s['status']=='interrupted' and s['start_ns']<=receipt['end_ns']<=s['end_ns'] for s in later)
    command=['sacct','-j',arm['job'],'--parsable2','--format=JobID,State,ExitCode']
    accounting=subprocess.check_output(command,text=True)
    install(output/'accounting.json',{'command':command,'stdout':accounting})
    jobs=list(csv.DictReader(accounting.splitlines(),delimiter='|'))
    exact=[r for r in jobs if r['JobID']==arm['job']]
    checks['scheduler_timeout'] = len(exact)==1 and exact[0]['State']=='TIMEOUT'
    checks['explicit_interrupt'] = receipt['completed'] is False and receipt['failure']=={'type':'KeyboardInterrupt','message':''} and (root/'pmon.stderr').stat().st_size==0
    install(output/'activity.json',activity)
    result={'schema':'g2_scoped_arm_recovery_v1','role':arm['role'],'job':arm['job'],'checks':checks,'scoped_capture_reuse_accepted':all(checks.values()),
            'original_validation':{'path':str(validation),'sha256':digest(validation)},'original_checks':arm['checks'],'original_failures':arm['failures'],
            'original_sampler_completed':receipt['completed'],'original_sampler_failure':receipt['failure'],'original_job_success':False,
            'arm_interval_ns':[begin,end],'subsequent_monitor_samples':len(after),'memory_samples':len(selected),'unavailable_memory_samples':sum(r['fb_mib'] is None for r in selected),
            'dependencies':{str(p):digest(p) for p in (output/'input-check/receipt.json',output/'activity.json',output/'accounting.json')},
            'implementation_sha256':digest(__file__),'pair_ready':False,'mission_success':arm['mission_success'],'full_mission_accepted':False,'continuous_safety_proven':False,
            'qualification':'Recovery applies only to the completed captured arm before the verified later interruption; original job and sampler failures remain unchanged. It does not qualify throughput or long-run admission.'}
    install(output/'receipt.json',result)
    print(f'Scoped arm recovery accepted={result["scoped_capture_reuse_accepted"]} checks={checks} output={output}',flush=True)
    return result
