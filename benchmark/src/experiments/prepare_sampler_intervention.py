import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path


def once(source, text):
    """Refuse an unexpected generated notebook shape before modifying it."""
    if source.count(text) != 1:
        raise ValueError(f'Diagnostic notebook requires exactly one insertion point: {text!r}')
    return source.index(text)


parser=argparse.ArgumentParser(description='Attach real collector pause verification to an unsubmitted separate-arm probe')
parser.add_argument('--attempt',type=Path,required=True)
args=parser.parse_args()
root=args.attempt.resolve()
repo=Path(__file__).resolve().parents[3]
if (root/'submission-started.json').exists() or (root/'run/native').exists():
    raise ValueError('Diagnostic attachment requires a fresh unsubmitted attempt')
p=root/'evidence.py'
s=p.read_text()
s=s[:once(s, '# %% [markdown]\n# ## 1.3 Arm Capture Receipt')]
contents='# - [1.3 Arm Capture Receipt](#13-arm-capture-receipt)'
once(s, contents)
s=s.replace(contents,'# - [1.3 Failure Verification](#13-failure-verification)')
begin=once(s, "        with (EXECUTION/'native.log').open('x') as STREAM:")
boundary='            CODE = PROCESS.wait()\n'
end=once(s, boundary)+len(boundary)
if begin >= end:
    raise ValueError('Diagnostic native execution block has unexpected ordering')
execution=s[begin:end]
s=s[:begin]+'''        sys.path.insert(0, str(ROOT/'benchmark/src/experiments'))
        from native_sampler_intervention import Intervention
        INTERVENTION = Intervention(NATIVE)
        try:
'''+''.join('    '+line for line in execution.splitlines(keepends=True))+'''        finally:
            INTERVENTION.close()
'''+s[end:]
begin=once(s, '        if CODE:\n')
end=s.index('\n    else:',begin)
s=s[:begin]+'''        if not CODE:
            raise ValueError('Diagnostic capture did not refuse the persistent sampler failure')
        FAILURE = load_json(NATIVE/'process-activity/receipt.json')
        if FAILURE['completed'] or FAILURE['failure']['message'] != 'Native continuous pmon stopped emitting samples' or not (NATIVE/'process-activity/owner-failure.jsonl').exists():
            raise ValueError('Diagnostic failed for a reason other than the injected collector stall')
        print(f'Expected native sampler refusal retained returncode={CODE}',flush=True)'''+s[end:]
s+='''
# %% [markdown]
# ## 1.3 Failure Verification
# #### 1.3.1 Retained Boundaries
# Verify actual process suspension, resumed collection and prompt refusal of the later persistent stall. Preserve every partial capture; this diagnostic never qualifies a trajectory.

# %%
# Bind real interventions to collector events and the first rejected callback.
CAPABILITY = load_json(OUTPUT/'sampler-intervention-capability.json')
EVENTS = [json.loads(line) for line in (NATIVE/'process-activity/stream-events.jsonl').read_text().splitlines()]
FAULTS = [json.loads(line) for line in (OUTPUT/'sampler-intervention.jsonl').read_text().splitlines()]
SPANS = [json.loads(line) for line in (NATIVE/'healthy_control/factorial-activity/spans.jsonl').read_text().splitlines()]
OBSERVED = [json.loads(line) for line in (NATIVE/'process-activity/owner-failure.jsonl').read_text().splitlines()]
RESUMED = [r for r in EVENTS if r['event']=='output_resumed' and FAULTS[0]['start_ns'] < r['monotonic_ns'] < FAULTS[1]['start_ns']]
LATER = [r for r in SPANS if r['start_ns'] > RESUMED[-1]['monotonic_ns'] and r['status']=='completed'] if RESUMED else []
CHECKS = {'pidfd_capability':CAPABILITY['passed'] and CAPABILITY['signal_zero_returncode'] == 0 and CAPABILITY['descriptor_closed'] and not CAPABILITY['signal_delivered'] and CAPABILITY['expected_owner']['job'] == os.environ['SLURM_JOB_ID'] and CAPABILITY['implementation_sha256'] == digest(ROOT/'benchmark/src/experiments/native_sampler_intervention.py'), 'both_real_pauses':len(FAULTS)==2, 'short_pause_resumed':bool(RESUMED), 'capture_continued_after_resume':bool(LATER), 'persistent_stall_reported':any(r['event']=='stall_failure' for r in EVENTS), 'boundary_rejected':SPANS[-1]['status']=='interrupted', 'no_callbacks_after_refusal':all(r['start_ns'] <= OBSERVED[0]['monotonic_ns'] for r in SPANS), 'no_complete_arm_receipt':not (NATIVE/'arm-result.json').exists(), 'stopped_before_requested_horizon':len(SPANS)<SIZING['probe_steps']['value']}
install(OUTPUT/'sampler-failure-verification.json', {'checks':CHECKS, 'passed':all(CHECKS.values()), 'callback_count':len(SPANS), 'failure_observed_after_receipt_s':(OBSERVED[0]['monotonic_ns']-FAILURE['end_ns'])/1e9, 'long_run_admission':False, 'sources':{str(path.relative_to(OUTPUT)):digest(path) for path in (OUTPUT/'sampler-intervention-capability.json',OUTPUT/'sampler-intervention.jsonl',OUTPUT/'sampler-intervention-events.jsonl',NATIVE/'process-activity/receipt.json',NATIVE/'process-activity/stream.json',NATIVE/'process-activity/stream-events.jsonl',NATIVE/'process-activity/owner-failure.jsonl',NATIVE/'healthy_control/factorial-activity/spans.jsonl')}})
print(f'Native sampler diagnostic checks={CHECKS} output={OUTPUT}',flush=True)
assert all(CHECKS.values()), 'Real collector failure verification did not pass'
'''
ast.parse(s, filename=str(p))
temporary=p.with_suffix('.tmp')
temporary.write_text(s)
temporary.replace(p)
subprocess.run(['jwst-nb','check',str(p)],check=True)
subprocess.run(['jwst-nb','build',str(p)],check=True)
i=json.loads((root/'probe-identity.json').read_text())
paths=[Path(x) for x in i['files']]+[Path(__file__).resolve(),repo/'benchmark/src/experiments/native_sampler_intervention.py']
i['files']={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
temporary=root/'probe-identity.tmp'
temporary.write_text(json.dumps(i,indent=2)+'\n')
temporary.replace(root/'probe-identity.json')
print(f'Native sampler intervention prepared attempt={root}')
