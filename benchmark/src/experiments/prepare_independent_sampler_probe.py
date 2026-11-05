"""Attach real process interventions to a fresh separate-arm sampler measurement."""
import argparse
import ast
import math
import os
from pathlib import Path
import subprocess
import sys

from full_flight_launch import digest, load, write


def once(source, marker):
    """Refuse an unexpected notebook shape before changing its execution path."""
    if source.count(marker) != 1:
        raise ValueError(f'Independent sampler attachment needs one boundary: {marker!r}')
    return source.index(marker)


def prepare(attempt, mode):
    """Bind a normal pause or explicit heartbeat fault before submission."""
    root = Path(attempt).resolve()
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo/'benchmark/src/temporal'))
    from bind_native_monitoring import binding
    if mode not in ('normal', 'fault') or (root/'submission-started.json').exists() or (root/'run/native').exists():
        raise ValueError('Independent sampler attachment requires a fresh unsubmitted diagnostic')
    spec, identity = load(root/'submission.json'), load(root/'probe-identity.json')
    if spec['environment']['G2_OPERATING_REPO'] != str(repo) or identity['repo'] != str(repo):
        raise ValueError('Independent diagnostic belongs to another checkout')
    path = root/'evidence.py'
    source = path.read_text()
    if 'Independent Sampler Verification' in source:
        raise ValueError('Independent sampler attachment already exists')
    env = spec['environment']
    requested = {**env, **os.environ}
    knobs = {'G2_SAMPLER_TEST_POLL_S':requested.get('G2_SAMPLER_TEST_POLL_S', '0.2'),
             'G2_SAMPLER_TEST_DECISIONS':requested.get('G2_SAMPLER_TEST_DECISIONS', '5'),
             'G2_SAMPLER_TEST_PAUSE_FACTOR':requested.get('G2_SAMPLER_TEST_PAUSE_FACTOR', '2'),
             'G2_ACTIVITY_MIN_STEADY_SAMPLES':requested.get('G2_ACTIVITY_MIN_STEADY_SAMPLES', '2'),
             'G2_NATIVE_PMON_STALL_S':env['G2_NATIVE_PMON_STALL_S'],
             'GPU_PREFLIGHT_WARMUP_S':requested.get('GPU_PREFLIGHT_WARMUP_S', '60')}
    if any(not math.isfinite(float(value)) for value in knobs.values()):
        raise ValueError('Independent diagnostic controls must be finite')
    env.update(knobs)
    frozen = binding(env, overrides={})
    env.update(frozen['nvml_sampler_environment'])
    size = load(root/'configuration/sizing.json')
    if size['nvml_policy'] != frozen['nvml_policy'] or size['probe_steps']['value'] is None:
        raise ValueError('Independent diagnostic requires its prospectively bound bounded prefix')
    begin = once(source, "        with (EXECUTION/'native.log').open('x') as STREAM:")
    end = once(source, '            CODE = PROCESS.wait()\n')+len('            CODE = PROCESS.wait()\n')
    execution = source[begin:end]
    replacement = f'''        sys.path.insert(0, str(ROOT/'benchmark/src/experiments'))
        from native_sampler_intervention import Intervention
        INTERVENTION = Intervention(NATIVE, mode={'independent_'+mode!r})
        try:
'''+''.join('    '+line for line in execution.splitlines(keepends=True))+'''        finally:
            INTERVENTION.close()
'''
    source = source[:begin]+replacement+source[end:]
    if mode == 'fault':
        begin = once(source, '        if CODE:\n')
        end = source.index('\n    else:', begin)
        source = source[:begin]+'''        if not CODE:
            raise ValueError('Sampler suspension did not refuse the native capture')
        OBSERVED = [json.loads(line) for line in (NATIVE/'process-activity/owner-failure.jsonl').read_text().splitlines()]
        if not OBSERVED or OBSERVED[0].get('reason') != 'nvml_heartbeat_gap':
            raise ValueError('Native diagnostic failed for a reason other than the injected sampler heartbeat gap')
        print(f'Expected sampler heartbeat refusal retained returncode={CODE} owner={OBSERVED[0]}', flush=True)'''+source[end:]
        source = source[:once(source, '# %% [markdown]\n# ## 1.3 Arm Capture Receipt')]
        old = '# - [1.3 Arm Capture Receipt](#13-arm-capture-receipt)'
        source = source.replace(old, '# - [1.3 Independent Sampler Verification](#13-independent-sampler-verification)')
        section = '1.3'
    else:
        source += '''
# %% [markdown]
# ## 1.4 Capture Phase Audit
# #### 1.4.1 Actual Query Context
# Retain native capture phases and the original per-process monitoring records alongside the intervention.

# %%
# Bind complete capture timing without changing its scientific qualification.
from factorial_stage_audit import run as audit_phases
PHASES = audit_phases(OUTPUT.parent, OUTPUT/'phase-audit')
print(f'Capture phase audit retained output={OUTPUT/"phase-audit"}', flush=True)
'''
        old = '# - [1.3 Arm Capture Receipt](#13-arm-capture-receipt)'
        source = source.replace(old, old+'\n# - [1.4 Capture Phase Audit](#14-capture-phase-audit)\n# - [1.5 Independent Sampler Verification](#15-independent-sampler-verification)')
        section = '1.5'
    source += f'''
# %% [markdown]
# ## {section} Independent Sampler Verification
# #### {section}.1 Real Pauses & Bound Outcomes
# Verify independently advancing NVML queries during a real pmon suspension. Keep normal capture qualification separate from the expected owner refusal and retained partial captures in a fault diagnostic.

# %%
# Require every prospective intervention and native evidence check.
sys.path.insert(0, str(ROOT/'benchmark/src/experiments'))
from verify_independent_sampler import run as verify_independent
INDEPENDENT = verify_independent(OUTPUT.parent, {mode!r})
print(f'Independent sampler verification passed={{INDEPENDENT["passed"]}} mode={{INDEPENDENT["mode"]}} output={{OUTPUT/"independent-sampler-verification.json"}}', flush=True)
'''
    ast.parse(source, filename=str(path))
    temporary = path.with_suffix('.tmp')
    temporary.write_text(source)
    temporary.replace(path)
    subprocess.run(['jwst-nb', 'check', str(path)], check=True)
    subprocess.run(['jwst-nb', 'build', str(path)], check=True)
    candidate = {'schema':'g2_independent_sampler_candidate_v1', 'mode':mode, 'policy':frozen['nvml_policy'],
                 'sampler_environment':frozen['nvml_sampler_environment'], 'intervention_environment':knobs,
                 'role':env['G2_NATIVE_ARM'], 'decisions':size['probe_steps']['value'],
                 'pause_rule':'Midpoint of prospective NVML coverage and measured pmon liveness; fault pause is coverage times the configured diagnostic factor',
                 'long_run_admission':False}
    write(root/'independent-sampler-candidate.json', candidate)
    write(root/'submission.json', spec)
    paths = [Path(name) for name in identity['files']]+[root/'independent-sampler-candidate.json']
    paths += [Path(__file__), Path(__file__).with_name('native_sampler_intervention.py'),
              Path(__file__).with_name('verify_independent_sampler.py'), Path(__file__).with_name('verify_monitoring_candidate.py'),
              Path(__file__).with_name('factorial_stage_audit.py')]
    identity['files'] = {str(item):digest(item) for item in paths}
    write(root/'probe-identity.json', identity)
    print(f'Independent sampler diagnostic prepared mode={mode} attempt={root} policy={candidate["policy"]} submitted={False}', flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--mode', choices=('normal', 'fault'), required=True)
    args = parser.parse_args()
    prepare(args.attempt, args.mode)
