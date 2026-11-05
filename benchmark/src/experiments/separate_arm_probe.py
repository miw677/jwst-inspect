"""Prepare a bounded single-arm capture with unchanged scientific settings."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from current_factorial_probe import prepare
from full_flight_launch import digest, load, write


def run(report, recent, role):
    """Keep single-arm capture evidence outside the paired acceptance path."""
    root = prepare(report, recent, activity=True)
    repo = Path(__file__).resolve().parents[3]
    spec = load(root/'submission.json')
    protocol = load(spec['environment']['G2_OPERATING_PROTOCOL'])
    if role not in protocol['arms']:
        raise ValueError('Selected arm is absent from the enrolled protocol')
    from prepare_live_delivery import prepare as harness
    target = repo/'benchmark/.native-runtime'/(root.name+'_arm')
    harness(target, controls=True, factorial_activity=True, separate_arm=True)
    env = spec['environment']
    env.update(G2_NATIVE_ARM=role, G2_OPERATING_HARNESS=str(target))
    size_path = root/'configuration/sizing.json'
    size = load(size_path)
    size['native_harness'] = {'path':str(target/'harness.json'),'sha256':digest(target/'harness.json')}
    size['separate_arm'] = {'value':role,'source':'protocol','evidence':str(root/'enrollment/enrollment.json')}
    size_path.write_text(json.dumps(size,indent=2)+'\n')
    source = (root/'evidence.py').read_text().split('# %% [markdown]\n# ## 1.3 Native Evidence Audit')[0]
    source = '\n'.join(line for line in source.splitlines() if not line.startswith('# - [1.') or any(label in line for label in ('1.1 ','1.2 ')))+'\n'
    source = source.replace('# # 1. Sensor Operating Profile Evidence','# # 1. Separate Arm Capture Evidence')
    source = source.replace("'harness_sha256': digest(HARNESS/'harness.json'),", "'harness_sha256': digest(HARNESS/'harness.json'), 'selected_arm':os.environ['G2_NATIVE_ARM'],")
    source += '''
# %% [markdown]
# ## 1.3 Arm Capture Receipt
# #### 1.3.1 Complete Capture & Cleanup
# Retain a separate-arm outcome and sampler cleanup. Paired validation, scientific reuse admission and full-run sizing remain separate.

# %%
# Verify the selected role and refuse incomplete sampler cleanup.
ARM = load_json(NATIVE/'arm-result.json')
SAMPLER = load_json(NATIVE/'process-activity/receipt.json')
if ARM['role'] != os.environ['G2_NATIVE_ARM'] or ARM['decisions'] != SIZING['probe_steps']['value'] or not SAMPLER['completed'] or SAMPLER['failure'] or (NATIVE/'result.json').exists():
    raise ValueError('Separate-arm capture or cleanup differs from the bounded request')
install(OUTPUT/'arm-capture.json', {'arm':ARM, 'sampler_sha256':digest(NATIVE/'process-activity/receipt.json'), 'paired_acceptance':False, 'long_run_admission':False})
sys.path.insert(0,str(ROOT/'benchmark/src/experiments'))
from separate_arm_measurement import run as measure_arm
MEASUREMENT=measure_arm(OUTPUT.parent,OUTPUT/'arm-measurement')
print(f'Separate-arm evidence role={ARM["role"]} decisions={ARM["decisions"]} paired_acceptance={False} output={OUTPUT}',flush=True)
'''
    source = source.replace('# - [1.2 Native Execution](#12-native-execution)', '# - [1.2 Native Execution](#12-native-execution)\n# - [1.3 Arm Capture Receipt](#13-arm-capture-receipt)')
    (root/'evidence.py').write_text(source)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    (root/'submission.json').write_text(json.dumps(spec,indent=2)+'\n')
    identity = load(root/'probe-identity.json')
    paths = [Path(p) for p in identity['files']]+[Path(__file__),repo/'benchmark/src/temporal/native_separate_arm.py',repo/'benchmark/src/experiments/separate_arm_measurement.py',repo/'benchmark/src/experiments/factorial_activity_admission.py']+list(p for p in target.rglob('*') if p.is_file())
    identity['files'] = {str(p):digest(p) for p in paths}
    (root/'probe-identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    print(f'Separate arm probe prepared role={role} root={root} paired_acceptance={False}',flush=True)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('report','recent','role'):
        parser.add_argument('--'+key,required=True)
    args = parser.parse_args()
    run(args.report,args.recent,args.role)
