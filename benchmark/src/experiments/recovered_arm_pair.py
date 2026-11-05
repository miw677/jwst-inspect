"""Pair explicit scoped recovery with a newly validated complete counterpart."""
from pathlib import Path

from handoff import digest, install, load_json
from independent_arm_pair import run as strict_pair
from scoped_arm_recovery import run as recover
from separate_arm_compatibility import run as compatibility


def run(recovered_validation, complete_validation, output):
    """Preserve strict rejection and require explicit recovery plus source compatibility."""
    output=Path(output)
    old,new=map(load_json,(recovered_validation,complete_validation))
    strict=strict_pair([recovered_validation,complete_validation],output/'original-strict')
    recovery=recover(recovered_validation,output/'scoped-recovery')
    complete=new['validation_stage']=='complete' and not new['pending_checks'] and new['capture_reuse_accepted'] is True and all(v is True for v in new['checks'].values())
    compatible=False
    if complete:
        source=compatibility(Path(old['native']).parents[1],Path(new['native']).parents[1],output/'compatibility')
        compatible=source['compatible_source']
    scientific=lambda arm:{k:v for k,v in arm['identity'].items() if k not in ('native_sources','harness_sha256')}
    checks={'exact_roles':strict['checks']['exact_roles'],'complete_horizons':strict['checks']['complete_horizons'],
            'scoped_recovery':recovery['scoped_capture_reuse_accepted'],'new_arm_complete':complete,
            'scientific_identity':scientific(old)==scientific(new),'compatible_source':compatible}
    refs=[Path(recovered_validation),Path(complete_validation),output/'original-strict/receipt.json',output/'scoped-recovery/receipt.json']
    if compatible:
        refs.append(output/'compatibility/receipt.json')
    result={'schema':'g2_recovered_arm_pair_v1','checks':checks,'pair_ready':all(checks.values()),
            'original_strict_pair_ready':strict['pair_ready'],'original_job_success':False,'original_failures':old['failures'],
            'roles':[old['role'],new['role']],'jobs':[old['job'],new['job']],'dependencies':{str(p):digest(p) for p in refs},
            'implementation_sha256':digest(__file__),'full_mission_accepted':False,'continuous_safety_proven':False,
            'qualification':'Complete captured data paired through explicit scoped recovery and exact source compatibility; original interrupted job and unsuccessful mission outcomes remain failures.'}
    install(output/'receipt.json',result)
    print(f'Recovered pair ready={result["pair_ready"]} checks={checks} output={output}',flush=True)
    return result
