"""Preserve the original safety audit alongside its supported numerical reconciliation."""
from pathlib import Path

from handoff import digest, install
from native_safety_audit import run as original_run
from reconciled_native_safety import run as reconciled_run


def run(native, output):
    """Require every non-state finding to agree before accepting corrected arithmetic."""
    output = Path(output)
    original_path = output.parent/'safety-original'
    original = original_run(native, original_path)
    corrected = reconciled_run(native, output)
    for key in ('native_result_sha256', 'roundoff_ulps'):
        if corrected[key] != original[key]:
            raise ValueError(f'Recovery safety identity differs: {key}')
    if set(corrected['roles']) != set(original['roles']):
        raise ValueError('Recovery safety omitted a native arm')
    for role, row in corrected['roles'].items():
        retained = {k:v for k,v in original['roles'][role].items() if k != 'state_consistency_passed'}
        if {k:v for k,v in row.items() if k != 'state_consistency_passed'} != retained:
            raise ValueError(f'Recovery safety changed non-state findings: {role}')
    install(output/'reconciliation.json', {
        'original':{'path':str(original_path/'summary.json'),'sha256':digest(original_path/'summary.json')},
        'corrected':{'path':str(output/'summary.json'),'sha256':digest(output/'summary.json')},
        'implementation_sha256':digest(__file__), 'all_other_fields_unchanged':True})
    print(f'Recovery safety original={original["all_state_checks_passed"]} reconciled={corrected["all_state_checks_passed"]} non_state_findings_unchanged={True}', flush=True)
    return corrected
