"""Verify a completed numerical safety supplement without replacing its original receipt."""
import csv
from pathlib import Path
import subprocess

from handoff import digest


def verify(root, original, original_sha, native_sha, read, completed, notebook_complete):
    """Require the supported implementation, completed notebook and unchanged non-state results."""
    root = Path(root).resolve()
    rec = read(root/'diagnosis/receipt.json')
    if rec['schema']!='g2_standoff_reconciliation_v1' or rec['original_safety_sha256']!=original_sha or rec['native_sha256']!=native_sha:
        raise ValueError('State supplement belongs to another native safety audit')
    package = Path(__file__).resolve().parents[2]
    for key, name in (('implementation_sha256','src/temporal/reconciled_native_safety.py'), ('roundoff_sha256','src/temporal/standoff_roundoff.py'), ('notebook_source_sha256','notebooks/g2_standoff_reconciliation.py')):
        if digest(package/name)!=rec[key]:
            raise ValueError('State supplement implementation changed')
    manifest = read(root/'proof_manifest.json')
    for name in ('diagnosis/receipt.json','diagnosis/audit/summary.json','recovery.ipynb','recovery.py'):
        path = root/name
        if digest(path)!=manifest['files'][name]['sha256'] or path.stat().st_size!=manifest['files'][name]['bytes']:
            raise ValueError('State supplement proof manifest changed')
    if digest(root/'recovery.py')!=rec['notebook_source_sha256'] or not notebook_complete(read(root/'recovery.ipynb')):
        raise ValueError('State supplement notebook is incomplete or changed')
    corrected = read(root/'diagnosis/audit/summary.json',rec['corrected_sha256'])
    if corrected['schema']!='g2_native_safety_audit_v2' or corrected['native_result_sha256']!=native_sha or corrected['roundoff_ulps']!=original['roundoff_ulps']:
        raise ValueError('State supplement changed its native identity or unrelated tolerance')
    if corrected['implementation_sha256']!=rec['implementation_sha256'] or corrected['roundoff_sha256']!=rec['roundoff_sha256'] or corrected['original_audit_sha256']!=original['implementation_sha256']:
        raise ValueError('State supplement implementation lineage differs')
    if set(corrected['roles'])!=set(original['roles']):
        raise ValueError('State supplement omitted a native arm')
    for role,row in corrected['roles'].items():
        if {k:v for k,v in row.items() if k!='state_consistency_passed'}!={k:v for k,v in original['roles'][role].items() if k!='state_consistency_passed'}:
            raise ValueError('State supplement changed non-state measurements')
    job = rec['job']
    if not job.isdecimal():
        raise ValueError('State supplement requires a numeric scheduler identity')
    rows = list(csv.DictReader(subprocess.check_output(['sacct','-j',job,'--duplicates','--parsable2','--format=JobID,State,ExitCode'],text=True).splitlines(),delimiter='|'))
    if not completed(rows,job):
        raise ValueError('State supplement job did not complete successfully')
    return corrected, {'path':str(root/'diagnosis/receipt.json'),'sha256':digest(root/'diagnosis/receipt.json'),'job':job,'accounting':rows}
