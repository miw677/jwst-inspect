"""Assess independent healthy trajectories with an explicitly completed recovery."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from tqdm import tqdm
from flight_acceptance import sha, write, refusal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import digest
from native_exposure import verify
from healthy_realization import inputs

SCHEMA = 'g2_healthy_recovery_admission_v1'
REQUIRED = {'receipt_links', 'healthy_condition', 'native_execution', 'full_horizons', 'healthy_realization',
            'causal_export', 'recovery_completion', 'state_consistency'}


def completed(rows, job):
    selected = [r for r in rows if r['JobID']==job or r['JobID'].startswith(job+'.')]
    return any(r['JobID']==job for r in selected) and any(r['JobID'].startswith(job+'.') for r in selected) and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in selected)


def notebook_complete(document):
    cells = [c for c in document['cells'] if c['cell_type']=='code']
    return bool(cells) and all(c['execution_count'] is not None and c['outputs'] and not any(o['output_type']=='error' for o in c['outputs']) for c in cells)


def run(attempt, recovery, output, *, state_review=None):
    """Preserve original failure and require independent evidence for every admitted gate."""
    attempt, recovery, output = (Path(p).resolve() for p in (attempt, recovery, output))
    if refusal(output) or output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in (attempt, recovery)):
        raise ValueError('Healthy admission requires new allowed output separate from both sources')
    if state_review is not None and (output.is_relative_to(Path(state_review).resolve()) or Path(state_review).resolve().is_relative_to(output)):
        raise ValueError('Healthy admission overlaps the state supplement')
    output.mkdir(parents=True)
    sources, gates, errors = {}, [], []
    def read(path, expected=None):
        path = Path(path).resolve()
        data = path.read_bytes()
        checksum = sha(data)
        if expected is not None and checksum != expected:
            raise ValueError(f'Healthy recovery checksum mismatch: {path}')
        sources[str(path)] = checksum
        return json.loads(data)
    def bound(ref, base=None):
        path = Path(ref['path']) if base is None else (base/ref['path']).resolve()
        if base is not None and not path.is_relative_to(base):
            raise ValueError('Healthy receipt reference escapes its root')
        return read(path, ref['sha256'])
    def gate(name, value, detail):
        gates.append({'gate':name, 'status':'passed' if value is True else 'failed', 'detail':detail})
    report = {'schema':SCHEMA, 'condition':None, 'roles':{}, 'full_flight_verified':False,
              'healthy_trajectory_verified':False, 'calibration_admitted':False, 'scientific_acceptance':False}
    print(f'Healthy recovery admission start attempt={attempt} recovery={recovery} output={output}', flush=True)
    try:
        v = read(attempt/'run/verification.json')
        if v['schema']!='g2_healthy_calibration_evidence_v1' or v['passed'] is not True:
            raise ValueError('Healthy verification is absent or failed')
        for name, checksum in v['source_tree'].items():
            if digest(Path(__file__).resolve().parents[3]/name)!=checksum:
                raise ValueError(f'Original verification implementation changed: {name}')
        enrollment = bound(v['enrollment'])
        if Path(v['enrollment']['path']).resolve()!=attempt/'enrollment/enrollment.json' or Path(enrollment['native_root']).resolve()!=attempt/'run/native':
            raise ValueError('Healthy enrollment belongs to another attempt')
        family, descriptor = verify(enrollment)
        plan, realized, realization_path = inputs(enrollment)
        for ref in (enrollment['registry'], enrollment['exposure']['configuration'], enrollment['healthy_telemetry']['plan']):
            bound(ref)
        native = read(attempt/'run/native/result.json', v['native_result_sha256'])
        healthy, safety, temporal = (bound(v[key]) for key in ('healthy_receipt','safety_receipt','temporal_receipt'))
        audit = bound(temporal['operating_audit'], attempt/'run')
        read(attempt/'run/audit/identity.json', audit['identity_sha256'])
        bound(temporal['native']); bound(temporal['enrollment'])
        bound(healthy['realization'])
        if safety['native_result_sha256']!=v['native_result_sha256'] or healthy['family_id']!=family['family_id'] or healthy['seed']!=family['split_seed'] or healthy['realization']['sha256']!=digest(realization_path):
            raise ValueError('Healthy receipts disagree on native identity or realization')
        planned = set(descriptor['protocol_template']['arms'])
        if not planned or any(set(obj)!=planned for obj in (native['arms'], healthy['roles'], safety['roles'], temporal['episodes'])):
            raise ValueError('Healthy trajectory role census differs')
        for role, ref in temporal['episodes'].items():
            episode = bound(ref, attempt/'run')
            if episode['labels']!={'event_status':'available','events':[]}:
                raise ValueError('Healthy episode contains intervention labels')
            root = attempt/'run/native'/role
            applied, result = read(root/'healthy/applied.json'), read(root/'healthy/result.json')
            if applied['damage_override_authored'] is not False or applied['excess_radiation_enabled'] is not False or result['damage_override_authored'] is not False:
                raise ValueError('Healthy native execution enabled an intervention')
        rec = read(recovery/'recovery.json')
        if rec['schema']!='g2_validation_recovery_v1' or rec['original_job']!=v['job']:
            raise ValueError('Recovery belongs to another original job')
        proof = read(recovery/'proof_manifest.json')
        for name in ('recovery.json','recovery.ipynb','recovery.py','original-partial.ipynb'):
            path = recovery/name
            if digest(path)!=proof['files'][name]['sha256'] or path.stat().st_size!=proof['files'][name]['bytes']:
                raise ValueError(f'Recovery proof manifest differs: {name}')
        if digest(recovery/'recovery.py')!=rec['recovery_source_sha256'] or digest(recovery/'recovery.py')!=digest(Path(__file__).resolve().parents[2]/'notebooks/g2_recover_validation.py'):
            raise ValueError('Recovery implementation is not the supported source')
        original = read(attempt/'evidence.ipynb', rec['original_notebook_sha256'])
        read(recovery/'original-partial.ipynb', rec['original_notebook_sha256'])
        continuation = read(recovery/'recovery.ipynb')
        activity = read(recovery/'activity-audit/receipt.json', rec['activity_receipt_sha256'])
        equivalence = read(recovery/'equivalence.json', rec['equivalence_sha256'])
        manifest = read(recovery/'native-before.json', rec['native_manifest_sha256'])
        native_root = attempt/'run/native'
        actual = {str(p.relative_to(native_root)) for p in native_root.rglob('*') if p.is_file()}
        if actual!=set(manifest):
            raise ValueError('Native census changed after recovery')
        for name, checksum in tqdm(manifest.items(), desc='Retained native hashes'):
            path = (native_root/name).resolve()
            if not path.is_relative_to(native_root) or digest(path)!=checksum:
                raise ValueError(f'Native evidence changed after recovery: {name}')
        native_exit = read(attempt/'run/native-exit.json')
        command = native_exit['command']
        if Path(command[command.index('--output')+1]).resolve()!=native_root:
            raise ValueError('Native exit belongs to another output')
        jobs = [v['job'],rec['job']]
        if any(not j.isdecimal() for j in jobs) or len(set(jobs))!=len(jobs):
            raise ValueError('Recovery requires distinct numeric scheduler identities')
        accounting = subprocess.check_output(['sacct','-j',','.join(jobs),'--duplicates','--parsable2','--format=JobID,State,ExitCode,Elapsed'],text=True)
        write(output/'accounting.csv',accounting.encode())
        rows = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
        states = [r['State'] for r in rows if r['JobID']==v['job']]
        if not states or states[-1]!=rec['original_scheduler_state'] or states[-1] not in ('TIMEOUT','COMPLETED'):
            raise ValueError('Original scheduler outcome differs from the supported recovery')
        full = native['probe_steps'] is None and safety['all_full_horizons_recorded'] is True and v['full_horizons_recorded'] is True and rec['full_horizons_recorded'] is True
        for role in planned:
            length = native['arms'][role]['mission']['episode_length_steps']
            full = full and type(length) is int and length>0 and safety['roles'][role]['steps']==length and healthy['roles'][role]['decisions']==length and safety['roles'][role]['full_horizon_recorded'] is True
        full = full and temporal['decisions']==rec['decisions']==sum(r['steps'] for r in safety['roles'].values())
        report.update(original_job=v['job'], recovery_job=rec['job'], original_scheduler_state=states[-1],
                      roles=safety['roles'], decisions=temporal['decisions'], driver_activity_qualified=rec['driver_activity_qualified'],
                      unavailable_steady_queries=rec['unavailable_steady_queries'],
                      condition={'kind':'independent_healthy','case':'healthy','factors':descriptor['factors'], 'family_id':family['family_id'],
                                 'cohort':family['family_id'],'split':family['role'],'lineage':family['lineage']})
        gate('healthy_condition',family['role']=='validation' and family['assignment_timing']=='pre_generation' and not any(descriptor['factors'].values()),'Prospective healthy validation; no factorial event-window claim')
        gate('native_execution',native['runtime_executed'] is True and native_exit['returncode']==0,'Original native command completed before postprocessing interruption')
        gate('full_horizons',full,'All roles retain their complete declared horizons')
        gate('healthy_realization',healthy['passed'] is True and healthy['exact_count_agreement'] is True and v['healthy_telemetry_realized'] is True,'Source-bound fresh background counts and disabled interventions')
        gate('causal_export',audit['native_policy_executed'] is True and audit['retrospective_policy_passed'] is True and type(temporal['forbidden_fields_in_windows']) is int and temporal['forbidden_fields_in_windows']==0,'Unchanged causal audit and forbidden-field checks')
        gate('recovery_completion',completed(rows,rec['job']) and notebook_complete(continuation) and rec['native_unchanged'] is True and equivalence['passed'] is True and activity['passed'] is True,'Completed separate continuation; original scheduler failure remains recorded')
        state_safety = safety
        if state_review is not None:
            from state_reconciliation_admission import verify as verify_state
            state_safety, reference = verify_state(state_review, safety, v['safety_receipt']['sha256'], v['native_result_sha256'], read, completed, notebook_complete)
            report['state_reconciliation'] = reference
            report['original_state_consistency'] = safety['all_state_checks_passed']
        gate('state_consistency',state_safety['all_state_checks_passed'] is True and all(r['state_consistency_passed'] is True for r in state_safety['roles'].values()),'Independent numerical state audit; any supplement requires completed source-bound replay with unchanged non-state results')
        if any(digest(p)!=checksum for p,checksum in sources.items()):
            raise ValueError('Receipt changed during admission')
        gate('receipt_links',True,'Original and recovery identities, native census and every native file verified')
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as error:
        errors.append(str(error))
        gate('receipt_links',False,str(error))
    statuses = {g['gate']:g['status'] for g in gates}
    report['healthy_trajectory_verified'] = not errors and all(statuses.get(k)=='passed' for k in REQUIRED)
    report.update(gates=gates, integrity_errors=errors, sources=sources, implementation_sha256=digest(__file__),
                  qualification='Healthy trajectory recovery only; no full-flight, detector calibration, physical dynamics or telemetry freshness waiver')
    write(output/'report.json',(json.dumps(report,sort_keys=True,allow_nan=False)+'\n').encode())
    print(f'Healthy recovery admission complete verified={report["healthy_trajectory_verified"]} errors={errors} output={output}',flush=True)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('attempt','recovery','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--state-review',type=Path)
    args = parser.parse_args()
    result = run(args.attempt,args.recovery,args.output,state_review=args.state_review)
    raise SystemExit(0 if result['healthy_trajectory_verified'] else 2)
