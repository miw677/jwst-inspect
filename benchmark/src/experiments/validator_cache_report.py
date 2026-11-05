"""Compare accepted native prefixes using retained hashes and scheduler records."""
import argparse
import csv
from pathlib import Path
import subprocess

from full_flight_launch import load, write, digest, refusal


def inspect(attempt):
    attempt = Path(attempt).resolve()
    job = (attempt/'job_id.txt').read_text().strip()
    if not job.isdecimal():
        raise ValueError('Invalid comparison job identifier')
    accounting = subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State%40,ExitCode,ElapsedRaw'],text=True)
    records = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
    exact = [row for row in records if row['JobID']==job]
    if len(exact)!=1 or any(row['State']!='COMPLETED' or row['ExitCode']!='0:0' for row in records):
        raise ValueError('Comparison requires successfully completed scheduler steps')
    native = load(attempt/'run/native/result.json')
    audit = load(attempt/'run/audit/summary.json')
    safety = load(attempt/'run/safety/summary.json')
    controls = load(attempt/'run/controls-audit/summary.json')
    if not audit['retrospective_policy_passed'] or not safety['all_state_checks_passed'] or not controls['exact_count_agreement']:
        raise ValueError('Compared native audits failed')
    actual = {str(p.relative_to(attempt/'run/native')):digest(p) for p in (attempt/'run/native').rglob('*') if p.is_file()}
    if actual != load(attempt/'run/audit/identity.json')['source_files']:
        raise ValueError('Native comparison inventory changed')
    cells = [cell for cell in load(attempt/'evidence.ipynb')['cells'] if cell['cell_type']=='code']
    if not cells or not all(cell['execution_count'] is not None and cell['outputs'] for cell in cells) or any(row['output_type']=='error' for cell in cells for row in cell['outputs']):
        raise ValueError('Compared notebook proof is incomplete')
    roles = {}
    for role,arm in native['arms'].items():
        captures = [load(p) for p in (attempt/'run/native'/role/'source_camera').glob('capture_*.json')]
        captures.sort(key=lambda row:row['acquisition_ns'])
        roles[role] = {'captures':[(r['acquisition_ns'],r['asset']['sha256']) for r in captures],'telemetry_sha256':digest(arm['telemetry_path']),'decisions':audit['native_execution']['roles'][role]['decisions']}
    log = (attempt/'run/executions'/job/'native.log').read_text()
    size = load(attempt/'configuration/sizing.json')
    rows = sum(row['decisions'] for row in roles.values())
    return {'attempt':str(attempt),'job_id':job,'scheduler_s':int(exact[0]['ElapsedRaw']),'native_s':native['elapsed_s'],'decisions':rows,'roles':roles,'source':load(attempt/'run/native-inputs.json')['source'],'controls':load(attempt/'enrollment/enrollment.json')['controls'],'harness_sha256':load(attempt/'run/native-inputs.json')['harness_sha256'],'resources':{key:size[key] for key in ('gres','device_uuid','torch_budget_mib','resolution','samples_per_pixel')},'cache_entries':load(attempt/'submission.json')['schema_cache_entries'],'cache_hits':log.count('Schema cache decision=hit '),'cache_misses':log.count('Schema cache decision=miss '),'native_sha256':digest(attempt/'run/native/result.json'),'accounting':accounting}


def compare(baseline, candidate, output):
    output = Path(output).resolve()
    reason = refusal(output)
    if reason or output.exists():
        raise ValueError(reason or 'Comparison output must be new')
    before,after = inspect(baseline),inspect(candidate)
    for key in ('source','controls','harness_sha256','resources','decisions'):
        if before[key] != after[key]:
            raise ValueError(f'Compared workload differs: {key}')
    if before['cache_entries'] != 0 or after['cache_entries'] <= 0 or before['cache_hits'] or not after['cache_hits'] or after['cache_misses'] != 1:
        raise ValueError('Actual native cache use differs from requested comparison')
    roles_equal = before['roles'] == after['roles']
    summary = {'schema':'g2_validator_cache_comparison_v1','baseline':before,'candidate':after,'identical_capture_hashes_and_telemetry':roles_equal,'scheduler_speedup':before['scheduler_s']/after['scheduler_s'],'native_speedup':before['native_s']/after['native_s'],'end_to_end_improved':after['scheduler_s']<before['scheduler_s'],'accepted_prefix_equivalent':roles_equal,'long_run_preflight_qualified':False,'scope':'One matched unprofiled pair; shared-workstation variance remains, and event-window/mission acceptance is not established'}
    output.mkdir(parents=True)
    write(output/'summary.json',summary)
    print(f'Cache comparison equivalent={roles_equal} native_speedup={summary["native_speedup"]} scheduler_speedup={summary["scheduler_speedup"]} output={output}',flush=True)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('baseline','candidate','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    compare(args.baseline,args.candidate,args.output)
