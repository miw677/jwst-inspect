"""Report native function and phase timings without opening captured image buffers."""
import argparse
import csv
from pathlib import Path
import pstats
import subprocess

from full_flight_launch import load, write, digest, refusal


def analyze(attempt, output):
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    reason = refusal(output)
    if reason or output.exists():
        raise ValueError(reason or 'Profile report output must be new')
    job = (attempt/'job_id.txt').read_text().strip()
    if not job.isdecimal():
        raise ValueError('Invalid native job identifier')
    accounting = subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State%40,ExitCode,ElapsedRaw'],text=True)
    rows = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
    if not any(row['JobID']==job for row in rows) or any(row['State']!='COMPLETED' or row['ExitCode']!='0:0' for row in rows):
        raise ValueError('Native profiling job has not completed successfully')
    audit = load(attempt/'run/audit/summary.json')
    safety = load(attempt/'run/safety/summary.json')
    controls = load(attempt/'run/controls-audit/summary.json')
    if not audit['retrospective_policy_passed'] or not safety['all_state_checks_passed'] or not controls['exact_count_agreement']:
        raise ValueError('Profiled native outputs failed their audits')
    identity = load(attempt/'run/audit/identity.json')['source_files']
    actual = {str(p.relative_to(attempt/'run/native')):digest(p) for p in (attempt/'run/native').rglob('*') if p.is_file()}
    if identity != actual:
        raise ValueError('Profiled native evidence changed')
    profile = attempt/'native-profile.pstats'
    stats = pstats.Stats(str(profile))
    if not stats.stats:
        raise ValueError('Native function profile is empty')
    functions = [{'file':key[0],'line':key[1],'function':key[2],'primitive_calls':value[0],'total_calls':value[1],'self_s':value[2],'cumulative_s':value[3]} for key,value in stats.stats.items()]
    phases = []
    for role, expected in audit['native_execution']['roles'].items():
        events = [load(p) for p in (attempt/'run/native'/role/'progress').glob('event_*.json')]
        events.sort(key=lambda row:row['step'])
        if len(events) != expected['decisions'] or len({row['step'] for row in events}) != len(events):
            raise ValueError('Profile phase census differs from accepted decisions')
        previous = None
        for row in events:
            start,ready,end = (row[key] for key in ('start_ns','observation_ready_ns','finished_ns'))
            if not start <= ready <= end or previous is not None and start < previous:
                raise ValueError('Native phase clock is unordered')
            phases.append({'role':role,'step':row['step'],'capture_observation_s':(ready-start)/1e9,'control_physics_persistence_s':(end-ready)/1e9,'interstep_s':None if previous is None else (start-previous)/1e9})
            previous = end
    output.mkdir(parents=True)
    for name,records in [('functions.csv',functions),('phases.csv',phases)]:
        temporary = output/(name+'.tmp')
        with temporary.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        temporary.replace(output/name)
    (output/'accounting.txt').write_text(accounting)
    summary = {'schema':'g2_native_function_profile_v1','job_id':job,'profile_sha256':digest(profile),'native_sha256':digest(attempt/'run/native/result.json'),'functions_sha256':digest(output/'functions.csv'),'phases_sha256':digest(output/'phases.csv'),'function_count':len(functions),'accepted_decisions':len(phases),'capture_observation_s':sum(row['capture_observation_s'] for row in phases),'control_physics_persistence_s':sum(row['control_physics_persistence_s'] for row in phases),'native_elapsed_s':load(attempt/'run/native/result.json')['elapsed_s'],'profiled_python_s':stats.total_tt,'scope':'Main-thread Python function timings include native calls; cumulative entries overlap. Profiler overhead is present. Other threads and GPU kernels are not individually profiled. No throughput operating point is qualified.','operating_point_qualified':False}
    write(output/'summary.json',summary)
    print(f'Native profile report job={job} decisions={len(phases)} functions={len(functions)} output={output}',flush=True)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    analyze(args.attempt,args.output)
