"""Verify completed native spin notebooks and bind matched cases for review."""
import argparse
import csv
import math
from pathlib import Path
import subprocess

from full_flight_launch import digest, load, write


def refinement_response(reports):
    """Describe retained CUDA path summaries without assigning convergence acceptance."""
    points = []
    for report in sorted(reports,key=lambda r:r['spin']['physics_dt_s'],reverse=True):
        spin = report['spin']
        observed,integrated = spin['orientation_path_rad'],spin['trapezoid_rate_path_rad']
        if not all(math.isfinite(v) for v in (observed,integrated,spin['physics_dt_s'])) or observed<0 or integrated<=0 or spin['physics_dt_s']<=0:
            raise ValueError('Refinement response requires finite nonnegative orientation and positive integrated rotation and timestep')
        points.append({'physics_dt_s':spin['physics_dt_s'],'orientation_path_rad':observed,
                       'trapezoid_rate_path_rad':integrated,'orientation_to_rate_path_ratio':observed/integrated,
                       'absolute_path_discrepancy_rad':abs(observed-integrated),
                       'relative_path_discrepancy':abs(observed-integrated)/integrated,
                       'unchanged_orientation_intervals':spin['unchanged_orientation_intervals']})
    changes = [{'coarse_dt_s':a['physics_dt_s'],'fine_dt_s':b['physics_dt_s'],
                'absolute_discrepancy_decreases':b['absolute_path_discrepancy_rad']<a['absolute_path_discrepancy_rad'],
                'relative_discrepancy_decreases':b['relative_path_discrepancy']<a['relative_path_discrepancy']}
               for a,b in zip(points,points[1:])]
    return {'points':points,'adjacent_changes':changes,
            'qualification':'Descriptive path discrepancy from native CUDA summaries; integrated speed is not an independent solution or an accepted physical tolerance.'}


def verify(root):
    root = Path(root).resolve()
    native = root/'run/native'
    job = (root/'job_id.txt').read_text().strip()
    accounting = subprocess.check_output(['sacct','-j',job,'--format=JobID,State,ExitCode,ElapsedRaw','-P'],text=True)
    entries = list(csv.DictReader(accounting.splitlines(),delimiter='|'))
    if not any(r['JobID']==job for r in entries) or any(r['State']!='COMPLETED' or r['ExitCode']!='0:0' for r in entries):
        raise ValueError(f'Spin job has not completed successfully: {accounting}')
    cells = [c for c in load(root/'evidence.ipynb')['cells'] if c['cell_type']=='code']
    if not cells or any(c['execution_count'] is None or not c['outputs'] or any(o['output_type']=='error' for o in c['outputs']) for c in cells):
        raise ValueError('Spin notebook is unexecuted, incomplete or failed')
    result = load(native/'result.json')
    integration = load(native/'integration.json')
    trace = load(native/'collision/angular-trace.json')
    spin = load(native/'spin-audit.json')
    initial = load(native/'spin-initialization.json')
    if result['failure'] is not None or result['steps']!=result['target_steps'] or result['trajectory_sha256']!=digest(native/'trajectory.csv'):
        raise ValueError('Spin native horizon is incomplete or changed')
    if not spin['checks'] or not all(spin['checks'].values()) or trace['samples']!=result['steps']*integration['decimation']+1 or spin['samples']!=trace['samples']:
        raise ValueError('Spin isolation or physics sample counts failed')
    for path,key in (('collision/angular-readback.jsonl','readback_sha256'),('spin-increments.csv','increments_sha256'),('spin-initialization.json','initialization_sha256')):
        if digest(native/path)!=spin[key]:
            raise ValueError(f'Spin audit binding changed: {path}')
    if 'storage_precision_sha256' in spin:
        precision = load(native/'spin-storage-precision.json')
        if digest(native/'spin-storage-precision.json')!=spin['storage_precision_sha256'] or digest(native/'spin-storage-precision.csv')!=precision['increments_sha256']:
            raise ValueError('Storage precision evidence changed')
        if precision['intervals']!=spin['samples']-1 or precision['physics_dt_s']!=integration['physics_dt_s']:
            raise ValueError('Storage precision evidence differs from the native horizon')
    if initial['selection'].get('pose_roundtrip',False):
        roundtrip = load(native/'pose-roundtrip.json')
        if digest(native/'pose-roundtrip.json')!=spin['pose_roundtrip_sha256'] or not all(roundtrip['restoration_checks'].values()) or not roundtrip['finite_readback']:
            raise ValueError('Pose roundtrip binding or restoration failed')
        if roundtrip['velocity_world']!=initial['readback_velocity_world'] or roundtrip['physics_dt_s']!=integration['physics_dt_s']:
            raise ValueError('Pose roundtrip does not match initialized motion')
    spec = load(root/'submission.json')
    harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
    receipt = load(harness/'harness.json')
    api = load(native/'collision/angular-api.json')
    if 'iteration_settings' in api:
        override = api['position_iteration_override']
        if spec['environment']['G2_ANGULAR_POSITION_ITERATIONS']!=('default' if override is None else str(override)) or receipt['angular_probe']['position_iterations']!=override:
            raise ValueError('Iteration override does not match submission and harness')
        for kind,settings in api['iteration_settings'].items():
            if any(v['requested']!=v['authored'] for v in settings.values()):
                raise ValueError('Requested and authored iteration settings differ')
            if kind=='position' and override is not None and any(v['authored']!=override for v in settings.values()):
                raise ValueError('Position iteration override is not an exact scene clamp')
    for path,checksum in receipt['files'].items():
        if digest(harness/path)!=checksum:
            raise ValueError(f'Spin harness changed: {path}')
    if digest(harness/'src/perception/spin-source.jsonl')!=initial['selection']['sha256'] or receipt['angular_probe']['zero_torque_case']!=spin['case']:
        raise ValueError('Spin source or selected case changed')
    if 'storage_precision_sha256' in spin and precision['source_sha256']!=digest(harness/'src/perception/native_spin_trace.py'):
        raise ValueError('Storage precision implementation differs from the native harness')
    if load(native/'contact-positive-control/contacts-summary.json')['tensor_contact_points']<=0:
        raise ValueError('Native contact detector control failed')
    contacts = load(native/'collision/contacts-summary.json')
    if contacts['tensor_contact_points']!=0 or contacts['inspector_headers']!=0:
        raise ValueError('Unforced spin trace contains detected inspector contacts')
    refs = {}
    for name in ('contacts-proof.json','angular-proof.json'):
        for path,checksum in load(root/'run'/name)['files'].items():
            if digest(native/path)!=checksum:
                raise ValueError(f'Native proof changed: {path}')
            refs['run/native/'+path]=checksum
        refs['run/'+name]=digest(root/'run'/name)
    for path in ('evidence.ipynb','evidence.html','evidence.py','submission.json','run/native/result.json','run/native/collision/physics.csv','run/native/collision/trace.json','run/native/gpu_samples.jsonl','run/native/parameter-audit/body-parameters.json','configuration/plan.json','configuration/sizing.json'):
        if not (root/path).stat().st_size:
            raise ValueError(f'Empty spin evidence: {path}')
        refs[path]=digest(root/path)
    verification = {'accounting':accounting,'executed_code_cells':len(cells),'files':refs,'spin':spin,
                    'harness_sha256':digest(harness/'harness.json'),'source_sha256':digest(__file__),
                    'qualification':'Bounded native zero-torque diagnostic; no mission or convergence acceptance'}
    write(root/'verification.json',verification)
    print(f'Native spin verified job={job} case={spin["case"]} samples={spin["samples"]} report={root/"verification.json"}',flush=True)
    return verification


def compare(attempts, output, vary_physics_dt=False, vary_solver=False, vary_position_iterations=False):
    if sum((vary_physics_dt,vary_solver,vary_position_iterations))>1:
        raise ValueError('Vary only one diagnostic axis per comparison')
    roots = [Path(p).resolve() for p in attempts]
    if not roots or len(roots)!=len(set(roots)):
        raise ValueError('Spin comparison requires distinct attempts')
    reports = [verify(p) for p in roots]
    cases = {r['spin']['case'] for r in reports}
    if vary_solver:
        solvers = [load(p/'run/native/collision/angular-api.json')['solver_type_requested'] for p in roots]
        if len(cases)!=1 or set(solvers)!={0,1} or len(solvers)!=len(set(solvers)):
            raise ValueError('Solver comparison requires one rate case under both native solver modes')
        for root,solver in zip(roots,solvers):
            api = load(root/'run/native/collision/angular-api.json')
            if api['solver_attributes']['physxScene:solverType']!=('TGS' if solver==1 else 'PGS'):
                raise ValueError('Requested and authored solver settings differ')
            if load(root/'submission.json')['environment']['G2_ANGULAR_SOLVER']!=str(solver):
                raise ValueError('Solver variation does not match the submitted mode')
    elif vary_position_iterations:
        counts = [load(p/'run/native/collision/angular-api.json')['position_iteration_override'] for p in roots]
        if len(cases)!=1 or len(counts)<2 or any(type(n) is not int or n<1 for n in counts) or len(counts)!=len(set(counts)):
            raise ValueError('Iteration comparison requires one rate case at distinct explicit position clamps')
    elif vary_physics_dt:
        intervals = [load(p/'run/native/integration.json')['physics_dt_s'] for p in roots]
        if len(cases)!=1 or len(intervals)<2 or len(intervals)!=len(set(intervals)):
            raise ValueError('Physics interval comparison requires one rate case at distinct intervals')
    elif cases!={'plateau','motion'} or len(roots)!=len(cases):
        raise ValueError('Spin comparison requires one verified attempt per selection case')
    reference = roots[0]
    reference_spec = load(reference/'submission.json')
    reference_harness = Path(reference_spec['environment']['G2_OPERATING_HARNESS'])
    reference_sources = {p:d for p,d in load(reference_harness/'harness.json')['files'].items() if p.endswith('.py')}
    for root in roots[1:]:
        paths = ['configuration.json','parameter-audit/body-parameters.json']
        if not (vary_solver or vary_position_iterations):
            paths.append('collision/angular-api.json')
        if not vary_physics_dt:
            paths.append('integration.json')
        for path in paths:
            if load(root/'run/native'/path)!=load(reference/'run/native'/path):
                raise ValueError(f'Spin comparison configuration changed: {path}')
        if vary_solver:
            apis = [load(p/'run/native/collision/angular-api.json') for p in (reference,root)]
            for api in apis:
                api.pop('solver_type_requested')
                api['solver_attributes'].pop('physxScene:solverType')
            if apis[0]!=apis[1]:
                raise ValueError('Solver comparison changed other native API settings')
        if vary_position_iterations:
            apis = [load(p/'run/native/collision/angular-api.json') for p in (reference,root)]
            for api in apis:
                api.pop('position_iteration_override')
                api['iteration_settings'].pop('position')
            if apis[0]!=apis[1]:
                raise ValueError('Position iteration comparison changed other native API settings')
        spec = load(root/'submission.json')
        keys = ['G2_OPERATING_RUNTIME','G2_OPERATING_SCENE','G2_OPERATING_PROTOCOL','G2_OPERATING_CONTAINER','G2_ABORT_PROBE_STEPS','G2_ANGULAR_EXTERNAL_FORCES','G2_ANGULAR_SYNCHRONIZE','G2_ANGULAR_HOLD_FIRST_ACTION']
        if not vary_physics_dt:
            keys.append('G2_PHYSICS_REFINEMENT')
        for key in keys:
            if spec['environment'][key]!=reference_spec['environment'][key]:
                raise ValueError(f'Spin comparison environment changed: {key}')
        if not vary_solver and spec['environment'].get('G2_ANGULAR_SOLVER')!=reference_spec['environment'].get('G2_ANGULAR_SOLVER'):
            raise ValueError('Spin comparison changed the native solver')
        if not vary_position_iterations and spec['environment'].get('G2_ANGULAR_POSITION_ITERATIONS')!=reference_spec['environment'].get('G2_ANGULAR_POSITION_ITERATIONS'):
            raise ValueError('Spin comparison changed the position iteration clamp')
        harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
        sources = {p:d for p,d in load(harness/'harness.json')['files'].items() if p.endswith('.py')}
        if sources!=reference_sources:
            raise ValueError('Spin comparison native Python implementation changed')
        for path in ('native_spin_trace.py','native_angular_trace.py','native_abort_retreat.py','run_group3_pilot.py','spin-source.jsonl'):
            if digest(harness/'src/perception'/path)!=digest(reference_harness/'src/perception'/path):
                raise ValueError(f'Spin comparison source changed: {path}')
        a,b = load(reference/'run/native/initial-state.json'),load(root/'run/native/initial-state.json')
        keys = ['position_m','quaternion_xyzw','linear_velocity_mps']
        if vary_physics_dt or vary_solver or vary_position_iterations:
            keys.append('angular_velocity_radps')
        for key in keys:
            if a[key]!=b[key]:
                raise ValueError(f'Spin comparison initial state changed: {key}')
        if vary_physics_dt or vary_solver or vary_position_iterations:
            first = load(reference/'run/native/spin-initialization.json')
            current = load(root/'run/native/spin-initialization.json')
            for key in ('selection','source_physics_step','requested_velocity_world','readback_velocity_world','zero_action'):
                if first[key]!=current[key]:
                    raise ValueError(f'Spin refinement initialization changed: {key}')
            if vary_physics_dt and not current['selection'].get('vary_physics_dt',False):
                raise ValueError('Physics interval variation was not declared')
            integrations = [load(p/'run/native/integration.json') for p in (reference,root)]
            if integrations[0]['control_dt_s']!=integrations[1]['control_dt_s']:
                raise ValueError('Spin refinement changed the control interval')
            for p,integration in zip((reference,root),integrations):
                spin = load(p/'run/native/spin-audit.json')
                if spin['physics_dt_s']!=integration['physics_dt_s'] or spin['simulated_duration_s']!=reports[0]['spin']['simulated_duration_s']:
                    raise ValueError('Spin refinement changed duration or physics timing binding')
    result = {'schema':'g2_native_spin_comparison_v1','runs':[{'attempt':str(root),'verification_sha256':digest(root/'verification.json'),'spin':report['spin'],'solver':load(root/'run/native/collision/angular-api.json')['solver_attributes'],'position_iteration_override':load(root/'run/native/collision/angular-api.json').get('position_iteration_override')} for root,report in zip(roots,reports)],
              'comparison_axis':'solver_type' if vary_solver else 'physics_dt' if vary_physics_dt else 'position_iterations' if vary_position_iterations else 'initial_angular_velocity',
              'matched_inputs_except_initial_angular_velocity':not (vary_physics_dt or vary_solver or vary_position_iterations),
              'matched_inputs_except_comparison_axis':True,'convergence_validated':False,'root_cause_confirmed':False,
              'qualification':'Matched zero-torque diagnostic with only the declared comparison axis varied. This comparison does not localize the engine cause or establish convergence.'}
    if vary_physics_dt:
        result['refinement_response'] = refinement_response(reports)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Spin comparison output already exists')
    write(output,result)
    print(f'Native spin comparison report={output} convergence_validated={False}',flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--vary-physics-dt',action='store_true')
    parser.add_argument('--vary-solver',action='store_true')
    parser.add_argument('--vary-position-iterations',action='store_true')
    args = parser.parse_args()
    compare(args.attempt,args.output,args.vary_physics_dt,args.vary_solver,args.vary_position_iterations)
