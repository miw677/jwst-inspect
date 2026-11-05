"""Prepare real engine contact reporting and CCD inspection around the native abort."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess

from native_collision_probe import prepare as prepare_collision
from full_flight_launch import load,write,digest


def prepare(report, measurement=None, refinement=1, baseline=None, intermediate=None):
    if not isinstance(refinement,int) or refinement<1:
        raise ValueError('Physics refinement must be a positive integer')
    if intermediate is not None and baseline is None:
        raise ValueError('Three-step comparison requires a coarse baseline')
    root = prepare_collision(report)
    spec = load(root/'submission.json')
    harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
    spec['environment']['G2_PHYSICS_REFINEMENT']=str(refinement)
    if baseline is not None:
        spec['environment']['G2_CONVERGENCE_BASELINE']=str(Path(baseline).resolve())
    if intermediate is not None:
        spec['environment']['G2_CONVERGENCE_INTERMEDIATE']=str(Path(intermediate).resolve())
    module = harness/'src/perception/native_contact_trace.py'
    shutil.copy2(Path(__file__).with_name(module.name),module)
    runtime = harness/'src/perception/native_abort_retreat.py'
    source = runtime.read_text()
    marker = '    from native_collision_trace import CollisionTrace, audit'
    if source.count(marker)!=1:
        raise ValueError('Native collision trace boundary changed')
    source = source.replace(marker,'    from native_collision_trace import audit\n    from native_contact_trace import ContactTrace as CollisionTrace')
    compile(source,str(runtime),'exec');runtime.write_text(source)
    entry = harness/'src/perception/run_group3_pilot.py'
    source = entry.read_text()
    marker = '        environment = IsaacInspectionEnv(cfg=_build_environment_config(native, run_config))'
    replacement = '''        from native_contact_trace import configure, positive_control
        from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
        class ContactEnvironment(IsaacInspectionEnv):
            def _setup_scene(self):
                super()._setup_scene()
                configure(omni.usd.get_context().get_stage())
        contact_cfg = _build_environment_config(native, run_config)
        if contact_cfg.sim.physics is None:
            contact_cfg.sim.physics = PhysxCfg()
        contact_cfg.sim.physics.enable_ccd = True
        refinement = int(os.environ.get('G2_PHYSICS_REFINEMENT','1'))
        if refinement<1:
            raise ValueError('Physics refinement must be positive')
        contact_cfg.sim.dt /= refinement
        contact_cfg.decimation *= refinement
        contact_cfg.sim.render_interval *= refinement
        from native_abort_observer import write as write_integration
        write_integration(args.output/'integration.json', {'refinement':refinement,'physics_dt_s':contact_cfg.sim.dt,'decimation':contact_cfg.decimation,'control_dt_s':contact_cfg.sim.dt*contact_cfg.decimation})
        environment = ContactEnvironment(cfg=contact_cfg)'''
    if source.count(marker)!=1:
        raise ValueError('Native environment construction changed')
    source=source.replace(marker,replacement)
    marker='        audit(args.output, environment.device)'
    if source.count(marker)!=1:
        raise ValueError('Native abort audit boundary changed')
    source=source.replace(marker,marker+"\n        positive_control(environment, args.output/'contact-positive-control')")
    marker="        positive_control(environment, args.output/'contact-positive-control')"
    source=source.replace(marker,marker+"\n        if os.environ.get('G2_CONVERGENCE_BASELINE'):\n            from native_refinement import compare\n            compare(args.output, os.environ['G2_CONVERGENCE_BASELINE'], environment.device)")
    marker="            compare(args.output, os.environ['G2_CONVERGENCE_BASELINE'], environment.device)"
    source=source.replace(marker,marker+"\n        if os.environ.get('G2_CONVERGENCE_INTERMEDIATE'):\n            from native_refinement import compare_three\n            compare_three(args.output, os.environ['G2_CONVERGENCE_BASELINE'], os.environ['G2_CONVERGENCE_INTERMEDIATE'], environment.device)")
    comparison=harness/'src/perception/native_refinement.py'
    shutil.copy2(Path(__file__).with_name(comparison.name),comparison)
    compile(source,str(entry),'exec');entry.write_text(source)
    receipt=load(harness/'harness.json')
    receipt['files'].update({str(p.relative_to(harness)):digest(p) for p in (runtime,module,entry,comparison)})
    receipt['contacts']={'source_sha256':digest(__file__),'purpose':'Actual engine contact reporting, requested scene CCD, speculative body CCD and separate real-scene overlap calibration'}
    write(harness/'harness.json',receipt)
    sizepath=Path(spec['environment']['G2_OPERATING_SIZING']);size=load(sizepath)
    size['native_harness']['sha256']=digest(harness/'harness.json');write(sizepath,size)
    source=(root/'evidence.py').read_text()
    source += "\n# %%\n# Require the real-scene detector control and bind all engine evidence.\nCONTACTS = load_json(NATIVE/'collision/contacts-summary.json')\nPOSITIVE = load_json(NATIVE/'contact-positive-control/contacts-summary.json')\nif POSITIVE['tensor_contact_points'] <= 0:\n    raise ValueError('Contact detector positive control did not pass')\nQUERY = load_json(NATIVE/'collision/engine-collider-query.json')\nif not QUERY['finished'] or not QUERY['colliders'] or any(c['result'] != 'PhysxPropertyQueryResult.VALID' for c in QUERY['colliders']):\n    raise ValueError('Native inspector collider query did not complete successfully')\nCONTACT_FILES = ['integration.json','collision/engine-start.json','collision/engine-end.json','collision/engine-collider-query.json','collision/contacts.jsonl','collision/contacts-summary.json','contact-positive-control/selection.json','contact-positive-control/engine-start.json','contact-positive-control/engine-end.json','contact-positive-control/engine-collider-query.json','contact-positive-control/physics.csv','contact-positive-control/contacts.jsonl','contact-positive-control/contacts-summary.json']\ninstall(OUTPUT/'contacts-proof.json', {'files':{p:digest(NATIVE/p) for p in CONTACT_FILES},'flight_contacts':CONTACTS,'positive_control':POSITIVE,'continuous_collision_safety_validated':False})\nprint(f'Native contacts={CONTACTS} positive_control={POSITIVE}',flush=True)\n"
    if baseline is not None:
        source += "\n# %%\n# Retain the actual refinement comparison without promoting convergence acceptance.\nREFINEMENT = load_json(NATIVE/'refinement-comparison.json')\ninstall(OUTPUT/'refinement-proof.json', {'comparison_sha256':digest(NATIVE/'refinement-comparison.json'),'integration_sha256':digest(NATIVE/'integration.json'),'convergence_validated':False})\nprint(f'Refinement evidence={REFINEMENT}',flush=True)\n"
    if intermediate is not None:
        source += "\n# %%\n# Bind three matched physics resolutions without inventing an acceptance tolerance.\nTHREE_STEP = load_json(NATIVE/'three-step-comparison.json')\ninstall(OUTPUT/'three-step-proof.json', {'report_sha256':digest(NATIVE/'three-step-comparison.json'),'differences_sha256':digest(NATIVE/'three-step-differences.csv'),'convergence_validated':False})\nprint(f'Three-step comparison={THREE_STEP}',flush=True)\n"
    (root/'evidence.py').write_text(source)
    subprocess.run(['jwst-nb','check',str(root/'evidence.py')],check=True)
    subprocess.run(['jwst-nb','build',str(root/'evidence.py')],check=True)
    identity=load(root/'collision-identity.json');identity['files']={p:digest(p) for p in identity['files']}
    identity['files'].update({str(p):digest(p) for p in (module,Path(__file__).resolve())})
    if measurement is not None:
        measurement=Path(measurement).resolve()
        previous=load(measurement/'submission.json');measured=load(measurement/'run/native/result.json')
        proof=load(measurement/'run/contacts-proof.json')
        if proof['positive_control']['tensor_contact_points']<=0:
            raise ValueError('Contact measurement lacks detector calibration')
        for path, checksum in proof['files'].items():
            if digest(measurement/'run/native'/path)!=checksum:
                raise ValueError('Contact measurement evidence changed')
        if previous['environment'].get('G2_PHYSICS_REFINEMENT')!=str(refinement) or previous['environment'].get('G2_CONVERGENCE_BASELINE')!=spec['environment'].get('G2_CONVERGENCE_BASELINE'):
            raise ValueError('Refinement measurement identity changed')
        if previous['environment'].get('G2_CONVERGENCE_INTERMEDIATE')!=spec['environment'].get('G2_CONVERGENCE_INTERMEDIATE'):
            raise ValueError('Intermediate refinement measurement changed')
        old=Path(previous['environment']['G2_OPERATING_HARNESS'])
        for path in (runtime,module,entry,comparison,harness/'src/perception/native_collision_trace.py'):
            if digest(path)!=digest(old/path.relative_to(harness)):
                raise ValueError('Native contact measurement source changed')
        if measured['failure'] is not None or measured['trajectory_sha256']!=digest(measurement/'run/native/trajectory.csv'):
            raise ValueError('Contact measurement failed or changed')
        for key in ('G2_OPERATING_RUNTIME','G2_OPERATING_SCENE','G2_OPERATING_PROTOCOL','G2_OPERATING_CONTAINER'):
            if previous['environment'][key]!=spec['environment'][key]:
                raise ValueError('Contact measurement environment changed')
        for path,checksum in load(measurement/'contact-identity.json')['files'].items():
            if str(Path(previous['environment']['G2_OPERATING_RUNTIME'])) in path and digest(path)!=checksum:
                raise ValueError('Native runtime changed')
        job=(measurement/'job_id.txt').read_text().strip()
        accounting=subprocess.check_output(['sacct','-j',job,'--format=JobID,State,ExitCode,ElapsedRaw','-P'],text=True)
        rows=list(csv.DictReader(accounting.splitlines(),delimiter='|'))
        if not rows or any(row['State']!='COMPLETED' or row['ExitCode']!='0:0' for row in rows):
            raise ValueError('Contact measurement job did not complete')
        elapsed=float(next(row for row in rows if row['JobID']==job)['ElapsedRaw'])
        steps=load(measurement/'run/native/configuration.json')['mission']['episode_length_steps']
        expected=elapsed-measured['elapsed_s']+measured['elapsed_s']/measured['steps']*steps
        if not 0<expected<float(os.environ.get('GPU_PREFLIGHT_LONG_RUN_S','1800')):
            raise ValueError('Contact experiment requires separate long-run preflight')
        evidence=root/'configuration/contact-measurement.json'
        write(evidence,{'measurement':str(measurement),'result_sha256':digest(measurement/'run/native/result.json'),'accounting':accounting,'expected_s':expected,'steps':steps})
        spec['environment']['G2_ABORT_PROBE_STEPS']=str(steps);spec['expected_wall_s']=expected
        size['expected_probe_s']={'value':expected,'source':'derived','evidence':str(evidence)};write(sizepath,size)
        planpath=root/'configuration/plan.json';plan=load(planpath)
        plan['expected_wall_s']={'value':expected,'source':str(evidence)};plan['single_worker_profile']['unit_wall_s']={'value':expected,'source':str(evidence)};write(planpath,plan)
        comment=subprocess.check_output(['jwst-gpu-plan','comment',str(planpath)],text=True).strip()
        margin=float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
        if not math.isfinite(margin) or margin<=0:
            raise ValueError('Invalid scheduler headroom')
        spec['command']=[('--comment='+comment if s.startswith('--comment=') else '--time='+str(math.ceil(expected*(1+margin)/60)) if s.startswith('--time=') else s) for s in spec['command']]
        write(root/'submission.json',spec)
        identity['files']={p:digest(p) for p in identity['files']};identity['files'][str(evidence)]=digest(evidence)
    write(root/'submission.json',spec)
    identity['files']={p:digest(p) for p in identity['files']}
    write(root/'contact-identity.json',identity)
    print(f'Native contacts prepared attempt={root} submitted={False}',flush=True)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--measurement',type=Path)
    parser.add_argument('--refinement',type=int,default=int(os.environ.get('G2_PHYSICS_REFINEMENT','1')))
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--intermediate',type=Path)
    args=parser.parse_args();prepare(args.report,args.measurement,args.refinement,args.baseline,args.intermediate)
