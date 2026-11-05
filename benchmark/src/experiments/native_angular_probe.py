"""Prepare a bounded native angular readback experiment in an isolated harness."""
import argparse
from pathlib import Path
import shutil
import subprocess

from full_flight_launch import load, write, digest
from native_contact_probe import prepare as prepare_contact


def prepare(report, refinement, synchronize=False, hold_first_action=False, external_forces_every_iteration=None, zero_torque_source=None, zero_torque_case=None, vary_physics_dt=False, solver_type=None, pose_roundtrip=False, position_iterations=None):
    if (zero_torque_source is None) != (zero_torque_case is None):
        raise ValueError('Zero-torque source and case must be provided together')
    if zero_torque_case is not None and (hold_first_action or zero_torque_case not in ('plateau','motion')):
        raise ValueError('Zero-torque rotation requires a supported case without held controller actions')
    if vary_physics_dt and zero_torque_source is None:
        raise ValueError('Physics interval comparison requires a zero-torque source')
    if solver_type not in (None,0,1) or (pose_roundtrip and zero_torque_source is None):
        raise ValueError('Unsupported solver or pose roundtrip without a zero-torque source')
    if position_iterations is not None and (type(position_iterations) is not int or position_iterations<1):
        raise ValueError('Position iteration override must be a positive integer')
    root = prepare_contact(report, refinement=refinement)
    spec = load(root/'submission.json')
    spec['environment']['G2_ANGULAR_SYNCHRONIZE'] = '1' if synchronize else '0'
    spec['environment']['G2_ANGULAR_HOLD_FIRST_ACTION'] = '1' if hold_first_action else '0'
    spec['environment']['G2_ANGULAR_EXTERNAL_FORCES'] = 'default' if external_forces_every_iteration is None else str(int(external_forces_every_iteration))
    spec['environment']['G2_ANGULAR_SOLVER'] = 'default' if solver_type is None else str(solver_type)
    spec['environment']['G2_ANGULAR_POSITION_ITERATIONS'] = 'default' if position_iterations is None else str(position_iterations)
    write(root/'submission.json',spec)
    harness = Path(spec['environment']['G2_OPERATING_HARNESS'])
    module = harness/'src/perception/native_angular_trace.py'
    shutil.copyfile(Path(__file__).with_name(module.name),module)
    runtime = harness/'src/perception/native_abort_retreat.py'
    source = runtime.read_text()
    marker = 'from native_contact_trace import ContactTrace as CollisionTrace'
    if source.count(marker)!=1:
        raise ValueError('Native contact trace boundary changed')
    source=source.replace(marker,'from native_angular_trace import AngularTrace as CollisionTrace')
    marker = '    count = 0'
    if source.count(marker)!=1:
        raise ValueError('Native action initialization changed')
    source=source.replace(marker,marker+"\n    held_action = None\n    hold_first_action = os.environ.get('G2_ANGULAR_HOLD_FIRST_ACTION','0') == '1'")
    marker = '                action = controller.act(**environment.get_controller_inputs(observation))'
    if source.count(marker)!=1:
        raise ValueError('Native controller action boundary changed')
    source=source.replace(marker,"""                if hold_first_action and held_action is not None:
                    action = held_action.clone()
                else:
                    action = controller.act(**environment.get_controller_inputs(observation))
                    if hold_first_action:
                        held_action = action.detach().clone()
                        write(output/'held-action.json', {'action':held_action.tolist(),'source':'First native controller command after normal reset','qualification':'Held command diagnostic; native actuator limits and delay remain active, no policy acceptance'})""")
    spin_files = []
    if zero_torque_source is not None:
        from json import loads
        source_path = Path(zero_torque_source).resolve()
        trace = loads(source_path.with_name('angular-trace.json').read_text())
        if trace['readback_sha256'] != digest(source_path):
            raise ValueError('Zero-torque source trace changed')
        spin_module = harness/'src/perception/native_spin_trace.py'
        shutil.copyfile(Path(__file__).with_name(spin_module.name),spin_module)
        spin_source = harness/'src/perception/spin-source.jsonl'
        shutil.copyfile(source_path,spin_source)
        spin_config = harness/'src/perception/spin-config.json'
        write(spin_config,{'case':zero_torque_case,'source':str(source_path),'sha256':digest(spin_source),
                          'source_physics_dt_s':trace['physics_dt_s'],'samples':trace['samples'],'vary_physics_dt':vary_physics_dt,'pose_roundtrip':pose_roundtrip})
        spin_files = [spin_module,spin_source,spin_config]
        marker = '    controller.reset()'
        if source.count(marker)!=1:
            raise ValueError('Native spin initialization boundary changed')
        source=source.replace(marker,marker+"\n    from native_spin_trace import initialize\n    spin_action = initialize(environment, output)")
        source=source.replace("                if request is None and 'abort' in state['available_commands']:","                if spin_action is None and request is None and 'abort' in state['available_commands']:")
        source=source.replace('                if hold_first_action and held_action is not None:',
                              '                if spin_action is not None:\n                    action = spin_action.clone()\n                elif hold_first_action and held_action is not None:')
    compile(source,str(runtime),'exec');runtime.write_text(source)
    entry = harness/'src/perception/run_group3_pilot.py'
    source=entry.read_text()
    marker='        environment = ContactEnvironment(cfg=contact_cfg)'
    if source.count(marker)!=1:
        raise ValueError('Native solver construction boundary changed')
    source=source.replace(marker,"""        external_forces = os.environ.get('G2_ANGULAR_EXTERNAL_FORCES','default')
        if external_forces not in ('default','0','1'):
            raise ValueError('Invalid external-force experiment mode')
        if external_forces != 'default':
            contact_cfg.sim.physics.enable_external_forces_every_iteration = external_forces == '1'
        solver = os.environ.get('G2_ANGULAR_SOLVER','default')
        if solver not in ('default','0','1'):
            raise ValueError('Invalid solver experiment mode')
        if solver != 'default':
            contact_cfg.sim.physics.solver_type = int(solver)
        iterations = os.environ.get('G2_ANGULAR_POSITION_ITERATIONS','default')
        if iterations != 'default':
            count = int(iterations)
            if not contact_cfg.sim.physics.min_position_iteration_count <= count <= contact_cfg.sim.physics.max_position_iteration_count:
                raise ValueError('Position iterations outside installed scene bounds')
            contact_cfg.sim.physics.min_position_iteration_count = count
            contact_cfg.sim.physics.max_position_iteration_count = count
"""+marker)
    marker='        audit(args.output, environment.device)'
    if source.count(marker)!=1:
        raise ValueError('Native audit boundary changed')
    source=source.replace(marker,marker+"\n        from native_angular_trace import audit as angular_audit\n        angular_audit(args.output/'collision', environment.device)")
    if zero_torque_source is not None:
        marker = "        angular_audit(args.output/'collision', environment.device)"
        source=source.replace(marker,marker+"\n        from native_spin_trace import audit as spin_audit\n        spin_audit(args.output, environment.device)")
    compile(source,str(entry),'exec');entry.write_text(source)
    receipt=load(harness/'harness.json')
    receipt['files'].update({str(p.relative_to(harness)):digest(p) for p in [module,runtime,entry,*spin_files]})
    receipt['angular_probe']={'source_sha256':digest(__file__),'refinement':refinement,'synchronize':synchronize,'hold_first_action':hold_first_action,'external_forces_every_iteration':external_forces_every_iteration,'zero_torque_case':zero_torque_case,'vary_physics_dt':vary_physics_dt,'solver_type':solver_type,'pose_roundtrip':pose_roundtrip}
    receipt['angular_probe']['position_iterations'] = position_iterations
    write(harness/'harness.json',receipt)
    sizepath=Path(spec['environment']['G2_OPERATING_SIZING']);size=load(sizepath)
    size['native_harness']['sha256']=digest(harness/'harness.json');write(sizepath,size)
    notebook=root/'evidence.py'
    source=notebook.read_text()+"\n# %% [markdown]\n# ## 7. Angular Readback\n# Compare uncached tensor views with the direct PhysX pose at each physics step; retain unavailable paths explicitly.\n\n# %%\n# Bind native per-substep angular evidence without granting convergence acceptance.\nANGULAR = load_json(NATIVE/'collision/angular-audit.json')\nANGULAR_FILES = ['collision/angular-api.json','collision/angular-readback.jsonl','collision/angular-trace.json','collision/angular-audit.json']\ninstall(OUTPUT/'angular-proof.json', {'files':{p:digest(NATIVE/p) for p in ANGULAR_FILES},'convergence_validated':False})\nprint(f'Native angular evidence={ANGULAR}',flush=True)\n"
    if hold_first_action:
        source=source.replace("install(OUTPUT/'angular-proof.json'", "ANGULAR_FILES.append('held-action.json')\ninstall(OUTPUT/'angular-proof.json'")
    if zero_torque_source is not None:
        source=source.replace("install(OUTPUT/'angular-proof.json'", "ANGULAR_FILES.extend(['spin-initialization.json','spin-audit.json','spin-increments.csv'])\nprint(f'Zero-torque rotation evidence={load_json(NATIVE/\"spin-audit.json\")}',flush=True)\ninstall(OUTPUT/'angular-proof.json'")
    if pose_roundtrip:
        source=source.replace("install(OUTPUT/'angular-proof.json'", "ANGULAR_FILES.append('pose-roundtrip.json')\nprint(f'Native pose roundtrip={load_json(NATIVE/\"pose-roundtrip.json\")}',flush=True)\ninstall(OUTPUT/'angular-proof.json'")
    if zero_torque_source is not None:
        source=source.replace("install(OUTPUT/'angular-proof.json'", "ANGULAR_FILES.extend(['spin-storage-precision.json','spin-storage-precision.csv'])\nprint(f'Native storage precision={load_json(NATIVE/\"spin-storage-precision.json\")}',flush=True)\ninstall(OUTPUT/'angular-proof.json'")
    notebook.write_text(source)
    subprocess.run(['jwst-nb','check',str(notebook)],check=True)
    subprocess.run(['jwst-nb','build',str(notebook)],check=True)
    identity=load(root/'contact-identity.json')
    identity['files']={p:digest(p) for p in identity['files']}
    identity['files'].update({str(module):digest(module),str(Path(__file__).resolve()):digest(__file__)})
    write(root/'angular-identity.json',identity)
    print(f'Angular readback probe prepared root={root} refinement={refinement} submitted={False}',flush=True)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--refinement',type=int,required=True)
    parser.add_argument('--synchronize',action='store_true')
    parser.add_argument('--hold-first-action',action='store_true')
    parser.add_argument('--external-forces-every-iteration',type=int,choices=(0,1))
    parser.add_argument('--zero-torque-source',type=Path)
    parser.add_argument('--zero-torque-case',choices=('plateau','motion'))
    parser.add_argument('--vary-physics-dt',action='store_true')
    parser.add_argument('--solver-type',type=int,choices=(0,1))
    parser.add_argument('--pose-roundtrip',action='store_true')
    parser.add_argument('--position-iterations',type=int)
    args=parser.parse_args();prepare(args.report,args.refinement,args.synchronize,args.hold_first_action,args.external_forces_every_iteration,args.zero_torque_source,args.zero_torque_case,args.vary_physics_dt,args.solver_type,args.pose_roundtrip,args.position_iterations)
