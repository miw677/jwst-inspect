"""Read native parameters and exercise public abort eligibility without forcing phase."""
import json
import math
import os
from pathlib import Path


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def parameters(environment, output):
    import omni.usd

    body = environment._inspector
    view = body.root_view
    stage = omni.usd.get_context().get_stage()
    prims = []
    for path in view.prim_paths:
        prim = stage.GetPrimAtPath(path)
        values = {}
        for attribute in prim.GetAttributes():
            name = attribute.GetName()
            if name.startswith(('physics:', 'physxRigidBody:')):
                value = attribute.Get()
                if isinstance(value, float) and not math.isfinite(value):
                    values[name] = {'value':None, 'nonfinite':str(value), 'authored':attribute.HasAuthoredValueOpinion()}
                elif value is None or isinstance(value, (bool, int, float, str)):
                    values[name] = {'value':value, 'authored':attribute.HasAuthoredValueOpinion()}
                else:
                    values[name] = {'text':str(value), 'authored':attribute.HasAuthoredValueOpinion()}
        prims.append({'path':path,'attributes':values})
    report = {'schema':'g2_native_body_readback_v1','mass_kg':view.get_masses().numpy().tolist(),'inertia_kgm2':view.get_inertias().numpy().tolist(),'com_transforms':view.get_coms().numpy().tolist(),'composed_usd':prims,'declared_mass_kg':environment.mission_cfg.mass_kg,'declared_inertia_kgm2':environment.mission_cfg.inertia_kgm2,'damping_reader_names':[name for name in dir(view) if name.startswith('get_') and 'damp' in name],'damping_engine_readback_verified':False,'qualification':'Mass and inertia read from live rigid-body view. USD attributes report composed authored/default properties; they do not establish effective engine damping or external wrench behavior.'}
    write(Path(output)/'body-parameters.json',report)
    print(f'Native body readback mass={report["mass_kg"]} inertia={report["inertia_kgm2"]} output={output}',flush=True)


class AbortObserver:
    def __init__(self, environment, output):
        self.environment = environment
        self.output = Path(output)
        self.rejected = self.accepted = False
        self.first_step = int(os.environ.get('G2_ABORT_REQUEST_FIRST_STEP','0'))
        if self.first_step < 0:
            raise ValueError('Abort diagnostic request step must be nonnegative')
        self.history = []

    def before(self, step):
        state = self.environment.flight_state()
        phase = state['phase']
        eligible = 'abort' in state['available_commands']
        if step < self.first_step or self.accepted or (not eligible and self.rejected):
            return
        response = self.environment.request_flight_command('abort')
        self.history.append({'step':step,'phase_before':phase,'response':response,'phase_after':self.environment.flight_state()['phase']})
        self.accepted = bool(response['accepted'])
        self.rejected = self.rejected or not self.accepted
        write(self.output/'abort-requests.json',{'schema':'g2_native_abort_requests_v1','requests':self.history,'accepted_request_seen':self.accepted,'rejection_seen':self.rejected,'abort_completion_validated':False,'diagnostic_only':True})
        print(f'Abort diagnostic step={step} phase={phase} accepted={self.accepted} response={response}',flush=True)
