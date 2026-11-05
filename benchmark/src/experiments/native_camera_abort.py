"""Bind live camera decisions to native abort authority and physical outcomes."""
from pathlib import Path

from handoff import load_json, verify_reference, install, digest
from native_abort_observer import write


class CameraAbortAudit:
    def __init__(self, root):
        self.root = Path(root)
        (self.root/'camera_abort_events').mkdir(parents=True, exist_ok=True)
        self.rows = []

    def record(self, reference):
        event = load_json(verify_reference(reference,self.root))
        if event['kind']!='outcome':
            raise ValueError('Camera abort audit requires a completed physical outcome')
        outcome = event['payload']
        intent_event = load_json(verify_reference(outcome['intent'],self.root))
        command = load_json(verify_reference(outcome['command'],self.root))
        intent = intent_event['payload']
        telemetry = outcome['restricted_next_telemetry']
        if event['action_id']!=intent_event['action_id'] or command['intent']!=outcome['intent'] or command['commanded_action']!=outcome['commanded_action']:
            raise ValueError('Camera abort outcome changed its command identity')
        phase = intent['native_flight']['phase']
        abort_authority = phase in ('abort','outer_orbit')
        route = outcome['route']
        guarded = not abort_authority or (not route['accepted'] and route['command'] is None and route['view'] is None and command['guidance'] is None)
        if not guarded:
            raise ValueError('Camera guidance overrode native abort authority')
        step = intent['step']
        if step!=len(self.rows) or telemetry['step']!=step+1:
            raise ValueError('Camera abort evidence omitted a decision or physics outcome')
        row = {'step':step,'phase':phase,'outcome':reference,'belief_present':outcome['received_belief'] is not None,
               'request_kind':outcome['requested_action']['kind'],'abort_authority':abort_authority,
               'guard_passed':guarded,'abort_completed_event':telemetry['abort_completed_event']}
        event_path = self.root/'camera_abort_events'/f'{step}.json'
        install(event_path,row)
        self.rows.append(row)
        accepted = False
        request_path = self.root/'abort-diagnostic/abort-requests.json'
        if request_path.exists():
            accepted = load_json(request_path)['accepted_request_seen']
        camera_abort_steps = sum(r['abort_authority'] and r['belief_present'] for r in self.rows)
        completed = any(r['abort_completed_event'] for r in self.rows)
        write(self.root/'camera-abort.json', {'schema':'g2_camera_abort_authority_v1','steps':len(self.rows),'last_event':{'path':str(event_path.relative_to(self.root)),'sha256':digest(event_path)},
                'accepted_request_seen':accepted,'camera_belief_abort_steps':camera_abort_steps,'completion_seen':completed,
                'camera_abort_authority_exercised':accepted and camera_abort_steps>0,
                'camera_abort_completed':accepted and camera_abort_steps>0 and completed,
                'continuous_collision_safety_validated':False})
        print(f'Camera abort audit step={step} phase={phase} belief_present={row["belief_present"]} authority_guard={guarded} completion={completed}',flush=True)
