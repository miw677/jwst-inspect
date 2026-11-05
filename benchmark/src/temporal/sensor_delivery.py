"""Release modeled camera packets only at evidenced native clock callbacks."""
import copy
import hashlib
from pathlib import Path

from camera_events import check_clock, read_camera_receipt
from camera_timing import CameraTimingPolicy, sourced_value
from handoff import EventJournal, canonical, digest, integer, keys, load_json, verify_reference
from sensor_effects import delivery_parameters


class CameraDeliveryQueue:
    """Persist pending, dropped and delivered packets without rewriting native receipts."""

    def __init__(self, directory, *, source_root, schedule_root, clock, camera_id, mode, identity):
        check_clock(clock)
        if mode not in ('native_callback', 'retained_callback_replay'):
            raise ValueError('Delivery execution mode must be explicit')
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError('Delivery requires a camera identity')
        self.source_root, self.schedule_root = Path(source_root).resolve(), Path(schedule_root).resolve()
        self.clock, self.camera_id, self.mode = copy.deepcopy(clock), camera_id, mode
        self.state = {'tick': None, 'packets': {}}
        self.count = 0
        self.journal = EventJournal(directory, {'schema': 'g2_camera_delivery_v1', 'clock': clock,
            'camera_id': camera_id, 'mode': mode, 'producer': identity, 'source_root': str(self.source_root),
            'schedule_root': str(self.schedule_root), 'implementation_sha256': digest(__file__),
            'source_kind': 'synthetic_proxy', 'sensor_calibrated': False})
        try:
            for event in self.journal.events():
                self._apply(event)
                self.count += 1
        except BaseException:
            self.close()
            raise

    def _clock(self, ref):
        path = verify_reference(ref, self.source_root)
        row = load_json(path)
        sequence = integer(row['sequence'], 'clock sequence')
        if path != self.source_root / f'clock/event_{sequence}.json' or row['clock'] != self.clock:
            raise ValueError('Delivery callback belongs to a different native clock')
        if row['timing_source'] != 'native_physx_post_step_durations' or row['sensor_latency_calibrated'] is not False:
            raise ValueError('Delivery requires unqualified native physics-clock evidence')
        integer(row['mission_ns'], 'callback epoch')
        if row['last_physics_pulse'] is not None:
            pulse = load_json(verify_reference(row['last_physics_pulse'], self.source_root))
            if pulse['elapsed_ns'] != row['mission_ns'] or pulse['physics_step'] != row['physics_step']:
                raise ValueError('Delivery callback disagrees with its physics pulse')
        elif row['mission_ns'] != 0:
            raise ValueError('Advancing clock requires physics-pulse evidence')
        return row

    def _enqueue(self, payload):
        keys(payload, ('receipt', 'schedule'), 'delivery enqueue')
        receipt = read_camera_receipt(payload['receipt'], root=self.source_root, clock=self.clock)
        schedule = load_json(verify_reference(payload['schedule'], self.schedule_root))
        keys(schedule, ('schema', 'image_id', 'acquisition_ns', 'scheduled_arrival_ns', 'selected', 'dropped', 'model'), 'delivery schedule')
        if schedule['schema'] != 'g2_camera_delivery_schedule_v1' or schedule['image_id'] != receipt['image_id'] or schedule['acquisition_ns'] != receipt['acquisition_ns']:
            raise ValueError('Delivery schedule differs from its acquired image')
        if receipt['image_id'] in self.state['packets']:
            raise ValueError('Delivery cannot enqueue an image twice')
        if integer(schedule['scheduled_arrival_ns'], 'scheduled arrival') < receipt['acquisition_ns']:
            raise ValueError('Scheduled delivery cannot precede acquisition')
        if any(type(schedule[name]) is not bool for name in ('selected', 'dropped')) or schedule['dropped'] and not schedule['selected']:
            raise ValueError('Delivery selection and loss must be explicit and consistent')
        model = load_json(verify_reference(schedule['model'], self.schedule_root))
        if model['schema'] != 'g2_sensor_delivery_model_v1' or model['source_kind'] != 'synthetic_proxy' or model['sensor_calibrated'] is not False or model['native_delivery_measured'] is not False:
            raise ValueError('A delivery model cannot claim measured sensor calibration')
        if model['channel_id'] != self.camera_id or model['reset_id'] != self.clock['reset_id']:
            raise ValueError('Delivery model belongs to another camera or reset')
        for setting in model['settings'].values():
            sourced_value(setting)
        parameters = delivery_parameters(model['settings'])
        seed = integer(model['seed'], 'sensor seed')
        epoch = receipt['acquisition_ns']
        def word(effect):
            material = canonical({'seed': seed, 'channel': self.camera_id, 'reset': self.clock['reset_id'], 'effect': effect})
            prefix = hashlib.sha256(material).digest()[:8]
            if int.from_bytes(prefix, 'little') != model['effect_seeds'][effect]:
                raise ValueError('Delivery model random identity changed')
            return int.from_bytes(hashlib.sha256(prefix+epoch.to_bytes(8, 'little')+(0).to_bytes(8, 'little')).digest()[:8], 'little') >> 1
        period, phase, jitter = (parameters[name] for name in ('sample_period_ns', 'sample_phase_ns', 'latency_jitter_ns'))
        previous = max((packet['receipt']['acquisition_ns'] for packet in self.state['packets'].values()), default=model['previous_acquisition_ns'])
        if previous is not None and integer(previous, 'previous acquisition') >= epoch:
            raise ValueError('Delivery acquisitions must strictly increase')
        prior_bucket = -1 if previous is None else (previous-phase)//period
        selected = epoch >= phase and (epoch-phase)//period > prior_bucket
        dropped = selected and ((word('dropout') >> 10)+1)/float(2**53+2) < parameters['dropout_probability']
        scheduled = epoch+parameters['latency_ns']+word('latency') % (2*jitter+1)-jitter
        if scheduled > 2**63-1 or (schedule['selected'], schedule['dropped'], schedule['scheduled_arrival_ns']) != (selected, dropped, scheduled):
            raise ValueError('Delivery schedule disagrees with its sourced timing model')
        callbacks = [load_json(verify_reference(load_json(verify_reference(ref, self.source_root))['evidence'], self.source_root)) for ref in receipt['events']]
        if any(callback['schema'] != 'g2_group3_callback_v1' for callback in callbacks):
            raise ValueError('Delivery needs native camera callbacks')
        retained = load_json(verify_reference(callbacks[0]['capture'], self.source_root))
        if any(callback['capture'] != callbacks[0]['capture'] for callback in callbacks) or callbacks[-1]['image_id'] != receipt['image_id']:
            raise ValueError('Delivery camera callbacks disagree on the source image')
        frame = load_json(verify_reference(retained['restricted_frame'], self.source_root))
        if frame['source_camera_prim'] != self.camera_id or receipt['asset'] not in retained['images'].values():
            raise ValueError('Delivery source differs from its camera binding')
        ready = self._clock(callbacks[-1]['epoch']['evidence'])
        if self.state['tick'] != ready or receipt['ready_ns'] != ready['mission_ns']:
            raise ValueError('Enqueue must occur at the recorded source-readiness callback')
        image_id = receipt['image_id']
        self.state['packets'][image_id] = {'receipt': receipt, 'schedule': schedule, 'delivery_ns': None,
            'status': 'pending' if schedule['selected'] else 'unsampled', 'callback': None}

    def _advance(self, payload):
        keys(payload, ('callback',), 'delivery callback')
        tick = self._clock(payload['callback'])
        previous = self.state['tick']
        if previous is not None and (tick['sequence'] < previous['sequence'] or tick['mission_ns'] < previous['mission_ns'] or tick['wall_monotonic_ns'] < previous['wall_monotonic_ns']):
            raise ValueError('Delivery clock regressed')
        self.state['tick'] = tick
        for packet in self.state['packets'].values():
            if packet['status'] != 'pending' or packet['schedule']['scheduled_arrival_ns'] > tick['mission_ns']:
                continue
            packet['status'] = 'dropped' if packet['schedule']['dropped'] else 'delivered'
            packet['callback'] = copy.deepcopy(payload['callback'])
            if packet['status'] == 'delivered':
                packet['delivery_ns'] = tick['mission_ns']

    def _apply(self, event):
        keys(event, ('sequence', 'operation', 'payload'), 'delivery event')
        if type(event['sequence']) is not int or event['sequence'] != self.count:
            raise ValueError('Delivery events must be contiguous')
        if event['operation'] == 'enqueue':
            self._enqueue(event['payload'])
        elif event['operation'] == 'advance':
            self._advance(event['payload'])
        else:
            raise ValueError('Unknown delivery operation')

    def _record(self, operation, payload):
        event = copy.deepcopy({'sequence': self.count, 'operation': operation, 'payload': payload})
        previous = copy.deepcopy(self.state)
        try:
            self._apply(event)
            self.journal.append(event)
        except BaseException:
            self.state = previous
            raise
        self.count += 1

    def enqueue(self, receipt, schedule):
        self._record('enqueue', {'receipt': receipt, 'schedule': schedule})

    def advance(self, callback):
        self._record('advance', {'callback': callback})

    def select(self, policy, *, require_alignment=True):
        """Expose only the freshest acquired delivered packet admitted by the timing policy."""
        if not isinstance(policy, CameraTimingPolicy) or policy.document['clock'] != self.clock or policy.document['camera_id'] != self.camera_id:
            raise ValueError('Delivery selection needs its own camera and clock policy')
        if self.state['tick'] is None:
            raise ValueError('Delivery selection requires a clock callback')
        candidates = [packet for packet in self.state['packets'].values() if packet['status'] == 'delivered']
        latest = max(candidates, key=lambda packet: packet['receipt']['acquisition_ns'], default=None)
        capture = None if latest is None else {**latest['receipt'], 'arrival_ns': latest['delivery_ns'], 'ready_ns': latest['delivery_ns']}
        selection = policy.select(capture, self.state['tick']['mission_ns'], clock=self.clock,
                                  camera_id=self.camera_id, require_alignment=require_alignment)
        return {**selection, 'image_id': capture['image_id'] if capture else None,
                'asset': copy.deepcopy(capture['asset']) if selection['valid'] else None,
                'arrival_ns': capture['arrival_ns'] if selection['valid'] else None,
                'source_kind': 'synthetic_proxy', 'execution_mode': self.mode}

    def report(self):
        """Retain modeled outcomes separately from original observed source timing."""
        return [{'image_id': image_id, 'acquisition_ns': packet['receipt']['acquisition_ns'],
                 'source_arrival_ns': packet['receipt']['arrival_ns'], 'source_ready_ns': packet['receipt']['ready_ns'],
                 'scheduled_arrival_ns': packet['schedule']['scheduled_arrival_ns'],
                 'delivery_ns': packet['delivery_ns'], 'status': packet['status'],
                 'callback': copy.deepcopy(packet['callback'])} for image_id, packet in self.state['packets'].items()]

    def restart_replay(self, *, operations=0):
        """Recheck identical retained operations from the beginning without rewriting prior events."""
        if self.mode != 'retained_callback_replay':
            raise ValueError('A live delivery queue cannot rewind its clock')
        events = list(self.journal.events())
        if integer(operations, 'replay prefix') > len(events):
            raise ValueError('Replay prefix exceeds the retained operations')
        self.state, self.count = {'tick': None, 'packets': {}}, 0
        for event in events[:operations]:
            self._apply(event)
            self.count += 1

    def close(self):
        self.journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
