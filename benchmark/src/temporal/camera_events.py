"""Persist native camera callbacks without deriving mission time from wall time."""
import copy
from pathlib import Path

from handoff import EventJournal, digest, install, integer, keys, load_json, verify_reference
from camera_timing import CameraTimingPolicy

PHASES = ('acquisition', 'arrival', 'ready')


def check_clock(clock):
    keys(clock, ('domain', 'epoch', 'reset_id'), 'camera clock')
    if clock['domain'] != 'simulation' or any(not isinstance(clock[key], str) or not clock[key].strip()
                                             for key in ('epoch', 'reset_id')):
        raise ValueError('Camera callbacks need an explicit simulation epoch and reset identity')


def reference(path, root):
    path = Path(path).resolve()
    return {'path': path.relative_to(Path(root).resolve()).as_posix(), 'sha256': digest(path)}


def check_event(event, clock, root):
    keys(event, ('sequence', 'clock', 'phase', 'image_id', 'mission_ns', 'evidence', 'asset', 'valid'), 'camera callback')
    integer(event['sequence'], 'sequence')
    integer(event['mission_ns'], 'mission_ns')
    if event['clock'] != clock or event['phase'] not in PHASES:
        raise ValueError('Camera event clock or phase differs from the recording')
    if not isinstance(event['image_id'], str) or not event['image_id'].strip():
        raise ValueError('Camera event needs an image identity')
    verify_reference(event['evidence'], root)
    if event['phase'] == 'acquisition':
        if type(event['valid']) is not bool:
            raise ValueError('Acquisition validity must be explicit')
        if event['valid']:
            verify_reference(event['asset'], root)
        elif event['asset'] is not None:
            raise ValueError('Invalid acquisition cannot carry an image asset')
    elif event['asset'] is not None or event['valid'] is not None:
        raise ValueError('Delivery and readiness cannot change the acquired image')


def read_camera_receipt(receipt_reference, *, root, clock):
    """Verify all native event evidence before admitting completed camera timing."""
    check_clock(clock)
    receipt = load_json(verify_reference(receipt_reference, root))
    keys(receipt, ('version', 'clock', 'image_id', 'asset', 'valid', 'acquisition_ns', 'arrival_ns', 'ready_ns', 'events'), 'camera receipt')
    if receipt['version'] != 'g2_camera_receipt_v1' or receipt['clock'] != clock:
        raise ValueError('Camera receipt belongs to a different clock or version')
    if not isinstance(receipt['events'], list) or len(receipt['events']) != len(PHASES):
        raise ValueError('Camera receipt requires acquisition, arrival and readiness evidence')
    events = [load_json(verify_reference(ref, root)) for ref in receipt['events']]
    for phase, event in zip(PHASES, events, strict=True):
        check_event(event, clock, root)
        if event['phase'] != phase or event['image_id'] != receipt['image_id'] or event['mission_ns'] != receipt[f'{phase}_ns']:
            raise ValueError('Camera receipt disagrees with its native events')
    if receipt['asset'] != events[0]['asset'] or receipt['valid'] != events[0]['valid']:
        raise ValueError('Camera receipt changes acquisition identity or validity')
    if any(left['mission_ns'] > right['mission_ns'] or left['sequence'] >= right['sequence']
           for left, right in zip(events, events[1:])):
        raise ValueError('Camera events violate acquisition, arrival and readiness order')
    return receipt


def select_recorded_camera(receipt_reference, *, root, policy, camera_id, decision_ns, require_alignment=True):
    """Expose a recorded RGB asset only when its evidenced timing policy admits it."""
    if not isinstance(policy, CameraTimingPolicy):
        raise ValueError('Recorded camera selection requires a verified timing policy')
    document = policy.document
    receipt = read_camera_receipt(receipt_reference, root=root, clock=document['clock'])
    event = load_json(verify_reference(receipt['events'][0], root))
    callback = load_json(verify_reference(event['evidence'], root))
    if callback.get('schema') != 'g2_group3_callback_v1':
        raise ValueError('Camera timing selection needs a recorded native camera binding')
    retained = load_json(verify_reference(callback['capture'], root))
    frame = load_json(verify_reference(retained['restricted_frame'], root))
    if frame.get('schema_version') != 'group3-live-capture-v1' or frame['source_camera_prim'] != camera_id or receipt['asset'] not in retained['images'].values():
        raise ValueError('Timing policy differs from the recorded native camera or image')
    selection = policy.select(receipt, decision_ns, clock=receipt['clock'], camera_id=camera_id, require_alignment=require_alignment)
    return {**selection, 'image_id': receipt['image_id'], 'asset': receipt['asset'] if selection['valid'] else None}


class CameraRecorder:
    """Receive actual acquisition, arrival and readiness callbacks under one writer lease."""

    def __init__(self, directory, *, root, clock, identity):
        check_clock(clock)
        self.root = Path(root).resolve()
        self.directory = Path(directory).resolve()
        self.directory.relative_to(self.root)
        self.clock = copy.deepcopy(clock)
        self.journal = EventJournal(self.directory, {'version': 'g2_camera_journal_v1', 'clock': clock,
                                                    'producer': identity, 'implementation_sha256': digest(__file__)})
        self.events, self.captures = [], {}
        try:
            for event in self.journal.events():
                self._validate_next(event)
                self._remember(event)
        except Exception:
            self.close()
            raise

    def _validate_next(self, event):
        check_event(event, self.clock, self.root)
        prior = self.captures.get(event['image_id'], [])
        if len(prior) >= len(PHASES) or event['phase'] != PHASES[len(prior)]:
            raise ValueError('Camera callback is missing a prior phase or repeats a completed capture')
        if self.events and event['mission_ns'] < self.events[-1]['mission_ns']:
            raise ValueError('Native camera callback clock regressed')

    def _remember(self, event):
        self.events.append(event)
        self.captures.setdefault(event['image_id'], []).append(event)

    def record(self, phase, image_id, mission_ns, evidence, *, asset=None, valid=None):
        """Append a native event, or verify an identical callback replay after restart."""
        event = copy.deepcopy({'sequence': len(self.events), 'clock': self.clock, 'phase': phase,
                               'image_id': image_id, 'mission_ns': mission_ns, 'evidence': evidence,
                               'asset': asset, 'valid': valid})
        check_event(event, self.clock, self.root)
        for prior in self.captures.get(image_id, []):
            if prior['phase'] == phase:
                event['sequence'] = prior['sequence']
                if prior != event:
                    raise ValueError('Repeated camera callback changed its native event')
                self.journal.append(event)
                return reference(self.directory / f'event_{event["sequence"]}.json', self.root)
        self._validate_next(event)
        self.journal.append(event)
        self._remember(event)
        return reference(self.directory / f'event_{event["sequence"]}.json', self.root)

    def completed(self, image_id):
        """Expose only captures with all native phases, preserving every original epoch."""
        events = self.captures.get(image_id, [])
        if len(events) != len(PHASES):
            raise ValueError('Camera capture lacks native arrival or readiness evidence')
        first = events[0]
        receipt = {'version': 'g2_camera_receipt_v1', 'clock': self.clock, 'image_id': image_id,
                   'asset': first['asset'], 'valid': first['valid'],
                   **{f'{event["phase"]}_ns': event['mission_ns'] for event in events},
                   'events': [reference(self.directory / f'event_{event["sequence"]}.json', self.root) for event in events]}
        path = self.directory / f'capture_{first["sequence"]}.json'
        install(path, receipt)
        ref = reference(path, self.root)
        read_camera_receipt(ref, root=self.root, clock=self.clock)
        return ref

    def delivered(self, image_id):
        """Return acquired image identity only after its native delivery callback."""
        events = self.captures.get(image_id, [])
        if len(events) < len(PHASES) - 1:
            raise ValueError('Camera capture lacks native arrival evidence')
        return copy.deepcopy({'image_id': image_id, 'asset': events[0]['asset'], 'valid': events[0]['valid'],
                              'acquisition_ns': events[0]['mission_ns'], 'arrival_ns': events[1]['mission_ns']})

    def at_decision(self, image_id, decision_ns, *, policy, camera_id, require_alignment=True):
        """Apply the same causal camera policy used by retained-data validation."""
        if policy.document['clock'] != self.clock:
            raise ValueError('Camera policy differs from recorder clock')
        return select_recorded_camera(self.completed(image_id), root=self.root, policy=policy,
                                      camera_id=camera_id, decision_ns=decision_ns, require_alignment=require_alignment)

    def camera_event(self, image_id, sequence):
        ref = self.completed(image_id)
        receipt = read_camera_receipt(ref, root=self.root, clock=self.clock)
        return {'sequence': integer(sequence, 'sequence'), 'recorded_ns': receipt['ready_ns'], 'kind': 'camera',
                'payload': {key: receipt[key] for key in ('image_id', 'asset', 'valid', 'acquisition_ns', 'arrival_ns', 'ready_ns')},
                'evidence': ref}

    def close(self):
        self.journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
