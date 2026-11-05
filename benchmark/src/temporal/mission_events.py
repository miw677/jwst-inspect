"""Journal causal native events and preserve commands separately from measured observations."""
import copy
from decimal import Decimal
import math
import os
from pathlib import Path
import tempfile

from camera_events import check_clock, read_camera_receipt, reference
from dataset import validator
from handoff import EventJournal, canonical, install, integer, keys, load_json, verify_reference


def mission_ns(et, origin):
    if not math.isfinite(et) or not math.isfinite(origin) or et < origin:
        raise ValueError('Native TDB epoch is invalid or precedes the episode origin')
    return int((Decimal.from_float(float(et)) - Decimal.from_float(float(origin))) * Decimal(10 ** 9))


def validate_action(payload):
    keys(payload, ('action_id', 'status', 'request', 'native_command'), 'native action event')
    if not isinstance(payload['action_id'], str) or not payload['action_id'].strip():
        raise ValueError('Native action identity is required')
    if payload['status'] not in ('intent', 'accepted', 'refused', 'unknown'):
        raise ValueError('Unknown native action outcome')
    if not isinstance(payload['request'], dict) or not isinstance(payload['native_command'], dict):
        raise ValueError('Native actions require the original request and mapped command')


class MissionRecorder:
    """Receive native callbacks with ordered evidence and exact restart identity."""

    def __init__(self, directory, *, root, clock, identity, channels, target_enabled):
        check_clock(clock)
        validator('channel_registry').validate(channels)
        if type(target_enabled) is not bool:
            raise ValueError('Target telemetry availability must be explicit')
        self.root, self.directory = Path(root).resolve(), Path(directory).resolve()
        self.directory.relative_to(self.root)
        self.clock, self.channels = copy.deepcopy(clock), copy.deepcopy(channels)
        self.target_enabled = target_enabled
        self.finished = (self.directory / 'receipt.json').exists()
        for channel in channels['channels'].values():
            verify_reference(channel['source'], self.root)
        self.journal = EventJournal(self.directory, {'schema': 'g2_mission_recording_v1', 'clock': clock,
                                                    'producer': identity, 'channels': channels,
                                                    'target_enabled': target_enabled})
        self.events, self.decisions, self.samples, self.actions, self.captures = [], set(), set(), {}, set()
        try:
            for event in self.journal.events():
                self._validate(event)
                self._remember(event)
        except Exception:
            self.close()
            raise

    def _validate(self, event):
        keys(event, ('sequence', 'kind', 'recorded_ns', 'payload', 'evidence'), 'mission event')
        canonical(event)
        recorded = integer(event['recorded_ns'], 'recorded_ns')
        if self.events and recorded < self.events[-1]['recorded_ns']:
            raise ValueError('Mission event time regressed')
        verify_reference(event['evidence'], self.root)
        kind, payload = event['kind'], event['payload']
        if kind == 'camera':
            receipt = read_camera_receipt(event['evidence'], root=self.root, clock=self.clock)
            if payload != {key: receipt[key] for key in ('image_id', 'asset', 'valid', 'acquisition_ns', 'arrival_ns', 'ready_ns')}:
                raise ValueError('Camera event changed the completed native receipt')
            if recorded != receipt['ready_ns'] or payload['image_id'] in self.captures:
                raise ValueError('Camera completion is duplicated or recorded at the wrong epoch')
        elif kind == 'telemetry':
            schema = validator().schema['properties']['telemetry']['properties']['samples']['items']
            type(validator())(schema).validate(payload)
            channel = self.channels['channels'].get(payload['channel'])
            if channel is None or channel['scope'] == 'target' and not self.target_enabled:
                raise ValueError('Telemetry channel is undeclared or disabled')
            if (payload['channel'], payload['sample_id']) in self.samples:
                raise ValueError('Telemetry sample identity is duplicated')
            arrival, acquisition = payload['arrival_ns'], payload['acquisition_ns']
            if acquisition > recorded or arrival is not None and not acquisition <= arrival <= recorded:
                raise ValueError('Telemetry callback has noncausal native timing')
            if payload['valid']:
                if arrival is None or payload['values'] is None or len(payload['values']) != channel['width']:
                    raise ValueError('Valid telemetry needs delivery and the declared width')
            elif payload['values'] is not None:
                raise ValueError('Unavailable telemetry must carry null values')
        elif kind == 'decision':
            keys(payload, ('decision_ns',), 'decision event')
            if payload['decision_ns'] != recorded or recorded in self.decisions:
                raise ValueError('Decision epoch is duplicated or differs from recording time')
        elif kind == 'action':
            validate_action(payload)
            prior = self.actions.get(payload['action_id'])
            if payload['status'] == 'intent':
                if prior is not None:
                    raise ValueError('Native action identity was already used')
            elif prior is None or prior['status'] != 'intent':
                raise ValueError('Native action outcome needs one unresolved intent')
            elif any(payload[key] != prior[key] for key in ('request', 'native_command')):
                raise ValueError('Native outcome changed its original request or command')
        elif kind != 'truth':
            raise ValueError(f'Unsupported mission callback kind: {kind}')

    def _remember(self, event):
        payload, kind = event['payload'], event['kind']
        if kind == 'decision':
            self.decisions.add(event['recorded_ns'])
        elif kind == 'telemetry':
            self.samples.add((payload['channel'], payload['sample_id']))
        elif kind == 'camera':
            self.captures.add(payload['image_id'])
        elif kind == 'action':
            self.actions[payload['action_id']] = payload
        self.events.append(event)

    def record(self, kind, recorded_ns, payload, evidence, *, sequence=None):
        index = len(self.events) if sequence is None else integer(sequence, 'sequence')
        event = copy.deepcopy({'sequence': index, 'kind': kind, 'recorded_ns': recorded_ns,
                               'payload': payload, 'evidence': evidence})
        if index < len(self.events):
            if event != self.events[index]:
                raise ValueError('Native event replay changed its recorded content')
            self.journal.append(event)
        else:
            if self.finished:
                raise ValueError('Completed mission journal is immutable')
            if index != len(self.events):
                raise ValueError('Mission events cannot skip a sequence')
            self._validate(event)
            self.journal.append(event)
            self._remember(event)
        return reference(self.directory / f'event_{index}.json', self.root)

    def camera(self, recorder, image_id):
        if recorder.clock != self.clock or recorder.root != self.root:
            raise ValueError('Camera and mission recorders use different clocks or input roots')
        event = recorder.camera_event(image_id, len(self.events))
        return self.record(event['kind'], event['recorded_ns'], event['payload'], event['evidence'])

    def telemetry(self, recorder, channel, sample_id):
        """Admit a source-bound measurement only after its explicit delivery or loss callback."""
        from telemetry_events import read_telemetry_receipt
        if recorder.root != self.root:
            raise ValueError('Telemetry and mission recorders use different input roots')
        evidence = recorder.completed(channel, sample_id)
        receipt = read_telemetry_receipt(evidence, root=self.root, clock=self.clock,
                                         channels=self.channels, target_enabled=self.target_enabled)
        return self.record('telemetry', receipt['recorded_ns'], receipt['sample'], evidence)

    def finish(self):
        pending = [key for key, value in self.actions.items() if value['status'] in ('intent', 'unknown')]
        if pending:
            raise ValueError(f'Native actions have unresolved outcomes: {pending}')
        stream_path = self.directory / 'events.jsonl'
        payload = b''.join(canonical(event) + b'\n' for event in self.events)
        if stream_path.exists():
            if stream_path.read_bytes() != payload:
                raise ValueError('Retained compiler stream differs from the mission journal')
        else:
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(temporary, stream_path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        path = self.directory / 'receipt.json'
        version = load_json(path)['schema'] if path.exists() else 'g2_mission_receipt_v2'
        if version not in ('g2_mission_receipt_v1', 'g2_mission_receipt_v2'):
            raise ValueError('Unknown completed mission receipt')
        receipt = {'schema': version, 'clock': self.clock, 'compiler_events': reference(stream_path, self.root),
                   'events': [reference(self.directory / f'event_{index}.json', self.root) for index in range(len(self.events))],
                   'counts': {kind: sum(event['kind'] == kind for event in self.events) for kind in sorted({event['kind'] for event in self.events})},
                   'pilot_accepted': False, 'operational_ready': False}
        if version == 'g2_mission_receipt_v2':
            receipt['identity'] = reference(self.directory / 'identity.json', self.root)
        install(path, receipt)
        self.finished = True
        return reference(path, self.root)

    def close(self):
        self.journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
