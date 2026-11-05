"""Record measured or explicitly modelled telemetry phases without inventing delivery times."""
import copy
from pathlib import Path

from camera_events import check_clock, reference
from dataset import validator
from handoff import EventJournal, canonical, digest, install, integer, keys, load_json, verify_reference


def validate_acquisition(first, channels):
    """Require a declared, finite measurement or explicitly invalid acquisition."""
    channel = channels['channels'].get(first['channel'])
    if channel is None or first['phase'] != 'acquisition':
        raise ValueError('Telemetry acquisition requires a declared channel')
    values = first['values']
    if type(first['valid']) is not bool or first['valid'] and (not isinstance(values, list) or len(values) != channel['width']):
        raise ValueError('Valid telemetry acquisition requires the declared value width')
    if not first['valid'] and values is not None:
        raise ValueError('Invalid telemetry acquisition must carry null values')
    if values is not None and any(type(value) not in (int, float) for value in values):
        raise ValueError('Telemetry values must be numeric measurement fields')
    canonical(first)
    return integer(first['mission_ns'], 'acquisition_ns')


def sample_from_events(events, channels):
    """Validate one acquired sample and its explicit delivered or dropped outcome."""
    if not events or len(events) > 2:
        raise ValueError('Telemetry requires acquisition and at most one terminal event')
    first = events[0]
    acquisition = validate_acquisition(first, channels)
    if len(events) != 2:
        raise ValueError('Telemetry has no delivered or dropped outcome')
    terminal = events[1]
    if terminal['phase'] not in ('arrival', 'drop') or any(terminal[key] != first[key] for key in ('channel', 'sample_id')):
        raise ValueError('Telemetry terminal event changed sample identity or phase')
    if integer(terminal['mission_ns'], 'terminal_ns') < acquisition:
        raise ValueError('Telemetry outcome precedes acquisition')
    if terminal['values'] is not None or terminal['valid'] is not None:
        raise ValueError('Telemetry terminal event cannot replace the acquired measurement')
    delivered = terminal['phase'] == 'arrival'
    valid = delivered and first['valid']
    return {'channel': first['channel'], 'sample_id': first['sample_id'], 'acquisition_ns': acquisition,
            'arrival_ns': terminal['mission_ns'] if delivered else None, 'valid': valid,
            'values': copy.deepcopy(first['values']) if valid else None}


class TelemetryRecorder:
    """Bind acquisition, arrival and explicit loss callbacks to one immutable channel registry."""

    def __init__(self, directory, *, root, clock, identity, channels, target_enabled):
        check_clock(clock)
        validator('channel_registry').validate(channels)
        if type(target_enabled) is not bool:
            raise ValueError('Target telemetry availability must be explicit')
        self.root, self.directory = Path(root).resolve(), Path(directory).resolve()
        self.directory.relative_to(self.root)
        self.clock, self.channels = copy.deepcopy(clock), copy.deepcopy(channels)
        self.target_enabled = target_enabled
        for channel in channels['channels'].values():
            verify_reference(channel['source'], self.root)
        self.journal = EventJournal(self.directory, {'schema': 'g2_telemetry_recording_v1', 'clock': clock,
            'producer': identity, 'channels': channels, 'target_enabled': target_enabled, 'implementation_sha256': digest(__file__)})
        self.events, self.samples, self.latest_acquisition = [], {}, {}
        try:
            for event in self.journal.events():
                self._validate(event)
                self._remember(event)
        except Exception:
            self.close()
            raise

    def _validate(self, event):
        keys(event, ('sequence', 'phase', 'channel', 'sample_id', 'mission_ns', 'values', 'valid', 'evidence'), 'telemetry phase')
        canonical(event)
        epoch = integer(event['mission_ns'], 'mission_ns')
        if self.events and epoch < self.events[-1]['mission_ns']:
            raise ValueError('Telemetry callback time regressed')
        verify_reference(event['evidence'], self.root)
        channel = self.channels['channels'].get(event['channel'])
        if channel is None or channel['scope'] == 'target' and not self.target_enabled:
            raise ValueError('Telemetry channel is undeclared or disabled')
        if not isinstance(event['sample_id'], str) or not event['sample_id'].strip():
            raise ValueError('Telemetry sample identity is required')
        previous = self.samples.get((event['channel'], event['sample_id']), [])
        if event['phase'] == 'acquisition':
            if previous:
                raise ValueError('Telemetry acquisition identity was reused')
            previous_epoch = self.latest_acquisition.get(event['channel'])
            if previous_epoch is not None and epoch <= previous_epoch:
                raise ValueError('Channel acquisition epochs must strictly increase')
            validate_acquisition(event, self.channels)
        else:
            sample_from_events([*previous, event], self.channels)

    def _remember(self, event):
        self.events.append(event)
        self.samples.setdefault((event['channel'], event['sample_id']), []).append(event)
        if event['phase'] == 'acquisition':
            self.latest_acquisition[event['channel']] = event['mission_ns']

    def record(self, phase, channel, sample_id, mission_ns, evidence, *, values=None, valid=None, sequence=None):
        index = len(self.events) if sequence is None else integer(sequence, 'sequence')
        event = copy.deepcopy({'sequence': index, 'phase': phase, 'channel': channel, 'sample_id': sample_id,
                               'mission_ns': mission_ns, 'values': values, 'valid': valid, 'evidence': evidence})
        if index < len(self.events):
            if event != self.events[index]:
                raise ValueError('Telemetry replay changed its recorded content')
        else:
            if index != len(self.events):
                raise ValueError('Telemetry events cannot skip a sequence')
            self._validate(event)
        self.journal.append(event)
        if index == len(self.events):
            self._remember(event)
        return reference(self.directory / f'event_{index}.json', self.root)

    def completed(self, channel, sample_id):
        events = self.samples.get((channel, sample_id), [])
        sample = sample_from_events(events, self.channels)
        path = self.directory / f'sample_{events[0]["sequence"]}.json'
        install(path, {'schema': 'g2_telemetry_receipt_v1', 'clock': self.clock, 'sample': sample,
                       'recorded_ns': events[-1]['mission_ns'], 'identity': reference(self.directory / 'identity.json', self.root),
                       'events': [reference(self.directory / f'event_{event["sequence"]}.json', self.root) for event in events],
                       'source_kind': self.channels['channels'][channel]['source_kind'], 'sensor_calibrated': False})
        return reference(path, self.root)

    def close(self):
        self.journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def read_telemetry_receipt(ref, *, root, clock, channels, target_enabled):
    """Reconstruct the sample from source-bound events before admitting it to a mission."""
    check_clock(clock)
    validator('channel_registry').validate(channels)
    receipt = load_json(verify_reference(ref, root))
    keys(receipt, ('schema', 'clock', 'sample', 'recorded_ns', 'identity', 'events', 'source_kind', 'sensor_calibrated'), 'telemetry receipt')
    if receipt['schema'] != 'g2_telemetry_receipt_v1' or receipt['clock'] != clock or receipt['sensor_calibrated'] is not False:
        raise ValueError('Telemetry receipt changed its schema, clock or calibration claim')
    identity_path = verify_reference(receipt['identity'], root)
    identity = load_json(identity_path)
    if identity['schema'] != 'g2_telemetry_recording_v1' or identity['clock'] != clock or identity['channels'] != channels or identity['target_enabled'] != target_enabled:
        raise ValueError('Telemetry receipt and mission channel identity differ')
    events = [load_json(verify_reference(event, root)) for event in receipt['events']]
    for event in events:
        keys(event, ('sequence', 'phase', 'channel', 'sample_id', 'mission_ns', 'values', 'valid', 'evidence'), 'telemetry phase')
        verify_reference(event['evidence'], root)
    for ref, event in zip(receipt['events'], events, strict=True):
        index = integer(event['sequence'], 'sequence')
        if verify_reference(ref, root) != identity_path.parent / f'event_{index}.json':
            raise ValueError('Telemetry event belongs to a different journal')
    if len(events) == 2 and events[0]['sequence'] >= events[1]['sequence']:
        raise ValueError('Telemetry phase sequence is not ordered')
    sample = sample_from_events(events, channels)
    channel = channels['channels'][sample['channel']]
    verify_reference(channel['source'], root)
    if channel['scope'] == 'target' and not target_enabled:
        raise ValueError('Target telemetry is disabled')
    if receipt['sample'] != sample or receipt['recorded_ns'] != events[-1]['mission_ns'] or receipt['source_kind'] != channel['source_kind']:
        raise ValueError('Telemetry receipt disagrees with its acquisition or terminal event')
    return receipt
