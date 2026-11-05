"""Refuse unbound or privileged requests before cache lookup and model execution."""
import copy
from pathlib import Path

from handoff import EventJournal, digest, keys, load_json, verify_reference
from validate_live_delivery import check_request, epoch


class InferenceGuard:
    """Bind each inference batch to delivered RGB and a verified native epoch."""

    def __init__(self, directory, recorder, read_epoch):
        if not callable(read_epoch):
            raise ValueError('Live inference requires a native epoch reader')
        self.recorder, self.read_epoch = recorder, read_epoch
        self.journal = EventJournal(directory, {
            'schema': 'g2_live_inference_guard_v1', 'clock': recorder.clock,
            'camera_identity_sha256': digest(recorder.directory / 'identity.json'),
            'implementation_sha256': digest(__file__),
            'validator_sha256': digest(Path(__file__).with_name('validate_live_delivery.py'))})
        self.sequence = sum(1 for _ in self.journal.events())

    def check(self, requests):
        row = {'sequence': self.sequence, 'requests': copy.deepcopy(requests), 'epoch': None}
        try:
            row['epoch'] = self.read_epoch()
            selected = epoch(row['epoch'], self.recorder.root, self.recorder.clock)
            if not isinstance(requests, list) or not requests:
                raise ValueError('Live inference requires a nonempty request list')
            identities, hashes = set(), []
            for request in requests:
                keys(request, ('observation_id', 'acquisition_ns', 'arrival_ns', 'image'), 'Model request')
                image_id = request['observation_id']
                if not isinstance(image_id, str) or not image_id or image_id in identities:
                    raise ValueError('Live inference requires distinct image identities')
                identities.add(image_id)
                capture = self.recorder.delivered(image_id)
                if not capture['valid']:
                    raise ValueError('Invalid capture cannot enter live inference')
                hashes.append(check_request(request, receipt=capture, arrival_ns=capture['arrival_ns'],
                                            decision_ns=selected['mission_ns'], root=self.recorder.root))
                for event in self.recorder.captures[image_id][:2]:
                    callback = load_json(verify_reference(event['evidence'], self.recorder.root))
                    reading = epoch(callback['epoch'], self.recorder.root, self.recorder.clock)
                    if callback['phase'] != event['phase'] or reading['mission_ns'] != event['mission_ns']:
                        raise ValueError('Camera callback differs from its recorded phase')
                    if any(reading[key] > selected[key] for key in ('sequence', 'mission_ns', 'wall_monotonic_ns')):
                        raise ValueError('Camera callback follows the inference epoch')
            row.update(status='accepted', request_sha256=hashes)
        except Exception as error:
            row.update(status='refused', error=str(error), error_type=type(error).__name__)
            self.journal.append(row)
            self.sequence += 1
            print(f'Inference guard refused sequence={row["sequence"]} reason={error}', flush=True)
            raise
        self.journal.append(row)
        self.sequence += 1
        print(f'Inference guard accepted sequence={row["sequence"]} requests={len(requests)} epoch={selected["sequence"]}', flush=True)

    def close(self):
        self.journal.close()


def adapt_guard(name, source):
    """Install the guard only in a fresh explicitly selected pilot export."""
    from prepare_live_delivery import replace
    if name == 'live_action.py':
        source = replace(source, 'from action_interface import receive_and_act, validate_belief',
                         'from live_inference_guard import InferenceGuard\nfrom action_interface import receive_and_act, validate_belief')
        source = replace(source, 'def __init__(self, directory, *, recorder, model, identity):',
                         'def __init__(self, directory, *, recorder, model, identity, read_epoch):')
        source = replace(source, '        self.pending = {',
                         "        try:\n            self.guard = InferenceGuard(self.directory / 'guard', recorder, read_epoch)\n        except Exception:\n            self.journal.close()\n            raise\n        self.pending = {")
        source = replace(source, '        missing, results = [], {}',
                         '        return self.infer_requests(requests)\n\n    def infer_requests(self, requests):\n        self.guard.check(requests)\n        image_ids = [request[\'observation_id\'] for request in requests]\n        missing, results = [], {}')
        source = replace(source, '    def close(self):\n        self.journal.close()',
                         '    def close(self):\n        self.guard.close()\n        self.journal.close()')
    elif name == 'run_group3_pilot.py':
        source = replace(source, "session = LiveActionSession(root / 'inference', recorder=camera, model=model, identity=producer)",
                         "session = LiveActionSession(root / 'inference', recorder=camera, model=model, identity=producer, read_epoch=clock)")
    return source
