"""Connect native image preparation, modeled delivery and actual inference callbacks."""
import copy
import os
from pathlib import Path

from camera_events import reference, read_camera_receipt
from camera_timing import CameraTimingPolicy
from handoff import EventJournal, digest, install, keys, load_json, verify_reference
from sensor_configuration import read_settings
from sensor_delivery import CameraDeliveryQueue
from sensor_effects import schedule_delivery


class LiveDeliveryCallbacks:
    """Gate the existing model and controller with the live camera delivery queue."""

    def __init__(self, hook, session, controller, *, specification=None):
        if hook.recorder is session.recorder or hook.recorder.clock != controller.clock or session.recorder.clock != controller.clock:
            raise ValueError('Live delivery needs separate source/model journals under one native clock')
        if hook.recorder.root != session.recorder.root or controller.root != session.recorder.root:
            raise ValueError('Live delivery participants must share the episode evidence root')
        self.hook, self.session, self.controller = hook, session, controller
        self.root = session.recorder.root
        self.directory = self.root/'delivery'
        self.directory.mkdir()
        specification = Path(specification or os.environ['G2_LIVE_DELIVERY_SPEC']).resolve()
        self.spec = load_json(specification)
        keys(self.spec, ('schema', 'settings', 'max_age_ns', 'alignment_budget_ns', 'require_alignment', 'qualification'), 'live delivery specification')
        if self.spec['schema'] != 'g2_live_delivery_spec_v1' or self.spec['qualification'] != 'development_native_probe' or type(self.spec['require_alignment']) is not bool:
            raise ValueError('Live delivery requires an explicit development-probe timing specification')
        self.settings = Path(self.spec['settings']['path'])
        if digest(self.settings) != self.spec['settings']['sha256']:
            raise ValueError('Live timing settings changed')
        read_settings(self.settings)
        self.identity = {'schema': 'g2_live_delivery_v1', 'specification': str(specification),
            'specification_sha256': digest(specification), 'settings_sha256': digest(self.settings),
            'clock': controller.clock, 'source_kind': 'synthetic_proxy', 'sensor_calibrated': False,
            'implementation_sha256': digest(__file__), 'readiness': 'source preparation and completed inference recorded separately'}
        self.decisions = EventJournal(self.directory/'decisions', self.identity)
        self.queue, self.policy, self.capture = None, None, None
        self.previous_acquisition, self.count = None, 0
        self.bound, self.sources = {}, {}

    def _epoch(self):
        epoch = copy.deepcopy(self.hook.read_epoch())
        keys(epoch, ('clock', 'mission_ns', 'evidence'), 'live epoch')
        if epoch['clock'] != self.controller.clock:
            raise ValueError('Live delivery clock reset changed')
        verify_reference(epoch['evidence'], self.root)
        return epoch

    def _callback(self, phase, image_id, epoch, *, capture, extra=None):
        path = self.directory/f'{image_id}_{phase}.json'
        install(path, {'schema': 'g2_live_delivery_callback_v1', 'phase': phase, 'image_id': image_id,
            'epoch': epoch, 'capture': capture, 'source_kind': 'synthetic_proxy', 'sensor_calibrated': False,
            **(extra or {})})
        return reference(path, self.root)

    def _prepare(self, captured):
        import torch
        image_id = captured['image_id']
        source = self.hook.recorder
        epoch = self._epoch()
        path = source.directory/f'group3_{image_id}_ready.json'
        install(path, {'schema': 'g2_group3_callback_v1', 'phase': 'ready', 'image_id': image_id,
            'epoch': epoch, 'capture': captured['capture'], 'readiness_kind': 'source_image_prepared',
            'inference_completed': False})
        source.record('ready', image_id, epoch['mission_ns'], reference(path, self.root))
        receipt_ref = source.completed(image_id)
        receipt = read_camera_receipt(receipt_ref, root=self.root, clock=source.clock)
        self.hook.pending = None
        self.sources[image_id] = captured['capture']
        if self.queue is None:
            camera_id = captured['frame']['source_camera_prim']
            self.policy = CameraTimingPolicy({'schema': 'g2_camera_timing_policy_v1', 'camera_id': camera_id,
                'clock': source.clock, 'max_age_ns': self.spec['max_age_ns'],
                'alignment_budget_ns': self.spec['alignment_budget_ns'], 'qualification': 'declared_benchmark_policy'})
            install(self.directory/'policy.json', self.policy.document)
            self.queue = CameraDeliveryQueue(self.directory/'queue', source_root=self.root, schedule_root=self.root,
                clock=source.clock, camera_id=camera_id, mode='native_callback', identity=self.identity)
        if captured['frame']['source_camera_prim'] != self.policy.document['camera_id']:
            raise ValueError('Live camera binding changed within an episode')
        timestamps = torch.tensor([receipt['acquisition_ns']], device='cuda', dtype=torch.int64)
        scheduled = schedule_delivery(timestamps, settings_path=self.settings, channel_id=self.policy.document['camera_id'],
            reset_id=source.clock['reset_id'], previous_acquisition_ns=self.previous_acquisition)
        self.previous_acquisition = receipt['acquisition_ns']
        model_path = self.directory/f'{image_id}_model.json'
        install(model_path, scheduled['provenance'])
        schedule_path = self.directory/f'{image_id}_schedule.json'
        install(schedule_path, {'schema': 'g2_camera_delivery_schedule_v1', 'image_id': image_id,
            'acquisition_ns': receipt['acquisition_ns'], 'model': reference(model_path, self.root),
            **{key: value.item() for key, value in scheduled.items() if key != 'provenance'}})
        original_event = load_json(verify_reference(receipt['events'][0], self.root))
        self.session.recorder.record('acquisition', image_id, receipt['acquisition_ns'], original_event['evidence'],
                                     asset=receipt['asset'], valid=receipt['valid'])
        self.queue.advance(epoch['evidence'])
        self.queue.enqueue(receipt_ref, reference(schedule_path, self.root))

    def _decide(self, *, episode, step):
        epoch = self._epoch()
        if self.queue is None:
            raise ValueError('Live delivery must begin with a real camera acquisition')
        self.queue.advance(epoch['evidence'])
        selection = self.queue.select(self.policy, require_alignment=self.spec['require_alignment'])
        bound, inference = None, False
        if selection['valid']:
            image_id = selection['image_id']
            if image_id not in self.bound:
                packet = self.queue.state['packets'][image_id]
                release = load_json(verify_reference(packet['callback'], self.root))
                released = {'clock': self.controller.clock, 'mission_ns': release['mission_ns'], 'evidence': packet['callback']}
                event = self._callback('arrival', image_id, released, capture=self.sources[image_id],
                    extra={'schedule': reference(self.directory/f'{image_id}_schedule.json', self.root),
                           'queue_identity': reference(self.directory/'queue/identity.json', self.root)})
                self.session.recorder.record('arrival', image_id, selection['arrival_ns'], event)
                self.session.infer([image_id])
                completed = self._epoch()
                event = self._callback('ready', image_id, completed, capture=self.sources[image_id],
                                       extra={'readiness_kind': 'model_completed'})
                self.session.recorder.record('ready', image_id, completed['mission_ns'], event)
                self.bound[image_id] = self.session.complete(image_id)
                inference = True
            bound = self.bound[image_id]
        decision = self._epoch()
        if bound is not None:
            receipt = read_camera_receipt(bound['camera_receipt'], root=self.root, clock=self.controller.clock)
            if not self.policy.select(receipt, decision['mission_ns'], clock=self.controller.clock,
                camera_id=self.policy.document['camera_id'], require_alignment=self.spec['require_alignment'])['valid']:
                bound = None
        self.controller.receive(bound, episode=episode, step=step)
        self.decisions.append({'sequence': self.count, 'step': step, 'episode': episode,
            'selection_epoch': epoch, 'decision_epoch': decision, 'selection': selection,
            'model_called': inference, 'received_image_id': bound['belief']['observation_id'] if bound else None,
            'belief_receipt': bound['camera_receipt'] if bound else None})
        self.count += 1
        print(f'Live delivery step={step} status={selection["status"]} model_called={inference} received={bound is not None}', flush=True)

    def before_step(self, *, episode, seed, step, dt_s, true_state, phase):
        self.capture = self.hook.capture(episode=episode, seed=seed, step=step, dt_s=dt_s, true_state=true_state, phase=phase)
        self._prepare(self.capture)
        self._decide(episode=episode, step=step)

    def missing_step(self, *, episode, step):
        self.capture = None
        self._decide(episode=episode, step=step)

    def after_step(self, step, action, telemetry):
        if self.capture is not None:
            self.hook.capture_owner.record_transition(self.capture['frame'], action=action.detach().cpu().tolist(), telemetry=telemetry)
        result = self.controller.record_transition(step=step, action=action, telemetry=telemetry)
        self.capture = None
        return result

    def close(self):
        if self.queue is not None:
            install(self.directory/'outcomes.json', {'schema': 'g2_live_delivery_outcomes_v1', 'packets': self.queue.report(),
                'decisions': self.count, 'inferences': len(self.bound), 'native_callback_execution': True,
                'sensor_calibrated': False, 'operational_ready': False})
            self.queue.close()
        self.decisions.close()
