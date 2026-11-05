"""Admit and execute a source-bound timing profile before native inference."""
import os
from pathlib import Path

from camera_events import reference
from handoff import EventJournal, canonical, digest, install, load_json, verify_reference
from live_sensor_delivery import LiveDeliveryCallbacks
from native_sensor_proxy import NativeSensorProxy, SensorProxyCallbacks
from sensor_configuration import read_settings
from sensor_operating_profile import absolute_reference, binding, read_operating_profile


def specification(profile_path, profile, role):
    """Verify the generated role policy without accepting an arbitrary runtime override."""
    path = Path(profile_path).parent/f'{role}_live_spec.json'
    spec = load_json(path)
    budget = profile['roles'][role]['budget']['alignment_budget_ns']
    if spec['require_alignment'] is not True or spec['alignment_budget_ns']['value'] != budget or spec['max_age_ns'] != profile['max_age_ns']:
        raise ValueError('Native operating policy changed alignment or freshness limits')
    ref = spec['alignment_budget_ns']
    if ref['evidence'] != absolute_reference(profile_path) or ref['pointer'] != f'/roles/{role}/budget/alignment_budget_ns':
        raise ValueError('Native operating policy is not bound to its exact role budget')
    if digest(spec['settings']['path']) != spec['settings']['sha256'] or read_settings(spec['settings']['path']) != profile['camera_delivery']:
        raise ValueError('Native operating policy changed its sourced delivery settings')
    return path


def admit(args, admission):
    """Freeze the profile and all execution inputs before starting the native application."""
    path = Path(os.environ['G2_OPERATING_PROFILE']).resolve()
    profile = read_operating_profile(path)
    if set(profile['roles']) != set(admission['protocol']['arms']) or admission['settings']['max_age_ns'] != profile['max_age_ns']['value']:
        raise ValueError('Operating profile does not match the admitted native protocol')
    if absolute_reference(os.environ['G2_SENSOR_PROXY_PROFILE']) != profile['proxy_profile']:
        raise ValueError('Native proxy differs from its operating profile')
    receipt = {'schema': 'g2_native_operating_admission_v1', 'profile': absolute_reference(path),
               'specifications': {role: absolute_reference(specification(path, profile, role)) for role in profile['roles']},
               'native_admission': absolute_reference(args.output/'admission.json'), 'probe_steps': args.probe_steps,
               'implementation_sha256': digest(__file__), 'require_alignment': True,
               'qualification': 'Conditional benchmark timing policy; no calibrated detector or full-flight safety claim'}
    install(args.output/'operating-admission.json', receipt)
    print(f'Operating native admission profile={path} roles={list(profile["roles"])} strict_alignment={True} probe_steps={args.probe_steps}', flush=True)
    return receipt


class OperatingCallbacks(SensorProxyCallbacks):
    """Check profile identity and live camera binding before every permitted inference."""

    def __init__(self, hook, session, controller):
        self.profile_path = Path(os.environ['G2_OPERATING_PROFILE']).resolve()
        self.profile = read_operating_profile(self.profile_path)
        self.role = controller.root.name
        spec = specification(self.profile_path, self.profile, self.role)
        admission_path = controller.root.parent/'operating-admission.json'
        admission = load_json(admission_path)
        if admission['profile'] != absolute_reference(self.profile_path) or admission['specifications'][self.role] != absolute_reference(spec):
            raise ValueError('Operating profile changed after pre-start admission')
        limits = self.profile['roles'][self.role]['budget']['mission_limits']
        if any(getattr(controller.environment.mission_cfg, key) != value for key, value in limits.items()):
            raise ValueError('Native mission changed the admitted motion envelope')
        LiveDeliveryCallbacks.__init__(self, hook, session, controller, specification=spec)
        self.proxy = NativeSensorProxy(self.root, controller.clock, Path(os.environ['G2_SENSOR_PROXY_PROFILE']).resolve())
        ceiling = self.profile['roles'][self.role]['budget']['alignment_budget_ns']
        if any(channel['alignment_budget_ns'] > ceiling or channel['max_age_ns'] > self.profile['max_age_ns']['value']
               for channel in self.proxy.channels['channels'].values()):
            raise ValueError('Auxiliary proxy selection is looser than the strict operating budget')
        self.operating = EventJournal(self.root/'operating', {'schema': 'g2_native_operating_callbacks_v1',
            'admission': absolute_reference(admission_path), 'profile': absolute_reference(self.profile_path),
            'specification': absolute_reference(spec), 'clock': controller.clock, 'role': self.role,
            'implementation_sha256': digest(__file__), 'require_alignment': True})
        self.captures, self.decisions_checked = 0, 0

    def _prepare(self, captured):
        if canonical(binding(captured['frame'])) != canonical(self.profile['roles'][self.role]['binding']):
            raise ValueError('Live native camera differs from its operating binding')
        self.operating.append({'sequence': self.captures+self.decisions_checked, 'kind': 'capture_admission',
                               'capture': captured['capture'], 'image_id': captured['image_id'], 'epoch': self._epoch()})
        self.captures += 1
        super()._prepare(captured)

    def _decide(self, *, episode, step):
        before = self._epoch()
        super()._decide(episode=episode, step=step)
        self.operating.append({'sequence': self.captures+self.decisions_checked, 'kind': 'strict_decision',
                               'step': step, 'before': before, 'after': self._epoch(),
                               'camera_decision': reference(self.directory/'decisions'/f'event_{self.count-1}.json', self.root),
                               'proxy_decision': reference(self.proxy.directory/'decisions'/f'event_{step}.json', self.root)})
        self.decisions_checked += 1
        print(f'Operating native decision role={self.role} step={step} strict_alignment={self.spec["require_alignment"]}', flush=True)

    def close(self):
        try:
            super().close()
            install(self.root/'operating/result.json', {'schema': 'g2_native_operating_result_v1',
                'captures': self.captures, 'decisions': self.decisions_checked, 'native_policy_executed': True,
                'sensor_calibrated': False, 'full_flight_qualified': False})
        finally:
            self.operating.close()


def audit_native(root, profile_path):
    """Require pre-start admission and complete native callback evidence for execution credit."""
    from group3_frame_timing import audit_clock, journal
    from validate_live_delivery import epoch
    root, profile_path = Path(root), Path(profile_path)
    profile = read_operating_profile(profile_path)
    path = root/'operating-admission.json'
    admission = load_json(path)
    if admission['profile'] != absolute_reference(profile_path) or admission['implementation_sha256'] != digest(__file__) or not admission['require_alignment']:
        raise ValueError('Native operating admission changed')
    if admission['native_admission'] != absolute_reference(root/'admission.json'):
        raise ValueError('Native operating receipt belongs to another launch')
    started = load_json(root/'started.json')
    if started['operating_admission'] != absolute_reference(path) or started['probe_steps'] != admission['probe_steps']:
        raise ValueError('Native startup did not bind this operating admission')
    counts = {}
    for role in profile['roles']:
        arm = root/role
        clock, _, _ = audit_clock(arm)
        spec_path = specification(profile_path, profile, role)
        identity = load_json(arm/'operating/identity.json')
        if identity != {'schema': 'g2_native_operating_callbacks_v1', 'admission': absolute_reference(path),
                        'profile': absolute_reference(profile_path), 'specification': absolute_reference(spec_path),
                        'clock': clock, 'role': role, 'implementation_sha256': digest(__file__), 'require_alignment': True}:
            raise ValueError('Native callback identity differs from admission')
        events = journal(arm/'operating')
        decisions = journal(arm/'delivery/decisions')
        captures, checked = set(), []
        for event in events:
            if event['kind']=='capture_admission':
                pair = load_json(verify_reference(event['capture'], arm))
                frame = load_json(verify_reference(pair['restricted_frame'], arm))
                if binding(frame) != profile['roles'][role]['binding'] or event['image_id'] in captures:
                    raise ValueError('Native camera admission changed or repeated a capture')
                epoch(event['epoch'], arm, clock)
                captures.add(event['image_id'])
            elif event['kind']=='strict_decision':
                decision = load_json(verify_reference(event['camera_decision'], arm))
                proxy = load_json(verify_reference(event['proxy_decision'], arm))
                before, after = epoch(event['before'], arm, clock), epoch(event['after'], arm, clock)
                if event['step'] != len(checked) or decision != decisions[event['step']] or proxy['step'] != event['step']:
                    raise ValueError('Strict decision census changed')
                selection = epoch(decision['selection_epoch'], arm, clock)
                finished = epoch(decision['decision_epoch'], arm, clock)
                if not before['sequence'] <= selection['sequence'] <= finished['sequence'] <= after['sequence']:
                    raise ValueError('Strict policy changed native callback ordering')
                if not before['mission_ns'] <= decision['decision_epoch']['mission_ns'] <= after['mission_ns']:
                    raise ValueError('Strict policy decision lies outside native callbacks')
                checked.append(event['step'])
            else:
                raise ValueError('Unknown operating callback event')
        result = load_json(arm/'operating/result.json')
        actual_captures = {load_json(p)['image_id'] for p in (arm/'source_camera').glob('capture_*.json')}
        if captures != actual_captures or len(checked) != len(decisions) or result['captures'] != len(captures) or result['decisions'] != len(checked) or result['native_policy_executed'] is not True:
            raise ValueError('Native operating completion omitted capture or decision evidence')
        live = load_json(arm/'delivery/decisions/identity.json')
        if live['specification'] != str(spec_path) or live['specification_sha256'] != digest(spec_path):
            raise ValueError('Native queue did not use its admitted strict policy')
        counts[role] = {'captures': len(captures), 'decisions': len(checked)}
    return {'native_policy_executed': True, 'roles': counts, 'admission': absolute_reference(path)}


def adapt_operating(name, source):
    """Bind the strict policy to the pinned export without changing native flight authority."""
    from prepare_live_delivery import replace
    if name=='run_group3_pilot.py':
        source = replace(source, "    if args.probe_steps is None:\n        raise ValueError('Development delivery settings require a bounded native probe')", '    from native_operating_profile import admit\n    admit(args, admission)')
        source = replace(source, 'from native_sensor_proxy import SensorProxyCallbacks as Group3PilotCallbacks', 'from native_operating_profile import OperatingCallbacks as Group3PilotCallbacks')
        source = replace(source, "'resumable_native_state': False", "'operating_admission': {'path': str(args.output / 'operating-admission.json'), 'sha256': sha256(args.output / 'operating-admission.json')},\n                                         'resumable_native_state': False")
    return source
