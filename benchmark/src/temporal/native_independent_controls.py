"""Apply independently enrolled visual and radiation controls at native callbacks."""
import csv
from pathlib import Path

from camera_events import reference
from dataset import select_telemetry
from handoff import EventJournal, install, load_json, verify_reference
from independent_controls import binding, checked, read_plan
from native_operating_profile import OperatingCallbacks
from sensor_operating_profile import absolute_reference
from telemetry_events import TelemetryRecorder, read_telemetry_receipt

CHANNEL = 'radiation_count_rate_proxy'


def inputs(enrollment):
    control = enrollment['controls']
    plan_path = checked(control['plan'])
    if binding(plan_path, control['case']) != control:
        raise ValueError('Control factors changed after enrollment')
    plan = read_plan(plan_path)
    receipt_path = plan_path.parent/'realization/receipt.json'
    receipt = load_json(receipt_path)
    from control_realization import __file__ as implementation
    from handoff import digest
    if receipt['identity']['plan'] != absolute_reference(plan_path) or receipt['identity']['implementation_sha256'] != digest(implementation) or receipt['family_id'] != enrollment['family_id']:
        raise ValueError('Control realization differs from enrolled sources or implementation')
    for ref in receipt['files'].values():
        checked(ref)
    return control, plan, receipt, receipt_path


def apply_damage(stage, scene, truth, enabled):
    """Author only a session override and verify restoration when the arm closes."""
    from pxr import Sdf, Usd, UsdGeom
    source = Sdf.Path(truth['source_default_prim'])
    target = Sdf.Path(scene['source_contract']['mounted_world_prim'])
    path = Sdf.Path(truth['prim']).ReplacePrefix(source, target)
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsA(UsdGeom.Mesh):
        raise ValueError('Mapped native damage surface is not a mesh')
    mesh = UsdGeom.Mesh(prim)
    before = list(mesh.GetHoleIndicesAttr().Get() or [])
    if before != truth['original_hole_indices'] or len(mesh.GetFaceVertexCountsAttr().Get()) != truth['face_count']:
        raise ValueError('Native surface differs from the prepared damage source')
    layer = Sdf.Layer.CreateAnonymous('g2_control.usda')
    session = stage.GetSessionLayer()
    session.subLayerPaths.insert(0, layer.identifier)
    expected = sorted(set(before+truth['hole_face_indices'])) if enabled else before
    try:
        with Usd.EditContext(stage, layer):
            UsdGeom.Mesh(stage.OverridePrim(path)).CreateHoleIndicesAttr().Set(expected)
        if list(mesh.GetHoleIndicesAttr().Get() or []) != expected:
            raise ValueError('Native damage override did not become effective')
    except BaseException:
        session.subLayerPaths.remove(layer.identifier)
        raise
    def restore():
        session.subLayerPaths.remove(layer.identifier)
        if list(mesh.GetHoleIndicesAttr().Get() or []) != before:
            raise ValueError('Control arm failed to restore its original damage state')
    return {'native_prim': str(path), 'before': before, 'effective': expected, 'damage_enabled': enabled,
            'visual_override_verified': True, 'collision_change_verified': False, 'observable_ns': None}, restore


class ControlCallbacks(OperatingCallbacks):
    """Retain auxiliary radiation observations without exposing intervention truth to inference."""

    def __init__(self, hook, session, controller):
        super().__init__(hook, session, controller)
        self.restore_damage = None
        try:
            self._initialize_controls(controller)
        except BaseException:
            if self.restore_damage is not None:
                self.restore_damage()
                self.restore_damage = None
            super().close()
            raise

    def _initialize_controls(self, controller):
        operating = load_json(self.root.parent/'operating-admission.json')
        enrollment = load_json(checked(operating['temporal_enrollment']))
        control, self.control_plan, realized, realized_path = inputs(enrollment)
        self.control = control
        self.control_root = self.root/'controls'
        self.control_root.mkdir()
        self.restore_damage = None
        self.previous_bucket = 0
        self.sample_index, self.sample_receipts = {}, []
        self.control_count = 0
        self.counts = list(csv.DictReader(checked(realized['files']['radiation.csv']).open()))
        self.column = 'elevated_count' if control['factors']['radiation'] else 'background_count'
        truth = load_json(checked(realized['files']['damage.json']))
        import omni.usd
        applied, self.restore_damage = apply_damage(omni.usd.get_context().get_stage(), self.profile['roles'][self.role]['binding']['scene'], truth, control['factors']['damage'])
        install(self.control_root/'applied.json', {**applied, 'epoch': self._epoch(), 'truth': realized['files']['damage.json'],
                                                'controls': control, 'realization': absolute_reference(realized_path)})
        source = reference(self.control_root/'applied.json', self.root)
        period = self.control_plan['sample_period_ns']
        budget = self.profile['roles'][self.role]['budget']['alignment_budget_ns']
        self.control_channels = {'version': 'g2_18_channel_registry_v1', 'channels': {CHANNEL: {
            'scope': 'environment', 'source_kind': 'synthetic_proxy', 'source': source, 'units': 'counts/s',
            'frame': 'scalar; no directional radiation claim', 'width': 1, 'sample_period_ns': period,
            'max_age_ns': budget, 'alignment_budget_ns': budget, 'model_input': True,
            'imperfections': {key: {'status': 'not_modeled', 'evidence': 'Independent control channel has immediate callback delivery; no calibrated detector model'}
                              for key in ('latency', 'dropped_packets', 'bias', 'drift')}}}}
        self.control_recorder = TelemetryRecorder(self.control_root/'telemetry', root=self.root, clock=controller.clock,
            identity=control, channels=self.control_channels, target_enabled=False)
        self.control_decisions = EventJournal(self.control_root/'decisions', {'controls': control, 'clock': controller.clock})

    def _decide(self, *, episode, step):
        super()._decide(episode=episode, step=step)
        epoch = self._epoch()
        period = self.control_plan['sample_period_ns']
        bucket = epoch['mission_ns']//period
        if bucket > len(self.counts):
            raise ValueError('Native control acquisition exceeds the enrolled horizon')
        if bucket > self.previous_bucket:
            row = self.counts[bucket-1]
            integration_end = int(float(row['integration_end_ns']))
            if integration_end != bucket*period or integration_end > epoch['mission_ns']:
                raise ValueError('Radiation proxy consumed a future integration interval')
            count = int(float(row[self.column]))
            sample_id = str(bucket)
            path = self.control_root/f'acquisition_{sample_id}.json'
            value = count/(period/1e9)
            install(path, {'epoch': epoch, 'integration_end_ns': integration_end, 'integration_start_ns': integration_end-period,
                           'count': count, 'values': [value], 'source_kind': 'synthetic_proxy',
                           'skipped_intervals': bucket-self.previous_bucket-1, 'observable_ns': None})
            evidence = reference(path, self.root)
            self.control_recorder.record('acquisition', CHANNEL, sample_id, epoch['mission_ns'], evidence, values=[value], valid=True)
            self.control_recorder.record('arrival', CHANNEL, sample_id, epoch['mission_ns'], epoch['evidence'])
            completed = self.control_recorder.completed(CHANNEL, sample_id)
            sample = read_telemetry_receipt(completed, root=self.root, clock=epoch['clock'], channels=self.control_channels, target_enabled=False)['sample']
            arrivals, samples = self.sample_index.setdefault(CHANNEL, ([], []))
            arrivals.append(sample['arrival_ns'])
            samples.append(sample)
            self.sample_receipts.append(completed)
            self.previous_bucket = bucket
        selected = select_telemetry(self.sample_index, CHANNEL, self.control_channels['channels'][CHANNEL], False, epoch['mission_ns'])
        self.control_decisions.append({'sequence': self.control_count, 'step': step, 'epoch': epoch,
            'valid': selected['valid'], 'values': selected['sample']['values'] if selected['valid'] else None})
        self.control_count += 1
        print(f'Independent control decision case={self.control["case"]} role={self.role} step={step} radiation_valid={selected["valid"]}', flush=True)

    def close(self):
        try:
            self.control_recorder.close()
            self.control_decisions.close()
            self.restore_damage()
            self.restore_damage = None
            install(self.control_root/'result.json', {'controls': self.control, 'channels': self.control_channels,
                'samples': self.sample_receipts, 'decisions': self.control_count, 'damage_restored': True,
                'scientific_acceptance': False, 'observable_ns': None})
        finally:
            if self.restore_damage is not None:
                self.restore_damage()
                self.restore_damage = None
            super().close()


def append_episode(arm, base, episode, channels):
    """Export only measured callback selections while keeping control labels restricted."""
    from group3_frame_timing import journal
    arm, base = Path(arm), Path(base)
    result = load_json(arm/'controls/result.json')
    if result['damage_restored'] is not True or result['decisions'] != len(episode['packets']):
        raise ValueError('Native control completion omitted restoration or decisions')
    applied = load_json(arm/'controls/applied.json')
    if applied['controls'] != result['controls']:
        raise ValueError('Applied intervention differs from completed control')
    channel = dict(result['channels']['channels'][CHANNEL])
    channel['source'] = reference(verify_reference(channel['source'], arm), base)
    if CHANNEL in channels['channels']:
        raise ValueError('Control channel already exists')
    channels['channels'][CHANNEL] = channel
    samples = [read_telemetry_receipt(ref, root=arm, clock=load_json(arm/'controls/decisions/identity.json')['clock'],
               channels=result['channels'], target_enabled=False)['sample'] for ref in result['samples']]
    episode['telemetry']['samples'].extend(samples)
    control = result['controls']
    plan = read_plan(checked(control['plan']))
    evidence = reference(arm/'controls/applied.json', base)
    events = []
    if control['factors']['damage']:
        events.append({'event_id': control['cohort']+'/damage', 'onset_ns': 0, 'observable_ns': None, 'evidence': evidence})
    if control['factors']['radiation']:
        events.append({'event_id': control['cohort']+'/radiation', 'onset_ns': plan['onset_ns'], 'observable_ns': None, 'evidence': evidence})
    episode['labels'] = {'event_status': 'available', 'events': events}
    episode['provenance']['limitations'].append(control['qualification'])
    return journal(arm/'controls/decisions')
