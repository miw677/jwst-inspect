"""Validate temporal episodes and expose causal observation-only windows."""
import argparse
from bisect import bisect_right
import copy
import csv
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import jsonschema
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src' / 'temporal'))
sys.path.insert(0, str(ROOT / 'src' / 'validation'))
sys.path.insert(0, str(ROOT / 'src' / 'generation'))
from camera_timing import CameraTimingPolicy
from validate_g2_16_contract import check_finite_numbers, load_json, ns, validate_sequence
from split_registry import resolve, validate_registry


SCHEMA_CACHE_ENTRIES = int(os.environ.get('G2_SCHEMA_CACHE_ENTRIES', '0'))
if SCHEMA_CACHE_ENTRIES < 0:
    raise ValueError('G2_SCHEMA_CACHE_ENTRIES must be nonnegative; zero disables reuse')


@lru_cache(maxsize=SCHEMA_CACHE_ENTRIES)
def checked_contracts(payloads):
    """Validate exact schema content once without sharing mutable validator objects."""
    started = time.monotonic()
    for payload in payloads:
        jsonschema.Draft7Validator.check_schema(json.loads(payload))
    return time.time(), time.monotonic()-started


def validator(definition=None):
    """Resolve current contract content while preserving every instance-validation check."""
    names = ('observation_contract_v1.json', 'temporal_contract_v1.schema.json', 'g2_18_episode_v1.schema.json')
    payloads = tuple((ROOT/'interface'/name).read_text() for name in names)
    before = checked_contracts.cache_info()
    checked_at, setup_s = checked_contracts(payloads)
    hit = checked_contracts.cache_info().hits > before.hits
    key = hashlib.sha256(json.dumps(payloads).encode()).hexdigest()
    print(f'Schema cache decision={"hit" if hit else "miss"} key={key[:12]} path={ROOT/"interface"} checked_at_unix_s={checked_at} age_s={time.time()-checked_at} saved_setup_s={setup_s if hit else 0}', flush=True)
    registry = Registry()
    for payload in payloads:
        schema = json.loads(payload)
        registry = registry.with_resource(schema['$id'], Resource.from_contents(schema))
    selected = schema if definition is None else schema['definitions'][definition]
    return jsonschema.Draft7Validator(selected, registry=registry)


def digest(path):
    """Hash a file without loading its payload into memory."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_reference(reference, root):
    """Verify a caller-rooted reference without accepting path traversal."""
    path = (Path(root) / reference['path']).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f'Reference escapes the input root: {reference["path"]}')
    if digest(path) != reference['sha256']:
        raise ValueError(f'Checksum mismatch: {path}')
    return path


def validate_episode(episode, sensor_reference, channels, splits):
    """Check episode structure, causal timing, provenance declarations and split assignment."""
    for value in (episode, sensor_reference, channels, splits):
        check_finite_numbers(value)
    validator().validate(episode)
    validator('channel_registry').validate(channels)
    validator('split_assignments').validate(splits)
    packets = episode['packets']
    validate_sequence(packets, sensor_reference=sensor_reference)
    lineage = episode['lineage']
    first = packets[0]['temporal']
    for key in ('episode_id', 'scenario_family_id'):
        if lineage[key] != first[key]:
            raise ValueError(f'Episode lineage disagrees with packet {key}')
    if splits['families'].get(lineage['scenario_family_id']) != lineage['split']:
        raise ValueError('Scenario family is absent from, or disagrees with, the supplied split registry')
    budget = episode['provenance']['timing_budget']['max_age_ns']
    for packet in packets:
        timing = packet['temporal']['channels']['camera_rgb']
        asset = packet['camera_observation']['image_asset_ref']
        if timing['availability'] == 'available':
            if ns(packet['temporal']['decision_time']) - ns(timing['acquisition_time']) > budget:
                raise ValueError('Camera exceeds the episode timing budget')
            if asset not in episode['assets']:
                raise ValueError('Available image has no checksum in the asset manifest')
    seen = set()
    acquisitions = {}
    for sample in episode['telemetry']['samples']:
        channel = channels['channels'].get(sample['channel'])
        if channel is None:
            raise ValueError(f'Unknown telemetry channel: {sample["channel"]}')
        if channel['scope'] == 'target' and not episode['telemetry']['target_enabled']:
            raise ValueError('Target telemetry was supplied while its switch is disabled')
        identity = (sample['channel'], sample['sample_id'])
        if identity in seen:
            raise ValueError('Duplicate telemetry sample identity')
        seen.add(identity)
        previous = acquisitions.get(sample['channel'])
        if previous is not None and sample['acquisition_ns'] <= previous:
            raise ValueError('Telemetry acquisition times must strictly increase per channel')
        acquisitions[sample['channel']] = sample['acquisition_ns']
        arrival = sample['arrival_ns']
        if arrival is not None and arrival < sample['acquisition_ns']:
            raise ValueError('Telemetry arrival precedes acquisition')
        if sample['valid']:
            if arrival is None or sample['values'] is None or len(sample['values']) != channel['width']:
                raise ValueError('Valid telemetry requires arrival and the declared value width')
        elif sample['values'] is not None:
            raise ValueError('Invalid or dropped telemetry must have null values')
    labels = episode['labels']
    if labels['event_status'] == 'not_emitted' and labels['events']:
        raise ValueError('Unavailable event labels cannot contain events')
    event_ids = set()
    for event in labels['events']:
        if event['event_id'] in event_ids:
            raise ValueError('Duplicate event identity')
        event_ids.add(event['event_id'])
        if event['observable_ns'] is not None and event['observable_ns'] < event['onset_ns']:
            raise ValueError('Observable event time precedes event onset')
    return {'structurally_valid': True, 'operational_ready': False, 'pilot_accepted': False,
            'timing_budget_status': episode['provenance']['timing_budget']['status']}


def audit_splits(episodes):
    """Reject shared families, ancestors, pairs or image bytes across partitions."""
    owners = {}
    episode_ids = set()
    for episode in episodes:
        lineage = episode['lineage']
        identity = (lineage['episode_id'], lineage['renderer'])
        if identity in episode_ids:
            raise ValueError('Duplicate episode/renderer stream')
        episode_ids.add(identity)
        keys = [('episode', lineage['episode_id']), ('family', lineage['scenario_family_id']),
                ('pair', lineage['renderer_pair_id'])]
        keys.extend(('parent', value) for value in lineage['parent_ids'])
        keys.extend(('image_sha256', value) for value in episode['assets'].values())
        for key in keys:
            prior = owners.setdefault(key, lineage['split'])
            if prior != lineage['split']:
                raise ValueError(f'Cross-split overlap: {key[0]}={key[1]}')


def select_telemetry(index, name, channel, target_enabled, decision):
    """Share the causal sample selection and masking rule with quality diagnostics."""
    if channel['scope'] == 'target' and not target_enabled:
        return {'sample': None, 'age_ns': None, 'valid': False, 'status': 'disabled',
                'stale': False, 'alignment_exceeded': False}
    arrivals, selected = index.get(name, ((), ()))
    offset = bisect_right(arrivals, decision) - 1
    sample = selected[offset] if offset >= 0 else None
    age = decision - sample['acquisition_ns'] if sample else None
    stale = age is not None and age > channel['max_age_ns']
    alignment = age is not None and age > channel['alignment_budget_ns']
    status = ('missing' if sample is None else 'invalid' if not sample['valid'] else
              'stale' if stale else 'alignment_exceeded' if alignment else 'available')
    return {'sample': sample, 'age_ns': age, 'valid': status == 'available', 'status': status,
            'stale': stale, 'alignment_exceeded': alignment}


class TemporalDataset:
    """Return past-only windows with routing kept separate from permitted observations."""

    def __init__(self, episodes, *, sensor_reference, channels, splits, window_steps=None, camera_timing_policies=None, require_camera_alignment=True, camera_evidence_root=None):
        self.window_steps = int(os.environ.get('G2_18_WINDOW_STEPS', '8')) if window_steps is None else window_steps
        if isinstance(self.window_steps, bool) or not isinstance(self.window_steps, int) or self.window_steps < 1:
            raise ValueError('G2_18_WINDOW_STEPS must be a positive integer')
        self.episodes = copy.deepcopy(episodes)
        self.channels = copy.deepcopy(channels)
        if not self.episodes:
            raise ValueError('Dataset requires at least one episode')
        for episode in self.episodes:
            validate_episode(episode, sensor_reference, channels, splits)
        audit_splits(self.episodes)
        self.camera_policies = {key: CameraTimingPolicy(value, evidence_root=camera_evidence_root) for key,value in (camera_timing_policies or {}).items()}
        if camera_timing_policies is not None and set(self.camera_policies) != {episode['lineage']['episode_id'] for episode in self.episodes}:
            raise ValueError('Camera timing policies must cover every episode exactly')
        self.require_camera_alignment = require_camera_alignment
        for episode in self.episodes:
            policy = self.camera_policies.get(episode['lineage']['episode_id'])
            if policy is not None:
                packet = episode['packets'][0]
                policy.select(None, ns(packet['temporal']['decision_time']), clock=packet['temporal']['clock'],
                              camera_id=packet['camera_observation']['camera_id'], require_alignment=require_camera_alignment)
        self.offsets = [0]
        self.telemetry = []
        for episode in self.episodes:
            self.offsets.append(self.offsets[-1] + len(episode['packets']))
            grouped = {}
            for sample in episode['telemetry']['samples']:
                if sample['arrival_ns'] is not None:
                    grouped.setdefault(sample['channel'], []).append(sample)
            indexed = {}
            for name, samples in grouped.items():
                ordered = sorted(samples, key=lambda sample: sample['arrival_ns'])
                latest = None
                arrivals, selected = [], []
                for sample in ordered:
                    if latest is None or sample['acquisition_ns'] > latest['acquisition_ns']:
                        latest = sample
                    arrivals.append(sample['arrival_ns'])
                    selected.append(latest)
                indexed[name] = (arrivals, selected)
            self.telemetry.append(indexed)

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self.offsets, index) - 1
        end = index - self.offsets[episode_index]
        episode = self.episodes[episode_index]
        start = max(0, end - self.window_steps + 1)
        slots = [None] * (self.window_steps - (end - start + 1))
        for packet in episode['packets'][start:end + 1]:
            decision = ns(packet['temporal']['decision_time'])
            timing = packet['temporal']['channels']['camera_rgb']
            valid = timing['availability'] == 'available'
            policy = self.camera_policies.get(episode['lineage']['episode_id'])
            if policy is not None:
                capture = ({'acquisition_ns': ns(timing['acquisition_time']), 'arrival_ns': ns(timing['arrival_time']),
                            'ready_ns': ns(timing['estimate_time']), 'valid': valid} if valid else None)
                valid = policy.select(capture, decision, clock=packet['temporal']['clock'], camera_id=packet['camera_observation']['camera_id'],
                                      require_alignment=self.require_camera_alignment)['valid']
            telemetry = {}
            for name, channel in self.channels['channels'].items():
                if not channel['model_input']:
                    continue
                selection = select_telemetry(self.telemetry[episode_index], name, channel, episode['telemetry']['target_enabled'], decision)
                sample, age, usable = selection['sample'], selection['age_ns'], selection['valid']
                telemetry[name] = {'values': copy.deepcopy(sample['values']) if usable else None,
                                   'valid': usable, 'age_ns': age, 'source_kind': channel['source_kind']}
            slots.append({'rgb_asset_ref': packet['camera_observation']['image_asset_ref'] if valid else None,
                          'rgb_valid': valid, 'telemetry': telemetry})
        return {'routing': {'episode_id': episode['lineage']['episode_id'], 'renderer': episode['lineage']['renderer'],
                            'step_index': episode['packets'][end]['temporal']['step_index'],
                            'decision_ns': ns(episode['packets'][end]['temporal']['decision_time'])},
                'observations': slots, 'history_mask': [slot is not None for slot in slots]}


def registry_assignments(registry, reference):
    """Adapt verified G2-17 assignments without reallocating a family."""
    validate_registry(registry)
    return {'version': 'g2_18_split_assignments_v1', 'source': reference,
            'families': {family['family_id']: family['role'] for family in registry['families']}}


def validate_registry_episodes(episodes, registry):
    """Restrict development to enrolled families with matching scene and causal ancestry."""
    for episode in episodes:
        family = resolve(registry, episode['lineage']['scenario_family_id'], purpose='development')
        if episode['lineage']['split'] != family['role']:
            raise ValueError('Episode split disagrees with the G2-17 registry')
        if episode['provenance']['scene']['sha256'] != family['asset_sha256']:
            raise ValueError('Episode scene differs from the registered source asset')
        parents = set(episode['lineage']['parent_ids'])
        if not {value for value in family['lineage'].values() if value is not None} <= parents:
            raise ValueError('Episode parents omit registered causal ancestry')


def load_dataset(episode_paths, sensor_path, channel_path, split_path, root, window_steps=None, *, registry_path=None, camera_timing_policies=None, require_camera_alignment=True, camera_evidence_root=None):
    """Verify retained bytes before constructing a temporal index."""
    if (split_path is None) == (registry_path is None):
        raise ValueError('Supply exactly one split assignment file or compiled G2-17 registry')
    sensor, channels = map(load_json, (sensor_path, channel_path))
    episodes = [load_json(path) for path in episode_paths]
    if registry_path is not None:
        registry_path = Path(registry_path).resolve()
        reference = {'path': str(registry_path.relative_to(Path(root).resolve())), 'sha256': digest(registry_path)}
        registry = load_json(registry_path)
        splits = registry_assignments(registry, reference)
        validate_registry_episodes(episodes, registry)
    else:
        splits = load_json(split_path)
        source = verify_reference(splits['source'], root)
        registry = load_json(source)
        expected = registry_assignments(registry, splits['source'])
        if splits != expected:
            raise ValueError('Split assignments differ from the referenced G2-17 registry')
        validate_registry_episodes(episodes, registry)
    dataset = TemporalDataset(episodes, sensor_reference=sensor, channels=channels, splits=splits, window_steps=window_steps,
                              camera_timing_policies=camera_timing_policies, require_camera_alignment=require_camera_alignment, camera_evidence_root=camera_evidence_root)
    verify_reference(splits['source'], root)
    for channel in channels['channels'].values():
        verify_reference(channel['source'], root)
    for episode in episodes:
        provenance = episode['provenance']
        for reference in (provenance['dynamics']['source'], provenance['scene'], provenance['target_frame']['binding'],
                          provenance['sensor_reference'], provenance['timing_budget']['evidence']):
            verify_reference(reference, root)
        if provenance['sensor_reference']['sha256'] != digest(sensor_path):
            raise ValueError('Episode sensor reference differs from the caller-pinned reference')
        for path, sha256 in episode['assets'].items():
            verify_reference({'path': path, 'sha256': sha256}, root)
        for event in episode['labels']['events']:
            verify_reference(event['evidence'], root)
    return dataset


def write_index(dataset, output):
    """Atomically write a CSV index without copying images or exporting labels."""
    output = Path(output)
    if output.exists():
        raise ValueError(f'Refusing to replace an existing index: {output}')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, newline='', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=('dataset_index', 'episode_id', 'renderer', 'step_index', 'decision_ns', 'history_steps', 'missing_rgb_steps'))
            writer.writeheader()
            for index in range(len(dataset)):
                window = dataset[index]
                writer.writerow({'dataset_index': index, **window['routing'], 'history_steps': sum(window['history_mask']),
                                 'missing_rgb_steps': sum(slot is not None and not slot['rgb_valid'] for slot in window['observations'])})
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', nargs='+', type=Path)
    parser.add_argument('--sensor-reference', required=True, type=Path)
    parser.add_argument('--channels', required=True, type=Path)
    membership = parser.add_mutually_exclusive_group(required=True)
    membership.add_argument('--splits', type=Path, help='Assignments bound to a compiled G2-17 registry')
    membership.add_argument('--registry', type=Path, help='Compiled G2-17 registry; development roles only')
    parser.add_argument('--input-root', required=True, type=Path)
    parser.add_argument('--index', type=Path)
    args = parser.parse_args()
    print(f'Validating temporal metadata episodes={len(args.episodes)} input_root={args.input_root}', flush=True)
    try:
        dataset = load_dataset(args.episodes, args.sensor_reference, args.channels, args.splits, args.input_root, registry_path=args.registry)
        if args.index:
            write_index(dataset, args.index)
        result = {'status': 'pass', 'windows': len(dataset), 'window_steps': dataset.window_steps,
                  'pilot_accepted': False, 'operational_ready': False,
                  'index_sha256': digest(args.index) if args.index else None}
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, jsonschema.ValidationError) as exc:
        print(json.dumps({'status': 'fail', 'reason': str(exc), 'pilot_accepted': False}))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
