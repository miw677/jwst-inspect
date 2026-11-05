"""Separate retained source-effect availability from development detector crossings."""
from bisect import bisect_right
import csv
import json
from pathlib import Path

from flight_acceptance import sha


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path.read_bytes())}


def checked(reference):
    path = Path(reference['path'])
    if sha(path.read_bytes()) != reference['sha256']:
        raise ValueError(f'Pilot event input changed: {path}')
    return path


def freeze(bundle, document, inputs):
    """Bind evaluator-only event inputs without reading or tuning detector scores."""
    from portable_temporal import member
    by_case = {entry['condition']['case']: entry for entry in inputs}
    if len(by_case) != len(inputs) or set(by_case) != {s['case'] for s in document['streams']}:
        raise ValueError('Event bundle and frozen evaluation cases differ')
    streams, plans = [], set()
    for stream in document['streams']:
        entry = by_case[stream['case']]
        receipt = json.loads((Path(entry['root'])/'receipt.json').read_bytes())
        root = member(bundle, stream['root'])
        episode_path, channels_path = member(root, stream['episode']), member(root, stream['channels'])
        role = stream['role']
        if role not in receipt['roles']:
            raise ValueError('Event stream role is absent from observation export')
        role_ref = receipt['roles'][role]
        if reference(episode_path)['sha256'] != role_ref['episode_sha256'] or reference(channels_path)['sha256'] != role_ref['channels_sha256']:
            raise ValueError('Event episode or channels differ from the frozen observation export')
        episode = json.loads(episode_path.read_bytes())
        channel = json.loads(channels_path.read_bytes())['channels']['radiation_count_rate_proxy']
        applied_path = member(root, channel['source']['path'])
        if reference(applied_path)['sha256'] != channel['source']['sha256']:
            raise ValueError('Radiation source reference changed')
        applied = json.loads(applied_path.read_bytes())
        controls = applied['controls']
        if any(controls[k] != entry['condition'][k] for k in ('case', 'cohort', 'factors')):
            raise ValueError('Event source controls disagree with the admitted observation condition')
        plan_path, realization_path = checked(controls['plan']), checked(applied['realization'])
        plan, realization = json.loads(plan_path.read_bytes()), json.loads(realization_path.read_bytes())
        if realization['identity']['plan'] != controls['plan']:
            raise ValueError('Event realization belongs to another independent control plan')
        counts = checked(realization['files']['radiation.csv'])
        if plan['cases'][stream['case']] != controls['factors']:
            raise ValueError('Realized plan case differs from its observation controls')
        if len(episode['packets']) != role_ref['decisions']:
            raise ValueError('Event episode has a different decision census')
        for event in episode['labels']['events']:
            if reference(member(root, event['evidence']['path']))['sha256'] != event['evidence']['sha256']:
                raise ValueError('Event evidence checksum differs')
        expected_events = {controls['cohort']+'/'+kind: (plan['onset_ns'] if kind == 'radiation' else 0) for kind, enabled in controls['factors'].items() if enabled}
        if {event['event_id']: event['onset_ns'] for event in episode['labels']['events']} != expected_events or len(episode['labels']['events']) != len(expected_events):
            raise ValueError('Event labels omit or alter a declared control intervention')
        plans.add(controls['plan']['sha256'])
        streams.append({'case': stream['case'], 'role': role, 'episode': reference(episode_path),
                        'channels': reference(channels_path), 'applied': reference(applied_path),
                        'plan': reference(plan_path), 'realization': reference(realization_path),
                        'counts': reference(counts), 'window_steps': role_ref['window_steps'],
                        'observation_receipt_sha256': entry['receipt_sha256']})
    if len(plans) != 1 or len(streams) != sum(len(e['roles']) for e in inputs):
        raise ValueError('Pilot event streams omit roles or mix independent control plans')
    return streams


def prepared_stream(stream, spec):
    """Recover source exposure per decision without passing event truth to the scorer."""
    from validate_g2_16_contract import ns
    episode = json.loads(checked(stream['episode']).read_bytes())
    channels = json.loads(checked(stream['channels']).read_bytes())['channels']
    applied = json.loads(checked(stream['applied']).read_bytes())
    plan = json.loads(checked(stream['plan']).read_bytes())
    checked(stream['realization'])
    with checked(stream['counts']).open() as handle:
        counts = list(csv.DictReader(handle))
    channel = channels[spec['channel']]
    if not channel['model_input'] or channel['source_kind'] != 'synthetic_proxy' or channel['width'] != 1:
        raise ValueError('Pilot event channel is not the permitted scalar proxy')
    radiation = applied['controls']['factors']['radiation']
    samples = [row for row in episode['telemetry']['samples'] if row['channel'] == spec['channel'] and row['arrival_ns'] is not None]
    samples.sort(key=lambda row: row['arrival_ns'])
    selected, arrivals, latest = [], [], None
    for sample in samples:
        if latest is None or sample['acquisition_ns'] > latest['acquisition_ns']:
            latest = sample
        selected.append(latest)
        arrivals.append(sample['arrival_ns'])
    decisions, exposed, usable, source_rows = [], [], [], []
    first_effect = None
    for packet in episode['packets']:
        decision = ns(packet['temporal']['decision_time'])
        offset = bisect_right(arrivals, decision)-1
        sample = selected[offset] if offset >= 0 else None
        valid = sample is not None and sample['valid'] and 0 <= decision-sample['acquisition_ns'] <= min(channel['max_age_ns'], channel['alignment_budget_ns'])
        effect = False
        if valid:
            bucket = int(sample['sample_id'])
            if not 0 < bucket <= len(counts) or bucket != sample['acquisition_ns']//plan['sample_period_ns']:
                raise ValueError('Event radiation sample does not match its completed integration interval')
            count = counts[bucket-1]
            end = int(float(count['integration_end_ns']))
            if end != bucket*plan['sample_period_ns']:
                raise ValueError('Event radiation integration interval differs from its plan')
            column = 'elevated_count' if radiation else 'background_count'
            expected = float(count[column])/(plan['sample_period_ns']/1e9)
            if sample['values'] != [expected]:
                raise ValueError('Event radiation value differs from its retained realization')
            effect = radiation and float(count['excess_mean']) > 0
            if effect and first_effect is None:
                first_effect = {'sample_id': sample['sample_id'], 'integration_start_ns': end-plan['sample_period_ns'],
                                'integration_end_ns': end, 'acquisition_ns': sample['acquisition_ns'],
                                'arrival_ns': sample['arrival_ns'], 'decision_ns': decision}
        decisions.append(decision)
        exposed.append(effect)
        usable.append(bool(valid))
        source_rows.append(sample)
    if any(a >= b for a, b in zip(decisions, decisions[1:])):
        raise ValueError('Event decision timeline is not strictly increasing')
    return episode, plan, decisions, exposed, usable, source_rows, first_effect


def measure(torch, scores, streams, spec, batch, runtime):
    """Measure decision alerts and source-effect timing while keeping physical visibility unknown."""
    events, summaries, decisions_out = [], [], []
    grouped = {}
    for row in scores:
        grouped.setdefault((row['case'], row['role']), []).append(row)
    if set(grouped) != {(s['case'], s['role']) for s in streams}:
        raise ValueError('Scored and event stream census differ')
    for stream in streams:
        runtime.event('event_labels')
        key = stream['case'], stream['role']
        rows = grouped[key]
        episode, plan, times, effects, usable, selected, first_effect = prepared_stream(stream, spec)
        if len(rows) != len(times) or any(row['decision_index'] != i or row['decision_ns'] != times[i] for i, row in enumerate(rows)):
            raise ValueError('Scored decisions do not match the evaluator episode')
        width = stream['window_steps']
        valid, alerted, source_free = [], [], []
        for i, row in enumerate(rows):
            start = max(0, i-width+1)
            expected_count = sum(usable[start:i+1])
            if row['valid_history'] != expected_count or row['valid'] != (expected_count >= spec['minimum_valid_history']['value']):
                raise ValueError('Scorer and evaluator causal-history validity differ')
            clean = not any(effects[start:i+1])
            valid.append(row['valid'])
            alerted.append(row['alert'] is True)
            source_free.append(clean)
            decisions_out.append({'case': key[0], 'role': key[1], 'decision_index': i, 'decision_ns': times[i],
                                  'valid': row['valid'], 'alert': row['alert'], 'source_effect_in_history': not clean,
                                  'healthy_for_radiation': not plan['cases'][key[0]]['radiation'],
                                  'score_cps': row['score_cps']})
        totals = [0, 0, 0, 0, 0]
        for start in range(0, len(rows), batch):
            v = torch.tensor(valid[start:start+batch], dtype=torch.bool, device='cuda')
            a = torch.tensor(alerted[start:start+batch], dtype=torch.bool, device='cuda')
            clean = torch.tensor(source_free[start:start+batch], dtype=torch.bool, device='cuda')
            measured = torch.stack((v.sum(), (v&a).sum(), (~v).sum(), (v&clean).sum(), (v&clean&a).sum())).tolist()
            totals = [a+b for a, b in zip(totals, measured, strict=True)]
            runtime.event('event_labels')
        good, alerts, abstentions, healthy, false = totals
        summaries.append({'case': key[0], 'role': key[1], 'decisions': len(rows), 'valid_decisions': good,
                          'alert_decisions': alerts, 'abstentions': abstentions, 'source_free_valid_decisions': healthy,
                          'source_free_alert_decisions': false, 'source_free_alert_fraction': false/healthy if healthy else None,
                          'qualification': 'Development decision statistics; dependent windows and paired lighting roles; no mission-hour or held-out guarantee'})
        for event in episode['labels']['events']:
            is_radiation = event['event_id'].endswith('/radiation')
            if not is_radiation and not event['event_id'].endswith('/damage'):
                raise ValueError('Pilot event modality is unsupported by the frozen event policy')
            affected = [row for i, row in enumerate(rows) if row['alert'] is True and any(effects[max(0, i-width+1):i+1])] if is_radiation else []
            detection = affected[0]['decision_ns'] if affected else None
            comparator, matched, qualified = None, [], []
            if is_radiation:
                factors = plan['cases'][key[0]]
                candidates = [case for case, control in plan['cases'].items() if not control['radiation'] and control['damage'] == factors['damage']]
                if len(candidates) != 1:
                    raise ValueError('Radiation contrast needs one same-damage radiation-disabled control')
                comparator = candidates[0]
                control_rows = {row['decision_ns']: row for row in grouped[(comparator, key[1])]}
                if len(control_rows) != len(grouped[(comparator, key[1])]):
                    raise ValueError('Radiation control contains repeated decision epochs')
                for i, row in enumerate(rows):
                    control = control_rows.get(row['decision_ns'])
                    if control is not None and row['valid'] and control['valid']:
                        matched.append(row['decision_ns'])
                        if row['decision_ns'] >= event['onset_ns'] and any(effects[max(0, i-width+1):i+1]) and row['alert'] is True and control['alert'] is False:
                            qualified.append(row['decision_ns'])
            operational = qualified[0] if qualified else None
            events.append({'case': key[0], 'role': key[1], 'event_id': event['event_id'], 'onset_ns': event['onset_ns'],
                           'modality': 'radiation' if is_radiation else 'damage', 'observable_ns': None,
                           'observable_status': 'source_effect_availability_only' if is_radiation else 'visibility_unmeasured',
                           'source_effect': first_effect if is_radiation else None, 'detector_decision_ns': detection,
                           'operational_observable_ns': operational,
                           'operational_observability_method': 'Frozen causal-mean detector exceedance with source effect available and a valid non-alerting same-damage radiation-disabled control at the exact decision epoch' if is_radiation else None,
                           'operational_status': ('measured_detector_conditioned' if operational is not None else 'no_qualifying_matched_decision') if is_radiation else 'not_assessed_by_radiation_detector',
                           'comparison_case': comparator, 'matched_valid_decisions': len(matched),
                           'last_matched_valid_decision_ns': matched[-1] if matched else None,
                           'qualifying_contrast_decisions': len(qualified),
                           'alert_ns': None, 'inference_latency_ns': None,
                           'delay_from_onset_ns': detection-event['onset_ns'] if detection is not None else None,
                           'delay_from_source_effect_arrival_ns': detection-first_effect['arrival_ns'] if detection is not None and first_effect else None,
                           'delay_from_physical_observability_ns': None,
                           'reason': 'Operational observability is conditioned on this frozen detector and matched development control; physical sensor sensitivity and deployed alert latency remain unknown' if is_radiation else 'No rendered mask and measured visibility assessment are retained for this face-hole intervention'})
        print(f'Pilot event measurement case={key[0]} role={key[1]} decisions={len(rows)} valid={good} abstentions={abstentions} source_free_alerts={false} source_free_valid={healthy}', flush=True)
    return {'events': events, 'streams': summaries, 'decisions': decisions_out}
