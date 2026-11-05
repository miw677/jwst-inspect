"""Validate authored A3 review examples; not an operational sensor gate."""
import argparse
import json
from pathlib import Path
import jsonschema

INTERFACE = Path(__file__).resolve().parents[2] / 'interface'

def structural(record, schema_name):
    schema = json.loads((INTERFACE / schema_name).read_text())
    jsonschema.Draft7Validator.check_schema(schema)
    jsonschema.Draft7Validator(schema).validate(record)

def ns(stamp):
    return stamp['sec'] * 1_000_000_000 + stamp['nanosec']

def validate_observation(record):
    structural(record, 'observation_candidate_v0_draft.schema.json')
    if not record['model_inputs']['rgb']['asset_ref'].startswith('rgb_' + record['routing']['renderer'] + '_'):
        raise ValueError('Selected renderer and image reference disagree')
    return {'status': 'pass', 'scope': 'review_example_only', 'operational_ready': False}

def validate_temporal(record):
    structural(record, 'temporal_proposal_v0_draft.schema.json')
    independent = record['profile'] == 'independent_views'
    if independent:
        if any(v is not None for v in record['clock'].values()) or any(record[k] is not None for k in ('episode_id','step_index','decision_time','timestep_ns')):
            raise ValueError('Independent views cannot claim episode timing or a measurement clock')
    elif any(v is None for v in record['clock'].values()) or any(record[k] is None for k in ('episode_id','step_index','decision_time')):
        raise ValueError('Temporal fixture requires explicit clock, episode, step and decision time')
    status, events = record['fault_status'], record['fault_event_ids']
    if ((status == 'not_emitted' and events is not None) or
        (status == 'none_known' and events != []) or
        (status == 'events_known' and not events)):
        raise ValueError('Fault availability and event references disagree')
    for name, channel in record['channels'].items():
        available = channel['availability'] == 'available'
        if available:
            if independent:
                raise ValueError('Independent-view temporal placeholders cannot claim an available timed channel')
            if channel['valid'] is not True or any(channel[k] is None for k in ('acquisition_time','arrival_time','latency_ns','max_age_ns')):
                raise ValueError('Available channel needs validity, both times, latency and a proposed age bound')
            acquired, arrived, decision = ns(channel['acquisition_time']), ns(channel['arrival_time']), ns(record['decision_time'])
            if not acquired <= arrived <= decision:
                raise ValueError('Causality requires acquisition <= arrival <= decision in the same clock domain')
            if channel['latency_ns'] != arrived - acquired:
                raise ValueError('Latency must equal arrival minus acquisition')
            if decision - acquired > channel['max_age_ns']:
                raise ValueError('Stale observation exceeds proposed age bound')
        else:
            if any(channel[k] is not None for k in ('acquisition_time','arrival_time','latency_ns','max_age_ns')):
                raise ValueError('Unavailable channel cannot carry fabricated measurement timing')
            expected = False if channel['availability'] in ('missing','invalid') else None
            if channel['valid'] is not expected:
                raise ValueError('Availability and validity disagree')
    return {'status': 'pass', 'scope': 'authored_temporal_rules_only', 'operational_ready': False}

def validate_sequence(records):
    if not isinstance(records, list) or not records:
        raise ValueError('Sequence must be a nonempty JSON array')
    # A single record exercises none of the cross-record rules below, so accepting one
    # would report a sequence as checked without having checked anything.
    if len(records) < 2:
        raise ValueError('Sequence must hold at least two records to exercise cross-record rules')
    for record in records:
        validate_temporal(record)
        if record['profile'] != 'temporal_sequence_fixture':
            raise ValueError('Sequence tests require explicitly authored temporal fixtures')
        # The declared-timestep check below is skipped where timestep_ns is null, so a
        # sequence could omit it everywhere and evade the cadence rule entirely.
        if record['timestep_ns'] is None:
            raise ValueError('Sequence records must declare timestep_ns for the cadence check to apply')
    if records[0]['step_index'] != 0:
        raise ValueError('Authored sequence must begin at step zero')
    for prev, curr in zip(records, records[1:]):
        if curr['clock'] != prev['clock'] or curr['episode_id'] != prev['episode_id'] or curr['scenario_family_id'] != prev['scenario_family_id']:
            raise ValueError('Do not compare across clock resets, epochs, episodes or scenario families')
        delta = ns(curr['decision_time']) - ns(prev['decision_time'])
        if curr['step_index'] != prev['step_index'] + 1 or delta <= 0:
            raise ValueError('Step identity or decision time is not increasing')
        if curr['timestep_ns'] != delta:
            raise ValueError('Declared timestep does not match successive decision times')
    # Missing readings do not reset the acquisition-order history.
    last_acquisition = {}
    for record in records:
        for name, channel in record['channels'].items():
            if channel['availability'] == 'available':
                acquired = ns(channel['acquisition_time'])
                if name in last_acquisition and acquired < last_acquisition[name]:
                    raise ValueError('Channel acquisition order regressed')
                last_acquisition[name] = acquired
    return {'status':'pass','scope':'authored_sequence_only','operational_ready':False}

def require_operational_contract():
    # Deliberately no flag or fabricated approval string bypasses pending decisions.
    raise ValueError('Draft only: owner-approved contract and producer/receiver integration are required')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('observation','temporal','sequence'))
    parser.add_argument('example', type=Path)
    args = parser.parse_args()
    try:
        record = json.loads(args.example.read_text())
        result = {'observation':validate_observation,'temporal':validate_temporal,'sequence':validate_sequence}[args.kind](record)
    except (ValueError, OSError, jsonschema.ValidationError) as exc:
        print(json.dumps({'status':'fail','reason':str(exc),'operational_ready':False}))
        raise SystemExit(1)
    print(json.dumps(result))

if __name__ == '__main__':
    main()
