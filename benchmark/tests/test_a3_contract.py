import copy
import importlib.util
import json
from pathlib import Path
import unittest
import jsonschema

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('a3draft', ROOT/'src/validation/validate_a3_draft.py')
a3=importlib.util.module_from_spec(spec);spec.loader.exec_module(a3)

def example(name):
    return json.loads((ROOT/'interface/fixtures/a3_draft.json').read_text())[name]

class A3DraftTests(unittest.TestCase):
    def setUp(self):
        self.observation=example('observation')
        self.temporal=example('temporal_sequence')

    def test_valid_examples_stay_non_operational(self):
        for fn, value in [(a3.validate_observation,self.observation),(a3.validate_temporal,self.temporal),(a3.validate_temporal,example('independent_views'))]:
            self.assertFalse(fn(value)['operational_ready'])
        with self.assertRaises(ValueError):a3.require_operational_contract()

    def test_privileged_and_unknown_inputs_rejected(self):
        for key in ('true_camera_pose','perfect_depth','semantic_labels','randomization_seed','new_sensor'):
            with self.subTest(key=key):
                record=copy.deepcopy(self.observation);record['model_inputs'][key]=[1,2,3]
                with self.assertRaises(jsonschema.ValidationError):a3.validate_observation(record)

    def test_nested_leakage_and_approval_rejected(self):
        record=copy.deepcopy(self.observation);record['model_inputs']['rgb']['seed']=50
        with self.assertRaises(jsonschema.ValidationError):a3.validate_observation(record)
        self.observation['approval_status']='approved'
        with self.assertRaises(jsonschema.ValidationError):a3.validate_observation(self.observation)

    def test_renderer_mismatch_rejected(self):
        self.observation['routing']['renderer']='pt'
        with self.assertRaises(ValueError):a3.validate_observation(self.observation)

    def test_future_acquisition_or_arrival_rejected(self):
        for key in ('acquisition_time','arrival_time'):
            with self.subTest(key=key):
                record=copy.deepcopy(self.temporal);record['channels']['rgb'][key]={'sec':2,'nanosec':0}
                with self.assertRaises(ValueError):a3.validate_temporal(record)

    def test_latency_and_staleness_rejected(self):
        for key,value in [('latency_ns',0),('max_age_ns',1),('valid',False)]:
            with self.subTest(key=key):
                record=copy.deepcopy(self.temporal);record['channels']['rgb'][key]=value
                with self.assertRaises(ValueError):a3.validate_temporal(record)

    def test_normalized_integer_timestamps(self):
        for value in (1000000000,-1,1.5):
            record=copy.deepcopy(self.temporal);record['decision_time']['nanosec']=value
            with self.assertRaises(jsonschema.ValidationError):a3.validate_temporal(record)

    def test_zero_timestamp_is_not_missing_in_temporal_fixture(self):
        record=copy.deepcopy(self.temporal)
        record['decision_time']={'sec':0,'nanosec':0}
        channel=record['channels']['rgb']
        channel.update(acquisition_time={'sec':0,'nanosec':0},arrival_time={'sec':0,'nanosec':0},latency_ns=0)
        a3.validate_temporal(record)

    def test_unavailable_is_not_valid_zero(self):
        record=example('independent_views');record['channels']['rgb']['valid']=True
        with self.assertRaises(ValueError):a3.validate_temporal(record)
        record=example('independent_views');record['channels']['rgb']['latency_ns']=0
        with self.assertRaises(ValueError):a3.validate_temporal(record)

    def test_fault_absence_is_distinct_from_unavailable(self):
        self.temporal['fault_event_ids']=[]
        with self.assertRaises(ValueError):a3.validate_temporal(self.temporal)
        self.temporal['fault_status']='none_known';a3.validate_temporal(self.temporal)
        self.temporal['fault_status']='events_known'
        with self.assertRaises(ValueError):a3.validate_temporal(self.temporal)

    def sequence(self):
        second=copy.deepcopy(self.temporal);second['step_index']=1
        second['decision_time']['nanosec']+=100000000
        second['channels']['rgb']['acquisition_time']['nanosec']+=100000000
        second['channels']['rgb']['arrival_time']['nanosec']+=100000000
        return [self.temporal,second]

    def test_sequence_consistency(self):
        records=self.sequence();a3.validate_sequence(records)
        records[1]['step_index']=0
        with self.assertRaises(ValueError):a3.validate_sequence(records)
        records=self.sequence();records[1]['timestep_ns']=10
        with self.assertRaises(ValueError):a3.validate_sequence(records)

    def test_clock_reset_cannot_cross_sequence(self):
        records=self.sequence();records[1]['clock']['reset_id']='other-reset'
        with self.assertRaises(ValueError):a3.validate_sequence(records)

    def test_available_requires_clock_and_bounded_age(self):
        self.temporal['clock']['epoch']=None
        with self.assertRaises(ValueError):a3.validate_temporal(self.temporal)

    def test_acquisition_order_survives_missing_readings(self):
        records=[copy.deepcopy(self.temporal) for _ in range(3)]
        for index,record in enumerate(records):
            record['step_index']=index
            record['decision_time']['nanosec']+=index*100_000_000
        records[1]['channels']['rgb'].update(availability='missing',valid=False,acquisition_time=None,arrival_time=None,latency_ns=None,max_age_ns=None)
        records[2]['channels']['rgb'].update(acquisition_time={'sec':0,'nanosec':990_000_000},arrival_time={'sec':1,'nanosec':10_000_000},max_age_ns=500_000_000)
        for record in records: a3.validate_temporal(record)
        with self.assertRaisesRegex(ValueError,'acquisition order'):
            a3.validate_sequence(records)

    def test_unbounded_age_budget_rejected(self):
        # A budget large enough to never expire makes the staleness rule vacuous.
        record=copy.deepcopy(self.temporal);record['channels']['rgb']['max_age_ns']=10**18
        with self.assertRaises(jsonschema.ValidationError):a3.validate_temporal(record)

    def test_sequence_requires_declared_timestep(self):
        # Nulling timestep_ns everywhere must not silently skip the cadence check.
        records=self.sequence()
        for record in records: record['timestep_ns']=None
        with self.assertRaisesRegex(ValueError,'timestep_ns'):a3.validate_sequence(records)

    def test_sequence_requires_two_records(self):
        # One record exercises no cross-record rule, so it cannot count as a checked sequence.
        with self.assertRaisesRegex(ValueError,'at least two records'):
            a3.validate_sequence([copy.deepcopy(self.temporal)])

    def test_zero_latency_stays_accepted(self):
        # Deliberate: an authored fixture may define acquisition and arrival as one instant.
        record=copy.deepcopy(self.temporal)
        record['channels']['rgb'].update(arrival_time=copy.deepcopy(record['channels']['rgb']['acquisition_time']),latency_ns=0)
        a3.validate_temporal(record)

    def test_sequence_requires_array(self):
        for records in (None,{}, {'step':self.temporal}):
            with self.assertRaisesRegex(ValueError,'JSON array'):
                a3.validate_sequence(records)


class IndependentViewTests(unittest.TestCase):
    def setUp(self):
        self.example = example('independent_views')

    def test_explicit_unavailability_passes(self):
        self.assertFalse(a3.validate_temporal(self.example)['operational_ready'])

    def test_fabricated_time_fails(self):
        self.example['channels']['rgb']['acquisition_time'] = {'sec': 0, 'nanosec': 0}
        with self.assertRaises(ValueError):
            a3.validate_temporal(self.example)

    def test_all_unknown_timing_fields_reject_values(self):
        paths = [
            (('episode_id',), 'invented-episode'),
            (('step_index',), 0),
            (('decision_time',), {'sec': 0, 'nanosec': 0}),
            (('timestep_ns',), 1),
            (('clock', 'domain'), 'simulation'),
            (('clock', 'epoch'), 'invented-epoch'),
            (('clock', 'reset_id'), 'invented-reset'),
            (('channels', 'rgb', 'acquisition_time'), {'sec': 0, 'nanosec': 0}),
            (('channels', 'rgb', 'arrival_time'), {'sec': 0, 'nanosec': 0}),
            (('channels', 'rgb', 'latency_ns'), 0),
            (('channels', 'rgb', 'max_age_ns'), 0),
        ]
        for path, value in paths:
            with self.subTest(path=path):
                record = copy.deepcopy(self.example)
                node = record
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.assertRaises((ValueError, jsonschema.ValidationError)):
                    a3.validate_temporal(record)

    def test_unexplained_or_unowned_placeholder_fails(self):
        for key in ('reason', 'owner'):
            for value in ('', '   ', None):
                with self.subTest(field=key, value=value):
                    record = copy.deepcopy(self.example)
                    record['channels']['rgb'][key] = value
                    with self.assertRaises(jsonschema.ValidationError):
                        a3.validate_temporal(record)

    def test_false_approval_episode_and_channel_fail(self):
        for key, value in [('approval_status', 'approved'), ('profile', 'temporal_episode')]:
            record = copy.deepcopy(self.example)
            record[key] = value
            with self.assertRaises(jsonschema.ValidationError):
                a3.validate_temporal(record)
        record = copy.deepcopy(self.example)
        record['channels']['new_sensor'] = record['channels']['rgb']
        with self.assertRaises(jsonschema.ValidationError):
            a3.validate_temporal(record)

    def test_missing_temporal_field_fails(self):
        del self.example['channels']['rgb']['valid']
        with self.assertRaises(jsonschema.ValidationError):
            a3.validate_temporal(self.example)

    def test_inventory_matches_schema_pointers_and_types(self):
        schema = json.loads((ROOT/'interface/synthetic_schema_v2.json').read_text())
        inventory = json.loads((ROOT/'interface/field_definition_inventory_v2_draft.json').read_text())
        seen = set()
        for field in inventory['fields']:
            pointer = field['schema_pointer']
            self.assertNotIn(pointer, seen); seen.add(pointer)
            node = schema
            for segment in pointer.removeprefix('#/').split('/'):
                node = node[int(segment)] if isinstance(node,list) else node[segment]
            self.assertEqual(node['type'],field['type'])
            for required in ('units','coordinate_frame','provenance','availability','intended_use','owner'):
                self.assertIn(required,field)

if __name__ == '__main__':
    unittest.main()
