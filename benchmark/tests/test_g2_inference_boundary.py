"""Exercise the complete request envelope using retained native requests and capture receipts."""
import copy
import hashlib
import os
from pathlib import Path
import unittest

from camera_events import read_camera_receipt
from group3_frame_timing import journal
from handoff import canonical, load_json, verify_reference
from validate_g2_16_contract import forbidden_keys
from validate_live_delivery import callback_latency, check_request, epoch, latency_breakdown


def recorded_requests(root):
    """Select every actual inference with its original receipt and selection epoch."""
    root = Path(root)
    for role in load_json(root/'result.json')['arms']:
        arm = root/role
        for decision in journal(arm/'delivery/decisions'):
            if not decision['model_called']:
                continue
            selected = decision['selection']
            key = hashlib.sha256(canonical(selected['image_id'])).hexdigest()
            bound = load_json(arm/'inference'/f'belief_{key}.json')
            receipt = read_camera_receipt(bound['camera_receipt'], root=arm, clock=bound['clock'])
            prediction = load_json(verify_reference(bound['prediction'], arm))
            yield prediction['request'], {'receipt': receipt, 'arrival_ns': selected['arrival_ns'],
                                         'decision_ns': decision['selection_epoch']['mission_ns'], 'root': arm}


@unittest.skipUnless(os.environ.get('G2_LIVE_DELIVERY_TEST_INPUT'), 'Needs retained native delivery evidence')
class InferenceBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(recorded_requests(os.environ['G2_LIVE_DELIVERY_TEST_INPUT']))
        if not cls.records:
            raise ValueError('The native probe must retain actual model calls')

    def test_every_native_request_is_bound(self):
        for request, context in self.records:
            self.assertEqual(check_request(request, **context), hashlib.sha256(canonical(request)).hexdigest())

    def test_hidden_and_unknown_fields_refused_at_both_levels(self):
        for name in forbidden_keys() | {'undeclared_payload'}:
            for nested in (False, True):
                request, context = self.records[0]
                changed = copy.deepcopy(request)
                (changed['image'] if nested else changed)[name] = None
                with self.subTest(field=name, nested=nested), self.assertRaises(ValueError):
                    check_request(changed, **context)

    def test_changed_identity_and_image_reference_refused(self):
        request, context = self.records[0]
        for field in ('observation_id', 'path', 'sha256', 'bytes'):
            changed = copy.deepcopy(request)
            if field == 'observation_id':
                changed[field] += ':different'
            elif field == 'bytes':
                changed['image'][field] += 1
            else:
                changed['image'][field] += ':different'
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_request(changed, **context)

    def test_future_and_changed_capture_times_refused(self):
        request, context = self.records[0]
        for field in ('acquisition_ns', 'arrival_ns'):
            changed = copy.deepcopy(request)
            changed[field] = context['decision_ns'] + 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_request(changed, **context)
        with self.assertRaises(ValueError):
            check_request(request, **{**context, 'decision_ns': request['arrival_ns']-1})

    def test_noninteger_and_boolean_numeric_fields_refused(self):
        request, context = self.records[0]
        for field in ('acquisition_ns', 'arrival_ns', 'bytes'):
            for invalid in (True, float(request['image']['bytes'] if field == 'bytes' else request[field])):
                changed = copy.deepcopy(request)
                (changed['image'] if field == 'bytes' else changed)[field] = invalid
                with self.subTest(field=field, value=invalid), self.assertRaises(ValueError):
                    check_request(changed, **context)


@unittest.skipUnless(os.environ.get('G2_LIVE_DELIVERY_TEST_INPUT'), 'Needs retained native callback epochs')
class CallbackLatencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ['G2_LIVE_DELIVERY_TEST_INPUT'])
        cls.cases = []
        for role in load_json(root/'result.json')['arms']:
            arm = root/role
            for decision in journal(arm/'delivery/decisions'):
                if not decision['model_called']:
                    continue
                key = hashlib.sha256(canonical(decision['selection']['image_id'])).hexdigest()
                bound = load_json(arm/'inference'/f'belief_{key}.json')
                receipt = read_camera_receipt(bound['camera_receipt'], root=arm, clock=bound['clock'])
                epochs = {}
                for phase, ref in zip(('acquisition', 'arrival', 'ready'), receipt['events'], strict=True):
                    event = load_json(verify_reference(ref, arm))
                    callback = load_json(verify_reference(event['evidence'], arm))
                    epochs[phase] = epoch(callback['epoch'], arm, bound['clock'])
                for phase, key in (('selection', 'selection_epoch'), ('decision', 'decision_epoch')):
                    epochs[phase] = epoch(decision[key], arm, bound['clock'])
                cls.cases.append((epochs, receipt, decision, arm, bound['clock']))
        if not cls.cases:
            raise ValueError('Latency proof requires actual inference callbacks')

    def test_recorded_paused_clock_retains_positive_host_duration(self):
        paused = 0
        for epochs, receipt, decision, arm, clock in self.cases:
            result = callback_latency(receipt, decision, root=arm, clock=clock)
            self.assertEqual(result, latency_breakdown(epochs))
            self.assertGreater(result['selection_to_ready_wall_ns'], 0)
            self.assertGreaterEqual(result['acquisition_to_decision_wall_ns'], result['selection_to_ready_wall_ns'])
            paused += result['selection_to_ready_simulation_ns'] == 0
        self.assertGreater(paused, 0)

    def test_regressed_or_noninteger_wall_epochs_refused(self):
        for invalid in (-1, True, float(self.cases[0][0]['ready']['wall_monotonic_ns'])):
            epochs = copy.deepcopy(self.cases[0][0])
            epochs['ready']['wall_monotonic_ns'] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                latency_breakdown(epochs)
        epochs = copy.deepcopy(self.cases[0][0])
        epochs['ready']['wall_monotonic_ns'] = epochs['selection']['wall_monotonic_ns']-1
        with self.assertRaisesRegex(ValueError, 'regressed'):
            latency_breakdown(epochs)

    def test_cross_reset_and_reordered_epochs_refused(self):
        for kind in ('clock', 'sequence', 'mission_ns'):
            epochs = copy.deepcopy(self.cases[0][0])
            if kind == 'clock':
                epochs['ready']['clock']['reset_id'] += ':another-reset'
            else:
                epochs['ready'][kind] = epochs['selection'][kind]-1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                latency_breakdown(epochs)

    def test_changed_receipt_phase_time_refused(self):
        _, receipt, decision, arm, clock = self.cases[0]
        for phase in ('acquisition', 'arrival', 'ready'):
            changed = copy.deepcopy(receipt)
            changed[f'{phase}_ns'] += 1
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                callback_latency(changed, decision, root=arm, clock=clock)


if __name__ == '__main__':
    unittest.main()
