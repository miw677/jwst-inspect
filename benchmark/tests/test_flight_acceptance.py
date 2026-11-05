"""Check acceptance boundaries against actual retained flight reports."""
import json
import os
from pathlib import Path
import unittest

from flight_acceptance import Snapshot, aggregate, run
from cohort_acceptance import run_cohort
from control_acceptance_contract import condition


class FlightAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ['G2_ACCEPTANCE_TEST_REPORTS'])
        cls.prefix = json.loads((cls.root/'prefix/report.json').read_text())
        cls.cancelled = json.loads((cls.root/'cancelled/report.json').read_text())
        cls.active = json.loads((cls.root/'active/report.json').read_text())
        cls.cohort = json.loads((cls.root/'cohort/report.json').read_text())

    def test_successful_prefix_is_not_full_flight(self):
        self.assertEqual(self.prefix['scheduler_state'], 'COMPLETED')
        self.assertFalse(self.prefix['full_flight_verified'])
        self.assertEqual(next(r['status'] for r in self.prefix['gates'] if r['gate']=='full_horizons'), 'failed')

    def test_actual_onset_counts_keep_event_end_open(self):
        self.assertFalse(self.prefix['integrity_errors'])
        self.assertTrue(all(row['during_event'] > 0 and row['after_event'] == 0 for row in self.prefix['roles'].values()))
        self.assertEqual(next(r['status'] for r in self.prefix['gates'] if r['gate']=='count_agreement'), 'passed')
        self.assertEqual(next(r['status'] for r in self.prefix['gates'] if r['gate']=='event_coverage'), 'failed')

    def test_unexercised_abort_does_not_pass(self):
        self.assertEqual(next(r['status'] for r in self.prefix['gates'] if r['gate']=='abort_exercise'), 'not_exercised')

    def test_cancellation_cannot_inherit_notebook_success(self):
        self.assertEqual(self.cancelled['scheduler_state'], 'CANCELLED')
        self.assertFalse(self.cancelled['full_flight_verified'])
        self.assertTrue(self.cancelled['missing_receipts'])
        self.assertEqual(next(r['status'] for r in self.cancelled['gates'] if r['gate']=='scheduler'), 'failed')

    def test_unfinished_attempt_is_not_final_evidence(self):
        self.assertIn(self.active['scheduler_state'], ('RUNNING', 'PREEMPTED', 'CANCELLED'))
        self.assertFalse(self.active['full_flight_verified'])
        self.assertTrue(self.active['missing_receipts'])

    def test_retained_running_accounting_stays_pending(self):
        attempt = Path(self.active['attempt'])
        observed = next(json.loads(line) for line in (attempt/'watch/observations.jsonl').read_text().splitlines() if json.loads(line).get('state') == 'RUNNING')
        report = aggregate(Snapshot(attempt), observed['accounting'], self.active['job_id'])
        self.assertFalse(report['full_flight_verified'])
        self.assertEqual(next(r['status'] for r in report['gates'] if r['gate']=='scheduler'), 'pending')

    def test_no_observability_is_invented(self):
        for report in (self.prefix, self.cancelled, self.active):
            self.assertFalse(report['scientific_acceptance'])
            self.assertEqual(next(r['status'] for r in report['gates'] if r['gate']=='observability'), 'unverified')

    def test_all_real_enrolled_conditions_are_present(self):
        plan = json.loads((self.root/'cohort/plan.json').read_text())
        self.assertEqual({r['case'] for r in self.cohort['conditions']}, set(plan['cases']))
        for row in self.cohort['conditions']:
            self.assertEqual({k: row[k] for k in ('radiation', 'damage')}, plan['cases'][row['case']])

    def test_unsubmitted_conditions_are_pending(self):
        for row in self.cohort['conditions']:
            if row['case'] == self.prefix['condition']['case']:
                continue
            self.assertEqual(row['scheduler_state'], 'NOT_SUBMITTED')
            self.assertFalse(row['full_flight_verified'])
            report = json.loads((self.root/'cohort'/row['case']/'report.json').read_text())
            self.assertFalse(report['integrity_errors'])
            self.assertTrue(report['missing_receipts'])

    def test_shared_lineage_is_not_complete_flight_acceptance(self):
        self.assertTrue(self.cohort['lineage_verified'])
        self.assertFalse(self.cohort['all_full_flights_verified'])
        self.assertFalse(self.cohort['scientific_acceptance'])

    def test_real_retry_cannot_count_as_another_condition(self):
        cohort = Path(os.environ['G2_ACCEPTANCE_COHORT'])
        with self.assertRaisesRegex(ValueError, 'exactly one attempt per condition'):
            run_cohort(cohort, [self.prefix['attempt'], self.cancelled['attempt']], self.root/'duplicate-refused')
        self.assertFalse((self.root/'duplicate-refused').exists())

    def test_each_actual_enrollment_has_verified_condition(self):
        cohort = Path(os.environ['G2_ACCEPTANCE_COHORT'])
        plan = json.loads((cohort/'plan.json').read_text())
        for case, factors in plan['cases'].items():
            enrollment = json.loads((cohort/case/'enrollment/enrollment.json').read_text())
            verified = condition(enrollment, {})
            self.assertEqual(verified['factors'], factors)
            self.assertEqual(verified['family_id'], self.cohort['shared']['family_id'])

    def test_wrong_real_receipt_hash_is_rejected(self):
        snapshot = Snapshot(Path(self.prefix['attempt']))
        snapshot.link('run/native/result.json', 'invalid-sha256')
        self.assertTrue(any('checksum mismatch' in error for error in snapshot.errors))

    def test_escaping_receipt_is_not_read(self):
        snapshot = Snapshot(Path(self.prefix['attempt']))
        self.assertIsNone(snapshot.read('../plan.json'))
        self.assertTrue(snapshot.errors)
        self.assertFalse(snapshot.files)

    def test_source_attempt_cannot_be_output(self):
        with self.assertRaises(ValueError):
            run(self.prefix['attempt'], Path(self.prefix['attempt'])/'acceptance-report')


if __name__ == '__main__':
    unittest.main()
