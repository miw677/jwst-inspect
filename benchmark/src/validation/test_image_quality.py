"""Tests for the mask-aware image-quality acceptance check.

The point of the module under test is that a whole-frame non-black fraction cannot tell
an under-exposed subject from a small one, so these fix the behaviour that distinction
depends on: measurements are taken inside the segmentation mask, and every rejection
reason fires independently and in both directions.
"""
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MODPATH = HERE / 'check_image_quality.py'

spec = importlib.util.spec_from_file_location('check_image_quality', MODPATH)
ciq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ciq)

LIMITS = {'min_subject_nonblack': .80, 'min_subject_median_luma': 16,
          'max_subject_clipped': .02, 'max_background_nonblack': .02,
          'min_subject_coverage': .005}

BACKGROUND_KEY = '(0, 0, 0, 255)'
SUBJECT_KEY = '(10, 20, 30, 255)'


def nominal_row(**overrides):
    """A row that passes every check, so each test can spoil exactly one thing."""
    row = {'frame': '0000', 'subject_coverage': .05}
    for mode in ciq.MODES:
        row.update({f'{mode}_subject_nonblack': 1., f'{mode}_subject_median_luma': 120.,
                    f'{mode}_subject_p99_luma': 200., f'{mode}_subject_clipped': 0.,
                    f'{mode}_background_nonblack': 0., f'{mode}_frame_nonblack': .05})
    row.update(overrides)
    return row


class JudgeTests(unittest.TestCase):
    """Each limit rejects on its own, and a clean row is accepted."""

    def test_a_well_exposed_frame_is_accepted(self):
        self.assertEqual(ciq.judge(nominal_row(), LIMITS), [])

    def test_a_subject_rendered_to_black_is_rejected(self):
        # The frame 0025 case: the subject is present in the mask but not in the pixels.
        reasons = ciq.judge(nominal_row(rt_subject_nonblack=.08), LIMITS)
        self.assertTrue(any('pure black' in r for r in reasons), reasons)

    def test_a_subject_that_is_present_but_too_dark_is_rejected(self):
        reasons = ciq.judge(nominal_row(rt_subject_median_luma=4.9), LIMITS)
        self.assertTrue(any('median luma' in r for r in reasons), reasons)

    def test_a_clipped_subject_is_rejected(self):
        # The check is two-sided; over-exposure is as disqualifying as under-exposure.
        reasons = ciq.judge(nominal_row(rt_subject_clipped=.35), LIMITS)
        self.assertTrue(any('clipped' in r for r in reasons), reasons)

    def test_a_non_black_background_is_rejected(self):
        reasons = ciq.judge(nominal_row(rt_background_nonblack=.6), LIMITS)
        self.assertTrue(any('background' in r for r in reasons), reasons)

    def test_a_subject_outside_the_frame_is_rejected(self):
        reasons = ciq.judge(nominal_row(subject_coverage=.0001), LIMITS)
        self.assertTrue(any('subject covers' in r for r in reasons), reasons)

    def test_an_unmeasurable_frame_is_rejected_with_its_own_error(self):
        row = {'frame': '0000', 'error': 'segmentation mask contains no subject pixels'}
        self.assertEqual(ciq.judge(row, LIMITS), ['segmentation mask contains no subject pixels'])

    def test_both_render_modes_are_judged_independently(self):
        # A path-traced frame may fail where the real-time one passes; neither hides the other.
        reasons = ciq.judge(nominal_row(pt_subject_median_luma=1.), LIMITS)
        self.assertTrue(any(r.startswith('pt:') for r in reasons), reasons)
        self.assertFalse(any(r.startswith('rt:') for r in reasons), reasons)


class FrameFixture:
    """Writes the four files the checker reads for one frame."""

    def __init__(self, subject=(16, 48), size=64):
        self.dir = Path(tempfile.mkdtemp())
        self.size, self.lo, self.hi = size, *subject
        mask = np.zeros((size, size, 4), np.uint8)
        mask[self.lo:self.hi, self.lo:self.hi] = (10, 20, 30, 255)
        Image.fromarray(mask).save(self.dir / 'semantic_segmentation_0000.png')
        (self.dir / 'segmentation_classes_0000.json').write_text(json.dumps(
            {'colorized': True, 'classes': {BACKGROUND_KEY: {'class': 'BACKGROUND'},
                                            SUBJECT_KEY: {'class': 'primary_mirror_segment'}}}))

    def rgb(self, array):
        for mode in ciq.MODES:
            Image.fromarray(array).save(self.dir / f'rgb_{mode}_0000.png')
        return self

    def coloured_subject(self, colour):
        """Subject filled with one RGB triple, space left black."""
        array = np.zeros((self.size, self.size, 3), np.uint8)
        array[self.lo:self.hi, self.lo:self.hi] = colour
        return self.rgb(array)

    def lit_subject(self, level):
        """A well-formed frame: the subject at `level`, space left black."""
        array = np.zeros((self.size, self.size, 3), np.uint8)
        array[self.lo:self.hi, self.lo:self.hi] = level
        return self.rgb(array)

    def close(self):
        shutil.rmtree(self.dir)


class MeasurementTests(unittest.TestCase):
    """Measurements are taken inside the mask, which is the whole point of the module."""

    def setUp(self):
        self.fixture = FrameFixture()
        self.addCleanup(self.fixture.close)

    def test_subject_coverage_comes_from_the_mask(self):
        self.fixture.lit_subject(200)
        row = ciq.measure_frame(self.fixture.dir, '0000')
        self.assertAlmostEqual(row['subject_coverage'], .25, places=6)

    def test_half_a_black_subject_measures_as_half_non_black(self):
        rgb = np.zeros((64, 64, 3), np.uint8)
        rgb[16:32, 16:48] = 200                      # upper half of the subject only
        self.fixture.rgb(rgb)
        row = ciq.measure_frame(self.fixture.dir, '0000')
        self.assertAlmostEqual(row['rt_subject_nonblack'], .5, places=6)

    def test_a_bright_background_does_not_flatter_the_subject(self):
        # This is the failure mode of the inherited whole-frame floor: lit empty space
        # raises the frame-wide number while the subject stays black.
        rgb = np.full((64, 64, 3), 255, np.uint8)
        rgb[16:48, 16:48] = 0                        # subject black, everything else lit
        self.fixture.rgb(rgb)
        row = ciq.measure_frame(self.fixture.dir, '0000')
        self.assertEqual(row['rt_subject_nonblack'], 0.)
        self.assertGreater(row['rt_frame_nonblack'], .7)
        self.assertTrue(any('pure black' in r for r in ciq.judge(row, LIMITS)))

    def test_clipping_is_measured_against_the_subject_only(self):
        rgb = np.zeros((64, 64, 3), np.uint8)
        rgb[16:48, 16:48] = 255
        self.fixture.rgb(rgb)
        row = ciq.measure_frame(self.fixture.dir, '0000')
        self.assertAlmostEqual(row['rt_subject_clipped'], 1., places=6)
        self.assertEqual(row['rt_background_nonblack'], 0.)

    def test_a_mask_with_no_subject_reports_rather_than_divides_by_zero(self):
        empty = FrameFixture()
        self.addCleanup(empty.close)
        Image.fromarray(np.zeros((64, 64, 4), np.uint8)).save(
            empty.dir / 'semantic_segmentation_0000.png')
        empty.rgb(np.zeros((64, 64, 3), np.uint8))
        row = ciq.measure_frame(empty.dir, '0000')
        self.assertIn('error', row)

    def test_dimension_mismatch_between_rgb_and_mask_is_an_error(self):
        for mode in ciq.MODES:
            Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(
                self.fixture.dir / f'rgb_{mode}_0000.png')
        with self.assertRaises(ValueError):
            ciq.measure_frame(self.fixture.dir, '0000')


class ReportTests(unittest.TestCase):
    """A run's verdict, and the report-only mode used to derive thresholds."""

    def setUp(self):
        self.fixture = FrameFixture()
        self.addCleanup(self.fixture.close)

    def test_an_unreadable_frame_fails_the_run_rather_than_being_skipped(self):
        (self.fixture.dir / 'rgb_rt_0000.png').unlink(missing_ok=True)
        report = ciq.check(self.fixture.dir, 1, LIMITS)
        self.assertEqual(report['status'], 'fail')
        self.assertEqual(report['frames'][0]['status'], 'fail')

    def test_report_only_measures_without_passing_judgement_on_the_run(self):
        rgb = np.zeros((64, 64, 3), np.uint8)        # a frame that would otherwise fail
        self.fixture.rgb(rgb)
        report = ciq.check(self.fixture.dir, 1, LIMITS, report_only=True)
        self.assertEqual(report['status'], 'report_only')
        self.assertTrue(report['failures'])          # still measured and reported

    def test_the_limits_used_are_recorded_in_the_report(self):
        self.fixture.lit_subject(200)
        report = ciq.check(self.fixture.dir, 1, LIMITS)
        self.assertEqual(report['limits'], LIMITS)

    def test_a_well_exposed_run_passes(self):
        self.fixture.lit_subject(120)
        report = ciq.check(self.fixture.dir, 1, LIMITS)
        self.assertEqual(report['status'], 'pass', report['failures'])


if __name__ == '__main__':
    unittest.main()


class ChannelCeilingTests(unittest.TestCase):
    """The v2 diagnostics, and the disagreement with luma that motivates them."""

    def setUp(self):
        self.f = FrameFixture()
        self.addCleanup(self.f.close)

    def test_a_railed_red_channel_is_invisible_to_the_luma_measure(self):
        """(255, 0, 0) has luma 76, so near_white sees nothing while red is destroyed.

        This is the whole reason channel_ceiling exists: the luma measure answers "does
        the subject read as white", not "has a channel run out of range".
        """
        row = ciq.measure_frame(self.f.coloured_subject((255, 0, 0)).dir, '0000')
        self.assertEqual(row['rt_subject_near_white'], 0.0)
        self.assertEqual(row['rt_subject_channel_ceiling'], 1.0)
        self.assertEqual(row['rt_subject_near_ceiling'], 1.0)

    def test_near_white_and_channel_ceiling_agree_on_pure_white(self):
        row = ciq.measure_frame(self.f.coloured_subject((255, 255, 255)).dir, '0000')
        for key in ('near_white', 'channel_ceiling', 'near_ceiling'):
            self.assertEqual(row[f'rt_subject_{key}'], 1.0, key)

    def test_near_ceiling_catches_the_step_below_the_ceiling(self):
        """254 is one quantisation step below the rail; near_ceiling counts it, the
        strict channel_ceiling does not."""
        row = ciq.measure_frame(self.f.coloured_subject((254, 0, 0)).dir, '0000')
        self.assertEqual(row['rt_subject_channel_ceiling'], 0.0)
        self.assertEqual(row['rt_subject_near_ceiling'], 1.0)

    def test_a_mid_grey_subject_reaches_no_ceiling(self):
        row = ciq.measure_frame(self.f.lit_subject(128).dir, '0000')
        for key in ('near_white', 'channel_ceiling', 'near_ceiling'):
            self.assertEqual(row[f'rt_subject_{key}'], 0.0, key)

    def test_the_v1_clipped_measure_is_retained_unchanged(self):
        row = ciq.measure_frame(self.f.lit_subject(255).dir, '0000')
        self.assertEqual(row['rt_subject_clipped'], row['rt_subject_near_white'])

    def test_ceilings_are_measured_against_the_subject_not_the_frame(self):
        """A white background with a dark subject must not register as subject ceiling."""
        array = np.full((self.f.size, self.f.size, 3), 255, np.uint8)
        array[self.f.lo:self.f.hi, self.f.lo:self.f.hi] = 40
        row = ciq.measure_frame(self.f.rgb(array).dir, '0000')
        self.assertEqual(row['rt_subject_channel_ceiling'], 0.0)

    def test_both_render_modes_are_recorded_separately(self):
        row = ciq.measure_frame(self.f.coloured_subject((255, 0, 0)).dir, '0000')
        for mode in ciq.MODES:
            self.assertIn(f'{mode}_subject_channel_ceiling', row)
            self.assertIn(f'{mode}_subject_near_ceiling', row)
            self.assertIn(f'{mode}_subject_near_white', row)

    def test_denominators_are_recorded_explicitly(self):
        row = ciq.measure_frame(self.f.lit_subject(120).dir, '0000')
        self.assertEqual(row['subject_pixels'], 32 * 32)
        self.assertEqual(row['frame_pixels'], 64 * 64)
        self.assertAlmostEqual(row['subject_coverage'],
                               row['subject_pixels'] / row['frame_pixels'])


class MetricVersionTests(unittest.TestCase):
    """A stored report must say which definitions produced it."""

    def setUp(self):
        self.f = FrameFixture()
        self.addCleanup(self.f.close)

    def test_the_report_records_the_metric_version(self):
        report = ciq.check(self.f.lit_subject(120).dir, 1, LIMITS, report_only=True)
        self.assertEqual(report['metric_version'], ciq.METRIC_VERSION)

    def test_the_report_states_the_denominator_and_the_proxy_caveat(self):
        report = ciq.check(self.f.lit_subject(120).dir, 1, LIMITS, report_only=True)
        notes = report['metric_notes']
        self.assertIn('subject_pixels', notes['denominator'])
        self.assertIn('proxies', notes['proxy'])

    def test_the_new_diagnostics_do_not_gate_by_default(self):
        """A subject entirely at the channel ceiling still passes, because only the
        luma measure gates and the defaults leave the new limits unset."""
        limits = dict(LIMITS, max_subject_clipped=1.0,
                      max_subject_channel_ceiling=None,
                      max_subject_near_ceiling=None)
        row = ciq.measure_frame(self.f.coloured_subject((255, 0, 0)).dir, '0000')
        self.assertEqual(row['rt_subject_channel_ceiling'], 1.0)
        self.assertEqual(ciq.judge(row, limits), [])

    def test_an_explicit_ceiling_limit_does_gate(self):
        limits = dict(LIMITS, max_subject_clipped=1.0,
                      max_subject_channel_ceiling=0.5)
        row = ciq.measure_frame(self.f.coloured_subject((255, 0, 0)).dir, '0000')
        reasons = ciq.judge(row, limits)
        self.assertTrue(any('255 ceiling' in r for r in reasons), reasons)
