"""Exercise clock rejection against explicitly supplied real retained journals."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/temporal'))
from group3_frame_timing import audit_clock


@unittest.skipUnless(os.environ.get('G2_NATIVE_CAMERA_TEST_INPUT'), 'Requires a retained native run')
class NativeClockEvidence(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = Path(os.environ['G2_NATIVE_CAMERA_TEST_INPUT'])
        roles = json.loads((source / 'admission.json').read_text())['protocol']['arms']
        shutil.copytree(source / next(iter(roles)) / 'clock', self.root / 'clock')

    def change(self, relative, key, value):
        path = self.root / relative
        data = json.loads(path.read_text())
        data[key] = value(data[key])
        path.write_text(json.dumps(data))

    def test_real_pulses_reconstruct_clock(self):
        _, _, summary = audit_clock(self.root)
        self.assertGreater(summary['physics_pulses'], 0)

    def test_changed_pulse_duration_is_rejected(self):
        self.change('clock/physics/event_0.json', 'dt_s_hex', lambda value: (float.fromhex(value)*2).hex())
        with self.assertRaisesRegex(ValueError, 'elapsed time'):
            audit_clock(self.root)

    def test_missing_pulse_is_rejected(self):
        (self.root / 'clock/physics/event_0.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Noncontiguous'):
            audit_clock(self.root)

    def test_future_clock_reading_is_rejected(self):
        self.change('clock/event_0.json', 'mission_ns', lambda value: value+1)
        with self.assertRaisesRegex(ValueError, 'pulse history'):
            audit_clock(self.root)

    def test_false_sensor_calibration_is_rejected(self):
        self.change('clock/event_0.json', 'sensor_latency_calibrated', lambda value: True)
        with self.assertRaisesRegex(ValueError, 'physical-latency'):
            audit_clock(self.root)


if __name__ == '__main__':
    unittest.main()
