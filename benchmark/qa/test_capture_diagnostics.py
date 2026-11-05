"""CPU checks for opt-in capture controls and receipt failures."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

PATH = Path(__file__).resolve().parents[1] / 'src/generation/factory/capture_diagnostics.py'
SPEC = importlib.util.spec_from_file_location('capture_diagnostics', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CaptureDiagnosticsTests(unittest.TestCase):
    def test_disabled_does_not_read_or_mutate_renderer(self):
        manager = types.SimpleNamespace(config={})
        self.assertIsNone(MODULE.begin(manager, '/camera'))

    def test_unknown_and_nonfinite_settings_rejected(self):
        for options in ({'warmup_updates': -1}, {'warmup_updates': 1.5},
                        {'settings': {'/invented': 1}},
                        {'settings': {'/rtx/post/tonemap/filmIso': float('nan')}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                MODULE.validate_options(options)

    def test_unchanged_setting_is_not_written_again(self):
        key = '/rtx/post/tonemap/filmIso'
        settings = types.SimpleNamespace(get=lambda path: 100.0, set=Mock())
        manager = types.SimpleNamespace(config={'renderer': {'capture_experiment':
            {'enabled': True, 'settings': {key: 100.0}}}}, settings=settings, _update=Mock())
        with patch.object(MODULE, 'snapshot', return_value={'settings': {key: 100.0}}):
            MODULE.begin(manager, '/camera')
        settings.set.assert_not_called()

    def test_capture_setting_drift_is_recorded_and_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = types.SimpleNamespace(output_dir=directory)
            key = '/rtx/post/tonemap/filmIso'
            receipt = {'requested': {'settings': {key: 200}}, 'before_capture': {'settings': {key: 200}}}
            with patch.object(MODULE, 'snapshot', return_value={'settings': {key: 100}}):
                with self.assertRaisesRegex(RuntimeError, 'changed requested settings'):
                    MODULE.finish(manager, '/camera', 'rgb_rt_0000', receipt)
            saved = json.loads((Path(directory) / 'rgb_rt_0000_capture_settings.json').read_text())
            self.assertFalse(saved['settings_retained'])


if __name__ == '__main__':
    unittest.main()
