"""The native Observatory knob registry parses into named entries."""

import unittest

import yaml

from observatory.layout import package_root


class KnobRegistryTests(unittest.TestCase):
    def test_the_registry_parses_into_named_entries(self):
        # the verification notebook reads this file; an unquoted ': ' inside one note stopped it (job 7121) while every suite lane passed
        path = package_root() / "config/experiments/native_observatory_v1.yaml"
        knobs = yaml.safe_load(path.read_text())["knobs"]
        self.assertGreater(len(knobs), 100)
        self.assertTrue(all(isinstance(entry, dict) for entry in knobs.values()))


if __name__ == "__main__":
    unittest.main()
