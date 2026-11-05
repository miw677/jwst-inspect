"""The adapter's committed target pins equal a fresh repin from the published scene and flight stage they name, so every pinned path is a published version and every byte matches."""

import copy
import importlib.util
import json
import unittest
from pathlib import Path

from observatory.layout import package_root

CONFIG = package_root() / "config/observatory/reconstructed_targets.json"


def pin_module():
    spec = importlib.util.spec_from_file_location("pin_targets", package_root() / "tools/observatory/pin_targets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PinTargetsTests(unittest.TestCase):
    def test_committed_pins_equal_a_fresh_repin(self):
        config = json.loads(CONFIG.read_text())
        repin = pin_module().repin
        for target in config["targets"]:
            release, flight_stage = Path(target["source"]["path"]), Path(target["alignment"]["source_layer"]["path"])
            if not release.is_file() or not flight_stage.is_file():
                self.skipTest(f"published inputs absent: {release}, {flight_stage}")
            with self.subTest(target=target["name"]):
                self.assertIn("/versions/", str(release))
                self.assertIn("/versions/", str(flight_stage))
                self.assertNotIn("observed_in_predecessor", target["alignment"])
                self.assertEqual(repin(copy.deepcopy(target), release, flight_stage), target)


if __name__ == "__main__":
    unittest.main()
