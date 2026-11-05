import copy
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory.common import knob


@unittest.skipUnless(importlib.util.find_spec("numba"), "the compiled kernel needs numba in this interpreter")
@unittest.skipUnless(os.environ.get("OBS_ATTEMPT"), "OBS_ATTEMPT names the attempt whose retained encounter checkpoints these tests replay")
class CompiledKernelTests(unittest.TestCase):
    def chains(self):
        from observatory.encounter import Encounter

        root = Path(os.environ["OBS_ATTEMPT"]) / "outputs/encounters"
        wanted = {"approach", "survey"}
        found = {}
        for directory in sorted(root.glob("*/*/"), key=lambda path: path.stat().st_mtime, reverse=True):
            paths = sorted(directory.glob("*.checkpoint.json"), key=lambda path: path.stat().st_mtime)
            for earlier, later in zip(paths, paths[1:], strict=False):
                first = json.loads(earlier.read_text())
                phase = first["core"].get("phase")
                if phase not in wanted - set(found) or first["core"].get("status") != "running":
                    continue
                core = copy.deepcopy(first["core"])
                try:
                    # only file hashes in the identity differ across source revisions; the physics it pins is re-derived here
                    core["identity"] = Encounter(core["engineering"], core["config"], core["environment"]).identity
                    restored = Encounter.restore(core)
                except (KeyError, ValueError):
                    break
                environment = json.loads(Path(json.loads(later.read_text())["receipt"]).read_text())["environment"]
                found[phase] = (restored, environment)
            if set(found) == wanted:
                return found
        self.skipTest("no retained approach and survey checkpoints restore under this source")

    def test_compiled_steps_match_the_reference_loop(self):
        from observatory import encounter as module

        position_m = float(knob("OBS_TEST_KERNEL_POSITION_TOLERANCE_M", 1e-9))
        velocity_m_s = float(knob("OBS_TEST_KERNEL_VELOCITY_TOLERANCE_M_S", 1e-12))
        attitude = float(knob("OBS_TEST_KERNEL_ATTITUDE_TOLERANCE", 1e-12))
        relative = float(knob("OBS_TEST_KERNEL_RELATIVE_TOLERANCE", 1e-9))
        with patch.dict(os.environ, {"OBS_ENCOUNTER_ENVIRONMENT_BACKEND": "scalar"}):
            for phase, (core, environment) in self.chains().items():
                results = {}
                for kernel in ("python", "numba"):
                    with patch.dict(os.environ, {"OBS_ENCOUNTER_KERNEL": kernel}):
                        current = copy.deepcopy(core)
                        current.identity["environment_backend"] = "scalar"
                        state = current.advance(copy.deepcopy(environment))
                        results[kernel] = (state, current.interval_records, copy.deepcopy(current.event_log), dict(module.LAST_INTEGRATION))
                (reference, reference_rows, reference_events, _), (compiled, compiled_rows, compiled_events, integration) = results["python"], results["numba"]
                with self.subTest(phase=phase):
                    self.assertEqual(integration["kernel"], "numba")
                    self.assertIsNone(integration["fallback_step"])
                    self.assertEqual(reference_events, compiled_events)
                    self.assertEqual([(row["phase"], row["status"], row["step_id"]) for row in reference_rows], [(row["phase"], row["status"], row["step_id"]) for row in compiled_rows])
                    for left, right in zip(reference_rows, compiled_rows, strict=True):
                        np.testing.assert_allclose(left["relative_com_state"][:3], right["relative_com_state"][:3], rtol=0, atol=position_m)
                        np.testing.assert_allclose(left["relative_com_state"][3:], right["relative_com_state"][3:], rtol=0, atol=velocity_m_s)
                        np.testing.assert_allclose(left["body_to_inertial"], right["body_to_inertial"], rtol=0, atol=attitude)
                        np.testing.assert_allclose(left["actuators"]["thruster_fraction"], right["actuators"]["thruster_fraction"], rtol=0, atol=0)
                        self.assertEqual(left["actuators"]["plume_enabled"], right["actuators"]["plume_enabled"])
                        for key in ("mass_kg", "propellant_kg", "battery_energy_j"):
                            self.assertAlmostEqual(left["resources"][key], right["resources"][key], delta=relative * max(1.0, abs(left["resources"][key])))
                        for key in ("surface_clearance_bound_m", "relative_speed_m_s", "swept_origin_envelope_clearance_m"):
                            self.assertAlmostEqual(left["safety"][key], right["safety"][key], delta=relative * max(1.0, abs(left["safety"][key])))
                        self.assertEqual(
                            {key: left["safety"][key] for key in ("camera_sun_safe", "camera_target_center_in_frame", "camera_valid")},
                            {key: right["safety"][key] for key in ("camera_sun_safe", "camera_target_center_in_frame", "camera_valid")},
                        )
                        self.assertEqual(list(left["actuators"]), list(right["actuators"]))
                        self.assertEqual(list(left["safety"]), list(right["safety"]))
                    self.assertEqual(reference["phase"], compiled["phase"])


if __name__ == "__main__":
    unittest.main()
