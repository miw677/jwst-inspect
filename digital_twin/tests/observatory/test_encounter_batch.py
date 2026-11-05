"""Check interval batching, ordered integration and explicit backend provenance."""

import copy
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from test_encounter import ENGINEERING, STUDY, environment

from observatory.encounter import Encounter, EnvironmentInterval
from observatory.encounter_service import plain


class EncounterBatchTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())

    def test_batch_keeps_every_body_and_rotation_with_one_interpolation_call(self):
        left, right = environment(), environment(2.0)
        for row in (left, right):
            row["earth_harmonics"] = {
                "earth_state": list(row["target"]["state"]),
                "body_to_inertial": np.eye(3).tolist(),
            }
        right["target"]["body_to_inertial"] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        right["earth_harmonics"]["body_to_inertial"] = right["target"]["body_to_inertial"]
        epochs = [0.125, 0.5, 1.0, 1.625, 2.0]
        interval = EnvironmentInterval(left, right)
        expected = [plain(interval.at(et)) for et in epochs]
        interval.rotations = {key: Mock(wraps=value) for key, value in interval.rotations.items()}
        # This CPU API double tests batch structure; the retained CUDA replay proves device equivalence.
        transfer = Mock(side_effect=lambda value: value)
        cuda = SimpleNamespace(asarray=np.asarray, float64=np.float64, concatenate=np.concatenate, asnumpy=transfer)
        with patch.dict(sys.modules, {"cupy": cuda}), patch.dict(os.environ, {"SLURM_JOB_ID": "test-allocation"}):
            actual = interval.batch(epochs, "cuda")
        self.assertEqual(plain(actual), expected)
        self.assertEqual(transfer.call_count, 3)
        self.assertEqual(transfer.call_args_list[0].args[0].shape, (len(epochs), len(interval.a), 6))
        for rotation in interval.rotations.values():
            rotation.assert_called_once()
            self.assertEqual(len(rotation.call_args.args[0]), len(epochs))

    def test_scalar_is_explicit_and_cuda_does_not_fall_back_without_allocation(self):
        interval = EnvironmentInterval(environment(), environment(2.0))
        epochs = [0.5, 1.5]
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(plain(interval.batch(epochs, "scalar")), plain([interval.at(et) for et in epochs]))
            with self.assertRaisesRegex(RuntimeError, "Slurm allocation"):
                interval.batch(epochs)
            with self.assertRaisesRegex(ValueError, "backend"):
                interval.batch(epochs, "automatic")

    def test_configured_backend_is_retained_and_cannot_change_mid_encounter(self):
        with patch.dict(os.environ, {"OBS_ENCOUNTER_ENVIRONMENT_BACKEND": "scalar"}):
            core = Encounter(self.engineering, self.config, environment())
        with patch.dict(os.environ, {"OBS_ENCOUNTER_ENVIRONMENT_BACKEND": "cuda"}):
            result = core.advance(environment(0.02))
        self.assertEqual(result["source"]["environment_backend"], "scalar")
        checkpoint = plain({key: value for key, value in core.__dict__.items() if key not in ("interval_records", "earth_model")})
        with patch.dict(os.environ, {"OBS_ENCOUNTER_ENVIRONMENT_BACKEND": "cuda"}):
            with self.assertRaisesRegex(ValueError, "source or configuration identity changed"):
                Encounter.restore(checkpoint)
        with patch.dict(os.environ, {"OBS_ENCOUNTER_ENVIRONMENT_BACKEND": "scalar"}):
            restored = Encounter.restore(checkpoint)
        self.assertEqual(restored.state(), result)

    def test_mass_reuse_preserves_each_record_and_recomputes_changed_properties(self):
        with patch.dict(os.environ, {"OBS_ENCOUNTER_ENVIRONMENT_BACKEND": "scalar"}):
            core = Encounter(self.engineering, self.config, environment())
        original = core.mass_for_fuel
        before = core.fuel
        with patch.object(core, "mass_for_fuel", wraps=original) as calls:
            core.advance(environment(1.0))
        rows = copy.deepcopy(core.interval_records)
        changes = 0
        for row in rows:
            level = row["resources"]["propellant_kg"]
            changes += level != before
            self.assertEqual(row["resources"]["mass_kg"], original(level)["mass_kg"])
            before = level
        self.assertEqual(calls.call_count, 1 + 2 * changes)
        self.assertLess(calls.call_count, 3 * len(rows))
        self.assertEqual(core.mass, original(core.fuel))
        self.assertEqual(len(rows), int(np.ceil(1.0 / min(core.p["integration_step_s"], core.engineering["propulsion"]["minimum_on_time_s"]))))
        self.assertEqual([row["step_id"] for row in rows], list(range(1, len(rows) + 1)))


if __name__ == "__main__":
    unittest.main()
