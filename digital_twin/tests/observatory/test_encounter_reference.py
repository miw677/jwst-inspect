"""Check independent trajectory equations, applied-input boundaries and resumable evidence."""

import copy  # noqa: F401  names reached through exec namespaces built from globals()
import json
import os
import tempfile
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_encounter import ENGINEERING, STUDY, environment

from observatory.common import atomic_json, sha256
from observatory.encounter import Encounter
from observatory.encounter_reference import (
    IndependentEncounterRHS,
    ReferenceEnvironment,
    compare_trajectory_references,
    direct_tidal_gravity,
    integrate_midpoint_interval,
    integrate_reference_interval,
    project_reference_limits,
    recorded_samples,
    reference_controls,
    reference_samples,
    reference_state,
    run_trajectory_reference,
    sample_residuals,  # noqa: F401  names reached through exec namespaces built from globals()
    source_definitions,
    trajectory_core,
    validate_cached_endpoint,
    validate_reference_grid,
)
from observatory.encounter_service import EncounterService, plain
from observatory.encounter_validation import audit_trial


class ReferenceEquationTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        self.core = Encounter(self.engineering, self.config, environment())
        self.model = IndependentEncounterRHS(self.engineering, self.core.p, ReferenceEnvironment(environment(), environment(1.0)), self.core.stores)

    def test_source_equivalence_keeps_duplicate_method_names_class_qualified(self):
        original = "class Encounter:\n def __init__(self):return 1\nclass Other:\n def __init__(self):return 2\n"
        changed = original.replace("return 1", "return 3")
        left = source_definitions(original)
        right = source_definitions(changed)
        self.assertNotEqual(left["Encounter.__init__"], right["Encounter.__init__"])
        self.assertEqual(left["Other.__init__"], right["Other.__init__"])
        self.assertNotIn("__init__", left)

    def test_newton_difference_matches_decimal_and_zero_offset(self):
        with localcontext() as context:
            context.prec = 60
            distance = Decimal(10000)
            offset = Decimal(10)
            gm = Decimal("1e10")
            expected = float(gm / (distance - offset) ** 2 - gm / distance**2)
        result = direct_tidal_gravity([10.0, 0.0, 0.0], [[10000.0, 0.0, 0.0]], [1e10])
        np.testing.assert_allclose(result, [expected, 0.0, 0.0], rtol=1e-14, atol=0.0)
        np.testing.assert_array_equal(direct_tidal_gravity([0.0, 0.0, 0.0], [[10000.0, 0.0, 0.0]], [1e10]), np.zeros(3))

    def test_full_variable_mass_tensor_and_analytic_derivative(self):
        fuel = self.engineering["propulsion"]["initial_propellant_kg"]
        mass, center, inertia, derivative = self.model.mass_properties(fuel)
        actual = self.core.mass_for_fuel(fuel)
        self.assertAlmostEqual(mass, actual["mass_kg"])
        np.testing.assert_allclose(center, actual["center_of_mass_body_m"], atol=1e-15)
        np.testing.assert_allclose(inertia, actual["inertia_com_body_kg_m2"], atol=1e-13)
        delta = 1e-4
        numerical = (
            np.asarray(self.core.mass_for_fuel(fuel + delta)["inertia_com_body_kg_m2"])
            - np.asarray(self.core.mass_for_fuel(fuel - delta)["inertia_com_body_kg_m2"])
        ) / (2 * delta)
        np.testing.assert_allclose(derivative, numerical, rtol=1e-8, atol=1e-10)

    def test_reference_grid_preserves_source_epoch_arithmetic(self):
        left = {"et": 1e9}
        right = {"et": 1e9 + 1}
        rows = [{"et": left["et"] + (i + 1) / 100} for i in range(100)]
        validate_reference_grid(left, right, rows)
        rows[20]["et"] = np.nextafter(rows[20]["et"], np.inf)
        with self.assertRaisesRegex(ValueError, "uniform grid"):
            validate_reference_grid(left, right, rows)

    def test_reference_cannot_change_source_exhaust_gravity(self):
        with patch.dict(os.environ, {"OBS_ENCOUNTER_AUDIT_STANDARD_GRAVITY_M_S2": "10"}):
            with self.assertRaisesRegex(ValueError, "retained exhaust gravity"):
                IndependentEncounterRHS(self.engineering, self.core.p, ReferenceEnvironment(environment(), environment(1.0)))

    def test_quaternion_convention_and_nozzle_mass_flow(self):
        state = reference_state(self.core.state())
        state[6:10] = [0.0, 0.0, 0.0, 1.0]
        state[10:13] = [0.001, 0.002, 0.003]
        self.model.fractions[0] = 1.0
        rate = self.model(0.0, state)
        np.testing.assert_allclose(rate[6:10], [0.0005, 0.001, 0.0015, 0.0], rtol=0, atol=0)
        self.assertAlmostEqual(rate[13], -self.model.thrust / self.model.exhaust)
        self.assertTrue(np.isfinite(rate).all())
        self.assertNotEqual(float(np.linalg.norm(rate[10:13])), 0.0)

    def test_discontinuous_applied_inputs_have_exact_boundaries_without_reseeding(self):
        class ConstantInput:
            environment = SimpleNamespace(duration=0.5)
            capacity = 2.0
            evaluations = 0
            fractions = np.zeros(3)

            def __call__(self, t, state):
                self.evaluations += 1
                rate = np.zeros(15)
                rate[:3] = state[3:6]
                rate[3:6] = self.fractions
                return rate

        rows = [{"actuators": {"thruster_fraction": fraction}} for fraction in [[1.0, 0.0, 0.0]] * 3 + [[0.0, 1.0, 0.0]] * 2]
        initial = np.zeros(15)
        initial[9] = 1
        initial[13:] = 1.0
        final, samples, work = integrate_reference_interval(ConstantInput(), initial, rows, reference_controls())
        np.testing.assert_allclose(final[:6], [0.105, 0.02, 0.0, 0.3, 0.2, 0.0], atol=1e-12)
        self.assertEqual(work["constant_input_segments"], 2)
        self.assertEqual(work["original_input_intervals"], 5)
        np.testing.assert_array_equal(initial[:6], np.zeros(6))
        self.assertEqual(samples.shape, (5, 20))

    def test_current_midpoint_reproduction_keeps_exact_applied_history(self):
        self.core.next_control = 2.0
        stored = plain({key: value for key, value in self.core.__dict__.items() if key != "earth_model"})
        self.core.advance(environment(1.0))
        receipt = {"environment": environment(1.0), "physics_steps": self.core.interval_records}
        candidate = trajectory_core({"core": stored}, 1, 1.0)
        actual, work = integrate_midpoint_interval(candidate, receipt, 1)
        expected = recorded_samples(self.core.interval_records)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        self.assertEqual(work["original_input_intervals"], len(expected))
        checkpoint = plain({key: value for key, value in candidate.__dict__.items() if key not in ("earth_model", "interval_records")})
        restored = Encounter.restore(checkpoint)
        np.testing.assert_array_equal(restored.relative, candidate.relative)


class ReferenceEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.engineering = json.loads(ENGINEERING.read_text())
        self.config = json.loads((STUDY / "config/observatory/encounter_jwst.json").read_text())
        self.acceptance = Path(os.environ.get("OBS_ENCOUNTER_ACCEPTANCE_SOURCE", "/data/shared/docs/project_alignment.md"))

    def fixture(self, directory):
        trial = directory / "trial"
        trial.mkdir()
        service = EncounterService(self.engineering, self.config, trial / "intervals")
        try:
            initial = service.initialize(environment()).result()
            final = service.request_advance(environment(1.0)).result()
            final = service.request_advance(environment(2.0)).result()
        finally:
            service.close().result()
        atomic_json(
            trial / "inputs.json",
            {
                "configuration": self.config,
                "source": {
                    str(STUDY / "src/observatory" / name): sha256(STUDY / "src/observatory" / name)
                    for name in ("encounter.py", "veritas_mass.py", "harmonics.py")
                },
            },
        )
        atomic_json(trial / "result.json", {"initial": initial, "final": final})
        audit_trial(trial, directory / "audit")
        return trial, directory / "audit/result.json"

    def test_source_bound_continuous_reference_resumes_and_rejects_changed_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            root = Path(folder)
            trial, audit = self.fixture(root)
            out = root / "reference"
            first = run_trajectory_reference(trial, audit, self.acceptance, out)
            self.assertEqual(first["status"], "comparison_completed")
            self.assertEqual(first["sample_count"], 200)
            self.assertIsNone(first["project_limits"]["integration_sub_budget"])
            with patch("observatory.encounter_reference.integrate_reference_interval", side_effect=AssertionError("finished interval recomputed")):
                second = run_trajectory_reference(trial, audit, self.acceptance, out)
            self.assertEqual(second["cached_intervals"], 2)
            self.assertEqual(second["metrics_against_original_midpoint"], first["metrics_against_original_midpoint"])
            chunk = Path(second["intervals"][-1]["path"])
            value = json.loads(chunk.read_text())
            value["reference_state"][0] += 1.0
            atomic_json(chunk, value)
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                run_trajectory_reference(trial, audit, self.acceptance, out)

    def test_midpoint_refinement_resume_preserves_its_propagated_state(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            root = Path(folder)
            trial, audit = self.fixture(root)
            out = root / "midpoint"
            first = run_trajectory_reference(trial, audit, self.acceptance, out, mode="midpoint", divisor=2)
            self.assertEqual(first["sample_count"], 200)
            with patch("observatory.encounter_reference.integrate_midpoint_interval", side_effect=AssertionError("finished interval recomputed")):
                second = run_trajectory_reference(trial, audit, self.acceptance, out, mode="midpoint", divisor=2)
            self.assertEqual(second["cached_intervals"], 2)
            with self.assertRaisesRegex(ValueError, "resume identity"):
                run_trajectory_reference(trial, audit, self.acceptance, out, mode="midpoint", divisor=4)

    def test_manifest_parameters_must_match_the_accepted_initial_physics(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            root = Path(folder)
            trial, audit = self.fixture(root)
            inputs = json.loads((trial / "inputs.json").read_text())
            inputs["configuration"]["parameters"]["srp_reflectivity"] *= 2
            atomic_json(trial / "inputs.json", inputs)
            retained = json.loads(audit.read_text())
            retained["input_sha256"] = sha256(trial / "inputs.json")
            atomic_json(audit, retained)
            with self.assertRaisesRegex(ValueError, "accepted initial checkpoint"):
                run_trajectory_reference(trial, audit, self.acceptance, root / "refused")

    def test_interrupted_reference_keeps_the_last_accepted_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            root = Path(folder)
            trial, audit = self.fixture(root)
            out = root / "interrupted"
            calls = 0

            def interrupt_second(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InterruptedError("fixture interruption")
                return integrate_reference_interval(*args, **kwargs)

            with patch("observatory.encounter_reference.integrate_reference_interval", side_effect=interrupt_second):
                with self.assertRaises(InterruptedError):
                    run_trajectory_reference(trial, audit, self.acceptance, out)
            before = json.loads((out / "progress.json").read_text())
            self.assertEqual(before["completed_intervals"], 1)
            resumed = run_trajectory_reference(trial, audit, self.acceptance, out)
            self.assertEqual(resumed["cached_intervals"], 1)
            fresh = run_trajectory_reference(trial, audit, self.acceptance, root / "fresh")
            self.assertEqual(resumed["metrics_against_original_midpoint"], fresh["metrics_against_original_midpoint"])

    def test_matched_continuous_levels_compare_and_reject_changed_grids(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("OBS_ENCOUNTER_TEST_ROOT")) as folder:
            root = Path(folder)
            trial, audit = self.fixture(root)
            reference = root / "independent"
            run_trajectory_reference(trial, audit, self.acceptance, reference)
            candidates = []
            for divisor in (1, 2):
                path = root / f"midpoint_{divisor}"
                run_trajectory_reference(trial, audit, self.acceptance, path, mode="midpoint", divisor=divisor)
                candidates.append(path)
            result = compare_trajectory_references(reference, candidates, root / "comparison")
            self.assertEqual(result["status"], "compared")
            self.assertIsNone(result["project_limits"]["integration_sub_budget"])
            self.assertTrue(result["observed_p95_orders"])
            self.assertTrue((root / "comparison/metrics.csv").is_file())
            manifest = json.loads((candidates[0] / "inputs.json").read_text())
            manifest["pilot"] = True
            atomic_json(candidates[0] / "inputs.json", manifest)
            with self.assertRaisesRegex(ValueError, "full-horizon"):
                compare_trajectory_references(reference, candidates, root / "rejected")

    def test_checkpoint_endpoint_rejects_a_recomputed_hash_over_wrong_state(self):
        core = Encounter(self.engineering, self.config, environment())
        state = reference_state(core.state())
        sample = reference_samples(state[None, :])
        record = {"reference_state": state.tolist()}
        validate_cached_endpoint(record, sample, "independent")
        record["reference_state"][0] += 1.0
        with self.assertRaisesRegex(ValueError, "sample endpoint"):
            validate_cached_endpoint(record, sample, "independent")

    def test_unknown_acceptance_and_nonfinite_numerics_are_rejected(self):
        with self.assertRaises(ValueError):
            project_reference_limits("missing published dynamics target")
        with patch.dict(os.environ, {"OBS_ENCOUNTER_REFERENCE_RTOL": "nan"}):
            with self.assertRaises(ValueError):
                reference_controls()


if __name__ == "__main__":
    unittest.main()
