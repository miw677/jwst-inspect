"""Check conditional propagation, checkpoint identity, and retained Roman source boundaries."""

import json
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from observatory.design_paths import (
    ConditionalPrediction,
    ControlledDesign,
    FiniteBurnTarget,
    FiniteStationkeeping,
    boundary_seed,
    calendar_horizon,
    finite_burn,
    prediction_output_lease,
    propulsion_resources,
    validated_arrival,
    validated_insertion,
)
from observatory.dynamics import Propagator
from observatory.ephemeris import Reference


class ConditionalNumerics(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(ConditionalPrediction)
        self.model.coefficient = 0.0
        self.model.acceleration = lambda et, p, c: -p / np.linalg.norm(p, axis=1)[:, None] ** 3
        self.scenarios = [{"name": "analytic", "delta_coefficient": 0.0}]
        self.initial = np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        self.knobs = {
            "OBS_POSITION_ATOL_M": "1e-12",
            "OBS_VELOCITY_ATOL_M_S": "1e-12",
            "OBS_INTEGRATOR_MAX_STEP_S": ".05",
            "OBS_ROMAN_CHECKPOINT_S": "3.141592653589793",
        }

    def test_circular_orbit_and_resume(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, self.knobs):
            times = np.linspace(0, 2 * np.pi, 65)
            states, _ = self.model.integrate(0, self.initial, times, self.scenarios, directory)
            expected = np.column_stack((np.cos(times), np.sin(times), np.zeros(len(times))))
            self.assertLess(float(np.max(np.linalg.norm(states[:, 0, :3] - expected, axis=1))), 1e-9)
            self.assertLess(float(np.max(np.abs(np.linalg.norm(states[:, 0, :3], axis=1) - 1))), 1e-9)
            cached, receipt = self.model.integrate(0, self.initial, times, self.scenarios, directory)
            np.testing.assert_array_equal(cached, states)
            self.assertEqual(receipt["evaluations_this_run"], 0)
            changed = self.initial.copy()
            changed[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "initial state"):
                self.model.integrate(0, changed, times, self.scenarios, directory)

    def test_checkpoint_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, self.knobs):
            times = np.array([0.0, 0.1])
            self.model.integrate(0, self.initial, times, self.scenarios, directory)
            path = next(Path(directory).glob("*.npz"))
            path.write_bytes(path.read_bytes() + b"corrupted")
            with self.assertRaisesRegex(ValueError, "changed"):
                self.model.integrate(0, self.initial, times, self.scenarios, directory)

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            for epochs in ([0.0], [0.0, 0.0], [0.0, float("nan")]):
                with self.assertRaises(ValueError):
                    self.model.integrate(0, self.initial, epochs, self.scenarios, directory)

    def test_output_lease_and_scheduler_task_count(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"SLURM_NTASKS": "1"}):
            root = Path(directory)
            out = root / "outputs/prediction"
            with prediction_output_lease(root, out):
                with self.assertRaisesRegex(RuntimeError, "another process"):
                    with prediction_output_lease(root, out):
                        pass
            with prediction_output_lease(root, out):
                pass
            with patch.dict(os.environ, {"SLURM_NTASKS": "2"}), self.assertRaisesRegex(RuntimeError, "--ntasks=1"):
                with prediction_output_lease(root, out):
                    pass
            with self.assertRaisesRegex(ValueError, "private attempt"):
                with prediction_output_lease(root, root / "outside"):
                    pass

    def test_moving_origin_preserves_absolute_orbit(self):
        translation = np.array([1e11, -2e11, 3e11])
        velocity = np.array([30000.0, -40000.0, 10000.0])
        self.model.acceleration = lambda et, p, c: -(p - translation - velocity * et)
        initial = self.initial.copy() * 1e8
        initial[:, :3] += translation
        initial[:, 3:] += velocity
        parameters = {**self.knobs, "OBS_POSITION_ATOL_M": "1e-4", "OBS_VELOCITY_ATOL_M_S": "1e-4"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, parameters):
            times = np.linspace(0, 2 * np.pi, 65)
            states, _ = self.model.integrate(0, initial, times, self.scenarios, directory)
            relative = states[:, 0, :3] - translation - velocity[None, :] * times[:, None]
            expected = 1e8 * np.c_[np.cos(times), np.sin(times), np.zeros(len(times))]
            self.assertLess(float(np.linalg.norm(relative - expected, axis=1).max()), 0.01)

    def test_plane_event_is_root_solved_and_cache_checked(self):
        self.model.acceleration = lambda et, p, c: -p
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, self.knobs):
            design = ControlledDesign(self.model, {}, directory)
            design.basis = lambda t: (np.eye(3), np.zeros(6))
            initial = np.array([1.0, -1.0, 0.0, 0.0, 1.0, 0.0])
            times, states, record = design.arc(0, initial, 2, 1)
            self.assertAlmostEqual(times[-1], np.pi / 4, places=10)
            self.assertLess(abs(states[-1, 1]), 1e-10)
            np.testing.assert_allclose(states[-1], [np.sqrt(0.5), 0, 0, -np.sqrt(0.5), np.sqrt(2), 0], atol=1e-10)
            again, values, _ = design.arc(0, initial, 2, 1)
            np.testing.assert_array_equal(values, states)
            path = Path(record["path"])
            path.write_bytes(path.read_bytes() + b"corrupt")
            with self.assertRaisesRegex(ValueError, "cache changed"):
                design.arc(0, initial, 2, 1)

    def test_controlled_arc_recomputes_after_numerical_refinement(self):
        self.model.acceleration = lambda et, p, c: -p
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, self.knobs):
            design = ControlledDesign(self.model, {}, directory)
            initial = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            _, _, first = design.arc(0, initial, 1)
            with patch.dict(os.environ, {"OBS_INTEGRATOR_MAX_STEP_S": ".025"}):
                _, _, refined = design.arc(0, initial, 1)
            self.assertNotEqual(first["path"], refined["path"])
            self.assertGreater(refined["evaluations"], first["evaluations"])

    def test_insertion_corrector_solves_coupled_velocities(self):
        with tempfile.TemporaryDirectory() as directory:
            design = ControlledDesign(self.model, {"historical_constraints": {"loi_budget_m_s": 22.0}}, directory)
            design.basis = lambda t: (np.eye(3), np.zeros(6))
            design.rotating_state = lambda t, state: state
            design.libration_state = design.rotating_state

            def crossing(et, state):
                final = state.copy()
                final[3] = state[3] + 2 * state[4]
                final[5] = state[4] - 3
                return np.array([et, et + 1]), np.array([state, final]), {}

            design.crossing = crossing
            state = np.array([1.0, 0.0, 1.0, 6.0, 0.0, 10.0])
            before = state.copy()
            result = design.insertion(0, state)
            self.assertEqual(result["status"], "passed")
            np.testing.assert_allclose(result["delta_inertial_m_s"], [-12, 3, -5], atol=1e-6)
            np.testing.assert_array_equal(state, before)

    def test_controlled_arc_resumes_completed_chunks(self):
        from scipy.integrate import solve_ivp

        self.model.acceleration = lambda et, p, c: -p
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {**self.knobs, "OBS_ROMAN_CHECKPOINT_S": ".25"}):
            design = ControlledDesign(self.model, {}, directory)
            initial = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            calls = []

            def interrupted(*args, **kwargs):
                calls.append(args[1])
                if len(calls) == 2:
                    raise RuntimeError("deliberate interrupted chunk")
                return solve_ivp(*args, **kwargs)

            with patch("scipy.integrate.solve_ivp", side_effect=interrupted), self.assertRaisesRegex(RuntimeError, "deliberate"):
                design.arc(0, initial, 1)
            checkpoint = next(Path(directory).glob("arcs/*/checkpoint.json"))
            self.assertEqual(json.loads(checkpoint.read_text())["completed_et"], 0.25)
            with patch("scipy.integrate.solve_ivp", wraps=solve_ivp) as resumed:
                epochs, states, _ = design.arc(0, initial, 1)
            self.assertEqual(resumed.call_args_list[0].args[1][0], 0.25)
            self.assertEqual(epochs[-1], 1.0)
            np.testing.assert_allclose(states[-1], [np.cos(1), np.sin(1), 0, -np.sin(1), np.cos(1), 0], atol=1e-10)

    def test_controlled_partial_checkpoint_corruption_is_rejected(self):
        from scipy.integrate import solve_ivp

        self.model.acceleration = lambda et, p, c: -p
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {**self.knobs, "OBS_ROMAN_CHECKPOINT_S": ".25"}):
            design = ControlledDesign(self.model, {}, directory)
            initial = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            calls = []

            def interrupted(*args, **kwargs):
                calls.append(args[1])
                if len(calls) == 2:
                    raise RuntimeError("interrupted")
                return solve_ivp(*args, **kwargs)

            with patch("scipy.integrate.solve_ivp", side_effect=interrupted), self.assertRaises(RuntimeError):
                design.arc(0, initial, 1)
            checkpoint = next(Path(directory).glob("arcs/*/checkpoint.json"))
            data = Path(json.loads(checkpoint.read_text())["path"])
            data.write_bytes(data.read_bytes() + b"corruption")
            with self.assertRaisesRegex(ValueError, "checkpoint identity changed"):
                design.arc(0, initial, 1)

    def test_independent_event_skips_initial_zero_or_near_section(self):
        import importlib.util

        from scipy.integrate import solve_ivp

        path = Path(__file__).resolve().parents[2] / "src/observatory/cli/validate/validate_design_trajectories.py"
        spec = importlib.util.spec_from_file_location("observatory_design_validator_test", path)
        validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validator)
        for position, velocity in ((0.0, 1.0), (0.0, -1.0), (0.0001, 1.0), (-0.0001, -1.0), (0.0001, -1.0), (-0.0001, 1.0)):

            def plane(t, state):
                return state[0]

            plane.direction = validator.independent_crossing_direction(position, velocity, 0.001)
            plane.terminal = True
            solution = solve_ivp(lambda t, state: [state[1], -state[0]], (0.0, 2 * np.pi), [position, velocity], rtol=1e-12, atol=1e-13, events=plane)
            self.assertEqual(len(solution.t_events[0]), 1)
            self.assertAlmostEqual(float(solution.t_events[0][0]), np.pi - np.arctan(position / velocity), places=9)
        with self.assertRaisesRegex(ValueError, "tangential"):
            validator.independent_crossing_direction(0.0, 0.0, 0.001)


@unittest.skipUnless(os.environ.get("OBS_TEST_ATTEMPT"), "retained source fixture requires OBS_TEST_ATTEMPT")
class RomanSourceFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["OBS_TEST_ATTEMPT"])
        cls.ref = Reference(cls.root, json.loads((cls.root / "outputs/config.json").read_text()))
        cls.configuration = json.loads((Path(__file__).resolve().parents[2] / "config/observatory/design_trajectories.json").read_text())["prediction"]
        cls.model = ConditionalPrediction(cls.ref, cls.root, cls.configuration)

    def test_exact_last_source_state_and_boundary(self):
        m = self.model
        sun = self.ref.states(m.seed_et)[0][m.sun]
        np.testing.assert_array_equal(m.seed, m.raw[-1, 1:] * 1000.0 + sun)
        with self.assertRaisesRegex(ValueError, "cover"):
            m.reference_state(np.nextafter(m.seed_et, np.inf))

    @unittest.skipUnless(os.environ.get("OBS_TEST_BOUNDARY_RECEIPT"), "exact source-boundary fixture requires OBS_TEST_BOUNDARY_RECEIPT")
    def test_downloaded_boundary_uses_exact_six_state_and_ssb_origin(self):
        path = Path(os.environ["OBS_TEST_BOUNDARY_RECEIPT"])
        record = json.loads(path.read_text())
        et, state, receipt = boundary_seed(self.ref, "Roman", path)
        expected = np.array(record["state_heliocentric_eclipj2000_m_m_s"]) + self.ref.states(et)[0][self.ref.indices["Sun"]]
        np.testing.assert_array_equal(state, expected)
        self.assertEqual(et, record["clock"]["et_tdb_s"])
        self.assertEqual(receipt["solver_origin"], "SSB")
        self.assertGreater(et, self.model.seed_et)

    @unittest.skipUnless(os.environ.get("OBS_TEST_BOUNDARY_RECEIPT"), "exact source-boundary fixture requires OBS_TEST_BOUNDARY_RECEIPT")
    def test_downloaded_boundary_rejects_convention_state_and_source_changes(self):
        record = json.loads(Path(os.environ["OBS_TEST_BOUNDARY_RECEIPT"]).read_text())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "boundary.json"
            for key, value in (("body", "JWST"), ("origin", "SSB"), ("frame", "J2000"), ("time_scale", "UTC")):
                altered = {**record, key: value}
                output.write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, "convention differs"):
                    boundary_seed(self.ref, "Roman", output)
            altered = json.loads(json.dumps(record))
            altered["state_heliocentric_eclipj2000_m_m_s"][0] += 1
            output.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "six-state differs"):
                boundary_seed(self.ref, "Roman", output)
            altered = json.loads(json.dumps(record))
            altered["source"]["sha256"] = "changed"
            output.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "source changed"):
                boundary_seed(self.ref, "Roman", output)

    def test_declared_launch_epoch_is_spice_compatible(self):
        config = json.loads((Path(__file__).resolve().parents[2] / "config/observatory/design_trajectories.json").read_text())["controlled"]
        epoch = self.ref.epoch(config["launch_utc"])
        self.assertLess(epoch, self.model.times[0])
        self.assertEqual(self.ref.clock(epoch)["utc"][:19], config["launch_utc"])

    @unittest.skipUnless(
        os.environ.get("OBS_TEST_INSERTION_FEASIBILITY") and os.environ.get("OBS_TEST_INSERTION_INDEPENDENT"),
        "validated insertion fixture requires both receipt paths",
    )
    def test_stationkeeping_rejects_a_changed_gravity_expansion(self):
        from observatory.design_paths import prepare_stationkeeping

        config = json.loads((Path(__file__).resolve().parents[2] / "config/observatory/design_trajectories.json").read_text())["controlled"]
        feasible = Path(os.environ["OBS_TEST_INSERTION_FEASIBILITY"])
        independent = Path(os.environ["OBS_TEST_INSERTION_INDEPENDENT"])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"OBS_EARTH_GRAVITY_DEGREE": str(self.model.harmonics.degree + 1)}),
            self.assertRaisesRegex(ValueError, "resolved gravity expansion"),
        ):
            prepare_stationkeeping(self.root, self.ref, config, Path(directory), feasible, independent)

    @unittest.skipUnless(
        os.environ.get("OBS_TEST_INSERTION_FEASIBILITY") and os.environ.get("OBS_TEST_INSERTION_INDEPENDENT"),
        "validated insertion fixture requires both receipt paths",
    )
    def test_stationkeeping_entry_preserves_the_sourced_calendar_horizon(self):
        import spiceypy as spice

        from observatory.design_paths import prepare_stationkeeping

        config = json.loads((Path(__file__).resolve().parents[2] / "config/observatory/design_trajectories.json").read_text())["controlled"]
        feasible = Path(os.environ["OBS_TEST_INSERTION_FEASIBILITY"])
        independent = Path(os.environ["OBS_TEST_INSERTION_INDEPENDENT"])
        with tempfile.TemporaryDirectory() as directory, patch.object(FiniteStationkeeping, "run", side_effect=lambda identity: identity):
            result = prepare_stationkeeping(self.root, self.ref, config, Path(directory), feasible, independent)
            self.assertEqual(result["horizon_calendar_years"], config["stationkeeping"]["mission_horizon_calendar_years"])
            self.assertEqual(spice.et2utc(result["end_et"], "ISOC", 6), result["end_utc"])
            self.assertGreater(result["end_et"] - result["start_et"], 365 * 86400 * result["horizon_calendar_years"])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"OBS_ROMAN_STATIONKEEPING_YEARS": "1"}),
            self.assertRaisesRegex(ValueError, "cannot shorten"),
        ):
            prepare_stationkeeping(self.root, self.ref, config, Path(directory), feasible, independent)

    @unittest.skipUnless(
        os.environ.get("OBS_TEST_STATIONKEEPING_PREFIX"), "retained unsuccessful stationkeeping fixture requires OBS_TEST_STATIONKEEPING_PREFIX"
    )
    def test_retained_stationkeeping_prefix_requires_matching_propagation(self):
        import copy

        from observatory.design_paths import prepare_stationkeeping, propagation_implementation

        parent = Path(os.environ["OBS_TEST_STATIONKEEPING_PREFIX"])
        old = json.loads(parent.read_text())
        config = json.loads((Path(__file__).resolve().parents[2] / "config/observatory/design_trajectories.json").read_text())["controlled"]
        feasible = Path(os.environ["OBS_TEST_INSERTION_FEASIBILITY"])
        independent = Path(os.environ["OBS_TEST_INSERTION_INDEPENDENT"])
        with tempfile.TemporaryDirectory() as directory, patch.object(FiniteStationkeeping, "run", side_effect=lambda identity: identity):
            source = next(Path(path) for path in old["identity"]["force_identity"]["files"] if Path(path).name == "design_paths.py")
            current = Path(__file__).resolve().parents[2] / "src/observatory/design_paths.py"
            if propagation_implementation(source) != propagation_implementation(current):
                out = Path(directory) / "changed"
                with self.assertRaisesRegex(ValueError, "prefix propagation implementation changed"):
                    prepare_stationkeeping(self.root, self.ref, config, out, feasible, independent, parent)
                self.assertFalse((out / "checkpoint.json").exists())
                return
            out = Path(directory) / "valid"
            identity = prepare_stationkeeping(self.root, self.ref, config, out, feasible, independent, parent)
            checkpoint = json.loads((out / "checkpoint.json").read_text())
            self.assertEqual(len(checkpoint["actions"]), len(old["actions"]))
            self.assertEqual(len(checkpoint["arcs"]), len(old["arcs"]) - 1)
            self.assertEqual(checkpoint["state"], old["actions"][-1]["state_after"])
            self.assertEqual(checkpoint["completed_et"], old["actions"][-1]["et"])
            self.assertEqual(checkpoint["vehicle"], old["identity"]["vehicle"])
            self.assertEqual(checkpoint["opportunity"], len(old["actions"]) + 1)
            self.assertEqual(identity["end_et"], old["identity"]["end_et"])
            for field in ("runtime", "force", "cadence", "state", "past_correction"):
                changed = copy.deepcopy(old)
                if field == "runtime":
                    changed["identity"]["scipy"] = "changed"
                elif field == "force":
                    changed["identity"]["force_identity"]["gravity_fast_degree"] += 1
                elif field == "cadence":
                    changed["identity"]["numerical_environment"]["OBS_ROMAN_STATIONKEEPING_CADENCE_DAYS"] = "27"
                elif field == "state":
                    changed["actions"][0]["state_after"][0] += 1.0
                else:
                    changed["actions"][0]["correction"] = {}
                altered = Path(directory) / (field + ".json")
                altered.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    prepare_stationkeeping(self.root, self.ref, config, Path(directory) / field, feasible, independent, altered)

    def test_rotating_velocity_matches_independent_position_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            design = ControlledDesign(self.model, {}, directory)
            et = self.model.seed_et
            state = self.model.seed
            interval = 10.0
            values = []
            for offset in (-interval, interval):
                basis, earth = design.basis(et + offset)
                values.append(basis @ (state[:3] + state[3:] * offset - earth[:3]))
            numerical = (values[1] - values[0]) / (2 * interval)
            np.testing.assert_allclose(design.rotating_state(et, state)[3:], numerical, rtol=0, atol=1e-5)

    def test_l2_origin_velocity_matches_position_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            design = ControlledDesign(self.model, {}, directory)
            et = self.model.seed_et
            state = self.model.seed
            interval = 10.0
            values = []
            for offset in (-interval, interval):
                moved = state.copy()
                moved[:3] += state[3:] * offset
                values.append(design.libration_state(et + offset, moved)[:3])
            np.testing.assert_allclose(design.libration_state(et, state)[3:], (values[1] - values[0]) / (2 * interval), rtol=0, atol=1e-5)

    def test_nominal_matches_existing_force_owner(self):
        m = self.model
        propagator = Propagator(self.ref, self.root, None, load_maneuvers=False)
        try:
            for et in (float(m.times[-1]), float(m.times[-25])):
                states, active = self.ref.states(et)
                states[m.index] = m.reference_state(et)
                active[m.index] = True
                expected = propagator.acceleration(states[:, :3], active, et)[m.index]
                actual = m.acceleration(et, states[m.index : m.index + 1, :3], np.array([m.coefficient]))[0]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-17)
        finally:
            propagator.pool.shutdown()

    def test_scenarios_do_not_imply_covariance_or_maneuvers(self):
        scenarios = self.model.scenarios()
        self.assertEqual(len(scenarios), 15)
        for negative, positive in zip(scenarios[1::2], scenarios[2::2], strict=False):
            np.testing.assert_array_equal(negative["delta_state"], -np.array(positive["delta_state"]))
            self.assertEqual(negative["delta_coefficient"], -positive["delta_coefficient"])
        self.assertIn("not confidence", self.configuration["uncertainty"])
        self.assertIn("No future maneuvers", self.configuration["future_maneuvers"])


class FiniteBurnNumerics(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(ConditionalPrediction)
        self.model.coefficient = 0.0
        self.model.acceleration = lambda et, p, c: np.zeros_like(p)
        self.vehicle = {
            "dry_mass_kg": 60.0,
            "initial_mass_kg": 100.0,
            "propellant_capacity_kg": 40.0,
            "reserve_kg": 5.0,
            "standard_gravity_m_s2": 9.80665,
            "active_engine_count": 2,
            "available_engine_count": 8,
            "engine_thrust_range_n": [10.0, 34.0],
            "specific_impulse_range_s": [228.0, 235.0],
            "single_firing_limit_s": 4000.0,
            "engine_total_impulse_n_s": 561388.0,
        }
        self.command = {"duration_s": 100.0, "thrust_n": 44.0, "specific_impulse_s": 231.5, "direction_eclipj2000": [1.0, 0.0, 0.0]}
        self.identity = {"analytic": "vacuum constant thrust"}
        self.initial = np.zeros(6)

    def test_cumulative_engine_life_and_mass_cannot_reset_between_arcs(self):
        first = propulsion_resources(self.vehicle, self.command)
        vehicle = {**self.vehicle, "initial_mass_kg": first["remaining_mass_kg"]}
        second = propulsion_resources(vehicle, self.command, first)
        self.assertEqual(second["engine_on_time_s"], 200.0)
        self.assertEqual(second["engine_firings"], 2)
        self.assertEqual(second["engine_impulse_n_s"], 4400.0)
        self.assertAlmostEqual(second["propellant_used_kg"], 2 * first["propellant_used_kg"])
        with self.assertRaisesRegex(ValueError, "current mass"):
            propulsion_resources(self.vehicle, self.command, first)
        for key, value in (("engine_total_impulse_n_s", 4300.0), ("engine_total_on_time_s", 199.0), ("engine_firing_count_limit", 1)):
            with self.assertRaisesRegex(ValueError, "cumulative propulsion limit"):
                propulsion_resources({**vehicle, key: value}, self.command, first)
        with self.assertRaisesRegex(ValueError, "fixed engine bank"):
            propulsion_resources({**vehicle, "active_engine_count": 1}, self.command, first)

    def test_finite_burn_commits_cumulative_consumption_and_rejects_repeated_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            times, states, first = finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity)
            vehicle = {**self.vehicle, "initial_mass_kg": float(states[-1, 6]), "resource_history": first["resource_history"], "engine_total_on_time_s": 199.0}
            with (
                patch("scipy.integrate.solve_ivp", side_effect=AssertionError("resource rejection must precede integration")),
                self.assertRaisesRegex(ValueError, "cumulative propulsion limit"),
            ):
                finite_burn(self.model, float(times[-1]), states[-1, :6], vehicle, self.command, directory, self.identity)

    def test_stationkeeping_does_not_impose_arrival_vertical_constraint_off_section(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            target.vertical_limit = None
            target.evaluate_vector = lambda vector: {
                "identity": {"command": target.vector_command(vector)},
                "residual_m_s": [0.0, 0.0],
                "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 500.0],
            }
            self.assertEqual(target.feasible_seed()["status"], "passed")

    def test_remaining_engine_life_limits_target_duration(self):
        history = propulsion_resources(self.vehicle, self.command)
        vehicle = {**self.vehicle, "initial_mass_kg": history["remaining_mass_kg"], "resource_history": history, "engine_total_on_time_s": 110.0}
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                vehicle,
                self.command,
                directory,
                self.identity,
            )
            self.assertEqual(target.max_duration, 10.0)

    def test_stationkeeping_resume_recomputes_a_committed_firing(self):
        from observatory.common import sha256

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            times, values, insertion = finite_burn(self.model, 0, self.initial, self.vehicle, self.command, root / "insertion", self.identity)
            start = float(times[-1])
            initial = values[-1]
            vehicle = {**self.vehicle, "initial_mass_kg": float(initial[6]), "resource_history": insertion["resource_history"]}
            config = {
                "stationkeeping": {"cadence_days": 1.0, "intermediate_elapsed_days": [], "qualification": "analytic fixture"},
                "historical_constraints": {"lev_deg": [0.0, 90.0]},
            }
            controller = FiniteStationkeeping(self.model, config, start, initial, vehicle, self.command, root / "controller", {}, start + 86400.0 + 110.0)

            class Design:
                def arc(self, begin, state, end):
                    final = state.copy()
                    final[:3] += state[3:] * (end - begin)
                    path = root / f"coast_{int(end)}.npz"
                    np.savez(path, et=np.array([begin, end]), state=np.array([state, final]))
                    return np.array([begin, end]), np.array([state, final]), {"path": str(path), "sha256": sha256(path)}

            controller.context = lambda state, directory: (self.model, Design())
            controller.envelope = lambda *args: {"passed": True}
            controller.preview = lambda *args: {"status": "failed"}

            def correction(epoch, state, current, preview, output):
                t, v, burn = finite_burn(self.model, epoch, state[:6], current, self.command, output, self.identity)
                feasible = Path(output) / "analytic_feasibility.json"
                feasible.write_text(json.dumps({"fixture": "constant vacuum thrust"}))
                return t, v, {"burn": burn, "feasibility": str(feasible), "feasibility_sha256": sha256(feasible)}

            controller.correction = correction
            result = controller.run({"fixture": "committed firing"})
            self.assertEqual(result["vehicle"]["resource_history"]["engine_firings"], 2)
            self.assertEqual(result["vehicle"]["resource_history"]["engine_on_time_s"], 200.0)
            with patch.object(controller, "correction", side_effect=AssertionError("completed firing must not repeat")):
                again = controller.run({"fixture": "committed firing"})
            np.testing.assert_array_equal(again["state"], result["state"])
            checkpoint = controller.directory / "checkpoint.json"
            original = checkpoint.read_text()
            changed = json.loads(original)
            changed["actions"][0]["correction"]["burn"]["resource_history"]["engine_on_time_s"] -= 1.0
            checkpoint.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "firing resource mismatch"):
                controller.run({"fixture": "committed firing"})
            changed = json.loads(original)
            changed["actions"][0]["state_after"][0] += 1.0
            checkpoint.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "control endpoint changed"):
                controller.run({"fixture": "committed firing"})

    def test_rocket_equation_mass_position_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            times, states, receipt = finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity)
            exhaust = self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"]
            flow = self.command["thrust_n"] / exhaust
            mass = 100.0 - flow * times
            velocity = exhaust * np.log(100.0 / mass)
            position = exhaust * (times - mass / flow * np.log(100.0 / mass))
            np.testing.assert_allclose(states[:, 6], mass, rtol=0, atol=1e-11)
            np.testing.assert_allclose(states[:, 3], velocity, rtol=0, atol=1e-10)
            np.testing.assert_allclose(states[:, 0], position, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(states[0], np.r_[self.initial, 100.0])
            self.assertEqual(receipt["status"], "passed")
            with patch("scipy.integrate.solve_ivp", side_effect=RuntimeError("must reuse completed burn")):
                _, again, _ = finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity)
            np.testing.assert_array_equal(states, again)
            path = Path(receipt["path"])
            path.write_bytes(path.read_bytes() + b"corrupt")
            with self.assertRaisesRegex(ValueError, "cache changed"):
                finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity)

    def test_failed_mass_gate_stays_failed_on_cache_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, record = finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity)
            receipt = Path(record["path"]).with_name("result.json")
            record["status"] = "failed"
            receipt.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "cached finite-burn mass accounting failed"):
                finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity)
            self.assertEqual(json.loads(receipt.read_text())["status"], "failed")

    def test_coast_has_no_mass_loss_or_velocity_jump(self):
        initial = np.array([1e11, -2e11, 3e11, 20000.0, -30000.0, 10000.0])
        with tempfile.TemporaryDirectory() as directory:
            times, states, _ = finite_burn(self.model, 0, initial, self.vehicle, {**self.command, "thrust_n": 0.0}, directory, self.identity)
            np.testing.assert_array_equal(states[:, :3], initial[:3] + times[:, None] * initial[3:])
            np.testing.assert_array_equal(states[:, 6], np.full(len(times), 100.0))
            np.testing.assert_array_equal(states[:, 3:6], np.tile(initial[3:], (len(times), 1)))

    def test_resource_and_command_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            for changes, reason in [
                ({"thrust_n": 100.0}, "engine range"),
                ({"duration_s": 4001.0}, "single-firing"),
                ({"specific_impulse_s": 500.0}, "sourced range"),
                ({"direction_eclipj2000": [2, 0, 0]}, "unit vector"),
            ]:
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                    finite_burn(self.model, 0, self.initial, self.vehicle, {**self.command, **changes}, directory, self.identity)
            with self.assertRaisesRegex(ValueError, "exhausts"):
                finite_burn(self.model, 0, self.initial, {**self.vehicle, "initial_mass_kg": 65.0}, self.command, directory, self.identity)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                finite_burn(self.model, 0, self.initial, {**self.vehicle, "initial_mass_kg": 101.0}, self.command, directory, self.identity)
            with self.assertRaisesRegex(ValueError, "engine life"):
                finite_burn(self.model, 0, self.initial, {**self.vehicle, "engine_total_impulse_n_s": 1.0}, self.command, directory, self.identity)

    def test_srp_tracks_mass_and_method_agreement(self):
        self.model.coefficient = 0.1
        seen = []

        def acceleration(et, p, c):
            seen.append((et, float(c[0])))
            return np.zeros_like(p)

        self.model.acceleration = acceleration
        with tempfile.TemporaryDirectory() as directory:
            epochs, states, _ = finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity)
            _, other, _ = finite_burn(self.model, 0, self.initial, self.vehicle, self.command, directory, self.identity, "RK45", 0.5)
            np.testing.assert_allclose(states, other, rtol=0, atol=1e-8)
            for et, coefficient in seen:
                self.assertAlmostEqual(
                    coefficient,
                    0.1 * 100 / (100 - self.command["thrust_n"] * et / (self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"])),
                    places=12,
                )

    def test_coast_receives_post_burn_state_and_mass_dependent_srp(self):
        from types import SimpleNamespace

        self.model.coefficient = 0.1
        self.model.reference = SimpleNamespace(clock=lambda et: {"et": et})
        seen = []

        def crossing(design, et, state):
            seen.append((et, state.copy(), design.model.coefficient))
            return np.array([et, et + 1]), np.array([state, state]), {}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))),
            patch.object(ControlledDesign, "libration_state", side_effect=lambda et, state: state),
            patch.object(ControlledDesign, "crossing", crossing),
        ):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            record = target.evaluate(target.parameters())
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][0], 100.0)
            with np.load(record["burn"]["path"]) as data:
                np.testing.assert_array_equal(seen[0][1], data["state"][-1, :6])
                self.assertEqual(record["coast_mass_kg"], data["state"][-1, 6])
            self.assertAlmostEqual(seen[0][2], 0.1 * 100 / record["coast_mass_kg"])
            self.assertLess(record["coast_mass_kg"], 100.0)

    def test_stereographic_chart_preserves_seed_and_crosses_spherical_poles(self):
        target = object.__new__(FiniteBurnTarget)
        target.command = {"direction_eclipj2000": [-0.6, 0.0, -0.8]}
        center = np.array(target.command["direction_eclipj2000"])
        axis = np.eye(3)[np.argmin(np.abs(center))]
        first = np.cross(center, axis)
        first /= np.linalg.norm(first)
        second = np.cross(center, first)
        np.testing.assert_array_equal(target.direction([0.0, 0.0]), center)
        for expected in (np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
            coordinates = np.array([expected @ first, expected @ second]) / (1 + expected @ center)
            direction = target.direction(coordinates)
            np.testing.assert_allclose(direction, expected, rtol=0, atol=1e-15)
            self.assertAlmostEqual(np.linalg.norm(direction), 1.0, places=15)
        with self.assertRaisesRegex(ValueError, "finite"):
            target.direction([float("nan"), 0.0])

    def test_optimizer_does_not_clip_steering_coordinates(self):
        target = object.__new__(FiniteBurnTarget)
        target.vehicle = self.vehicle
        target.command = self.command
        target.max_duration = 10.0
        target.min_duration = 1.0
        target.tolerance = 0.001
        target.configuration = {"historical_constraints": {"loi_budget_m_s": 22.0, "initial_abs_vz_m_s": 5.0}}
        target.parameters = lambda: np.array([0.5, -1.0, 0.0])

        def evaluate(parameters):
            return {
                "residual_m_s": [parameters[1] + 1.1, parameters[2] - 0.2],
                "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "ideal_thrust_delta_v_m_s": self.command["specific_impulse_s"]
                * self.vehicle["standard_gravity_m_s2"]
                * np.log(100 / (100 - 44 * parameters[0] * 10 / (self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"]))),
            }

        target.evaluate = evaluate
        with tempfile.TemporaryDirectory() as directory:
            target.directory = Path(directory)
            result = target.optimize_fuel()
            self.assertEqual(result["status"], "passed")
            self.assertLess(result["parameters"][1], -1.0)
            self.assertFalse(result["expected_mission_path_accepted"])
            self.assertFalse(result["stationkeeping_validated"])
            progress = json.loads((target.directory / "fuel_optimizer_progress.json").read_text())
            self.assertEqual(progress["status"], "passed")
            self.assertGreater(len(progress["iterations"]), 0)
            self.assertEqual(progress["solver_iterations"], result["iterations"])

    def test_physical_vector_round_trip_and_resource_bounds(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            exhaust = self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"]
            flow = self.command["thrust_n"] / exhaust
            vector = np.array(self.command["direction_eclipj2000"]) * (
                -exhaust * np.log1p(-flow * self.command["duration_s"] / self.vehicle["initial_mass_kg"])
            )
            command = target.vector_command(vector)
            self.assertAlmostEqual(command["duration_s"], self.command["duration_s"], places=11)
            np.testing.assert_array_equal(command["direction_eclipj2000"], self.command["direction_eclipj2000"])
            minimum, maximum = target.vector_limits()
            for magnitude in (minimum, maximum):
                command = target.vector_command([0.0, magnitude, 0.0])
                self.assertGreaterEqual(command["duration_s"], target.min_duration)
                self.assertLessEqual(command["duration_s"], target.max_duration)
            for vector in ([0.0, 0.0, 0.0], [maximum * 2, 0, 0], [float("nan"), 1, 0]):
                with self.assertRaisesRegex(ValueError, "permitted integrated-thrust"):
                    target.vector_command(vector)

    def test_feasibility_solves_active_vertical_bound_before_fuel_optimization(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            seen = []

            def evaluate(vector):
                command = target.vector_command(vector)
                seen.append(np.array(vector))
                return {
                    "identity": {"command": command},
                    "residual_m_s": [vector[0] - 3.0, vector[1] - 4.0],
                    "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 10.0 + vector[2]],
                    "ideal_thrust_delta_v_m_s": float(np.linalg.norm(vector)),
                }

            target.evaluate_vector = evaluate
            result = target.feasible_seed()
            self.assertEqual(result["status"], "passed")
            self.assertFalse(result["fuel_optimized"])
            self.assertFalse(result["expected_mission_path_accepted"])
            np.testing.assert_allclose(result["vector_m_s"][:2], [3.0, 4.0], atol=target.tolerance)
            self.assertLessEqual(result["vector_m_s"][2], -5.0)
            minimum, maximum = target.vector_limits()
            self.assertTrue(all(minimum <= np.linalg.norm(vector) <= maximum for vector in seen))
            resumed = target.feasible_seed()
            self.assertEqual(resumed["initial_candidate"], result["initial_candidate"])
            self.assertEqual(resumed["vector_m_s"], result["vector_m_s"])
            with patch.dict(os.environ, {"OBS_ROMAN_FEASIBILITY_STEP_FRACTION": ".5"}), self.assertRaisesRegex(ValueError, "checkpoint identity changed"):
                target.feasible_seed()

    def test_infeasible_root_never_starts_fuel_optimizer(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            target.evaluate_vector = lambda vector: {
                "identity": {"command": target.vector_command(vector)},
                "residual_m_s": [1.0, 1.0],
                "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
            with patch.object(target, "optimize_fuel", side_effect=AssertionError("infeasible root reached fuel optimization")):
                result = target.solve()
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["checks"]["fuel_optimizer_started"])
            self.assertFalse(result["expected_mission_path_accepted"])

    def test_feasibility_backtracks_before_propagating_illegal_burn(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))),
            patch.dict(os.environ, {"OBS_ROMAN_FEASIBILITY_MAX_ITERATIONS": "3"}),
        ):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 0.5, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                {**self.command, "duration_s": 1.02},
                directory,
                self.identity,
            )
            seen = []

            def evaluate(vector):
                command = target.vector_command(vector)
                seen.append(np.linalg.norm(vector))
                return {
                    "identity": {"command": command},
                    "residual_m_s": [vector[0] - 2.0, vector[1]],
                    "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                }

            target.evaluate_vector = evaluate
            result = target.feasible_seed()
            minimum, maximum = target.vector_limits()
            self.assertTrue(all(minimum <= magnitude <= maximum for magnitude in seen))
            self.assertEqual(result["status"], "failed")
            self.assertTrue(any(trial.get("projected") or not trial["propagated"] for row in result["iterations"] for trial in row["trials"]))

    def test_outward_newton_step_can_follow_the_legal_duration_boundary(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            target.command["duration_s"] = target.max_duration
            target.vertical_limit = None
            minimum, maximum = target.vector_limits()
            seen = []

            def evaluate(vector):
                command = target.vector_command(vector)
                seen.append(np.array(vector))
                return {
                    "identity": {"command": command},
                    "residual_m_s": [vector[0] + 2 * vector[1] - 2 * maximum, vector[2]],
                    "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 50.0],
                }

            target.evaluate_vector = evaluate
            result = target.feasible_seed()
            self.assertEqual(result["status"], "passed")
            self.assertTrue(all(minimum <= np.linalg.norm(vector) <= maximum for vector in seen))
            self.assertTrue(any(trial.get("projected") and trial["propagated"] for row in result["iterations"] for trial in row["trials"]))
            self.assertGreater(result["vector_m_s"][1], 0.0)

    def test_nonlinear_boundary_search_recovers_from_uphill_projected_newton(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))),
            patch.dict(os.environ, {"OBS_ROMAN_FEASIBILITY_STEP_FRACTION": ".001"}),
        ):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            target.command["duration_s"] = target.max_duration
            target.vertical_limit = None
            minimum, maximum = target.vector_limits()
            seen = []

            def evaluate(vector):
                command = target.vector_command(vector)
                seen.append(np.array(vector))
                t, states, burn = finite_burn(
                    self.model, 0, self.initial, self.vehicle, command, Path(directory) / f"physical_burn_{len(seen):04d}", self.identity
                )
                x, y, z = states[-1, 3:6]
                return {
                    "identity": {"command": command},
                    "residual_m_s": [-2.0 + 10.0 * (x - maximum) + y + 2.0 * y * y, 1.0 + y - 2.0 * y * y],
                    "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, z],
                    "burn": burn,
                }

            target.evaluate_vector = evaluate
            result = target.feasible_seed()
            self.assertEqual(result["status"], "passed")
            self.assertTrue(all(minimum <= np.linalg.norm(vector) <= maximum for vector in seen))
            first = result["iterations"][0]
            newton = [row for row in first["trials"] if row.get("strategy") == "gauss_newton" and row["propagated"]]
            fallback = [row for row in first["trials"] if row.get("strategy") in ("tangent_gauss_newton", "projected_gradient") and row["propagated"]]
            self.assertTrue(all(row["predicted_merit_change"] > 0 for row in newton))
            self.assertTrue(fallback)
            self.assertLess(np.linalg.norm(fallback[-1]["residual_m_s"]), np.linalg.norm(first["initial_residual_m_s"]))
            self.assertFalse(result["expected_mission_path_accepted"])

    def test_retained_boundary_model_does_not_starve_stronger_directions(self):
        source = os.environ.get("OBS_TEST_ROMAN_BOUNDARY_DIAGNOSIS")
        if not source:
            self.skipTest("retained failed-search diagnosis required")
        from observatory.common import sha256

        diagnosis = json.loads(Path(source).read_text())
        retained = diagnosis["input"]
        self.assertEqual(sha256(retained["path"]), retained["sha256"])
        failed = json.loads(Path(retained["path"]).read_text())
        identity = failed["identity"]
        iteration = failed["iterations"][-1]
        vector = np.asarray(failed["iterations"][-2]["vector_m_s"])
        values = np.asarray(iteration["initial_residual_m_s"])
        jacobian = np.asarray(diagnosis["jacobian"])
        seen = []
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))),
            patch.dict(os.environ, {"OBS_ROMAN_FEASIBILITY_MAX_ITERATIONS": "1"}),
        ):
            target = FiniteBurnTarget(
                self.model,
                identity["force_identity"]["configuration"],
                identity["start_et"],
                identity["state"],
                identity["vehicle"],
                identity["command"],
                directory,
                self.identity,
            )
            target.vertical_limit = None
            target.command = target.vector_command(vector)

            def evaluate(candidate):
                command = target.vector_command(candidate)
                seen.append(np.array(candidate))
                residual = values + jacobian @ (candidate - vector)
                return {"identity": {"command": command}, "residual_m_s": residual[:2].tolist(), "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}

            target.evaluate_vector = evaluate
            result = target.feasible_seed()
            first = result["iterations"][0]
            actual = [row for row in first["trials"] if row["propagated"]]
            self.assertTrue(actual)
            self.assertLess(np.linalg.norm(actual[0]["residual_m_s"]), np.linalg.norm(iteration["trials"][-1]["residual_m_s"]))
            self.assertEqual(actual[0]["predicted_merit"], min(row["predicted_merit"] for row in first["trials"] if "predicted_merit" in row))
            minimum, maximum = target.vector_limits()
            self.assertTrue(all(minimum <= np.linalg.norm(item) <= maximum for item in seen))
            self.assertFalse(result["expected_mission_path_accepted"])

    def test_boundary_fallback_cannot_accept_nonimproving_physical_residual(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            target.command["duration_s"] = target.max_duration
            target.vertical_limit = None
            minimum, maximum = target.vector_limits()
            seen = []

            def evaluate(vector):
                command = target.vector_command(vector)
                seen.append(np.array(vector))
                return {"identity": {"command": command}, "residual_m_s": [1.0, 1.0], "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}

            target.evaluate_vector = evaluate
            result = target.feasible_seed()
            self.assertEqual(result["status"], "failed")
            self.assertFalse(any(row["accepted"] for row in result["iterations"]))
            self.assertTrue(all(minimum <= np.linalg.norm(vector) <= maximum for vector in seen))
            self.assertFalse(result["expected_mission_path_accepted"])

    def test_feasibility_can_turn_from_maximum_duration_axis(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ControlledDesign, "basis", return_value=(np.eye(3), np.zeros(6))):
            target = FiniteBurnTarget(
                self.model,
                {"historical_constraints": {"loi_budget_m_s": 100.0, "initial_abs_vz_m_s": 5.0}},
                0,
                self.initial,
                self.vehicle,
                self.command,
                directory,
                self.identity,
            )
            target.command["duration_s"] = target.max_duration
            minimum, maximum = target.vector_limits()
            seen = []

            def evaluate(vector):
                command = target.vector_command(vector)
                seen.append(np.array(vector))
                return {
                    "identity": {"command": command},
                    "residual_m_s": [vector[0] - 0.8 * maximum, vector[1] - 0.6 * maximum],
                    "post_burn_libration_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                }

            target.evaluate_vector = evaluate
            result = target.feasible_seed()
            self.assertEqual(result["status"], "passed")
            self.assertTrue(all(minimum <= np.linalg.norm(vector) <= maximum for vector in seen))
            self.assertTrue(any(abs(vector[1]) > 0 for vector in seen))
            np.testing.assert_allclose(result["vector_m_s"][:2], [0.8 * maximum, 0.6 * maximum], atol=target.tolerance)

    def test_independent_arrival_required_and_exact_state_retained(self):
        from observatory.common import sha256

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arc = root / "states.npz"
            np.savez(arc, et=np.array([1.0, 2.0]), state=np.array([self.initial, self.initial + 1]))
            event = root / "event.json"
            event.write_text(
                json.dumps({"arcs": [{"path": str(arc), "sha256": sha256(arc), "crossing_et": 2.0}], "arriving_state": (self.initial + 1).tolist()})
            )
            (root / "identity.json").write_text(json.dumps({"boundary_seed": {"frame": "ECLIPJ2000", "solver_origin": "SSB"}}))
            validation = root / "validation.json"
            record = {
                "status": "passed",
                "source": str(event),
                "source_sha256": sha256(event),
                "checks": dict.fromkeys(
                    (
                        "exact_source_seed",
                        "event_refinement",
                        "independent_full_arc_dynamics",
                        "independently_solved_rk45_event",
                        "independent_complete_horizon",
                    ),
                    True,
                ),
            }
            validation.write_text(json.dumps(record))
            et, state, _ = validated_arrival(validation)
            self.assertEqual(et, 2.0)
            np.testing.assert_array_equal(state, self.initial + 1)
            record["checks"]["independently_solved_rk45_event"] = False
            validation.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "independently accepted"):
                validated_arrival(validation)


class StationkeepingContract(unittest.TestCase):
    def test_calendar_horizon_retains_leap_years(self):
        self.assertEqual(calendar_horizon("2026-12-08T09:16:17.5", 5), "2031-12-08T09:16:17.500000")
        self.assertEqual(calendar_horizon("2028-02-29T00:00:00Z", 5), "2033-02-28T00:00:00.000000")
        for value in (0, 1.5, float("nan")):
            with self.assertRaisesRegex(ValueError, "whole year"):
                calendar_horizon("2026-01-01", value)

    def test_exact_insertion_identity_and_independent_gate_required(self):
        from observatory.common import sha256

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "state.npz"
            states = np.array([[1, 2, 3, 4, 5, 6, 100], [2, 3, 4, 5, 6, 7, 99.0]], dtype=float)
            np.savez(data, et=np.array([1.0, 3.0]), state=states)
            artifact = {"path": str(data), "sha256": sha256(data), "status": "passed"}
            candidate = {
                "identity": {"initial_et": 1.0, "initial_state": states[0, :6].tolist(), "vehicle": {"initial_mass_kg": 100.0}, "command": {"duration_s": 2.0}},
                "burn": artifact,
                "coast": artifact,
                "coast_mass_kg": 99.0,
            }
            source = root / "candidate.json"
            source.write_text(json.dumps(candidate))
            feasible = root / "feasible.json"
            feasible.write_text(json.dumps({"schema": "observatory-finite-burn-feasibility-v1", "status": "passed", "final_candidate": candidate}))
            independent = root / "independent.json"
            validation = {
                "schema": "observatory-finite-burn-independent-validation-v1",
                "status": "passed",
                "source": str(source),
                "source_sha256": sha256(source),
                "checks": dict.fromkeys(("position_m", "velocity_m_s", "mass_kg", "complete_arc", "independent_event"), True),
            }
            independent.write_text(json.dumps(validation))
            et, state, _ = validated_insertion(feasible, independent)
            self.assertEqual(et, 3.0)
            np.testing.assert_array_equal(state, states[-1])
            validation["checks"]["complete_arc"] = False
            independent.write_text(json.dumps(validation))
            with self.assertRaisesRegex(ValueError, "complete insertion"):
                validated_insertion(feasible, independent)

    def test_independent_contract_rejects_changed_policy_and_detached_receipt(self):
        import copy
        from types import SimpleNamespace

        from observatory.common import sha256
        from observatory.design_paths import stationkeeping_action_checks, stationkeeping_policy, validate_stationkeeping_contract

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = SimpleNamespace(coefficient=1.0)
            state = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 100.0])
            vehicle = {"initial_mass_kg": 100.0, "resource_history": {"engine_firings": 1, "engine_on_time_s": 1.0}}
            config = {
                "stationkeeping": {"cadence_days": 2.0, "intermediate_elapsed_days": [], "qualification": "fixture"},
                "historical_constraints": {"lev_deg": [0.0, 90.0]},
            }
            source = Path(__file__).resolve().parents[2] / "src/observatory/design_paths.py"
            identity = {
                "configuration": config,
                "start_et": 0.0,
                "end_et": 5 * 86400.0,
                "vehicle": vehicle,
                "policy": stationkeeping_policy(config),
                "numerical_environment": {},
                "force_identity": {"files": {str(source): sha256(source)}},
            }
            controller = FiniteStationkeeping(model, config, 0, state, vehicle, {}, root, {}, identity["end_et"])

            class Design:
                def arc(self, start, initial, end):
                    path = root / f"arc_{int(end)}.npz"
                    values = np.array([initial, initial])
                    np.savez(path, et=np.array([start, end]), state=values)
                    return np.array([start, end]), values, {"path": str(path), "sha256": sha256(path)}

            controller.context = lambda state, directory: (model, Design())
            controller.envelope = lambda *args: {"passed": True}
            controller.preview = lambda *args: {"status": "passed"}
            nominal = controller.run(identity)
            validate_stationkeeping_contract(nominal, 0, state)
            with patch.dict(os.environ, {"OBS_ROMAN_INDEPENDENT_RTOL": "1e-14", "OBS_ROMAN_STATIONKEEPING_BURN_REFINEMENT": ".01"}):
                validate_stationkeeping_contract(nominal, 0, state)
            for knob, value in (("OBS_ROMAN_STATIONKEEPING_CADENCE_DAYS", "2.01"), ("OBS_ROMAN_TARGET_VELOCITY_M_S", ".002")):
                with patch.dict(os.environ, {knob: value}), self.assertRaisesRegex(ValueError, "controller policy"):
                    validate_stationkeeping_contract(nominal, 0, state)
            altered_source = root / "controller.py"
            altered_source.write_text(source.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "controller implementation"):
                validate_stationkeeping_contract(nominal, 0, state, altered_source)
            for field in ("terminal", "resources", "action"):
                changed = copy.deepcopy(nominal)
                if field == "terminal":
                    changed["state"][0] += 1.0
                elif field == "resources":
                    changed["vehicle"]["resource_history"]["engine_firings"] += 1
                else:
                    changed["actions"][0]["state_after"][0] += 1.0
                with self.assertRaisesRegex(ValueError, "committed trajectory|control endpoint"):
                    validate_stationkeeping_contract(changed, 0, state)
            changed = copy.deepcopy(nominal)
            for row in changed["actions"]:
                row["et"] *= 1.005
            self.assertFalse(stationkeeping_action_checks(nominal, changed)["same_control_cadence"])
            self.assertTrue(stationkeeping_action_checks(nominal, changed)["same_firing_decisions"])
            changed["actions"][0]["commanded_firing"] = True
            self.assertFalse(stationkeeping_action_checks(nominal, changed)["same_firing_decisions"])

    def prefix_fixture(self, root):
        import copy
        from types import SimpleNamespace

        from observatory.common import sha256
        from observatory.design_paths import stationkeeping_policy

        model = SimpleNamespace(coefficient=1.0)
        state = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 100.0])
        vehicle = {"initial_mass_kg": 100.0, "resource_history": {"engine_firings": 1, "engine_on_time_s": 1.0}}
        config = {
            "stationkeeping": {"cadence_days": 2.0, "intermediate_elapsed_days": [], "qualification": "fixture"},
            "historical_constraints": {"lev_deg": [0.0, 90.0]},
        }
        source = Path(__file__).resolve().parents[2] / "src/observatory/design_paths.py"
        force = {
            "files": {str(source): sha256(source)},
            "reference_configuration": {},
            "optical_area_numerator": 100.0,
            "earth_gravity_degree": 0,
            "gravity_fast_degree": 0,
            "pole_cosine": 1e-6,
            "pole_difference_fraction": 1e-6,
        }
        identity = {
            "seed": {},
            "configuration": config,
            "start_et": 0.0,
            "end_et": 5 * 86400.0,
            "vehicle": vehicle,
            "policy": stationkeeping_policy(config),
            "numerical_environment": {},
            "force_identity": force,
            **dict.fromkeys(("python", "numpy", "scipy", "spiceypy"), "analytic fixture"),
        }
        controller = FiniteStationkeeping(model, config, 0, state, vehicle, {}, root / "original", force, identity["end_et"])
        latest = {}

        class Design:
            def arc(self, start, initial, end):
                path = root / f"arc_{int(end)}.npz"
                values = np.array([initial, initial])
                np.savez(path, et=np.array([start, end]), state=values)
                latest.update(path=str(path), sha256=sha256(path))
                return np.array([start, end]), values, dict(latest)

        controller.context = lambda state, directory: (model, Design())
        controller.envelope = lambda *args: {"passed": True}
        controller.preview = lambda *args: {"status": "passed", "arc": dict(latest)}
        nominal = controller.run(identity)
        failed = copy.deepcopy(nominal)
        failed["status"] = "failed"
        failed["full_horizon_completed"] = False
        failed["arcs"][-1]["envelope"]["passed"] = False
        path = root / "failed.json"
        path.write_text(json.dumps(failed))

        def fresh(name):
            return FiniteStationkeeping(model, config, 0, state, vehicle, {}, root / name, force, identity["end_et"])

        return identity, failed, path, fresh

    def test_current_identity_prefix_preserves_accepted_coasts_and_resources(self):
        import copy

        from observatory.design_paths import reuse_stationkeeping_prefix

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity, failed, path, fresh = self.prefix_fixture(root)
            target = fresh("valid")
            with patch.object(target, "context", side_effect=AssertionError("prefix reuse must not propagate")):
                prefix = reuse_stationkeeping_prefix(target, path, identity)
            self.assertEqual(prefix["completed_et"], 4 * 86400.0)
            self.assertEqual(len(prefix["arcs"]), 2)
            self.assertLess(prefix["completed_et"], identity["end_et"])
            self.assertEqual(prefix["vehicle"], identity["vehicle"])
            self.assertEqual(prefix["state"], failed["actions"][-1]["state_after"])
            self.assertEqual(prefix["actions"], failed["actions"])
            self.assertEqual(prefix["arcs"], failed["arcs"][:-1])
            self.assertEqual(prefix["opportunity"], len(failed["actions"]) + 1)
            for kind in ("preview_status", "preview_hash", "first_envelope", "runtime", "force", "cadence", "state", "past_correction"):
                changed = copy.deepcopy(failed)
                if kind == "preview_status":
                    changed["actions"][0]["preview"]["status"] = "failed"
                elif kind == "preview_hash":
                    changed["actions"][0]["preview"]["arc"]["sha256"] = "changed"
                elif kind == "first_envelope":
                    changed["arcs"][0]["envelope"]["passed"] = False
                elif kind == "runtime":
                    changed["identity"]["scipy"] = "changed"
                elif kind == "force":
                    changed["identity"]["force_identity"]["gravity_fast_degree"] += 1
                elif kind == "cadence":
                    changed["identity"]["numerical_environment"]["OBS_ROMAN_STATIONKEEPING_CADENCE_DAYS"] = "27"
                elif kind == "state":
                    changed["actions"][0]["state_after"][0] += 1.0
                else:
                    changed["actions"][0]["correction"] = {}
                path.write_text(json.dumps(changed))
                target = fresh(kind)
                with self.assertRaises(ValueError):
                    reuse_stationkeeping_prefix(target, path, identity)
                self.assertFalse((target.directory / "checkpoint.json").exists())

    def test_prefix_rejects_changed_propagation_even_with_matching_file_hash(self):
        import ast

        from observatory.common import sha256
        from observatory.design_paths import propagation_implementation, reuse_stationkeeping_prefix

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity, failed, path, fresh = self.prefix_fixture(root)
            source = next(Path(value) for value in identity["force_identity"]["files"] if Path(value).name == "design_paths.py")
            tree = ast.parse(source.read_text())
            burn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "finite_burn")
            burn.body.insert(0, ast.parse("raise ValueError('changed propagation fixture')").body[0])
            changed_source = root / "changed_source/design_paths.py"
            changed_source.parent.mkdir()
            changed_source.write_text(ast.unparse(tree))
            failed["identity"]["force_identity"]["files"] = {str(changed_source): sha256(changed_source)}
            path.write_text(json.dumps(failed))
            self.assertNotEqual(propagation_implementation(source), propagation_implementation(changed_source))
            target = fresh("rejected")
            with (
                patch.object(target, "context", side_effect=AssertionError("rejected prefix must not propagate")),
                self.assertRaisesRegex(ValueError, "prefix propagation implementation changed"),
            ):
                reuse_stationkeeping_prefix(target, path, identity)
            self.assertFalse((target.directory / "checkpoint.json").exists())

    def test_checkpoint_preserves_calendar_cadence_and_completed_intermediate(self):
        from types import SimpleNamespace

        from observatory.common import sha256

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = SimpleNamespace(coefficient=1.0)
            state = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 100.0])
            vehicle = {"initial_mass_kg": 100.0, "resource_history": {"engine_firings": 1, "engine_on_time_s": 1.0}}
            config = {
                "stationkeeping": {"cadence_days": 2.0, "intermediate_elapsed_days": [3.0], "qualification": "fixture"},
                "historical_constraints": {"lev_deg": [0.0, 90.0]},
            }
            controller = FiniteStationkeeping(model, config, 0, state, vehicle, {}, root, {}, 5 * 86400.0)
            calls = []

            class Design:
                def arc(self, start, initial, end):
                    calls.append((start, end))
                    path = root / f"arc_{int(end)}.npz"
                    np.savez(path, et=np.array([start, end]), state=np.array([initial, initial]))
                    return np.array([start, end]), np.array([initial, initial]), {"path": str(path), "sha256": sha256(path)}

            controller.context = lambda state, directory: (model, Design())
            controller.envelope = lambda *args: {"passed": True}
            controller.preview = lambda *args: {"status": "passed"}
            result = controller.run({"fixture": "cadence"})
            self.assertEqual(result["status"], "nominal_horizon_completed")
            self.assertFalse(result["stationkeeping_validated"])
            self.assertEqual([row["et"] / 86400 for row in result["actions"]], [2.0, 4.0])
            self.assertEqual([row["elapsed_days"] for row in result["milestones"]], [3.0])
            self.assertEqual(result["vehicle"]["resource_history"], vehicle["resource_history"])
            before = len(calls)
            again = controller.run({"fixture": "cadence"})
            self.assertEqual(len(calls), before)
            self.assertEqual(again["completed_et"], 5 * 86400.0)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                controller.run({"fixture": "changed"})
            checkpoint = root / "checkpoint.json"
            original = checkpoint.read_text()
            for field in ("state", "resources", "opportunity", "cursor"):
                changed = json.loads(original)
                if field == "state":
                    changed["state"][0] += 1.0
                elif field == "resources":
                    changed["vehicle"]["resource_history"]["engine_on_time_s"] = 0.0
                elif field == "opportunity":
                    changed["opportunity"] += 1
                else:
                    changed["completed_et"] += 1.0
                checkpoint.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "committed trajectory"):
                    controller.run({"fixture": "cadence"})
            checkpoint.write_text(original)
            Path(result["artifacts"][0]["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                controller.run({"fixture": "cadence"})


if __name__ == "__main__":
    unittest.main()
