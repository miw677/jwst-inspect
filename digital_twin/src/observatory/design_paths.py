"""Load separately identified mission-design annotations without changing solver state."""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .common import sha256
from .layout import package_root


@contextmanager
def prediction_output_lease(root, output_directory):
    import fcntl
    import os

    if int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise RuntimeError("conditional prediction has one checkpoint owner; submit with explicit --ntasks=1")
    output_directory = Path(output_directory).resolve()
    if not output_directory.is_relative_to(Path(root).resolve() / "outputs"):
        raise ValueError("prediction outputs must remain in the private attempt")
    output_directory.mkdir(parents=True, exist_ok=True)
    with (output_directory / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another process owns this conditional prediction directory")
        yield output_directory


class DesignPaths:
    def __init__(self, root, prediction_index=None):
        index = Path(root) / "outputs/mission_design/latest.json"
        if not index.is_file():
            raise FileNotFoundError(f"prepare mission-design annotations before launching: {index}")
        document = json.loads(index.read_text())
        self.records = []
        if document.get("schema") != "observatory-design-path-index-v1":
            raise ValueError("unsupported mission-design index")
        for row in document["trajectories"]:
            path = Path(row["manifest"])
            if sha256(path) != row["sha256"]:
                raise ValueError("mission-design manifest changed")
            manifest = json.loads(path.read_text())
            if manifest["body"] != row["body"] or sha256(manifest["path"]) != manifest["sha256"]:
                raise ValueError("mission-design trajectory identity mismatch")
            data = dict(np.load(manifest["path"], allow_pickle=False))
            if len(data["et"]) != manifest["audit"]["retained_rows"]:
                raise ValueError("mission-design annotation lost source samples")
            self.records.append({"body": row["body"], "manifest": manifest, "data": data})
        self.predictions = []
        if prediction_index is not None:
            index = json.loads(Path(prediction_index).read_text())
            path = Path(index["manifest"])
            if index.get("schema") != "observatory-conditional-prediction-index-v1" or sha256(path) != index["sha256"]:
                raise ValueError("conditional prediction index identity mismatch")
            manifest = json.loads(path.read_text())
            if manifest.get("schema") != "observatory-conditional-prediction-v1" or sha256(manifest["path"]) != manifest["sha256"]:
                raise ValueError("conditional prediction manifest identity mismatch")
            self.predictions.append({"body": manifest["body"], "manifest": manifest, "data": dict(np.load(manifest["path"], allow_pickle=False))})

    def state(self):
        return {
            "classification": "separate mission-design annotations; no solver ownership",
            "trajectories": [
                {
                    "body": r["body"],
                    "classification": r["manifest"]["classification"],
                    "coverage": {"start": r["manifest"]["audit"]["first"], "end": r["manifest"]["audit"]["last"]},
                    "source_page": r["manifest"]["source_page"],
                    "qualification": r["manifest"]["qualification"],
                    "uncertainty": r["manifest"]["uncertainty"],
                    "samples": len(r["data"]["et"]),
                    "sha256": r["manifest"]["sha256"],
                }
                for r in self.records
            ],
            "conditional_predictions": [
                {
                    "body": r["body"],
                    "classification": r["manifest"]["classification"],
                    "coverage": r["manifest"]["coverage"],
                    "qualification": r["manifest"]["qualification"],
                    "uncertainty": r["manifest"]["uncertainty"],
                    "branch": r["manifest"]["branch"],
                    "acceptance": r["manifest"]["acceptance"],
                    "sha256": r["manifest"]["sha256"],
                }
                for r in self.predictions
            ],
        }

    def legend(self):
        return "\n".join(
            f"Faint {r['body']} path: NASA design reference, {r['manifest']['audit']['first']['utc'][:10]} to {r['manifest']['audit']['last']['utc'][:10]}; separate from current transfer."
            for r in self.records
        )


class ConditionalPrediction:
    def __init__(self, reference, root, configuration):
        from scipy.interpolate import CubicHermiteSpline

        from .harmonics import EarthHarmonics

        self.reference = reference
        self.root = Path(root)
        self.configuration = configuration
        self.body = configuration["body"]
        self.index = reference.indices[self.body]
        self.harmonics = EarthHarmonics(root)
        self.sun = reference.indices["Sun"]
        self.earth = reference.indices["Earth"]
        self.moon = reference.indices["Moon"]
        self.sources = np.flatnonzero(reference.mu > 0)
        self.coefficient = float(reference.config["srp"][self.body]["cr_area_over_mass_m2_kg"])
        self.audit_path = self.root / configuration["source_audit"]
        self.source_path = self.root / configuration["source_csv"]
        self.audit = json.loads(self.audit_path.read_text())
        if sha256(self.source_path) != self.audit["sha256"] or sha256(self.audit["source"]["path"]) != self.audit["source"]["sha256"]:
            raise ValueError("official prediction source identity changed")
        self.raw = np.loadtxt(self.source_path, delimiter=",", skiprows=1)
        self.times = (self.raw[:, 0] - 2451545.0) * 86400.0
        if self.raw.shape[1] != 7 or not np.isfinite(self.raw).all() or np.any(np.diff(self.times) <= 0):
            raise ValueError("invalid official transfer states")
        self.spline = CubicHermiteSpline(self.times, self.raw[:, 1:4] * 1000.0, self.raw[:, 4:7] * 1000.0, extrapolate=False)
        self.seed_et = float(self.times[-1])
        self.seed = self.reference_state(self.seed_et)

    def reference_state(self, et):
        if not self.times[0] <= et <= self.times[-1]:
            raise ValueError("official reference does not cover the requested epoch")
        states, _ = self.reference.states(et)
        index = int(np.searchsorted(self.times, et))
        if index < len(self.times) and self.times[index] == et:
            return self.raw[index, 1:] * 1000.0 + states[self.sun]
        return np.r_[self.spline(et), self.spline(et, 1)] + states[self.sun]

    def acceleration(self, et, positions, coefficients):
        from .dynamics import shadow_fraction

        ref = self.reference
        states, active = ref.states(et)
        centers = ref.gravity_centers(et, states)[self.sources]
        difference = centers[None, :, :] - positions[:, None, :]
        distance = np.linalg.norm(difference, axis=-1)
        if np.any(distance <= np.max(ref.radii[self.sources], axis=1)[None, :]):
            raise ValueError("conditional prediction intersected a modeled primary body")
        force = np.sum(difference * (ref.mu[self.sources][None, :] / distance**3)[..., None], axis=1)
        constants = ref.config["physical_constants"]
        rotation = ref.body_orientation("Earth", et)
        for index, position in enumerate(positions):
            radial = position - states[self.sun, :3]
            radius = np.linalg.norm(radial)
            illumination = min(
                shadow_fraction(position, states[self.sun, :3], states[occulter, :3], ref.radii[self.sun, 0], max(ref.radii[occulter]))
                for occulter in (self.earth, self.moon)
            )
            pressure = constants["solar_irradiance_w_m2"] / constants["speed_of_light_m_s"] * (constants["au_m"] / radius) ** 2
            force[index] += illumination * pressure * coefficients[index] * radial / radius + rotation @ self.harmonics.acceleration(
                rotation.T @ (position - states[self.earth, :3])
            )
        return force

    def scenarios(self):
        from .common import knob

        entries = [{"name": "nominal", "delta_state": np.zeros(6).tolist(), "delta_coefficient": 0.0, "meaning": "nominal conditional coast"}]
        for coordinate in range(6):
            step = knob("OBS_ROMAN_POSITION_PERTURB_M", 1.0) if coordinate < 3 else knob("OBS_ROMAN_VELOCITY_PERTURB_M_S", 0.001)
            if not np.isfinite(step) or step <= 0:
                raise ValueError("state sensitivity steps must be finite and positive")
            for sign in (-1, 1):
                delta = np.zeros(6)
                delta[coordinate] = sign * step
                entries.append(
                    {
                        "name": f"state_{coordinate}_{sign:+d}",
                        "delta_state": delta.tolist(),
                        "delta_coefficient": 0.0,
                        "meaning": "unit-scale numerical sensitivity, not navigation covariance",
                    }
                )
        step = knob("OBS_ROMAN_SRP_PERTURB_FRACTION", 0.1) * self.coefficient
        if not np.isfinite(step) or not 0 < step <= self.coefficient:
            raise ValueError("SRP sensitivity must be positive and cannot create a negative coefficient")
        for sign in (-1, 1):
            entries.append(
                {
                    "name": f"srp_{sign:+d}",
                    "delta_state": np.zeros(6).tolist(),
                    "delta_coefficient": sign * step,
                    "meaning": "declared coefficient sensitivity, not a measured SRP uncertainty",
                }
            )
        return entries

    def integrate(self, start, initial, times, scenarios, directory, refinement=1.0):
        import time

        from scipy.integrate import solve_ivp

        from .common import atomic_json, knob, utc

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        times = np.asarray(times, dtype=float)
        states = np.asarray(initial, dtype=float).copy()
        coefficient = np.array([self.coefficient + row["delta_coefficient"] for row in scenarios])
        count = len(scenarios)
        if (
            states.shape != (count, 6)
            or len(times) < 2
            or times[0] != start
            or np.any(np.diff(times) <= 0)
            or not np.isfinite(times).all()
            or not np.isfinite(states).all()
            or np.any(coefficient < 0)
        ):
            raise ValueError("invalid conditional prediction integration inputs")
        rtol = knob("OBS_INTEGRATOR_RTOL", 1e-11) * refinement
        atol = np.tile([knob("OBS_POSITION_ATOL_M", 0.001) * refinement] * 3 + [knob("OBS_VELOCITY_ATOL_M_S", 1e-9) * refinement] * 3, count)
        step = knob("OBS_INTEGRATOR_MAX_STEP_S", 1800.0) * refinement
        stride = knob("OBS_ROMAN_CHECKPOINT_S", 86400.0)
        if not np.isfinite([rtol, step, stride]).all() or min(rtol, step, stride) <= 0 or not np.isfinite(atol).all() or np.any(atol <= 0):
            raise ValueError("numerical tolerances and cadence must be finite and positive")
        requested_start = float(start)
        chunks = []
        evaluations = 0
        began = time.perf_counter()
        while start < times[-1]:
            end = min(start + stride, times[-1])
            mask = (times >= start) & (times <= end)
            selected = times[mask]
            file = directory / f"{start:.6f}_{end:.6f}.npz"
            receipt = file.with_suffix(".json")
            if file.exists() and receipt.exists():
                record = json.loads(receipt.read_text())
                if record["sha256"] != sha256(file):
                    raise ValueError("prediction checkpoint changed")
                with np.load(file) as saved:
                    if not np.array_equal(saved["initial"], states):
                        raise ValueError("checkpoint initial state differs from the preceding interval")
                    current = saved["state"]
                    epochs = saved["et"]
                    states = saved["final"]
                if not np.array_equal(epochs, selected):
                    raise ValueError("checkpoint requested epochs changed")
                print(f"Roman prediction checkpoint hit path={file} age_s={time.time() - file.stat().st_mtime:.3f}", flush=True)
            else:
                initial_chunk = states.copy()

                def restore(et, value):
                    result = value.reshape(count, 6) + initial_chunk
                    result[:, :3] += initial_chunk[:, 3:] * (et - start)
                    return result

                def rhs(et, value):
                    local = value.reshape(count, 6)
                    return np.c_[local[:, 3:], self.acceleration(et, restore(et, value)[:, :3], coefficient)].ravel()

                solution = solve_ivp(rhs, (start, end), np.zeros_like(states).ravel(), method="DOP853", rtol=rtol, atol=atol, max_step=step, dense_output=True)
                if not solution.success:
                    raise RuntimeError(solution.message)
                current = np.array([restore(float(et), solution.sol(float(et))) for et in selected])
                epochs = selected
                states = restore(end, solution.y[:, -1])
                evaluations += solution.nfev
                temporary = file.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, et=epochs, state=current, initial=initial_chunk, final=states)
                temporary.replace(file)
                atomic_json(
                    receipt,
                    {
                        "path": str(file),
                        "sha256": sha256(file),
                        "start_et": start,
                        "end_et": end,
                        "nfev": solution.nfev,
                        "rtol": rtol,
                        "max_step_s": step,
                        "utc": utc(),
                    },
                )
            chunks.append((epochs, current))
            start = float(end)
            atomic_json(
                directory / "heartbeat.json",
                {
                    "utc": utc(),
                    "start_et": requested_start,
                    "completed_et": start,
                    "target_et": float(times[-1]),
                    "elapsed_s": time.perf_counter() - began,
                    "evaluations": evaluations,
                    "checkpoint": str(file),
                },
            )
            print(
                f"Roman prediction progress variants={count} completed_et={start} target_et={times[-1]} evaluations={evaluations} elapsed_s={time.perf_counter() - began:.3f} path={directory}",
                flush=True,
            )
        epochs = np.concatenate([row[0] for row in chunks])
        values = np.concatenate([row[1] for row in chunks])
        unique = np.r_[True, np.diff(epochs) > 0]
        epochs = epochs[unique]
        values = values[unique]
        if not np.array_equal(epochs, times):
            raise ValueError("prediction output lost requested epochs")
        return values, {"evaluations_this_run": evaluations, "elapsed_s": time.perf_counter() - began, "rtol": rtol, "atol": atol.tolist(), "max_step_s": step}


def boundary_seed(reference, body, path):
    from .mission_coverage import vector_table

    path = Path(path).resolve()
    record = json.loads(path.read_text())
    source = record["source"]
    raw_path = Path(source["path"])
    csv_path = Path(record["csv"])
    header_path = raw_path.with_name(body + ".header.txt")
    if record.get("body") != body or record.get("frame") != "ECLIPJ2000" or record.get("origin") != "Sun" or record.get("time_scale") != "TDB":
        raise ValueError("boundary seed body/frame/origin/time convention differs from controlled propagation")
    for target, digest in ((raw_path, source["sha256"]), (csv_path, record["csv_sha256"]), (header_path, record["header_sha256"])):
        if sha256(target) != digest:
            raise ValueError(f"boundary seed source changed: {target}")
    configuration = json.loads((package_root() / "config/observatory/mission_sources.json").read_text())
    commands = {row["command"] for row in configuration["reference_queries"] if row["body"] == body}
    if len(commands) != 1:
        raise ValueError("boundary target has no unique configured Horizons identifier")
    raw = vector_table(raw_path.read_text(), commands.pop())
    values = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
    if not np.array_equal(raw, values) or len(raw) != 2:
        raise ValueError("boundary CSV differs from the exact source samples")
    et = float((raw[-1, 0] - 2451545.0) * 86400.0)
    state = raw[-1, 1:] * 1000.0
    if et != record["clock"]["et_tdb_s"] or not np.array_equal(state, np.asarray(record["state_heliocentric_eclipj2000_m_m_s"])):
        raise ValueError("boundary six-state differs from its retained source")
    physical, _ = reference.states(et)
    state_ssb = state + physical[reference.indices["Sun"]]
    return (
        et,
        state_ssb,
        {
            "receipt": str(path),
            "receipt_sha256": sha256(path),
            "source_files": {str(p): sha256(p) for p in (raw_path, csv_path, header_path)},
            "classification": record["classification"],
            "source_segment": record["source_segment"],
            "source_origin": "Sun",
            "solver_origin": "SSB",
            "frame": "ECLIPJ2000",
            "et_tdb_s": et,
            "state_heliocentric_m_m_s": state.tolist(),
            "state_ssb_m_m_s": state_ssb.tolist(),
        },
    )


def prepare_prediction(root, reference, configuration, output_directory):
    import hashlib
    import os
    import platform

    import scipy
    import spiceypy

    from .common import atomic_json, knob, utc

    root = Path(root).resolve()
    out = Path(output_directory).resolve()
    if not out.is_relative_to(root / "outputs"):
        raise ValueError("prediction outputs must remain in the private attempt")
    model = ConditionalPrediction(reference, root, configuration)
    scenarios = model.scenarios()
    config_path = package_root() / "config/observatory/design_trajectories.json"
    duration = knob("OBS_ROMAN_PREDICTION_DAYS", 365.0) * 86400.0
    sample = knob("OBS_ROMAN_PREDICTION_SAMPLE_S", 3600.0)
    refinement = knob("OBS_ROMAN_REFINEMENT_FACTOR", 0.5)
    holdout_s = knob("OBS_ROMAN_HOLDOUT_DAYS", 7.0) * 86400.0
    if not np.isfinite([duration, sample, refinement, holdout_s]).all() or min(duration, sample, holdout_s) <= 0 or not 0 < refinement < 1:
        raise ValueError("prediction duration/cadence must be positive and refinement must tighten tolerances")
    times = np.r_[np.arange(model.seed_et, model.seed_et + duration, sample), model.seed_et + duration]
    initial = np.asarray([model.seed + np.asarray(row["delta_state"]) for row in scenarios])
    print(f"Roman prediction identity start sources={len(reference.kernel_paths)} samples={len(times)} variants={len(scenarios)} output={out}", flush=True)
    files = [
        model.source_path,
        model.audit_path,
        Path(model.audit["source"]["path"]),
        config_path,
        config_path.parent.parent / "src/observatory/cli/data/prepare_design_trajectories.py",
        *reference.kernel_paths,
        *[Path(__file__).with_name(name) for name in ("design_paths.py", "dynamics.py", "harmonics.py", "ephemeris.py")],
        root / "inputs/gravity/egm96.json",
        root / "inputs/gravity/egm96_coefficients.npy",
    ]
    identity = {
        "files": {str(path): sha256(path) for path in files},
        "configuration": configuration,
        "reference_configuration": reference.config,
        "seed_et": model.seed_et,
        "duration_s": duration,
        "sample_s": sample,
        "scenarios": scenarios,
        "earth_gravity_degree": model.harmonics.degree,
        "rtol": knob("OBS_INTEGRATOR_RTOL", 1e-11),
        "position_atol_m": knob("OBS_POSITION_ATOL_M", 0.001),
        "velocity_atol_m_s": knob("OBS_VELOCITY_ATOL_M_S", 1e-9),
        "max_step_s": knob("OBS_INTEGRATOR_MAX_STEP_S", 1800.0),
        "checkpoint_s": knob("OBS_ROMAN_CHECKPOINT_S", 86400.0),
        "refinement_factor": refinement,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "spiceypy": spiceypy.__version__,
    }
    identity.update(
        holdout_s=holdout_s,
        gravity_fast_legendre_max_degree=model.harmonics.fast_degree,
        gravity_pole_cosine=knob("OBS_GRAVITY_POLE_COSINE", 1e-6),
        gravity_pole_difference_fraction=knob("OBS_GRAVITY_POLE_DIFFERENCE_FRACTION", 1e-6),
    )
    identity["validation_tolerances"] = {
        "position_convergence_m": knob("OBS_ROMAN_CONVERGENCE_POSITION_M", 100.0),
        "velocity_convergence_m_s": knob("OBS_ROMAN_CONVERGENCE_VELOCITY_M_S", 0.0001),
        "frame_position_m": knob("OBS_DESIGN_FRAME_POSITION_TOL_M", 0.001),
        "force_agreement_m_s2": knob("OBS_ROMAN_FORCE_AGREEMENT_M_S2", 1e-16),
    }
    branch = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = out / branch
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        record = json.loads(manifest_path.read_text())
        if record["identity"] != identity or any(sha256(row["path"]) != row["sha256"] for row in record["artifacts"]):
            raise ValueError("prediction cache identity changed")
        print(f"Roman prediction cache hit path={manifest_path}", flush=True)
        return record
    atomic_json(directory / "identity.json", identity)
    snapshots = directory / "source"
    snapshots.mkdir(exist_ok=True)
    for path in files:
        if path.suffix in (".py", ".json") and path.is_relative_to(package_root()):
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != identity["files"][str(path)]:
                raise ValueError("source changed while preparing prediction identity")
            target = snapshots / path.name
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(payload)
            temporary.replace(target)
    values, numerics = model.integrate(model.seed_et, initial, times, scenarios, directory / "nominal")
    refined, convergence = model.integrate(model.seed_et, initial, times, scenarios, directory / "refined", refinement)
    holdout_start = model.seed_et - holdout_s
    if holdout_start < model.times[0]:
        raise ValueError("holdout extends before official source coverage")
    holdout_times = np.r_[np.arange(holdout_start, model.seed_et, sample), model.seed_et]
    holdout, holdout_numerics = model.integrate(
        holdout_start, model.reference_state(holdout_start)[None, :], holdout_times, scenarios[:1], directory / "holdout", refinement
    )
    expected = np.array([model.reference_state(float(et)) for et in holdout_times])
    source_states = np.array([model.reference_state(float(et)) for et in model.times])
    epochs = np.r_[model.times, times[1:]]
    states = np.vstack((source_states, refined[1:, 0]))
    frames = {"barycentric": states[:, :3]}
    origin_states = {}
    for body in ("Sun", "Earth", "Moon"):
        body_record = reference.bodies[reference.indices[body]]
        origin_states[body] = np.array([spiceypy.spkezr(str(body_record["spice_id"]), float(et), "ECLIPJ2000", "NONE", "0")[0] for et in epochs]) * 1000.0
    for frame, body in [("heliocentric", "Sun"), ("earth", "Earth"), ("moon", "Moon")]:
        frames[frame] = states[:, :3] - origin_states[body][:, :3]
    earth = origin_states["Earth"] - origin_states["Sun"]
    x = earth[:, :3] / np.linalg.norm(earth[:, :3], axis=1)[:, None]
    z = np.cross(earth[:, :3], earth[:, 3:])
    z /= np.linalg.norm(z, axis=1)[:, None]
    y = np.cross(z, x)
    relative = frames["earth"]
    frames["sun_earth_rotating"] = np.stack([np.sum(relative * axis, axis=1) for axis in (x, y, z)], axis=1)
    output = directory / "prediction.npz"
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            et=epochs,
            state_ssb_eclipj2000=states,
            prediction_et=times,
            ensemble_ssb_eclipj2000=refined,
            convergence_difference=refined - values,
            holdout_et=holdout_times,
            holdout_predicted=holdout[:, 0],
            holdout_reference=expected,
            **frames,
        )
    temporary.replace(output)
    csv = directory / "states.csv"
    temporary = csv.with_suffix(".tmp")
    np.savetxt(
        temporary,
        np.column_stack((epochs, states, epochs > model.seed_et)),
        delimiter=",",
        header="et_tdb_s,x_ssb_m,y_ssb_m,z_ssb_m,vx_ssb_m_s,vy_ssb_m_s,vz_ssb_m_s,conditional_prediction",
        comments="",
    )
    temporary.replace(csv)
    mu = reference.body_mu[reference.indices["Earth"]] / reference.body_mu[reference.indices["Sun"]]
    l2_approximation = np.linalg.norm(earth[:, :3], axis=1) * (mu / 3) ** (1 / 3)
    l2_distance = np.linalg.norm(relative - l2_approximation[:, None] * x, axis=1)
    record = {
        "schema": "observatory-conditional-prediction-v1",
        "body": model.body,
        "branch": branch,
        "identity": identity,
        "classification": configuration["classification"],
        "qualification": configuration["future_maneuvers"],
        "uncertainty": configuration["uncertainty"],
        "source_page": model.audit["source"]["url"],
        "source": model.audit["source"],
        "source_csv": str(model.source_path),
        "source_csv_sha256": sha256(model.source_path),
        "path": str(output),
        "sha256": sha256(output),
        "scenarios": scenarios,
        "reference_rows": len(model.times),
        "prediction_rows": len(times),
        "seam_index": len(model.times) - 1,
        "seam": {
            "et": model.seed_et,
            "clock": reference.clock(model.seed_et),
            "initial_state_ssb_m_m_s": model.seed.tolist(),
            "position_jump_m": float(np.linalg.norm(refined[0, 0, :3] - source_states[-1, :3])),
            "velocity_jump_m_s": float(np.linalg.norm(refined[0, 0, 3:] - source_states[-1, 3:])),
        },
        "coverage": {
            "start": reference.clock(float(epochs[0])),
            "prediction_start": reference.clock(float(times[0])),
            "end": reference.clock(float(times[-1])),
        },
        "force_model": "existing ephemeris-driven point masses, Earth EGM96, configured cannonball SRP with Earth/Moon shadowing; no post-seed thrust, stationkeeping or relativistic spacecraft term",
        "solver_ownership": "offline conditional prediction only; no mutation of live physical state",
        "srp_coefficient_m2_kg": model.coefficient,
        "srp_source": reference.config["srp"][model.body],
        "numerics": {"ensemble": numerics, "refined": convergence, "holdout": holdout_numerics},
        "l2_context": {
            "approximation": "instantaneous Hill estimate along Sun-Earth axis; marker diagnostic, not an equilibrium solver or a controlled-orbit target",
            "final_distance_m": float(l2_distance[-1]),
            "maximum_distance_after_seam_m": float(l2_distance[len(model.times) - 1 :].max()),
            "stationkeeping_validated": False,
        },
        "artifacts": [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in (output, csv, directory / "identity.json")],
        "utc": utc(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "acceptance": "pending numerical and source validation; conditional sensitivity is never an operational mission prediction",
    }
    atomic_json(manifest_path, record)
    atomic_json(out / "latest.json", {"schema": "observatory-conditional-prediction-index-v1", "manifest": str(manifest_path), "sha256": sha256(manifest_path)})
    print(f"Roman conditional prediction prepared path={manifest_path} reference_rows={len(model.times)} prediction_rows={len(times)}", flush=True)
    return record


def propulsion_resources(vehicle, command, previous=None):
    """Charge a firing against the same fixed engine bank over the complete modeled history."""
    from .common import knob

    previous = {} if previous is None else previous
    count = int(vehicle["active_engine_count"])
    duration = float(command["duration_s"])
    thrust = float(command["thrust_n"])
    used = {name: float(previous.get(name, 0.0)) for name in ("engine_on_time_s", "engine_impulse_n_s", "engine_firings", "propellant_used_kg")}
    if not np.isfinite(list(used.values())).all() or min(used.values()) < 0 or used["engine_firings"] != int(used["engine_firings"]):
        raise ValueError("invalid cumulative propulsion history")
    if previous and previous.get("active_engine_count") != count:
        raise ValueError("cumulative propulsion history changed the fixed engine bank")
    initial_inventory = float(previous.get("initial_inventory_mass_kg", vehicle["initial_mass_kg"]))
    if abs(initial_inventory - used["propellant_used_kg"] - vehicle["initial_mass_kg"]) > knob("OBS_ROMAN_BURN_MASS_TOL_KG", 1e-6):
        raise ValueError("cumulative propulsion history does not match current mass")
    if not np.isfinite([duration, thrust]).all() or duration <= 0 or thrust < 0 or count <= 0:
        raise ValueError("invalid propulsion resource command")
    firing = bool(thrust)
    used["engine_on_time_s"] += duration if firing else 0.0
    used["engine_impulse_n_s"] += thrust * duration / count
    used["engine_firings"] += int(firing)
    used["propellant_used_kg"] += thrust * duration / (command["specific_impulse_s"] * vehicle["standard_gravity_m_s2"])
    limits = {"engine_impulse_n_s": vehicle["engine_total_impulse_n_s"]}
    if "engine_total_on_time_s" in vehicle:
        limits["engine_on_time_s"] = vehicle["engine_total_on_time_s"]
    if "engine_firing_count_limit" in vehicle:
        limits["engine_firings"] = vehicle["engine_firing_count_limit"]
    if any(not np.isfinite(value) or value <= 0 for value in limits.values()):
        raise ValueError("invalid cumulative propulsion limits")
    for name, limit in limits.items():
        if used[name] > limit:
            raise ValueError(f"cumulative propulsion limit exceeded: {name} detected={used[name]} configured={limit}")
    return {
        **used,
        "engine_firings": int(used["engine_firings"]),
        "initial_inventory_mass_kg": initial_inventory,
        "remaining_mass_kg": initial_inventory - used["propellant_used_kg"],
        "active_engine_count": count,
        "limits": limits,
        "bank_policy": "same fixed parallel engine bank; no reset or undocumented engine rotation",
    }


def finite_burn(model, start, initial, vehicle, command, directory, force_identity, method="DOP853", refinement=1.0):
    """Propagate one sourced constant-resultant maneuver without an impulsive state change."""
    import hashlib
    import time

    from scipy.integrate import solve_ivp

    from .common import atomic_json, knob, utc

    state = np.asarray(initial, dtype=float)
    direction = np.asarray(command["direction_eclipj2000"], dtype=float)
    dry = float(vehicle["dry_mass_kg"])
    mass = float(vehicle["initial_mass_kg"])
    fuel = float(vehicle["propellant_capacity_kg"])
    reserve = float(vehicle["reserve_kg"])
    g0 = float(vehicle["standard_gravity_m_s2"])
    duration = float(command["duration_s"])
    thrust = float(command["thrust_n"])
    isp = float(command["specific_impulse_s"])
    count = int(vehicle["active_engine_count"])
    if state.shape != (6,) or direction.shape != (3,) or not np.isfinite(state).all() or not np.isfinite(direction).all():
        raise ValueError("finite-burn six-state/direction must be finite")
    if (
        not np.isfinite([start, dry, mass, fuel, reserve, g0, duration, thrust, isp, refinement]).all()
        or min(dry, mass, g0, duration, isp, refinement) <= 0
        or min(fuel, reserve, thrust) < 0
    ):
        raise ValueError("invalid finite-burn physical inputs")
    if not dry + reserve <= mass <= dry + fuel or reserve > fuel:
        raise ValueError("finite-burn dry mass, inventory and reserve are inconsistent")
    if count != vehicle["active_engine_count"] or not 0 < count <= vehicle["available_engine_count"]:
        raise ValueError("finite-burn engine-bank count is invalid")
    if abs(np.linalg.norm(direction) - 1) > knob("OBS_BURN_DIRECTION_TOL", 1e-12):
        raise ValueError("finite-burn direction is not a unit vector")
    low, high = vehicle["engine_thrust_range_n"]
    isp_low, isp_high = vehicle["specific_impulse_range_s"]
    if thrust and not low <= thrust / count <= high:
        raise ValueError("finite-burn thrust exceeds configured engine range")
    if not isp_low <= isp <= isp_high:
        raise ValueError("finite-burn specific impulse exceeds sourced range")
    if thrust and duration > vehicle["single_firing_limit_s"]:
        raise ValueError("finite-burn duration exceeds sourced single-firing limit")
    impulse = thrust * duration
    consumed = impulse / (isp * g0)
    if impulse > count * vehicle["engine_total_impulse_n_s"]:
        raise ValueError("finite-burn impulse exceeds configured engine life")
    if consumed > mass - dry - reserve:
        raise ValueError("finite-burn command exhausts available propellant or reserve")
    resources = propulsion_resources(vehicle, command, vehicle.get("resource_history"))
    sample = knob("OBS_ROMAN_BURN_SAMPLE_S", 10.0)
    step = knob("OBS_ROMAN_BURN_STEP_S", 30.0) * refinement
    rtol = knob("OBS_ROMAN_BURN_RTOL", 1e-12) * refinement
    atol = np.r_[
        [knob("OBS_ROMAN_BURN_POSITION_ATOL_M", 0.0001) * refinement] * 3,
        [knob("OBS_ROMAN_BURN_VELOCITY_ATOL_M_S", 1e-10) * refinement] * 3,
        knob("OBS_ROMAN_BURN_MASS_ATOL_KG", 1e-9) * refinement,
    ]
    if min(sample, step, rtol) <= 0 or not np.isfinite([sample, step, rtol]).all() or np.any(atol <= 0) or not np.isfinite(atol).all():
        raise ValueError("finite-burn numerical controls must be positive and finite")
    limit = knob("OBS_ROMAN_BURN_MASS_TOL_KG", 1e-6)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("finite-burn mass acceptance must be positive and finite")
    identity = {
        "start_et": float(start),
        "initial_state": state.tolist(),
        "vehicle": vehicle,
        "command": command,
        "force_identity": force_identity,
        "method": method,
        "refinement": refinement,
        "sample_s": sample,
        "max_step_s": step,
        "rtol": rtol,
        "atol": atol.tolist(),
        "mass_acceptance_kg": limit,
        "module_sha256": sha256(__file__),
    }
    directory = Path(directory) / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "result.json"
    if receipt.is_file():
        record = json.loads(receipt.read_text())
        if record["identity"] != identity or sha256(record["path"]) != record["sha256"]:
            raise ValueError("finite-burn cache changed")
        if record.get("status") != "passed" or not record["mass_error_kg"] <= limit:
            raise ValueError(f"cached finite-burn mass accounting failed: {receipt}")
        print(f"Roman finite burn cache hit path={receipt} age_s={time.time() - receipt.stat().st_mtime:.3f}", flush=True)
        with np.load(record["path"], allow_pickle=False) as saved:
            return saved["et"], saved["state"], record
    initial7 = np.r_[state, mass]
    flow = thrust / (isp * g0)
    began = time.perf_counter()
    last = began
    heartbeat = knob("OBS_ROMAN_BURN_HEARTBEAT_S", 10.0)

    def restore(t, local):
        absolute = np.asarray(local) + initial7
        absolute[:3] += state[3:] * t
        return absolute

    def rhs(t, local):
        nonlocal last
        absolute = restore(t, local)
        current_mass = absolute[6]
        if current_mass <= 0:
            raise ValueError("finite-burn mass became nonpositive")
        coefficient = model.coefficient * mass / current_mass
        acceleration = model.acceleration(start + t, absolute[None, :3], np.array([coefficient]))[0] + thrust / current_mass * direction
        now = time.perf_counter()
        if now - last >= heartbeat:
            atomic_json(directory / "heartbeat.json", {"utc": utc(), "elapsed_s": now - began, "completed_s": t, "target_s": duration})
            last = now
            print(f"Roman finite burn progress method={method} elapsed_s={now - began:.3f} completed_s={t:.6f} target_s={duration:.6f}", flush=True)
        return np.r_[local[3:6], acceleration, -flow]

    offsets = np.r_[np.arange(0, duration, sample), duration]
    print(f"Roman finite burn start method={method} thrust_n={thrust} isp_s={isp} mass_kg={mass} duration_s={duration} output={directory}", flush=True)
    solution = solve_ivp(rhs, (0.0, duration), np.zeros(7), method=method, rtol=rtol, atol=atol, max_step=step, t_eval=offsets)
    if not solution.success:
        raise RuntimeError(solution.message)
    values = np.array([restore(float(t), v) for t, v in zip(solution.t, solution.y.T, strict=False)])
    epochs = start + solution.t
    if not np.array_equal(values[0], initial7):
        raise ValueError("finite-burn start changed the supplied state")
    mass_error = float(np.max(np.abs(values[:, 6] - (mass - flow * solution.t))))
    path = directory / "states.npz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, et=epochs, elapsed_s=solution.t, state=values, local_state=solution.y.T)
    temporary.replace(path)
    csv = directory / "states.csv"
    temporary = csv.with_suffix(".tmp")
    np.savetxt(temporary, np.c_[epochs, values], delimiter=",", header="et_tdb_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,mass_kg", comments="")
    temporary.replace(csv)
    record = {
        "identity": identity,
        "status": "passed" if mass_error <= limit else "failed",
        "path": str(path),
        "sha256": sha256(path),
        "csv": str(csv),
        "csv_sha256": sha256(csv),
        "mass_error_kg": mass_error,
        "mass_tolerance_kg": limit,
        "propellant_used_kg": float(mass - values[-1, 6]),
        "propellant_remaining_kg": float(values[-1, 6] - dry),
        "impulse_n_s": impulse,
        "ideal_thrust_delta_v_m_s": float(isp * g0 * np.log(mass / (mass - consumed))),
        "evaluations": solution.nfev,
        "elapsed_s": time.perf_counter() - began,
        "utc": utc(),
        "qualification": "translation and fuel only; constant inertial resultant with ideal torque balance; no attitude, electrical, thermal, blowdown or stationkeeping acceptance",
    }
    record["resource_history"] = resources
    atomic_json(receipt, record)
    if record["status"] != "passed":
        raise ValueError(f"finite-burn mass accounting failed: {record}")
    print(f"Roman finite burn complete method={method} propellant_kg={record['propellant_used_kg']} mass_error_kg={mass_error} path={receipt}", flush=True)
    return epochs, values, record


def validated_arrival(path):
    """Require the independently solved event receipt and its exact retained source state."""
    path = Path(path).resolve()
    validation = json.loads(path.read_text())
    event_path = Path(validation["source"])
    required = ("exact_source_seed", "event_refinement", "independent_full_arc_dynamics", "independently_solved_rk45_event", "independent_complete_horizon")
    if validation.get("status") != "passed" or not all(validation.get("checks", {}).get(key) is True for key in required):
        raise ValueError("finite-burn seed requires independently accepted full source-to-event validation")
    if sha256(event_path) != validation["source_sha256"]:
        raise ValueError("finite-burn arrival event receipt changed")
    event = json.loads(event_path.read_text())
    arc = event["arcs"][0]
    if sha256(arc["path"]) != arc["sha256"]:
        raise ValueError("finite-burn source arc changed")
    with np.load(arc["path"], allow_pickle=False) as saved:
        et = float(saved["et"][-1])
        state = saved["state"][-1].copy()
    if et != arc["crossing_et"] or not np.array_equal(state, event["arriving_state"]):
        raise ValueError("finite-burn arrival state differs from source arc")
    parent = json.loads((event_path.parent / "identity.json").read_text())
    boundary = parent.get("boundary_seed", {})
    if boundary.get("frame") != "ECLIPJ2000" or boundary.get("solver_origin") != "SSB":
        raise ValueError("finite-burn arrival frame/origin is unverified")
    return (
        et,
        state,
        {
            "validation": str(path),
            "validation_sha256": sha256(path),
            "event": str(event_path),
            "event_sha256": sha256(event_path),
            "arc": arc,
            "parent_identity": parent,
        },
    )


class ControlledDesign:
    def __init__(self, model, configuration, directory):
        from .common import knob

        self.model = model
        self.configuration = configuration
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sample = knob("OBS_ROMAN_PREDICTION_SAMPLE_S", 3600.0)
        self.refinement = knob("OBS_ROMAN_CONTROL_REFINEMENT", 0.5)
        self.horizon = knob("OBS_ROMAN_CROSSING_HORIZON_DAYS", 200.0) * 86400.0
        self.event_tolerance = knob("OBS_ROMAN_EVENT_POSITION_M", 0.001)

    def basis(self, et):
        import spiceypy as spice

        earth = np.array(spice.spkezr("399", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
        sun = np.array(spice.spkezr("10", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
        relative = earth - sun
        x = relative[:3] / np.linalg.norm(relative[:3])
        z = np.cross(relative[:3], relative[3:])
        z /= np.linalg.norm(z)
        return np.array([x, np.cross(z, x), z]), earth

    def rotating_state(self, et, state):
        from .common import knob

        interval = knob("OBS_ROMAN_FRAME_DIFFERENCE_S", 30.0)
        basis, earth = self.basis(et)
        derivative = (
            -self.basis(et + 2 * interval)[0] + 8 * self.basis(et + interval)[0] - 8 * self.basis(et - interval)[0] + self.basis(et - 2 * interval)[0]
        ) / (12 * interval)
        relative = np.asarray(state) - earth
        return np.r_[basis @ relative[:3], basis @ relative[3:] + derivative @ relative[:3]]

    def libration_state(self, et, state):
        import spiceypy as spice
        from scipy.optimize import brentq

        reference = self.model.reference
        earth_index = reference.indices["Earth"]
        sun_index = reference.indices["Sun"]
        mu = reference.body_mu[earth_index] / (reference.body_mu[earth_index] + reference.body_mu[sun_index])
        if not hasattr(self, "_l2_fraction"):
            self._l2_fraction = brentq(
                lambda distance: (1 - mu) / (1 + distance) ** 2 + mu / distance**2 - (1 - mu + distance), np.cbrt(mu / 3) / 2, np.cbrt(mu / 3) * 2
            )
        basis, earth = self.basis(et)
        sun = np.array(spice.spkezr("10", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
        relative = earth - sun
        radius = np.linalg.norm(relative[:3])
        radial = float(relative[:3] @ relative[3:] / radius)
        value = self.rotating_state(et, state).copy()
        value[0] -= self._l2_fraction * radius
        value[3] -= self._l2_fraction * radial
        return value

    def arc(self, start, initial, end, direction=0, refinement=None):
        import hashlib
        import time

        from scipy.integrate import solve_ivp

        from .common import atomic_json, knob, utc

        refinement = self.refinement if refinement is None else refinement
        numerics = {
            "checkpoint_s": knob("OBS_ROMAN_CHECKPOINT_S", 86400.0),
            "max_step_s": knob("OBS_INTEGRATOR_MAX_STEP_S", 1800.0) * refinement,
            "rtol": knob("OBS_INTEGRATOR_RTOL", 1e-11) * refinement,
            "position_atol_m": knob("OBS_POSITION_ATOL_M", 0.001) * refinement,
            "velocity_atol_m_s": knob("OBS_VELOCITY_ATOL_M_S", 1e-9) * refinement,
            "frame_difference_s": knob("OBS_ROMAN_FRAME_DIFFERENCE_S", 30.0),
        }
        numerics.update(getattr(self.model, "integrator_controls", {}))
        numerics["method"] = getattr(self.model, "integration_method", "DOP853")
        identity = {
            "start": float(start),
            "initial": np.asarray(initial).tolist(),
            "end": float(end),
            "direction": direction,
            "refinement": refinement,
            "sample": self.sample,
            "numerics": numerics,
            "force_identity": getattr(self.model, "force_identity", {}),
            "coefficient_m2_kg": self.model.coefficient,
            "module_sha256": sha256(__file__),
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = self.directory / "arcs" / key
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "result.json"
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record["identity"] != identity or sha256(record["path"]) != record["sha256"]:
                raise ValueError("controlled arc cache changed")
            print(f"Roman controlled arc cache hit path={receipt} age_s={time.time() - receipt.stat().st_mtime:.3f}", flush=True)
            with np.load(record["path"]) as data:
                return data["et"], data["state"], record
        began = time.perf_counter()
        state = np.asarray(initial, dtype=float).copy()
        epochs = [float(start)]
        values = [state.copy()]
        cursor = float(start)
        evaluations = 0
        crossing = None
        checkpoint = directory / "checkpoint.json"
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_text())
            if saved["identity"] != identity or sha256(saved["path"]) != saved["sha256"]:
                raise ValueError("controlled arc checkpoint identity changed")
            with np.load(saved["path"], allow_pickle=False) as data:
                epochs = data["et"].tolist()
                values = list(data["state"])
            cursor = float(saved["completed_et"])
            state = np.asarray(values[-1]).copy()
            evaluations = int(saved["evaluations"])
            crossing = saved["crossing_et"]
            if epochs[0] != start or epochs[-1] != cursor or not np.array_equal(values[0], initial) or not np.all(np.diff(epochs) > 0):
                raise ValueError("controlled arc checkpoint state/epochs differ")
            print(f"Roman controlled arc resume checkpoint={checkpoint} completed_et={cursor} target_et={end}", flush=True)
        stride = numerics["checkpoint_s"]
        step = numerics["max_step_s"]
        rtol = numerics["rtol"]
        atol = np.r_[[numerics["position_atol_m"]] * 3, [numerics["velocity_atol_m_s"]] * 3]
        while cursor < end and crossing is None:
            finish = min(cursor + stride, end)
            origin = state.copy()
            chunk_start = cursor

            def restore(et, local):
                absolute = np.asarray(local) + origin
                absolute[:3] += origin[3:] * (et - chunk_start)
                return absolute

            def rhs(et, local):
                absolute = restore(et, local)
                acceleration = self.model.acceleration(et, absolute[None, :3], np.array([self.model.coefficient]))[0]
                return np.r_[local[3:], acceleration]

            def plane(et, local):
                basis, earth = self.basis(et)
                return float(basis[1] @ (restore(et, local)[:3] - earth[:3]))

            plane.terminal = True
            plane.direction = float(direction)
            solution = solve_ivp(
                rhs,
                (cursor, finish),
                np.zeros(6),
                method=numerics["method"],
                rtol=rtol,
                atol=atol,
                max_step=step,
                dense_output=True,
                events=plane if direction else None,
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            cursor = float(solution.t[-1])
            state = restore(cursor, solution.y[:, -1])
            evaluations += solution.nfev
            selected = np.arange(start + (np.floor((chunk_start - start) / self.sample) + 1) * self.sample, cursor, self.sample)
            for et in selected:
                if et > epochs[-1]:
                    epochs.append(float(et))
                    values.append(restore(float(et), solution.sol(float(et))))
            if cursor > epochs[-1]:
                epochs.append(cursor)
                values.append(state.copy())
            crossing = float(solution.t_events[0][0]) if direction and len(solution.t_events[0]) else None
            checkpoint_path = directory / f"checkpoint_{cursor.hex()}.npz"
            temporary = checkpoint_path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, et=np.array(epochs), state=np.array(values))
            temporary.replace(checkpoint_path)
            atomic_json(
                checkpoint,
                {
                    "identity": identity,
                    "path": str(checkpoint_path),
                    "sha256": sha256(checkpoint_path),
                    "completed_et": cursor,
                    "evaluations": evaluations,
                    "crossing_et": crossing,
                    "utc": utc(),
                },
            )
            atomic_json(
                directory / "heartbeat.json",
                {
                    "utc": utc(),
                    "completed_et": cursor,
                    "target_et": end,
                    "elapsed_s": time.perf_counter() - began,
                    "evaluations": evaluations,
                    "crossing_et": crossing,
                },
            )
            print(
                f"Roman controlled arc progress completed_et={cursor} target_et={end} evaluations={evaluations} crossing_et={crossing} checkpoint={checkpoint}",
                flush=True,
            )
            if crossing is not None:
                break
        if direction and crossing is None:
            raise ValueError(f"no requested rotating-plane crossing before {self.model.reference.clock(end)}")
        path = directory / "states.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, et=np.array(epochs), state=np.array(values))
        temporary.replace(path)
        record = {
            "identity": identity,
            "path": str(path),
            "sha256": sha256(path),
            "crossing_et": crossing,
            "evaluations": evaluations,
            "elapsed_s": time.perf_counter() - began,
            "utc": utc(),
            "integration_frame": "daily translated and linearly moving inertial coordinates; exact same physical acceleration; no force approximation",
        }
        atomic_json(receipt, record)
        print(f"Roman controlled arc completed crossing={crossing} evaluations={evaluations} elapsed_s={record['elapsed_s']:.3f} path={receipt}", flush=True)
        return np.array(epochs), np.array(values), record

    def crossing(self, start, state, refinement=None):
        rotating = self.rotating_state(start, state)
        direction = -int(np.sign(rotating[1])) if abs(rotating[1]) > self.event_tolerance else -int(np.sign(rotating[4]))
        if not direction:
            raise ValueError("rotating-plane event is tangential; crossing direction is undefined")
        return self.arc(start, state, start + self.horizon, direction, refinement)

    def insertion(self, et, state):
        import os

        from scipy.optimize import minimize

        from .common import atomic_json, knob, utc

        basis, _ = self.basis(et)
        rotating = self.libration_state(et, state)
        constraints = self.configuration["historical_constraints"]
        budget = knob("OBS_ROMAN_LOI_BUDGET_M_S", float(constraints["loi_budget_m_s"]))
        vertical = knob("OBS_ROMAN_INITIAL_VZ_LIMIT_M_S", float(constraints.get("initial_abs_vz_m_s", 5.0)))
        tolerance = knob("OBS_ROMAN_TARGET_VELOCITY_M_S", 0.01)
        rows = []
        cache = {}

        def evaluate(delta):
            key = tuple(delta)
            if key in cache:
                return cache[key]
            post = state.copy()
            post[3:] += basis.T @ delta
            times, states, receipt = self.crossing(et, post)
            result = self.libration_state(float(times[-1]), states[-1])
            residual = result[[3, 5]]
            row = {
                "parameters": delta.tolist(),
                "delta_rotating_m_s": delta.tolist(),
                "residual_m_s": residual.tolist(),
                "next_crossing_et": float(times[-1]),
                "arc": receipt,
                "utc": utc(),
            }
            rows.append(row)
            cache[key] = residual
            atomic_json(
                self.directory / "shooting.json",
                {
                    "iterations": rows,
                    "target": "minimum impulse with next crossing vx=vz=0, source-permitted bounded initial vz, and total impulse budget",
                    "tolerance_m_s": tolerance,
                    "initial_vz_limit_m_s": vertical,
                },
            )
            print(f"Roman insertion targeting evaluations={len(rows)} dv_rotating_m_s={delta.tolist()} residual_m_s={residual.tolist()}", flush=True)
            return residual

        initial = np.array([-rotating[3], 0.0, -rotating[5]])
        seed = os.environ.get("OBS_ROMAN_INSERTION_SEED")
        if seed:
            seed_record = json.loads(Path(seed).read_text())
            initial = np.asarray(seed_record["candidate"]["delta_rotating_m_s"], dtype=float)
            if initial.shape != (3,) or not np.isfinite(initial).all():
                raise ValueError("insertion optimizer seed is not a finite velocity vector")
        inequalities = [
            {"type": "ineq", "fun": lambda delta: budget**2 - float(delta @ delta), "jac": lambda delta: -2 * delta},
            {
                "type": "ineq",
                "fun": lambda delta: vertical**2 - (rotating[5] + delta[2]) ** 2,
                "jac": lambda delta: np.array([0.0, 0.0, -2 * (rotating[5] + delta[2])]),
            },
        ]
        solution = minimize(
            lambda delta: float(delta @ delta) / budget**2,
            initial,
            jac=lambda delta: 2 * delta / budget**2,
            method="SLSQP",
            constraints=[{"type": "eq", "fun": evaluate}, *inequalities],
            bounds=[(-budget, budget)] * 3,
            options={
                "ftol": knob("OBS_ROMAN_SHOOT_FTOL", 1e-7),
                "eps": knob("OBS_ROMAN_SHOOT_DIFFERENCE_M_S", 0.01),
                "maxiter": knob("OBS_ROMAN_SHOOT_MAX_EVALUATIONS", 30),
            },
        )
        delta = solution.x
        residual = evaluate(delta)
        initial_vertical = float(rotating[5] + delta[2])
        passed = bool(np.max(np.abs(residual)) <= tolerance and np.linalg.norm(delta) <= budget and abs(initial_vertical) <= vertical + tolerance)
        result = {
            "status": "passed" if passed else "failed",
            "delta_rotating_m_s": delta.tolist(),
            "delta_inertial_m_s": (basis.T @ delta).tolist(),
            "delta_v_m_s": float(np.linalg.norm(delta)),
            "budget_m_s": budget,
            "initial_rotating_vz_m_s": initial_vertical,
            "initial_vz_limit_m_s": vertical,
            "target_residual_m_s": residual.tolist(),
            "tolerance_m_s": tolerance,
            "optimizer_success": bool(solution.success),
            "optimizer_message": solution.message,
            "evaluations": len(rows),
            "qualification": "minimum-burn impulsive engineering family; position continuous, velocity discontinuous by the recorded impulse; source-permitted initial vertical velocity is bounded rather than forced to zero; not commanded flight maneuvers or finite-thrust acceptance",
        }
        atomic_json(self.directory / "insertion.json", result)
        if not passed:
            raise ValueError(f"insertion differential correction failed: {result}")
        return result


class FiniteBurnTarget:
    def __init__(self, model, configuration, start, state, vehicle, command, directory, force_identity):
        import copy

        from .common import knob

        self.model = model
        self.configuration = configuration
        self.start = float(start)
        self.state = np.asarray(state).copy()
        self.vehicle = copy.deepcopy(vehicle)
        self.command = copy.deepcopy(command)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.force_identity = force_identity
        self.design = ControlledDesign(model, configuration, self.directory / "context")
        self.basis = self.design.basis(start)[0]
        self.tolerance = knob("OBS_ROMAN_TARGET_VELOCITY_M_S", 0.001)
        exhaust = command["specific_impulse_s"] * vehicle["standard_gravity_m_s2"]
        mass = vehicle["initial_mass_kg"]
        flow = command["thrust_n"] / exhaust
        budget = configuration["historical_constraints"]["loi_budget_m_s"]
        self.max_duration = min(
            vehicle["single_firing_limit_s"],
            mass * (-np.expm1(-budget / exhaust)) / flow,
            (mass - vehicle["dry_mass_kg"] - vehicle["reserve_kg"]) / flow,
            vehicle["active_engine_count"] * vehicle["engine_total_impulse_n_s"] / command["thrust_n"],
        )
        history = vehicle.get("resource_history", {})
        self.max_duration = min(
            self.max_duration,
            vehicle["active_engine_count"] * (vehicle["engine_total_impulse_n_s"] - history.get("engine_impulse_n_s", 0.0)) / command["thrust_n"],
        )
        if "engine_total_on_time_s" in vehicle:
            self.max_duration = min(self.max_duration, vehicle["engine_total_on_time_s"] - history.get("engine_on_time_s", 0.0))
        if "engine_firing_count_limit" in vehicle and history.get("engine_firings", 0) >= vehicle["engine_firing_count_limit"]:
            raise ValueError("finite-burn target exhausted cumulative firing count")
        self.min_duration = knob("OBS_ROMAN_BURN_MIN_DURATION_S", 1.0)
        self.records = []
        if not 0 < self.min_duration < self.max_duration:
            raise ValueError("finite-burn target has no permitted duration interval")

    def parameters(self):
        return np.array([self.command["duration_s"] / self.max_duration, 0.0, 0.0])

    def direction(self, steering):
        center = np.asarray(self.command["direction_eclipj2000"])
        a, b = np.asarray(steering, dtype=float)
        if not np.isfinite([a, b]).all():
            raise ValueError("finite-burn steering coordinates must be finite")
        if a == 0 and b == 0:
            return center.copy()
        axis = np.eye(3)[int(np.argmin(np.abs(center)))]
        first = np.cross(center, axis)
        first /= np.linalg.norm(first)
        second = np.cross(center, first)
        radius = a * a + b * b
        direction = ((1 - radius) * center + 2 * a * first + 2 * b * second) / (1 + radius)
        if not np.isfinite(direction).all():
            raise ValueError("finite-burn steering exceeded numerical chart coverage")
        return direction

    def evaluate(self, parameters):
        parameters = np.asarray(parameters, dtype=float)
        duration = float(parameters[0] * self.max_duration)
        if parameters.shape != (3,) or not np.isfinite(parameters).all() or not self.min_duration <= duration <= self.max_duration:
            raise ValueError("finite-burn target parameters exceed the physical duration interval")
        command = {**self.command, "duration_s": duration, "direction_eclipj2000": self.direction(parameters[1:]).tolist()}
        command.pop("requested_integrated_thrust_vector_m_s", None)
        command["derivation"] = "finite-duration steering trial about the supplied feasible seed; no impulsive state change"
        return self._evaluate(command, parameters, "duration and seed-centered stereographic direction")

    def vector_limits(self):
        exhaust = self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"]
        flow = self.command["thrust_n"] / exhaust
        mass = self.vehicle["initial_mass_kg"]
        return -exhaust * np.log1p(-flow * np.array([self.min_duration, self.max_duration]) / mass)

    def vector_command(self, vector):
        vector = np.asarray(vector, dtype=float)
        magnitude = float(np.linalg.norm(vector))
        minimum, maximum = self.vector_limits()
        if vector.shape != (3,) or not np.isfinite(vector).all() or not minimum <= magnitude <= maximum:
            raise ValueError("physical burn vector exceeds the permitted integrated-thrust interval")
        exhaust = self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"]
        flow = self.command["thrust_n"] / exhaust
        duration = self.vehicle["initial_mass_kg"] * (-np.expm1(-magnitude / exhaust)) / flow
        duration = float(np.clip(duration, self.min_duration, self.max_duration))
        return {
            **self.command,
            "duration_s": duration,
            "direction_eclipj2000": (vector / magnitude).tolist(),
            "derivation": "physical integrated-thrust delta-v vector mapped to finite firing duration by the rocket equation; no impulsive state change",
            "requested_integrated_thrust_vector_m_s": vector.tolist(),
        }

    def evaluate_vector(self, vector):
        return self._evaluate(self.vector_command(vector), np.asarray(vector, dtype=float), "physical integrated-thrust delta-v vector in ECLIPJ2000, m/s")

    def numerical_identity(self):
        from .common import knob

        defaults = {
            "OBS_ROMAN_CONTROL_REFINEMENT": 0.5,
            "OBS_ROMAN_PREDICTION_SAMPLE_S": 3600.0,
            "OBS_ROMAN_CROSSING_HORIZON_DAYS": 200.0,
            "OBS_ROMAN_CHECKPOINT_S": 86400.0,
            "OBS_INTEGRATOR_MAX_STEP_S": 1800.0,
            "OBS_INTEGRATOR_RTOL": 1e-11,
            "OBS_POSITION_ATOL_M": 0.001,
            "OBS_VELOCITY_ATOL_M_S": 1e-9,
            "OBS_ROMAN_FRAME_DIFFERENCE_S": 30.0,
            "OBS_ROMAN_BURN_SAMPLE_S": 10.0,
            "OBS_ROMAN_BURN_STEP_S": 30.0,
            "OBS_ROMAN_BURN_RTOL": 1e-12,
            "OBS_ROMAN_BURN_POSITION_ATOL_M": 0.0001,
            "OBS_ROMAN_BURN_VELOCITY_ATOL_M_S": 1e-10,
            "OBS_ROMAN_BURN_MASS_ATOL_KG": 1e-9,
            "OBS_ROMAN_BURN_MASS_TOL_KG": 1e-6,
        }
        defaults.update(OBS_GRAVITY_POLE_COSINE=1e-6, OBS_GRAVITY_POLE_DIFFERENCE_FRACTION=1e-6)
        return {name: knob(name, default) for name, default in defaults.items()}

    def _evaluate(self, command, parameters, parameterization):
        import copy
        import hashlib

        from .common import atomic_json, utc

        identity = {
            "parameters": parameters.tolist(),
            "parameterization": parameterization,
            "command": command,
            "force_identity": self.force_identity,
            "initial_state": self.state.tolist(),
            "initial_et": self.start,
            "vehicle": self.vehicle,
            "resolved_numerics": self.numerical_identity(),
            "integration_method": getattr(self.model, "integration_method", "DOP853"),
            "integrator_controls": getattr(self.model, "integrator_controls", {}),
            "burn_refinement": getattr(self.model, "burn_refinement", 1.0),
            "module_sha256": sha256(__file__),
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = self.directory / "candidates" / key
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "result.json"
        if receipt.is_file():
            record = json.loads(receipt.read_text())
            if record["identity"] != identity or any(sha256(record[name]["path"]) != record[name]["sha256"] for name in ("burn", "coast")):
                raise ValueError("finite-burn target candidate cache changed")
            if record["burn"].get("status") != "passed":
                raise ValueError("cached finite-burn target has a failed maneuver resource gate")
            return record
        epochs, values, burn = finite_burn(
            self.model,
            self.start,
            self.state,
            self.vehicle,
            command,
            directory / "burn",
            self.force_identity,
            getattr(self.model, "integration_method", "DOP853"),
            getattr(self.model, "burn_refinement", 1.0),
        )
        coast_model = copy.copy(self.model)
        coast_model.force_identity = self.force_identity
        coast_model.coefficient = self.model.coefficient * self.vehicle["initial_mass_kg"] / values[-1, 6]
        coast = ControlledDesign(coast_model, self.configuration, directory / "coast")
        print(
            f"Roman finite-burn target coast start parameters={parameters.tolist()} initial_et={epochs[-1]} fuel_kg={values[-1, 6] - self.vehicle['dry_mass_kg']} output={directory}",
            flush=True,
        )
        times, states, arc = coast.crossing(float(epochs[-1]), values[-1, :6])
        next_state = coast.libration_state(float(times[-1]), states[-1])
        post = coast.libration_state(float(epochs[-1]), values[-1, :6])
        residual = next_state[[3, 5]]
        record = {
            "identity": identity,
            "parameters": parameters.tolist(),
            "burn": burn,
            "coast": arc,
            "coast_mass_kg": float(values[-1, 6]),
            "post_burn_libration_state": post.tolist(),
            "next_crossing_et": float(times[-1]),
            "next_crossing_clock": self.model.reference.clock(float(times[-1])),
            "next_crossing_libration_state": next_state.tolist(),
            "residual_m_s": residual.tolist(),
            "residual_norm_m_s": float(np.linalg.norm(residual)),
            "ideal_thrust_delta_v_m_s": burn["ideal_thrust_delta_v_m_s"],
            "utc": utc(),
        }
        atomic_json(receipt, record)
        self.records.append(
            {
                "parameters": parameters.tolist(),
                "path": str(receipt),
                "sha256": sha256(receipt),
                "residual_m_s": residual.tolist(),
                "delta_v_m_s": burn["ideal_thrust_delta_v_m_s"],
            }
        )
        atomic_json(self.directory / "evaluations.json", {"evaluations_this_process": self.records, "latest_candidate": str(receipt), "utc": utc()})
        print(
            f"Roman finite-burn target candidate residual_m_s={residual.tolist()} delta_v_m_s={burn['ideal_thrust_delta_v_m_s']} evidence={receipt}", flush=True
        )
        return record

    def feasible_seed(self):
        from .common import atomic_json, knob, utc

        exhaust = self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"]
        flow = self.command["thrust_n"] / exhaust
        mass = self.vehicle["initial_mass_kg"]
        minimum, maximum = self.vector_limits()
        vertical = getattr(self, "vertical_limit", self.configuration["historical_constraints"]["initial_abs_vz_m_s"])
        vector = np.asarray(self.command["direction_eclipj2000"]) * (-exhaust * np.log1p(-flow * self.command["duration_s"] / mass))
        controls = {
            "maximum_iterations": knob("OBS_ROMAN_FEASIBILITY_MAX_ITERATIONS", knob("OBS_ROMAN_FINITE_TARGET_MAX_ITERATIONS", 100)),
            "difference_m_s": knob("OBS_ROMAN_FEASIBILITY_DIFFERENCE_M_S", knob("OBS_ROMAN_FINITE_TARGET_DIFFERENCE", 1e-4) * maximum),
            "backtrack_steps": knob("OBS_ROMAN_FEASIBILITY_BACKTRACK_STEPS", 12),
            "step_fraction": knob("OBS_ROMAN_FEASIBILITY_STEP_FRACTION", 0.25),
        }
        if not np.isfinite(list(controls.values())).all() or min(controls.values()) <= 0 or controls["step_fraction"] > 1:
            raise ValueError("finite-burn feasibility controls must be positive and finite")
        identity = {
            "command": self.command,
            "force_identity": self.force_identity,
            "vehicle": self.vehicle,
            "state": self.state.tolist(),
            "start_et": self.start,
            "limits_m_s": [float(minimum), float(maximum)],
            "vertical_limit_m_s": vertical,
            "target_tolerance_m_s": self.tolerance,
            "controls": controls,
            "resolved_numerics": self.numerical_identity(),
            "integration_method": getattr(self.model, "integration_method", "DOP853"),
            "integrator_controls": getattr(self.model, "integrator_controls", {}),
            "burn_refinement": getattr(self.model, "burn_refinement", 1.0),
            "module_sha256": sha256(__file__),
        }
        directory = self.directory / "feasibility"
        directory.mkdir(exist_ok=True)
        checkpoint = directory / "checkpoint.json"
        history = []
        start_iteration = 0
        first = None
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved["identity"] != identity:
                raise ValueError("finite-burn feasibility checkpoint identity changed")
            vector = np.array(saved["vector_m_s"])
            history = saved["iterations"]
            start_iteration = len(history)
            first = saved["initial_candidate"]

        def residual(record):
            vz = record["post_burn_libration_state"][5]
            return np.r_[record["residual_m_s"], 0.0 if vertical is None else vz - np.clip(vz, -vertical, vertical)]

        def is_feasible(record):
            return bool(
                np.max(np.abs(record["residual_m_s"])) <= self.tolerance and (vertical is None or abs(record["post_burn_libration_state"][5]) <= vertical)
            )

        def permitted(value):
            return bool(np.isfinite(value).all() and minimum <= np.linalg.norm(value) <= maximum)

        record = self.evaluate_vector(vector)
        first = record if first is None else first
        reason = "declared feasibility iteration limit reached"
        converged = False
        for iteration in range(start_iteration, controls["maximum_iterations"]):
            values = residual(record)
            converged = is_feasible(record)
            if converged:
                reason = "next-crossing and vertical-rate constraints satisfied"
                break
            columns = []
            displacements = []
            for axis in range(3):
                delta = np.eye(3)[axis] * controls["difference_m_s"]
                probe = None
                for reduction in range(controls["backtrack_steps"]):
                    if permitted(vector + delta):
                        probe = vector + delta
                        break
                    if permitted(vector - delta):
                        delta = -delta
                        probe = vector + delta
                        break
                    radius = np.nextafter(np.linalg.norm(vector), (minimum + maximum) / 2)
                    curved = (vector + delta) / np.linalg.norm(vector + delta) * radius
                    if permitted(curved):
                        probe = curved
                        break
                    delta *= 0.5
                if probe is None:
                    reason = "no permitted finite-difference probe at the physical boundary"
                    break
                displacements.append(probe - vector)
                columns.append(residual(self.evaluate_vector(probe)) - values)
            if len(columns) != 3:
                break
            jacobian, _, probe_rank, _ = np.linalg.lstsq(np.array(displacements), np.array(columns), rcond=None)
            jacobian = jacobian.T
            if probe_rank != 3:
                reason = "physically permitted finite-difference probes are rank deficient"
                break
            step, _, rank, singular = np.linalg.lstsq(jacobian, -values, rcond=None)
            cap = controls["step_fraction"] * maximum
            gradient = jacobian.T @ values
            normal = vector / np.linalg.norm(vector)
            axis = np.eye(3)[int(np.argmin(abs(normal)))]
            first_tangent = np.cross(normal, axis)
            first_tangent /= np.linalg.norm(first_tangent)
            tangent = np.column_stack((first_tangent, np.cross(normal, first_tangent)))
            tangent_step = tangent @ np.linalg.lstsq(jacobian @ tangent, -values, rcond=None)[0]
            descent = -gradient
            radial = float(normal @ descent)
            if np.linalg.norm(vector) >= np.nextafter(maximum, minimum) and radial > 0:
                descent -= normal * radial
            if np.linalg.norm(vector) <= np.nextafter(minimum, maximum) and radial < 0:
                descent -= normal * radial
            curvature = float(np.linalg.norm(jacobian @ descent) ** 2)
            if curvature > 0:
                descent *= max(0.0, -float(gradient @ descent)) / curvature
            directions = [("gauss_newton", step), ("tangent_gauss_newton", tangent_step), ("projected_gradient", descent)]
            accepted = False
            trials = []
            proposals = []
            for strategy, step in directions:
                length = float(np.linalg.norm(step))
                if not np.isfinite(step).all() or not length:
                    trials.append({"strategy": strategy, "propagated": False, "reason": "stationary or nonfinite direction"})
                    continue
                if length > cap:
                    step = step * (cap / length)
                for reduction in range(controls["backtrack_steps"]):
                    trial = vector + step * (0.5**reduction)
                    raw = trial.copy()
                    radius = float(np.linalg.norm(trial))
                    projected = False
                    if np.isfinite(radius) and radius and not minimum <= radius <= maximum:
                        boundary = minimum if radius < minimum else maximum
                        interior = (minimum + maximum) / 2
                        for rounding in range(controls["backtrack_steps"]):
                            boundary = np.nextafter(boundary, interior)
                            trial = raw / radius * boundary
                            if permitted(trial):
                                projected = True
                                break
                    if not permitted(trial) or np.linalg.norm(trial - vector) > cap:
                        trials.append(
                            {
                                "strategy": strategy,
                                "reduction": reduction,
                                "propagated": False,
                                "projected": projected,
                                "reason": "outside physical duration/resource interval or correction trust radius",
                            }
                        )
                        continue
                    derivative = float(2 * gradient @ (trial - vector))
                    predicted = values + jacobian @ (trial - vector)
                    proposals.append(
                        {
                            "strategy": strategy,
                            "reduction": reduction,
                            "propagated": False,
                            "projected": projected,
                            "predicted_merit_change": derivative,
                            "predicted_merit": float(predicted @ predicted),
                            "vector_m_s": trial.tolist(),
                        }
                    )
            proposals.sort(key=lambda proposal: proposal["predicted_merit"])
            for proposal in proposals:
                trial = np.asarray(proposal["vector_m_s"])
                candidate = self.evaluate_vector(trial)
                candidate_values = residual(candidate)
                proposal.update(propagated=True, residual_m_s=candidate_values.tolist())
                trials.append(proposal)
                if candidate_values @ candidate_values < values @ values:
                    vector = trial
                    record = candidate
                    accepted = True
                    break
            trials.extend(proposal for proposal in proposals if not proposal["propagated"])
            history.append(
                {
                    "iteration": iteration,
                    "initial_residual_m_s": values.tolist(),
                    "probe_displacements_m_s": np.array(displacements).tolist(),
                    "jacobian_rank": int(rank),
                    "jacobian_singular_values": singular.tolist(),
                    "accepted": accepted,
                    "trials": trials,
                    "vector_m_s": vector.tolist(),
                }
            )
            atomic_json(checkpoint, {"identity": identity, "vector_m_s": vector.tolist(), "iterations": history, "initial_candidate": first, "utc": utc()})
            print(
                f"Roman finite-burn feasibility iteration={iteration} accepted={accepted} residual_m_s={residual(record).tolist()} checkpoint={checkpoint}",
                flush=True,
            )
            if not accepted:
                reason = "no improving physically permitted backtracking trial"
                break
        converged = is_feasible(record)
        if converged:
            reason = "next-crossing and vertical-rate constraints satisfied"
        result = {
            "schema": "observatory-finite-burn-feasibility-v1",
            "status": "passed" if converged else "failed",
            "reason": reason,
            "identity": identity,
            "iterations": history,
            "initial_candidate": first,
            "final_candidate": record,
            "vector_m_s": vector.tolist(),
            "fuel_optimized": False,
            "expected_mission_path_accepted": False,
            "qualification": "physical burn-vector differential correction only; no fuel optimum, sustained L2 or actual mission acceptance",
            "utc": utc(),
        }
        atomic_json(directory / "result.json", result)
        return result

    def solve(self):
        from .common import atomic_json, utc

        feasibility = self.feasible_seed()
        if feasibility["status"] != "passed":
            result = {
                "schema": "observatory-finite-burn-target-v1",
                "status": "failed",
                "checks": {"feasibility": False, "fuel_optimizer_started": False},
                "feasibility": feasibility,
                "final_candidate": feasibility["final_candidate"],
                "expected_mission_path_accepted": False,
                "stationkeeping_validated": False,
                "qualification": "feasibility failed before fuel optimization; no insertion or mission acceptance",
                "utc": utc(),
            }
            atomic_json(self.directory / "result.json", result)
            return result
        self.command = {**feasibility["final_candidate"]["identity"]["command"]}
        result = self.optimize_fuel()
        result["feasibility"] = feasibility
        result["checks"]["feasibility"] = True
        atomic_json(self.directory / "result.json", result)
        return result

    def optimize_fuel(self):
        from scipy.optimize import minimize

        from .common import atomic_json, knob, utc

        initial = self.parameters()
        first = self.evaluate(initial)
        vertical = self.configuration["historical_constraints"]["initial_abs_vz_m_s"]
        exhaust = self.command["specific_impulse_s"] * self.vehicle["standard_gravity_m_s2"]
        mass = self.vehicle["initial_mass_kg"]
        flow = self.command["thrust_n"] / exhaust

        def objective(parameters):
            return float(-exhaust * np.log1p(-flow * parameters[0] * self.max_duration / mass))

        def equality(parameters):
            return np.array(self.evaluate(parameters)["residual_m_s"])

        def inequality(parameters):
            vz = self.evaluate(parameters)["post_burn_libration_state"][5]
            return np.array([vertical - vz, vertical + vz])

        options = {
            "maxiter": knob("OBS_ROMAN_FINITE_TARGET_MAX_ITERATIONS", 100),
            "ftol": knob("OBS_ROMAN_SHOOT_FTOL", 1e-9),
            "eps": knob("OBS_ROMAN_FINITE_TARGET_DIFFERENCE", 1e-4),
        }
        iterations = []
        progress = self.directory / "fuel_optimizer_progress.json"

        def callback(parameters):
            record = self.evaluate(parameters)
            iterations.append(
                {
                    "iteration": len(iterations) + 1,
                    "parameters": parameters.tolist(),
                    "residual_m_s": record["residual_m_s"],
                    "post_burn_vz_m_s": record["post_burn_libration_state"][5],
                    "delta_v_m_s": record["ideal_thrust_delta_v_m_s"],
                }
            )
            atomic_json(progress, {"status": "running", "iterations": iterations, "options": options, "utc": utc()})
            print(
                f"Roman finite-burn fuel optimizer iteration={len(iterations)} maximum_iterations={options['maxiter']} residual_m_s={record['residual_m_s']} evidence={progress}",
                flush=True,
            )

        atomic_json(
            self.directory / "optimizer.json",
            {
                "initial_parameters": initial.tolist(),
                "parameterization": "duration divided by physical maximum, then seed-centered stereographic steering coordinates in the fixed inertial frame",
                "chart_pole_eclipj2000": (-np.asarray(self.command["direction_eclipj2000"])).tolist(),
                "chart_qualification": "covers unit directions continuously except the exact antipode of the initial direction; no global-optimality claim",
                "physical_maximum_duration_s": self.max_duration,
                "physical_minimum_duration_s": self.min_duration,
                "options": options,
                "equality": "next crossing libration-frame vx and vz equal zero",
                "inequality": "post-burn absolute libration-frame vz within historical limit",
                "objective": "minimize integrated thrust delta-v",
                "resume": "Completed full candidate arcs are immutable caches. Restarting the same optimizer reuses those evaluations.",
                "utc": utc(),
            },
        )
        solution = minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=[(self.min_duration / self.max_duration, 1.0), (None, None), (None, None)],
            constraints=[{"type": "eq", "fun": equality}, {"type": "ineq", "fun": inequality}],
            options=options,
            callback=callback,
        )
        atomic_json(
            progress,
            {
                "status": "passed" if solution.success else "failed",
                "solver_status": int(solution.status),
                "message": str(solution.message),
                "iterations": iterations,
                "solver_iterations": int(solution.nit),
                "function_evaluations": int(solution.nfev),
                "options": options,
                "utc": utc(),
            },
        )
        final = self.evaluate(solution.x)
        checks = {
            "optimizer_converged": bool(solution.success),
            "next_crossing_rates": bool(np.max(np.abs(final["residual_m_s"])) <= self.tolerance),
            "post_burn_vertical_rate": bool(abs(final["post_burn_libration_state"][5]) <= vertical),
            "historical_delta_v_budget": bool(final["ideal_thrust_delta_v_m_s"] <= self.configuration["historical_constraints"]["loi_budget_m_s"]),
        }
        result = {
            "schema": "observatory-finite-burn-target-v1",
            "status": "passed" if all(checks.values()) else "failed",
            "checks": checks,
            "optimizer_message": str(solution.message),
            "iterations": int(solution.nit),
            "parameters": solution.x.tolist(),
            "initial_candidate": first,
            "final_candidate": final,
            "rate_tolerance_m_s": self.tolerance,
            "stationkeeping_validated": False,
            "independent_target_coast_validated": False,
            "attitude_validated": False,
            "expected_mission_path_accepted": False,
            "qualification": "one finite-burn, one-crossing engineering target; no sustained L2 or actual Roman flight prediction claim",
            "utc": utc(),
        }
        atomic_json(self.directory / "result.json", result)
        print(f"Roman finite-burn targeting completed status={result['status']} checks={checks} evidence={self.directory / 'result.json'}", flush=True)
        return result


def validated_insertion(feasibility_path, independent_path):
    """Load the exact post-burn state only from matching feasibility and independent full-arc receipts."""
    feasibility_path = Path(feasibility_path).resolve()
    independent_path = Path(independent_path).resolve()
    feasible = json.loads(feasibility_path.read_text())
    independent = json.loads(independent_path.read_text())
    required = ("position_m", "velocity_m_s", "mass_kg", "complete_arc", "independent_event")
    if feasible.get("schema") != "observatory-finite-burn-feasibility-v1" or feasible.get("status") != "passed":
        raise ValueError("stationkeeping requires a passed insertion feasibility receipt")
    if (
        independent.get("schema") != "observatory-finite-burn-independent-validation-v1"
        or independent.get("status") != "passed"
        or not all(independent.get("checks", {}).get(name) is True for name in required)
    ):
        raise ValueError("stationkeeping requires independent complete insertion-arc validation")
    source = Path(independent["source"])
    candidate = json.loads(source.read_text())
    if sha256(source) != independent["source_sha256"] or candidate != feasible["final_candidate"]:
        raise ValueError("stationkeeping insertion receipts identify different candidates")
    for name in ("burn", "coast"):
        if sha256(candidate[name]["path"]) != candidate[name]["sha256"]:
            raise ValueError(f"stationkeeping insertion {name} artifact changed")
    burn = candidate["burn"]
    if burn.get("status") != "passed":
        raise ValueError("stationkeeping insertion resource gate failed")
    with np.load(burn["path"], allow_pickle=False) as saved:
        epochs = saved["et"]
        states = saved["state"]
        et = float(epochs[-1])
        state = states[-1].copy()
    identity = candidate["identity"]
    if (
        epochs[0] != identity["initial_et"]
        or not np.array_equal(states[0, :6], identity["initial_state"])
        or states[0, 6] != identity["vehicle"]["initial_mass_kg"]
    ):
        raise ValueError("stationkeeping insertion start is inconsistent with its declared seed")
    if et != identity["initial_et"] + identity["command"]["duration_s"] or state[6] != candidate["coast_mass_kg"]:
        raise ValueError("stationkeeping insertion endpoint is inconsistent with its coast")
    return (
        et,
        state,
        {
            "feasibility": str(feasibility_path),
            "feasibility_sha256": sha256(feasibility_path),
            "independent": str(independent_path),
            "independent_sha256": sha256(independent_path),
            "candidate": str(source),
            "candidate_sha256": sha256(source),
            "record": candidate,
        },
    )


def calendar_horizon(start_utc, years):
    """Keep the civil anniversary, mapping a leap-day anniversary to the last day of February."""
    import calendar
    from datetime import datetime

    if not np.isfinite(years) or years != int(years) or years <= 0:
        raise ValueError("stationkeeping calendar horizon must be a positive whole year count")
    stamp = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
    year = stamp.year + int(years)
    day = min(stamp.day, calendar.monthrange(year, stamp.month)[1])
    return stamp.replace(year=year, day=day).replace(tzinfo=None).isoformat(timespec="microseconds")


def stationkeeping_policy(configuration, environment=None):
    """Resolve controller settings separately from deliberately independent integration settings."""
    import os

    environment = os.environ if environment is None else environment

    def value(name, default):
        return type(default)(environment.get(name, default))

    return {
        "cadence_s": float(environment.get("OBS_ROMAN_STATIONKEEPING_CADENCE_DAYS", configuration["stationkeeping"]["cadence_days"])) * 86400.0,
        "sample_s": value("OBS_ROMAN_PREDICTION_SAMPLE_S", 3600.0),
        "crossing_horizon_s": value("OBS_ROMAN_CROSSING_HORIZON_DAYS", 200.0) * 86400.0,
        "event_tolerance_m": value("OBS_ROMAN_EVENT_POSITION_M", 0.001),
        "frame_difference_s": value("OBS_ROMAN_FRAME_DIFFERENCE_S", 30.0),
        "target_tolerance_m_s": value("OBS_ROMAN_TARGET_VELOCITY_M_S", 0.001),
        "minimum_firing_s": value("OBS_ROMAN_BURN_MIN_DURATION_S", 1.0),
        "maximum_iterations": value("OBS_ROMAN_FEASIBILITY_MAX_ITERATIONS", value("OBS_ROMAN_FINITE_TARGET_MAX_ITERATIONS", 100)),
        "difference_fraction": value("OBS_ROMAN_FINITE_TARGET_DIFFERENCE", 1e-4),
        "absolute_difference_m_s": value("OBS_ROMAN_FEASIBILITY_DIFFERENCE_M_S", 0.0) if "OBS_ROMAN_FEASIBILITY_DIFFERENCE_M_S" in environment else None,
        "backtrack_steps": value("OBS_ROMAN_FEASIBILITY_BACKTRACK_STEPS", 12),
        "step_fraction": value("OBS_ROMAN_FEASIBILITY_STEP_FRACTION", 0.25),
    }


def propagation_implementation(path):
    """Bind the propagation routines needed to reuse an unchanged-force coast prefix."""
    import ast
    import hashlib

    tree = ast.parse(Path(path).read_text())
    scopes = {node.name: node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    names = {
        "ConditionalPrediction": ("__init__", "reference_state", "acceleration"),
        "ControlledDesign": ("__init__", "basis", "rotating_state", "libration_state", "arc", "crossing"),
    }
    selected = []
    for scope, methods in names.items():
        members = {node.name: node for node in scopes[scope].body if isinstance(node, ast.FunctionDef)}
        selected.extend(members[name] for name in methods)
    selected.extend(scopes[name] for name in ("finite_burn", "propulsion_resources"))
    return hashlib.sha256("\n".join(ast.dump(node, include_attributes=False) for node in selected).encode()).hexdigest()


class FiniteStationkeeping:
    def __init__(self, model, configuration, start, state, vehicle, command, directory, force_identity, end):
        import copy

        from .common import knob

        self.model = copy.copy(model)
        self.configuration = configuration
        self.settings = configuration["stationkeeping"]
        self.start = float(start)
        self.initial = np.asarray(state, dtype=float).copy()
        self.end = float(end)
        self.vehicle = copy.deepcopy(vehicle)
        self.command = copy.deepcopy(command)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.force_identity = force_identity
        self.policy = stationkeeping_policy(configuration)
        self.cadence = self.policy["cadence_s"]
        self.sample = knob("OBS_ROMAN_PREDICTION_SAMPLE_S", 3600.0)
        self.tolerance = self.policy["target_tolerance_m_s"]
        if (
            self.initial.shape != (7,)
            or not np.isfinite(self.initial).all()
            or not np.isfinite([self.start, self.end, self.cadence]).all()
            or self.end <= self.start
            or self.cadence <= 0
        ):
            raise ValueError("invalid stationkeeping state or horizon")
        if self.initial[6] != vehicle["initial_mass_kg"] or "resource_history" not in vehicle:
            raise ValueError("stationkeeping requires exact mass and retained cumulative insertion history")
        self.optical_area = model.coefficient * self.initial[6]

    def context(self, state, directory):
        import copy

        model = copy.copy(self.model)
        model.coefficient = self.optical_area / state[6]
        model.force_identity = self.force_identity
        return model, ControlledDesign(model, self.configuration, directory)

    def envelope(self, design, times, states):
        lower, upper = self.configuration["historical_constraints"]["lev_deg"]
        angles = []
        tilts = []
        for et, state in zip(times, states, strict=False):
            basis, earth = design.basis(float(et))
            relative = state[:3] - earth[:3]
            x = float(relative @ basis[0])
            angle = float(np.degrees(np.arctan2(np.linalg.norm(relative - x * basis[0]), x)))
            angles.append(angle)
            tilts.append(float(np.degrees(np.arctan2(np.linalg.norm(basis[2, :2]), basis[2, 2]))))
        return {
            "passed": bool(min(angles) >= lower and max(angles) <= upper),
            "minimum_lev_deg": min(angles),
            "maximum_lev_deg": max(angles),
            "limits_deg": [lower, upper],
            "samples": len(angles),
            "maximum_frame_normal_difference_deg": max(tilts),
            "qualification": "sampled axisymmetric LEV cone; ecliptic-normal difference retained separately; continuous extrema, ground station visibility and eclipses require separate certification",
        }

    def preview(self, et, state, directory):
        _, design = self.context(state, directory)
        times, values, arc = design.crossing(et, state[:6])
        section = design.libration_state(float(times[-1]), values[-1])
        envelope = self.envelope(design, times, values)
        radial = self.configuration["historical_constraints"]["crossing_abs_vx_m_s"]
        vertical = self.settings["next_crossing_abs_vz_m_s"]
        checks = {
            "radial_rate": bool(abs(section[3]) <= radial),
            "radial_direction": bool(np.sign(section[0]) * section[3] <= self.tolerance),
            "vertical_rate_engineering_bound": bool(abs(section[5]) <= vertical),
            "sampled_lev": envelope["passed"],
        }
        return {"status": "passed" if all(checks.values()) else "failed", "checks": checks, "arc": arc, "section": section.tolist(), "envelope": envelope}

    def correction(self, et, state, vehicle, preview, directory):
        model, design = self.context(state, Path(directory) / "context")
        basis = design.basis(et)[0]
        section = np.array(preview["section"])
        delta = basis.T @ np.array([-section[3], 0.0, -section[5]])
        magnitude = float(np.linalg.norm(delta))
        if not magnitude:
            raise ValueError("stationkeeping envelope failure has no velocity correction seed")
        exhaust = self.command["specific_impulse_s"] * vehicle["standard_gravity_m_s2"]
        flow = self.command["thrust_n"] / exhaust
        command = {**self.command, "direction_eclipj2000": (delta / magnitude).tolist()}
        command.pop("requested_integrated_thrust_vector_m_s", None)
        target = FiniteBurnTarget(model, self.configuration, et, state[:6], vehicle, command, directory, self.force_identity)
        target.vertical_limit = None
        duration = state[6] * (-np.expm1(-magnitude / exhaust)) / flow
        command["duration_s"] = float(
            np.clip(duration, np.nextafter(target.min_duration, target.max_duration), np.nextafter(target.max_duration, target.min_duration))
        )
        target.command = command
        result = target.feasible_seed()
        if result["status"] != "passed":
            raise ValueError(f"stationkeeping finite correction failed: {Path(directory) / 'feasibility/result.json'}")
        candidate = result["final_candidate"]
        burn = candidate["burn"]
        coast = candidate["coast"]
        with np.load(coast["path"], allow_pickle=False) as saved:
            envelope = self.envelope(design, saved["et"], saved["state"])
        if not envelope["passed"]:
            raise ValueError(f"stationkeeping correction still violates the sampled LEV envelope: {envelope}")
        with np.load(burn["path"], allow_pickle=False) as saved:
            times = saved["et"].copy()
            values = saved["state"].copy()
        if not self.envelope(design, times, values)["passed"]:
            raise ValueError("stationkeeping finite firing violates the sampled LEV envelope")
        return (
            times,
            values,
            {
                "feasibility": str(Path(directory) / "feasibility/result.json"),
                "feasibility_sha256": sha256(Path(directory) / "feasibility/result.json"),
                "burn": burn,
                "preview_envelope": envelope,
            },
        )

    def validate_checkpoint(self, saved):
        import copy

        from .common import knob

        cursor = self.start
        state = self.initial.copy()
        vehicle = copy.deepcopy(self.vehicle)
        opportunity = 1
        actions = list(saved["actions"])
        consumed = 0
        milestones = []
        targets = [self.start + float(day) * 86400.0 for day in self.settings["intermediate_elapsed_days"] if self.start + float(day) * 86400.0 < self.end]
        for entry in saved["arcs"]:
            arc = entry["arc"]
            if sha256(arc["path"]) != arc["sha256"]:
                raise ValueError("stationkeeping checkpoint coast artifact changed")
            with np.load(arc["path"], allow_pickle=False) as data:
                times = data["et"]
                values = data["state"]
            if times[0] != cursor or times[-1] <= cursor or not np.array_equal(values[0], state[:6]) or entry["mass_kg"] != state[6]:
                raise ValueError("stationkeeping checkpoint coast state or mass discontinuity")
            if times[-1] != min([self.end, self.start + opportunity * self.cadence] + [value for value in targets if value > cursor]):
                raise ValueError("stationkeeping checkpoint coast skipped a declared control boundary")
            cursor = float(times[-1])
            state = np.r_[values[-1], state[6]]
            if cursor in targets:
                milestones.append(
                    {
                        "et": cursor,
                        "elapsed_days": (cursor - self.start) / 86400.0,
                        "state": state.tolist(),
                        "resource_history": copy.deepcopy(vehicle["resource_history"]),
                        "scope": "intermediate checkpoint only; full horizon and independent acceptance remain required",
                    }
                )
            if cursor == self.start + opportunity * self.cadence and cursor < self.end:
                if consumed >= len(actions):
                    raise ValueError("stationkeeping checkpoint omitted a control opportunity")
                action = actions[consumed]
                consumed += 1
                if (
                    action["opportunity"] != opportunity
                    or action["et"] != cursor
                    or not np.array_equal(action["state_before"], state)
                    or action["commanded_firing"] != ("correction" in action)
                ):
                    raise ValueError("stationkeeping checkpoint control identity changed")
                if "correction" in action:
                    correction = action["correction"]
                    burn = correction["burn"]
                    if sha256(burn["path"]) != burn["sha256"] or sha256(correction["feasibility"]) != correction["feasibility_sha256"]:
                        raise ValueError("stationkeeping checkpoint firing artifact changed")
                    with np.load(burn["path"], allow_pickle=False) as data:
                        burn_times = data["et"]
                        values = data["state"]
                    if burn_times[0] != cursor or not np.array_equal(values[0], state):
                        raise ValueError("stationkeeping checkpoint firing state discontinuity")
                    resources = propulsion_resources(vehicle, burn["identity"]["command"], vehicle["resource_history"])
                    if resources != burn["resource_history"] or abs(resources["remaining_mass_kg"] - values[-1, 6]) > knob("OBS_ROMAN_BURN_MASS_TOL_KG", 1e-6):
                        raise ValueError("stationkeeping checkpoint firing resource mismatch")
                    cursor = float(burn_times[-1])
                    state = values[-1]
                    vehicle["initial_mass_kg"] = float(state[6])
                    vehicle["resource_history"] = resources
                if not np.array_equal(action["state_after"], state):
                    raise ValueError("stationkeeping checkpoint control endpoint changed")
                opportunity += 1
        if (
            consumed != len(actions)
            or saved["opportunity"] != opportunity
            or saved["completed_et"] != cursor
            or not np.array_equal(saved["state"], state)
            or saved["vehicle"] != vehicle
            or saved["milestones"] != milestones
        ):
            raise ValueError("stationkeeping checkpoint cursor, state, resources or cadence differ from committed trajectory")

    def run(self, identity):
        import copy
        import time

        from .common import atomic_json, utc

        checkpoint = self.directory / "checkpoint.json"
        receipt = self.directory / "result.json"
        cursor = self.start
        state = self.initial.copy()
        vehicle = copy.deepcopy(self.vehicle)
        arcs = []
        actions = []
        milestones = []
        opportunity = 1
        began = time.perf_counter()
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_text())
            if saved["identity"] != identity:
                raise ValueError("stationkeeping checkpoint identity changed")
            if saved["status"] == "failed":
                raise ValueError("stationkeeping branch has a retained scientific failure; change the declared branch inputs before retrying")
            for artifact in saved["artifacts"]:
                if sha256(artifact["path"]) != artifact["sha256"]:
                    raise ValueError("stationkeeping checkpoint artifact changed")
            self.validate_checkpoint(saved)
            cursor = saved["completed_et"]
            state = np.array(saved["state"])
            vehicle = saved["vehicle"]
            arcs = saved["arcs"]
            actions = saved["actions"]
            milestones = saved["milestones"]
            opportunity = saved["opportunity"]
            print(f"Roman stationkeeping resume elapsed_days={(cursor - self.start) / 86400.0} checkpoint={checkpoint}", flush=True)
        targets = [self.start + float(day) * 86400.0 for day in self.settings["intermediate_elapsed_days"] if self.start + float(day) * 86400.0 < self.end]

        def persist(status):
            artifacts = [{"path": row["arc"]["path"], "sha256": row["arc"]["sha256"]} for row in arcs]
            for row in actions:
                if "correction" in row:
                    artifacts.extend(
                        [
                            {"path": row["correction"]["burn"]["path"], "sha256": row["correction"]["burn"]["sha256"]},
                            {"path": row["correction"]["feasibility"], "sha256": row["correction"]["feasibility_sha256"]},
                        ]
                    )
            result = {
                "schema": "observatory-finite-stationkeeping-checkpoint-v1",
                "identity": identity,
                "status": status,
                "completed_et": float(cursor),
                "state": state.tolist(),
                "vehicle": vehicle,
                "arcs": arcs,
                "actions": actions,
                "milestones": milestones,
                "opportunity": opportunity,
                "artifacts": artifacts,
                "elapsed_s_this_process": time.perf_counter() - began,
                "utc": utc(),
            }
            atomic_json(checkpoint, result)
            return result

        print(f"Roman stationkeeping start start_et={self.start} end_et={self.end} cadence_days={self.cadence / 86400.0} output={self.directory}", flush=True)
        if not checkpoint.is_file():
            persist("running")
        try:
            while cursor < self.end:
                next_opportunity = self.start + opportunity * self.cadence
                next_epoch = min([self.end, next_opportunity] + [value for value in targets if value > cursor])
                directory = self.directory / "intervals" / f"{len(arcs):05d}"
                _, design = self.context(state, directory)
                times, values, arc = design.arc(cursor, state[:6], next_epoch)
                envelope = self.envelope(design, times, values)
                if not np.array_equal(values[0], state[:6]):
                    raise ValueError("stationkeeping coast changed its initial state")
                arcs.append({"arc": arc, "mass_kg": float(state[6]), "envelope": envelope})
                cursor = float(times[-1])
                state = np.r_[values[-1], state[6]]
                if not envelope["passed"]:
                    raise ValueError(f"stationkeeping propagated coast violates sampled LEV: {envelope}")
                if cursor in targets:
                    milestones.append(
                        {
                            "et": cursor,
                            "elapsed_days": (cursor - self.start) / 86400.0,
                            "state": state.tolist(),
                            "resource_history": copy.deepcopy(vehicle["resource_history"]),
                            "scope": "intermediate checkpoint only; full horizon and independent acceptance remain required",
                        }
                    )
                if cursor == next_opportunity and cursor < self.end:
                    preview = self.preview(cursor, state, self.directory / "opportunities" / f"{opportunity:05d}" / "preview")
                    action = {"opportunity": opportunity, "et": cursor, "state_before": state.tolist(), "preview": preview}
                    if preview["status"] != "passed":
                        vehicle["initial_mass_kg"] = float(state[6])
                        times, values, correction = self.correction(
                            cursor, state, vehicle, preview, self.directory / "opportunities" / f"{opportunity:05d}" / "correction"
                        )
                        if not np.array_equal(values[0], state):
                            raise ValueError("stationkeeping firing changed its initial state")
                        if times[-1] >= min([self.end, next_opportunity + self.cadence] + [value for value in targets if value > cursor]):
                            raise ValueError("stationkeeping firing crosses its next declared control or checkpoint boundary")
                        cursor = float(times[-1])
                        state = values[-1]
                        vehicle["initial_mass_kg"] = float(state[6])
                        vehicle["resource_history"] = correction["burn"]["resource_history"]
                        action["correction"] = correction
                    action["state_after"] = state.tolist()
                    action["commanded_firing"] = "correction" in action
                    actions.append(action)
                    opportunity += 1
                persist("running")
                print(
                    f"Roman stationkeeping progress elapsed_days={(cursor - self.start) / 86400.0} target_days={(self.end - self.start) / 86400.0} mass_kg={state[6]} burns={vehicle['resource_history']['engine_firings']} checkpoint={checkpoint}",
                    flush=True,
                )
        except Exception as error:
            result = (
                persist("failed")
                if isinstance(error, ValueError)
                else {
                    "status": "interrupted",
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": sha256(checkpoint),
                    "uncommitted_et": float(cursor),
                    "utc": utc(),
                }
            )
            result["error"] = f"{type(error).__name__}: {error}"
            result["full_horizon_completed"] = False
            result["stationkeeping_validated"] = False
            atomic_json(receipt, result)
            raise
        result = persist("nominal_horizon_completed")
        result.update(
            full_horizon_completed=cursor == self.end,
            stationkeeping_validated=False,
            independent_closed_loop_validated=False,
            expected_mission_path_accepted=False,
            qualification=self.settings["qualification"],
        )
        atomic_json(receipt, result)
        return result


def reuse_stationkeeping_prefix(controller, parent_result, identity):
    """Reuse verified coast intervals preceding the first changed-controller intervention."""
    import copy

    from .common import atomic_json, utc

    parent_path = Path(parent_result).resolve()
    saved = json.loads(parent_path.read_text())
    old = saved["identity"]
    current = identity
    old_source = next(Path(path) for path in old["force_identity"]["files"] if Path(path).name == "design_paths.py")
    if saved.get("schema") != "observatory-finite-stationkeeping-checkpoint-v1" or saved.get("status") != "failed":
        raise ValueError("stationkeeping prefix requires a retained unsuccessful search receipt")
    if any(old[key] != current[key] for key in ("python", "numpy", "scipy", "spiceypy", "numerical_environment")):
        raise ValueError("stationkeeping prefix runtime or numerical environment changed")
    if sha256(old_source) != old["force_identity"]["files"][str(old_source)] or propagation_implementation(old_source) != propagation_implementation(__file__):
        raise ValueError("stationkeeping prefix propagation implementation changed")
    if (
        old["seed"] != current["seed"]
        or old["configuration"] != current["configuration"]
        or old["start_et"] != current["start_et"]
        or old["end_et"] != current["end_et"]
        or old["vehicle"] != current["vehicle"]
    ):
        raise ValueError("stationkeeping prefix physical inputs changed")
    if stationkeeping_policy(old["configuration"], old["numerical_environment"]) != current["policy"]:
        raise ValueError("stationkeeping prefix policy settings changed")
    old_force = old["force_identity"]
    new_force = current["force_identity"]
    for name in ("reference_configuration", "optical_area_numerator", "earth_gravity_degree", "gravity_fast_degree", "pole_cosine", "pole_difference_fraction"):
        if old_force[name] != new_force[name]:
            raise ValueError("stationkeeping prefix resolved force parameters changed")
    for path, digest in old_force["files"].items():
        if sha256(path) != digest:
            raise ValueError("stationkeeping prefix retained force source changed")
        if Path(path).name != "design_paths.py" and not any(
            Path(candidate).name == Path(path).name and value == digest for candidate, value in new_force["files"].items()
        ):
            raise ValueError("stationkeeping prefix force dependency changed")
    for name in ("common.py",):
        if sha256(old_source.with_name(name)) != sha256(Path(__file__).with_name(name)):
            raise ValueError("stationkeeping prefix configuration helper changed")
    arcs = []
    actions = []
    cursor = controller.start
    state = controller.initial.copy()
    vehicle = copy.deepcopy(controller.vehicle)
    opportunity = 1
    for entry in saved["arcs"]:
        if entry.get("envelope", {}).get("passed") is not True:
            break
        with np.load(entry["arc"]["path"], allow_pickle=False) as data:
            epochs = data["et"]
            values = data["state"]
        action = None
        if epochs[-1] == controller.start + opportunity * controller.cadence and epochs[-1] < controller.end:
            if len(saved["actions"]) < opportunity:
                break
            action = saved["actions"][opportunity - 1]
            if "correction" in action:
                raise ValueError("controller-changed prefix reuse is restricted to pre-correction coast intervals")
            preview = action.get("preview", {})
            if preview.get("status") != "passed":
                raise ValueError("stationkeeping prefix has an unaccepted no-correction preview")
            if sha256(preview["arc"]["path"]) != preview["arc"]["sha256"]:
                raise ValueError("stationkeeping prefix preview artifact changed")
        arcs.append(entry)
        cursor = float(epochs[-1])
        state = np.r_[values[-1], entry["mass_kg"]]
        if action is not None:
            actions.append(action)
            opportunity += 1
    if not arcs:
        raise ValueError("stationkeeping prefix has no complete accepted coast interval")
    prefix = {
        "schema": "observatory-finite-stationkeeping-checkpoint-v1",
        "identity": identity,
        "status": "running",
        "completed_et": cursor,
        "state": state.tolist(),
        "vehicle": vehicle,
        "arcs": arcs,
        "actions": actions,
        "milestones": [row for row in saved["milestones"] if row["et"] <= cursor],
        "opportunity": opportunity,
        "artifacts": [{"path": row["arc"]["path"], "sha256": row["arc"]["sha256"]} for row in arcs],
        "prefix_source": str(parent_path),
        "prefix_source_sha256": sha256(parent_path),
        "utc": utc(),
    }
    controller.validate_checkpoint(prefix)
    checkpoint = controller.directory / "checkpoint.json"
    if checkpoint.exists():
        raise FileExistsError("stationkeeping prefix may only seed a fresh branch checkpoint")
    atomic_json(checkpoint, prefix)
    print(
        f"Roman stationkeeping coast prefix reused elapsed_days={(cursor - controller.start) / 86400.0} source={parent_path} checkpoint={checkpoint}",
        flush=True,
    )
    return prefix


def validate_stationkeeping_contract(nominal, start, state, controller_source=None):
    """Reject changed controller policy or detached nominal state before independent propagation."""
    parent = nominal["identity"]
    source = Path(__file__ if controller_source is None else controller_source)
    if (
        nominal.get("schema") != "observatory-finite-stationkeeping-checkpoint-v1"
        or nominal.get("status") != "nominal_horizon_completed"
        or nominal.get("full_horizon_completed") is not True
        or nominal["completed_et"] != parent["end_et"]
    ):
        raise ValueError("stationkeeping validation requires the complete declared nominal horizon")
    retained = next((digest for path, digest in parent["force_identity"]["files"].items() if Path(path).name == "design_paths.py"), None)
    if retained is None or sha256(source) != retained:
        raise ValueError("stationkeeping independent controller implementation differs from nominal")
    policy = stationkeeping_policy(parent["configuration"])
    if parent.get("policy") != policy or stationkeeping_policy(parent["configuration"], parent["numerical_environment"]) != policy:
        raise ValueError("stationkeeping independent controller policy differs from nominal")
    if start != parent["start_et"]:
        raise ValueError("stationkeeping independent start differs from nominal")
    for artifact in nominal["artifacts"]:
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError("stationkeeping nominal artifact changed")
    controller = object.__new__(FiniteStationkeeping)
    controller.start = float(start)
    controller.initial = np.asarray(state).copy()
    controller.end = parent["end_et"]
    controller.vehicle = parent["vehicle"]
    controller.settings = parent["configuration"]["stationkeeping"]
    controller.cadence = policy["cadence_s"]
    controller.validate_checkpoint(nominal)
    return {"controller_sha256": retained, "policy": policy}


def stationkeeping_action_checks(nominal, independent):
    """Compare physical control epochs and decisions independently of opportunity counts."""

    def events(record):
        return [(row["opportunity"], row["et"]) for row in record["actions"]]

    return {
        "same_control_cadence": events(nominal) == events(independent),
        "same_firing_decisions": [(row["opportunity"], row["commanded_firing"]) for row in nominal["actions"]]
        == [(row["opportunity"], row["commanded_firing"]) for row in independent["actions"]],
    }


def prepare_stationkeeping(root, reference, configuration, output_directory, feasibility_path, independent_path, prefix_result=None):
    """Continue the exact validated insertion with a bounded, separately qualified engineering controller."""
    import copy
    import os
    import platform

    import scipy
    import spiceypy as spice

    from .common import atomic_json, knob

    root = Path(root)
    out = Path(output_directory)
    study = package_root()
    et, state, seed = validated_insertion(feasibility_path, independent_path)
    candidate = seed["record"]
    original = candidate["identity"]
    vehicle = copy.deepcopy(original["vehicle"])
    spec = configuration["finite_burn_proxy"]
    for source in configuration["sources"]:
        if sha256(root / source["file"]) != source["sha256"]:
            raise ValueError("stationkeeping primary mission source changed")
    vehicle["engine_firing_count_limit"] = spec["vehicle"]["engine_firing_count_limit"]
    vehicle["engine_total_on_time_s"] = vehicle["engine_total_impulse_n_s"] / spec["nominal_engine_thrust_n"]
    vehicle["resource_history"] = propulsion_resources(vehicle, original["command"])
    vehicle["initial_mass_kg"] = float(state[6])
    source_config = json.loads((study / "config/observatory/design_trajectories.json").read_text())
    model = ConditionalPrediction(reference, root, source_config["prediction"])
    model.coefficient = original["force_identity"]["coefficient_at_ignition_m2_kg"] * original["vehicle"]["initial_mass_kg"] / state[6]
    if reference.config != original["force_identity"]["reference_configuration"]:
        raise ValueError("stationkeeping reference configuration differs from validated insertion")
    gravity = {"earth_gravity_degree": model.harmonics.degree, "gravity_fast_degree": model.harmonics.fast_degree}
    if any(value != original["force_identity"].get(name) for name, value in gravity.items()):
        raise ValueError("stationkeeping resolved gravity expansion differs from validated insertion")
    files = [
        Path(__file__),
        *[Path(__file__).with_name(name) for name in ("dynamics.py", "harmonics.py", "ephemeris.py")],
        *reference.kernel_paths,
        root / "inputs/gravity/egm96.json",
        root / "inputs/gravity/egm96_coefficients.npy",
    ]
    force = {
        "files": {str(path): sha256(path) for path in files},
        "reference_configuration": reference.config,
        "configuration": configuration,
        "optical_area_numerator": model.coefficient * state[6],
        **gravity,
        "pole_cosine": knob("OBS_GRAVITY_POLE_COSINE", 1e-6),
        "pole_difference_fraction": knob("OBS_GRAVITY_POLE_DIFFERENCE_FRACTION", 1e-6),
    }
    years = knob("OBS_ROMAN_STATIONKEEPING_YEARS", configuration["stationkeeping"]["mission_horizon_calendar_years"])
    if years < configuration["stationkeeping"]["mission_horizon_calendar_years"]:
        raise ValueError("stationkeeping declared horizon cannot shorten the source mission horizon; use retained intermediate checkpoints")
    end_utc = calendar_horizon(spice.et2utc(et, "ISOC", 6), years)
    end = float(spice.str2et(end_utc.replace("T", " ") + " UTC"))
    identity = {
        "seed": seed,
        "configuration": configuration,
        "vehicle": vehicle,
        "force_identity": force,
        "start_et": et,
        "end_et": end,
        "end_utc": end_utc,
        "horizon_calendar_years": years,
        "policy": stationkeeping_policy(configuration),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "spiceypy": spice.__version__,
        "numerical_environment": {
            key: value
            for key, value in os.environ.items()
            if key.startswith(("OBS_ROMAN_", "OBS_BURN_DIRECTION_", "OBS_INTEGRATOR_", "OBS_POSITION_ATOL_", "OBS_VELOCITY_ATOL_", "OBS_GRAVITY_"))
        },
        "prefix_source": {"path": str(Path(prefix_result).resolve()), "sha256": sha256(prefix_result)} if prefix_result else None,
    }
    out.mkdir(parents=True, exist_ok=True)
    identity_path = out / "identity.json"
    if identity_path.is_file() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("stationkeeping branch identity changed")
    atomic_json(identity_path, identity)
    controller = FiniteStationkeeping(model, configuration, et, state, vehicle, original["command"], out, force, end)
    if prefix_result is not None and not (out / "checkpoint.json").exists():
        reuse_stationkeeping_prefix(controller, prefix_result, identity)
    return controller.run(identity)


def prepare_finite_burn(root, reference, configuration, output_directory, arrival_validation, targeting=False):
    """Retain a qualified finite-duration insertion seed and independent integrator comparison."""
    import copy
    import hashlib
    import os
    import platform

    import scipy

    from .common import atomic_json, knob, utc
    from .inputs import fetch

    root = Path(root).resolve()
    out = Path(output_directory).resolve()
    if not out.is_relative_to(root / "outputs"):
        raise ValueError("finite-burn outputs must remain in the private attempt")
    et, state, arrival = validated_arrival(arrival_validation)
    spec = configuration["finite_burn_proxy"]
    study = package_root()
    source_config = json.loads((study / "config/observatory/design_trajectories.json").read_text())
    model = ConditionalPrediction(reference, root, source_config["prediction"])
    sources = [fetch(row["url"], out / "inputs" / row["file"]) for row in spec["sources"]]
    for row, source in zip(spec["sources"], sources, strict=False):
        if source["sha256"] != row["sha256"]:
            raise ValueError(f"finite-burn primary source changed: {source['path']}")
    vehicle = copy.deepcopy(spec["vehicle"])
    vehicle["initial_mass_kg"] = vehicle["dry_mass_kg"] + vehicle["propellant_capacity_kg"]
    design = ControlledDesign(model, configuration, out / "context")
    basis, _ = design.basis(et)
    rotating = design.rotating_state(et, state)
    vertical = configuration["historical_constraints"]["initial_abs_vz_m_s"]
    delta = np.array([-rotating[3], 0.0, np.clip(rotating[5], -vertical, vertical) - rotating[5]])
    magnitude = float(np.linalg.norm(delta))
    budget = configuration["historical_constraints"]["loi_budget_m_s"]
    if not 0 < magnitude <= budget:
        raise ValueError("arrival-based finite-burn seed exceeds historical insertion budget or has no correction")
    isp = float(np.mean(vehicle["specific_impulse_range_s"]))
    thrust = vehicle["active_engine_count"] * spec["nominal_engine_thrust_n"]
    exhaust = isp * vehicle["standard_gravity_m_s2"]
    duration = vehicle["initial_mass_kg"] * (-np.expm1(-magnitude / exhaust)) * exhaust / thrust
    command = {
        "duration_s": float(duration),
        "thrust_n": thrust,
        "specific_impulse_s": isp,
        "direction_eclipj2000": (basis.T @ delta / magnitude).tolist(),
        "derivation": "cancel the initial rotating radial velocity and bring initial vertical velocity to the historical bound using a constant inertial resultant; an untargeted finite-duration seed, not an optimized next-crossing solution",
    }
    files = [
        Path(__file__),
        *[Path(__file__).with_name(name) for name in ("dynamics.py", "harmonics.py", "ephemeris.py")],
        *reference.kernel_paths,
        root / "inputs/gravity/egm96.json",
        root / "inputs/gravity/egm96_coefficients.npy",
    ]
    force_identity = {
        "files": {str(path): sha256(path) for path in files},
        "reference_configuration": reference.config,
        "coefficient_at_ignition_m2_kg": model.coefficient,
        "earth_gravity_degree": model.harmonics.degree,
        "gravity_fast_degree": model.harmonics.fast_degree,
        "configuration": configuration,
    }
    limits = {
        "position_m": knob("OBS_ROMAN_EVENT_CONVERGENCE_M", 1.0),
        "velocity_m_s": knob("OBS_ROMAN_EVENT_CONVERGENCE_M_S", 1e-5),
        "mass_kg": knob("OBS_ROMAN_BURN_MASS_TOL_KG", 1e-6),
    }
    identity = {
        "arrival": arrival,
        "sources": sources,
        "force_identity": force_identity,
        "vehicle": vehicle,
        "command": command,
        "limits": limits,
        "targeting": targeting,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numerical_environment": {
            key: value
            for key, value in os.environ.items()
            if key.startswith(("OBS_ROMAN_", "OBS_BURN_DIRECTION_", "OBS_INTEGRATOR_", "OBS_POSITION_ATOL_", "OBS_VELOCITY_ATOL_", "OBS_GRAVITY_"))
        },
    }
    branch = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = out / branch
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "identity.json", identity)
    epochs, nominal, receipt = finite_burn(model, et, state, vehicle, command, directory / "nominal", force_identity)
    independent_epochs, independent, independent_receipt = finite_burn(
        model, et, state, vehicle, command, directory / "independent", force_identity, "RK45", knob("OBS_ROMAN_BURN_REFINEMENT", 0.5)
    )
    if not np.array_equal(epochs, independent_epochs):
        raise ValueError("finite-burn independent epochs differ")
    with np.load(receipt["path"], allow_pickle=False) as first, np.load(independent_receipt["path"], allow_pickle=False) as second:
        error = first["local_state"] - second["local_state"]
    errors = {
        "position_m": float(np.linalg.norm(error[:, :3], axis=1).max()),
        "velocity_m_s": float(np.linalg.norm(error[:, 3:6], axis=1).max()),
        "mass_kg": float(np.abs(error[:, 6]).max()),
    }
    checks = {key: errors[key] <= limit for key, limit in limits.items()}
    checks["exact_six_state_seed"] = bool(np.array_equal(nominal[0, :6], state))
    checks["mass_balance"] = receipt["status"] == independent_receipt["status"] == "passed"
    sensitivity = []
    for engine_thrust in vehicle["engine_thrust_range_n"]:
        for case_isp in vehicle["specific_impulse_range_s"]:
            varied = {**command, "thrust_n": vehicle["active_engine_count"] * engine_thrust, "specific_impulse_s": case_isp}
            _, values, record = finite_burn(model, et, state, vehicle, varied, directory / "sensitivity", force_identity)
            sensitivity.append(
                {
                    "command": varied,
                    "final_state": values[-1].tolist(),
                    "position_difference_m": float(np.linalg.norm(values[-1, :3] - nominal[-1, :3])),
                    "velocity_difference_m_s": float(np.linalg.norm(values[-1, 3:6] - nominal[-1, 3:6])),
                    "resource_receipt": record,
                    "qualification": "rectangular engine-range scenario at fixed nominal duration, not a measured joint performance map or probabilistic covariance",
                }
            )
    result = {
        "schema": "observatory-finite-burn-candidate-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "scope": "finite-duration translation/resource component with an untargeted insertion seed",
        "identity": identity,
        "start_et": et,
        "end_et": float(epochs[-1]),
        "start_clock": reference.clock(et),
        "end_clock": reference.clock(float(epochs[-1])),
        "checks": checks,
        "errors": errors,
        "nominal": receipt,
        "independent": independent_receipt,
        "independent_qualification": "different adaptive integration method with the same declared physical acceleration implementation; this is numerical agreement, not independent force-model validation",
        "sensitivity": sensitivity,
        "pre_burn_rotating_state": rotating.tolist(),
        "post_burn_rotating_state": design.rotating_state(float(epochs[-1]), nominal[-1, :6]).tolist(),
        "propellant_state_at_source_boundary_kg": vehicle["propellant_capacity_kg"],
        "resource_history_qualification": spec["inventory_qualification"],
        "insertion_optimized": False,
        "stationkeeping_validated": False,
        "attitude_validated": False,
        "power_thermal_blowdown_validated": False,
        "expected_mission_path_accepted": False,
        "qualification": spec["qualification"],
        "utc": utc(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(directory / "result.json", result)
    if not all(checks.values()):
        raise ValueError(f"finite-burn component validation failed: {checks}")
    print(f"Roman finite-burn candidate complete status={result['status']} mission_path_accepted=False evidence={directory / 'result.json'}", flush=True)
    if targeting:
        target = FiniteBurnTarget(model, configuration, et, state, vehicle, command, directory / "targeting", force_identity).solve()
        if target["status"] != "passed":
            raise ValueError(f"finite-burn one-crossing target failed; retained evidence={directory / 'targeting/result.json'}")
    return result


def prepare_controlled_design(root, reference, configuration, output_directory, event_only=False, boundary_receipt=None):
    import hashlib
    import os

    from .common import atomic_json, knob, utc
    from .inputs import fetch

    study = package_root()
    root = Path(root).resolve()
    out = Path(output_directory).resolve()
    sources = []
    for source in configuration["sources"]:
        record = fetch(source["url"], root / source["file"])
        if record["sha256"] != source["sha256"]:
            raise ValueError("controlled-design source document changed")
        sources.append(record)
    config = json.loads((study / "config/observatory/design_trajectories.json").read_text())
    model = ConditionalPrediction(reference, root, config["prediction"])
    launch = reference.epoch(configuration["launch_utc"])
    boundary = None
    if boundary_receipt is not None:
        model.seed_et, model.seed, boundary = boundary_seed(reference, model.body, boundary_receipt)
    files = [
        Path(__file__),
        study / "src/observatory/cli/data/prepare_design_trajectories.py",
        study / "config/observatory/design_trajectories.json",
        study / "config/observatory/mission_sources.json",
        root / "inputs/gravity/egm96.json",
        root / "inputs/gravity/egm96_coefficients.npy",
        *reference.kernel_paths,
        model.source_path,
        model.audit_path,
        *[Path(__file__).with_name(name) for name in ("dynamics.py", "harmonics.py", "ephemeris.py")],
    ]
    if os.environ.get("OBS_ROMAN_INSERTION_SEED"):
        files.append(Path(os.environ["OBS_ROMAN_INSERTION_SEED"]).resolve())
    keys = (
        "OBS_ROMAN_CONTROL_REFINEMENT",
        "OBS_ROMAN_CROSSING_HORIZON_DAYS",
        "OBS_ROMAN_EVENT_POSITION_M",
        "OBS_ROMAN_FRAME_DIFFERENCE_S",
        "OBS_ROMAN_LOI_BUDGET_M_S",
        "OBS_ROMAN_TARGET_VELOCITY_M_S",
        "OBS_ROMAN_SHOOT_DIFFERENCE_FRACTION",
        "OBS_ROMAN_SHOOT_DIFFERENCE_M_S",
        "OBS_ROMAN_INITIAL_VZ_LIMIT_M_S",
        "OBS_ROMAN_INSERTION_SEED",
        "OBS_ROMAN_SHOOT_XTOL",
        "OBS_ROMAN_SHOOT_FTOL",
        "OBS_ROMAN_SHOOT_GTOL",
        "OBS_ROMAN_SHOOT_MAX_EVALUATIONS",
        "OBS_ROMAN_CHECKPOINT_S",
        "OBS_INTEGRATOR_MAX_STEP_S",
        "OBS_INTEGRATOR_RTOL",
        "OBS_POSITION_ATOL_M",
        "OBS_VELOCITY_ATOL_M_S",
        "OBS_ROMAN_PREDICTION_SAMPLE_S",
        "OBS_ROMAN_EVENT_CONVERGENCE_M",
        "OBS_ROMAN_EVENT_CONVERGENCE_M_S",
        "OBS_ROMAN_VALIDATION_CROSSINGS",
        "OBS_EARTH_GRAVITY_DEGREE",
        "OBS_GRAVITY_FAST_LEGENDRE_MAX_DEGREE",
        "OBS_GRAVITY_POLE_COSINE",
        "OBS_GRAVITY_POLE_DIFFERENCE_FRACTION",
    )
    if boundary is not None:
        files.extend([Path(boundary["receipt"]), *[Path(path) for path in boundary["source_files"]], Path(__file__).with_name("mission_coverage.py")])
    identity = {
        "configuration": configuration,
        "reference_configuration": reference.config,
        "sources": sources,
        "files": {str(path): sha256(path) for path in files},
        "environment": {name: os.environ.get(name) for name in keys},
        "seed": model.seed.tolist(),
        "seed_et": model.seed_et,
        "boundary_seed": boundary,
        "preparation_scope": "arrival_event_only" if event_only else "impulsive_insertion_intermediate",
    }
    branch = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = out / branch
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "identity.json", identity)
    frozen = directory / "source"
    frozen.mkdir(exist_ok=True)
    for path in files:
        if path.suffix in (".py", ".json") and path.is_relative_to(study):
            (frozen / path.name).write_bytes(path.read_bytes())
    design = ControlledDesign(model, configuration, directory)
    times, states, arrival = design.crossing(model.seed_et, model.seed)
    event_et = float(times[-1])
    event_state = states[-1]
    refined_times, refined_states, refined = design.crossing(model.seed_et, model.seed, design.refinement / 2)
    event_error = {
        "time_s": abs(event_et - float(refined_times[-1])),
        "position_m": float(np.linalg.norm(event_state[:3] - refined_states[-1, :3])),
        "velocity_m_s": float(np.linalg.norm(event_state[3:] - refined_states[-1, 3:])),
        "plane_m": abs(float(design.rotating_state(event_et, event_state)[1])),
    }
    age = (event_et - launch) / 86400.0
    window = configuration["historical_constraints"]["loi_days_after_launch"]
    checks = {
        "arrival_age": window[0] <= age <= window[1],
        "event_plane": event_error["plane_m"] <= design.event_tolerance,
        "event_position_convergence": event_error["position_m"] <= knob("OBS_ROMAN_EVENT_CONVERGENCE_M", 1.0),
        "event_velocity_convergence": event_error["velocity_m_s"] <= knob("OBS_ROMAN_EVENT_CONVERGENCE_M_S", 1e-5),
    }
    atomic_json(
        directory / "event_validation.json",
        {
            "checks": checks,
            "errors": event_error,
            "days_after_launch": age,
            "arrival_clock": reference.clock(event_et),
            "arriving_state": event_state.tolist(),
            "rotating_state": design.rotating_state(event_et, event_state).tolist(),
            "arcs": [arrival, refined],
            "utc": utc(),
        },
    )
    if not all(checks.values()):
        raise ValueError(f"controlled insertion event failed independent step refinement: {checks}")
    if event_only:
        result = {
            "schema": "observatory-controlled-arrival-v1",
            "status": "passed",
            "scope": "source-to-arrival event with step refinement; independent full-arc validation remains separate",
            "identity": identity,
            "event_validation": str(directory / "event_validation.json"),
            "event_validation_sha256": sha256(directory / "event_validation.json"),
            "insertion_optimized": False,
            "finite_thrust_validated": False,
            "stationkeeping_validated": False,
            "expected_mission_path_accepted": False,
            "utc": utc(),
            "job_id": os.environ.get("SLURM_JOB_ID"),
        }
        atomic_json(directory / "arrival_result.json", result)
        print(f"Roman arrival-only preparation complete evidence={directory / 'arrival_result.json'}", flush=True)
        return result
    insertion = design.insertion(event_et, event_state)
    post = event_state.copy()
    post[3:] += np.array(insertion["delta_inertial_m_s"])
    crossings = []
    current = event_et
    for index in range(knob("OBS_ROMAN_VALIDATION_CROSSINGS", 4)):
        epochs, values, record = design.crossing(current, post)
        current = float(epochs[-1])
        post = values[-1]
        rotating = design.libration_state(current, post)
        crossings.append({"index": index, "et": current, "clock": reference.clock(current), "rotating_state": rotating.tolist(), "arc": record})
        atomic_json(
            directory / "crossings.json",
            {"crossings": crossings, "qualification": "uncontrolled persistence after one idealized insertion; no stationkeeping claim"},
        )
    result = {
        "schema": "observatory-controlled-design-intermediate-v1",
        "branch": branch,
        "classification": configuration["classification"],
        "phase": "impulsive insertion differential correction",
        "controller_frame": configuration["frame_convention"],
        "insertion": insertion,
        "event_validation": checks,
        "crossings": crossings,
        "successive_vx_within_historical_bound": all(
            abs(row["rotating_state"][3]) <= configuration["historical_constraints"]["crossing_abs_vx_m_s"] for row in crossings
        ),
        "finite_thrust_validated": False,
        "stationkeeping_validated": False,
        "operational_prediction": False,
        "identity": identity,
        "utc": utc(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "qualification": configuration["qualification"],
    }
    atomic_json(directory / "result.json", result)
    print(f"Roman insertion intermediate complete evidence={directory / 'result.json'}", flush=True)
    return result
