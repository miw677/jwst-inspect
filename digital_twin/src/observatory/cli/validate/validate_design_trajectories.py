"""Audit every mission-design state against independent rotation and source-epoch origins."""

import argparse
import json
import uuid
from pathlib import Path

import matplotlib

from observatory.layout import package_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spiceypy as spice
from tqdm import tqdm

study = package_root()
from observatory.common import atomic_json, knob, sha256
from observatory.design_paths import ConditionalPrediction, DesignPaths
from observatory.ephemeris import Reference


def validate_prediction(root, manifest_path):
    import os
    import time

    from observatory.common import utc
    from observatory.dynamics import Propagator

    started = time.perf_counter()
    print(f"Conditional Roman validation start manifest={manifest_path} job_id={os.environ.get('SLURM_JOB_ID')}", flush=True)
    manifest = json.loads(manifest_path.read_text())
    reference = Reference(root, json.loads((root / "outputs/config.json").read_text()))
    if manifest.get("schema") != "observatory-conditional-prediction-v1":
        raise ValueError("unsupported conditional prediction manifest")
    for path, digest in manifest["identity"]["files"].items():
        if sha256(path) != digest:
            raise ValueError(f"conditional prediction source changed: {path}")
    for artifact in manifest["artifacts"]:
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError(f"conditional prediction artifact changed: {artifact['path']}")
    data = dict(np.load(manifest["path"], allow_pickle=False))
    model = ConditionalPrediction(reference, root, manifest["identity"]["configuration"])
    out = manifest_path.parent / "validation" / uuid.uuid4().hex
    out.mkdir(parents=True)
    artifacts = []
    checks = {}
    limits = manifest["identity"]["validation_tolerances"]
    epochs = data["et"]
    states = data["state_ssb_eclipj2000"]
    prediction_et = data["prediction_et"]
    ensemble = data["ensemble_ssb_eclipj2000"]
    seam = manifest["seam_index"]
    checks["finite_states"] = bool(all(np.isfinite(value).all() for value in data.values()))
    checks["strictly_increasing_epochs"] = bool(np.all(np.diff(epochs) > 0) and np.all(np.diff(prediction_et) > 0))
    checks["source_epoch_retention"] = bool(np.array_equal(epochs[: seam + 1], model.times))
    checks["one_continuous_branch"] = bool(np.array_equal(epochs[seam:], prediction_et) and np.array_equal(states[seam:], ensemble[:, 0]))
    checks["full_requested_span"] = bool(
        abs(prediction_et[-1] - prediction_et[0] - manifest["identity"]["duration_s"]) <= np.spacing(prediction_et[-1])
        and np.max(np.diff(prediction_et)) <= manifest["identity"]["sample_s"] + np.spacing(prediction_et[-1])
    )
    sun = np.array([spice.spkezr("10", float(et), "ECLIPJ2000", "NONE", "0")[0] for et in model.times]) * 1000.0
    expected = model.raw[:, 1:] * 1000.0 + sun
    checks["exact_original_states"] = bool(np.array_equal(states[: seam + 1], expected))
    checks["exact_six_state_seam"] = bool(
        np.array_equal(ensemble[0, 0], expected[-1]) and manifest["seam"]["position_jump_m"] == 0 and manifest["seam"]["velocity_jump_m_s"] == 0
    )
    expected_seed = np.array([model.seed + np.array(row["delta_state"]) for row in manifest["scenarios"]])
    checks["exact_sensitivity_seeds"] = bool(np.array_equal(ensemble[0], expected_seed))
    checks["no_stationkeeping_claim"] = manifest["l2_context"]["stationkeeping_validated"] is False
    difference = data["convergence_difference"]
    position_convergence = np.linalg.norm(difference[:, :, :3], axis=-1)
    velocity_convergence = np.linalg.norm(difference[:, :, 3:], axis=-1)
    checks["position_convergence"] = bool(position_convergence.max() <= limits["position_convergence_m"])
    checks["velocity_convergence"] = bool(velocity_convergence.max() <= limits["velocity_convergence_m_s"])
    for name, values, header in [
        (
            "convergence",
            np.column_stack((prediction_et, position_convergence.max(axis=1), velocity_convergence.max(axis=1))),
            "et_tdb_s,max_variant_position_error_m,max_variant_velocity_error_m_s",
        ),
        (
            "holdout",
            np.column_stack(
                (
                    data["holdout_et"],
                    np.linalg.norm((data["holdout_predicted"] - data["holdout_reference"])[:, :3], axis=1),
                    np.linalg.norm((data["holdout_predicted"] - data["holdout_reference"])[:, 3:], axis=1),
                )
            ),
            "et_tdb_s,position_residual_m,velocity_residual_m_s",
        ),
    ]:
        path = out / (name + ".csv")
        temporary = path.with_suffix(".tmp")
        np.savetxt(temporary, values, delimiter=",", header=header, comments="")
        temporary.replace(path)
        artifacts.append(path)
    sensitivities = []
    sensitivity_arrays = []
    for first in range(1, len(manifest["scenarios"]), 2):
        negative, positive = manifest["scenarios"][first : first + 2]
        minus, plus = ensemble[:, first], ensemble[:, first + 1]
        state_delta = np.asarray(positive["delta_state"])
        component = np.flatnonzero(state_delta)
        parameter = f"initial_state_{component[0]}" if len(component) else "cr_area_over_mass"
        units = ("m" if component[0] < 3 else "m/s") if len(component) else "m2/kg"
        step = float(state_delta[component[0]]) if len(component) else positive["delta_coefficient"]
        derivative = (plus - minus) / (2 * step)
        gradient_difference = (difference[:, first + 1] - difference[:, first]) / (2 * step)
        nonlinearity = (plus + minus) / 2 - ensemble[:, 0]
        separation = np.linalg.norm(plus[:, :3] - minus[:, :3], axis=1)
        sensitivity_arrays.append(
            np.column_stack(
                (
                    np.full(len(prediction_et), len(sensitivities)),
                    prediction_et,
                    derivative,
                    np.linalg.norm(nonlinearity[:, :3], axis=1),
                    np.linalg.norm(gradient_difference[:, :3], axis=1),
                )
            )
        )
        sensitivities.append(
            {
                "parameter": parameter,
                "input_unit": units,
                "symmetric_step": step,
                "final_state_derivative": derivative[-1].tolist(),
                "state_derivative_units": [f"m/({units})"] * 3 + [f"(m/s)/({units})"] * 3,
                "maximum_position_pair_separation_m": float(separation.max()),
                "maximum_position_midpoint_nonlinearity_m": float(np.linalg.norm(nonlinearity[:, :3], axis=1).max()),
                "maximum_position_derivative_convergence_difference": float(np.linalg.norm(gradient_difference[:, :3], axis=1).max()),
                "position_derivative_convergence_relative_to_max_response": float(
                    np.linalg.norm(gradient_difference[:, :3], axis=1).max() / np.linalg.norm(derivative[:, :3], axis=1).max()
                ),
                "qualification": "deterministic finite perturbation; no covariance or confidence interval",
            }
        )
    path = out / "sensitivities.csv"
    temporary = path.with_suffix(".tmp")
    np.savetxt(
        temporary,
        np.concatenate(sensitivity_arrays),
        delimiter=",",
        header="parameter_index,et_tdb_s,dx_dparameter,dy_dparameter,dz_dparameter,dvx_dparameter,dvy_dparameter,dvz_dparameter,midpoint_nonlinearity_m,position_derivative_convergence_difference",
        comments="",
    )
    temporary.replace(path)
    artifacts.append(path)
    origins = {
        body: np.asarray([spice.spkezr(code, float(et), "ECLIPJ2000", "NONE", "0")[0] for et in epochs]) * 1000.0
        for body, code in [("Sun", "10"), ("Earth", "399"), ("Moon", "301")]
    }
    frame_errors = {}
    for frame, body in [("heliocentric", "Sun"), ("earth", "Earth"), ("moon", "Moon")]:
        frame_errors[frame] = float(np.linalg.norm(data[frame] - (states[:, :3] - origins[body][:, :3]), axis=1).max())
    frame_errors["barycentric"] = float(np.linalg.norm(data["barycentric"] - states[:, :3], axis=1).max())
    frame_errors["rotating_distance"] = float(np.abs(np.linalg.norm(data["sun_earth_rotating"], axis=1) - np.linalg.norm(data["earth"], axis=1)).max())
    checks["frame_round_trip"] = all(error <= limits["frame_position_m"] for error in frame_errors.values())
    propagator = Propagator(reference, root, None, load_maneuvers=False)
    force_errors = []
    try:
        for et, state in tqdm(zip(prediction_et, ensemble[:, 0], strict=False), total=len(prediction_et), desc="Conditional force-owner agreement"):
            physical, active = reference.states(float(et))
            physical[model.index] = state
            active[model.index] = True
            actual = model.acceleration(float(et), state[None, :3], np.array([model.coefficient]))[0]
            expected_force = propagator.acceleration(physical[:, :3], active, float(et))[model.index]
            force_errors.append(float(np.linalg.norm(actual - expected_force)))
    finally:
        propagator.pool.shutdown()
    checks["force_owner_agreement"] = max(force_errors) <= limits["force_agreement_m_s2"]
    path = out / "force_agreement.csv"
    temporary = path.with_suffix(".tmp")
    np.savetxt(temporary, np.column_stack((prediction_et, force_errors)), delimiter=",", header="et_tdb_s,acceleration_difference_m_s2", comments="")
    temporary.replace(path)
    artifacts.append(path)
    holdout_delta = data["holdout_predicted"] - data["holdout_reference"]
    holdout = {
        "position_max_residual_m": float(np.linalg.norm(holdout_delta[:, :3], axis=1).max()),
        "velocity_max_residual_m_s": float(np.linalg.norm(holdout_delta[:, 3:], axis=1).max()),
        "start": reference.clock(float(data["holdout_et"][0])),
        "end": reference.clock(float(data["holdout_et"][-1])),
        "qualification": "same-source holdout from an earlier state of the official predicted transfer; not independent tracking and not a future truth oracle",
    }
    plt.rcParams.update(
        {
            "figure.facecolor": "#121212",
            "axes.facecolor": "#121212",
            "axes.edgecolor": "#76b900",
            "text.color": "#e8e8e8",
            "axes.labelcolor": "#e8e8e8",
            "xtick.color": "#e8e8e8",
            "ytick.color": "#e8e8e8",
            "grid.color": "#3a3a3a",
            "legend.facecolor": "#1a1a1a",
            "legend.labelcolor": "#e8e8e8",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(knob("OBS_ROMAN_FIGURE_WIDTH_IN", 14.0), knob("OBS_ROMAN_FIGURE_HEIGHT_IN", 10.0)))
    position = data["sun_earth_rotating"] / 1e6
    days = (prediction_et - prediction_et[0]) / 86400.0
    for ax, (first, second) in zip(axes[0], [(0, 1), (0, 2)], strict=False):
        ax.plot(position[: seam + 1, first], position[: seam + 1, second], color="#e8e8e8", label="Retained official transfer")
        ax.plot(position[seam:, first], position[seam:, second], color="#ff5252", label="Conditional coast")
        ax.scatter(position[seam, first], position[seam, second], color="#76b900", label="Exact state seam")
        ax.set_xlabel("XYZ"[first] + " (10³ km)")
        ax.set_ylabel("XYZ"[second] + " (10³ km)")
        ax.set_title("Earth-origin Sun–Earth rotating frame")
        ax.set_aspect("equal", adjustable="box")
        ax.grid()
    ax = axes[1, 0]
    ax.plot(days, position_convergence.max(axis=1), color="#76b900", label="Maximum across all variants")
    ax.set_xlabel("Days after source seed")
    ax.set_ylabel("Position convergence difference (m)")
    ax.set_title("Step and tolerance refinement")
    ax.grid()
    ax.legend()
    ax = axes[1, 1]
    ax.plot((data["holdout_et"] - data["holdout_et"][0]) / 86400.0, np.linalg.norm(holdout_delta[:, :3], axis=1) / 1000.0, color="#76b900")
    ax.set_xlabel("Days after holdout seed")
    ax.set_ylabel("Position residual (km)")
    ax.set_title("Same-source predicted-transfer holdout")
    ax.grid()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3)
    figure.suptitle("Roman conditional coast from a retained official state\nFuture maneuver and covariance information are unavailable")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    plot = out / "prediction_diagnostics.png"
    figure.savefig(plot, dpi=knob("OBS_ROMAN_FIGURE_DPI", 160))
    plt.close(figure)
    artifacts.append(plot)
    sidecar = plot.with_suffix(".sidecar.json")
    atomic_json(
        sidecar,
        {
            "source_manifest": str(manifest_path),
            "source_manifest_sha256": sha256(manifest_path),
            "data_path": manifest["path"],
            "data_sha256": manifest["sha256"],
            "plot_sha256": sha256(plot),
            "seam_index": seam,
            "position_display_divisor_m": 1e6,
            "holdout_position_display_divisor_m": 1000.0,
            "elapsed_time_divisor_s": 86400.0,
            "qualification": manifest["qualification"],
            "uncertainty": manifest["uncertainty"],
            "numerical_limits": limits,
            "checks": checks,
        },
    )
    artifacts.append(sidecar)
    result = {
        "status": "passed" if all(checks.values()) else "failed",
        "scope": "source retention, exact position/velocity seam, numerical convergence, deterministic sensitivities, frame integrity and agreement with the existing force owner; no operational L2 or stationkeeping acceptance",
        "checks": checks,
        "limits": limits,
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256(manifest_path),
        "branch": manifest["branch"],
        "max_position_convergence_m": float(position_convergence.max()),
        "max_velocity_convergence_m_s": float(velocity_convergence.max()),
        "frame_max_errors_m": frame_errors,
        "force_max_difference_m_s2": max(force_errors),
        "holdout": holdout,
        "sensitivities": sensitivities,
        "l2_context": manifest["l2_context"],
        "uncertainty": manifest["uncertainty"],
        "artifacts": [{"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size} for path in artifacts],
        "validation_source_sha256": sha256(__file__),
    }
    result.update(utc=utc(), elapsed_s=time.perf_counter() - started, job_id=os.environ.get("SLURM_JOB_ID"))
    atomic_json(out / "result.json", result)
    print(f"Conditional Roman validation status={result['status']} evidence={out / 'result.json'}", flush=True)
    return result


def validate_controlled(root, result_path, full_arc=False, output_directory=None):
    import time

    from scipy.integrate import solve_ivp

    from observatory.common import utc
    from observatory.dynamics import Propagator

    started = time.perf_counter()
    record = json.loads(result_path.read_text())
    ref = Reference(root, json.loads((root / "outputs/config.json").read_text()))
    out = Path(output_directory).resolve() if output_directory is not None else result_path.parent / "validation" / uuid.uuid4().hex
    if not out.resolve().is_relative_to(root.resolve() / "outputs"):
        raise ValueError("controlled validation output must remain inside private attempt outputs")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise FileExistsError("controlled validation is complete; use a new output directory")
    if record.get("schema") == "observatory-controlled-arrival-v1":
        event_path = Path(record["event_validation"])
        if sha256(event_path) != record["event_validation_sha256"]:
            raise ValueError("arrival event receipt changed")
        result_path = event_path
        record = json.loads(event_path.read_text())
    event_only = result_path.name == "event_validation.json" and "checks" in record and "arcs" in record
    if event_only:
        record = {"identity": json.loads((result_path.parent / "identity.json").read_text()), "crossings": [], "operational_prediction": False}
    elif record.get("schema") != "observatory-controlled-design-intermediate-v1":
        raise ValueError("unsupported controlled-design intermediate")
    for path, digest in record["identity"]["files"].items():
        if sha256(path) != digest:
            raise ValueError(f"controlled-design source changed: {path}")
    event = json.loads((result_path.parent / "event_validation.json").read_text())
    arcs = [event["arcs"][0], *[entry["arc"] for entry in record["crossings"]]]
    datasets = []
    for arc in arcs:
        if sha256(arc["path"]) != arc["sha256"]:
            raise ValueError("controlled-design arc changed")
        with np.load(arc["path"]) as data:
            datasets.append({key: data[key] for key in data.files})
    checks = {
        "finite_and_ordered": all(np.isfinite(d["state"]).all() and np.all(np.diff(d["et"]) > 0) for d in datasets),
        "exact_source_seed": bool(np.array_equal(datasets[0]["state"][0], record["identity"]["seed"])),
        "event_refinement": all(event["checks"].values()),
        "no_operational_claim": not record["operational_prediction"],
    }
    if not event_only:
        checks.update(
            insertion_budget=record["insertion"]["delta_v_m_s"] <= record["insertion"]["budget_m_s"],
            explicit_impulsive_qualification="impulsive" in record["insertion"]["qualification"],
        )
        before = datasets[0]["state"][-1]
        after = datasets[1]["state"][0]
        delta = np.array(record["insertion"]["delta_inertial_m_s"])
        checks["no_position_snap"] = bool(np.array_equal(before[:3], after[:3]))
        checks["recorded_velocity_impulse"] = bool(np.linalg.norm(after[3:] - before[3:] - delta) <= knob("OBS_ROMAN_IMPULSE_ROUND_OFF_M_S", 1e-10))
        checks["coast_segment_continuity"] = all(
            np.array_equal(a["state"][-1], b["state"][0]) and a["et"][-1] == b["et"][0] for a, b in zip(datasets[1:-1], datasets[2:], strict=False)
        )
    limits = {
        "independent_position_m": knob("OBS_ROMAN_INDEPENDENT_ARC_POSITION_M", 1.0),
        "independent_velocity_m_s": knob("OBS_ROMAN_INDEPENDENT_ARC_VELOCITY_M_S", 1e-5),
        "event_plane_m": knob("OBS_ROMAN_EVENT_POSITION_M", 0.001),
    }
    atomic_json(
        out / "acceptance.json",
        {"limits": limits, "utc": utc(), "qualification": "component verification only; no finite-thrust, stationkeeping or complete mission acceptance"},
    )
    frame_rows = []
    cross_rows = []
    integration = []
    propagator = Propagator(ref, root, None, load_maneuvers=False)
    craft = ref.indices["Roman"]
    try:
        for index, data in enumerate(datasets):
            epochs = data["et"]
            states = data["state"]
            sun = np.array([spice.spkezr("10", float(t), "ECLIPJ2000", "NONE", "0")[0] for t in epochs]) * 1000.0
            earth = np.array([spice.spkezr("399", float(t), "ECLIPJ2000", "NONE", "0")[0] for t in epochs]) * 1000.0
            relative = states[:, :3] - earth[:, :3]
            axis = earth[:, :3] - sun[:, :3]
            axis /= np.linalg.norm(axis, axis=1)[:, None]
            normal = np.cross(earth[:, :3] - sun[:, :3], earth[:, 3:] - sun[:, 3:])
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            transverse = np.cross(normal, axis)
            positions = np.stack([np.sum(relative * direction, axis=1) for direction in (axis, transverse, normal)], axis=1)
            lev = np.degrees(np.arccos(np.clip(positions[:, 0] / np.linalg.norm(positions, axis=1), -1, 1)))
            frame_rows.append(np.c_[np.full(len(epochs), index), epochs, positions, lev])
            crossing = {
                "segment": index,
                "et": float(epochs[-1]),
                "independent_plane_residual_m": float(positions[-1, 1]),
                "orbital_normal_ecliptic_angle_deg": float(np.degrees(np.arccos(np.clip(normal[-1, 2], -1, 1)))),
            }
            if not event_only and "controller_frame" in record:
                et = float(epochs[-1])
                interval = knob("OBS_ROMAN_VALIDATION_FRAME_INTERVAL_S", 10.0)
                relative_sun = earth[-1] - sun[-1]
                distance = np.linalg.norm(relative_sun[:3])
                x = axis[-1]
                z = normal[-1]
                xdot = (relative_sun[3:] - x * np.dot(x, relative_sun[3:])) / distance
                velocities = []
                for offset in (-interval, interval):
                    velocities.append((np.array(spice.spkezr("399", et + offset, "ECLIPJ2000", "NONE", "10")[0]) * 1000.0)[3:])
                acceleration = (velocities[1] - velocities[0]) / (2 * interval)
                momentum = np.cross(relative_sun[:3], relative_sun[3:])
                hdot = np.cross(relative_sun[:3], acceleration)
                zdot = (hdot - z * np.dot(z, hdot)) / np.linalg.norm(momentum)
                ydot = np.cross(zdot, x) + np.cross(z, xdot)
                rotation = np.array([x, transverse[-1], z])
                derivative = np.array([xdot, ydot, zdot])
                mu = ref.body_mu[ref.indices["Earth"]] / (ref.body_mu[ref.indices["Earth"]] + ref.body_mu[ref.indices["Sun"]])
                variable = np.poly1d([1.0, 0.0])
                polynomial = (1 - mu) * variable**2 + mu * (variable + 1) ** 2 - (variable + 1 - mu) * variable**2 * (variable + 1) ** 2
                roots = np.roots(polynomial)
                fraction = min(root.real for root in roots if abs(root.imag) < knob("OBS_ROMAN_L2_ROOT_IMAGINARY_TOLERANCE", 1e-12) and root.real > 0)
                relative_l2 = states[-1] - earth[-1] - fraction * relative_sun
                velocity_l2 = rotation @ relative_l2[3:] + derivative @ relative_l2[:3]
                crossing["independent_l2_rotating_velocity_m_s"] = velocity_l2.tolist()
                if index:
                    crossing["recorded_velocity_difference_m_s"] = float(
                        np.linalg.norm(velocity_l2 - np.array(record["crossings"][index - 1]["rotating_state"][3:]))
                    )
            cross_rows.append(crossing)
            start = float(epochs[0])
            duration = float(epochs[-1] - start) if full_arc else knob("OBS_ROMAN_INDEPENDENT_ARC_DAYS", 1.0) * 86400.0
            selected = np.flatnonzero(epochs <= start + duration)[-1]
            end = float(epochs[selected])
            initial = states[0]
            origin = initial[:3].copy()
            velocity = initial[3:].copy()

            def independent_rhs(et, local):
                absolute = np.r_[origin + velocity * (et - start) + local[:3], velocity + local[3:]]
                physical, active = ref.states(et)
                physical[craft] = absolute
                active[craft] = True
                return np.r_[local[3:], propagator.acceleration(physical[:, :3], active, et)[craft]]

            def restore_independent(et, local):
                return np.r_[origin + velocity * (et - start) + local[:3], velocity + local[3:]]

            def independent_plane(et, local):
                earth_state = np.asarray(spice.spkezr("399", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
                sun_state = np.asarray(spice.spkezr("10", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
                relative_sun = earth_state - sun_state
                x = relative_sun[:3] / np.linalg.norm(relative_sun[:3])
                z = np.cross(relative_sun[:3], relative_sun[3:])
                z /= np.linalg.norm(z)
                return float(np.cross(z, x) @ (restore_independent(et, local)[:3] - earth_state[:3]))

            solve_event = bool(full_arc and event_only)
            independent_plane.direction = -float(np.sign(independent_plane(start, np.zeros(6))))
            independent_plane.terminal = False
            independent_event = None
            if solve_event and not independent_plane.direction:
                raise ValueError("independent arrival starts exactly on the event plane")
            parameters = {
                "rtol": knob("OBS_ROMAN_INDEPENDENT_RTOL", 1e-12),
                "atol": np.r_[
                    [knob("OBS_ROMAN_INDEPENDENT_POSITION_ATOL_M", 0.0001)] * 3, [knob("OBS_ROMAN_INDEPENDENT_VELOCITY_ATOL_M_S", 1e-10)] * 3
                ].tolist(),
                "max_step": knob("OBS_ROMAN_INDEPENDENT_STEP_S", 300.0),
                "checkpoint_s": knob("OBS_ROMAN_CHECKPOINT_S", 86400.0),
            }
            if (
                not np.isfinite([parameters["rtol"], parameters["max_step"], parameters["checkpoint_s"], *parameters["atol"]]).all()
                or min(parameters["rtol"], parameters["max_step"], parameters["checkpoint_s"], *parameters["atol"]) <= 0
            ):
                raise ValueError("independent integration parameters must be finite and positive")
            cursor = start
            local = np.zeros(6)
            errors = []
            evaluations = 0
            directory = out / "independent" / str(index)
            directory.mkdir(parents=True, exist_ok=True)
            while cursor < end:
                finish = min(cursor + parameters["checkpoint_s"], end)
                mask = (epochs > cursor) & (epochs <= finish)
                sample_epochs = epochs[mask]
                checkpoint = directory / f"{cursor.hex()}_{finish.hex()}.json"
                data_path = checkpoint.with_suffix(".npz")
                identity = {
                    "source": str(result_path),
                    "source_sha256": sha256(result_path),
                    "implementation_sha256": sha256(__file__),
                    "full_arc": full_arc,
                    "segment": index,
                    "start": cursor,
                    "end": finish,
                    "initial_local": local.tolist(),
                    "parameters": parameters,
                }
                if checkpoint.is_file():
                    cached = json.loads(checkpoint.read_text())
                    if cached["identity"] != identity or sha256(data_path) != cached["sha256"]:
                        raise ValueError("independent arc checkpoint changed")
                    with np.load(data_path, allow_pickle=False) as saved:
                        if not np.array_equal(saved["et"], sample_epochs):
                            raise ValueError("independent arc checkpoint epochs changed")
                        current = saved["errors"]
                        local = saved["final_local"]
                        evaluations += int(saved["evaluations"])
                        if solve_event and len(saved["event_et"]):
                            independent_event = (float(saved["event_et"][0]), saved["event_local"][0])
                    print(f"Roman independent checkpoint hit path={checkpoint} completed_et={finish}", flush=True)
                else:
                    solution = solve_ivp(
                        independent_rhs,
                        (cursor, finish),
                        local,
                        method="RK45",
                        rtol=parameters["rtol"],
                        atol=np.array(parameters["atol"]),
                        max_step=parameters["max_step"],
                        dense_output=True,
                        events=independent_plane if solve_event else None,
                    )
                    if not solution.success:
                        raise RuntimeError(solution.message)
                    sampled = solution.sol(sample_epochs).T if len(sample_epochs) else np.empty((0, 6))
                    sampled[:, :3] += origin + velocity[None, :] * (sample_epochs[:, None] - start)
                    sampled[:, 3:] += velocity
                    current = sampled - states[mask]
                    local = solution.y[:, -1]
                    evaluations += solution.nfev
                    temporary = data_path.with_suffix(".tmp")
                    event_epochs = solution.t_events[0] if solve_event else np.empty(0)
                    event_locals = solution.y_events[0] if solve_event else np.empty((0, 6))
                    if solve_event and len(event_epochs) and independent_event is None:
                        independent_event = (float(event_epochs[0]), event_locals[0])
                    with temporary.open("wb") as stream:
                        np.savez_compressed(
                            stream,
                            et=sample_epochs,
                            errors=current,
                            final_local=local,
                            evaluations=solution.nfev,
                            event_et=event_epochs,
                            event_local=event_locals,
                        )
                    temporary.replace(data_path)
                    atomic_json(checkpoint, {"identity": identity, "path": str(data_path), "sha256": sha256(data_path), "utc": utc()})
                errors.append(current)
                cursor = finish
                atomic_json(directory / "heartbeat.json", {"completed_et": cursor, "target_et": end, "evaluations": evaluations, "utc": utc()})
                print(f"Roman independent arc progress segment={index} completed_et={cursor} target_et={end} evaluations={evaluations}", flush=True)
            error = np.vstack(errors)
            if solve_event:
                same_time_plane = independent_plane(end, local)
                guard_evaluations = 0
                if independent_event is None:
                    independent_plane.terminal = True
                    guard = solve_ivp(
                        independent_rhs,
                        (end, end + parameters["max_step"]),
                        local,
                        method="RK45",
                        rtol=parameters["rtol"],
                        atol=np.array(parameters["atol"]),
                        max_step=parameters["max_step"],
                        events=independent_plane,
                    )
                    if not guard.success:
                        raise RuntimeError(guard.message)
                    guard_evaluations = guard.nfev
                    if len(guard.t_events[0]):
                        independent_event = (float(guard.t_events[0][0]), guard.y_events[0][0])
                crossing["independent_rk45_event"] = None
                if independent_event is not None:
                    event_et, event_local = independent_event
                    event_state = restore_independent(event_et, event_local)
                    delta = event_state - states[-1]
                    crossing["independent_rk45_event"] = {
                        "et": event_et,
                        "clock": ref.clock(event_et),
                        "state_ssb_eclipj2000_m_m_s": event_state.tolist(),
                        "time_difference_s": event_et - end,
                        "position_difference_at_own_events_m": float(np.linalg.norm(delta[:3])),
                        "velocity_difference_at_own_events_m_s": float(np.linalg.norm(delta[3:])),
                        "plane_residual_m": independent_plane(event_et, event_local),
                        "plane_residual_at_original_event_time_m": same_time_plane,
                        "search_extension_s": parameters["max_step"] if guard_evaluations else 0.0,
                        "extension_evaluations": guard_evaluations,
                        "criterion": "Both separately solved events must meet the unchanged plane tolerance; their six-states at their own event times must meet the existing independent position and velocity limits. Time difference is reported without introducing a separate time threshold.",
                    }
                atomic_json(directory / "event.json", crossing)
            integration.append(
                {
                    "segment": index,
                    "start_et": start,
                    "end_et": end,
                    "requested_end_et": float(epochs[-1]),
                    "full_arc": full_arc,
                    "comparison_samples": len(error),
                    "position_error_m": float(np.linalg.norm(error[:, :3], axis=1).max()),
                    "velocity_error_m_s": float(np.linalg.norm(error[:, 3:], axis=1).max()),
                    "error_statistic": "maximum over every retained source-arc sample after the initial state",
                    "evaluations": evaluations,
                    "method": "independent RK45 using existing Propagator acceleration and a fixed affine coordinate origin",
                    "parameters": parameters,
                    "checkpoint_directory": str(directory),
                }
            )
            print(
                f"Roman controlled independent check segment={index} position_m={integration[-1]['position_error_m']} velocity_m_s={integration[-1]['velocity_error_m_s']}",
                flush=True,
            )
    finally:
        propagator.pool.shutdown()
    checks["independent_full_arc_dynamics" if full_arc else "independent_short_arc_dynamics"] = all(
        row["position_error_m"] <= limits["independent_position_m"] and row["velocity_error_m_s"] <= limits["independent_velocity_m_s"] for row in integration
    )
    checks["retained_event_frame_plane_positions"] = all(abs(row["independent_plane_residual_m"]) <= limits["event_plane_m"] for row in cross_rows)
    if full_arc and event_only:
        checks["independently_solved_rk45_event"] = all(
            row.get("independent_rk45_event") is not None
            and abs(row["independent_rk45_event"]["plane_residual_m"]) <= limits["event_plane_m"]
            and row["independent_rk45_event"]["position_difference_at_own_events_m"] <= limits["independent_position_m"]
            and row["independent_rk45_event"]["velocity_difference_at_own_events_m_s"] <= limits["independent_velocity_m_s"]
            for row in cross_rows
        )
    if full_arc:
        checks["independent_complete_horizon"] = all(
            row["end_et"] == row["requested_end_et"] and row["comparison_samples"] == len(data["et"]) - 1
            for row, data in zip(integration, datasets, strict=False)
        )
    if not event_only and "controller_frame" in record:
        checks["independent_l2_velocity"] = all(
            row.get("recorded_velocity_difference_m_s", 0.0) <= knob("OBS_ROMAN_VALIDATION_FRAME_VELOCITY_M_S", 1e-5) for row in cross_rows
        )
    positions = np.concatenate(frame_rows)
    path = out / "rotating_states.csv"
    np.savetxt(path, positions, delimiter=",", header="segment,et_tdb_s,x_m,y_m,z_m,lev_deg", comments="")
    configuration = record["identity"]["configuration"]
    bounds = configuration["historical_constraints"]["lev_deg"]
    post = positions[positions[:, 0] > 0]
    science = {
        "successive_crossing_vx_bound": record.get("successive_vx_within_historical_bound", False),
        "post_insertion_lev_bound": bool(len(post) and post[:, 5].min() >= bounds[0] and post[:, 5].max() <= bounds[1]),
        "finite_thrust": record.get("finite_thrust_validated", False),
        "stationkeeping": record.get("stationkeeping_validated", False),
        "attitude_and_ground_station_visibility": False,
    }
    plt.rcParams.update(
        {
            "figure.facecolor": "#121212",
            "axes.facecolor": "#121212",
            "axes.edgecolor": "#76b900",
            "text.color": "#e8e8e8",
            "axes.labelcolor": "#e8e8e8",
            "xtick.color": "#e8e8e8",
            "ytick.color": "#e8e8e8",
            "grid.color": "#3a3a3a",
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(knob("OBS_DESIGN_FIGURE_WIDTH_IN", 15.0), knob("OBS_DESIGN_FIGURE_HEIGHT_IN", 5.0)))
    for ax, (first, second) in zip(axes, ((2, 3), (2, 4), (3, 4)), strict=False):
        for segment in np.unique(positions[:, 0]):
            values = positions[positions[:, 0] == segment]
            ax.plot(
                values[:, first] / 1e6,
                values[:, second] / 1e6,
                color="#e8e8e8" if segment == 0 else "#ff5252",
                label="Transfer after source cutoff" if segment == 0 else ("Impulsive design continuation" if segment == 1 else None),
            )
        ax.set_xlabel("XYZ"[first - 2] + " (10³ km)")
        ax.set_ylabel("XYZ"[second - 2] + " (10³ km)")
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, facecolor="#1a1a1a", labelcolor="#e8e8e8", loc="lower center")
    figure.suptitle(
        ("Roman source-to-arrival engineering coast" if event_only else "Roman insertion engineering intermediate")
        + "\nEarth-origin Sun–Earth rotating coordinates; no finite-thrust or stationkeeping acceptance"
    )
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    plot = out / ("arrival_diagnostics.png" if event_only else "insertion_diagnostics.png")
    figure.savefig(plot, dpi=knob("OBS_DESIGN_FIGURE_DPI", 160))
    plt.close(figure)
    atomic_json(
        plot.with_suffix(".sidecar.json"),
        {
            "source": str(result_path),
            "source_sha256": sha256(result_path),
            "csv": str(path),
            "csv_sha256": sha256(path),
            "plot_sha256": sha256(plot),
            "position_display_divisor_m": 1e6,
            "open_mission_gates": science,
            "checks": checks,
        },
    )
    result = {
        "status": "passed" if all(checks.values()) else "failed",
        "scope": "arrival-event component only" if event_only else "impulsive engineering insertion component only",
        "checks": checks,
        "open_mission_gates": science,
        "limits": limits,
        "independent_integration": integration,
        "independent_events": cross_rows,
        "lev_after_insertion_deg": {"min": float(post[:, 5].min()), "max": float(post[:, 5].max())} if len(post) else None,
        "source": str(result_path),
        "source_sha256": sha256(result_path),
        "csv": str(path),
        "csv_sha256": sha256(path),
        "validation_source_sha256": sha256(__file__),
        "elapsed_s": time.perf_counter() - started,
        "utc": utc(),
        "expected_mission_path_accepted": False,
    }
    result["plot"] = str(plot)
    result["plot_sha256"] = sha256(plot)
    atomic_json(out / "result.json", result)
    print(f"Roman controlled component validation status={result['status']} evidence={out / 'result.json'}", flush=True)
    return result


def independent_crossing_direction(position, velocity, tolerance):
    direction = -int(np.sign(position)) if abs(position) > tolerance else -int(np.sign(velocity))
    if not direction:
        raise ValueError("independent rotating-plane event is tangential; crossing direction is undefined")
    return direction


def validate_finite_burn(root, result_path, out):
    import platform
    import time

    import scipy
    from scipy.integrate import solve_ivp

    from observatory.common import utc
    from observatory.design_paths import validated_arrival
    from observatory.dynamics import Propagator

    root = Path(root).resolve()
    result_path = Path(result_path).resolve()
    out = Path(out).resolve()
    began = time.perf_counter()
    target = json.loads(result_path.read_text())
    if not out.is_relative_to(root / "outputs"):
        raise ValueError("finite-burn validation must remain in the private attempt")
    if target.get("schema") == "observatory-finite-burn-target-v1" and target.get("expected_mission_path_accepted") is False:
        candidate = target["final_candidate"]
        parent_path = result_path.parent.parent / "identity.json"
        target_status = target["status"]
    elif {"identity", "burn", "coast", "residual_m_s", "next_crossing_et"}.issubset(target) and result_path.parent.parent.name == "candidates":
        candidate = target
        parent_path = result_path.parents[3] / "identity.json"
        target_status = "candidate_only_not_accepted"
    else:
        raise ValueError("unsupported or overclaimed finite-burn target receipt")
    out.mkdir(parents=True, exist_ok=True)
    parent = json.loads(parent_path.read_text())
    start, initial, arrival = validated_arrival(parent["arrival"]["validation"])
    if (
        arrival != parent["arrival"]
        or candidate["identity"]["force_identity"] != parent["force_identity"]
        or candidate["identity"]["initial_et"] != start
        or not np.array_equal(candidate["identity"]["initial_state"], initial)
    ):
        raise ValueError("finite-burn candidate differs from the independently checked source branch")
    if candidate["burn"].get("status") != "passed":
        raise ValueError("finite-burn candidate failed the maneuver resource gate")
    for path, digest in parent["force_identity"]["files"].items():
        if sha256(path) != digest:
            raise ValueError(f"finite-burn source changed: {path}")
        if Path(path).name in ("dynamics.py", "harmonics.py", "ephemeris.py") and sha256(study / "src/observatory" / Path(path).name) != digest:
            raise ValueError(f"independent force source differs from the retained branch: {Path(path).name}")
    for name in ("burn", "coast"):
        if sha256(candidate[name]["path"]) != candidate[name]["sha256"]:
            raise ValueError(f"finite-burn {name} states changed")
    burn = dict(np.load(candidate["burn"]["path"], allow_pickle=False))
    coast = dict(np.load(candidate["coast"]["path"], allow_pickle=False))
    command = candidate["identity"]["command"]
    vehicle = candidate["identity"]["vehicle"]
    mass = vehicle["initial_mass_kg"]
    duration = command["duration_s"]
    burn_end = start + duration
    if (
        not np.array_equal(burn["state"][0, :6], initial)
        or burn["state"][0, 6] != mass
        or burn["et"][0] != start
        or burn["et"][-1] != burn_end
        or burn["et"][-1] != coast["et"][0]
        or not np.array_equal(burn["state"][-1, :6], coast["state"][0])
        or burn["state"][-1, 6] != candidate["coast_mass_kg"]
    ):
        raise ValueError("finite-burn/coast source state or mass discontinuity")
    epochs = np.r_[burn["et"], coast["et"][1:]]
    expected = np.vstack((burn["state"], np.c_[coast["state"][1:], np.full(len(coast["et"]) - 1, candidate["coast_mass_kg"])]))
    end = float(epochs[-1])
    if not np.isfinite(expected).all() or not np.isfinite(epochs).all() or not np.all(np.diff(epochs) > 0):
        raise ValueError("finite-burn/coast states or epochs are invalid")
    parameters = {
        "rtol": knob("OBS_ROMAN_INDEPENDENT_RTOL", 1e-13),
        "atol": np.r_[
            [knob("OBS_ROMAN_INDEPENDENT_POSITION_ATOL_M", 0.00001)] * 3,
            [knob("OBS_ROMAN_INDEPENDENT_VELOCITY_ATOL_M_S", 1e-11)] * 3,
            knob("OBS_ROMAN_BURN_MASS_ATOL_KG", 1e-9),
        ].tolist(),
        "max_step": knob("OBS_ROMAN_INDEPENDENT_STEP_S", 150.0),
        "burn_max_step": knob("OBS_ROMAN_BURN_STEP_S", 30.0),
        "checkpoint_s": knob("OBS_ROMAN_CHECKPOINT_S", 86400.0),
    }
    limits = {
        "position_m": knob("OBS_ROMAN_INDEPENDENT_ARC_POSITION_M", 1.0),
        "velocity_m_s": knob("OBS_ROMAN_INDEPENDENT_ARC_VELOCITY_M_S", 1e-5),
        "mass_kg": knob("OBS_ROMAN_BURN_MASS_TOL_KG", 1e-6),
        "plane_m": knob("OBS_ROMAN_EVENT_POSITION_M", 0.001),
    }
    numeric = np.r_[
        parameters["rtol"], parameters["atol"], parameters["max_step"], parameters["burn_max_step"], parameters["checkpoint_s"], list(limits.values())
    ]
    if not np.isfinite(numeric).all() or np.any(numeric <= 0):
        raise ValueError("finite-burn independent numerical controls must be finite and positive")
    reference = Reference(root, parent["force_identity"]["reference_configuration"])
    propagator = Propagator(reference, root, None, load_maneuvers=False)
    force_identity = {
        "mission": propagator.mission.signature(),
        "earth_gravity_degree": propagator.earth_harmonics.degree,
        "gravity_fast_degree": propagator.earth_harmonics.fast_degree,
        "pole_cosine": knob("OBS_GRAVITY_POLE_COSINE", 1e-6),
        "pole_difference_fraction": knob("OBS_GRAVITY_POLE_DIFFERENCE_FRACTION", 1e-6),
        "frame_difference_s": knob("OBS_ROMAN_FRAME_DIFFERENCE_S", 30.0),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "spiceypy": spice.__version__,
    }
    identity = {
        "source": str(result_path),
        "source_sha256": sha256(result_path),
        "validator_sha256": sha256(__file__),
        "parameters": parameters,
        "limits": limits,
        "arrival": arrival,
        "target_coast_end_et": end,
        "independent_force_identity": force_identity,
    }
    identity_path = out / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        propagator.pool.shutdown()
        raise ValueError("finite-burn independent validation identity changed")
    atomic_json(identity_path, identity)
    craft = reference.indices["Roman"]
    coefficient = parent["force_identity"]["coefficient_at_ignition_m2_kg"]
    direction = np.array(command["direction_eclipj2000"])
    flow = command["thrust_n"] / (command["specific_impulse_s"] * vehicle["standard_gravity_m_s2"])
    origin = np.r_[initial, mass]
    if (
        propagator.earth_harmonics.degree != parent["force_identity"]["earth_gravity_degree"]
        or propagator.earth_harmonics.fast_degree != parent["force_identity"]["gravity_fast_degree"]
    ):
        propagator.pool.shutdown()
        raise ValueError("independent gravity expansion differs from the finite-burn branch")

    def restore(et, local):
        absolute = origin + np.asarray(local)
        absolute[:3] += initial[3:] * (et - start)
        return absolute

    def rhs(et, local, firing):
        absolute = restore(et, local)
        physical, active = reference.states(et)
        physical[craft] = absolute[:6]
        active[craft] = True
        current = coefficient * mass / absolute[6]
        reference.config["srp"]["Roman"]["cr_area_over_mass_m2_kg"] = current
        if propagator.mission.srp_coefficient("Roman", et, current) != current:
            raise ValueError("independent mission force service overrides the declared mass-dependent Roman SRP model")
        acceleration = propagator.acceleration(physical[:, :3], active, et)[craft]
        if firing:
            acceleration += command["thrust_n"] / absolute[6] * direction
        return np.r_[local[3:6], acceleration, -flow if firing else 0.0]

    def section_axis(et):
        earth = np.asarray(spice.spkezr("399", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
        sun = np.asarray(spice.spkezr("10", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
        relative = earth - sun
        x = relative[:3] / np.linalg.norm(relative[:3])
        z = np.cross(relative[:3], relative[3:])
        z /= np.linalg.norm(z)
        return np.cross(z, x), earth

    def plane(et, local):
        axis, earth = section_axis(et)
        return float(axis @ (restore(et, local)[:3] - earth[:3]))

    cursor = start
    local = np.zeros(7)
    errors = []
    independent_event = None
    evaluations = 0
    plane.terminal = False
    plane.direction = 0.0
    try:
        for phase, stop in (("burn", burn_end), ("coast", end)):
            firing = phase == "burn"
            if not firing:
                axis, earth = section_axis(cursor)
                relative = restore(cursor, local)[:6] - earth
                interval = force_identity["frame_difference_s"]
                derivative = (
                    -section_axis(cursor + 2 * interval)[0]
                    + 8 * section_axis(cursor + interval)[0]
                    - 8 * section_axis(cursor - interval)[0]
                    + section_axis(cursor - 2 * interval)[0]
                ) / (12 * interval)
                plane.direction = independent_crossing_direction(
                    float(axis @ relative[:3]), float(axis @ relative[3:] + derivative @ relative[:3]), limits["plane_m"]
                )
            while cursor < stop:
                finish = min(cursor + parameters["checkpoint_s"], stop)
                selected = (epochs > cursor) & (epochs <= finish)
                sample_epochs = epochs[selected]
                file = out / f"{phase}_{cursor.hex()}_{finish.hex()}.npz"
                receipt = file.with_suffix(".json")
                chunk_identity = {"identity": identity, "start_et": cursor, "end_et": finish, "initial_local": local.tolist(), "phase": phase}
                if receipt.exists():
                    saved = json.loads(receipt.read_text())
                    if saved["identity"] != chunk_identity or sha256(file) != saved["sha256"]:
                        raise ValueError("finite-burn independent checkpoint changed")
                    data = dict(np.load(file, allow_pickle=False))
                    local = data["final_local"]
                    current = data["errors"]
                    evaluations += int(data["evaluations"])
                    if not np.array_equal(data["et"], sample_epochs):
                        raise ValueError("finite-burn independent checkpoint epochs changed")
                    if len(data["event_et"]) and independent_event is None:
                        independent_event = (float(data["event_et"][0]), data["event_local"][0])
                    print(f"Roman finite-burn independent checkpoint hit path={receipt}", flush=True)
                else:
                    solution = solve_ivp(
                        lambda et, y: rhs(et, y, firing),
                        (cursor, finish),
                        local,
                        method="RK45",
                        rtol=parameters["rtol"],
                        atol=np.array(parameters["atol"]),
                        max_step=min(parameters["max_step"], parameters["burn_max_step"]) if firing else parameters["max_step"],
                        dense_output=True,
                        events=None if firing else plane,
                    )
                    if not solution.success:
                        raise RuntimeError(solution.message)
                    values = np.array([restore(float(et), state) for et, state in zip(sample_epochs, solution.sol(sample_epochs).T, strict=False)]).reshape(
                        (-1, 7)
                    )
                    current = values - expected[selected]
                    local = solution.y[:, -1]
                    evaluations += solution.nfev
                    event_epochs = solution.t_events[0] if not firing else np.empty(0)
                    event_locals = solution.y_events[0] if not firing else np.empty((0, 7))
                    if len(event_epochs) and independent_event is None:
                        independent_event = (float(event_epochs[0]), event_locals[0])
                    temporary = file.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(
                            stream,
                            et=sample_epochs,
                            errors=current,
                            final_local=local,
                            evaluations=solution.nfev,
                            event_et=event_epochs,
                            event_local=event_locals,
                        )
                    temporary.replace(file)
                    atomic_json(receipt, {"identity": chunk_identity, "sha256": sha256(file), "utc": utc()})
                errors.append(np.c_[sample_epochs, current])
                cursor = finish
                atomic_json(
                    out / "heartbeat.json",
                    {
                        "phase": phase,
                        "completed_et": cursor,
                        "target_et": end,
                        "evaluations": evaluations,
                        "elapsed_s": time.perf_counter() - began,
                        "utc": utc(),
                    },
                )
                print(f"Roman finite-burn independent progress phase={phase} completed_et={cursor} target_et={end} evaluations={evaluations}", flush=True)
        same_time_plane = plane(end, local)
        retained_local = expected[-1] - origin
        retained_local[:3] -= initial[3:] * (end - start)
        retained_plane = plane(end, retained_local)
        guard_evaluations = 0
        if independent_event is None:
            plane.terminal = True
            guard = solve_ivp(
                lambda et, y: rhs(et, y, False),
                (end, end + parameters["max_step"]),
                local,
                method="RK45",
                rtol=parameters["rtol"],
                atol=np.array(parameters["atol"]),
                max_step=parameters["max_step"],
                events=plane,
            )
            guard_evaluations = guard.nfev
            if not guard.success:
                raise RuntimeError(guard.message)
            if len(guard.t_events[0]):
                independent_event = (float(guard.t_events[0][0]), guard.y_events[0][0])
        event = None
        if independent_event is not None:
            event_et, event_local = independent_event
            event_state = restore(event_et, event_local)
            delta = event_state - expected[-1]
            event = {
                "et": event_et,
                "time_difference_s": event_et - end,
                "position_difference_at_own_events_m": float(np.linalg.norm(delta[:3])),
                "velocity_difference_at_own_events_m_s": float(np.linalg.norm(delta[3:6])),
                "mass_difference_kg": float(abs(delta[6])),
                "plane_residual_m": plane(event_et, event_local),
                "retained_event_plane_residual_m": retained_plane,
                "plane_residual_at_original_event_time_m": same_time_plane,
                "guard_evaluations": guard_evaluations,
                "qualification": "each independent root is compared at its own time; same-time plane residual remains a separate diagnostic",
            }
    finally:
        propagator.pool.shutdown()
    errors = np.vstack(errors)
    metrics = {
        "position_m": float(np.linalg.norm(errors[:, 1:4], axis=1).max()),
        "velocity_m_s": float(np.linalg.norm(errors[:, 4:7], axis=1).max()),
        "mass_kg": float(np.abs(errors[:, 7]).max()),
    }
    checks = {key: metrics[key] <= limits[key] for key in metrics}
    checks["complete_arc"] = len(errors) == len(epochs) - 1
    checks["independent_event"] = bool(
        event
        and abs(event["plane_residual_m"]) <= limits["plane_m"]
        and abs(event["retained_event_plane_residual_m"]) <= limits["plane_m"]
        and event["position_difference_at_own_events_m"] <= limits["position_m"]
        and event["velocity_difference_at_own_events_m_s"] <= limits["velocity_m_s"]
    )
    csv = out / "state_errors.csv"
    temporary = csv.with_suffix(".tmp")
    np.savetxt(temporary, errors, delimiter=",", header="et_tdb_s,dx_m,dy_m,dz_m,dvx_m_s,dvy_m_s,dvz_m_s,dm_kg", comments="")
    temporary.replace(csv)
    result = {
        "schema": "observatory-finite-burn-independent-validation-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "limits": limits,
        "metrics": metrics,
        "independent_event": event,
        "comparison_samples": len(errors),
        "evaluations": evaluations,
        "source": str(result_path),
        "source_sha256": sha256(result_path),
        "csv": str(csv),
        "csv_sha256": sha256(csv),
        "elapsed_s": time.perf_counter() - began,
        "utc": utc(),
        "target_acceptance_status": target_status,
        "expected_mission_path_accepted": False,
        "qualification": "independent full burn/coast numerical propagation through the separate physical force service; no sustained L2, stationkeeping, attitude, covariance or complete mission acceptance",
    }
    atomic_json(out / "result.json", result)
    print(f"Roman finite-burn independent validation status={result['status']} evidence={out / 'result.json'}", flush=True)
    return result


def plot_finite_burn_validation(root, validation_path, out):
    """Plot retained finite-burn evidence without repropagating or changing acceptance."""
    from observatory.common import utc

    root = Path(root).resolve()
    validation_path = Path(validation_path).resolve()
    out = Path(out).resolve()
    validation = json.loads(validation_path.read_text())
    if not out.is_relative_to(root / "outputs"):
        raise ValueError("finite-burn plots must remain in the private attempt")
    if validation.get("schema") != "observatory-finite-burn-independent-validation-v1":
        raise ValueError("finite-burn plot requires an independent validation receipt")
    for path, digest in ((validation["source"], validation["source_sha256"]), (validation["csv"], validation["csv_sha256"])):
        if sha256(path) != digest:
            raise ValueError(f"finite-burn plotted input changed: {path}")
    target = json.loads(Path(validation["source"]).read_text())
    candidate = target.get("final_candidate", target)
    for name in ("burn", "coast"):
        if sha256(candidate[name]["path"]) != candidate[name]["sha256"]:
            raise ValueError(f"finite-burn plotted {name} changed")
    out.mkdir(parents=True, exist_ok=True)
    plot = out / "finite_burn_diagnostics.png"
    if plot.exists():
        raise FileExistsError("finite-burn diagnostic already exists; choose a fresh output directory")
    print(f"Roman finite-burn plot start validation={validation_path} output={out}", flush=True)
    reference = Reference(root, candidate["identity"]["force_identity"]["reference_configuration"])
    for path in reference.kernel_paths:
        if sha256(path) != candidate["identity"]["force_identity"]["files"].get(str(path)):
            raise ValueError(f"finite-burn plotted frame kernel changed: {path}")
    burn = dict(np.load(candidate["burn"]["path"], allow_pickle=False))
    coast = dict(np.load(candidate["coast"]["path"], allow_pickle=False))
    epochs = np.r_[burn["et"], coast["et"][1:]]
    states = np.vstack((burn["state"][:, :6], coast["state"][1:]))
    positions = []
    for et, state in zip(epochs, states, strict=False):
        earth = np.asarray(spice.spkezr("399", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
        sun = np.asarray(spice.spkezr("10", float(et), "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
        solar = earth - sun
        x = solar[:3] / np.linalg.norm(solar[:3])
        z = np.cross(solar[:3], solar[3:])
        z /= np.linalg.norm(z)
        positions.append(np.array([x, np.cross(z, x), z]) @ (state[:3] - earth[:3]))
    positions = np.array(positions)
    fuel_used = burn["state"][0, 6] - burn["state"][:, 6]
    errors = np.atleast_2d(np.loadtxt(validation["csv"], delimiter=",", skiprows=1))
    limits = validation["limits"]
    burn_count = len(burn["et"])
    start = float(epochs[0])
    days = (epochs - start) / 86400.0
    csv = out / "trajectory_and_fuel.csv"
    temporary = csv.with_suffix(".tmp")
    values = np.c_[
        epochs, positions, np.r_[fuel_used, np.full(len(coast["et"]) - 1, fuel_used[-1])], np.r_[np.ones(burn_count), np.zeros(len(coast["et"]) - 1)]
    ]
    np.savetxt(
        temporary, values, delimiter=",", header="et_tdb_s,earth_rotating_x_m,earth_rotating_y_m,earth_rotating_z_m,propellant_consumed_kg,firing", comments=""
    )
    temporary.replace(csv)
    plt.rcParams.update(
        {
            "figure.facecolor": "#121212",
            "axes.facecolor": "#121212",
            "axes.edgecolor": "#76b900",
            "text.color": "#e8e8e8",
            "axes.labelcolor": "#e8e8e8",
            "xtick.color": "#e8e8e8",
            "ytick.color": "#e8e8e8",
            "grid.color": "#3a3a3a",
            "legend.facecolor": "#1a1a1a",
            "legend.labelcolor": "#e8e8e8",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(knob("OBS_ROMAN_FIGURE_WIDTH_IN", 14.0), knob("OBS_ROMAN_FIGURE_HEIGHT_IN", 10.0)))
    for ax, second in zip(axes[0], (1, 2), strict=False):
        ax.plot(positions[burn_count - 1 :, 0] / 1e6, positions[burn_count - 1 :, second] / 1e6, color="#ff5252", label="Unpowered coast")
        ax.plot(positions[:burn_count, 0] / 1e6, positions[:burn_count, second] / 1e6, color="#76b900", label="Finite burn")
        ax.scatter(positions[0, 0] / 1e6, positions[0, second] / 1e6, color="#76b900", marker="o", label="Validated arrival")
        ax.scatter(positions[-1, 0] / 1e6, positions[-1, second] / 1e6, color="#e8e8e8", marker="x", label="Next plane crossing")
        ax.set_xlabel("Earth-origin rotating X (10³ km)")
        ax.set_ylabel(f"Earth-origin rotating {'XYZ'[second]} (10³ km)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid()
    axes[0, 0].set_title(f"Coast span: {days[-1]:.3f} days")
    axes[0, 1].set_title(f"Next-crossing rates: {candidate['residual_m_s'][0]:.5f}, {candidate['residual_m_s'][1]:.5f} m/s")
    axes[0, 0].legend()
    ax = axes[1, 0]
    ax.plot(burn["et"] - start, fuel_used, color="#76b900")
    ax.set_xlabel("Seconds after ignition")
    ax.set_ylabel("Propellant consumed (kg)")
    ax.set_title(f"Finite thrust: {candidate['identity']['command']['thrust_n']:g} N; dated engineering proxy")
    ax.grid()
    ax = axes[1, 1]
    for name, values, color in (
        ("position", np.linalg.norm(errors[:, 1:4], axis=1) / limits["position_m"], "#76b900"),
        ("velocity", np.linalg.norm(errors[:, 4:7], axis=1) / limits["velocity_m_s"], "#408cff"),
        ("mass", np.abs(errors[:, 7]) / limits["mass_kg"], "#ff7dbb"),
    ):
        ax.semilogy((errors[:, 0] - start) / 86400.0, np.ma.masked_less_equal(values, 0), color=color, label=name)
    ax.axhline(1, color="#e8e8e8", linestyle="--", label="Acceptance limit")
    ax.set_xlabel("Days after ignition")
    ax.set_ylabel("Same-time difference / its acceptance limit")
    ax.set_title("Independent propagation through the separate force service")
    ax.grid()
    ax.legend()
    event = validation["independent_event"]
    figure.suptitle(
        f"Roman finite-burn engineering candidate\nNumerical validation: {validation['status']}; target: {validation['target_acceptance_status']}; sustained L2 unvalidated"
    )
    if event:
        figure.text(
            0.5,
            0.015,
            f"Independent own-root plane: {event['plane_residual_m']:.6g} m; original-event-time offset: {event['plane_residual_at_original_event_time_m']:.6g} m (separate diagnostic).",
            ha="center",
        )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    temporary = plot.with_suffix(".tmp")
    figure.savefig(temporary, format="png", dpi=knob("OBS_ROMAN_FIGURE_DPI", 160))
    temporary.replace(plot)
    plt.close(figure)
    result = {
        "schema": "observatory-finite-burn-plot-v1",
        "validation": str(validation_path),
        "validation_sha256": sha256(validation_path),
        "source": validation["source"],
        "source_sha256": validation["source_sha256"],
        "numerical_errors_csv": validation["csv"],
        "numerical_errors_sha256": validation["csv_sha256"],
        "trajectory_csv": str(csv),
        "trajectory_csv_sha256": sha256(csv),
        "plot": str(plot),
        "plot_sha256": sha256(plot),
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "frame": "Earth-origin Sun-Earth rotating frame; X Sun to Earth; Z along instantaneous orbital angular momentum",
        "position_divisor_m": 1e6,
        "time_divisor_s": 86400.0,
        "limits": limits,
        "independent_event": validation["independent_event"],
        "candidate_residual_m_s": candidate["residual_m_s"],
        "candidate_post_burn_vz_m_s": candidate["post_burn_libration_state"][5],
        "numerical_acceptance": validation["status"],
        "target_acceptance_status": validation["target_acceptance_status"],
        "expected_mission_path_accepted": False,
        "qualification": validation["qualification"],
        "clock_start": reference.clock(start),
        "clock_end": reference.clock(float(epochs[-1])),
        "utc": utc(),
    }
    atomic_json(plot.with_suffix(".sidecar.json"), result)
    print(f"Roman finite-burn plot complete path={plot} sha256={result['plot_sha256']}", flush=True)
    return result


def validate_stationkeeping(root, result_path, out):
    """Replay the closed-loop engineering policy with separate forces and continuous RK45 state."""
    import copy
    import os
    import platform
    from types import SimpleNamespace

    import scipy
    from scipy.interpolate import CubicHermiteSpline

    from observatory.common import utc
    from observatory.design_paths import (
        FiniteStationkeeping,
        prediction_output_lease,
        stationkeeping_action_checks,
        validate_stationkeeping_contract,
        validated_insertion,
    )
    from observatory.dynamics import Propagator

    root = Path(root).resolve()
    result_path = Path(result_path).resolve()
    out = Path(out).resolve()
    nominal = json.loads(result_path.read_text())
    parent = nominal["identity"]
    if nominal.get("status") != "nominal_horizon_completed" or nominal.get("full_horizon_completed") is not True or nominal["completed_et"] != parent["end_et"]:
        raise ValueError("stationkeeping validation requires the complete declared nominal horizon")
    for artifact in nominal["artifacts"]:
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError("stationkeeping nominal artifact changed")
    et, state, seed = validated_insertion(parent["seed"]["feasibility"], parent["seed"]["independent"])
    if seed != parent["seed"] or et != parent["start_et"]:
        raise ValueError("stationkeeping insertion seed identity changed")
    contract = validate_stationkeeping_contract(nominal, et, state)
    for path, digest in parent["force_identity"]["files"].items():
        if sha256(path) != digest:
            raise ValueError(f"stationkeeping retained force source changed: {path}")
        if Path(path).name in ("dynamics.py", "harmonics.py", "ephemeris.py") and sha256(study / "src/observatory" / Path(path).name) != digest:
            raise ValueError("stationkeeping independent force source differs from nominal")
    controls = {
        "rtol": knob("OBS_ROMAN_INDEPENDENT_RTOL", 1e-13),
        "max_step_s": knob("OBS_ROMAN_INDEPENDENT_STEP_S", 150.0),
        "position_atol_m": knob("OBS_ROMAN_INDEPENDENT_POSITION_ATOL_M", 0.00001),
        "velocity_atol_m_s": knob("OBS_ROMAN_INDEPENDENT_VELOCITY_ATOL_M_S", 1e-11),
        "checkpoint_s": knob("OBS_ROMAN_CHECKPOINT_S", 86400.0),
    }
    burn_refinement = knob("OBS_ROMAN_STATIONKEEPING_BURN_REFINEMENT", 0.1)
    limits = {
        "position_m": knob("OBS_ROMAN_INDEPENDENT_ARC_POSITION_M", 1.0),
        "velocity_m_s": knob("OBS_ROMAN_INDEPENDENT_ARC_VELOCITY_M_S", 1e-5),
        "mass_kg": knob("OBS_ROMAN_BURN_MASS_TOL_KG", 1e-6),
    }
    if (
        not np.isfinite(list(controls.values()) + [burn_refinement] + list(limits.values())).all()
        or min(list(controls.values()) + [burn_refinement] + list(limits.values())) <= 0
    ):
        raise ValueError("invalid independent stationkeeping numerics")
    reference = Reference(root, copy.deepcopy(parent["force_identity"]["reference_configuration"]))
    propagator = Propagator(reference, root, None, load_maneuvers=False)
    craft = reference.indices["Roman"]
    force = {
        "mission": propagator.mission.signature(),
        "files": {
            str(study / "src/observatory" / name): sha256(study / "src/observatory" / name)
            for name in ("dynamics.py", "harmonics.py", "ephemeris.py", "mission.py")
        },
        "earth_gravity_degree": propagator.earth_harmonics.degree,
        "gravity_fast_degree": propagator.earth_harmonics.fast_degree,
        "pole_cosine": knob("OBS_GRAVITY_POLE_COSINE", 1e-6),
        "pole_difference_fraction": knob("OBS_GRAVITY_POLE_DIFFERENCE_FRACTION", 1e-6),
    }
    if any(
        force[name] != parent["force_identity"][name] for name in ("earth_gravity_degree", "gravity_fast_degree", "pole_cosine", "pole_difference_fraction")
    ):
        propagator.pool.shutdown()
        raise ValueError("independent stationkeeping force parameters differ from nominal")
    identity = {
        "source": str(result_path),
        "source_sha256": sha256(result_path),
        "validator_sha256": sha256(__file__),
        "controller_sha256": contract["controller_sha256"],
        "policy": contract["policy"],
        "independent_force": force,
        "controls": controls,
        "burn_refinement": burn_refinement,
        "limits": limits,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "spiceypy": spice.__version__,
        "parent_identity": copy.deepcopy(parent),
        "numerical_environment": {
            key: value
            for key, value in os.environ.items()
            if key.startswith(("OBS_ROMAN_", "OBS_BURN_DIRECTION_", "OBS_INTEGRATOR_", "OBS_POSITION_ATOL_", "OBS_VELOCITY_ATOL_", "OBS_GRAVITY_"))
        },
    }

    def acceleration(epoch, positions, coefficients):
        values = []
        for position, coefficient in zip(positions, coefficients, strict=False):
            physical, active = reference.states(epoch)
            physical[craft, :3] = position
            active[craft] = True
            reference.config["srp"]["Roman"]["cr_area_over_mass_m2_kg"] = float(coefficient)
            if propagator.mission.srp_coefficient("Roman", epoch, coefficient) != coefficient:
                raise ValueError("independent mission force service overrides the declared Roman SRP coefficient")
            values.append(propagator.acceleration(physical[:, :3], active, epoch)[craft])
        return np.array(values)

    model = SimpleNamespace(
        reference=reference,
        coefficient=parent["force_identity"]["optical_area_numerator"] / state[6],
        acceleration=acceleration,
        integration_method="RK45",
        integrator_controls=controls,
        burn_refinement=burn_refinement,
    )
    try:
        with prediction_output_lease(root, out):
            identity_path = out / "identity.json"
            if identity_path.is_file() and json.loads(identity_path.read_text()) != identity:
                raise ValueError("independent stationkeeping identity changed")
            atomic_json(identity_path, identity)
            controller = FiniteStationkeeping(
                model,
                parent["configuration"],
                et,
                state,
                parent["vehicle"],
                seed["record"]["identity"]["command"],
                out / "closed_loop",
                force,
                parent["end_et"],
            )
            independent = controller.run(identity)

            def retained_trace(result):
                rows = []
                for entry in result["arcs"]:
                    with np.load(entry["arc"]["path"], allow_pickle=False) as saved:
                        rows.append(np.c_[saved["et"], saved["state"], np.full(len(saved["et"]), entry["mass_kg"])])
                for entry in result["actions"]:
                    if "correction" in entry:
                        with np.load(entry["correction"]["burn"]["path"], allow_pickle=False) as saved:
                            rows.append(np.c_[saved["et"], saved["state"]])
                data = np.vstack(rows)
                data = data[np.argsort(data[:, 0], kind="stable")]
                same = np.diff(data[:, 0]) == 0
                if np.any(np.linalg.norm(np.diff(data[:, 1:], axis=0)[same], axis=1) > knob("OBS_ROMAN_TRACE_SEAM_TOL", 1e-9)):
                    raise ValueError("stationkeeping retained trace has a discontinuous phase seam")
                return data[np.r_[True, np.diff(data[:, 0]) > 0]]

            first = retained_trace(nominal)
            second = retained_trace(independent)
            if first[0, 0] != second[0, 0] or first[-1, 0] != second[-1, 0]:
                raise ValueError("independent stationkeeping did not cover the same complete horizon")
            interpolation = CubicHermiteSpline(second[:, 0], second[:, 1:4], second[:, 4:7], extrapolate=False)
            actual = np.c_[interpolation(first[:, 0]), interpolation(first[:, 0], 1), np.interp(first[:, 0], second[:, 0], second[:, 7])]
            errors = actual - first[:, 1:]
            metrics = {
                "position_m": float(np.linalg.norm(errors[:, :3], axis=1).max()),
                "velocity_m_s": float(np.linalg.norm(errors[:, 3:6], axis=1).max()),
                "mass_kg": float(np.abs(errors[:, 6]).max()),
            }
            checks = {name: metrics[name] <= limit for name, limit in limits.items()}
            checks.update(complete_horizon=independent["full_horizon_completed"], **stationkeeping_action_checks(nominal, independent))
            csv = out / "state_errors.csv"
            temporary = csv.with_suffix(".tmp")
            np.savetxt(temporary, np.c_[first[:, 0], errors], delimiter=",", header="et_tdb_s,dx_m,dy_m,dz_m,dvx_m_s,dvy_m_s,dvz_m_s,dm_kg", comments="")
            temporary.replace(csv)
            result = {
                "schema": "observatory-finite-stationkeeping-independent-v1",
                "status": "passed" if all(checks.values()) else "failed",
                "checks": checks,
                "metrics": metrics,
                "limits": limits,
                "source": str(result_path),
                "source_sha256": sha256(result_path),
                "independent_result": str(out / "closed_loop/result.json"),
                "independent_result_sha256": sha256(out / "closed_loop/result.json"),
                "comparison_samples": len(first),
                "csv": str(csv),
                "csv_sha256": sha256(csv),
                "nominal_resource_history": nominal["vehicle"]["resource_history"],
                "independent_resource_history": independent["vehicle"]["resource_history"],
                "expected_mission_path_accepted": False,
                "qualification": "full-horizon closed-loop numerical agreement with separate force service and RK45; shared engineering controller and frame definitions, no truth resets; operational attitude, navigation uncertainty and continuous visibility remain separate gates",
                "utc": utc(),
            }
            atomic_json(out / "result.json", result)
            return result
    finally:
        propagator.pool.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prediction-manifest", type=Path)
    mode.add_argument("--controlled-result", type=Path)
    mode.add_argument("--stationkeeping-result", type=Path, help="Replay the full stationkeeping horizon with separate forces and RK45")
    mode.add_argument("--finite-burn-result", type=Path)
    mode.add_argument("--finite-burn-plot", type=Path, help="Plot an existing independent finite-burn validation without repropagation")
    parser.add_argument(
        "--full-arc", action="store_true", help="Independently integrate every complete controlled-design arc instead of the short component interval"
    )
    parser.add_argument("--output-directory", type=Path, help="Private controlled-validation directory; resume its verified independent checkpoints")
    args = parser.parse_args()
    if (
        (args.full_arc or args.output_directory is not None)
        and args.controlled_result is None
        and args.finite_burn_result is None
        and args.finite_burn_plot is None
        and args.stationkeeping_result is None
    ):
        parser.error("--full-arc and --output-directory require a controlled or finite-burn result")
    if args.stationkeeping_result:
        if args.output_directory is None:
            parser.error("--stationkeeping-result requires --output-directory")
        result = validate_stationkeeping(args.attempt, args.stationkeeping_result, args.output_directory)
        raise SystemExit(0 if result["status"] == "passed" else 1)
    if args.finite_burn_plot:
        if args.output_directory is None:
            parser.error("--finite-burn-plot requires --output-directory")
        if args.full_arc:
            parser.error("--finite-burn-plot reads retained evidence and cannot propagate --full-arc")
        plot_finite_burn_validation(args.attempt, args.finite_burn_plot, args.output_directory)
        return
    if args.finite_burn_result:
        if args.output_directory is None:
            parser.error("--finite-burn-result requires --output-directory")
        result = validate_finite_burn(args.attempt, args.finite_burn_result, args.output_directory)
        raise SystemExit(0 if result["status"] == "passed" else 1)
    if args.controlled_result:
        result = validate_controlled(args.attempt, args.controlled_result, args.full_arc, args.output_directory)
        raise SystemExit(0 if result["status"] == "passed" else 1)
    if args.prediction_manifest:
        result = validate_prediction(args.attempt, args.prediction_manifest)
        raise SystemExit(0 if result["status"] == "passed" else 1)
    root = args.attempt
    reference = Reference(root, json.loads((root / "outputs/config.json").read_text()))
    designs = DesignPaths(root)
    out = root / "outputs/validation/design_trajectories" / uuid.uuid4().hex
    out.mkdir(parents=True)
    results = []
    import erfa

    angle = erfa.obl80(2451545.0, 0.0)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    for record in designs.records:
        manifest = record["manifest"]
        data = record["data"]
        source = manifest["source"]
        raw = np.loadtxt(source["path"])
        et = data["et"]
        state = data["state_ssb_eclipj2000"]
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError("original mission-design source changed")
        if len(raw) != len(et) or not np.array_equal((raw[:, 0] - 2451545.0) * 86400.0, et):
            raise ValueError("mission-design source epochs were shifted, resampled or dropped")
        earth = np.asarray([spice.spkezr("399", float(t), "J2000", "NONE", "0")[0] for t in tqdm(et, desc="Independent design origins")]) * 1000.0
        expected_position = (raw[:, 1:4] * 1000.0 + earth[:, :3]) @ rotation.T
        expected_velocity = (raw[:, 4:] * 1000.0 + earth[:, 3:]) @ rotation.T
        position_error = np.linalg.norm(expected_position - state[:, :3], axis=1)
        velocity_error = np.linalg.norm(expected_velocity - state[:, 3:], axis=1)
        earth_error = np.linalg.norm(data["earth"] - raw[:, 1:4] * 1000.0 @ rotation.T, axis=1)
        norm_error = np.abs(np.linalg.norm(data["sun_earth_rotating"], axis=1) - np.linalg.norm(raw[:, 1:4] * 1000.0, axis=1))
        tolerance = knob("OBS_DESIGN_FRAME_POSITION_TOL_M", 0.001)
        velocity_tolerance = knob("OBS_DESIGN_FRAME_VELOCITY_TOL_M_S", 1e-8)
        passed = bool(
            position_error.max() <= tolerance
            and velocity_error.max() <= velocity_tolerance
            and earth_error.max() <= tolerance
            and norm_error.max() <= tolerance
        )
        row = {
            "body": record["body"],
            "source_rows": len(raw),
            "retained_rows": len(et),
            "coverage": manifest["audit"],
            "position_max_error_m": float(position_error.max()),
            "velocity_max_error_m_s": float(velocity_error.max()),
            "geocentric_max_error_m": float(earth_error.max()),
            "rotating_distance_max_error_m": float(norm_error.max()),
            "position_tolerance_m": tolerance,
            "velocity_tolerance_m_s": velocity_tolerance,
            "passed": passed,
        }
        results.append(row)
        evidence = out / (record["body"] + "_frame_errors.csv")
        np.savetxt(
            evidence,
            np.column_stack((et, position_error, velocity_error, earth_error, norm_error)),
            delimiter=",",
            header="et_tdb_s,ssb_position_error_m,ssb_velocity_error_m_s,earth_position_error_m,rotating_distance_error_m",
            comments="",
        )
        plt.rcParams.update(
            {
                "figure.facecolor": "#121212",
                "axes.facecolor": "#121212",
                "axes.edgecolor": "#76b900",
                "text.color": "#e8e8e8",
                "axes.labelcolor": "#e8e8e8",
                "xtick.color": "#e8e8e8",
                "ytick.color": "#e8e8e8",
                "grid.color": "#3a3a3a",
            }
        )
        figure, axes = plt.subplots(1, 3, figsize=(knob("OBS_DESIGN_FIGURE_WIDTH_IN", 15.0), knob("OBS_DESIGN_FIGURE_HEIGHT_IN", 5.0)))
        position = data["sun_earth_rotating"] / 1e6
        for ax, (first, second) in zip(axes, [(0, 1), (0, 2), (1, 2)], strict=False):
            ax.plot(position[:, first], position[:, second], color="#ff5252", linewidth=knob("OBS_DESIGN_FIGURE_LINE_WIDTH", 1.0))
            ax.scatter([0], [0], color="#408cff", label="Earth origin")
            ax.set_xlabel("XYZ"[first] + " (10³ km)")
            ax.set_ylabel("XYZ"[second] + " (10³ km)")
            ax.set_aspect("equal", adjustable="box")
            ax.grid()
            ax.legend(facecolor="#1a1a1a", labelcolor="#e8e8e8")
        figure.suptitle(
            f"{record['body']} NASA design reference: {manifest['audit']['first']['utc'][:10]} to {manifest['audit']['last']['utc'][:10]}\nSun–Earth rotating coordinates; source epochs unchanged; no operational prediction claim"
        )
        figure.tight_layout()
        plot = out / (record["body"] + "_design.png")
        figure.savefig(plot, dpi=knob("OBS_DESIGN_FIGURE_DPI", 160))
        plt.close(figure)
        atomic_json(
            plot.with_suffix(".sidecar.json"),
            {
                "source": source,
                "processed_path": manifest["path"],
                "processed_sha256": manifest["sha256"],
                "plot_sha256": sha256(plot),
                "frame": "Sun-Earth rotating, Earth origin, X away from Sun, Z along instantaneous orbital angular momentum",
                "position_display_divisor_m": 1e6,
                "source_rows": len(raw),
                "validation": row,
                "error_csv": str(evidence),
                "error_csv_sha256": sha256(evidence),
                "uncertainty": manifest["uncertainty"],
                "qualification": manifest["qualification"],
            },
        )
    result = {
        "status": "passed" if results and all(r["passed"] for r in results) else "failed",
        "cases": results,
        "scope": "complete source retention, ERFA J2000 obliquity, independently queried equatorial Earth states, and rotating-distance invariance; mission dynamics, continuous transfer connection and uncertainty remain unvalidated",
    }
    atomic_json(out / "result.json", result)
    print(f"Mission-design frame validation status={result['status']} evidence={out / 'result.json'}", flush=True)
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
