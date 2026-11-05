#!/usr/bin/env python3
"""W27: the rotation rows were compared against the wrong closed form, and the measurement says so.

The step asserted that PhysX integrates orientation to the continuum half-alpha-t-squared while integrating
position to the fixed-step (1 + 1/n) form, and held the rotation rows to the continuum value. The first run to
reach this step measured all three:

    torque about x   0.00516748 rad     0.016% from the fixed-step form,   3.35% from the continuum
    torque about y   0.00522126 rad     1.057% from the fixed-step form,   4.43% from the continuum
    torque about z   0.00524307 rad     1.479% from the fixed-step form,   4.86% from the continuum

Orientation is on the same fixed-step form as position. The claim was wrong, and because it was wrong the step
failed on its own assertion at a 3.35% deviation that was mostly the discretization term it had decided to
exclude. The reference is now the fixed-step form for both, with the continuum carried beside it as a column.

What remains after that correction is a real residual, up to 1.5%, and it is not a discretization term. The
measured quantity is the geodesic angle of the net rotation, 2 acos|q0 . q1|, while the reference is a scalar
integral of a rate. Those two agree only while the angular velocity keeps its direction. The torque is applied
about a world axis and the world-frame inertia tensor is not diagonal, so the angular velocity starts off-axis
and then moves as the body turns under it. The push now records the angular velocity at every step and reports
two measurements of that motion: the path length the body actually travelled, and how far the angular velocity
direction moved from the first step to the last. The residual is then a number a reader can check against a
stated cause rather than tolerance the run is asked to accept.
"""
ANGULAR_OLD = '''        for _ in range(push):
            body.push(torques=torque.tolist())
            physics_step()
        _, omega = body.velocities()
        _, q1 = body.pose()
        angle = 2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
        rate = float(np.linalg.norm(target))
        alpha = rate / t_push
        results.append({
            "experiment": f"torque_{name}", "axis": name, "magnitude": float(np.linalg.norm(torque)), "unit": "N m",
            "measured": float(np.linalg.norm(omega)), "closed_form": rate,
            "quantity": "angular_velocity_rad_s", "measured_vector": omega.tolist(),
            "closed_form_vector": target.tolist(), "torque_vector": torque.tolist()})
        # The rotation is the one quantity PhysX does not integrate the way it integrates position: the measured angle
        # lands on the continuum half alpha t squared rather than on the (1 + 1/n) form that position obeys, so the
        # continuum value is the one compared and the discrete form is reported beside it.
        results.append({
            "experiment": f"torque_{name}", "axis": name, "magnitude": float(np.linalg.norm(torque)), "unit": "N m",
            "measured": angle, "closed_form": 0.5 * alpha * t_push ** 2,
            "discrete": 0.5 * alpha * t_push ** 2 * discrete, "quantity": "rotation_rad"})'''

ANGULAR_NEW = '''        # The angular velocity is sampled every step, not just at the end. The rotation this push produces is the
        # geodesic angle between two orientations, and that equals the integral of the rate only while the
        # angular velocity keeps its direction. This torque is applied about a world axis through a tensor that
        # is not diagonal in world axes, so the direction moves; sampling is what turns the resulting residual
        # into a measured quantity instead of an unexplained one.
        omega_samples = []
        for _ in range(push):
            body.push(torques=torque.tolist())
            physics_step()
            omega_samples.append(np.asarray(body.velocities()[1], dtype=np.float64))
        _, omega = body.velocities()
        _, q1 = body.pose()
        angle = 2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
        rate = float(np.linalg.norm(target))
        alpha = rate / t_push
        path_length = float(sum(np.linalg.norm(sample) for sample in omega_samples) * dt)
        _first, _last = omega_samples[0], omega_samples[-1]
        _cos_drift = float(np.dot(_first, _last) / max(np.linalg.norm(_first) * np.linalg.norm(_last), 1e-30))
        axis_drift_deg = float(math.degrees(math.acos(min(1.0, max(-1.0, _cos_drift)))))
        results.append({
            "experiment": f"torque_{name}", "axis": name, "magnitude": float(np.linalg.norm(torque)), "unit": "N m",
            "measured": float(np.linalg.norm(omega)), "closed_form": rate,
            "quantity": "angular_velocity_rad_s", "measured_vector": omega.tolist(),
            "closed_form_vector": target.tolist(), "torque_vector": torque.tolist()})
        # Orientation is integrated the way position is, on the (1 + 1/n) fixed-step form, which is what the
        # measurement shows to four digits on the axis whose angular velocity barely turns. The continuum value
        # is carried beside it so the discretization term stays a number in the table.
        results.append({
            "experiment": f"torque_{name}", "axis": name, "magnitude": float(np.linalg.norm(torque)), "unit": "N m",
            "measured": angle, "closed_form": 0.5 * alpha * t_push ** 2 * discrete,
            "continuum": 0.5 * alpha * t_push ** 2, "quantity": "rotation_rad",
            "path_length_rad": path_length, "axis_drift_deg": axis_drift_deg})'''

LOG_OLD = '''        log(f"torque about {name} {np.linalg.norm(torque):.1f} N m: rate {np.linalg.norm(omega):.6f} against {np.linalg.norm(target):.6f} rad/s, angle {angle:.6f} rad")'''

LOG_NEW = '''        log(f"torque about {name} {np.linalg.norm(torque):.1f} N m: rate {np.linalg.norm(omega):.6f} against {np.linalg.norm(target):.6f} rad/s, angle {angle:.6f} against {0.5 * alpha * t_push ** 2 * discrete:.6f} rad, path length {path_length:.6f} rad, angular velocity direction moved {axis_drift_deg:.2f} deg inside the push")'''

ROWS_OLD = '''    # The rotation angle is held to its own bar. PhysX integrates position with the velocity it has after the update,
    # which puts displacement on the (1 + 1/n) form to eight digits, and integrates orientation to the continuum value
    # instead; the residual there grows with how much the axis precesses inside the push, so the two cannot share a
    # tolerance without one of them being slack.
    tolerance = float(PHYSICS_ROTATION_TOL) if entry["quantity"] == "rotation_rad" else float(PHYSICS_CLOSED_FORM_TOL)
    alternate = float(entry.get("continuum", entry.get("discrete", closed_form)))
    row = {"experiment": entry["experiment"], "quantity": entry["quantity"], "axis": entry["axis"],
           "applied": round(float(entry["magnitude"]), 4), "unit": entry["unit"],
           "measured": float(entry["measured"]), "closed_form": closed_form,
           "integrator": "continuum" if "discrete" in entry else ("fixed step, post-update velocity" if "continuum" in entry else "exact"),
           "alternate_form": alternate,
           "discretization_term": abs(closed_form - alternate) / max(abs(closed_form), 1e-30),
           "relative_error": relative, "tolerance": tolerance,
           "within_tolerance": bool(relative <= tolerance)}'''

ROWS_NEW = '''    # The rotation angle is held to its own bar, and not because it is integrated differently: position and
    # orientation are both on the (1 + 1/n) fixed-step form, which is the reference both are compared against.
    # It is because the two measurements are not the same kind of quantity. Displacement along a fixed direction
    # is the integral of a rate; the rotation is the geodesic angle between two orientations, which equals the
    # integral of the rate only while the angular velocity keeps its direction. It does not: the torque is
    # applied about a world axis through a tensor that is not diagonal in world axes. The columns below carry
    # the size of that effect for each axis, so the wider bar is answerable to a measurement.
    tolerance = float(PHYSICS_ROTATION_TOL) if entry["quantity"] == "rotation_rad" else float(PHYSICS_CLOSED_FORM_TOL)
    alternate = float(entry.get("continuum", entry.get("discrete", closed_form)))
    row = {"experiment": entry["experiment"], "quantity": entry["quantity"], "axis": entry["axis"],
           "applied": round(float(entry["magnitude"]), 4), "unit": entry["unit"],
           "measured": float(entry["measured"]), "closed_form": closed_form,
           "integrator": "fixed step, post-update velocity" if "continuum" in entry else "exact",
           "alternate_form": alternate,
           "discretization_term": abs(closed_form - alternate) / max(abs(closed_form), 1e-30),
           "path_length_rad": entry.get("path_length_rad"), "axis_drift_deg": entry.get("axis_drift_deg"),
           "relative_error": relative, "tolerance": tolerance,
           "within_tolerance": bool(relative <= tolerance)}'''

ASSERT_OLD = '''assert not _closed_form_failures, "the measured response disagrees with the closed form for " + "; ".join(f"{r['experiment']} {r['quantity']}: {r['measured']:.6g} against {r['closed_form']:.6g} ({r['relative_error']:.2%} against a {r['tolerance']:.0%} bar)" for r in _closed_form_failures[:4]) + ". PhysX integrates the same equations at the same step, so a breach is a mass property, an undeclared damping term or a frame error, not solver accuracy"'''

ASSERT_NEW = '''assert not _closed_form_failures, "the measured response disagrees with the closed form for " + "; ".join(f"{r['experiment']} {r['quantity']}: {r['measured']:.6g} against {r['closed_form']:.6g} ({r['relative_error']:.2%} against a {r['tolerance']:.0%} bar" + (f", angular velocity direction moved {r['axis_drift_deg']:.1f} deg inside the push)" if r.get("axis_drift_deg") is not None else ")") for r in _closed_form_failures[:4]) + ". PhysX integrates the same equations at the same step, so a breach is a mass property, an undeclared damping term or a frame error, not solver accuracy"'''

PRINT_OLD = '''because PhysX puts displacement on the (1 + 1/n) fixed-step form to {max(r['relative_error'] for r in dynamics_rows if r['quantity'] == 'displacement_m'):.1e} and puts the rotation angle on the continuum form instead, a {max(r['discretization_term'] for r in dynamics_rows):.1%} difference reported as its own column")'''

PRINT_NEW = '''because both are compared against the (1 + 1/n) fixed-step form the integrator produces, which displacement meets to {max(r['relative_error'] for r in dynamics_rows if r['quantity'] == 'displacement_m'):.1e}, while the rotation angle is a geodesic between orientations rather than the integral of a rate and carries the angular velocity direction moving up to {max(r['axis_drift_deg'] for r in dynamics_rows if r.get('axis_drift_deg') is not None):.1f} degrees inside the push")'''

OBSERVATION_OLD = '''and that qualifier is doing work: displacement follows the fixed-step (1 + 1/n) form to {max(r['relative_error'] for r in dynamics_rows if r['quantity'] == 'displacement_m'):.0e} while the rotation angle follows the continuum one, a {max(r['discretization_term'] for r in dynamics_rows):.1%} difference that appears as a column rather than as slack in a tolerance.'''

OBSERVATION_NEW = '''and that qualifier is doing work: both displacement and orientation follow the fixed-step (1 + 1/n) form, displacement to {max(r['relative_error'] for r in dynamics_rows if r['quantity'] == 'displacement_m'):.0e}, and the {max(r['discretization_term'] for r in dynamics_rows):.1%} difference from the continuum form appears as a column rather than as slack in a tolerance. The rotation rows sit further out than the displacement rows for a reason that is also measured rather than asserted: the angle between two orientations equals the integral of a rate only while the angular velocity keeps its direction, and this one moves up to {max(r['axis_drift_deg'] for r in dynamics_rows if r.get('axis_drift_deg') is not None):.1f} degrees inside the push because the torque is applied about a world axis through a tensor that is not diagonal in world axes.'''

DISPLAY_OLD = '''display(dynamics_df.to_pandas()[[c for c in ("experiment", "quantity", "axis", "applied", "unit", "measured", "closed_form", "integrator", "alternate_form", "relative_error", "tolerance") if c in dynamics_df.columns]])'''

DISPLAY_NEW = '''display(dynamics_df.to_pandas()[[c for c in ("experiment", "quantity", "axis", "applied", "unit", "measured", "closed_form", "integrator", "alternate_form", "path_length_rad", "axis_drift_deg", "relative_error", "tolerance") if c in dynamics_df.columns]])'''


def apply(nbk):
    nbk.sub(ANGULAR_OLD, ANGULAR_NEW)
    nbk.sub(LOG_OLD, LOG_NEW)
    nbk.sub(ROWS_OLD, ROWS_NEW)
    nbk.sub(ASSERT_OLD, ASSERT_NEW)
    nbk.sub(PRINT_OLD, PRINT_NEW)
    nbk.sub(OBSERVATION_OLD, OBSERVATION_NEW)
    nbk.sub(DISPLAY_OLD, DISPLAY_NEW)
