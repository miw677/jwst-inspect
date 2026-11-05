#!/usr/bin/env python3
"""W32: the rotation residual is now measured instead of explained.

With the reference corrected (W27) and the measurement conditioned (W29), the three rotation rows agree with
each other and disagree with the closed form the same way: 1.880, 1.879 and 1.880 percent low. A residual that
is identical on three axes with different torques, different inertias and different amounts of precession is not
precession, which is what the surrounding prose still claims. The y axis settles that on its own: its angular
velocity direction moves 0.0008 degrees across the push and its residual is the same 1.879 percent as the others.

Nor is it the measurement. The angular velocity samples reproduce the fixed-step sum to seven digits, so the
integrator's velocity is exactly what the closed form assumes, and the angle function agrees with an independent
implementation to 2e-5 on general orientations under float32 storage.

That leaves one question, and it is a question about PhysX rather than about this asset: the body turns less than
the integral of the angular velocity PhysX reports for it. Two things can do that. The orientation update may use
a velocity other than the end-of-step one the getter returns, in which case the rotation accumulated step by step
is short by the same amount as the net. Or the axis may move inside the push in a way the first-to-last comparison
misses, in which case the step-by-step sum matches the velocity integral and only the net geodesic falls short,
because a geodesic between two orientations is a chord across a turning path.

The push now reads the orientation at every step as well as the angular velocity, and reports the summed
step-by-step angle beside the net angle and the velocity integral. Those three numbers separate the two cases
outright, so the next run answers this with a measurement rather than with an argument.
"""
SAMPLE_OLD = '''        omega_samples = []'''

SAMPLE_NEW = '''        omega_samples, pose_samples = [], [np.asarray(q0, dtype=np.float64)]'''

STEP_OLD = '''            omega_samples.append(np.asarray(body.velocities()[1], dtype=np.float64))'''

STEP_NEW = '''            omega_samples.append(np.asarray(body.velocities()[1], dtype=np.float64))
            pose_samples.append(np.asarray(body.pose()[1], dtype=np.float64))'''

REPORT_OLD = '''        path_length = float(sum(np.linalg.norm(sample) for sample in omega_samples) * dt)'''

REPORT_NEW = '''        path_length = float(sum(np.linalg.norm(sample) for sample in omega_samples) * dt)
        # Summed step by step, the same rotation the net angle measures end to end. The two differ only by how
        # much the axis moved inside the push, so together with the velocity integral above they say whether a
        # shortfall is the body turning or the integrator using a velocity other than the one it reports.
        stepwise = float(sum(turn(pose_samples[i], pose_samples[i + 1]) for i in range(len(pose_samples) - 1)))'''

ROW_OLD = '''            "path_length_rad": path_length, "axis_drift_deg": axis_drift_deg})'''

ROW_NEW = '''            "path_length_rad": path_length, "stepwise_rad": stepwise, "axis_drift_deg": axis_drift_deg})'''

LOG_OLD = '''path length {path_length:.6f} rad, angular velocity direction moved {axis_drift_deg:.2f} deg inside the push")'''

LOG_NEW = '''path length {path_length:.6f} rad, step by step {stepwise:.6f} rad, angular velocity direction moved {axis_drift_deg:.2f} deg inside the push")'''

ANALYSIS_OLD = '''           "path_length_rad": entry.get("path_length_rad"), "axis_drift_deg": entry.get("axis_drift_deg"),'''

ANALYSIS_NEW = '''           "path_length_rad": entry.get("path_length_rad"), "stepwise_rad": entry.get("stepwise_rad"),
           "axis_drift_deg": entry.get("axis_drift_deg"),'''

DISPLAY_OLD = '''"alternate_form", "path_length_rad", "axis_drift_deg", "relative_error", "tolerance")'''

DISPLAY_NEW = '''"alternate_form", "path_length_rad", "stepwise_rad", "axis_drift_deg", "relative_error", "tolerance")'''


def apply(nbk):
    nbk.sub(SAMPLE_OLD, SAMPLE_NEW)
    nbk.sub(STEP_OLD, STEP_NEW)
    nbk.sub(REPORT_OLD, REPORT_NEW)
    nbk.sub(ROW_OLD, ROW_NEW)
    nbk.sub(LOG_OLD, LOG_NEW)
    nbk.sub(ANALYSIS_OLD, ANALYSIS_NEW)
    nbk.sub(DISPLAY_OLD, DISPLAY_NEW)
