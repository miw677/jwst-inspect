"""Measure whether a trained BC policy reacts to state errors the way the memoryless Scripted teacher does.

Offline action error cannot see feedback: a policy that continues its previous command scores well on the
teacher's own states and still cannot correct a drift in flight. These probes perturb stored policy inputs on
held-out inspection rows by fixed amounts, re-derive the feature frame and compare the model's response with the
teacher's response to the same perturbation. The perturbation primitives and the memoryless teacher belong to
expert_relabel (training perturbs the same way with random magnitudes); this module owns the fixed probe set, the
bands and the gate decision. The result gates model publication in stage 3 and after each DAgger retraining;
below MINIMUM_ROWS it is recorded, not applied.
"""
from __future__ import annotations

import math

import torch

from autonomous.behavior_cloning.bc_model import FEATURE_COLUMNS
from autonomous.behavior_cloning.expert_relabel import (
    SATURATION, MemorylessTeacher, boresight_axes, perpendicular_axis, pointing_unit, rotate_attitude, rotate_goal,
    rotate_pointing, shift_angular_rate, shift_coverage, shift_range, shift_velocity,
)
from autonomous.environment.definitions import MissionPhase


PROBE_SCHEMA = "jwst-bc-feedback-sensitivity-v1"
SAMPLE_ROWS = 2048            # inspection rows probed, drawn with PROBE_SEED from the supplied split
MINIMUM_ROWS = 500            # fewer inspection rows: status not_evaluated, gate not applied
MINIMUM_PROBE_ROWS = 100      # fewer unsaturated rows under one probe: that probe is skipped, not judged
PROBE_SEED = 20260904
RESPONSIVE_FRACTION = 0.2     # the teacher moves at least this share of the channel reference: compare gains
QUIET_FRACTION = 0.1          # otherwise the model may deviate from the teacher's response by at most this share
GAIN_BANDS = {"translation": {"median": (0.6, 1.4), "p10": 0.3, "p90": 2.0},
              "attitude": {"median": (0.5, 1.5), "p10": 0.25, "p90": 2.0}}
DAMPING_BALANCE = (0.67, 1.5)  # median gain under angular-rate probes over median gain under attitude probes
VELOCITY_PROBES_MPS = (0.01, 0.05)   # the first value also sets the force channel reference
ATTITUDE_PROBES_DEG = (0.3, 2.0)
ANGULAR_RATE_PROBES = (0.02, 0.10)   # fraction of the angular velocity limit; the first value sets the torque reference
POINTING_PROBES_DEG = (0.3, 2.0)
ROLL_PROBES_DEG = (0.3, 2.0)         # about the boresight: roll is not a frame input, so the model must stay quiet
ROLL_RATE_PROBES = (0.02, 0.10)      # body rate about the boresight: the teacher damps it, nominal rows never show it
RANGE_PROBES_M = (-0.10, 0.10)
GOAL_PROBES_DEG = (1.0, 5.0)
COVERAGE_PROBE = 0.2
CHANNELS = {"force": slice(0, 3), "torque": slice(3, 6)}


# ---- the fixed probe set ------------------------------------------------------------------------------------
def _axis_vector(packed, axis, value):
    """(N, 3) zeros with ``value`` in one world axis."""
    out = torch.zeros((len(packed), 3), dtype=packed.dtype, device=packed.device)
    out[:, axis] = value
    return out


def probe_set():
    """Name, kind, gain-band family and perturbation of every probe, in evaluation order."""
    probes = []
    for delta in VELOCITY_PROBES_MPS:
        for axis in range(3):
            probes.append((f"velocity_{'xyz'[axis]}_{delta:+.2f}mps", "velocity", "translation",
                           lambda p, m, a=axis, d=delta: shift_velocity(p, m, _axis_vector(p, a, d))))
    for degrees in ATTITUDE_PROBES_DEG:
        for which in range(2):
            probes.append((f"attitude_axis{which + 1}_{degrees:g}deg", "attitude", "attitude",
                           lambda p, m, w=which, d=degrees: rotate_attitude(p, boresight_axes(p)[1 + w], d)))
    for fraction in ANGULAR_RATE_PROBES:
        for axis in range(3):
            probes.append((f"angular_rate_{'xyz'[axis]}_{fraction:+.2f}", "angular_rate", "attitude",
                           lambda p, m, a=axis, f=fraction: shift_angular_rate(p, _axis_vector(p, a, f))))
    for degrees in POINTING_PROBES_DEG:
        for which in range(2):
            probes.append((f"pointing_axis{which + 1}_{degrees:g}deg", "pointing", "attitude",
                           lambda p, m, w=which, d=degrees: rotate_pointing(
                               p, perpendicular_axis(pointing_unit(p), w * math.pi / 2), d)))
    for degrees in ROLL_PROBES_DEG:
        probes.append((f"roll_{degrees:g}deg", "roll", "invariance",
                       lambda p, m, d=degrees: rotate_attitude(p, boresight_axes(p)[0], d)))
    for fraction in ROLL_RATE_PROBES:
        probes.append((f"roll_rate_{fraction:+.2f}", "roll_rate", "attitude",
                       lambda p, m, f=fraction: shift_angular_rate(p, boresight_axes(p)[0] * f)))
    for delta in RANGE_PROBES_M:
        probes.append((f"range_{delta:+.2f}m", "range", "translation", lambda p, m, d=delta: shift_range(p, m, d)))
    for degrees in GOAL_PROBES_DEG:
        probes.append((f"navigation_goal_{degrees:g}deg", "navigation_goal", "translation",
                       lambda p, m, d=degrees: rotate_goal(p, d)))
    probes.append(("coverage_+0.2", "coverage", "invariance", lambda p, m: shift_coverage(p, COVERAGE_PROBE)))
    return probes


def probe_row_indices(phases):
    """The inspection rows the gate perturbs, deterministic in PROBE_SEED; training keeps them out of its copies."""
    phases = torch.as_tensor(phases).reshape(-1).cpu()
    inspection = (phases == int(MissionPhase.INSPECT)).nonzero().flatten()
    generator = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
    return inspection[torch.randperm(inspection.numel(), generator=generator)[:SAMPLE_ROWS]]


# ---- evaluation --------------------------------------------------------------------------------------------
def channel_reference(mission, teacher_parameters):
    """The teacher's linear response to the smallest velocity and angular-rate probes, in normalized command units.

    Force: mass * velocity gain * delta v / max thrust. Torque: inertia (largest principal moment for a tensor body)
    * angular-velocity gain * delta omega / max torque. Computed from the recorded gains and mission constants, so
    deadbands or saturation on the sampled rows cannot zero the scale that decides "responsive" and "quiet".
    """
    return {"force": (mission.mass_kg * teacher_parameters["velocity_gain_per_s"] * VELOCITY_PROBES_MPS[0]
                      / mission.max_thrust_n),
            "torque": (mission.inertia_kgm2 * teacher_parameters["angular_velocity_gain_per_s"]
                       * ANGULAR_RATE_PROBES[0] * mission.angular_velocity_limit_radps / mission.max_torque_nm)}


def _quantiles(values):
    if values.numel() == 0:
        return {"median": None, "p10": None, "p90": None}
    q = torch.quantile(values.double(), torch.tensor([0.5, 0.1, 0.9], dtype=torch.float64, device=values.device))
    return {"median": float(q[0]), "p10": float(q[1]), "p90": float(q[2])}


@torch.inference_mode()
def probe_feedback_sensitivity(model, encoder, teacher_parameters, inputs, phases, actions, *, device="cpu",
                               support_inputs=None, support_phases=None):
    """Compare model and memoryless-teacher responses to input perturbations on held-out inspection rows.

    ``inputs``/``phases``/``actions`` are the stored rows of one split (arrays or tensors); ``model`` maps a
    feature frame to six commands; ``encoder`` is the FeatureEncoder of the dataset's mission.
    """
    device = torch.device(device)
    packed_all = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    phases = torch.as_tensor(phases, device=device).reshape(-1)
    labels = torch.as_tensor(actions, dtype=torch.float32, device=device)
    inspection_rows = int((phases == int(MissionPhase.INSPECT)).sum())
    mission = encoder.mission
    reference = channel_reference(mission, teacher_parameters)
    result = {"schema": PROBE_SCHEMA, "rows": {"inspection": inspection_rows, "sampled": 0},
              "thresholds": {"sample_rows": SAMPLE_ROWS, "minimum_rows": MINIMUM_ROWS,
                             "minimum_probe_rows": MINIMUM_PROBE_ROWS, "saturation": SATURATION,
                             "responsive_fraction": RESPONSIVE_FRACTION, "quiet_fraction": QUIET_FRACTION,
                             "gain_bands": GAIN_BANDS, "damping_balance": list(DAMPING_BALANCE)},
              "reference": reference, "probes": [], "skipped_probes": [], "damping_balance": None,
              "data_support": _data_support(encoder, support_inputs, support_phases, device)}
    if inspection_rows < MINIMUM_ROWS:
        result.update(status="not_evaluated", failures=[f"only {inspection_rows} inspection rows; "
                                                        f"the gate needs {MINIMUM_ROWS}"])
        return result
    unmeasurable = [channel for channel, scale in reference.items() if not scale > 0]
    if unmeasurable:
        result.update(status="not_evaluated", failures=[f"the teacher's {channel} feedback gain is zero; "
                                                        f"no response reference" for channel in unmeasurable])
        return result
    chosen = probe_row_indices(phases).to(device)
    packed = packed_all[chosen]
    result["rows"]["sampled"] = int(packed.shape[0])
    teacher = MemorylessTeacher(encoder, teacher_parameters)

    def model_actions(rows):
        return model(encoder.frame(rows).float()).float()

    base_teacher, base_model = teacher.act(packed), model_actions(packed)
    result["replay_floor"] = {
        f"{name}_{who}_mse": float(((commands - labels[chosen])[:, columns] ** 2).mean())
        for name, columns in CHANNELS.items() for who, commands in (("teacher", base_teacher), ("model", base_model))}
    measurements, skipped, failures = [], [], []
    for name, kind, family, perturb in probe_set():
        probed = perturb(packed, mission)
        teacher_after, model_after = teacher.act(probed), model_actions(probed)
        valid = ((base_teacher.abs() < SATURATION) & (teacher_after.abs() < SATURATION)).all(dim=1)
        for channel, columns in CHANNELS.items():
            dt = (teacher_after - base_teacher)[valid][:, columns]
            dm = (model_after - base_model)[valid][:, columns]
            moving = dt.norm(dim=1) > 1e-9
            gain = ((dm * dt).sum(dim=1) / (dt * dt).sum(dim=1).clamp_min(1e-18))[moving]
            measured = {"name": name, "kind": kind, "family": family, "channel": channel, "rows": int(valid.sum()),
                        "teacher_response": float(dt.norm(dim=1).median()) if valid.any() else None,
                        "model_response": float(dm.norm(dim=1).median()) if valid.any() else None,
                        "excess_response": float((dm - dt).norm(dim=1).median()) if valid.any() else None,
                        "gain": _quantiles(gain), "responsive": None, "passed": None}
            measurements.append(measured)
            if measured["rows"] < MINIMUM_PROBE_ROWS:
                skipped.append(f"{name} {channel} ({measured['rows']} unsaturated rows)")
                continue
            scale = reference[channel]
            measured["responsive"] = bool(measured["teacher_response"] >= RESPONSIVE_FRACTION * scale)
            if measured["responsive"]:
                band = GAIN_BANDS["attitude" if family == "attitude" else "translation"]
                quantiles = measured["gain"]
                measured["passed"] = bool(quantiles["median"] is not None
                                          and band["median"][0] <= quantiles["median"] <= band["median"][1]
                                          and quantiles["p10"] >= band["p10"] and quantiles["p90"] <= band["p90"])
                if not measured["passed"]:
                    failures.append(f"{name} {channel}: gain median {_fmt(quantiles['median'])} "
                                    f"(p10 {_fmt(quantiles['p10'])}, p90 {_fmt(quantiles['p90'])}) outside {band['median']}")
            else:
                measured["passed"] = bool(measured["excess_response"] <= QUIET_FRACTION * scale)
                if not measured["passed"]:
                    failures.append(f"{name} {channel}: teacher quiet, model deviates from it by "
                                    f"{_fmt(measured['excess_response'])} (limit {_fmt(QUIET_FRACTION * scale)})")
    result.update(probes=measurements, skipped_probes=skipped)
    judged = [m for m in measurements if m["passed"] is not None]
    if not judged:
        result.update(status="not_evaluated", failures=[f"every probe left fewer than {MINIMUM_PROBE_ROWS} "
                                                        f"unsaturated rows"])
        return result
    rate_gains = [m["gain"]["median"] for m in judged if m["channel"] == "torque" and m["responsive"]
                  and m["kind"] == "angular_rate" and m["gain"]["median"] is not None]
    attitude_gains = [m["gain"]["median"] for m in judged if m["channel"] == "torque" and m["responsive"]
                      and m["kind"] == "attitude" and m["gain"]["median"] is not None]
    if rate_gains and attitude_gains and _median(attitude_gains):
        result["damping_balance"] = _median(rate_gains) / _median(attitude_gains)
        if not DAMPING_BALANCE[0] <= result["damping_balance"] <= DAMPING_BALANCE[1]:
            failures.append(f"damping balance {result['damping_balance']:.3f} outside {DAMPING_BALANCE}")
    result.update(status="failed" if failures else "passed", failures=failures)
    return result


def _data_support(encoder, inputs, phases, device):
    """Report how much attitude- and speed-error content the training rows hold, per phase (diagnostic only)."""
    if inputs is None or phases is None:
        return None
    packed = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    phases = torch.as_tensor(phases, device=device).reshape(-1)
    frame = encoder.frame(packed)
    angle_deg = torch.rad2deg(frame[:, FEATURE_COLUMNS["remaining_angle"].start])
    radial_speed = frame[:, FEATURE_COLUMNS["radial_speed"].start] * encoder.mission.velocity_limit_mps
    cruise_speed = frame[:, FEATURE_COLUMNS["cruise_speed"].start] * encoder.mission.velocity_limit_mps
    attitude = frame[:, FEATURE_COLUMNS["attitude_error"]]
    rate = frame[:, FEATURE_COLUMNS["angular_velocity"]]
    report = {}
    for phase in MissionPhase:
        selected = phases == int(phase)
        if not selected.any():
            continue
        angles = angle_deg[selected].double()
        entry = {"rows": int(selected.sum()), "attitude_error_deg_std": float(angles.std(unbiased=False)),
                 "attitude_error_deg_p99": float(torch.quantile(angles, 0.99)),
                 "rows_above_0.3deg": int((angles > 0.3).sum()), "rows_above_2deg": int((angles > 2.0).sum()),
                 # per world axis: how much each rotation feature varies on its own (what the probes move)
                 "attitude_error_axis_std_rad": attitude[selected].double().std(dim=0, unbiased=False).tolist(),
                 "angular_velocity_axis_std": rate[selected].double().std(dim=0, unbiased=False).tolist()}
        if phase == MissionPhase.INSPECT:
            entry.update(radial_speed_mps_std=float(radial_speed[selected].double().std(unbiased=False)),
                         cruise_speed_mps_std=float(cruise_speed[selected].double().std(unbiased=False)))
        report[phase.name.lower()] = entry
    return report


def require_feedback_gate(report):
    """Refuse to publish a model whose stored feedback-sensitivity result failed; absent or not evaluated passes."""
    result = report.get("feedback_sensitivity") or {}
    if result.get("status") == "failed":
        raise RuntimeError("BC candidate failed the feedback-sensitivity gate: " + "; ".join(result.get("failures", [])[:6]))


def _median(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return float(torch.tensor(values, dtype=torch.float64).median())


def _fmt(value):
    return "n/a" if value is None else f"{value:.4f}"
