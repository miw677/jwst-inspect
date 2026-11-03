"""Measure whether a trained BC policy reacts to state errors the way the memoryless Scripted teacher does.

Offline action error cannot see feedback: a policy that continues its previous command scores well on the
teacher's own states and still cannot correct a drift in flight. These probes perturb stored policy inputs on
held-out Inspect and Hover rows by fixed amounts, re-derive the feature frame and compare the model's response with
the teacher's response to the same perturbation. The perturbation primitives and the memoryless teacher belong to
expert_relabel (training perturbs the same way with random magnitudes); this module owns the fixed probe sets, the
bands and the gate decision. Rows are sampled and judged per stratum (mode bit x phase, STRATA): the Total law
ignores roll while a target attitude tracks it, so one pooled population would mix two laws. The result gates
model publication in stage 3 and after each DAgger retraining; a stratum below MINIMUM_ROWS is recorded, not
applied. The per-row gain is a ratio of the model's reaction to the teacher's, so it is judged only on rows where
the teacher reacts by at least GAIN_ROW_FLOOR of the channel reference (2026-10-28): a teacher that reacts unevenly
to a probe (the gate's default scripted brain under the goal-arc probes) otherwise yields percentile gains of
thousands from rows where it barely moved. Each measurement still records the unfloored quantiles (`gain`) for
comparison with earlier reports; the floored ones, with their row counts, sit in the stratum's `judged_gains` and
decide the band; the responsive/quiet decision and the excess response still use every unsaturated row.
"""
from __future__ import annotations

import math

import torch

from autonomous.behavior_cloning.bc_model import FEATURE_COLUMNS, IN_REGION_MODE, guided_rows
from autonomous.behavior_cloning.expert_relabel import (
    SATURATION, MemorylessTeacher, boresight_axes, perpendicular_axis, pointing_unit, rotate_attitude, rotate_goal,
    rotate_goal_arc, rotate_pointing, shift_angular_rate, shift_coverage, shift_range, shift_velocity,
)
from autonomous.environment.definitions import MissionPhase


PROBE_SCHEMA = "jwst-bc-feedback-sensitivity-v2"
SAMPLE_ROWS = 2048            # rows probed per stratum, drawn with PROBE_SEED (plus the stratum's index)
MINIMUM_ROWS = 500            # fewer rows in a stratum: that stratum is not_evaluated, its gate not applied
MINIMUM_PROBE_ROWS = 100      # fewer unsaturated rows under one probe: that probe is skipped, not judged
PROBE_SEED = 20260904
RESPONSIVE_FRACTION = 0.2     # the teacher moves at least this share of the channel reference: compare gains
QUIET_FRACTION = 0.1          # otherwise the model may deviate from the teacher's response by at most this share
GAIN_ROW_FLOOR = 0.2          # a row enters the gain quantiles only when the teacher's reaction is at least this
                              # share of the channel reference (the responsive floor applied row by row)
GAIN_BANDS = {"translation": {"median": (0.6, 1.4), "p10": 0.3, "p90": 2.0},
              "attitude": {"median": (0.5, 1.5), "p10": 0.25, "p90": 2.0}}
DAMPING_BALANCE = (0.67, 1.5)  # median gain under angular-rate probes over median gain under attitude probes
VELOCITY_PROBES_MPS = (0.01, 0.05)   # the first value also sets the force channel reference
ATTITUDE_PROBES_DEG = (0.3, 2.0)
ANGULAR_RATE_PROBES = (0.02, 0.10)   # fraction of the angular velocity limit; the first value sets the torque reference
POINTING_PROBES_DEG = (0.3, 2.0)
ROLL_PROBES_DEG = (0.3, 2.0)         # about the boresight: Total rows hold no roll input, so the model must stay
                                     # quiet; a target attitude tracks roll, so guided rows must respond
ROLL_RATE_PROBES = (0.02, 0.10)      # body rate about the boresight: the teacher damps it, nominal rows never show it
RANGE_PROBES_M = (-0.10, 0.10)
GOAL_PROBES_DEG = (1.0, 5.0)
GOAL_ARC_PROBES_DEG = (0.25, 1.0)    # along the goal's great circle: the remaining arc regional cruise brakes by
                                     # (1 deg is ~0.5 m at the JWST standoff; larger arcs saturate the force)
COVERAGE_PROBE = 0.2
CHANNELS = {"force": slice(0, 3), "torque": slice(3, 6)}
# Total rows (mode bit off) and viewpoint rows outside the pole cap (mode bit on), in Inspect and in Hover. The
# first stratum keeps the seed and rows of the single pooled sample used before viewpoint guidance.
STRATA = ("total_inspect", "total_hover", "guided_inspect", "guided_hover")


# ---- the fixed probe set ------------------------------------------------------------------------------------
def _axis_vector(packed, axis, value):
    """(N, 3) zeros with ``value`` in one world axis."""
    out = torch.zeros((len(packed), 3), dtype=packed.dtype, device=packed.device)
    out[:, axis] = value
    return out


def probe_set(stratum="total_inspect"):
    """Name, kind, gain-band family and perturbation of every probe of one stratum, in evaluation order.

    Total strata keep the original set. With a target attitude the teacher also tracks roll, so roll joins the
    attitude family on guided strata, and guided Inspect rows add the goal-arc probes of the braking law.
    """
    if stratum not in STRATA:
        raise ValueError(f"Unknown feedback probe stratum: {stratum}")
    guided = stratum.startswith("guided")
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
        probes.append((f"roll_{degrees:g}deg", "roll", "attitude" if guided else "invariance",
                       lambda p, m, d=degrees: rotate_attitude(p, boresight_axes(p)[0], d)))
    for fraction in ROLL_RATE_PROBES:
        probes.append((f"roll_rate_{fraction:+.2f}", "roll_rate", "attitude",
                       lambda p, m, f=fraction: shift_angular_rate(p, boresight_axes(p)[0] * f)))
    for delta in RANGE_PROBES_M:
        probes.append((f"range_{delta:+.2f}m", "range", "translation", lambda p, m, d=delta: shift_range(p, m, d)))
    for degrees in GOAL_PROBES_DEG:
        probes.append((f"navigation_goal_{degrees:g}deg", "navigation_goal", "translation",
                       lambda p, m, d=degrees: rotate_goal(p, d)))
    if stratum == "guided_inspect":
        for degrees in GOAL_ARC_PROBES_DEG:
            probes.append((f"goal_arc_{degrees:g}deg", "goal_arc", "translation",
                           lambda p, m, d=degrees: rotate_goal_arc(p, d)))
    probes.append(("coverage_+0.2", "coverage", "invariance", lambda p, m: shift_coverage(p, COVERAGE_PROBE)))
    return probes


def _stratum_masks(phases, inputs=None, polar_cap=None):
    """(N,) CPU row mask of every stratum; ``inputs`` None means Total rows, ``polar_cap`` None no pole-cap row."""
    phases = torch.as_tensor(phases).reshape(-1).cpu()
    region = (torch.zeros(len(phases), dtype=torch.bool) if inputs is None
              else torch.as_tensor(inputs)[:, IN_REGION_MODE.start].cpu() > 0.5)
    polar = (torch.zeros(len(phases), dtype=torch.bool) if polar_cap is None
             else torch.as_tensor(polar_cap, dtype=torch.bool).reshape(-1).cpu())
    inspect, hover = phases == int(MissionPhase.INSPECT), phases == int(MissionPhase.HOVER)
    return {"total_inspect": inspect & ~region, "total_hover": hover & ~region,
            "guided_inspect": inspect & region & ~polar, "guided_hover": hover & region & ~polar}


def probe_strata(phases, inputs=None, polar_cap=None):
    """{stratum: (rows in the stratum, the CPU indices it perturbs)}, the sample deterministic in PROBE_SEED."""
    masks, selected = _stratum_masks(phases, inputs, polar_cap), {}
    for offset, name in enumerate(STRATA):
        rows = masks[name].nonzero().flatten()
        generator = torch.Generator(device="cpu").manual_seed(PROBE_SEED + offset)
        selected[name] = (rows.numel(), rows[torch.randperm(rows.numel(), generator=generator)[:SAMPLE_ROWS]])
    return selected


def probe_row_indices(phases, inputs=None, polar_cap=None):
    """Every row the gate perturbs, sorted; training keeps them out of its relabelled copies."""
    return torch.cat([chosen for _, chosen in probe_strata(phases, inputs, polar_cap).values()]).unique()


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


def _row_gains(dt, dm, floor):
    """Per-row gain of the model's reaction on the teacher's, on rows where the teacher reacted by at least `floor`.

    The gain is (dm . dt) / |dt|^2; on a row where |dt| is tiny it is unbounded in either direction, so such rows
    carry no information about feedback and are left out of the quantiles (they still count in the responsive
    and quiet decisions, which use medians of the reactions themselves).
    """
    judged = dt.norm(dim=1) >= max(float(floor), 1e-9)
    return ((dm * dt).sum(dim=1) / (dt * dt).sum(dim=1).clamp_min(1e-18))[judged]


def _quantiles(values):
    if values.numel() == 0:
        return {"median": None, "p10": None, "p90": None}
    q = torch.quantile(values.double(), torch.tensor([0.5, 0.1, 0.9], dtype=torch.float64, device=values.device))
    return {"median": float(q[0]), "p10": float(q[1]), "p90": float(q[2])}


@torch.inference_mode()
def probe_feedback_sensitivity(model, encoder, teacher_parameters, inputs, phases, actions, *, device="cpu",
                               support_inputs=None, support_phases=None, polar_cap=None):
    """Compare model and memoryless-teacher responses to input perturbations on held-out rows, per stratum.

    ``inputs``/``phases``/``actions``/``polar_cap`` are the stored rows of one split (arrays or tensors;
    ``polar_cap`` None means no pole-cap row); ``model`` maps a feature frame to six commands; ``encoder`` is the
    FeatureEncoder of the dataset's mission. The status fails when any stratum fails, passes when any stratum was
    judged, and is not_evaluated otherwise; ``failures`` and ``skipped_probes`` name their stratum.
    """
    device = torch.device(device)
    packed_all = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    phases = torch.as_tensor(phases, device=device).reshape(-1)
    labels = torch.as_tensor(actions, dtype=torch.float32, device=device)
    inspection_rows = int((phases == int(MissionPhase.INSPECT)).sum())
    reference = channel_reference(encoder.mission, teacher_parameters)
    result = {"schema": PROBE_SCHEMA,
              "rows": {"inspection": inspection_rows, "hover": int((phases == int(MissionPhase.HOVER)).sum()),
                       "sampled": 0},
              "thresholds": {"sample_rows": SAMPLE_ROWS, "minimum_rows": MINIMUM_ROWS, "gain_row_floor": GAIN_ROW_FLOOR,
                             "minimum_probe_rows": MINIMUM_PROBE_ROWS, "saturation": SATURATION,
                             "responsive_fraction": RESPONSIVE_FRACTION, "quiet_fraction": QUIET_FRACTION,
                             "gain_bands": GAIN_BANDS, "damping_balance": list(DAMPING_BALANCE)},
              "reference": reference, "strata": {}, "probes": [], "skipped_probes": [],
              "data_support": _data_support(encoder, support_inputs, support_phases, device)}
    unmeasurable = [channel for channel, scale in reference.items() if not scale > 0]
    if unmeasurable:
        result.update(status="not_evaluated", failures=[f"the teacher's {channel} feedback gain is zero; "
                                                        f"no response reference" for channel in unmeasurable])
        return result
    teacher = MemorylessTeacher(encoder, teacher_parameters)
    for name, (available, chosen) in probe_strata(phases, packed_all, polar_cap).items():
        stratum = _probe_stratum(name, available, chosen.to(device), packed_all, labels, model, encoder, teacher,
                                 reference)
        result["strata"][name] = stratum
        result["probes"].extend(stratum["probes"])
        result["skipped_probes"].extend(f"{name}: {entry}" for entry in stratum["skipped_probes"])
        result["rows"]["sampled"] += stratum["sampled"]
    strata = result["strata"]
    failures = [f"{name}: {entry}" for name, stratum in strata.items() if stratum["status"] == "failed"
                for entry in stratum["failures"]]
    if failures:
        result.update(status="failed", failures=failures)
    elif any(stratum["status"] == "passed" for stratum in strata.values()):
        result.update(status="passed", failures=[])
    else:
        notes = [f"{name}: {entry}" for name, stratum in strata.items() if stratum["rows"]
                 for entry in stratum["failures"]]
        result.update(status="not_evaluated",
                      failures=notes or [f"only {inspection_rows} inspection rows; the gate needs {MINIMUM_ROWS}"])
    return result


def _probe_stratum(name, available, chosen, packed_all, labels, model, encoder, teacher, reference):
    """Judge one stratum: per-probe gains or the quiet rule, then the damping balance of its torque probes."""
    stratum = {"rows": available, "sampled": 0, "probes": [], "skipped_probes": [], "damping_balance": None}
    if available < MINIMUM_ROWS:
        stratum.update(status="not_evaluated", failures=[f"only {available} rows; the gate needs {MINIMUM_ROWS}"])
        return stratum
    mission = encoder.mission
    packed = packed_all[chosen]
    stratum["sampled"] = int(packed.shape[0])

    def model_actions(rows):
        return model(encoder.frame(rows).float()).float()

    base_teacher, base_model = teacher.act(packed), model_actions(packed)
    stratum["replay_floor"] = {
        f"{channel}_{who}_mse": float(((commands - labels[chosen])[:, columns] ** 2).mean())
        for channel, columns in CHANNELS.items()
        for who, commands in (("teacher", base_teacher), ("model", base_model))}
    measurements, skipped, failures, judged_gains = [], [], [], {}
    for probe, kind, family, perturb in probe_set(name):
        probed = perturb(packed, mission)
        teacher_after, model_after = teacher.act(probed), model_actions(probed)
        valid = ((base_teacher.abs() < SATURATION) & (teacher_after.abs() < SATURATION)).all(dim=1)
        for channel, columns in CHANNELS.items():
            dt = (teacher_after - base_teacher)[valid][:, columns]
            dm = (model_after - base_model)[valid][:, columns]
            moving = dt.norm(dim=1) > 1e-9
            gain = ((dm * dt).sum(dim=1) / (dt * dt).sum(dim=1).clamp_min(1e-18))[moving]   # recorded as before
            judged_gain = _row_gains(dt, dm, GAIN_ROW_FLOOR * reference[channel])       # judged (2026-10-28)
            measured = {"stratum": name, "name": probe, "kind": kind, "family": family, "channel": channel,
                        "rows": int(valid.sum()),
                        "teacher_response": float(dt.norm(dim=1).median()) if valid.any() else None,
                        "model_response": float(dm.norm(dim=1).median()) if valid.any() else None,
                        "excess_response": float((dm - dt).norm(dim=1).median()) if valid.any() else None,
                        "gain": _quantiles(gain), "responsive": None, "passed": None}
            measurements.append(measured)
            judged_gains[f"{probe} {channel}"] = {"rows": int(judged_gain.numel()), **_quantiles(judged_gain)}
            if measured["rows"] < MINIMUM_PROBE_ROWS:
                skipped.append(f"{probe} {channel} ({measured['rows']} unsaturated rows)")
                continue
            scale = reference[channel]
            measured["responsive"] = bool(measured["teacher_response"] >= RESPONSIVE_FRACTION * scale)
            if measured["responsive"]:
                quantiles = judged_gains[f"{probe} {channel}"]
                if quantiles["rows"] < MINIMUM_PROBE_ROWS:
                    skipped.append(f"{probe} {channel} ({quantiles['rows']} rows with a teacher reaction above the gain floor)")
                    continue
                band = GAIN_BANDS["attitude" if family == "attitude" else "translation"]
                measured["passed"] = bool(quantiles["median"] is not None
                                          and band["median"][0] <= quantiles["median"] <= band["median"][1]
                                          and quantiles["p10"] >= band["p10"] and quantiles["p90"] <= band["p90"])
                if not measured["passed"]:
                    failures.append(f"{probe} {channel}: gain {_band_breach(quantiles, band)} "
                                    f"(median {_fmt(quantiles['median'])}, p10 {_fmt(quantiles['p10'])}, "
                                    f"p90 {_fmt(quantiles['p90'])}, {quantiles['rows']} rows above the gain floor)")
            else:
                measured["passed"] = bool(measured["excess_response"] <= QUIET_FRACTION * scale)
                if not measured["passed"]:
                    failures.append(f"{probe} {channel}: teacher quiet, model deviates from it by "
                                    f"{_fmt(measured['excess_response'])} (limit {_fmt(QUIET_FRACTION * scale)})")
    stratum.update(probes=measurements, skipped_probes=skipped, judged_gains=judged_gains)
    judged = [m for m in measurements if m["passed"] is not None]
    if not judged:
        stratum.update(status="not_evaluated", failures=[f"every probe left fewer than {MINIMUM_PROBE_ROWS} "
                                                         f"unsaturated rows"])
        return stratum
    rate_gains = [m["gain"]["median"] for m in judged if m["channel"] == "torque" and m["responsive"]
                  and m["kind"] == "angular_rate" and m["gain"]["median"] is not None]
    attitude_gains = [m["gain"]["median"] for m in judged if m["channel"] == "torque" and m["responsive"]
                      and m["kind"] == "attitude" and m["gain"]["median"] is not None]
    if rate_gains and attitude_gains and _median(attitude_gains):
        stratum["damping_balance"] = _median(rate_gains) / _median(attitude_gains)
        if not DAMPING_BALANCE[0] <= stratum["damping_balance"] <= DAMPING_BALANCE[1]:
            failures.append(f"damping balance {stratum['damping_balance']:.3f} outside {DAMPING_BALANCE}")
    stratum.update(status="failed" if failures else "passed", failures=failures)
    return stratum


def _data_support(encoder, inputs, phases, device):
    """Report how much attitude- and speed-error content the training rows hold, per phase (diagnostic only);
    ``guided_rows`` counts the rows a viewpoint task steers (regional braking or a target attitude)."""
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
    guided = guided_rows(frame)
    report = {}
    for phase in MissionPhase:
        selected = phases == int(phase)
        if not selected.any():
            continue
        angles = angle_deg[selected].double()
        entry = {"rows": int(selected.sum()), "guided_rows": int(guided[selected].sum()),
                 "attitude_error_deg_std": float(angles.std(unbiased=False)),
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


def _band_breach(quantiles, band):
    """Name the bound or bounds of a gain band that a probe's quantiles breached (the decision itself is elsewhere)."""
    breaches = []
    if quantiles["median"] is None or not band["median"][0] <= quantiles["median"] <= band["median"][1]:
        breaches.append(f"median {_fmt(quantiles['median'])} outside {band['median']}")
    if quantiles["p10"] is not None and quantiles["p10"] < band["p10"]:
        breaches.append(f"p10 {_fmt(quantiles['p10'])} below {band['p10']}")
    if quantiles["p90"] is not None and quantiles["p90"] > band["p90"]:
        breaches.append(f"p90 {_fmt(quantiles['p90'])} above {band['p90']}")
    return ", ".join(breaches) or "quantiles outside the band"


def _fmt(value):
    return "n/a" if value is None else f"{value:.4f}"
