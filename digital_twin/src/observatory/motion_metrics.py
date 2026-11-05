"""Motion quality of a recorded frame probe: loop time and hitches, how often a new world state reaches the screen, and how smoothly VERITAS H and the telescopes move in pixels."""

import numpy as np

from .common import knob


def frame_times(rows):
    """Loop periods between consecutive probe samples, in seconds."""
    t = np.array([row["t_s"] for row in rows], dtype=float)
    return np.diff(t)


def frame_stats(rows):
    dt = frame_times(rows)
    if len(dt) == 0:
        return {"frames": len(rows)}
    hitch = float(knob("OBS_MOTION_HITCH_S", 0.05))
    return {
        "frames": len(rows),
        "wall_s": float(rows[-1]["t_s"] - rows[0]["t_s"]),
        "loop_hz": float(len(dt) / max(np.sum(dt), 1e-9)),
        "frame_ms_p50": float(np.percentile(dt, 50) * 1e3),
        "frame_ms_p95": float(np.percentile(dt, 95) * 1e3),
        "frame_ms_p99": float(np.percentile(dt, 99) * 1e3),
        "frame_ms_max": float(np.max(dt) * 1e3),
        "hitches": int(np.sum(dt > hitch)),
        "hitch_threshold_ms": hitch * 1e3,
        "render_fps_median": float(np.median([row["render_fps"] for row in rows])),
    }


def transition_stats(rows):
    """Loop periods of the frames drawn during a camera transition: an existing transition is smooth when these stay near the steady frame time."""
    t = np.array([row["t_s"] for row in rows], dtype=float)
    dt = np.array([t[index] - t[index - 1] for index in range(1, len(rows)) if rows[index]["transition"]])
    if len(dt) == 0:
        return {"transition_frames": 0}
    hitch = float(knob("OBS_MOTION_HITCH_S", 0.05))
    return {
        "transition_frames": len(dt),
        "transition_ms_p50": float(np.percentile(dt, 50) * 1e3),
        "transition_ms_p99": float(np.percentile(dt, 99) * 1e3),
        "transition_ms_max": float(np.max(dt) * 1e3),
        "transition_hitches": int(np.sum(dt > hitch)),
    }


def moving(rows):
    """Frames where the world should be advancing: playing, outside camera blends and curtains."""
    return [row for row in rows if row["playing"] and not row["transition"] and not row["curtain"]]


def segments(rows):
    """Moving frames split into uninterrupted runs: a camera blend, a curtain, a pause or an operator's camera action (a row marked cut) starts a new run, since motion across it is a cut and not a jump."""
    runs, current, previous = [], [], None
    for index, row in enumerate(rows):
        still = not row["playing"] or row["transition"] or row["curtain"]
        if still or row.get("cut") or (previous is not None and index != previous + 1):
            if current:
                runs.append(current)
            current = []
        if not still:
            current.append(row)
            previous = index
    if current:
        runs.append(current)
    return runs


def epoch_cadence(rows):
    """Share of moving frames that show a new world state, and the rate states arrive at, from the first state that reaches the screen after play; the wait before it is reported apart as first_state_s."""
    live = moving(rows)
    first = next((index for index, row in enumerate(live) if row["committed"]), None)
    startup = {} if first is None or not live else {"first_state_s": float(live[first]["t_s"] - live[0]["t_s"])}
    live = live[first:] if first is not None else live
    if len(live) < 2:
        return {**startup, "moving_frames": len(live)}
    committed = sum(bool(row["committed"]) for row in live)
    span = live[-1]["t_s"] - live[0]["t_s"]
    epochs = np.array([row["et"] for row in live])
    # the epoch the viewport draws: equal advances every frame are smooth motion, repeats and uneven advances are stepping and judder
    shown = np.array([row.get("shown_et", row["et"]) for row in live])
    advance = np.diff(shown)
    display = {}
    if len(advance) and np.mean(advance) > 0:
        display = {"shown_new_fraction": float(np.mean(advance > 0)), "shown_advance_cv": float(np.std(advance) / np.mean(advance))}
    return {
        **startup,
        **display,
        "moving_frames": len(live),
        "new_epoch_fraction": committed / len(live),
        "epochs_per_s": committed / max(span, 1e-9),
        "frames_per_s": len(live) / max(span, 1e-9),
        "achieved_s_per_s": float((epochs[-1] - epochs[0]) / max(span, 1e-9)),
        "requested_s_per_s": float(np.median([row.get("rate", 0.0) for row in live])),
        "physics_pending_fraction": sum(bool(row["physics_pending"]) for row in live) / len(live),
        "encounter_pending_fraction": sum(bool(row.get("encounter_pending")) for row in live) / len(live),
    }


def track(rows, key, reference=None):
    """Time, pixel position and run number of one object over the moving frames; relative to a reference object's track when named. The object leaving the frame also ends a run."""
    t, xy, run, number = [], [], [], 0
    for frames in segments(rows):
        visible = False
        for row in frames:
            point = row.get(key)
            if point is not None and reference is not None:
                anchor = row.get(reference)
                point = None if anchor is None else np.subtract(point, anchor)
            if point is None:
                visible = False
                continue
            if not visible:
                number += 1
                visible = True
            t.append(row["t_s"])
            xy.append(point)
            run.append(number)
    return np.array(t, dtype=float), np.array(xy, dtype=float).reshape(-1, 2), np.array(run, dtype=int)


def jitter(t, xy, runs=None, window_s=None):
    """RMS pixel residual about a local quadratic fit over a sliding window within each run, and the share of frames where an object that moves on average stood still (a stepped update)."""
    window = float(knob("OBS_MOTION_SMOOTH_WINDOW_S", 0.5) if window_s is None else window_s)
    runs = np.zeros(len(t)) if runs is None else np.asarray(runs)
    if len(t) < 5:
        return {"samples": len(t)}
    residuals = np.zeros(len(t))
    for index in range(len(t)):
        near = (np.abs(t - t[index]) <= window / 2) & (runs == runs[index])
        if np.sum(near) < 4:
            continue
        local = t[near] - t[index]
        fit = [np.polyfit(local, xy[near, axis], 2) for axis in (0, 1)]
        predicted = np.array([np.polyval(coefficients, 0.0) for coefficients in fit])
        residuals[index] = np.linalg.norm(xy[index] - predicted)
    within = np.diff(runs) == 0
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)[within]
    if len(steps) == 0:
        return {"samples": len(t)}
    # each step against the object's local motion in its run, so a window that holds fast and slow motion still tells a stall from slow travel
    step_t, step_run = t[1:][within], runs[1:][within]

    def trimmed(values):
        # the largest tenth set aside: one cut must not inflate its neighbours' motion, while a held-then-jumping track keeps most of its jumps
        ordered = np.sort(values)
        return float(np.mean(ordered[: max(1, len(ordered) - int(np.ceil(0.1 * len(ordered))))]))

    local = np.array([trimmed(steps[(np.abs(step_t - step_t[index]) <= window / 2) & (step_run == step_run[index])]) for index in range(len(steps))])
    minimum = float(knob("OBS_MOTION_MIN_STEP_PX", 0.2))
    travelling = local > minimum
    # the per-frame motion the object should show, robust to the few cut or jump frames: the mean step once the largest 2 percent are set aside
    kept = np.sort(steps)[: max(1, int(np.ceil(len(steps) * 0.98)))]
    return {
        "samples": len(t),
        "rms_residual_px": float(np.sqrt(np.mean(residuals**2))),
        "p95_residual_px": float(np.percentile(residuals, 95)),
        "expected_step_px": float(np.mean(kept)),
        "max_step_px": float(np.max(steps)),
        "travelling_steps": int(np.sum(travelling)),
        # a stepped update holds the object still for several frames and then moves it several steps at once
        "frozen_step_fraction": float(np.mean(steps[travelling] < 0.1 * local[travelling])) if np.any(travelling) else 0.0,
        "jump_steps": int(np.sum(steps[travelling] > 3 * local[travelling])),
    }


def phase_walls(rows):
    walls = {}
    for row in moving(rows):
        for name, value in (row.get("phase_wall_s") or {}).items():
            walls.setdefault(name, []).append(value)
    return {name: {"median_ms": float(np.median(values) * 1e3), "p95_ms": float(np.percentile(values, 95) * 1e3)} for name, values in walls.items()}


def summarize(rows):
    result = {
        "frames": frame_stats(rows),
        "transitions": transition_stats(rows),
        "cadence": epoch_cadence(rows),
        "phase_walls": phase_walls(rows),
        "tracks": {},
    }
    for key, reference in (
        ("veritas_px", None),
        ("JWST_px", None),
        ("Roman_px", None),
        ("Earth_px", None),
        ("sky_px", None),
        ("veritas_px", "JWST_px"),
        ("veritas_px", "Roman_px"),
    ):
        t, xy, runs = track(rows, key, reference)
        if len(t) >= 5:
            result["tracks"][key if reference is None else f"{key}-{reference}"] = jitter(t, xy, runs)
    return result
