"""G1-22 frame reference arithmetic: the conventions hold on edge cases, local paths keep the micrometre bar, the heliocentric path cannot, and the interpolant refuses to extrapolate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dtlib import flightstate
from dtlib import framereference as fr

AU = 149597870700.0


def test_the_generated_cases_cover_every_axis_edge_and_sign_pair() -> None:
    cases = fr.transform_cases(120, 50, (1e-3, 1.0, 100.0))
    assert len(cases) == 120
    families = {case["family"] for case in cases}
    assert families == {"axis_edge", "random", "sign_pair"}
    assert sum(case["family"] == "axis_edge" for case in cases) == 36
    assert fr.transform_cases(120, 50, (1.0,))[40]["q"].tolist() == fr.transform_cases(120, 50, (1.0,))[40]["q"].tolist()


def test_q_and_minus_q_are_one_rotation() -> None:
    q = flightstate.unit(np.array([0.3, -0.5, 0.7, 0.2]))
    assert fr.quat_angle(q, -q) == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(flightstate.matrix_from_quat_wxyz(q), flightstate.matrix_from_quat_wxyz(-q))


def test_a_quarter_turn_about_z_takes_x_to_y() -> None:
    q = fr.axis_angle_quat(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    assert np.allclose(fr.rotate(q, np.array([1.0, 0.0, 0.0])), [0.0, 1.0, 0.0], atol=1e-15)
    assert np.allclose(flightstate.matrix_from_quat_wxyz(q) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-15)


def test_local_paths_keep_the_micrometre_bar_and_the_heliocentric_path_is_ulp_limited() -> None:
    origin = np.array([1.5e11, -2.0e10, 3.0e7])
    rows = [fr.run_transform_case(case, origin) for case in fr.transform_cases(120, 50, (1e-3, 1.0, 100.0))]
    assert max(row["local_round_trip_m"] for row in rows) <= 1e-6
    assert max(row["quat_round_trip_rad"] for row in rows) <= 1e-6
    assert max(row["matrix_vs_sandwich_m"] for row in rows) <= 1e-9
    assert max(row["heliocentric_round_trip_m"] for row in rows) > 1e-6
    assert max(row["heliocentric_round_trip_m"] for row in rows) <= 4 * np.spacing(np.linalg.norm(origin))


def test_the_interpolant_refuses_epochs_outside_its_span() -> None:
    jd = np.array([2461283.5, 2461283.75, 2461284.0])
    states = pd.DataFrame({"jd_tdb": jd})
    for axis, value in zip("xyz", (1.0, 2.0, 3.0), strict=True):
        states[f"sc_sun_{axis}_m"] = value * AU + np.arange(3)
        states[f"sc_sun_v{axis}_m_s"] = 1.0
    outcome = fr.out_of_span_refused(fr.interpolant(states, "sc_sun"), 0.25)
    assert outcome["before"]["refused"] and outcome["after"]["refused"]


def test_held_out_epochs_never_land_on_a_knot() -> None:
    grid = 2461283.5 + np.arange(40) * 0.25
    epochs = fr.held_out_epochs(grid, 20, 50, 1.0 / 1440.0)
    assert len(epochs) == 20
    assert not np.isin(np.round(epochs, 9), np.round(grid, 9)).any()
    assert ((epochs > grid[0]) & (epochs < grid[-1])).all()


def test_a_float32_renderer_needs_the_local_origin() -> None:
    errors = fr.float32_origin_errors(np.array([1.5e11, 1.0e9, 2.0e6]), np.array([[10.0, -3.0, 1.0], [80.0, 2.0, -40.0]]))
    # float32 spacing at 1.5e11 m is 16 km, so absolute coordinates lose the whole offset while local ones keep it
    assert errors["absolute_float32_max_m"] > 10.0
    assert errors["local_float32_max_m"] < 1e-4
    assert errors["absolute_float32_max_m"] > 1e5 * errors["local_float32_max_m"]


def test_the_halving_ladder_stops_at_whole_minutes() -> None:
    assert fr.step_ladder(360, 8) == [360, 180, 90, 45]
    assert fr.step_ladder(360, 3) == [360, 180, 90]


def test_the_mid_grid_error_of_an_exact_polynomial_is_zero() -> None:
    def table(step_days: float) -> pd.DataFrame:
        jd = 2461283.5 + np.arange(0.0, 2.0 + 1e-9, step_days)
        t = (jd - jd[0]) * fr.SECONDS_PER_DAY
        frame = pd.DataFrame({"jd_tdb": jd})
        for axis, rate in zip("xyz", (7.0, -3.0, 0.5), strict=True):
            frame[f"sc_sun_{axis}_m"] = AU + rate * t
            frame[f"sc_sun_v{axis}_m_s"] = rate
        return frame

    errors = fr.interpolant_error_at_mids(table(0.25), table(0.125), "sc_sun")
    assert len(errors) == 8
    assert errors.max() < 1e-3


def test_an_impulsive_event_is_windowed_and_the_rest_scored() -> None:
    mid = 2461283.5 + np.arange(20) * 0.125
    errors = np.full(20, 5.0)
    errors[[6, 7]] = 8000.0
    windows = fr.event_windows(mid, errors, 0.125, 100.0)
    assert len(windows) == 1 and windows[0][2] == 8000.0
    keep = fr.clear_of(mid, 0.25, windows)
    assert not keep[[6, 7]].any() and keep[0] and keep[-1]
    assert errors[keep].max() == 5.0


def test_the_frame_graph_names_every_inspector_node_under_the_target() -> None:
    graph = {"schema": "inspector-frame-graph-v1", "nodes": [{"name": "body", "parent": None, "description": "vehicle body"}, {"name": "camera/Nav", "parent": "body", "description": "mount"}]}
    frames = fr.mission_frames(23.4392794444, ("JWST", "Roman"), graph)
    names = {frame.name: frame for frame in frames}
    assert names["INSPECTOR/body"].parent == "TARGET_BODY" and names["INSPECTOR/camera/Nav"].parent == "INSPECTOR/body"
    assert names["ROMAN_ASSET"].parent == "ROMAN_BODY" and names["ECLIPJ2000_SUN"].parent is None
