"""The convergence bar of the sample-count study, and the reference it is read against.

Two consecutive fresh runs measured the reference's own error at 0.01278 and 0.02146 against a fixed 0.02 bar.
The first passed; the second stopped the pipeline on the guard that says a measured point cannot be asked to
agree with the reference more closely than the reference agrees with itself. Both numbers are two-sample
estimates from a 64 spp reference rendered twice, which is what the test profile buys, so the verdict was
turning on which side of its own noise the reference happened to land.
"""
from __future__ import annotations

import pytest

import nbsource

# The reference's own error, measured on two consecutive fresh runs of the test profile.
REFERENCE_ERROR_BY_RUN = {"20260809T160250Z_test": 0.01278, "20260809T164724Z_test": 0.02146}
# What a scientific-profile reference costs and delivers: 512 spp rendered four times, far finer than the bar.
SCIENTIFIC_REFERENCE_ERROR = 0.003


def derive(reference_errors, requested_tol=None, headroom=None, band_errors=None):
    """Run the notebook's own derivation on a given set of reference errors.

    The derivation now produces three tolerances rather than one: the pooled bar and the two band bars,
    each the coarser of what was requested and what the reference can resolve in that population. The
    band reference errors default to the pooled one, which keeps every pooled assertion in this module
    reading the quantity it was written for.
    """
    _, cell = nbsource.cell_containing("_reference_floor = max(")
    start = cell.index("_reference_floor = max(")
    block = cell[start:cell.index("\nquality_spp_rows = []", start)]
    highlight_errors, shadow_errors = band_errors or (reference_errors, reference_errors)
    env = {"quality_reference": {f"held_out_{i}": {"mean_error_loglum_rmse": e,
                                                   "mean_error_highlight_rmse": highlight_errors[i],
                                                   "mean_error_shadow_rmse": shadow_errors[i]}
                                 for i, e in enumerate(reference_errors)},
           "SWEEP_QUALITY_LOGLUM_TOL": nbsource.knob_default("SWEEP_QUALITY_LOGLUM_TOL") if requested_tol is None else requested_tol,
           "SWEEP_QUALITY_HIGHLIGHT_TOL": nbsource.knob_default("SWEEP_QUALITY_HIGHLIGHT_TOL"),
           "SWEEP_QUALITY_SHADOW_TOL": nbsource.knob_default("SWEEP_QUALITY_SHADOW_TOL"),
           "SWEEP_TOL_REFERENCE_HEADROOM": nbsource.knob_default("SWEEP_TOL_REFERENCE_HEADROOM") if headroom is None else headroom,
           "SWEEP_QUALITY_REFERENCE_REPEATS": 2, "reference_spp": 64}
    exec(block, env)
    return env


def test_the_two_runs_really_did_straddle_the_bar():
    """The reconstruction: same code, same profile, same asset, opposite verdicts."""
    bar = nbsource.knob_default("SWEEP_QUALITY_LOGLUM_TOL")
    errors = sorted(REFERENCE_ERROR_BY_RUN.values())
    assert errors[0] < bar < errors[-1], \
        "the recorded reference errors no longer sit either side of the bar, so this module describes nothing"
    assert errors[-1] / errors[0] > 1.5, "the reference error is stable across runs, which would make this a real finding"


def test_a_coarse_reference_widens_the_bar_and_says_so():
    env = derive([REFERENCE_ERROR_BY_RUN["20260809T164724Z_test"]])
    headroom = nbsource.knob_default("SWEEP_TOL_REFERENCE_HEADROOM")
    assert env["sweep_tol_source"] == "reference_limited"
    assert env["sweep_loglum_tol"] == pytest.approx(0.02146 * headroom, abs=1e-5)
    assert env["sweep_loglum_tol"] > env["_reference_floor"], "the bar in force is still under the reference's own error"


def test_a_fine_reference_leaves_the_requested_bar_in_force():
    """Which is the scientific profile, where the reference is the finer instrument by an order of magnitude."""
    env = derive([SCIENTIFIC_REFERENCE_ERROR])
    assert env["sweep_tol_source"] == "requested"
    assert env["sweep_loglum_tol"] == nbsource.knob_default("SWEEP_QUALITY_LOGLUM_TOL")


def test_the_bar_follows_the_worst_camera_rather_than_the_average_of_them():
    env = derive([0.004, 0.03])
    assert env["_reference_floor"] == 0.03, "a camera whose reference is coarse is covered by one that is fine"


def test_the_run_that_passed_would_still_have_passed():
    env = derive([REFERENCE_ERROR_BY_RUN["20260809T160250Z_test"]])
    assert env["sweep_loglum_tol"] == nbsource.knob_default("SWEEP_QUALITY_LOGLUM_TOL"), \
        "the earlier run's bar moves, which would make the two runs incomparable for a reason of our making"
    assert env["sweep_tol_source"] == "requested"
    # That reference supports 0.01917, just under the requested bar: the two runs sat either side of the point
    # where the reference stops being the finer instrument, which is why one of them stopped the pipeline.
    assert env["_tol_from_reference"] == pytest.approx(0.01917, abs=1e-5)


def test_a_headroom_that_does_not_clear_the_reference_is_refused():
    with pytest.raises(AssertionError, match="headroom"):
        derive([0.03], requested_tol=0.001, headroom=1.0)


def test_the_verdicts_and_the_record_use_the_bar_that_was_applied():
    _, cell = nbsource.cell_containing("_reference_floor = max(")
    assert '"pooled_loglum": bool(stats["loglum_rmse_ci_hi"] <= sweep_loglum_tol)' in cell, \
        "the per-sample-count verdict is read against the requested bar rather than the applied one"
    assert 'stats["converged"] = bool(not stats["failed_gates"])' in cell, \
        "the verdict no longer follows from the gates it records, so a row could say converged while naming a gate it failed"
    assert '"converged": bool(np.median(errors) <= sweep_loglum_tol)' in cell, \
        "the per-regime verdict is read against the requested bar rather than the applied one"
    for field in ('"loglum_rmse_max": sweep_loglum_tol', '"loglum_rmse_max_requested": SWEEP_QUALITY_LOGLUM_TOL',
                  '"loglum_rmse_tolerance_source": sweep_tol_source', '"reference_own_error"'):
        assert field in cell, f"the persisted report does not carry {field}, so a reader cannot tell which bar was applied"


def test_the_figures_name_the_bar_they_draw():
    _, cell = nbsource.cell_containing("qx_err.axhline(_reference_floor")
    assert cell.count("axhline(sweep_loglum_tol") == 3, \
        "a convergence line is still drawn at the requested bar while the verdict uses another"
    assert "{sweep_tol_source}" in cell, "the figures draw the applied bar without saying it was the applied one"
