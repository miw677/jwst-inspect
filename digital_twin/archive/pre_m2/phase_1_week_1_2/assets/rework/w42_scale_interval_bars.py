#!/usr/bin/env python3
"""W42: the landmark residual figure drew a rounded centre against exactly recomputed endpoints.

The scale and ephemeris step died in matplotlib with `'xerr' must not contain negative values`. The bar chart
of per-landmark residuals draws each landmark's residual at the best-fit metersPerUnit and carries the fit's
confidence interval onto it as an error bar, with the two offsets computed as

    lower = residual_at_best_fit x 100 - residual_percent_at(row, mpu_ci_lo)
    upper = residual_percent_at(row, mpu_ci_hi) - residual_at_best_fit x 100

Both are non-negative when the three quantities come from the same function, and the interval does bracket the
point estimate here: 0.994634 to 0.998473 around a best fit of 0.998465. But the centre does not come from the
same function. `residual_at_best_fit` is stored rounded to four decimal places of a fraction, which is a
hundredth of a percentage point, while `residual_percent_at` recomputes from unrounded measurements. The
interval is narrow at the top: the distance from the best fit to the upper endpoint is 0.0008 of a percentage
point, twelve times smaller than the rounding granularity of the value it is measured from. So for the several
landmarks whose residual rounds to zero, the drawn centre sat above the recomputed upper endpoint and the
offset came out negative.

The measurement was never wrong and the figure was never going to be visibly wrong either — these are
differences of a thousandth of a percentage point on an axis spanning tenths. What was wrong is that a rounded
number was doing arithmetic with unrounded ones. The centre and both endpoints are now one function evaluated
at three values of metersPerUnit, so they agree by construction and the rounded field is only what it was for:
a number to read in a table.

The endpoints are also ordered rather than assumed. A percentile bootstrap interval is not obliged to contain
the point estimate it surrounds, and this one is built from a cluster resample that produced three distinct
family draws from two families, which the report already calls a coarse interval. If such an interval ever
falls to one side of the fit, the figure should show that, which is a fact about the estimator worth seeing,
rather than crash the run three-quarters of the way through. The figure's sidecar records whether the interval
bracketed the fit, so the case is visible in the data behind the figure and not only in its pixels.
"""

# Centre and endpoints from one function, and endpoints ordered rather than assumed to straddle the centre.
BARH_OLD = '''ax_res.barh(positions, [r["residual_at_best_fit"] * 100 for r in plot_rows],
            color=[role_colour[r["role"]] if r["admissible_for_scale"] else "#d62728" for r in plot_rows],
            xerr=[[r["residual_at_best_fit"] * 100 - residual_percent_at(r, mpu_ci_lo) for r in plot_rows],
                  [residual_percent_at(r, mpu_ci_hi) - r["residual_at_best_fit"] * 100 for r in plot_rows]],
            error_kw={"ecolor": "#333333", "elinewidth": 0.9, "capsize": 2})'''

BARH_NEW = '''# The bar and its interval are the same function at three values of metersPerUnit. Reading the centre from
# the stored residual instead put a number rounded to a hundredth of a percentage point against endpoints
# recomputed exactly, and the upper endpoint here is eight ten-thousandths of a point away from the fit, so
# every landmark whose residual rounded to zero produced a negative error bar and matplotlib refused it.
residual_centres = [residual_percent_at(r, best_fit_mpu) for r in plot_rows]
residual_bounds = [sorted((residual_percent_at(r, mpu_ci_lo), residual_percent_at(r, mpu_ci_hi))) for r in plot_rows]
scale_interval_brackets_fit = all(lo <= c <= hi for c, (lo, hi) in zip(residual_centres, residual_bounds))
ax_res.barh(positions, residual_centres,
            color=[role_colour[r["role"]] if r["admissible_for_scale"] else "#d62728" for r in plot_rows],
            xerr=[[max(c - lo, 0.0) for c, (lo, _) in zip(residual_centres, residual_bounds)],
                  [max(hi - c, 0.0) for c, (_, hi) in zip(residual_centres, residual_bounds)]],
            error_kw={"ecolor": "#333333", "elinewidth": 0.9, "capsize": 2})
if not scale_interval_brackets_fit:
    ax_res.annotate("the interval does not bracket the best fit on every landmark; see the sidecar",
                    (0.5, -0.16), xycoords="axes fraction", ha="center", fontsize=FONT_SMALL, color="#d62728")'''

SIDECAR_OLD = '''                                           "bootstrap": {"resamples": int(SCALE_BOOTSTRAP_B), "distinct_family_draws": scale_bootstrap_family_draws,
                                                         "ci": [mpu_ci_lo, mpu_ci_hi], "leave_one_family_out": scale_leave_one_out}},'''

SIDECAR_NEW = '''                                           "bootstrap": {"resamples": int(SCALE_BOOTSTRAP_B), "distinct_family_draws": scale_bootstrap_family_draws,
                                                         "ci": [mpu_ci_lo, mpu_ci_hi], "leave_one_family_out": scale_leave_one_out,
                                                         "interval_brackets_the_fit": bool(scale_interval_brackets_fit),
                                                         "interval_note": "each landmark's error bar is its own residual evaluated at the two ends of the metersPerUnit interval, so the bar and its interval come from one function; a percentile interval need not contain the point estimate it surrounds, and interval_brackets_the_fit says whether this one did"}},'''


def apply(nbk):
    nbk.sub(BARH_OLD, BARH_NEW)
    nbk.sub(SIDECAR_OLD, SIDECAR_NEW)
