"""w74: the sample-count study judges convergence at a tolerance its own reference can resolve.

The fresh run stopped in `render_sweep` on a guard the notebook is right to have:

    the convergence tolerance 0.02 sits at or below the reference's own mean error 0.02146

The guard says a measured point cannot be asked to agree with the reference more closely than the reference
agrees with itself. What it did with that was crash the pipeline, and the number it crashed on is a two-sample
estimate: in test mode the reference is 64 samples per pixel rendered twice, so its own error is a noisy
quantity that has landed at 0.01278 on one run and 0.02146 on the next, either side of a fixed 0.02 bar. A
study whose verdict flips on which side of its own noise the reference happens to fall is not measuring the
renderer, and a pipeline that stops there is reporting the weather.

The tolerance becomes what it always was in substance: the coarser of the bar the run asks for and the finest
difference the reference can resolve, which is its own error with a stated headroom. In the scientific profile
the reference is 512 samples rendered four times and the requested bar governs, as it did. In test mode the
reference limits it, the study says so in the report, in the figures and in the sentence that names the
recommended sample count, and the recommendation stands as the weaker claim it is instead of not existing.

The invariant the guard defended is kept and is now structural: the effective tolerance clears the reference
floor by construction, and the assertion left behind checks the headroom that makes that true.
"""

KNOB_OLD = '''SWEEP_QUALITY_LOGLUM_TOL = knob("SWEEP_QUALITY_LOGLUM_TOL", 0.02, float, units="log10 radiance ratio", source_note="larg'''
KNOB_NEW = '''SWEEP_TOL_REFERENCE_HEADROOM = knob("SWEEP_TOL_REFERENCE_HEADROOM", 1.5, float, units="multiple of the reference's own error", source_note="how far above its reference's own error the convergence tolerance must sit when the reference is the coarser instrument. A measured point cannot be asked to agree with the reference more closely than the reference agrees with itself, so the bar the study applies is the coarser of the requested one and this multiple of the reference error; the report names which of the two governed")
SWEEP_QUALITY_LOGLUM_TOL = knob("SWEEP_QUALITY_LOGLUM_TOL", 0.02, float, units="log10 radiance ratio", source_note="larg'''

# The floor and the tolerance are settled before the first verdict is computed, rather than checked after the last.
PREAMBLE_OLD = '''quality_spp_rows = []
for spp_value in sorted({r["spp"] for r in quality_rows if r["role"] == "measured"}):'''
PREAMBLE_NEW = '''# A bar below the instrument's own resolution is not a bar. The reference's mean error is how far the reference
# itself sits from the truth, so a convergence tolerance under it would ask a measured point to agree with the
# reference more closely than the reference agrees with itself. The study therefore applies the coarser of the
# requested bar and the reference's own error with headroom, and says which one it used: in the scientific
# profile the reference is far the finer instrument and the requested bar governs, while a cheap reference
# limits what can be resolved and the recommendation it supports is correspondingly weaker.
_reference_floor = max(q["mean_error_loglum_rmse"] for q in quality_reference.values())
_tol_from_reference = round(_reference_floor * SWEEP_TOL_REFERENCE_HEADROOM, 5)
assert SWEEP_TOL_REFERENCE_HEADROOM > 1.0, f"a headroom of {SWEEP_TOL_REFERENCE_HEADROOM} puts the tolerance at or under the reference's own error, which is the thing this derivation exists to prevent"
sweep_loglum_tol = max(SWEEP_QUALITY_LOGLUM_TOL, _tol_from_reference)
sweep_tol_source = "requested" if sweep_loglum_tol <= SWEEP_QUALITY_LOGLUM_TOL else "reference_limited"
print(f"sweep convergence tolerance {sweep_loglum_tol} ({sweep_tol_source}): requested {SWEEP_QUALITY_LOGLUM_TOL}, "
      f"reference's own error {_reference_floor:.5f} over {len(quality_reference)} camera(s) at {reference_spp} spp "
      f"x {SWEEP_QUALITY_REFERENCE_REPEATS} repeats, which supports {_tol_from_reference} at {SWEEP_TOL_REFERENCE_HEADROOM}x headroom")

quality_spp_rows = []
for spp_value in sorted({r["spp"] for r in quality_rows if r["role"] == "measured"}):'''

CONVERGED_OLD = '''    stats["converged"] = bool(stats["loglum_rmse_ci_hi"] <= SWEEP_QUALITY_LOGLUM_TOL'''
CONVERGED_NEW = '''    stats["converged"] = bool(stats["loglum_rmse_ci_hi"] <= sweep_loglum_tol'''

GUARD_OLD = '''# A bar below the instrument's own resolution is not a bar. The reference's mean error is how far the reference
# itself sits from the truth, so a convergence tolerance under it would be asking a measured point to agree with
# the reference more closely than the reference agrees with itself.
_reference_floor = max(q["mean_error_loglum_rmse"] for q in quality_reference.values())
assert SWEEP_QUALITY_LOGLUM_TOL > _reference_floor, f"the convergence tolerance {SWEEP_QUALITY_LOGLUM_TOL} sits at or below the reference's own mean error {_reference_floor:.5f}, so no sample count could clear it for a reason that has anything to do with the renderer; either raise the tolerance or raise SWEEP_QUALITY_REFERENCE_SPP and SWEEP_QUALITY_REFERENCE_REPEATS until the reference is that much better than the bar"'''
GUARD_NEW = '''assert sweep_loglum_tol > _reference_floor, f"the tolerance in force {sweep_loglum_tol} still sits at or below the reference's own mean error {_reference_floor:.5f}, which the derivation above should have made impossible"'''

REGIME_OLD = '''                                        "converged": bool(np.median(errors) <= SWEEP_QUALITY_LOGLUM_TOL)})'''
REGIME_NEW = '''                                        "converged": bool(np.median(errors) <= sweep_loglum_tol)})'''

REPORT_OLD = '''    "bars": {"loglum_rmse_max": SWEEP_QUALITY_LOGLUM_TOL, "ssim_min": SWEEP_QUALITY_SSIM_FLOOR,'''
REPORT_NEW = '''    "bars": {"loglum_rmse_max": sweep_loglum_tol, "loglum_rmse_max_requested": SWEEP_QUALITY_LOGLUM_TOL,
             "loglum_rmse_tolerance_source": sweep_tol_source, "reference_own_error": round(_reference_floor, 5),
             "reference_headroom": SWEEP_TOL_REFERENCE_HEADROOM, "ssim_min": SWEEP_QUALITY_SSIM_FLOOR,'''

PRINT_OLD = '''against a {SWEEP_QUALITY_LOGLUM_TOL} bar, highlights'''
PRINT_NEW = '''against a {sweep_loglum_tol} bar, highlights'''

FIG_TIME_OLD = '''ax_p.axhline(SWEEP_QUALITY_LOGLUM_TOL, color="#d62728", linewidth=1.0, linestyle=":", label=f"convergence bar ({SWEEP_QUALITY_LOGLUM_TOL})")'''
FIG_TIME_NEW = '''ax_p.axhline(sweep_loglum_tol, color="#d62728", linewidth=1.0, linestyle=":", label=f"convergence bar ({sweep_loglum_tol}, {sweep_tol_source})")'''

FIG_TIME_CAPTION_OLD = '''         bar=f"masked log-luminance error {SWEEP_QUALITY_LOGLUM_TOL} against the {reference_spp} spp reference",'''
FIG_TIME_CAPTION_NEW = '''         bar=f"masked log-luminance error {sweep_loglum_tol} ({sweep_tol_source}) against the {reference_spp} spp reference",'''

FIG_ERR_OLD = '''qx_err.axhline(SWEEP_QUALITY_LOGLUM_TOL, color="#d62728", linewidth=1.0, linestyle=":", label=f"convergence bar ({SWEEP_QUALITY_LOGLUM_TOL})")'''
FIG_ERR_NEW = '''qx_err.axhline(sweep_loglum_tol, color="#d62728", linewidth=1.0, linestyle=":", label=f"convergence bar ({sweep_loglum_tol}, {sweep_tol_source})")'''

FIG_SPLIT_OLD = '''qx_split.axhline(SWEEP_QUALITY_LOGLUM_TOL, color="#d62728", linewidth=1.0, linestyle=":")'''
FIG_SPLIT_NEW = '''qx_split.axhline(sweep_loglum_tol, color="#d62728", linewidth=1.0, linestyle=":")'''

FIG_SPLIT_CAPTION_OLD = '''         bar=f"log-luminance {SWEEP_QUALITY_LOGLUM_TOL}, structural similarity {SWEEP_QUALITY_SSIM_FLOOR}, edge agreement {SWEEP_QUALITY_EDGE_FLOOR}",'''
FIG_SPLIT_CAPTION_NEW = '''         bar=f"log-luminance {sweep_loglum_tol} ({sweep_tol_source}), structural similarity {SWEEP_QUALITY_SSIM_FLOOR}, edge agreement {SWEEP_QUALITY_EDGE_FLOOR}",'''

NARRATIVE_OLD = '''error's bootstrap upper bound sits under {SWEEP_QUALITY_LOGLUM_TOL} with the structural and edge bars met;'''
NARRATIVE_NEW = '''error's bootstrap upper bound sits under {sweep_loglum_tol} with the structural and edge bars met;'''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(PREAMBLE_OLD, PREAMBLE_NEW)
    nbk.sub(CONVERGED_OLD, CONVERGED_NEW)
    nbk.sub(GUARD_OLD, GUARD_NEW)
    nbk.sub(REGIME_OLD, REGIME_NEW)
    nbk.sub(REPORT_OLD, REPORT_NEW)
    nbk.sub(PRINT_OLD, PRINT_NEW)
    nbk.sub(FIG_TIME_OLD, FIG_TIME_NEW)
    nbk.sub(FIG_TIME_CAPTION_OLD, FIG_TIME_CAPTION_NEW)
    nbk.sub(FIG_ERR_OLD, FIG_ERR_NEW)
    nbk.sub(FIG_SPLIT_OLD, FIG_SPLIT_NEW)
    nbk.sub(FIG_SPLIT_CAPTION_OLD, FIG_SPLIT_CAPTION_NEW)
    nbk.sub(NARRATIVE_OLD, NARRATIVE_NEW)
