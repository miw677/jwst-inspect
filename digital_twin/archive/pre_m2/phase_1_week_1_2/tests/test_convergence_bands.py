"""The rebuilt convergence instrument: two bands, a declared denoiser, and a pilot that can say no.

The previous revision's study returned no recommended sample count and could not say why, because one
pooled bar was asked to decide over two populations an order of magnitude apart, a spatial denoiser ran
on every frame without appearing in the design record, and the reference came out of a single process.
The measurements that motivated each change are quoted here as constants so a future edit that undoes
one of them fails against the number that justified it rather than against an opinion.
"""
from __future__ import annotations

import ast

import pytest

import nbsource

# Measured in runs/20260809T191423Z_full_scientific at 128 spp: the pooled bar was a shadow-band verdict.
MEASURED_AT_128 = {"pooled": 0.09451, "highlight": 0.02109, "shadow": 0.16133}
# The reference repeats on held_out_b, all four from block 0, one of them nearly four times its siblings.
BLOCK_ZERO_REPEATS = [0.01752, 0.02487, 0.04802, 0.01326]


def full_mode_default(name: str) -> str:
    """The scientific-profile default of a knob whose default is a moded(full, test) pair."""
    raw = nbsource.knob_default(name)
    if isinstance(raw, str) and raw.startswith("moded("):
        return ast.literal_eval(ast.parse(raw, mode="eval").body.args[0])
    return raw


def spp_list(name: str) -> list[int]:
    return [int(x) for x in str(full_mode_default(name)).split(",") if x.strip()]


def sweep_script() -> str:
    return nbsource.embedded_script("SWEEP_SCRIPT")[1]


def quality_cell() -> str:
    return nbsource.cell_containing("_reference_floor = max(")[1]


def pilot_cell() -> str:
    return nbsource.cell_containing("LOD_PILOT_PREAMBLE = ")[1]


# --------------------------------------------------------------------------- the two bands
def test_the_bands_are_gated_separately_and_the_shadow_bar_is_the_looser_one():
    highlight = nbsource.knob_default("SWEEP_QUALITY_HIGHLIGHT_TOL")
    shadow = nbsource.knob_default("SWEEP_QUALITY_SHADOW_TOL")
    assert shadow > highlight, \
        "the shadow bar is not looser than the highlight bar, which reinstates the pooled verdict the split replaced"
    assert highlight <= MEASURED_AT_128["highlight"] * 1.5, \
        "the highlight bar has been loosened past the band it was set to discriminate in"
    assert shadow < MEASURED_AT_128["shadow"], \
        "the shadow bar now sits above the measured shadow error, so the band would pass without converging"


def test_the_measured_error_that_motivated_the_split_still_would_not_pass_pooled():
    """If the two bands ever stop being different populations, one bar would be the right instrument."""
    assert MEASURED_AT_128["shadow"] / MEASURED_AT_128["highlight"] > 5, \
        "the bands are within a factor of five of each other, and a single pooled bar would be defensible again"


def test_each_band_derives_its_bar_from_what_the_reference_can_resolve_in_that_band():
    cell = quality_cell()
    assert 'sweep_band_tolerances = {"highlight": _band_tolerance(SWEEP_QUALITY_HIGHLIGHT_TOL, "mean_error_highlight_rmse"' in cell
    assert '"shadow": _band_tolerance(SWEEP_QUALITY_SHADOW_TOL, "mean_error_shadow_rmse"' in cell
    assert 'tolerance = max(requested, supported)' in cell, \
        "a band bar can now be finer than the reference that is read against it, which is the guard the pooled bar already carries"


def test_the_reference_measures_its_own_error_inside_each_band():
    cell = quality_cell()
    for key in ("self_error_highlight_rmse", "self_error_shadow_rmse",
                "mean_error_highlight_rmse", "mean_error_shadow_rmse"):
        assert f'"{key}"' in cell, f"the reference does not report {key}, so the band bar has nothing to be derived from"


def test_the_band_masks_are_cut_once_from_the_reference_rather_than_per_frame():
    cell = quality_cell()
    assert '"_hi": band_hi, "_lo": band_lo' in cell, "the band memberships are not carried on the reference"
    assert 'hi, lo = reference["_hi"], reference["_lo"]' in cell, \
        "the scoring loop recuts the bands per frame, which spends a percentile pass per frame and lets the two definitions drift"


def test_a_row_records_which_gates_it_failed():
    cell = quality_cell()
    assert 'stats["failed_gates"] = sorted(' in cell, \
        "a row says only that it did not converge, which is the thing the last run could not explain"
    for gate in ("pooled_loglum", "highlight", "shadow", "ssim", "edge_agreement"):
        assert f'"{gate}"' in cell, f"the {gate} gate is not named in the record"


def test_the_highlight_band_carries_its_own_recommendation():
    cell = quality_cell()
    assert 'recommended_highlight_spp = min(highlight_converged_spp) if highlight_converged_spp else None' in cell, \
        "the band this phase reads its appearance conclusions off has no recommendation of its own"


# --------------------------------------------------------------------------- the denoiser
def test_the_denoiser_is_declared_in_the_design_record():
    cell = quality_cell()
    assert 'f"OptiX denoiser {\'on\' if SWEEP_DENOISER else \'off\'} at /rtx/pathtracing/optixDenoiser/enabled"' in cell, \
        "the denoiser is held constant across every setting and does not appear in fixed_across_settings"


def test_the_denoiser_setting_is_named_once_and_read_back():
    script = sweep_script()
    assert script.count('DENOISER_SETTING = "/rtx/pathtracing/optixDenoiser/enabled"') == 1, \
        "the setting path is written more than once, so an arm could set one string and read another"
    assert "landed == bool(enabled)" in script, \
        "the denoiser is set without being read back, so an arm named denoiser-off could be a second denoiser-on arm"


def test_the_denoiser_is_applied_after_the_sample_count_recipe():
    """set_render_pathtraced rewrites the pathtracing branch, so an earlier toggle would be overwritten."""
    script = sweep_script()
    assert script.index("def apply_spp(spp):") < script.index("def apply_denoiser(enabled):"), \
        "apply_denoiser is defined before apply_spp, which reads as though the ordering does not matter"
    loop = script[script.index("for spp, repeats, role, denoiser_on in quality_points:"):]
    assert loop.index("place_camera(") < loop.index("apply_denoiser(denoiser_on"), \
        "the denoiser is toggled before the frame is set up rather than immediately before it is rendered"


def test_the_off_arm_runs_at_a_matched_point_and_at_the_reference_count():
    off_spp = spp_list("SWEEP_DENOISER_OFF_SPP")
    ladder = spp_list("SWEEP_SPP_LIST")
    reference_spp = full_mode_default("SWEEP_QUALITY_REFERENCE_SPP")
    assert any(s in ladder for s in off_spp), \
        "no denoiser-off sample count is on the measured ladder, so the arms cannot be compared at a matched point"
    assert reference_spp in off_spp, \
        "the off arm does not run at the reference count, so the two noise floors cannot be compared like for like"


def test_the_off_arm_frames_are_scored_and_the_noise_floors_compared():
    cell = quality_cell()
    assert '_off_rows = [r for r in quality_rows if not r["denoiser"]]' in cell
    assert '"suppression_factor"' in cell, \
        "the arm reports the two noise floors without reporting how much the filter suppresses"
    assert '"off_over_on"' in cell, "the matched-point comparison does not report the ratio it exists to measure"


def test_the_error_exponent_is_reported_rather_than_described():
    cell = quality_cell()
    assert "sweep_error_exponent = (round(float(np.polyfit(" in cell, \
        "the exponent the whole redesign turns on is not measured in the notebook"


# --------------------------------------------------------------------------- reference provenance
def test_the_reference_is_rendered_by_more_than_one_process():
    blocks = full_mode_default("SWEEP_REFERENCE_BLOCKS")
    assert blocks >= 3, \
        f"the reference comes from {blocks} block(s); the divergent repeat {max(BLOCK_ZERO_REPEATS)} could not be attributed at one"
    assert 'if block < int(spec["reference_blocks"]):' in sweep_script(), \
        "the script still gates the reference on a single block index"


def test_every_block_records_the_seed_it_set():
    script = sweep_script()
    assert 'block_seed = int(spec["seed"]) + block * 1009' in script, "blocks no longer derive distinct seeds"
    assert "rep.set_global_seed(block_seed)" in script, "the derived seed is not the one the generator is set to"
    assert '"block_seed": block_seed' in script, "the seed is set but not recorded, so a divergent repeat is still unattributable"
    assert '"per_repeat_seed"' in quality_cell(), "the reference does not carry the seeds of its own repeats"


def test_the_hero_sample_count_is_on_the_ladder():
    ladder = spp_list("SWEEP_SPP_LIST")
    assert full_mode_default("HERO_SPP") in ladder, \
        "the preset the run ships frames from is not scored, so its quality is an interpolation between two measured points"
    assert 1024 not in ladder, \
        "1024 is on the ladder; the measured exponent says it cannot change a verdict and it costs more than the rest combined"


# --------------------------------------------------------------------------- the pilot
def test_the_pilot_composes_its_renderer_from_the_benchmark_rather_than_restating_it():
    cell = pilot_cell()
    assert "def sweep_fragment(first_line, stop_line, indent=0):" in cell, \
        "the pilot script no longer slices the benchmark's setup, so the two can drift into different renderers"
    for marker in ("#<<<SWEEP_RENDER_SETTINGS>>>", "#<<<SWEEP_QUALITY_PRODUCT>>>", "#<<<SWEEP_STAGE_SETUP>>>"):
        assert marker in cell, f"the pilot preamble has no {marker} slot"


@pytest.mark.parametrize("first_line,stop_line", [
    ('DENOISER_SETTING = "/rtx/pathtracing/optixDenoiser/enabled"', "def fixed_view_render(az_deg):"),
    ("def make_quality_product():", "quality_points = ["),
    ("def aim_light(light_prim, travel_dir):", 'apply_denoiser(int(spec["denoiser"]))'),
])
def test_every_fragment_boundary_still_exists_in_the_benchmark(first_line, stop_line):
    """The slices are taken by line, so a boundary that moves has to fail here and not in a Slurm job."""
    script = sweep_script()
    start = script.find(first_line)
    assert start >= 0, f"the benchmark no longer contains the opening line {first_line!r}"
    assert script.find(stop_line, start + len(first_line)) > start, \
        f"the benchmark no longer contains {stop_line!r} after {first_line!r}, so the fragment has no end"


def test_the_pilot_composed_script_compiles():
    """The whole point of composing rather than restating is that the result is still a program."""
    preamble = nbsource.embedded_script("LOD_PILOT_PREAMBLE")[1]
    main = nbsource.embedded_script("LOD_PILOT_MAIN")[1]
    script = sweep_script()

    def fragment(first_line, stop_line, indent=0):
        start = script.index(first_line)
        stop = script.index(stop_line, start + len(first_line))
        body = script[start:stop].rstrip() + "\n"
        return "".join((" " * indent + line if line.strip() else line) for line in body.splitlines(keepends=True))

    composed = preamble.replace(
        "#<<<SWEEP_RENDER_SETTINGS>>>", fragment('DENOISER_SETTING = "/rtx/pathtracing/optixDenoiser/enabled"', "def fixed_view_render(az_deg):")
    ).replace(
        "#<<<SWEEP_QUALITY_PRODUCT>>>", fragment("def make_quality_product():", "quality_points = [")
    ).replace(
        "    #<<<SWEEP_STAGE_SETUP>>>", fragment("def aim_light(light_prim, travel_dir):", 'apply_denoiser(int(spec["denoiser"]))', indent=4)
    ) + main
    compile(composed, "lod_pilot.py", "exec")
    assert "def build_arm(stage_path):" in composed
    assert composed.count("def place_camera(") == 1, \
        "the framing solve is not inside build_arm, so the second arm would be rendered from the first arm's camera"
    assert "#<<<" not in composed, "a fragment slot was left unfilled and would reach the container as a comment"


def test_the_pilot_compares_the_difference_against_the_noise_and_not_against_zero():
    cell = pilot_cell()
    assert '"detection_ratio": round(_between / max(_noise, 1e-9), 2)' in cell, \
        "the pilot reports a difference without dividing it by the noise it has to clear"
    assert '_between >= float(SWEEP_LOD_PILOT_DETECT_RATIO) * _noise' in cell, \
        "the pilot's verdict is not read against the repeat noise, which is the whole measurement"
    assert full_mode_default("SWEEP_LOD_PILOT_DETECT_RATIO") >= 2.0, \
        "a detection bar this low would be overturned by a doubling of the noise estimate"


def test_the_pilot_renders_both_arms_in_one_process():
    """Two processes would fold between-launch variation into the between-arm difference and inflate it."""
    main = nbsource.embedded_script("LOD_PILOT_MAIN")[1]
    assert 'for arm in spec["arms"]:' in main and "build_arm(arm[\"stage_path\"])" in main, \
        "the arms are no longer both rendered by the pilot process"
    assert "sim.close()" in main and main.count("kit_app.start") == 0, \
        "the pilot main body starts a second application, so the arms would not share a process"


def test_a_null_pilot_is_reported_as_the_answer_it_is():
    cell = pilot_cell()
    assert "G1-17 needs a lower-noise instrument before it starts" in cell, \
        "an unresolvable pilot no longer reads as a result, and a null result that reads as a failure gets discarded"


def test_the_candidate_is_named_by_its_triangle_budget_and_checked_against_it():
    cell = pilot_cell()
    assert "abs(_achieved - float(SWEEP_LOD_PILOT_KEEP_RATIO)) <= float(SWEEP_LOD_PILOT_RATIO_TOL)" in cell, \
        "the achieved level of detail is not checked against the requested one"
    ratio = full_mode_default("SWEEP_LOD_PILOT_KEEP_RATIO")
    assert 0.2 <= ratio <= 0.8, \
        f"a candidate keeping {ratio:.0%} of the triangles is either indistinguishable from the source or a different asset"


def test_the_pilot_sample_count_is_on_the_ladder():
    ladder = spp_list("SWEEP_SPP_LIST")
    assert full_mode_default("SWEEP_LOD_PILOT_SPP") in ladder, \
        "the pilot renders at a sample count the convergence study does not measure, so its noise floor has nothing to be read against"
