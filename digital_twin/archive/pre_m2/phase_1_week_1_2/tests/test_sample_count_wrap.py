"""The per-iteration sample count stays below the build's measured eight-bit wrap.

The measurement these tests hold the notebook to was taken on the shared card through the notebook's own
benchmark script, on its own stage, lighting and camera:

    job 2933   128 -> 2.133s lit   255 -> 4.423s lit   256 -> black   257 -> the cost of one sample   512 -> black
    job 2934     1 -> 0.129s lit     2 -> 0.113s lit   384 -> the cost of 128   640 -> the cost of 128   768 -> black
    job 2935   totals of 128/256/512/768 at 128 per iteration -> all lit, 2.083/4.013/7.864/11.752s

So the effective count is the requested count modulo 256, the field that truncates is the per-iteration count
rather than the total, and holding the per-iteration count at 128 renders every total correctly. What matters most
here is the case that does not crash: a count of 257 renders one sample and comes back lit and distinct, so no
assertion downstream can catch it and only the launch config can prevent it.
"""
from __future__ import annotations

import re

import nbsource


def test_the_wrap_is_a_registered_knob_carrying_its_measurement():
    assert nbsource.knob_default("RENDER_SPP_WRAP") == 256, \
        "the wrap is 256 on this build: 256, 512 and 768 each return a frame with every pixel zero, while 384 and 640 cost what 128 costs"
    _, node = nbsource.knob_call("RENDER_SPP_WRAP")
    note = next((kw.value.value for kw in node.keywords if kw.arg == "source_note"), "")
    for measured in ("modulo", "zero", "384", "640", "257"):
        assert measured in note, \
            f"the wrap's note does not cite {measured!r}; a number this consequential has to carry the measurement that fixed it, not a claim"


def test_the_per_iteration_count_sits_below_the_wrap():
    ceiling = nbsource.knob_default("RENDER_SAMPLES_PER_ITERATION")
    wrap = nbsource.knob_default("RENDER_SPP_WRAP")
    assert isinstance(ceiling, int) and 0 < ceiling < wrap, \
        f"the per-iteration count is {ceiling} against a wrap at {wrap}; at or above the wrap every launch renders black"
    assert ceiling == 128, \
        "128 is the count job 2935 measured every total correct at, and the count the reviewed run 20260809T191423Z rendered its lit 512-sample reference with"


def test_the_relation_between_the_two_is_asserted_rather_than_assumed():
    _, source = nbsource.cell_containing("RENDER_SAMPLES_PER_ITERATION = knob(")
    assert re.search(r"assert RENDER_SAMPLES_PER_ITERATION < RENDER_SPP_WRAP", source), \
        "both are knobs, so a configuration could put the per-iteration count above the wrap; the notebook has to refuse that rather than render black frames under it"


def test_the_contract_carries_the_ceiling_into_the_container():
    _, source = nbsource.cell_containing('"report_prefix": KIT_REPORT_PREFIX,')
    assert '"samples_per_iteration": int(RENDER_SAMPLES_PER_ITERATION)' in source, \
        "the launch config is written before any stage is open, so the ceiling has to reach the container in the contract rather than in each step's spec"
    assert '"spp_wrap": int(RENDER_SPP_WRAP)' in source, \
        "the contained side asserts the ceiling is below the wrap, so it needs the wrap too"


def test_the_one_launch_path_holds_every_launch_to_the_ceiling():
    _, source = nbsource.embedded_script("KIT_APP_SCRIPT")
    assert 'launch["samples_per_pixel_per_frame"] = min(spp_requested, spp_ceiling)' in source, \
        "every contained step starts through kit_app.start, so one clamp there covers all six launch sites; a per-site fix would leave the next site to be added unguarded"
    assert re.search(r"assert spp_ceiling < spp_wrap", source), \
        "the contained side has to refuse a contract that would have it render black frames, rather than trusting the notebook that wrote it"


def test_every_launch_records_both_counts():
    _, source = nbsource.embedded_script("KIT_APP_SCRIPT")
    for field in ('"samples_per_iteration_requested": spp_requested',
                  '"samples_per_iteration": launch["samples_per_pixel_per_frame"]',
                  '"spp_wrap": spp_wrap'):
        assert field in source, \
            f"the launch report carries no {field}; a frame's sample count has to be readable back to the launch that produced it, not inferred from the spec that asked for it"


def test_no_launch_site_derives_its_per_iteration_count_from_the_largest_rung():
    """The derivation that broke the ladder: max(spp_list) grew to 256 when the 256 rung was added."""
    _, source = nbsource.embedded_script("SWEEP_SCRIPT")
    offenders = re.findall(r'"samples_per_pixel_per_frame":\s*max\([^)]*\)', source)
    assert not offenders, (
        f"the benchmark still starts its application at {offenders}, which is how adding a 256-sample rung turned "
        "that rung into a black frame: the ladder raised its own per-iteration count past the wrap. The clamp in "
        "kit_app.start covers it, but a derivation that reaches the wrap should not survive in the script either")


def test_the_counts_the_run_actually_asks_for_are_reachable():
    """Every configured sample count has to be renderable once the per-iteration count is held down."""
    ceiling = nbsource.knob_default("RENDER_SAMPLES_PER_ITERATION")
    wrap = nbsource.knob_default("RENDER_SPP_WRAP")
    configured = {
        "HERO_SPP": nbsource.knob_default("HERO_SPP"),
        "RENDER_SPP": nbsource.knob_default("RENDER_SPP"),
        "SWEEP_QUALITY_REFERENCE_SPP": nbsource.knob_default("SWEEP_QUALITY_REFERENCE_SPP"),
    }
    for name, value in configured.items():
        total = value["full"] if isinstance(value, dict) else value
        total = int(re.sub(r"[^0-9]", "", str(total).split(",")[0]) or 0)
        assert total % wrap != 0 or ceiling < wrap, (
            f"{name} is {total}, a multiple of the wrap, and would render black if it were ever the per-iteration "
            f"count; it is only safe because the per-iteration count is held at {ceiling}")


def test_the_ladder_keeps_the_rung_the_wrap_used_to_eat():
    """The remedy is the launch config, not a shorter ladder: 256 is a preset the run ships frames from."""
    ladder = nbsource.knob_default("SWEEP_SPP_LIST")
    text = ladder if isinstance(ladder, str) else str(ladder)
    assert "256" in text, (
        "the 256 rung is still on the ladder. HERO_SPP renders at 256, so it has to be a measured point rather "
        "than an interpolation, and job 2935 measured it correct at 4.013s once the per-iteration count stopped "
        "being derived from it")
