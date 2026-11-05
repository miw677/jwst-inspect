"""The per-iteration sample count is held below the build's eight-bit wrap, so a sample count means what it says.

The blocked benchmark failed with three blocks requested and none delivered. Inside the container the 256-sample
rung had returned nineteen of twenty frames identical, at 0.13s each, from a camera advancing 1.5 degrees a frame,
while the rungs below it scaled as path tracing should: 16 at 0.102s, 32 at 0.362, 64 at 0.647, 128 at 1.264. A
step that returns the same pixels from a moved camera did not render, so the step's own distinctness assertion
refused the point rather than reporting it.

Three batch experiments on the shared card measured what the renderer does with a requested count, on this run's
own stage, lighting and camera, through this run's own sweep_bench.py:

    job 2933   128 -> 2.133s lit      255 -> 4.423s lit      256 -> 0.146s every pixel zero
               257 -> 0.260s lit, which is the cost of one sample, not of 257
               512 -> 0.200s every pixel zero
    job 2934     1 -> 0.129s lit        2 -> 0.113s lit      384 -> 2.268s lit, the cost of 128
               640 -> 2.545s lit, the cost of 128            768 -> 0.237s every pixel zero

The effective count is the requested count modulo 256. A multiple of 256 asks for no samples and the annotator
returns a black frame; 257 asks for one. This is the mechanism behind the empty-frame trap this notebook recorded
as a symptom two revisions ago, and it is not reported as an error anywhere: the settings readback in apply_spp
accepts 256 happily, because /rtx/pathtracing/totalSpp does hold 256. The truncation is further down.

Which counter truncates is settled by the reviewed run. Run 20260809T191423Z swept [16,32,64,128], so it started
the application at 128 samples per frame, and its 512-sample quality reference came back lit at linear_mean 0.219.
A total of 512 is therefore correct when it is reached as four iterations of 128. The eight-bit field is the
per-iteration count, which sweep_bench.py derived as max(spp_list). Adding the 256 rung raised that derivation
from 128 to 256 and the rung then rendered in a single wrapped iteration: the ladder broke itself by growing.

Job 2935 confirms the remedy directly. Holding samples_per_pixel_per_frame at 128 and sweeping totals of
128/256/512/768 rendered all four, lit and distinct, at 2.083, 4.013, 7.864 and 11.752s, which is 1.00, 0.96,
0.94 and 0.94 times what a linear total predicts. So the fix is not to drop the rung. It is to stop deriving the
per-iteration count from the largest rung.

Two knobs are registered and the ceiling travels into the container in the Kit contract, because the launch
config is written before any stage is open and there is no later opportunity to correct it. kit_app.start is
where it lands: every contained step in this notebook starts there, so one clamp covers the six launch sites,
five of which could reach 256 through their own spec. All six set the total after startup through
set_render_pathtraced, so lowering the per-iteration count lowers no total.

What this repairs beyond the crash is quieter and worse. A count of 256 fails loudly, because identical black
frames trip the distinctness assertion. A count of 257 renders one sample, comes back lit, comes back distinct,
and satisfies every check this notebook has while the record says 257. HERO_SPP is 256 and the presentation
frames it renders have never been produced; SWEEP_QUALITY_REFERENCE_SPP is 512, so in the failing run's
configuration every measured point of the convergence study would have been scored against a black reference and
the ladder would have reported a result.
"""
from __future__ import annotations

from nbedit import Notebook

RENDER_KNOBS = 'RENDER_SPP = knob("RENDER_SPP", moded(128, 16), int)'
KIT_APP_CELL = "def start(config, tag, require_extra=(), optional_extra=()):"
CONTRACT_CELL = '"report_prefix": KIT_REPORT_PREFIX,'


def _the_wrap_and_the_ceiling_are_registered(nb: Notebook) -> None:
    nb.sub(
        RENDER_KNOBS + "\n",
        RENDER_KNOBS + "\n"
        'RENDER_SPP_WRAP = knob("RENDER_SPP_WRAP", 256, int, units="samples per pixel", '
        'source_note="the modulus of this build\'s per-iteration sample counter, measured rather than documented. '
        "Requests of 256, 512 and 768 return a frame with every pixel exactly zero in 0.15 to 0.24s; 384 and 640 "
        "each cost what 128 costs; 257 costs what 1 costs. The effective count is the requested count modulo this "
        "number, so a multiple of it asks for no samples at all. Measured on the shared card in jobs 2933 and 2934 "
        'through this notebook\'s own benchmark script, on this notebook\'s own stage and lighting")\n'
        'RENDER_SAMPLES_PER_ITERATION = knob("RENDER_SAMPLES_PER_ITERATION", 128, int, units="samples per pixel per iteration", '
        'valid="<RENDER_SPP_WRAP", '
        'source_note="samples every contained launch accumulates per iteration, which is what the launch config sets and '
        "what the eight-bit field above truncates. Held below the wrap so no total can be reached by a wrapped "
        "iteration: the benchmark used to derive this from the largest rung of its own ladder, which is how adding a "
        "256-sample rung turned that rung into a black frame. Totals above it are reached by repeating it, measured in "
        'job 2935 at 128, 256, 512 and 768 for 2.083, 4.013, 7.864 and 11.752s, within six percent of linear")\n'
        "# The ceiling only means anything below the wrap, and both are knobs, so the relation is asserted rather than\n"
        "# assumed: a run configured with a per-iteration count at or above the wrap would render black frames and\n"
        "# report the sample count it asked for.\n"
        "assert RENDER_SAMPLES_PER_ITERATION < RENDER_SPP_WRAP, (\n"
        '    f"RENDER_SAMPLES_PER_ITERATION is {RENDER_SAMPLES_PER_ITERATION} against a measured wrap at "\n'
        '    f"{RENDER_SPP_WRAP}: a launch started at or above the wrap accumulates "\n'
        '    f"{RENDER_SAMPLES_PER_ITERATION % RENDER_SPP_WRAP} sample(s) per iteration and returns a frame this "\n'
        '    "notebook would time and measure as though it carried the count it asked for")\n',
        cell=RENDER_KNOBS,
    )


def _the_contract_carries_the_ceiling_into_the_container(nb: Notebook) -> None:
    nb.sub(
        '    "report_prefix": KIT_REPORT_PREFIX,\n}\n',
        '    "report_prefix": KIT_REPORT_PREFIX,\n'
        "    # The per-iteration sample count and the wrap it is held below. They travel in the contract rather than in\n"
        "    # each step's own spec because the launch config is written before a stage is open, which is the only\n"
        "    # moment this value can be set, and because one build property should not be restated in six specs.\n"
        '    "samples_per_iteration": int(RENDER_SAMPLES_PER_ITERATION), "spp_wrap": int(RENDER_SPP_WRAP),\n'
        "}\n",
        cell=CONTRACT_CELL,
    )


def _every_launch_accumulates_in_iterations_the_build_can_count(nb: Notebook) -> None:
    nb.sub(
        'launch = {"headless": True}\n'
        "    launch.update(config)\n"
        "    started = time.time()\n",
        'launch = {"headless": True}\n'
        "    launch.update(config)\n"
        "    # Samples per frame is the per-iteration count, and on this build it is an eight-bit field: a launch\n"
        "    # started at 256 accumulates none and every annotator returns zeros, while the settings readback still\n"
        "    # reports 256. Steps state the total they intend here, so the total is held down to iterations the build\n"
        "    # can count and reached by repeating them. Every step sets its own total after startup through\n"
        "    # set_render_pathtraced, which is unaffected: job 2935 measured totals of 256, 512 and 768 correct at\n"
        "    # 128 per iteration, within six percent of linear cost.\n"
        "    assert \"samples_per_iteration\" in CONTRACT and \"spp_wrap\" in CONTRACT, (\n"
        '        f"the Kit contract at {os.environ[\'DT_P1_KIT_CONTRACT\']} carries no samples_per_iteration, so it was "\n'
        '        "written before this build\'s sample counter was measured. A launch under it would take its "\n'
        '        "per-iteration count from "\n'
        '        "whatever the step asked for, and a step asking for a multiple of 256 renders a frame with every "\n'
        '        "pixel zero while reporting the count it asked for")\n'
        "    spp_ceiling = int(CONTRACT[\"samples_per_iteration\"])\n"
        "    spp_wrap = int(CONTRACT[\"spp_wrap\"])\n"
        "    assert spp_ceiling < spp_wrap, (\n"
        '        f"the contract sets {spp_ceiling} samples per iteration against a wrap at {spp_wrap}; a launch at or "\n'
        '        "above the wrap renders black frames and reports the count it asked for")\n'
        '    spp_requested = int(launch.get("samples_per_pixel_per_frame", spp_ceiling))\n'
        '    launch["samples_per_pixel_per_frame"] = min(spp_requested, spp_ceiling)\n'
        "    started = time.time()\n",
        cell=KIT_APP_CELL,
    )


def _the_ladder_stops_setting_its_own_per_iteration_count(nb: Notebook) -> None:
    """The derivation that broke the rung it was extended with.

    The clamp above already covers this, but the line should not survive: it reads as though the ladder gets to
    choose how the build accumulates, and the next rung added to it would raise the request again.
    """
    nb.sub(
        '                                 "renderer": spec["render_mode"], "samples_per_pixel_per_frame": max(int(s) for s in spec["spp_list"])},\n',
        "                                 # No samples-per-frame here. That field is the per-iteration count, it is a\n"
        "                                 # property of the build rather than of this ladder, and deriving it from the\n"
        "                                 # largest rung is what turned the 256 rung into a black frame. kit_app takes\n"
        "                                 # it from the contract; every total below is still set through apply_spp.\n"
        '                                 "renderer": spec["render_mode"]},\n',
        cell="SWEEP_SCRIPT = ",
    )


def _the_report_says_what_it_started_with(nb: Notebook) -> None:
    nb.sub(
        '              "experience_source": CONTRACT["experience_source"], "startup_s": startup_s,\n',
        '              "experience_source": CONTRACT["experience_source"], "startup_s": startup_s,\n'
        "              # Both counts, so a frame's sample count can be read back to the launch that produced it rather\n"
        "              # than inferred from the spec that asked for it.\n"
        '              "samples_per_iteration_requested": spp_requested,\n'
        '              "samples_per_iteration": launch["samples_per_pixel_per_frame"], "spp_wrap": spp_wrap,\n',
        cell=KIT_APP_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_wrap_and_the_ceiling_are_registered(nb)
    _the_contract_carries_the_ceiling_into_the_container(nb)
    _every_launch_accumulates_in_iterations_the_build_can_count(nb)
    _the_ladder_stops_setting_its_own_per_iteration_count(nb)
    _the_report_says_what_it_started_with(nb)
