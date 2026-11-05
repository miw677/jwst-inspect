"""The pilot holds one render product at a time, as the benchmark does, so the frame after a destroyed one renders.

With the slice fixed the pilot reached its first frame and rendered it: arm `full` framed at radius 17.084 under
sun, dome and earthshine, mean scene-linear 0.954. The second frame of that arm then failed to prime. Sixty-four
real-time frames returned exactly zero light, against a ceiling of eight, so this was never a ceiling: the product
created for that frame never rendered at all. Beside it, one line per node per frame:
`OgnSdPostRenderVarTextureToBuffer: invalid renderProduct input`.

The pilot's per-frame loop is byte-identical to the benchmark's quality loop, down to the order of detach and
destroy, and the benchmark runs three repeats a camera without trouble. The difference is what else is attached
while that loop runs.

The benchmark creates one render product for its timing series, renders the whole series through it, and then
tears it down -- `for annot in annots.values(): annot.detach()` and `rp.destroy()` -- immediately before the
quality loop begins. Its own comment gives the reason as cost: keeping it would be "a second buffer beside every
quality frame, which is a doubling of the pass's cost for pixels nothing reads". So through the entire quality
loop exactly one product exists, and create-render-destroy-create is a sequence of single products.

The pilot slices that stage setup into `build_arm` and keeps what it returns, including the product, destroying it
only when the arm is finished. Every quality frame therefore renders with two products attached, and destroying
one of a pair leaves the synthetic-data graph holding a reference to it. The next product created inherits a graph
with an invalid input and returns zeros forever, which is what the priming loop then reports as a scene with no
light in it.

So the arm's product is torn down where the benchmark tears its own down, at the end of the setup it was created
by, and the pilot renders only through the per-frame products it makes and unmakes one at a time. The pilot never
needed that product: it exists in the benchmark to carry a timing series the pilot does not run.
"""
from __future__ import annotations

from nbedit import Notebook

PILOT_CELL = "def sweep_fragment(first_line, stop_line, indent=0):"


def _the_arms_own_product_goes_where_the_benchmark_puts_it(nb: Notebook) -> None:
    nb.sub(
        "    stage = ctx.get_stage()\n"
        "    #<<<SWEEP_STAGE_SETUP>>>\n"
        '    return {"place_camera": place_camera, "render_product": rp, "environment": environment,\n'
        '            "rt_subframes": rt_subframes, "radius": float(radius), "distance": float(distance)}\n',
        "    stage = ctx.get_stage()\n"
        "    #<<<SWEEP_STAGE_SETUP>>>\n"
        "    # Torn down here, where the benchmark tears its own down: it does this immediately before its quality\n"
        "    # loop, calling the second buffer a doubling of the pass cost for pixels nothing reads. For the pilot\n"
        "    # it is also correctness. This product carries the benchmark's timing series, which the pilot does not\n"
        "    # run, and leaving it attached means every pilot frame renders with two products alive. Destroying one\n"
        "    # of a pair leaves the synthetic data graph holding a reference to it, and every product created after\n"
        "    # that returns zeros: the frame after the first one primed for sixty-four real-time frames and saw no\n"
        "    # light, beside one invalid renderProduct input per node per frame.\n"
        "    for annot in annots.values():\n"
        "        annot.detach()\n"
        "    rp.destroy()\n"
        '    return {"place_camera": place_camera, "environment": environment,\n'
        '            "rt_subframes": rt_subframes, "radius": float(radius), "distance": float(distance)}\n',
        cell=PILOT_CELL,
    )


def _the_arm_no_longer_destroys_what_it_does_not_hold(nb: Notebook) -> None:
    nb.sub(
        '    context["render_product"].destroy()\n',
        "",
        cell=PILOT_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_arms_own_product_goes_where_the_benchmark_puts_it(nb)
    _the_arm_no_longer_destroys_what_it_does_not_hold(nb)
