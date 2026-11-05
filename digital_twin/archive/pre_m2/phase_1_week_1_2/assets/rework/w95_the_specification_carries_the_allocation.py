"""The published render specification carries the allocation the study measures under, and the tool uses it.

The deployment-path check failed with the child segfaulting: `Texture creation failed for the device: 0`, the
render graph aborting, and Kit dereferencing null in `rep.orchestrator.step` while creating the next render
product. The card was not busy. The tool launch simply had half the memory.

`w80` unified four things between the run's own probe and the member-facing command -- the renderer, the Kit
experience, the calibration and the output contract -- and left out the fifth. The notebook's probes run under
`--gres=shard:user:8`, eight of sixteen slices; `jwst-gui render` outside an allocation asks for
`--gres=shard:$GPU_SHARDS` with `GPU_SHARDS` defaulting to 4. Two renders of one scene at 1920x1080 under
different amounts of VRAM are not the same measurement even when both survive, and here one of them could not
finish.

So the pointer the tool already reads now carries the allocation too, taken from `gpu_step_cmd` rather than
restated, because a second copy of the allocation kept in step by hand is exactly how this one drifted. The
wrapper uses those flags for a governed stage and keeps its own defaults for the quick-look, which is a member
rendering something this run does not govern and has no reason to hold eight slices for.
"""
from __future__ import annotations

from nbedit import Notebook

CHECK_CELL = 'render_spec_index_path = DIR_INTERFACE / "render_spec_index.json"'


def _the_pointer_publishes_the_allocation(nb: Notebook) -> None:
    nb.sub(
        '    render_spec_index = {\n'
        '        "run_id": RUN_ID, "generated_utc": utc_now(), "plan_revision": PLAN_REVISION,\n',
        "    # The allocation is read off the builder every step of this run uses rather than restated here: the\n"
        "    # deployment path asked for four slices against the probe's eight for exactly as long as the two were\n"
        "    # written down separately, and a render that cannot allocate its textures is not a slower measurement\n"
        "    # of the same thing, it is no measurement at all.\n"
        '    _probe_step = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, LATENCY_PROBE_TIME_LIMIT, "", "X", "true")\n'
        '    _allocation_flags = _probe_step[1:next(i for i, a in enumerate(_probe_step) if a.startswith("--container-image="))]\n'
        '    render_spec_index = {\n'
        '        "run_id": RUN_ID, "generated_utc": utc_now(), "plan_revision": PLAN_REVISION,\n'
        '        "allocation": {"srun_flags": _allocation_flags,\n'
        '                       "why": ("the flags this run\'s own probe steps hold, so the deployment path renders the "\n'
        '                               "same scene on the same resources; a governed frame measured on half the "\n'
        '                               "memory is a different measurement")},\n',
        cell=CHECK_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_pointer_publishes_the_allocation(nb)
