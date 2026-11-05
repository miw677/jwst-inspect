"""The sweep's declared denoiser condition is applied after each sample count, not once before the helper exists.

The run reached the blocked benchmark and every block produced no records. The child had exited zero, so the
step's own assertion -- three blocks requested, none delivered -- was the only thing that noticed. Inside the
container the sweep script had raised `NameError: name 'apply_denoiser' is not defined` at module scope: `w78`
put the call to establish the declared denoiser state on the line after the render product is attached, thirteen
lines above the definition of the function it calls and five above the setting path that function reads.

Moving the call down would have run, and still been wrong. `apply_denoiser`'s own docstring says why: it has to
be applied after `apply_spp`, because the path-traced recipe rewrites the pathtracing settings branch and would
restore the build default underneath it. Every timing frame is rendered after an `apply_spp`, so a call at
startup is undone before the first frame is timed and the timing series would have been measured under whatever
the build defaults to while reporting the declared condition.

So the startup call goes, and the declared condition is applied where it survives: after the `apply_spp` in the
timing loop, and after the one in the calibration. The quality loop already did this correctly -- it is the arm
that turns the denoiser off, and it calls `apply_denoiser` after its own `apply_spp` on every frame.
"""
from __future__ import annotations

from nbedit import Notebook

SWEEP_CELL = "SWEEP_SCRIPT = "


def _the_startup_call_that_could_not_have_survived_goes(nb: Notebook) -> None:
    nb.sub(
        'rt_subframes = int(spec["rt_subframes"])\napply_denoiser(int(spec["denoiser"]))\n',
        'rt_subframes = int(spec["rt_subframes"])\n',
        cell=SWEEP_CELL,
    )


def _the_timing_series_renders_under_the_declared_condition(nb: Notebook) -> None:
    nb.sub(
        'for position, spp in enumerate(order):\n    apply_spp(spp)\n',
        "for position, spp in enumerate(order):\n"
        "    apply_spp(spp)\n"
        "    # After the sample count, never before it: the path-traced recipe rewrites this branch, so a denoiser\n"
        "    # state set earlier is the build default by the time the frame is timed.\n"
        '    apply_denoiser(int(spec["denoiser"]))\n',
        cell=SWEEP_CELL,
    )


def _the_calibration_renders_under_the_declared_condition(nb: Notebook) -> None:
    nb.sub(
        '    cal_az = base_az_deg - view_step_deg\n    apply_spp(cal_spp)\n',
        "    cal_az = base_az_deg - view_step_deg\n"
        "    apply_spp(cal_spp)\n"
        '    apply_denoiser(int(spec["denoiser"]))\n',
        cell=SWEEP_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_startup_call_that_could_not_have_survived_goes(nb)
    _the_timing_series_renders_under_the_declared_condition(nb)
    _the_calibration_renders_under_the_declared_condition(nb)
