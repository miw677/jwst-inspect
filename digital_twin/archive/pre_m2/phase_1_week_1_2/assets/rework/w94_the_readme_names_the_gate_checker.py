"""The generated README names the exit-gate checker, and the generated scale plan states its per-axis condition.

Two edits held back while a run had the notebook open. `assets/check_exit_gate.py` verifies a finished run
against the seven conditions the phase 1 review set, and a reviewer who cannot find it re-derives those checks
by hand from the artifacts. The scale study's own plan document, which week 3 works from, did not carry the
entry condition revision 5 added to it: a per-axis claim needs landmarks off the plane the previous run's four
landmarks all sat in, and without them the third axis is unconstrained no matter how the residuals read.

Both documents are written by the run, so both are edited here rather than on disk, where the next run would
overwrite them.
"""
from __future__ import annotations

from nbedit import Notebook

README_CELL = "- `assets/` — operational helpers:"
SCALE_CELL = "frames_md = "


def _the_helper_list_names_the_checker(nb: Notebook) -> None:
    nb.sub(
        "`bundle_review.py` (the reviewer's slim bundle and its exclusion record), `slurm_terminal_accounting.py`, "
        "and `rework/`",
        "`bundle_review.py` (the reviewer's slim bundle and its exclusion record), `slurm_terminal_accounting.py`, "
        "`check_exit_gate.py` (verifies a finished run against the seven exit conditions and prints why each one "
        "passed or failed), and `rework/`",
        cell=README_CELL,
    )


def _the_scale_plan_states_what_a_per_axis_claim_needs(nb: Notebook) -> None:
    """Static prose, no interpolation: this is a condition on the next study, not a measurement of this one."""
    nb.sub(
        "\n\n## Coordinate Frames\n",
        "\n\n## Entry Condition For A Per-Axis Scale Claim\n\n"
        "This study fits one uniform metersPerUnit and reports an anisotropy test beside it. The test is not a\n"
        "per-axis result and cannot become one with the landmarks it has: all four sit in, or close to, a single\n"
        "plane, so the axis normal to that plane is constrained by almost nothing and a residual computed along it\n"
        "reflects the fit's geometry rather than the asset's. Plan revision 5 makes this the entry condition for\n"
        "the week 3 scale work: a per-axis claim needs landmarks off that plane, measured the same geometric way,\n"
        "before any residual is read per axis. Until they exist the anisotropy F and its p-value are reported\n"
        "descriptively with their error model stated, and no axis is called correct or incorrect on their strength.\n"
        "\n## Coordinate Frames\n",
        cell=SCALE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_helper_list_names_the_checker(nb)
    _the_scale_plan_states_what_a_per_axis_claim_needs(nb)
