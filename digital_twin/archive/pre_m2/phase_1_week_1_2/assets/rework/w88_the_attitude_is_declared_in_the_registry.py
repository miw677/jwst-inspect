"""The three attitude knobs move into the section 4 registry, where every knob has to be.

The test gate stopped at 6:41 on `knob LIGHTING_ATTITUDE_MODE registered after the configuration freeze`. The
frozen configuration is the mechanism that makes a run reproducible: section 4 registers every parameter, hashes
the table, and freezes it, and the hash travels with every artifact. A knob declared in section 7 is a parameter
that is not in the hash, so two runs could differ in it and produce artifacts claiming the same configuration.
The freeze caught that, correctly, and the previous workstream simply put its knobs in the wrong place.

They move next to `FRAME_FIELD_OF_REGARD_DEG`, which is the knob the pitch default is computed from and which
already lives in the registry, so the declared pose sits beside the measured band it has to fall inside. Nothing
about the values changes: the same three names, the same defaults, the same notes.

The gap that let this reach a queue is closed separately in `tests/test_knob_registry.py`, which now walks every
`knob(...)` call in execution order and fails if one appears after the freeze. That check costs milliseconds and
would have found this without an allocation, which is the whole argument for it.
"""
from __future__ import annotations

from nbedit import Notebook

REGISTRY_CELL = "FRAME_SYMMETRY_TOL_DEG = knob("
LIGHTING_CELL = "def minimal_rotation(source, target):"

ATTITUDE_KNOBS = (
    'LIGHTING_ATTITUDE_MODE = knob("LIGHTING_ATTITUDE_MODE", "synthetic_declared", str,\n'
    '                              source_note="how the ecliptic-to-observatory rotation is obtained. synthetic_declared '
    "builds it from the two knobs below and labels every artifact it touches as a declared pose rather than an "
    "epoch-correct one; the week 7 G1-10S loader replaces it with a scheduled attitude and this knob becomes the record "
    'of which one a run used")\n'
    'LIGHTING_ATTITUDE_PITCH_DEG = knob("LIGHTING_ATTITUDE_PITCH_DEG", round(sum(FRAME_FIELD_OF_REGARD_DEG) / 2.0, 3), float, units="degrees",\n'
    '                                   source_note=f"the declared angle between the boresight and the sun line, the middle '
    "of the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree field of regard the sunshield "
    "permits. The midpoint is chosen because it is the one value in the band that no edge case is near, and the band is "
    'measured from the same shield geometry that resolved the boresight sign")\n'
    'LIGHTING_ATTITUDE_ROLL_DEG = knob("LIGHTING_ATTITUDE_ROLL_DEG", 0.0, float, units="degrees",\n'
    '                                  source_note="the declared roll about the sun line, the one degree of freedom the '
    "sunshield constraint leaves open. It does not move the sun in the stage, which is why it costs nothing to fix at zero "
    "here; it orients the observatory about that line, and it is declared now so the week 7 loader replaces a stated value "
    'rather than an omission")\n'
)


def _the_registry_declares_the_pose(nb: Notebook) -> None:
    nb.sub(
        "FRAME_SYMMETRY_TOL_DEG = knob(",
        "# The declared observing attitude. It lives here rather than beside the lighting mathematics that uses it\n"
        "# because section 4 is the whole of the configuration: the table below is hashed and frozen, and a knob\n"
        "# registered after that freeze is a parameter two runs could differ in while both claim the same config hash.\n"
        "# It sits next to the field of regard because the declared pitch is the middle of that measured band, so the\n"
        "# pose and the constraint it has to satisfy are read together.\n"
        + ATTITUDE_KNOBS +
        "FRAME_SYMMETRY_TOL_DEG = knob(",
        cell=REGISTRY_CELL,
    )


def _the_lighting_cell_uses_what_the_registry_declared(nb: Notebook) -> None:
    nb.sub(
        ATTITUDE_KNOBS + "\ndef minimal_rotation(source, target):",
        "# The three attitude knobs this section reads are registered in section 4 with every other parameter, so the\n"
        "# pose a run used travels inside its frozen config hash.\n"
        "\ndef minimal_rotation(source, target):",
        cell=LIGHTING_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_registry_declares_the_pose(nb)
    _the_lighting_cell_uses_what_the_registry_declared(nb)
