"""The astronomical unit is registered once, with the units and the citation it always deserved.

Found by the new registry check rather than by a run: `AU_KM` is registered twice, in section 4's opening cell
and again in the ephemeris cell, with the same value both times. The value was never in doubt, so nothing this
run measured is wrong. What is wrong is the published parameter table, which lists the astronomical unit twice
and lists it first as a bare number with no units and no source -- and that table is the thing a reader consults
to find out what a run was configured with, and the thing whose hash every artifact carries.

The documented registration wins and the bare one is removed. The name is defined from the same cell it always
was, because the ephemeris cell's assignment was redundant the moment the value matched.
"""
from __future__ import annotations

from nbedit import Notebook

REGISTRY_CELL = 'AU_KM = knob("AU_KM", 149597870.7, float)'
EPHEMERIS_CELL = 'AU_KM = knob("AU_KM", 149597870.7, float, units="km", source_note='


def _the_first_registration_carries_the_citation(nb: Notebook) -> None:
    nb.sub(
        'AU_KM = knob("AU_KM", 149597870.7, float)',
        'AU_KM = knob("AU_KM", 149597870.7, float, units="km", source_note="IAU 2012 Resolution B2 astronomical unit; '
        'the ephemeris ranges are in au")',
        cell=REGISTRY_CELL,
    )


def _the_second_registration_goes(nb: Notebook) -> None:
    nb.sub(
        'AU_KM = knob("AU_KM", 149597870.7, float, units="km", source_note="IAU 2012 Resolution B2 astronomical unit; '
        'the ephemeris ranges are in au")\n',
        "",
        cell=EPHEMERIS_CELL,
    )


def apply(nb: Notebook) -> None:
    # Removal first: upgrading the bare registration makes it identical to the one being removed, and the
    # editor requires each marker to match exactly one cell.
    _the_second_registration_goes(nb)
    _the_first_registration_carries_the_citation(nb)
