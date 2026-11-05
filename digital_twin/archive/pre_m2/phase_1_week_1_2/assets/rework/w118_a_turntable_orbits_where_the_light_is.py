"""The turntables orbit a plane derived from the measured Sun direction, because the plane they orbited is in shadow.

The capture lane failed on `turntable_clean`: four frames, and the most sunlit of them 0.1545 percent of pixels
above the sunlit radiance floor against a bar of 0.2. The bar asks that somewhere in a 360 degree series the scene
was lit, and its own words allow an orbit a dark side "but not a dark side all the way round".

A dark side all the way round is exactly what the geometry gives. The Sun at this epoch sits at
(-0.342, 0.002, -0.940) in the stage frame, which is 70 degrees below the horizontal plane, and both turntables
orbit at `HERO_ELEV_DEG`, 18 degrees above it. Sweeping the azimuth at that elevation runs the phase angle from 88
to 128 degrees: every frame is at or beyond the terminator, on a spacecraft whose entire design is to keep one side
in shadow. The measurements agree with the arithmetic. On the same stage at the same nominal azimuth the hero comes
back with a mean scene-linear radiance of 0.99 and the turntable with 0.0032, three hundred times darker.

Two things follow, and only the second is the fix.

Phasing the orbit differently cannot help. An earlier attempt started it at the presentation azimuth on the
evidence that three single-frame jobs render there at 3 to 9 percent lit; two of those three render other stages,
the flat semantic-colour build and the annotated one, and are bright for reasons unrelated to the Sun. It moved the
best frame from 0.1545 percent to 0.0977 and is withdrawn.

The orbit plane is what is wrong, so the orbit plane is derived rather than borrowed. Placed one phase-target above
the Sun it runs from 35 to 75 degrees of phase, which is 0.91 down to 0.63 of the visible disc sunlit: a turntable
whose illumination varies as a turntable's should, and never goes dark. The target is `HERO_PHASE_ANGLE_DEG`, the
angle this run already measures its presentation frame lit at, and the plane is computed from the run's own
lighting record rather than written down, so an epoch that moves the Sun moves the orbit with it. The series starts
at the Sun's own azimuth, which puts its best-lit frame first at any frame count.

This keeps a turntable a turntable. It orbits the stage's vertical axis, which is the design decision
`test_the_hero_is_placed_by_phase_angle_and_the_turntables_are_not` records, and no job is placed on the
constant-phase cone but the hero.
"""
from __future__ import annotations

from nbedit import Notebook

JOBS_CELL = "presentation_jobs = ["
TURNTABLE_CAMERA = ('"camera": {"orbit_start_deg": 0, "orbit_span_deg": 360, "elev_deg": HERO_ELEV_DEG}, '
                    '"frame_margin": ')


def _the_orbit_plane_is_derived_from_the_sun(nb: Notebook) -> None:
    nb.sub(
        "presentation_jobs = [\n",
        "# Where a turntable of this subject has to orbit. It sweeps the stage's vertical axis, which is what makes it\n"
        "# a turntable rather than a camera riding the constant-phase cone the hero rides, and at this epoch that axis\n"
        "# points away from the Sun: the measured direction sits 70 degrees below the horizontal plane, so the orbit\n"
        "# these jobs used, 18 degrees above it, ran from 88 to 128 degrees of phase and was at or beyond the\n"
        "# terminator the whole way round. It measured 0.0032 of mean scene-linear radiance where the hero measures\n"
        "# 0.99 on the same stage. Placing the plane one phase-target above the Sun runs it from 35 to 75 degrees\n"
        "# instead, which is 0.91 down to 0.63 of the visible disc sunlit: illumination that varies the way a\n"
        "# turntable's should, and never goes dark. Derived from this run's own lighting rather than written down, so\n"
        "# an epoch that moves the Sun moves the orbit with it.\n"
        "TURNTABLE_SUN_ELEV_DEG = math.degrees(math.asin(max(-1.0, min(1.0, float(hero_sun_dir_stage[2])))))\n"
        "TURNTABLE_ELEV_DEG = round(TURNTABLE_SUN_ELEV_DEG + HERO_PHASE_ANGLE_DEG, 3)\n"
        "# The Sun's own azimuth, so the first frame of the series is its best lit one however few frames it has.\n"
        "TURNTABLE_START_DEG = round(math.degrees(math.atan2(float(hero_sun_dir_stage[1]), float(hero_sun_dir_stage[0]))) % 360.0, 3)\n"
        "assert -90.0 < TURNTABLE_ELEV_DEG < 90.0, (\n"
        "    f\"the turntable orbit solves to {TURNTABLE_ELEV_DEG:.1f} degrees of elevation from a Sun at \"\n"
        "    f\"{TURNTABLE_SUN_ELEV_DEG:.1f} and a phase target of {HERO_PHASE_ANGLE_DEG:.1f}, which is not a plane a \"\n"
        "    \"camera can orbit; at this Sun elevation no orbit of the vertical axis reaches that phase\")\n"
        "print(f\"turntable orbit: {TURNTABLE_ELEV_DEG:.1f} deg elevation, one {HERO_PHASE_ANGLE_DEG:.0f} deg phase \"\n"
        "      f\"target above a Sun measured at {TURNTABLE_SUN_ELEV_DEG:.1f} deg, opening at its azimuth \"\n"
        "      f\"{TURNTABLE_START_DEG:.1f} deg\")\n"
        "\n"
        "presentation_jobs = [\n",
        cell=JOBS_CELL,
    )


def _both_turntables_take_it(nb: Notebook) -> None:
    nb.sub(
        TURNTABLE_CAMERA,
        '"camera": {"orbit_start_deg": TURNTABLE_START_DEG, "orbit_span_deg": 360, "elev_deg": TURNTABLE_ELEV_DEG}, '
        '"frame_margin": ',
        count=2,
        cell=JOBS_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_orbit_plane_is_derived_from_the_sun(nb)
    _both_turntables_take_it(nb)
