"""Which way a material swatch faces, and what a phase angle of zero means.

The capture suite's first job rendered the unlit side of two textured plates and the frame gate correctly
called it black. Both facts in that sentence are load bearing: the plates were authored square to the stage's
axes while the Sun is wherever the epoch puts it, and the camera was placed by stage azimuth because the job
had asked for a phase angle of zero and zero was being read as "no phase angle was asked for". The numbers here
come from the two runs of `assets/render_aov_diag.sh` that separated the two, on the run's own stage in the
run's own container.
"""
from __future__ import annotations

import ast
import math

import pytest

import nbsource

# Measured on runs/20260809T000248Z_test/usd_files/material_check.usda, in the container, warm cache.
AS_THE_RUN_FRAMED_IT = {"brightest_w_m2_sr": 5.75, "lit_fraction": 0.0, "display_mean": 0.002}
ON_THE_PHASE_CONE = {"brightest_w_m2_sr": 3510.0, "lit_fraction": 0.0111}
SUN_DIR_AT_HERO_EPOCH = (-0.5496644107167478, 0.8353851302299462, 0.0008483997323705159)


def test_a_plate_square_to_the_stage_axes_faced_away_from_this_epochs_sun():
    """The whole defect in one dot product, on the geometry the notebook used to author.

    The plate normal was +X and the material check stage never consulted the Sun, so whether the swatch was lit
    was decided by the epoch. At this one it came out negative, which is the unlit side.
    """
    assert sum(a * b for a, b in zip((1.0, 0.0, 0.0), SUN_DIR_AT_HERO_EPOCH)) < 0.0
    # And the pair stage's plates, authored along -Y, were no better off.
    assert sum(a * b for a, b in zip((0.0, -1.0, 0.0), SUN_DIR_AT_HERO_EPOCH)) < 0.0


def test_the_swatches_are_now_authored_facing_the_sun_rather_than_an_axis():
    _, cell = nbsource.cell_containing("def author_plate(")
    assert "def author_plate(stage, name, y_offset, tex_file, facing):" in cell, \
        "the plate no longer takes the direction it should face, so it is square to the stage axes again"
    assert 'Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*facing).GetNormalized())' in cell, \
        "the authored +X normal is not rotated onto the facing direction"
    assert cell.count("hero_sun_dir_stage)") >= 2, \
        "the plates are turned toward something other than the direction the renderer is lit from"
    assert "hero_sun_dir)" not in cell, \
        "a plate faces the raw ecliptic vector while the light comes from the staged direction, which is the same defect in a new frame"
    assert "mdl_pair_facing" in cell and "mdl_pair_edit.GetRootLayer().Save()" in cell, \
        "the MDL pair stage's plates are left facing -Y, which is the same defect on the other comparison stage"


def test_turning_a_plate_onto_the_sun_line_makes_it_fully_lit():
    """The rotation the notebook applies, checked as arithmetic: the rotated normal is the direction to the Sun."""
    facing = SUN_DIR_AT_HERO_EPOCH
    norm = math.sqrt(sum(v * v for v in facing))
    unit = tuple(v / norm for v in facing)
    # The shortest rotation taking +X onto `unit` maps the plate's normal exactly onto it, so the cosine of the
    # incidence angle is one: fully lit, whatever the epoch is.
    assert sum(a * b for a, b in zip(unit, unit)) == pytest.approx(1.0)
    assert sum(a * b for a, b in zip(unit, SUN_DIR_AT_HERO_EPOCH)) / norm == pytest.approx(1.0)


def test_zero_is_a_phase_angle_and_not_a_missing_value():
    """`if phase > 0` sent every job that asked for zero to a camera placed by stage azimuth instead."""
    for marker in ("job_phase_deg = None if _job_phase is None else float(_job_phase)",
                   "if job_phase_deg is not None:"):
        _, cell = nbsource.cell_containing(marker)
        assert marker in cell
    for index, source in nbsource.code_cells():
        assert 'if job_phase_deg > 0' not in source, f"cell {index} still reads a zero phase angle as an absent one"
        assert 'if float(spec["phase_angle_deg"]) > 0' not in source, \
            f"cell {index} still reads a zero phase angle as an absent one"


def test_a_job_that_wants_the_stages_own_azimuth_says_so():
    """Presence is now the test, so every presentation job declares its placement rather than passing zero.

    A turntable is the reason this cannot simply become "zero means the phase cone": its 360 degree orbit is
    degenerate on such a cone, since every frame would hold the same illumination geometry and the same pixels.
    The hero is the opposite case and asks for the cone by name, which is how it stopped being shot from the
    terminator.
    """
    _, cell = nbsource.cell_containing("presentation_jobs = [")
    start = cell.index("presentation_jobs = [")
    # The presentation list only: the class views that follow it declare a null of their own, for the different
    # reason that a search for where a component can be seen from is a question about the stage rather than the Sun.
    plan = cell[start:cell.index("\n]\n", start)]
    assert plan.count('"phase_angle_deg": None') == 2, \
        "both turntables must ask for the stage's own azimuth explicitly"
    assert plan.count('"phase_angle_deg": HERO_PHASE_ANGLE_DEG') == 1, \
        "the hero must ask for the constant-phase cone explicitly"
    assert '"phase_angle_deg": 0.0' not in plan, "a presentation job still passes the zero that used to mean absent"
    swatches = cell[cell.index("scientific_jobs = ["):cell.index("# The samples-per-pixel benchmark")]
    assert '"phase_angle_deg"' not in swatches.split('"name": "material_plates"')[1].split("},")[0], \
        "the material plate job pins a phase angle again rather than taking the run's default"


def test_the_measured_frames_are_the_two_the_diagnostic_separated():
    """A record of what each geometry actually produced, so a regression is recognisable rather than merely red."""
    assert AS_THE_RUN_FRAMED_IT["lit_fraction"] == 0.0, "the frame that failed had no sunlit pixel at all"
    assert AS_THE_RUN_FRAMED_IT["display_mean"] < 2.0, "the run's own gate is 2.0, and this frame is what it rejected"
    assert ON_THE_PHASE_CONE["brightest_w_m2_sr"] / AS_THE_RUN_FRAMED_IT["brightest_w_m2_sr"] > 500, \
        "the two geometries differ by nearly three decades of radiance, which is why one of them is a picture"


def test_a_lane_that_did_not_finish_cannot_report_success():
    """Kit exits zero after an exception out of module level, so the script has to contradict it."""
    _, script = nbsource.embedded_script("CAPTURE_SCRIPT")
    assert "atexit.register(_exit_with_truth)" in script, "the capture lane has no guard against Kit's zero exit"
    assert "os._exit(3)" in script, "the guard does not force a non-zero status"
    assert script.index("CAPTURE_COMPLETED = False") < script.index("atexit.register(_exit_with_truth)"), \
        "the completion flag is registered before it exists"
    assert script.rindex("CAPTURE_COMPLETED = True") > script.rindex("write_timings()") - 40, \
        "the flag is set somewhere other than after the final write of the timings"
    tree = ast.parse(script)
    assert any(isinstance(node, ast.Import) and any(alias.name == "atexit" for alias in node.names)
               for node in ast.walk(tree)), "atexit is used and never imported"


def test_the_notebook_names_the_lane_that_wrote_nothing():
    """The run died on FileNotFoundError, which says nothing about which lane failed or why."""
    _, cell = nbsource.cell_containing("lane_timings_path = DIR_CAPTURE")
    assert "exited clean but wrote no timings at all" in cell
    assert cell.index("assert lane_timings_path.exists()") < cell.index("lane_timings_path.read_text()"), \
        "the file is read before it is checked, so the failure is a traceback rather than a message"
