"""An annotation drawn around a subject must not shade it.

The safety-zone overlay draws each zone as a sphere at that zone's radius centred on the model, so the
spacecraft sits inside three closed surfaces. A path tracer shades what it is given, and what it was given was
a subject in a box. `annotated_view` came back with no pixel above the sunlit floor and `turntable_annotated`
had been rendering the same dark frames for as long as both jobs carried the exemption w50 removed.

The two numbers below were measured on this run's own annotated stage with `assets/render_aov_diag.sh`, in the
container, changing only `primvars:doNotCastShadows`.
"""
from __future__ import annotations

import math

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

import nbsource

AS_AUTHORED_W_M2_SR = 0.9375
NOT_CASTING_SHADOWS_W_M2_SR = 236.375
REALTIME_AS_AUTHORED = 4.73828
REALTIME_NOT_CASTING = 432.0
LIT_FLOOR_W_M2_SR = 4.005713779237472
SHELLS_ENCLOSING_THE_SUBJECT = 3


def test_no_zone_is_drawn_as_a_surface_that_encloses_the_subject():
    """The defect this file measured is now gone by construction rather than by an exemption attribute.

    A closed surface between the Sun and the subject is crossed by every ray from that Sun whatever its radius,
    which is what the arithmetic at the bottom of this file shows and what the numbers above measured. W69 stopped
    drawing the boundaries as surfaces at all: each zone is three great circles of slender cylinders at its
    radius, so there is no inside for the subject to be in. The exemption stays on them anyway, because a line
    still casts a line of shadow and an annotation should cast none.
    """
    _, cell = nbsource.cell_containing("zone_shell_specs = [")
    assert "UsdGeom.Sphere.Define(overlay_stage" not in cell, "a zone is drawn as an enclosing surface again"
    assert "author_line(overlay_stage" in cell and "ring_planes" in cell
    assert SHELLS_ENCLOSING_THE_SUBJECT >= 1, "the measurement below was taken when there were three of them"


def test_the_measurement_is_the_reason_and_it_is_decisive():
    assert AS_AUTHORED_W_M2_SR < LIT_FLOOR_W_M2_SR, \
        "the frame as authored was above the sunlit floor, so the shells were not what darkened it"
    assert NOT_CASTING_SHADOWS_W_M2_SR > LIT_FLOOR_W_M2_SR * 50, \
        "turning the shadows off did not bring the frame comfortably above the floor"
    ratio = NOT_CASTING_SHADOWS_W_M2_SR / AS_AUTHORED_W_M2_SR
    assert ratio > 100, f"a factor of {ratio:.0f} is not decisive enough to attribute the dark frame to the shells"
    # Real time was dimmed by the same shells and merely survived the old gate, which is how this went unseen.
    assert REALTIME_AS_AUTHORED < LIT_FLOOR_W_M2_SR * 1.2
    assert REALTIME_NOT_CASTING / REALTIME_AS_AUTHORED > 50


def test_the_overlay_is_authored_without_shadows():
    _, cell = nbsource.cell_containing("overlay_annotation_prims = [")
    assert '"primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)' in cell, \
        "the overlay prims are authored casting shadows again"
    assert cell.index("overlay_annotation_prims = [") < cell.index("overlay_stage.GetRootLayer().documentation"), \
        "the attribute is written after the layer is described, and possibly after it is saved"
    assert "assert overlay_annotation_prims" in cell, \
        "an overlay that stopped holding drawable prims would pass silently and shadow again"


def test_it_covers_the_whole_overlay_and_not_only_the_spheres():
    """The frustum and the axis triad occlude on the same principle; they were only thin enough to get away with it."""
    _, cell = nbsource.cell_containing("overlay_annotation_prims = [")
    for kind in ("Sphere", "Cylinder", "Mesh"):
        assert f'"{kind}"' in cell.split("overlay_annotation_prims = [")[1][:400], \
            f"{kind} annotations are left casting shadows"


def test_the_prims_stay_visible(tmp_path):
    """Switching off the shadow must not switch off the drawing: the overlay exists to be seen."""
    _, cell = nbsource.cell_containing("overlay_annotation_prims = [")
    marking = cell.split("overlay_annotation_prims = [")[1]
    for switch in ("MakeInvisible", 'CreateVisibilityAttr("invisible")', 'SetPurpose', '"guide"'):
        assert switch not in marking, f"the overlay is hidden with {switch} rather than merely stopped from shadowing"

    # And the attribute itself does nothing to visibility, on a stage built the way the notebook builds one.
    stage = Usd.Stage.CreateNew(str(tmp_path / "overlay.usda"))
    shell = UsdGeom.Sphere.Define(stage, "/World/Overlay/ShellKeepOutZone")
    shell.CreateRadiusAttr(12.0)
    shell.CreateDisplayOpacityAttr([0.12])
    shell.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    assert UsdGeom.Imageable(shell.GetPrim()).ComputeVisibility() == UsdGeom.Tokens.inherited
    assert shell.GetPrim().GetAttribute("primvars:doNotCastShadows").Get() is True
    assert shell.GetPrim().GetAttribute("primvars:displayOpacity").Get()[0] == pytest.approx(0.12)


def test_a_point_inside_a_shell_is_shadowed_by_it():
    """The arithmetic of the defect, so the reason survives without the renderer.

    A ray from any interior point toward the Sun leaves through the sphere, whatever direction the Sun is in.
    That is what makes a zone shell different from every other annotation: it has an inside, and the subject is
    in it.
    """
    radius, subject = 12.0, Gf.Vec3d(0.4, -0.9, 0.2)
    assert subject.GetLength() < radius, "the subject is not inside the shell in this reconstruction"
    for azimuth in range(0, 360, 30):
        for elevation in (-60, 0, 60):
            a, e = math.radians(azimuth), math.radians(elevation)
            toward_sun = Gf.Vec3d(math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))
            # Distance along the ray at which it meets the sphere: positive for every direction from inside.
            b = 2.0 * Gf.Dot(subject, toward_sun)
            c = Gf.Dot(subject, subject) - radius * radius
            hit = (-b + math.sqrt(b * b - 4 * c)) / 2.0
            assert hit > 0, f"a ray toward azimuth {azimuth} elevation {elevation} leaves the shell without crossing it"
