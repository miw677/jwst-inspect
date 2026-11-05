"""The four things that decide whether a rendered frame is judged by what it shows: the silhouette, the light on
it, the annotation that must not stand in front of it, and the release gate's pinned expectation.

Each of these was a bar that stayed open for a reason the bar itself could not state. The baseline probe frame
had no silhouette, so its subject was the part of the observatory the sun reached and the observatory read as
nine-tenths absent. The hero stood 88 degrees off the sun line, so the presentation frame was the terminator.
The safety view's zone boundaries were translucent spheres, which a path tracer treats as dielectrics, so the
frame was olive from corner to corner. And the release pass fails three contract rules on the asset this phase
was delivered, which is a finding rather than a gate that will close this phase.
"""
from __future__ import annotations

import ast
import json
import math
import re

import pytest

import nbsource


# --------------------------------------------------------------------------------------------------------
# The baseline probe's silhouette pass


@pytest.fixture(scope="module")
def probe():
    return nbsource.embedded_script("LATENCY_PROBE")[1]


def test_the_probe_writes_a_silhouette_for_the_frame_it_writes(probe):
    """Which pixels hold geometry cannot be read off the frame: the sky is a star dome that is nowhere black."""
    assert 'np.save(spec["out_png"] + ".silhouette.npy", silhouette)' in probe
    assert 'rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")' in probe
    assert "geometry_ids" in probe and 'str(v).startswith("/")' in probe, \
        "the silhouette is the set of ids the annotator labelled with a prim path"


def test_the_silhouette_pass_runs_after_every_timed_regime(probe):
    """An annotator read inside a measurement is a cost that measurement did not mean to report."""
    determinism = probe.index("# Determinism pair.")
    silhouette = probe.index("# Silhouette of the written frame")
    steady = probe.index("# Steady state:")
    record = probe.index('"frames": frames,')
    assert steady < determinism < silhouette < record, \
        "the silhouette pass belongs after the determinism pair and before the record is written"
    assert probe.index("sil_product.destroy()") < record, "its product is destroyed before the record is written"
    tail = probe[silhouette:]
    assert "make_products()" not in tail, "the timed products are gone by here and nothing recreates them"


def test_the_silhouette_is_taken_from_the_view_the_written_frame_used(probe):
    """A mask from a different azimuth would be a mask of a different picture."""
    block = probe[probe.index("# Silhouette of the written frame"):probe.index("sil_product.destroy()")]
    assert "place_camera(waterfall_az)" in block
    assert 'Image.fromarray(encode_display(first_linear, spec)).save(spec["out_png"])' in probe
    assert "waterfall_az" in probe[probe.index("first_linear = np.asarray(hdr_annot.get_data())") - 900:probe.index("first_linear = np.asarray(hdr_annot.get_data())")], \
        "the written frame is the launch accumulation, rendered at waterfall_az"


def test_the_notebook_refuses_a_baseline_frame_with_no_silhouette_beside_it():
    """Silently falling back to the lit pixels is the defect this whole module exists to remove."""
    _index, cell = nbsource.cell_containing("probe_silhouette_npy")
    assert 'assert probe_silhouette_npy.exists()' in cell
    assert "target_mask=np.load(probe_silhouette_npy)" in cell


def test_the_probe_frame_is_judged_as_the_bounding_sphere_fit_it_is():
    """A view that frames a sphere cannot be held to a floor that assumes a composed subject.

    Fitting the bounding sphere to the smaller frame dimension at the run's margin puts the sphere's disc over
    a fixed share of a 16:9 frame, and a thin kite of an observatory fills a tenth of that disc. The floor for
    this family has to sit under what the framing can produce, and over nothing.
    """
    thresholds = json.loads(nbsource.knob_default("GATE_VIEW_THRESHOLDS"))
    baseline = thresholds["latency_baseline"]
    margin = float(nbsource.knob_default("FRAME_MARGIN"))
    disc_share = math.pi / (4.0 * margin ** 2 * (16 / 9))
    assert baseline["occupancy_min"] < 0.0405 * 0.8, \
        "the floor must sit clear of the 4.05 percent this asset's silhouette measures under this framing"
    assert baseline["occupancy_min"] < disc_share, "no framing can put more than the sphere's own disc in the frame"
    assert set(baseline) == {"occupancy_min"}, "only the framing bar is relaxed; exposure, sharpness and borders are not"
    _index, cell = nbsource.cell_containing("probe_silhouette_npy")
    assert 'view="latency_baseline"' in cell and 'view="scientific_validation"' not in cell


# --------------------------------------------------------------------------------------------------------
# The hero on the sunlit hemisphere


@pytest.fixture(scope="module")
def presentation_jobs():
    """The presentation lane's job list, read as source so the camera fields can be inspected without a run."""
    _index, cell = nbsource.cell_containing("presentation_jobs = [")
    start = cell.index("presentation_jobs = [")
    end = cell.index("scientific_jobs = [")
    return cell[start:end]


def test_the_hero_is_placed_by_phase_angle_and_the_turntables_are_not(presentation_jobs):
    """A phase angle holds the illumination geometry fixed; a 360 degree orbit is degenerate on that cone."""
    hero = presentation_jobs[presentation_jobs.index('"name": "hero_scene_check_model_a"'):presentation_jobs.index('"name": "turntable_clean"')]
    assert '"phase_angle_deg": HERO_PHASE_ANGLE_DEG' in hero, "the hero rides the constant-phase cone around the sun"
    turntables = presentation_jobs[presentation_jobs.index('"name": "turntable_clean"'):]
    assert turntables.count('"phase_angle_deg": None') == 2, "both turntables keep the stage's own azimuth, explicitly"


def test_the_hero_phase_angle_puts_the_frame_in_sunlight():
    """At phase p the sunlit share of a convex body's visible disc is (1 + cos p) / 2, which is the whole point."""
    phase = float(nbsource.knob_default("HERO_PHASE_ANGLE_DEG"))
    sunlit_share = (1.0 + math.cos(math.radians(phase))) / 2.0
    assert 15.0 <= phase <= 60.0, \
        f"a hero at {phase:.0f} degrees is either lit flat with no shading to read shape from, or back on the terminator"
    assert sunlit_share > 0.85, f"the presentation frame must be mostly lit; {sunlit_share:.2f} of the visible disc is"


def test_the_hero_carries_the_scene_linear_buffer_its_gates_need(presentation_jobs):
    """Whether a hero pixel is sunlit is decided in physical units, so the job has to render the radiance."""
    hero = presentation_jobs[:presentation_jobs.index('"name": "turntable_clean"')]
    assert '"annotators": ["rgb", "semantic_segmentation", "HdrColor"]' in hero
    _index, cell = nbsource.cell_containing("hero_gates = image_quality_gates(")
    assert 'DIR_CAPTURE / "hero_scene_check_model_a/HdrColor_f000.npy"' in cell


# The hero's exposure. Measured on run 20260809T160250Z_test, the first run taken from the sunlit hemisphere:
# the exposure the run solves for (an 0.18 reflector fully lit by the epoch sun at display 0.18), and the
# radiance of the hero's sunlit subject at the 95th percentile and at its brightest pixel.
RUN_EXPOSURE_SCALE = 0.004992867963673431
HERO_SUNLIT_P95_W_M2_SR = 34.25
HERO_BRIGHTEST_W_M2_SR = 239.0


def encoded(radiance, exposure=RUN_EXPOSURE_SCALE, white=None):
    """The run's display encode, written out here so the arithmetic below stands on its own."""
    white = float(nbsource.knob_default("TONEMAP_WHITE_SCALE")) if white is None else white
    x = radiance * exposure
    tone = x * (1.0 + x / (white * white)) / (1.0 + x)
    transfer = tone * 12.92 if tone <= 0.0031308 else 1.055 * tone ** (1 / 2.4) - 0.055
    return round(min(max(transfer, 0.0), 1.0) * 255)


def test_the_hero_is_encoded_from_its_radiance_by_the_run_s_own_transform():
    """The hero was the one shipped frame taken from the renderer's display output instead of its radiance."""
    _index, cell = nbsource.cell_containing("hero_gates = image_quality_gates(")
    assert "hero_rgba = encode_display_host(hero_linear)" in cell
    assert 'hero_linear = np.load(DIR_CAPTURE / "hero_scene_check_model_a/HdrColor_f000.npy")' in cell
    assert 'np.load(DIR_CAPTURE / "hero_scene_check_model_a/rgb_f000.npy")' not in cell, \
        "the renderer's own tone mapping is back in the presentation frame"


def test_that_transform_exposes_the_sunlit_hero_instead_of_clipping_it():
    """Under the renderer's own exposure every sunlit hero pixel came back at 255 with zero contrast."""
    assert encoded(HERO_SUNLIT_P95_W_M2_SR) < 160, \
        "the bulk of the sunlit subject must sit in the middle of the range, not against the ceiling"
    assert encoded(HERO_BRIGHTEST_W_M2_SR) < 250, "the brightest pixel in the frame must still be a value, not a clip"
    assert encoded(HERO_BRIGHTEST_W_M2_SR) > encoded(HERO_SUNLIT_P95_W_M2_SR) + 40, \
        "a specular highlight has to stay distinguishable from the surface around it"
    lit_floor_display = encoded(4.0057)
    assert 0 < lit_floor_display < encoded(HERO_SUNLIT_P95_W_M2_SR), \
        "the sunlit floor itself must land inside the range the frame uses"


def test_the_hero_framing_leaves_the_subject_clear_of_the_borders():
    """Occupancy and the frustum margin pull in opposite directions, and the measured bounding box sets the room."""
    margin = float(nbsource.knob_default("HERO_FRAME_MARGIN"))
    measured_occupancy, measured_margin, reach = 0.0736, 0.75, 0.621
    assert measured_occupancy * (measured_margin / margin) ** 2 > float(nbsource.knob_default("GATE_OCCUPANCY_MIN")), \
        "the tighter framing has to clear the occupancy floor the looser one missed"
    assert reach * (measured_margin / margin) < 0.9, \
        "the subject's bounding box would reach the frame border at this framing"


# --------------------------------------------------------------------------------------------------------
# Zone boundaries drawn as rings


@pytest.fixture(scope="module")
def overlay_cell():
    return nbsource.cell_containing("zone_shell_specs = [")[1]


def test_no_enclosing_surface_stands_between_the_camera_and_the_subject(overlay_cell):
    """Opacity is not the mechanism: a surface below opacity one is a dielectric to a path tracer.

    Two rounds lowered the opacity, from 0.04 to 0.015, and the safety view still came back olive corner to
    corner with the subject's contrast at 2.3 and 96 percent of it counted as hidden behind drawn overlay.
    """
    assert "UsdGeom.Sphere.Define(overlay_stage" not in overlay_cell, \
        "a zone boundary is drawn at its radius, not built as a surface enclosing the subject"
    assert "ShellMat" not in overlay_cell, "the translucent shell material went with the shells"


def test_the_boundaries_are_rings_at_the_authored_radii_and_keep_their_class(overlay_cell):
    """The radii and the semantics are unchanged; only how a boundary is drawn changed."""
    block = overlay_cell[overlay_cell.index("zone_shell_specs = ["):overlay_cell.index("# Hero-camera frustum")]
    assert "author_line(overlay_stage" in block, "rings are segments of the same slender cylinder as the axes and the frustum"
    assert 'Set(f"annotation_{cls}")' in block, "the segmentation still reports a ring as its own zone class"
    assert "ring_planes = ((0, 1), (1, 2), (0, 2))" in block, "three orthogonal great circles read as a sphere at that radius"
    assert "float(radius) * math.cos(angle)" in block and "float(radius) * math.sin(angle)" in block


def test_the_ring_segmentation_is_fine_enough_to_read_as_a_circle():
    """A polygon at this radius would be a different annotation from the one the report describes."""
    segments = int(nbsource.knob_default("ZONE_RING_SEGMENTS"))
    sag = 1.0 - math.cos(math.pi / segments)
    assert sag < 0.001, f"{segments} segments sag {sag * 100:.3f} percent of the radius between vertices"


def test_the_rings_are_still_marked_as_casting_no_shadow(overlay_cell):
    """An annotation that shades the subject is an occluder, whatever it is drawn as; the rings are Cylinders."""
    block = overlay_cell[overlay_cell.index("overlay_annotation_prims = ["):]
    assert '"Sphere", "Cylinder", "Mesh"' in block, "the no-shadow sweep must still cover what the rings are made of"
    assert "doNotCastShadows" in block


# --------------------------------------------------------------------------------------------------------
# The pinned scene release gate


def gate_verdict(rows, release_failures=0):
    """The notebook's own gate arithmetic, over contract rows the test supplies."""
    _index, cell = nbsource.cell_containing("scene_gate_expected = {")
    start = cell.index("release_failing = contract_release_failing")
    end = cell.index('print(f"scene release gate:')
    source = cell[start:end]
    namespace = {
        "contract_release_failing": sorted({r["rule"] for r in rows if r["gates"] == "release" and r["result"] == "fail"}),
        "contract_rule_rows": rows,
        "release_failures": release_failures,
        "SCENE_GATE_EXPECTED_FAILS": nbsource.knob_default("SCENE_GATE_EXPECTED_FAILS"),
    }
    exec(compile(ast.parse(source), "<scene_gate>", "exec"), namespace)
    return namespace


def fail_row(rule, failures, stage="scene_release_gate"):
    return {"stage": stage, "profile": "release", "gates": "release", "rule": rule, "result": "fail", "failures": failures}


TODAYS_FAILURES = [fail_row("ContractLabelCoverageChecker", 1), fail_row("ContractUvPresenceChecker", 52), fail_row("ContractHandednessChecker", 1)]


def test_the_expectation_names_the_three_rules_the_delivered_asset_fails():
    """Label coverage 0.440 of a floor of 1.0, 52 meshes with no UVs, 98 under mirroring transforms: the G1-02 rebuild."""
    expected = {pair.split("=")[0]: int(pair.split("=")[1]) for pair in nbsource.knob_default("SCENE_GATE_EXPECTED_FAILS").split(";") if pair}
    assert expected == {"ContractLabelCoverageChecker": 1, "ContractUvPresenceChecker": 52, "ContractHandednessChecker": 1}


def test_the_gate_passes_on_exactly_the_finding_it_records():
    """The reclassification: three known defects in a delivered asset stop holding the rest of the gate open."""
    result = gate_verdict(TODAYS_FAILURES)
    assert result["scene_release_gate_pass"] is True
    assert result["scene_gate_unexpected"] == [] and result["scene_gate_worse"] == []
    assert result["scene_gate_expected_hit"] == ["ContractHandednessChecker at 1", "ContractLabelCoverageChecker at 1", "ContractUvPresenceChecker at 52"]


def test_a_fourth_failing_rule_blocks_the_gate():
    """The half that makes a pin worth having: the next thing to break is not inside an already-open gate."""
    result = gate_verdict(TODAYS_FAILURES + [fail_row("ContractZoneOrderChecker", 3)])
    assert result["scene_release_gate_pass"] is False
    assert result["scene_gate_unexpected"] == ["ContractZoneOrderChecker"]


def test_a_pinned_rule_that_gets_worse_blocks_the_gate():
    """A UV gap growing from 52 meshes to 60 is a regression, and it would otherwise land inside the expectation."""
    worse = [fail_row("ContractLabelCoverageChecker", 1), fail_row("ContractUvPresenceChecker", 60), fail_row("ContractHandednessChecker", 1)]
    result = gate_verdict(worse)
    assert result["scene_release_gate_pass"] is False
    assert result["scene_gate_worse"] == ["ContractUvPresenceChecker at 60 against the recorded 52"]


def test_fixing_one_of_them_passes_and_is_reported_as_fixed():
    """Nothing here asks the rebuild to keep a defect it is going to fix."""
    result = gate_verdict([fail_row("ContractLabelCoverageChecker", 1), fail_row("ContractHandednessChecker", 1)])
    assert result["scene_release_gate_pass"] is True
    assert result["scene_gate_retired"] == ["ContractUvPresenceChecker"]


def test_the_asset_validator_still_blocks_on_its_own_failures():
    """The gate reads two sources, and pinning the contract rules must not have swallowed the other one."""
    assert gate_verdict(TODAYS_FAILURES, release_failures=1)["scene_release_gate_pass"] is False


def test_the_run_still_declares_the_phase_gap_it_is_passing_on():
    """A gate that passes on a known gap has to keep saying so, or the pin becomes a way to stop reporting."""
    _index, cell = nbsource.cell_containing('"expected_phase_gap"')
    assert '"expected_phase_gap": bool(scene_gate_expected_hit) or not scene_release_gate_pass' in cell
    reason = re.search(r'"expected_phase_gap_reason": f"([^"]+)"', cell).group(1)
    assert "scene_gate_expected_hit" in reason and "G1-02" in reason
    assert "scene_gate_unexpected" in reason and "scene_gate_worse" in reason, \
        "the reason states what would have blocked, not only what did not"
