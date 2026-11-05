"""Every physics setting this run reports is a decision it made, not a default it inherited.

The previous full run reported `device: cpu` for a lane whose whole claim is GPU acceleration, and the honest
reading of that line was that nobody had chosen: PhysX falls back to CPU when no PhysxSceneAPI is authored,
and the report was quoting the fallback. The same run recommended a collider level of detail over a level
that held a bit-identical distance array, gated overlap at a bar of 1.0 that no arrangement of solids could
fail, measured every mesh against one absolute fidelity limit sized for the largest of them, and reported a
warm-cache cook time with nothing beside it to say so.

These tests hold the shape of the fix: the device is authored and then read back, candidates that are the
same geometry are not offered against each other, the bars can be failed, the limits are sized per class, and
the cook figure carries its cache state.
"""
from __future__ import annotations

import ast
import re

import nbsource

PHYSX_SCENE_ATTRS = ("physxScene:enableGPUDynamics", "physxScene:broadphaseType")
LIMITS_CELL = "physics_class_fidelity_limits = {}"
STUDY_CELL = 'row["distance_digest"]'


def _knob(name):
    """The `knob(...)` call for one knob, as source text."""
    return ast.unparse(nbsource.knob_call(name)[1])


def _knob_source_note(name):
    """The argued reason a knob holds the value it holds."""
    _, call = nbsource.knob_call(name)
    notes = [kw.value.value for kw in call.keywords if kw.arg == "source_note"]
    assert notes and isinstance(notes[0], str), f"{name} carries no source note"
    return notes[0]


# --- the device is chosen, authored, and confirmed --------------------------------------------------------

def test_the_device_is_a_knob_with_a_stated_reason():
    call = _knob("PHYSICS_DEVICE")
    assert "cpu|cuda" in call, "PHYSICS_DEVICE does not declare its valid values"
    note = _knob_source_note("PHYSICS_DEVICE")
    assert len(note) > 200, "the device choice is asserted without an argument for it"
    assert "fallback" in note or "default" in note, \
        "the note does not say what the previous run was actually reporting"


def test_the_scene_carries_the_physx_api_and_its_two_attributes():
    _, cell = nbsource.cell_containing("physics_gpu_requested = PHYSICS_DEVICE.startswith")
    assert 'SetInfo("apiSchemas", Sdf.TokenListOp.CreateExplicit(["PhysxSceneAPI"]))' in cell, \
        "the PhysX scene API is never applied, so PhysX has nothing to read and falls back"
    for attribute in PHYSX_SCENE_ATTRS:
        assert attribute in cell, f"{attribute} is not authored on the physics scene"
    assert "_attr.SetCustom(False)" in cell, \
        "the attributes are authored as custom, so the runtime reads them as extra fields, not schema builtins"


def test_the_authored_flags_follow_the_device_rather_than_being_fixed():
    _, cell = nbsource.cell_containing("physics_gpu_requested = PHYSICS_DEVICE.startswith")
    assert '"GPU" if physics_gpu_requested else "MBP"' in cell, \
        "the broadphase is not derived from the device choice"
    assert "physxScene:enableGPUDynamics\", Sdf.ValueTypeNames.Bool, physics_gpu_requested" in cell, \
        "GPU dynamics is not derived from the device choice"


def test_the_runtime_device_is_asserted_against_the_request():
    source = nbsource.embedded_script("PHYSICS_TIER2_SCRIPT")[1]
    assert "SimulationManager.get_device()" in source, "nothing reads the device PhysX actually chose"
    assert 'requested_device = str(JOB["device"])' in source and \
        re.search(r"assert runtime_device\.split\(\S+\)\[0\] == requested_device\.split\(\S+\)\[0\]", source), \
        "the runtime device is recorded but never checked against the device that was asked for"


def test_the_authored_flags_are_read_back_from_the_composed_stage():
    source = nbsource.embedded_script("PHYSICS_TIER2_SCRIPT")[1]
    for attribute in PHYSX_SCENE_ATTRS:
        assert attribute in source, f"{attribute} is authored but never read back inside the runtime"
    assert '"scene_flags"' in source, "the composed flags do not reach the report"


def test_the_report_says_the_device_was_decided():
    _, cell = nbsource.cell_containing('REPORT["runtime"] = {"scene": JOB["scene"]')
    assert '"device_requested"' in cell, "the report shows a device with no request beside it to compare"
    assert "not an inherited default" in cell, \
        "the report does not distinguish a chosen device from the fallback the last run published"


# --- candidates that are the same geometry are not offered against each other -----------------------------

def test_each_collider_level_is_digested_by_the_distances_it_produces():
    _, cell = nbsource.cell_containing('row["distance_digest"]')
    assert "collider_distance.tobytes()" in cell, \
        "the digest is taken over something other than the measured distances, so it can miss a true duplicate"
    assert "hashlib" in cell, "the digest is not a hash"


def test_duplicate_levels_are_excluded_from_selection_and_named_in_the_report():
    _, cell = nbsource.cell_containing('row["distance_digest"]')
    assert "_by_digest" in cell, "nothing groups the levels by what they actually produce"
    assert "physics_lod_duplicates" in cell, "duplicates are detected but not published"
    assert re.search(r'if _row\.get\("duplicate_of"\):\s*\n\s*_row\["selectable"\] = False', cell), \
        "a duplicate level can still be selected as the recommendation"


def test_the_recommendation_cannot_be_the_level_it_is_measured_against():
    _, cell = nbsource.cell_containing('row["distance_digest"]')
    assert cell.index("_by_digest") < cell.index("_selectable = sorted("), \
        "the duplicate pass runs after the recommendation is chosen, so it cannot affect it"


# --- bars that can be failed ------------------------------------------------------------------------------

def test_the_overlap_bar_is_a_bar_and_not_a_tautology():
    value = nbsource.knob_default("PHYSICS_OVERLAP_FRAC_MAX")
    assert float(value) < 1.0, \
        "an overlap ceiling of 1.0 passes every arrangement of solids that exists, including all of them fused"
    note = _knob_source_note("PHYSICS_OVERLAP_FRAC_MAX")
    assert re.search(r"0\.\d", note), "the bar does not cite the measurement it was set from"


def test_the_uncollided_ray_bar_is_zero_now_that_the_stray_cube_is_gone():
    assert float(nbsource.knob_default("PHYSICS_UNCOLLIDED_RAY_FRAC_MAX")) == 0.0, \
        "rays are still allowed to miss, which was only ever tolerated to accommodate the origin cube"


def test_the_stray_cube_is_deactivated_by_name_and_the_removal_is_checked():
    call = _knob("PHYSICS_DEACTIVATE_PRIMS")
    assert "/root/Cube/Cube" in call, "the origin cube is no longer the prim being removed"
    _, cell = nbsource.cell_containing("physics_deactivated = []")
    assert "SetActive(False)" in cell, "the prim is named but never deactivated"
    assert re.search(r"assert .*deactivat", cell, re.I), \
        "a prim that cannot be found would be silently skipped, and the bar would then be unreachable"


def test_deactivated_prims_are_left_out_of_the_mass_groups():
    _, cell = nbsource.cell_containing("physics_deactivated = []")
    assert "_deactivated_prefixes" in cell, \
        "a deactivated prim can still be given mass, which asserts a body that will never simulate"


# --- fidelity limits sized to what they measure -----------------------------------------------------------

def test_the_fidelity_limit_is_a_fraction_of_each_class_rather_than_one_absolute_number():
    fraction = float(nbsource.knob_default("PHYSICS_LOD_FIDELITY_TOL_FRAC"))
    assert 0.0 < fraction < 1.0, "the fractional tolerance is not a fraction"
    note = _knob_source_note("PHYSICS_LOD_FIDELITY_TOL_FRAC")
    assert len(note) > 200, "a per-class limit is introduced without an argument for its size"


def test_the_class_limit_has_a_floor_and_is_capped_by_the_whole_asset_ceiling():
    _, cell = nbsource.cell_containing('physics_class_fidelity_limits = {}')
    assert "PHYSICS_LOD_FIDELITY_TOL_FLOOR_M" in cell, \
        "a small class gets a limit near zero, which no decimation can ever meet"
    assert "PHYSICS_LOD_FIDELITY_TOL_M" in cell, \
        "the per-class limit is not bounded by the whole-asset ceiling"
    assert re.search(r"min\(.*PHYSICS_LOD_FIDELITY_TOL_M", cell, re.S), "the ceiling is read but not applied"


def test_the_limit_is_derived_from_the_size_of_the_class_it_governs():
    _, cell = nbsource.cell_containing('physics_class_fidelity_limits = {}')
    assert "bounding_diagonal_m" in cell, \
        "the limit is not scaled by anything about the class, so it is the old absolute number again"


def test_a_class_with_too_few_hits_does_not_get_its_own_limit():
    _, cell = nbsource.cell_containing('row["distance_digest"]')
    assert "PHYSICS_LOD_FIDELITY_TOL_MIN_HITS" in cell, \
        "a class measured by a handful of rays would set a limit from noise"


def test_selection_fails_a_level_that_breaks_any_single_class():
    _, cell = nbsource.cell_containing('row["distance_digest"]')
    assert "classes_over_limit" in cell, "per-class results are computed but do not affect the verdict"
    assert 'row["selectable"] = bool(' in cell and "classes_over_limit" in cell[cell.index('row["selectable"] = bool('):], \
        "a level can pass on the whole-asset figure while ruining one class"


def test_the_per_class_results_reach_the_report():
    _, cell = nbsource.cell_containing('row["distance_digest"]')
    for field in ('"class_fidelity_limits"', '"per_class_fidelity"', '"duplicate_levels"'):
        assert field in cell, f"{field} is computed but never published"


# --- the cook time carries its cache state ----------------------------------------------------------------

def test_the_cook_time_says_whether_the_cache_was_warm():
    note = _knob_source_note("PHYSICS_COOK_S_COLD_MEASURED")
    assert "cold" in note and "warm" in note, "the cold measurement does not explain what it contrasts with"
    _, cell = nbsource.cell_containing('row["distance_digest"]')
    assert '"cook_time_note"' in cell, "the cook figure is published with no statement of its cache state"
    assert '"cook_s_cold_measured"' in cell, "the cold figure is never reported beside the warm one"


def test_the_job_tells_the_container_which_device_and_cache_state_to_expect():
    _, cell = nbsource.cell_containing('physics_job = {')
    assert '"device": str(PHYSICS_DEVICE)' in cell, "the container is not told which device to run"
    assert '"cook_cache_warm"' in cell, "the container is not told whether its cache is mounted"


# --- the edits are syntactically whole ---------------------------------------------------------------------

def test_the_physics_cells_still_parse():
    for marker in ("physics_gpu_requested = PHYSICS_DEVICE.startswith", LIMITS_CELL, STUDY_CELL):
        _, cell = nbsource.cell_containing(marker)
        ast.parse(cell)
    ast.parse(nbsource.embedded_script("PHYSICS_TIER2_SCRIPT")[1])
