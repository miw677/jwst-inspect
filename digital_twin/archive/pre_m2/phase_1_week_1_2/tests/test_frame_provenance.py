"""The reference frame is measured from the tables, and the pose is declared before anything is lit by it.

Two silences are closed here. The Horizons manifest recorded which bytes were read and nothing about what they
mean, so a reviewer had to infer the reference plane from arithmetic on a z-component; and the ecliptic-to-
observatory rotation was the identity by omission, which kept the measured observatory-to-stage rotation off the
path any photon took. These tests hold both closures in place, and they hold the transpose that surfaced when
the chain was finally used for something: a triad stacked as rows is the stage-to-observatory rotation, and the
chain needs the other one.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

import nbsource

FRAME_CELL = "attitude_sun_in_obs = np.array"
EPHEMERIS_CELL = "# Load both Horizons ephemeris files into GPU dataframes"
SPEC_CELL = "LIGHTING_SPEC = {"


def _frame():
    return nbsource.cell_containing(FRAME_CELL)


def _ephemeris():
    return nbsource.cell_containing(EPHEMERIS_CELL)


def _attitude_env(v1, v3, sun, earth, roll=0.0):
    """Run the notebook's own attitude construction against an explicit triad and epoch direction."""
    index, cell = _frame()
    block = cell[cell.index("def rotation_matrix_axis_angle"):]
    v1 = np.asarray(v1, float) / np.linalg.norm(v1)
    v3 = np.asarray(v3, float)
    v3 = v3 - (v3 @ v1) * v1
    v3 /= np.linalg.norm(v3)
    v2 = np.cross(v3, v1)
    obs_from_stage = np.stack([v1, v2, v3])
    sun = np.asarray(sun, float) / np.linalg.norm(sun)
    earth = np.asarray(earth, float) / np.linalg.norm(earth)
    env = {
        "np": np, "math": math, "json": __import__("json"),
        "knob": lambda name, default, *a, **k: default,
        # The declared pose is registered in section 4 with every other parameter, so it arrives here as a value
        # rather than through a knob call inside the block under test. The pitch is the shipped default: the middle
        # of the field of regard below.
        "LIGHTING_ATTITUDE_MODE": "synthetic_declared",
        "LIGHTING_ATTITUDE_PITCH_DEG": 110.0, "LIGHTING_ATTITUDE_ROLL_DEG": roll,
        "FRAME_FIELD_OF_REGARD_DEG": (85.0, 135.0), "FRAME_ANGLE_TOL_DEG": 1e-9,
        "FRAME_SYMMETRY_TOL_DEG": 2.0, "FRAME_MIDBOOM_TOL_DEG": 2.0,
        "HERO_EPOCH": "2026-07-27 12:00", "hero_sun_dir": list(sun), "hero_earth_dir": list(earth),
        "obs_from_stage": obs_from_stage, "stage_from_obs": obs_from_stage.T,
        "lighting_model": {"geometry": {}}, "LIGHTING_MODEL_PATH": "lighting_model.json",
        "DIR_REPORTS": __import__("pathlib").Path("/tmp"), "atomic_write_text": lambda *a, **k: None,
        "display": lambda *a, **k: None, "Markdown": lambda s: s, "print": lambda *a, **k: None,
        "frame_mirror_paths": range(36), "frame_orthonormality": 2e-16, "frame_determinant": 1.0,
        "frame_from_identity_deg": 0.125, "frame_symmetry_residual_deg": 0.0077, "frame_midboom_off_v2_deg": 0.1164,
    }
    exec(compile(block, "<attitude>", "exec"), env)
    return env


# ------------------------------------------------------------------ the query is read, not asserted

def test_the_manifest_carries_the_three_query_parameters():
    _, cell = _ephemeris()
    row = cell[cell.index("eph_manifest_rows.append("):cell.index("eph_manifest_df =")]
    for field in ("horizons_command", "horizons_center", "horizons_refplane", "horizons_units",
                  "horizons_start", "horizons_stop", "horizons_step_hours"):
        assert field in row, f"the ephemeris manifest does not record {field}"
    for evidence in ("refplane_evidence_deg", "units_evidence_au_per_day"):
        assert evidence in row, f"the manifest states a query field without the measurement that established it ({evidence})"


def test_the_target_comes_from_the_column_every_row_carries():
    _, cell = _ephemeris()
    assert 'df["targetname"].to_pandas().unique()' in cell, "the target is asserted rather than read from the tables"
    assert "carries {len(_targets)} target names" in cell, \
        "nothing fails when a file holds rows from more than one query"


def test_the_reference_plane_is_measured_against_the_obliquity():
    """The two answers Horizons could have given sit 23.44 degrees apart, which is what makes this a measurement."""
    _, cell = _ephemeris()
    assert "EPH_OBLIQUITY_DEG" in cell and "EPH_REFPLANE_TOL_DEG" in cell
    assert "np.linalg.svd(_xyz - _xyz.mean(axis=0)" in cell, "the orbital plane is not fitted from the positions"
    assert "orbit_plane_tilt_from_pole_deg" in cell
    assert "eph_refplane_tilt_deg <= EPH_REFPLANE_TOL_DEG" in cell, \
        "the tilt is computed and never checked, so an equatorial delivery would pass"
    tol = nbsource.knob_default("EPH_REFPLANE_TOL_DEG")
    obliquity = nbsource.knob_default("EPH_OBLIQUITY_DEG")
    assert 0.0 < tol < obliquity / 10.0, \
        f"a {tol} degree bar against a {obliquity} degree alternative does not separate the two candidate frames with any margin"


def test_the_plane_is_fitted_on_the_file_that_lies_in_one():
    """A halo orbit about L2 is not planar, so the geocentric file cannot answer this question."""
    _, cell = _ephemeris()
    assert 'eph_helio = next(r for r in eph_query_rows if r["center"] == "sun")' in cell, \
        "the reference-plane verdict is not taken from the heliocentric table"
    assert "physics check above already proved the two are expressed in one frame" in cell, \
        "nothing says why the geocentric file may inherit the frame rather than being tested for it"


def test_the_units_are_proved_by_the_light_time_identity():
    _, cell = _ephemeris()
    assert "_c_implied = float(np.median(_range / _light))" in cell
    assert "_c_error < 1e-6" in cell, "the light-time identity is computed and not enforced"
    speed = nbsource.knob_default("EPH_LIGHT_TIME_AU_PER_DAY")
    assert speed == pytest.approx(173.1446326846693, rel=1e-12), \
        "the speed of light in astronomical units per day is not the value the IAU 2012 astronomical unit implies"


def test_the_provenance_sidecar_says_what_it_cannot_recover():
    _, cell = _ephemeris()
    assert "not_established_here" in cell, \
        "the provenance record does not distinguish what the tables prove from what only the original call would"
    assert 'atomic_write_text(DIR_REPORTS / "ephemeris_provenance.json"' in cell


# ------------------------------------------------------------------ the transpose

def test_both_rotations_exist_under_names_that_say_which_is_which():
    _, cell = _frame()
    assert "obs_from_stage = np.stack([frame_v1, frame_v2, frame_v3])" in cell
    assert "stage_from_obs = obs_from_stage.T" in cell
    assert "obs_to_stage = np.stack" not in cell, "the ambiguous name is still bound"
    assert "frame_shield_in_frame = obs_from_stage @ shield_normal" in cell, \
        "the independent shield check reads a stage vector through the wrong direction of the rotation"


def test_the_chain_uses_the_observatory_to_stage_direction():
    _, verification = _ephemeris()
    assert "chain = stage_from_obs @ ecl_to_obs" in verification
    assert re.search(r"ecliptic_to_stage\(v_ecl, m_(matrix|quat), stage_from_obs\)", verification)
    assert "obs_to_stage" not in verification, "a stale name survives in the verification"


def test_the_stacked_triad_really_is_the_stage_to_observatory_rotation():
    """The property the naming rests on, checked as arithmetic rather than asserted in a comment."""
    v1 = np.array([0.0, 0.0, 1.0])
    v3 = np.array([1.0, 0.0, 0.0])
    v2 = np.cross(v3, v1)
    obs_from_stage = np.stack([v1, v2, v3])
    x_stage = np.array([0.3, -0.5, 0.81])
    assert obs_from_stage @ x_stage == pytest.approx([x_stage @ v1, x_stage @ v2, x_stage @ v3])
    assert obs_from_stage.T @ np.array([1.0, 0.0, 0.0]) == pytest.approx(v1), \
        "the transpose does not carry the observatory's own first axis back into the stage"


# ------------------------------------------------------------------ the declared attitude

def test_the_pose_is_declared_as_knobs_inside_the_field_of_regard():
    pitch = nbsource.knob_default("LIGHTING_ATTITUDE_PITCH_DEG")
    assert isinstance(pitch, str) and "FRAME_FIELD_OF_REGARD_DEG" in pitch, \
        "the declared pitch is a literal rather than a value derived from the measured field of regard"
    assert nbsource.knob_default("LIGHTING_ATTITUDE_ROLL_DEG") == 0.0
    assert nbsource.knob_default("LIGHTING_ATTITUDE_MODE") == "synthetic_declared"


def test_the_declared_pose_puts_the_sun_exactly_where_it_says():
    env = _attitude_env(v1=[0, 0, 1], v3=[1, 0, 0], sun=[0.24, -0.95, 0.002], earth=[0.30, -0.95, 0.07])
    assert env["attitude_placed_pitch_deg"] == pytest.approx(110.0, abs=1e-9)
    assert 85.0 <= env["attitude_placed_pitch_deg"] <= 135.0


def test_the_chain_is_a_rotation_so_the_epoch_survives_it():
    env = _attitude_env(v1=[0.1, 0.2, 0.97], v3=[0.9, -0.3, 0.05], sun=[0.24, -0.95, 0.002], earth=[0.30, -0.95, 0.07])
    assert env["attitude_sun_earth_after_deg"] == pytest.approx(env["attitude_sun_earth_before_deg"], abs=1e-9)
    assert env["attitude_chain_ortho"] < 1e-12
    assert np.linalg.norm(env["hero_sun_dir_stage"]) == pytest.approx(1.0)
    assert np.linalg.norm(env["hero_earth_dir_stage"]) == pytest.approx(1.0)


def test_the_roll_turns_the_observatory_and_not_the_sun():
    """The one freedom the sunshield leaves open is a roll about the sun line, which by definition fixes it."""
    kwargs = dict(v1=[0, 0, 1], v3=[1, 0, 0], sun=[0.24, -0.95, 0.002], earth=[0.30, -0.95, 0.07])
    straight = _attitude_env(**kwargs)
    rolled = _attitude_env(roll=37.0, **kwargs)
    assert rolled["hero_sun_dir_stage"] == pytest.approx(straight["hero_sun_dir_stage"], abs=1e-12)
    assert rolled["hero_earth_dir_stage"] != pytest.approx(straight["hero_earth_dir_stage"], abs=1e-6), \
        "a roll about the sun line leaves every other direction where it was, so it is not being applied at all"


def test_a_pose_outside_the_field_of_regard_is_refused():
    index, cell = _frame()
    assert "lies outside the" in cell and "field of regard, so it is not a pose the observatory could hold" in cell, \
        "the declared pitch is never checked against the band that makes declaring it defensible"


def test_the_declared_direction_does_not_depend_on_the_epoch_and_the_irradiance_does():
    """The two factors the week 3 exposure study varies separately are separate here by construction."""
    kwargs = dict(v1=[0, 0, 1], v3=[1, 0, 0], earth=[0.30, -0.95, 0.07])
    january = _attitude_env(sun=[0.24, -0.95, 0.002], **kwargs)
    july = _attitude_env(sun=[-0.26, 0.94, -0.004], **kwargs)
    assert january["hero_sun_dir_stage"] == pytest.approx(july["hero_sun_dir_stage"], abs=1e-12), \
        "the staged direction moves with the epoch, so the declared attitude is not a declared attitude"
    assert january["hero_sun_dir_ecliptic"] != pytest.approx(july["hero_sun_dir_ecliptic"]), \
        "the ecliptic direction is no longer carried beside the staged one"


# ------------------------------------------------------------------ everything is lit by the same direction

def test_the_render_specification_carries_the_staged_direction():
    _, spec = nbsource.cell_containing(SPEC_CELL)
    assert '"sun_dir": hero_sun_dir_stage' in spec and '"earth_dir": hero_earth_dir_stage' in spec, \
        "the render specification still hands every instrument the raw ecliptic vector"


def test_nothing_downstream_of_the_frame_still_reads_the_raw_ecliptic_vector_as_a_stage_vector():
    frame_index, _ = _frame()
    offenders = []
    for index, source in nbsource.code_cells():
        if index <= frame_index:
            continue
        for line in source.splitlines():
            if re.search(r"\bhero_(sun|earth)_dir\b(?!_)", line) and "hero_sun_dir_ecliptic" not in line:
                offenders.append((index, line.strip()[:100]))
    assert not offenders, f"cells still using the pre-chain direction after the chain exists: {offenders}"


def test_the_frame_is_measured_before_the_first_thing_it_lights():
    frame_index, _ = _frame()
    plates_index, _ = nbsource.cell_containing("def author_plate(")
    spec_index, _ = nbsource.cell_containing(SPEC_CELL)
    assert frame_index < plates_index < spec_index, \
        "the material swatches are turned before the direction they should face exists"


def test_the_attitude_state_names_the_choice_that_was_made():
    _, verification = _ephemeris()
    assert 'frame_attitude_state = "frame_attitude_declared_synthetic"' in verification, \
        "the state still reads as though no pose had been chosen"
    assert '"attitude": lighting_attitude' in verification, \
        "the frame record does not carry the pose the run was lit at"


def test_the_verification_exercises_the_pose_the_renderer_uses():
    """A test that invents its own rotation verifies a chain nothing renders through."""
    _, verification = _ephemeris()
    assert "minimal_rotation(to_sun, attitude_sun_in_obs)" in verification, \
        "the per-epoch verification still builds a second pose of its own"
    assert "LIGHTING_ATTITUDE_ROLL_DEG" in verification


def test_the_lighting_model_publishes_both_frames():
    _, cell = _frame()
    for key in ("direction_to_sun_ecliptic", "direction_to_earth_ecliptic"):
        assert key in cell, f"the rewritten lighting model drops {key}, so the epoch's own direction is no longer recoverable"
    assert 'lighting_model["attitude"] = lighting_attitude' in cell
    assert "declared synthetic attitude" in cell and "not an epoch-correct one" in cell, \
        "the artifact does not say the pose is synthetic, which is the whole point of declaring it"
