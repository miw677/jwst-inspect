"""The frame the ephemeris is in is measured from the ephemeris, and the pose the scene is lit at is chosen out loud.

Two things were left implicit around the lighting geometry, and neither was wrong so much as unstated.

The first is the reference frame of the Horizons tables. `ephemeris_manifest.csv` recorded a file name, a row
count, a byte count, a digest and a timestamp. Which reference plane, which centre and which target produced
those rows appeared nowhere, and the word "ecliptic" in `lighting_model.json` was a label this notebook asserted
rather than one the data carried. A reviewer had to infer the frame from arithmetic on a z-component. The
tables can answer all three questions themselves, so here they are made to: the target from the column every row
carries, the centre from the range band each file occupies, the units from the light-time identity, and the
reference plane from the tilt of the fitted orbital plane against the frame's own pole, which separates the
ecliptic from the equatorial answer by the obliquity.

The second is the observatory's attitude. With no attitude source, the ecliptic-to-observatory rotation is
undefined, and the previous run handed the raw ecliptic sun vector to a stage-frame light, which is the identity
by omission. Identity is as defensible as any other choice, but it is still a choice, and making it silently
meant the measured observatory-to-stage rotation was never on the path any photon took. This run declares the
pose instead: a pitch inside the field of regard and a roll about the sun line, named as synthetic in the
lighting specification, composed with the measured rotation, and applied to the epoch's own direction. The
chain then runs end to end, and the two factors the week 3 exposure experiment needs to vary separately -
irradiance from the range, direction from the attitude - are separate by construction.

Moving the measurement earlier also settles a transpose. `np.stack([v1, v2, v3])` with the triad expressed in
stage coordinates is the stage-to-observatory rotation, not its inverse, and it was named and used as both: as
`obs_to_stage @ shield_normal` it was the former and correct, and in the chain it was the latter and inverted.
Nothing caught it because a rotation preserves angles whichever way it is applied, and no published direction
went through the chain. Both directions now exist under names that say which is which.
"""
from __future__ import annotations

from nbedit import Notebook

KNOB_CELL = "FRAME_FIELD_OF_REGARD_DEG = tuple("
LABEL_AUDIT = "# Label audit, scored against a reference the matcher cannot see."
EPHEMERIS_CELL = "# Load both Horizons ephemeris files into GPU dataframes"
PLATES_CELL = 'def author_plate(stage, name, y_offset, tex_file, facing):'
SPEC_CELL = "LIGHTING_SPEC = {"
LIGHTING_CELL = "# Derive the illumination budget from measured spectra and the measured ephemeris."
HERO_FIGURE_CELL = 'save_fig(fig2, "hero_frame.png"'
CONTENTS = "- [8.2.1 Semantics Layer: Class Claims & Zone Radii](#sec8-2-1)"

FRAME_HEAD = "frame_xform_cache = UsdGeom.XformCache()"
FRAME_TAIL = "display(frame_geometry_df)\n"
HELPERS_HEAD = "def rotation_matrix_axis_angle(axis, angle_rad):"
HELPERS_TAIL = "    return obs_to_stage @ (ecl_to_obs @ np.asarray(vec_ecliptic, dtype=np.float64))\n"

SECTION_MOVES = [
    ("8.2.9 Remediation Table & Week 3 Rebuild Queue", "sec8-2-9", "8.2.10", "sec8-2-10"),
    ("8.2.8 Omniverse Asset Validator (Kit Lane)", "sec8-2-8", "8.2.9", "sec8-2-9"),
    ("8.2.7 Contract Rules & In-Kernel Validation", "sec8-2-7", "8.2.8", "sec8-2-8"),
    ("8.2.6 Semantic Colors & Check Stage Table", "sec8-2-6", "8.2.7", "sec8-2-7"),
    ("8.2.5 Material Plates & Check Stage Wrappers", "sec8-2-5", "8.2.6", "sec8-2-6"),
    ("8.2.4 Check Stage Overlay & Zone Shells", "sec8-2-4", "8.2.5", "sec8-2-5"),
]
NEW_HEADING = "8.2.4 The Measured Observatory Frame & The Declared Attitude"

ATTITUDE_PROSE = '''

# The other leg of the chain: the observatory's attitude at the epoch, which is the rotation from the ecliptic
# frame the ephemeris is tabulated in to the observatory's own V1/V2/V3. No ephemeris table carries it, because
# it is an observing-schedule product, and this phase loads no schedule. What the previous run did with that
# absence was hand the raw ecliptic sun vector to a stage-frame light, which sets both legs of the chain to the
# identity without ever writing the word down. Identity is as defensible as any other pose when the real one is
# unknown; leaving it unstated is not, and it kept the rotation measured just above off the path any photon
# took.
#
# So the pose is declared. The sunshield constraint is what makes a declared pose more than a guess: it pins the
# sun to a pitch band away from the boresight and leaves a roll about the sun line free, and any pitch inside
# that band is a pose the real observatory holds routinely. The declared pitch is the middle of the measured
# field of regard and the declared roll is zero, both as knobs, and the pose is named synthetic everywhere it
# appears. What this buys is not epoch correctness, which waits for week 7: it is that the direction the
# renderer receives is the epoch's own direction carried through a rotation this run measured, that the two
# factors the week 3 exposure study varies separately are separate here too (the range sets the irradiance, the
# attitude sets the direction), and that a frame error anywhere in the chain now changes a rendered image
# instead of hiding in a test.
LIGHTING_ATTITUDE_MODE = knob("LIGHTING_ATTITUDE_MODE", "synthetic_declared", str,
                              source_note="how the ecliptic-to-observatory rotation is obtained. synthetic_declared builds it from the two knobs below and labels every artifact it touches as a declared pose rather than an epoch-correct one; the week 7 G1-10S loader replaces it with a scheduled attitude and this knob becomes the record of which one a run used")
LIGHTING_ATTITUDE_PITCH_DEG = knob("LIGHTING_ATTITUDE_PITCH_DEG", round(sum(FRAME_FIELD_OF_REGARD_DEG) / 2.0, 3), float, units="degrees",
                                   source_note=f"the declared angle between the boresight and the sun line, the middle of the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree field of regard the sunshield permits. The midpoint is chosen because it is the one value in the band that no edge case is near, and the band is measured from the same shield geometry that resolved the boresight sign")
LIGHTING_ATTITUDE_ROLL_DEG = knob("LIGHTING_ATTITUDE_ROLL_DEG", 0.0, float, units="degrees",
                                  source_note="the declared roll about the sun line, the one degree of freedom the sunshield constraint leaves open. It does not move the sun in the stage, which is why it costs nothing to fix at zero here; it orients the observatory about that line, and it is declared now so the week 7 loader replaces a stated value rather than an omission")

def minimal_rotation(source, target):
    """The rotation of least angle taking one unit vector onto another, which is a great-circle arc.

    The declared attitude needs a rotation that puts the sun where the pose says it is and does nothing else;
    any additional turn would be an undeclared choice smuggled in beside the declared one. The remaining freedom
    about the sun line is the roll, and it is applied separately and by name."""
    a = np.asarray(source, dtype=np.float64) / np.linalg.norm(source)
    b = np.asarray(target, dtype=np.float64) / np.linalg.norm(target)
    axis = np.cross(a, b)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:                                          # parallel or antiparallel: no arc, or any of them
        return np.eye(3) if float(a @ b) > 0 else rotation_matrix_axis_angle(
            np.cross(a, np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])), math.pi)
    return rotation_matrix_axis_angle(axis / axis_norm, math.acos(float(np.clip(a @ b, -1.0, 1.0))))

# Where the declared pose puts the sun, in the observatory's own frame: at the declared pitch from the boresight,
# on the minus-V3 side, which is the sunshield side, because V3 runs from the shield toward the optics.
_attitude_pitch = math.radians(LIGHTING_ATTITUDE_PITCH_DEG)
attitude_sun_in_obs = np.array([math.cos(_attitude_pitch), 0.0, -math.sin(_attitude_pitch)])
_hero_sun_ecliptic = np.asarray(hero_sun_dir, dtype=np.float64)
_hero_earth_ecliptic = np.asarray(hero_earth_dir, dtype=np.float64)
assert abs(np.linalg.norm(_hero_sun_ecliptic) - 1.0) < 1e-12 and abs(np.linalg.norm(_hero_earth_ecliptic) - 1.0) < 1e-12, (
    f"the epoch directions are not unit vectors (sun {np.linalg.norm(_hero_sun_ecliptic):.12f}, earth {np.linalg.norm(_hero_earth_ecliptic):.12f}); "
    f"every angle below would be read off a scaled cosine and the declared pitch would come out short of what it declares")
ecl_to_obs_declared = (rotation_matrix_axis_angle(attitude_sun_in_obs, math.radians(LIGHTING_ATTITUDE_ROLL_DEG))
                       @ minimal_rotation(_hero_sun_ecliptic, attitude_sun_in_obs))
hero_sun_dir_ecliptic = [float(v) for v in _hero_sun_ecliptic]
hero_earth_dir_ecliptic = [float(v) for v in _hero_earth_ecliptic]
hero_sun_dir_stage = [float(v) for v in stage_from_obs @ (ecl_to_obs_declared @ _hero_sun_ecliptic)]
hero_earth_dir_stage = [float(v) for v in stage_from_obs @ (ecl_to_obs_declared @ _hero_earth_ecliptic)]

# The pose does what it says, the chain is a rotation, and the epoch survives it. The last of these is the one
# worth stating: a rotation cannot change the angle between the sun line and the Earth line, so if the staged
# pair disagrees with the ecliptic pair the chain is not the rotation it claims to be.
attitude_placed_pitch_deg = math.degrees(math.acos(float(np.clip((ecl_to_obs_declared @ _hero_sun_ecliptic) @ np.array([1.0, 0.0, 0.0]), -1.0, 1.0))))
attitude_sun_earth_before_deg = math.degrees(math.acos(float(np.clip(_hero_sun_ecliptic @ _hero_earth_ecliptic, -1.0, 1.0))))
attitude_sun_earth_after_deg = math.degrees(math.acos(float(np.clip(np.asarray(hero_sun_dir_stage) @ np.asarray(hero_earth_dir_stage), -1.0, 1.0))))
attitude_chain_ortho = float(np.abs((stage_from_obs @ ecl_to_obs_declared) @ (stage_from_obs @ ecl_to_obs_declared).T - np.eye(3)).max())
attitude_moved_deg = math.degrees(math.acos(float(np.clip(_hero_sun_ecliptic @ np.asarray(hero_sun_dir_stage), -1.0, 1.0))))
assert abs(attitude_placed_pitch_deg - LIGHTING_ATTITUDE_PITCH_DEG) < 1e-9, f"the declared attitude puts the sun {attitude_placed_pitch_deg:.6f} degrees off the boresight against the {LIGHTING_ATTITUDE_PITCH_DEG} degrees it declares"
assert FRAME_FIELD_OF_REGARD_DEG[0] <= attitude_placed_pitch_deg <= FRAME_FIELD_OF_REGARD_DEG[1], f"the declared pitch {attitude_placed_pitch_deg:.3f} lies outside the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree field of regard, so it is not a pose the observatory could hold and declaring it would be worse than leaving the leg open"
assert attitude_chain_ortho < 1e-12 and abs(attitude_sun_earth_after_deg - attitude_sun_earth_before_deg) < FRAME_ANGLE_TOL_DEG, f"the declared chain changes the sun-Earth angle from {attitude_sun_earth_before_deg:.9f} to {attitude_sun_earth_after_deg:.9f} degrees, so it is not a rotation"

lighting_attitude = {
    "mode": LIGHTING_ATTITUDE_MODE, "epoch": HERO_EPOCH,
    "declared": {"pitch_from_boresight_deg": LIGHTING_ATTITUDE_PITCH_DEG, "roll_about_sun_line_deg": LIGHTING_ATTITUDE_ROLL_DEG,
                 "field_of_regard_deg": list(FRAME_FIELD_OF_REGARD_DEG), "sun_in_observatory_frame": attitude_sun_in_obs.tolist()},
    "ecliptic_to_observatory": ecl_to_obs_declared.tolist(),
    "stage_from_observatory": stage_from_obs.tolist(),
    "direction_to_sun": {"ecliptic": hero_sun_dir_ecliptic, "stage": hero_sun_dir_stage},
    "direction_to_earth": {"ecliptic": hero_earth_dir_ecliptic, "stage": hero_earth_dir_stage},
    "checks": {"placed_pitch_deg": attitude_placed_pitch_deg, "chain_orthonormality": attitude_chain_ortho,
               "sun_earth_angle_before_deg": attitude_sun_earth_before_deg, "sun_earth_angle_after_deg": attitude_sun_earth_after_deg,
               "sun_moved_from_ecliptic_deg": attitude_moved_deg},
    "honesty": ("a declared synthetic pose, not an epoch-correct one. The pitch and roll are knobs satisfying the sunshield "
                "constraint, not a scheduled attitude; every capture is labelled with the pose it was rendered at, and the "
                "week 7 G1-10S loader replaces this object without touching anything downstream of it"),
}
lighting_model["geometry"]["direction_to_sun"] = [round(v, 8) for v in hero_sun_dir_stage]
lighting_model["geometry"]["direction_to_earth"] = [round(v, 8) for v in hero_earth_dir_stage]
lighting_model["geometry"]["frame"] = (f"stage frame, reached from the Horizons ecliptic frame through the declared synthetic attitude "
                                       f"({LIGHTING_ATTITUDE_PITCH_DEG:g} degree pitch, {LIGHTING_ATTITUDE_ROLL_DEG:g} degree roll) and the "
                                       f"measured observatory-to-stage rotation; the ecliptic directions are kept beside these")
lighting_model["geometry"]["direction_to_sun_ecliptic"] = [round(v, 8) for v in hero_sun_dir_ecliptic]
lighting_model["geometry"]["direction_to_earth_ecliptic"] = [round(v, 8) for v in hero_earth_dir_ecliptic]
lighting_model["attitude"] = lighting_attitude
atomic_write_text(LIGHTING_MODEL_PATH, json.dumps(lighting_model, indent=2), producer="8.2.4 observatory frame",
                  sources=[DIR_REPORTS / "lighting_model.json"],
                  note="rewritten once the observatory frame exists: the published sun and Earth directions are the epoch's own, carried through the declared attitude and the measured rotation")
print(f"declared synthetic attitude: pitch {LIGHTING_ATTITUDE_PITCH_DEG:g} deg inside the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} deg field of regard, roll {LIGHTING_ATTITUDE_ROLL_DEG:g} deg about the sun line; the epoch sun line moves {attitude_moved_deg:.3f} deg from the ecliptic vector the earlier runs handed the light, and the sun-Earth angle survives the chain to {abs(attitude_sun_earth_after_deg - attitude_sun_earth_before_deg):.2e} deg")
display(Markdown(f"**Observation.** The observatory-to-stage rotation is a measurement rather than the identity placeholder the earliest runs carried, and it is now also on the path the light takes. V1 is the primary mirror array's fitted plane normal over {len(frame_mirror_paths)} reference-anchored segments, sign-resolved by the field of regard rather than by convention; V3 is the mirror-to-shield centroid displacement with its V1 component removed; V2 closes the triad. The result is orthonormal to {frame_orthonormality:.1e} with determinant {frame_determinant:+.6f}, sitting {frame_from_identity_deg:.3f} degrees off the identity, and two features that take no part in the construction agree with it: the sunshield's own fitted normal lands {frame_symmetry_residual_deg:.4f} degrees out of the V1-V3 plane against a {FRAME_SYMMETRY_TOL_DEG:.0f} degree tolerance, and the mid-boom deployment axis sits {frame_midboom_off_v2_deg:.4f} degrees off V2 against {FRAME_MIDBOOM_TOL_DEG:.0f}.\\n\\n"
                 f"The second leg is declared rather than measured, because it is an observing-schedule product and this phase loads no schedule. The pose is a {LIGHTING_ATTITUDE_PITCH_DEG:g} degree pitch between the boresight and the sun line, the middle of the field of regard, with a {LIGHTING_ATTITUDE_ROLL_DEG:g} degree roll about that line; both are knobs and both are labelled synthetic in `lighting_model.json`. Composing it with the measured rotation and applying the pair to the epoch's own Horizons direction moves the sun {attitude_moved_deg:.2f} degrees from the raw ecliptic vector earlier runs handed a stage-frame light, and preserves the sun-Earth angle to {abs(attitude_sun_earth_after_deg - attitude_sun_earth_before_deg):.1e} degrees, which is the statement that the chain is a rotation. Every render instrument below receives the staged direction, so a frame error anywhere in this chain now shows up in an image rather than only in a test.\\n\\n"
                 f"What this does not claim is epoch correctness. The range at the epoch sets the irradiance and the declared pose sets the direction, and keeping those two factors separate is what lets the week 3 exposure study vary one at a time; when week 7's G1-10S loader supplies a scheduled attitude, it replaces `lighting_attitude` and nothing downstream of it changes."))
'''


def _cut(source, head, tail):
    """The exact span of a cell from `head` through the end of `tail`, and the cell without it."""
    start = source.index(head)
    stop = source.index(tail, start) + len(tail)
    return source[start:stop], source[:start] + source[stop:]


def _move_the_measurement_to_where_the_light_is_built(nb: Notebook) -> None:
    index = nb.find(EPHEMERIS_CELL)
    source = nb.nb.cells[index].source
    frame_block, source = _cut(source, FRAME_HEAD, FRAME_TAIL)
    helpers, source = _cut(source, HELPERS_HEAD, HELPERS_TAIL)

    # The transpose. Rows of the stacked triad are the observatory basis expressed in stage coordinates, so the
    # matrix carries a stage vector into observatory components; the chain wanted the other one.
    frame_block = frame_block.replace(
        "obs_to_stage = np.stack([frame_v1, frame_v2, frame_v3])\n"
        "frame_orthonormality = float(np.abs(obs_to_stage @ obs_to_stage.T - np.eye(3)).max())\n"
        "frame_determinant = float(np.linalg.det(obs_to_stage))\n"
        "frame_from_identity_deg = math.degrees(math.acos(float(np.clip((np.trace(obs_to_stage) - 1.0) / 2.0, -1.0, 1.0))))\n",
        "# Rows are the observatory basis expressed in stage coordinates, so this matrix reads a stage vector into\n"
        "# observatory components, and its transpose is the one the ecliptic-to-stage chain needs. Both exist under\n"
        "# names that say which is which: a single matrix called obs_to_stage was used as each of them in turn, and\n"
        "# nothing caught it, because a rotation preserves angles applied either way and no published direction went\n"
        "# through the chain until now.\n"
        "obs_from_stage = np.stack([frame_v1, frame_v2, frame_v3])\n"
        "stage_from_obs = obs_from_stage.T\n"
        "frame_orthonormality = float(np.abs(obs_from_stage @ obs_from_stage.T - np.eye(3)).max())\n"
        "frame_determinant = float(np.linalg.det(obs_from_stage))\n"
        "frame_from_identity_deg = math.degrees(math.acos(float(np.clip((np.trace(obs_from_stage) - 1.0) / 2.0, -1.0, 1.0))))\n")
    frame_block = frame_block.replace("frame_shield_in_frame = obs_to_stage @ shield_normal",
                                      "frame_shield_in_frame = obs_from_stage @ shield_normal")
    helpers = helpers.replace(
        'def ecliptic_to_stage(vec_ecliptic, ecl_to_obs, obs_to_stage):\n'
        '    """Chain the ecliptic-to-observatory and observatory-to-stage rotations onto one ecliptic-frame vector."""\n'
        '    return obs_to_stage @ (ecl_to_obs @ np.asarray(vec_ecliptic, dtype=np.float64))\n',
        'def ecliptic_to_stage(vec_ecliptic, ecl_to_obs, stage_from_obs):\n'
        '    """Chain the ecliptic-to-observatory and observatory-to-stage rotations onto one ecliptic-frame vector."""\n'
        '    return stage_from_obs @ (ecl_to_obs @ np.asarray(vec_ecliptic, dtype=np.float64))\n')

    # What is left in the ephemeris cell is the loader and the verification, which is what its heading now says.
    source = source.replace(
        "# Frame-transform machinery, unit-tested with two independent implementations, and then the observatory-to-stage\n"
        "# leg itself, measured. The chain is ecliptic to observatory to stage. Its machinery is proven the way it always\n"
        "# was, matrix path against quaternion path over orthonormality, norm preservation and round trips at real epochs.\n"
        "# What changed is the second leg: it was np.eye(3) with the state written down as pending, which is a placeholder\n"
        "# wearing a measurement's clothes. V1/V2/V3 are physical features of the deployed observatory, so on an asset\n"
        "# that carries the deployed configuration they are measurable, and below they are measured, sign-resolved by the\n"
        "# field of regard, checked against two features that did not build them, and verified on real directions.\n"
        "# The observatory-to-stage rotation, measured from the delivered geometry rather than assumed to be the\n"
        "# identity. V1/V2/V3 is the observatory's own frame: V1 is the boresight along the optical axis, V3 lies in\n"
        "# the plane of symmetry from the sunshield toward the optics, and V2 completes a right-handed triad along the\n"
        "# mid-boom deployment direction. Each is a physical feature of the built observatory, so each is measurable\n"
        "# on an asset that carries the deployed configuration, and the previous np.eye(3) was a placeholder that\n"
        "# could neither pass nor fail. The membership comes from the independent class reference above, so the frame\n"
        "# rests on the material and assembly anchors rather than on the leaf names.\n",
        "# The chain the light already travels, verified here on real directions. Section 8.2.4 measured the\n"
        "# observatory-to-stage rotation from the delivered geometry and declared the attitude that precedes it, and\n"
        "# every render since has used the product of the two. What this section adds is the evidence: the rotation\n"
        "# machinery proven twice over, matrix path against quaternion path, and then the whole chain applied to three\n"
        "# non-collinear directions drawn from two separate Horizons tables across the mission span. Verifying it here\n"
        "# rather than where it is built is deliberate: the tables the verification needs are the ones this cell loads.\n")
    source = source.replace("v_stage_a = ecliptic_to_stage(v_ecl, m_matrix, obs_to_stage)\n",
                            "v_stage_a = ecliptic_to_stage(v_ecl, m_matrix, stage_from_obs)\n")
    source = source.replace("v_stage_b = ecliptic_to_stage(v_ecl, m_quat, obs_to_stage)\n",
                            "v_stage_b = ecliptic_to_stage(v_ecl, m_quat, stage_from_obs)\n")
    source = source.replace("round_trip = float(np.abs(m_matrix.T @ (obs_to_stage.T @ v_stage_a) - v_ecl).max())\n",
                            "round_trip = float(np.abs(m_matrix.T @ (stage_from_obs.T @ v_stage_a) - v_ecl).max())\n")
    source = source.replace("    chain = obs_to_stage @ ecl_to_obs\n", "    chain = stage_from_obs @ ecl_to_obs\n")
    # The per-epoch verification pose becomes the declared one, so the chain that is verified is the chain that renders.
    source = source.replace(
        "    # A pose the observatory could actually hold at this epoch: the sunshield normal on the sun line and the\n"
        "    # boresight pitched to the middle of the field of regard, rotating about the sun-Earth normal.\n"
        "    ecl_to_obs = rotation_matrix_axis_angle(third, math.radians(sum(FRAME_FIELD_OF_REGARD_DEG) / 2.0))\n",
        "    # The declared attitude, rebuilt at this epoch from this epoch's own sun line, so what is verified over the\n"
        "    # mission span is the pose the renderer is actually using rather than a second pose invented for the test.\n"
        "    ecl_to_obs = (rotation_matrix_axis_angle(attitude_sun_in_obs, math.radians(LIGHTING_ATTITUDE_ROLL_DEG))\n"
        "                  @ minimal_rotation(to_sun, attitude_sun_in_obs))\n")
    nb.nb.cells[index].source = source
    nb.edits += 1

    heading, code = nb.find("### 8.2.3 Label Audit Against An Independent Reference"), nb.find(LABEL_AUDIT)
    assert code == heading + 1, "the label audit heading and its cell are not adjacent, so the new section cannot be placed after them"
    nb.insert_after(LABEL_AUDIT, [
        ("markdown", f'<a id="sec8-2-4"></a>\n### {NEW_HEADING}\n\n'
                     "The observatory's frame is a physical feature of the deployed vehicle, so on an asset that carries the deployed "
                     "configuration it is measurable rather than conventional, and it is measured here: V1 from the primary mirror array's "
                     "fitted plane with its sign resolved by the field of regard, V3 from the mirror-to-shield centroid displacement, V2 "
                     "closing the triad, and two features that take no part in the construction checked against the result. The attitude that "
                     "precedes it in the chain is not measurable from anything this phase loads, so it is declared instead, as a pitch and a "
                     "roll the sunshield constraint permits, and composed with the measured rotation to give the direction every render "
                     "instrument below is lit from. This sits before the render lanes because that is what makes it load-bearing: the pose is "
                     "on the path the light takes rather than in a test beside it."),
        ("code", frame_block + "\n" + helpers + ATTITUDE_PROSE),
    ])


def _renumber(nb: Notebook) -> None:
    """8.2.4 through 8.2.9 shift by one, in the headings, the anchors and the contents list."""
    for old_heading, old_anchor, new_number, new_anchor in SECTION_MOVES:
        title = old_heading.split(" ", 1)[1]
        nb.sub(f'<a id="{old_anchor}"></a>\n### {old_heading}', f'<a id="{new_anchor}"></a>\n### {new_number} {title}')
        nb.sub(f"- [{old_heading}](#{old_anchor})", f"- [{new_number} {title}](#{new_anchor})", cell=CONTENTS)
    nb.sub("    - [8.2.3 Label Audit Against An Independent Reference](#sec8-2-3)\n",
           "    - [8.2.3 Label Audit Against An Independent Reference](#sec8-2-3)\n"
           f"    - [{NEW_HEADING}](#sec8-2-4)\n", cell=CONTENTS)
    nb.sub('<a id="sec8-5-4"></a>\n### 8.5.4 Ephemeris Loader & The Measured Observatory Frame',
           '<a id="sec8-5-4"></a>\n### 8.5.4 Ephemeris Loader & Frame Chain Verification')
    nb.sub("- [8.5.4 Ephemeris Loader & The Measured Observatory Frame](#sec8-5-4)",
           "- [8.5.4 Ephemeris Loader & Frame Chain Verification](#sec8-5-4)", cell=CONTENTS)


def _every_instrument_reads_the_staged_direction(nb: Notebook) -> None:
    """The four places that lit or oriented something from the raw ecliptic vector."""
    nb.sub('author_plate(mat_stage, "GoldPlate", -1.2, plate_maps[0], hero_sun_dir)\n'
           'author_plate(mat_stage, "ShieldPlate", 1.2, plate_maps[1], hero_sun_dir)\n',
           'author_plate(mat_stage, "GoldPlate", -1.2, plate_maps[0], hero_sun_dir_stage)\n'
           'author_plate(mat_stage, "ShieldPlate", 1.2, plate_maps[1], hero_sun_dir_stage)\n')
    nb.sub('mdl_pair_facing = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, -1, 0), Gf.Vec3d(*hero_sun_dir).GetNormalized()))',
           'mdl_pair_facing = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, -1, 0), Gf.Vec3d(*hero_sun_dir_stage).GetNormalized()))')
    nb.sub('swatch_facing = {"direction_to_sun": [round(float(v), 6) for v in hero_sun_dir], "epoch": HERO_EPOCH,',
           'swatch_facing = {"direction_to_sun": [round(float(v), 6) for v in hero_sun_dir_stage], "epoch": HERO_EPOCH,')
    nb.sub('print(f"material swatches turned to face the epoch Sun at {np.array2string(np.array(hero_sun_dir), precision=4)}: "',
           'print(f"material swatches turned to face the epoch Sun at {np.array2string(np.array(hero_sun_dir_stage), precision=4)}: "')

    nb.sub('"sun_intensity": SUN_INTENSITY_PHYSICAL, "sun_angle_deg": sun_angular_diameter_deg, "sun_dir": hero_sun_dir,',
           '"sun_intensity": SUN_INTENSITY_PHYSICAL, "sun_angle_deg": sun_angular_diameter_deg, "sun_dir": hero_sun_dir_stage,',
           cell=SPEC_CELL)
    nb.sub('"earth_dir": hero_earth_dir,', '"earth_dir": hero_earth_dir_stage,', cell=SPEC_CELL)

    nb.sub('save_fig(fig2, "hero_frame.png", data={"hero_png": hero_path.name, "epoch": HERO_EPOCH, "sun_dir": hero_sun_dir,',
           'save_fig(fig2, "hero_frame.png", data={"hero_png": hero_path.name, "epoch": HERO_EPOCH, "sun_dir": hero_sun_dir_stage,')

    # The overlay arrow points where the light comes from, so it moves with it.
    nb.sub("arrow_start = target_center + Gf.Vec3d(*hero_sun_dir) * envelope_radius_units * 1.6\n"
           'author_line(overlay_edit, "/World/Overlay/SunVector", arrow_start, target_center + Gf.Vec3d(*hero_sun_dir) * envelope_radius_units * 1.1, axis_len * 0.012, (1.0, 0.85, 0.2))\n',
           "arrow_start = target_center + Gf.Vec3d(*hero_sun_dir_stage) * envelope_radius_units * 1.6\n"
           'author_line(overlay_edit, "/World/Overlay/SunVector", arrow_start, target_center + Gf.Vec3d(*hero_sun_dir_stage) * envelope_radius_units * 1.1, axis_len * 0.012, (1.0, 0.85, 0.2))\n')
    nb.sub("tip_rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), (-Gf.Vec3d(*hero_sun_dir)).GetNormalized())\n"
           "tip_xf = Gf.Matrix4d().SetRotate(tip_rot)\n"
           "tip_xf.SetTranslateOnly(target_center + Gf.Vec3d(*hero_sun_dir) * envelope_radius_units * 1.1)\n",
           "tip_rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), (-Gf.Vec3d(*hero_sun_dir_stage)).GetNormalized())\n"
           "tip_xf = Gf.Matrix4d().SetRotate(tip_rot)\n"
           "tip_xf.SetTranslateOnly(target_center + Gf.Vec3d(*hero_sun_dir_stage) * envelope_radius_units * 1.1)\n")
    nb.sub('_eph_sun_dir = [float(v) for v in cp.asnumpy(sun_vec[epoch_idx])]\n'
           '_sun_dir_disagreement = float(np.abs(np.array(_eph_sun_dir) - np.array(hero_sun_dir)).max())\n',
           '_eph_sun_dir = [float(v) for v in cp.asnumpy(sun_vec[epoch_idx])]\n'
           '_sun_dir_disagreement = float(np.abs(np.array(_eph_sun_dir) - np.array(hero_sun_dir_ecliptic)).max())\n')
    nb.sub('print(f"overlay sun arrow authored for epoch {HERO_EPOCH} (ecliptic-frame unit vector {np.array2string(np.array(hero_sun_dir), precision=4)} applied in the stage frame; the V1/V2/V3 mapping is measured below, but the attitude that would place this arrow epoch-correctly is a scheduling input this phase does not load)")',
           'print(f"overlay sun arrow authored for epoch {HERO_EPOCH} at the stage direction {np.array2string(np.array(hero_sun_dir_stage), precision=4)}, which is the ecliptic vector {np.array2string(np.array(hero_sun_dir_ecliptic), precision=4)} carried through the declared {LIGHTING_ATTITUDE_PITCH_DEG:g}-degree attitude and the measured observatory-to-stage rotation; the pose is synthetic and declared, not scheduled")')

    nb.sub('                 "frame": "Horizons ecliptic frame, applied in the stage frame pending the V1/V2/V3 mapping"},',
           '                 "frame": "Horizons ecliptic frame; section 8.2.4 rewrites this record with the stage-frame directions the renderer receives, once the observatory frame it needs has been measured"},',
           cell=LIGHTING_CELL)


def _the_results_record_names_both_rotations(nb: Notebook) -> None:
    """results.json carried one matrix under a name that described the other direction."""
    nb.sub('               "observatory_to_stage": obs_to_stage.tolist(), "degrees_from_identity": frame_from_identity_deg,\n',
           '               "observatory_to_stage": stage_from_obs.tolist(), "stage_to_observatory": obs_from_stage.tolist(),\n'
           '               "degrees_from_identity": frame_from_identity_deg,\n'
           '               "attitude": {"mode": LIGHTING_ATTITUDE_MODE, "pitch_deg": LIGHTING_ATTITUDE_PITCH_DEG, "roll_deg": LIGHTING_ATTITUDE_ROLL_DEG,\n'
           '                            "sun_moved_from_ecliptic_deg": attitude_moved_deg},\n')


def _the_frame_states_say_what_changed(nb: Notebook) -> None:
    """The attitude state stops meaning `nothing was chosen` and starts meaning `this was chosen`."""
    nb.sub('frame_attitude_state = "frame_attitude_unscheduled"\n',
           'frame_attitude_state = "frame_attitude_declared_synthetic" if LIGHTING_ATTITUDE_MODE == "synthetic_declared" else "frame_attitude_unscheduled"\n')
    nb.sub('    "attitude_gap": "the ecliptic-to-observatory leg is the observatory\'s attitude at an epoch, which the sunshield constraint pins only to a pitch band and a roll about the sun line; it is a scheduling product, not an ephemeris one, so captures are labelled with the pose they were rendered at rather than as epoch-correct until an attitude source is loaded in week 7",\n',
           '    "attitude": lighting_attitude,\n'
           '    "attitude_gap": "the ecliptic-to-observatory leg is the observatory\'s attitude at an epoch, which the sunshield constraint pins only to a pitch band and a roll about the sun line; it is a scheduling product, not an ephemeris one. This run declares a pose inside that band instead of leaving the leg implicitly the identity, so the chain is exercised end to end and the measured rotation is on the path the light takes, but the captures are still labelled with the pose they were rendered at rather than as epoch-correct until week 7 loads a schedule",\n')


def _horizons_query_in_the_manifest(nb: Notebook) -> None:
    """The three query parameters, each answered by the tables rather than asserted beside them."""
    nb.sub('FRAME_ANGLE_TOL_DEG = knob("FRAME_ANGLE_TOL_DEG"',
           'EPH_OBLIQUITY_DEG = knob("EPH_OBLIQUITY_DEG", 23.439291, float, units="degrees", source_note="mean obliquity of the ecliptic at J2000, IAU 2006 precession model. It is not used to transform anything: it is the separation between the two answers Horizons could have given for the reference plane, and it is what makes reading that plane off the data a measurement with a margin rather than a label")\n'
           'EPH_REFPLANE_TOL_DEG = knob("EPH_REFPLANE_TOL_DEG", 1.0, float, units="degrees", source_note="how far the fitted orbital-plane normal of the heliocentric trajectory may tilt from the frame\'s own pole before the tables stop being ecliptic. The measured tilt is 0.0041 degrees and the equatorial alternative would be 23.44, so a one-degree bar sits two hundred times above the measurement and twenty times below the wrong answer")\n'
           'EPH_LIGHT_TIME_AU_PER_DAY = knob("EPH_LIGHT_TIME_AU_PER_DAY", 173.1446326846693, float, units="au/day", source_note="speed of light in the units Horizons tabulates, from the IAU 2012 astronomical unit and the defined metre-per-second. Dividing each row\'s range by its light time must reproduce it, which is what proves the distance column is in astronomical units and the light-time column in days rather than either being labelled by convention")\n'
           'FRAME_ANGLE_TOL_DEG = knob("FRAME_ANGLE_TOL_DEG"',
           cell=KNOB_CELL)

    nb.sub(
        "# Persist the parquet artifacts with manifest rows; these seed the week 7 epoch environment loader.\n"
        "eph_manifest_rows = []\n"
        "for center, df in eph_frames.items():\n",

        "# What query produced these tables. The manifest used to record a file name, a row count, a byte count, a\n"
        "# digest and a timestamp, which identifies the bytes and says nothing about what they mean: the reference\n"
        "# plane, the centre and the target appeared nowhere, and the word ecliptic in the lighting model was a label\n"
        "# this notebook asserted. A reviewer had to infer the frame by arithmetic on a z-component. All three are\n"
        "# readable from the tables themselves, so none of them is asserted here.\n"
        "#\n"
        "# The target is the one column every row carries. The centre is the range band each file occupies, which is\n"
        "# not a subtle discriminator: heliocentric is about an astronomical unit and geocentric at L2 is about a\n"
        "# hundredth of one. The units are the light-time identity, range divided by light time reproducing the speed\n"
        "# of light, which fails unless the distance is in astronomical units and the time in days. And the reference\n"
        "# plane is the tilt of the trajectory's own fitted plane against the frame's pole: Horizons would return the\n"
        "# same states in an equatorial frame tilted by the obliquity, so the two candidate answers sit 23.44 degrees\n"
        "# apart and the measurement lands on one of them with room to spare.\n"
        "eph_query_rows = []\n"
        "for center, df in eph_frames.items():\n"
        "    _targets = sorted({str(t) for t in df[\"targetname\"].to_pandas().unique()})\n"
        "    assert len(_targets) == 1, f\"the {center}-centered table carries {len(_targets)} target names, so it is more than one query's output: {_targets}\"\n"
        "    _xyz = np.stack([cp.asnumpy(cp.asarray(df[c].to_cupy())) for c in (\"x\", \"y\", \"z\")], axis=1).astype(np.float64)\n"
        "    _range = cp.asnumpy(cp.asarray(df[\"range\"].to_cupy())).astype(np.float64)\n"
        "    _light = cp.asnumpy(cp.asarray(df[\"lighttime\"].to_cupy())).astype(np.float64)\n"
        "    _c_implied = float(np.median(_range / _light))\n"
        "    _c_error = abs(_c_implied - EPH_LIGHT_TIME_AU_PER_DAY) / EPH_LIGHT_TIME_AU_PER_DAY\n"
        "    # The trajectory's own plane, from the singular value decomposition of the centred positions. The\n"
        "    # geocentric file is a halo orbit about L2 and does not lie in one plane, so the discriminator is run on\n"
        "    # the heliocentric file and the geocentric one inherits the frame it must share with it: the cross-file\n"
        "    # physics check above already proved the two are expressed in one frame, because subtracting them\n"
        "    # reproduces Earth's heliocentric distance and would not if they were not.\n"
        "    _, _plane_singular, _plane_basis = np.linalg.svd(_xyz - _xyz.mean(axis=0), full_matrices=False)\n"
        "    _tilt_deg = math.degrees(math.acos(min(1.0, abs(float(_plane_basis[2] @ np.array([0.0, 0.0, 1.0]))))))\n"
        "    eph_query_rows.append({\n"
        "        \"center\": center, \"file\": sorted(EPHEMERIS_DIR.glob(f\"*_{center}_*.csv\"))[0].name,\n"
        "        \"command\": _targets[0], \"center_measured_range_au\": f\"{_range.min():.6f} to {_range.max():.6f}\",\n"
        "        \"implied_speed_of_light_au_per_day\": round(_c_implied, 6), \"light_time_identity_error\": _c_error,\n"
        "        \"orbit_plane_tilt_from_pole_deg\": round(_tilt_deg, 6), \"plane_flatness\": float(_plane_singular[2] / _plane_singular[0]),\n"
        "        \"rows\": len(df), \"start\": str(df[\"datetime_str\"].iloc[0]), \"stop\": str(df[\"datetime_str\"].iloc[-1]),\n"
        "        \"step_hours\": round(float((df[\"datetime_jd\"].diff().median()) * 24.0), 6)})\n"
        "    assert _c_error < 1e-6, f\"dividing the {center}-centered table's range by its light time gives {_c_implied:.6f} au/day against the {EPH_LIGHT_TIME_AU_PER_DAY:.6f} the speed of light is in those units, an error of {_c_error:.2e}; the distance column is not in astronomical units, the light-time column is not in days, or the two are not the same quantity\"\n"
        "eph_helio = next(r for r in eph_query_rows if r[\"center\"] == \"sun\")\n"
        "eph_refplane_tilt_deg = eph_helio[\"orbit_plane_tilt_from_pole_deg\"]\n"
        "assert eph_refplane_tilt_deg <= EPH_REFPLANE_TOL_DEG, f\"the heliocentric trajectory's fitted plane tilts {eph_refplane_tilt_deg:.4f} degrees from the frame's pole against a {EPH_REFPLANE_TOL_DEG} degree bar; at {EPH_OBLIQUITY_DEG} degrees these tables would be Horizons' equatorial frame rather than its ecliptic one, and every direction this run publishes would be out by the obliquity\"\n"
        "eph_refplane = \"ecliptic\"\n"
        "eph_query = {\n"
        "    \"service\": \"JPL Horizons, read through astroquery.jplhorizons.Horizons(...).vectors()\",\n"
        "    \"COMMAND\": eph_helio[\"command\"], \"refplane\": eph_refplane,\n"
        "    \"CENTER\": {\"sun\": \"@sun, the solar system's star as the origin\", \"earth\": \"@399, Earth as the origin\"},\n"
        "    \"units\": \"au and au/day, from the light-time identity rather than from the column headings\",\n"
        "    \"start\": eph_helio[\"start\"], \"stop\": eph_helio[\"stop\"], \"step_hours\": eph_helio[\"step_hours\"],\n"
        "    \"how_each_field_was_established\": {\n"
        "        \"COMMAND\": \"the targetname column, identical on every row of both files\",\n"
        "        \"CENTER\": \"the range band each file occupies: \" + \"; \".join(f\"{r['center']} {r['center_measured_range_au']} au\" for r in eph_query_rows),\n"
        "        \"refplane\": f\"the heliocentric trajectory's fitted orbital plane tilts {eph_refplane_tilt_deg:.4f} degrees from this frame's pole. An equatorial frame would put it at the {EPH_OBLIQUITY_DEG} degree obliquity, so the two candidates are separated by four orders of magnitude in this measurement\",\n"
        "        \"units\": f\"range divided by light time is {eph_helio['implied_speed_of_light_au_per_day']:.6f}, the speed of light in au per day to {eph_helio['light_time_identity_error']:.1e}\",\n"
        "        \"cadence\": \"the median difference of the Julian date column\"},\n"
        "    \"not_established_here\": \"the exact API call, its epoch handling and its aberration setting are not recoverable from the tables; what is recoverable is what the tables mean, which is what a consumer of them needs\",\n"
        "}\n"
        "eph_query_df = dframe(\"ephemeris query\", eph_query_rows)\n"
        "atomic_write_text(DIR_REPORTS / \"ephemeris_provenance.json\", json.dumps(eph_query, indent=2, default=str),\n"
        "                  producer=\"8.5.4 ephemeris loader\", sources=sorted(EPHEMERIS_DIR.glob(\"*.csv\")),\n"
        "                  note=\"the Horizons query these tables came from, every field read off the tables rather than asserted beside them\")\n"
        "\n"
        "# Persist the parquet artifacts with manifest rows; these seed the week 7 epoch environment loader.\n"
        "eph_manifest_rows = []\n"
        "for center, df in eph_frames.items():\n")

    nb.sub(
        '    eph_manifest_rows.append({"file": pq.name, "rows": len(df), "bytes": pq.stat().st_size, "sha256": sha256_file(pq), "created_utc": utc_now()})\n',
        '    _query = next(r for r in eph_query_rows if r["center"] == center)\n'
        '    eph_manifest_rows.append({"file": pq.name, "rows": len(df), "bytes": pq.stat().st_size, "sha256": sha256_file(pq), "created_utc": utc_now(),\n'
        '                              "horizons_command": _query["command"], "horizons_center": eph_query["CENTER"][center],\n'
        '                              "horizons_refplane": eph_refplane, "horizons_units": eph_query["units"],\n'
        '                              "horizons_start": _query["start"], "horizons_stop": _query["stop"], "horizons_step_hours": _query["step_hours"],\n'
        '                              "refplane_evidence_deg": _query["orbit_plane_tilt_from_pole_deg"],\n'
        '                              "units_evidence_au_per_day": _query["implied_speed_of_light_au_per_day"]})\n')

    nb.sub(
        '    {"check": "median cadence (hours)", "measured": f"{step_hours:.2f}", "expected": f"{EPH_STEP_HOURS}", "ok": bool(math.isclose(step_hours, EPH_STEP_HOURS, rel_tol=1e-6))},\n'
        '])\n',
        '    {"check": "median cadence (hours)", "measured": f"{step_hours:.2f}", "expected": f"{EPH_STEP_HOURS}", "ok": bool(math.isclose(step_hours, EPH_STEP_HOURS, rel_tol=1e-6))},\n'
        '])\n')

    nb.sub(
        'display(eph_checks)\n'
        'display(dframe("sample", sample_rows))\n',
        'display(eph_checks)\n'
        'display(eph_query_df)\n'
        'display(dframe("sample", sample_rows))\n')

    nb.sub(
        'display(Markdown(f"**Observation.** Ephemeris ingestion and normalization validated: {rows_total} vectors at {step_hours:.2f}h cadence, unit-norm error {norm_err:.2e}, and the cross-file physics check reproduces Earth\'s heliocentric distance at {cross_min:.4f} to {cross_max:.4f} AU inside the {EARTH_ORBIT_BAND_AU} band, which the single-file checks could not prove. Direction, frame, and epoch conventions are not yet independently validated; that comparison against an independent Horizons query or the project space tools is week 7 loader scope."))\n',
        'display(Markdown(f"**Observation.** Ephemeris ingestion and normalization validated: {rows_total} vectors at {step_hours:.2f}h cadence, unit-norm error {norm_err:.2e}, and the cross-file physics check reproduces Earth\'s heliocentric distance at {cross_min:.4f} to {cross_max:.4f} AU inside the {EARTH_ORBIT_BAND_AU} band, which the single-file checks could not prove.\\n\\n"\n'
        '                 f"The query behind the tables is now recorded, and every field of it is read off the tables rather than written beside them. The target is the `{eph_query[\'COMMAND\']}` that every row of both files carries. The centres are separated by four orders of magnitude in range, {eph_query_rows[0][\'center_measured_range_au\']} au against {eph_query_rows[1][\'center_measured_range_au\']}, so which file is heliocentric and which is geocentric is a measurement. The units are the light-time identity: range over light time is {eph_helio[\'implied_speed_of_light_au_per_day\']:.6f} against the {EPH_LIGHT_TIME_AU_PER_DAY:.6f} au per day the speed of light is in those units, to {eph_helio[\'light_time_identity_error\']:.1e}. And the reference plane is the heliocentric trajectory\'s own fitted plane, tilted {eph_refplane_tilt_deg:.4f} degrees from this frame\'s pole where Horizons\' equatorial alternative would put it at the {EPH_OBLIQUITY_DEG} degree obliquity, which is the difference between reading a label and measuring one.\\n\\n"\n'
        '                 f"What is still week 7 scope is comparison against an independent Horizons query or the project space tools; what is no longer open is having to infer the frame from arithmetic on a z-component."))\n')

    nb.sub('step_done("ephemeris_loader", rows=rows_total, cross_check=f"{cross_min:.3f}-{cross_max:.3f}AU")',
           'step_done("ephemeris_loader", rows=rows_total, cross_check=f"{cross_min:.3f}-{cross_max:.3f}AU", refplane=f"{eph_refplane} at {eph_refplane_tilt_deg:.4f}deg tilt")')
    nb.sub('record_artifact(eph_manifest_csv, note="ephemeris manifest")',
           'record_artifact(eph_manifest_csv, note="ephemeris manifest carrying the Horizons target, centre, reference plane and cadence, each with the measurement that established it")')


def apply(nb: Notebook) -> None:
    _horizons_query_in_the_manifest(nb)
    _move_the_measurement_to_where_the_light_is_built(nb)
    _renumber(nb)
    _every_instrument_reads_the_staged_direction(nb)
    _the_results_record_names_both_rotations(nb)
    _the_frame_states_say_what_changed(nb)
