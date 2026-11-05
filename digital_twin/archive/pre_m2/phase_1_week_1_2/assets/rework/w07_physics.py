#!/usr/bin/env python3
"""W7: physics beyond rest state.

The shipped smoke proves that a body at rest under zero gravity and zero initial velocity does not move, which is
necessary and very nearly tautological: the same result follows from PhysX doing nothing at all. This module makes the
physics lane measure the mass properties it authors.

Four things change. The mass citation is bundled into the run instead of being pointed at, and its scope is reconciled
against what the geometry represents. The mass distribution stops silently dropping degenerate groups and stops
pretending a point-mass sum is an inertia tensor, with the improvement quantified rather than asserted. Known forces
and torques are applied inside the container and the resulting velocities, displacements, rotations, momenta and
energy are compared against closed forms derived for the integrator PhysX actually uses. And the 1,600 convex hulls
are audited: how long they cook, how many overlap each other, what a step costs, and how far each collider level of
detail sits from the render geometry, measured by ray casting the same ray bundle against the cooked colliders and
against the triangles themselves with an NVIDIA Warp BVH.
"""


# ---------------------------------------------------------------------------------------------------- knobs
KNOBS = '''
# Tier 2 physics: the dynamics that make the mass properties measurable, and the collider audit. Every closed form
# below is the one for semi-implicit (symplectic) Euler at a fixed step, not the continuum solution, because that is
# the integrator PhysX runs; the continuum value is reported beside it so the discretization term is visible rather
# than hidden inside a tolerance.
PHYSICS_DYNAMICS = knob("PHYSICS_DYNAMICS", True, bool, source_note="run the tier-2 dynamics and collider audit in the same contained Kit session as the rest smoke; a Kit start costs minutes and the rest smoke costs seconds, so splitting them would double the dominant cost")
PHYSICS_PUSH_STEPS = knob("PHYSICS_PUSH_STEPS", moded(60, 30), int, units="steps", source_note="steps a constant force or torque is applied for; long enough that the integrated velocity is orders above solver noise, short enough that the body's own rotation does not change the world-frame inertia tensor inside the window")
PHYSICS_DRIFT_STEPS = knob("PHYSICS_DRIFT_STEPS", moded(120, 60), int, units="steps", source_note="unforced steps after each push, over which the trajectory must be ballistic and momentum must be conserved")
PHYSICS_TEST_ACCEL = knob("PHYSICS_TEST_ACCEL", 0.1, float, units="m/s^2", source_note="acceleration the linear test force is sized for, so the force is a measured fraction of the cited mass rather than a literal; 0.1 m/s^2 over a one-second push moves the observatory centimetres, which is far above solver noise and far below the stage extent")
PHYSICS_TARGET_OMEGA = knob("PHYSICS_TARGET_OMEGA", 0.02, float, units="rad/s", source_note="angular velocity each torque push is sized to reach, derived per axis from the measured world-frame inertia tensor; at 0.02 rad/s the body turns about half a degree inside the push window, so the world tensor is effectively constant across it")
PHYSICS_CLOSED_FORM_TOL = knob("PHYSICS_CLOSED_FORM_TOL", 0.01, float, units="fraction", source_note="ratified tolerance on the relative difference between measurement and closed form for the rate-and-displacement quantities: linear velocity, linear displacement, ballistic drift and angular velocity. Measured on the delivered overlay at 5.8e-7, 7.4e-8, 3.0e-7 and 2.1e-4 respectively, so the bar sits about fifty times above the worst of them and a breach is a mass-property, damping or frame fault rather than discretization")
PHYSICS_ROTATION_TOL = knob("PHYSICS_ROTATION_TOL", 0.02, float, units="fraction", source_note="tolerance on the rotation angle a torque push produces, held separately and looser than the rate bar because PhysX integrates orientation differently than it integrates position: the angle lands on the continuum half-alpha-t-squared (measured 6.8e-4 to 5.8e-3 across the three axes) rather than on the (1 + 1/n) form that position obeys to 7e-8. The residual grows with the axis' free precession inside the push window, which is a property of Euler's equations rather than of the asset")
PHYSICS_MOMENTUM_TOL = knob("PHYSICS_MOMENTUM_TOL", 0.002, float, units="fraction", source_note="ratified tolerance on linear-momentum drift and on the drift of the angular-momentum magnitude across the unforced window; measured 0.0 and 1.8e-5 on the delivered overlay")
PHYSICS_ENERGY_TOL = knob("PHYSICS_ENERGY_TOL", 0.002, float, units="fraction", source_note="ratified tolerance on rotational-plus-translational kinetic energy drift across the unforced window under no applied force; measured 1.3e-6 on the delivered overlay")
PHYSICS_MOMENTUM_VECTOR_TOL = knob("PHYSICS_MOMENTUM_VECTOR_TOL", 0.02, float, units="fraction", source_note="tolerance on the drift of the angular-momentum vector, which is reconstructed from the reported orientation and the body-frame tensor and so carries that reconstruction's error as well as the integrator's; measured 3.7e-5, deliberately looser than the magnitude bar, and a frame error shows up here as a whole-number multiple rather than a few percent")
PHYSICS_INERTIA_AGREE_TOL = knob("PHYSICS_INERTIA_AGREE_TOL", 1e-4, float, units="fraction", source_note="ratified tolerance between the mass and principal moments this notebook authors and the ones PhysX reports back after cooking; the mass came back exactly and the eigenvalues of the tensor PhysX returns matched the authored diagonal to 1.1e-6 on the delivered overlay, so this checks that the asset simulates what it claims and not that a solver is accurate")
PHYSICS_ZERO_MASS_GROUPS_MAX = knob("PHYSICS_ZERO_MASS_GROUPS_MAX", 0, int, units="groups", source_note="ratified ceiling on mass groups contributing zero mass; the previous revision logged a degenerate hull at info level and dropped that group out of the distribution invisibly, so the bar is zero and the fallbacks below exist to make it reachable")
PHYSICS_HULL_FALLBACK_FRAC_MAX = knob("PHYSICS_HULL_FALLBACK_FRAC_MAX", 0.05, float, units="fraction", source_note="ceiling on the share of mass groups whose volume comes from the joggled hull or the oriented-box fallback rather than a clean convex hull; a fallback is honest but it is also a signal about the source geometry, so it is counted and capped")
PHYSICS_INERTIA_METHOD_TIER2 = knob("PHYSICS_INERTIA_METHOD_TIER2", "component_point_mass_plus_hull_box", valid="component_point_mass|component_point_mass_plus_hull_box", source_note="each group contributes both its point mass about the assembly centre of mass and its own inertia about its own centroid, the latter as a uniform box of the group's principal extents; the point-mass-only sum it replaces implied a 1.15 m radius of gyration for a body 28 m across, which is not an approximation but an error")
PHYSICS_GYRATION_MIN_M = knob("PHYSICS_GYRATION_MIN_M", 3.0, float, units="m", source_note="floor on the radius of gyration implied by the authored inertia tensor; the observatory's bounding box is 28 by 15 by 12 m, so a body whose mass acts as if it sits inside 3 m of the centre of mass is reporting a distribution fault rather than a coarse approximation")
PHYSICS_DAMPING_REQUIRED = knob("PHYSICS_DAMPING_REQUIRED", 0.0, float, units="1/s", source_note="linear and angular damping authored on the rigid body and read back inside the container; free flight has no medium, and PhysX defaults angular damping to 0.05, which removes 1.3 percent of a one-second torque push and would be read as an inertia error")

# The collider audit and its fidelity-versus-cost level of detail selection.
PHYSICS_COLLIDER_LODS = knob("PHYSICS_COLLIDER_LODS", moded("boundingSphere;boundingCube;convexHull:8;convexHull:16;convexHull:255", "boundingCube;convexHull:8"), source_note="collider approximations compared, as approximation[:hullVertexLimit]. The authored level competes as its own row and is not repeated here; PhysX defaults the hull vertex limit to 64, so convexHull:64 would be that same row under another name. convexHull:255 is kept deliberately even though it measures identically to the authored level, because that identity is the finding: no mesh on this asset has a hull needing more than 64 vertices, so the default limit is not binding and raising it buys nothing. Two valid UsdPhysics approximations are absent for measured reasons: meshSimplification, because PhysX refuses a triangle-mesh collision on a dynamic body and silently substitutes a convex hull, measured here as 1,600 error-severity records and results identical to the default hull to the last digit; and convexDecomposition, because it cooks a separate decomposition for each of the 1,600 meshes and this phase has not budgeted that cook, which is a scope statement rather than a measurement")
PHYSICS_LOD_RAYS = knob("PHYSICS_LOD_RAYS", moded(20000, 4000), int, units="rays", source_note="rays cast against both the cooked colliders and the render triangles to measure collider fidelity. Neither side is the cost here: 4,000 rays against a 494,000-triangle Warp BVH query in 2.3 ms once the kernel is cached (half a second the first time it compiles) and against the cooked colliders in 18 ms, so the count is set by how finely the distance distribution needs resolving rather than by budget. 4,000 lands 1,443 hits on the observatory and resolves the p95 to the second digit")
PHYSICS_LOD_FIDELITY_TOL_M = knob("PHYSICS_LOD_FIDELITY_TOL_M", 2.5, float, units="m", source_note="p95 absolute ray hit-distance difference between a collider level of detail and the render triangles allowed for that level to be selectable. The default hull measures 1.89 m p95 against a 0.09 m median: convex hulls of a structure this open are close over most lines of sight and metres out through the gaps between booms, where a hull spans an opening the geometry leaves empty. The bar is set from that distribution rather than from the envelope, and Week 3's rebuild is what moves it down")
PHYSICS_LOD_HIT_AGREE_MIN = knob("PHYSICS_LOD_HIT_AGREE_MIN", 0.9, float, units="fraction", source_note="minimum share of rays on which a collider level of detail and the render triangles agree about whether the observatory was hit at all; a level that misses geometry the renderer draws is not a level of detail, it is a different asset. The default hull measures 0.99, a 16-vertex hull 0.89 and a bounding box 0.81, which is the coarse level overfilling the gaps between booms rather than missing structure, and is what makes this the discriminating bar of the three")
PHYSICS_LOD_ENVELOPE_MIN = knob("PHYSICS_LOD_ENVELOPE_MIN", 0.98, float, units="fraction", source_note="a convex approximation encloses the surface it approximates, so a ray must reach it no later than it reaches the triangles; this is the share of collidable shared hits obeying that inequality, and a breach means the collider is inside its own mesh rather than around it. Rays whose first surface is render geometry with no collider are excluded, because there the collider set is not late, it is absent, and that is counted separately")
PHYSICS_UNCOLLIDED_RAY_FRAC_MAX = knob("PHYSICS_UNCOLLIDED_RAY_FRAC_MAX", 0.05, float, units="fraction", source_note="share of reference-ray hits whose first surface is render geometry carrying no collider. The bar is not zero because the delivered asset contains one such prim, /root/Cube/Cube: a two-metre cube at the origin with no component identity, which the per-instance collider coverage floor cannot see because it belongs to no instance. It is a stray primitive from the source authoring tool, it is queued for Week 3 removal, and the ceiling sits above the share it accounts for so a second one cannot arrive unnoticed")
PHYSICS_OVERLAP_SAMPLE = knob("PHYSICS_OVERLAP_SAMPLE", moded(400, 64), int, units="colliders", source_note="colliders drawn under the global seed for the PhysX shape-overlap query; the query is exact per collider and the sample bounds the audit cost, since every hull is tested against the whole scene")
PHYSICS_OVERLAP_FRAC_MAX = knob("PHYSICS_OVERLAP_FRAC_MAX", 1.0, float, units="fraction", source_note="share of sampled colliders overlapping another collider, reported rather than gated at this revision: the delivered conversion measures 0.95, every hull belongs to the one rigid body so no contact is generated and nothing is currently wrong, and the number is a Week 3 rebuild input rather than a release bar")
PHYSICS_STEP_COST_MS_MAX = knob("PHYSICS_STEP_COST_MS_MAX", 16.667, float, units="ms", source_note="ceiling on the mean physics step cost with the full collider set resident: one 60 Hz frame, since a digital twin that cannot step in real time cannot be driven by one; the authored convex-hull set measures 1.84 ms and the whole level sweep spans 1.64 to 2.17 ms, with the coarsest hulls no cheaper than the finest, so the cost here is the 1,600-shape broad phase rather than hull complexity and collider choice is not what will make this asset miss a frame")
PHYSICS_COOK_S_MAX = knob("PHYSICS_COOK_S_MAX", 900.0, float, units="s", source_note="ceiling on cooking plus first step for one collider level of detail. The spread is the point: 1,600 convex hulls take 318 s to cook cold and 0.8 s once PhysX's cooked-collision cache holds them, and the cache is mounted into the container so only the first run of a given level pays it. The ceiling accommodates a cold cook of every level rather than a warm one, and exists so a level whose cook does not converge fails that level rather than the run")
PHYSICS_LOD_ENVELOPE_SLACK_M = knob("PHYSICS_LOD_ENVELOPE_SLACK_M", 0.01, float, units="m", source_note="how far inside its own mesh a collider may sit before it counts as a violation. Not zero, because PhysX quantizes cooked convex-hull vertices and the resulting surface sits a little inside the mesh it was cooked from: the measured inward deviations on this asset are a 2.5 mm median with a 1.4 cm ninetieth percentile, so a centimetre is above the cooking floor. It is also well below the deviations that mean something, and there are some: a handful of rays find the sunshield membrane layers 20 cm inside their hulls, because a single convex hull of a curved shell is a chord across its camber, which is a statement about collider choice rather than about cooking")
PHYSICS_LOD_MEASURED_MIN = knob("PHYSICS_LOD_MEASURED_MIN", 2, int, units="levels", source_note="collider levels that must come back measured: the authored one and at least one alternative, since a fidelity-versus-cost comparison with a single point is a number, not a comparison")
PHYSICS_FLAT_EXTENT_FLOOR_Q = knob("PHYSICS_FLAT_EXTENT_FLOOR_Q", 0.05, float, units="quantile", source_note="quantile of the smallest principal extent across the groups whose hull resolved, used as the thickness floor for the flat groups whose hull did not; data-derived rather than chosen, so the membranes are treated like the thinnest real structure on the observatory")
'''

STATE_KNOB = '''"physics_smoke=physics_smoke_pass;"'''
STATE_KNOB_NEW = '''"physics_smoke=physics_smoke_pass;"
                               "physics_dynamics=physics_dynamics_pass;"'''


# ---------------------------------------------------------------------------------------------- cited references
REFERENCES = '''
# Cited references travel with the run. The mass citation existed on disk with its url, retrieval time, sha256 and
# quoted fact, and nothing copied it into the bundle, so the acceptance row cited a path that a reviewer unpacking the
# archive would not find. Each reference is a stored artefact plus a sidecar naming its hash; the hash is verified
# against the artefact here, because a provenance record that is never checked is a claim rather than a control.
reference_rows = []
DIR_BASELINE_REFS = DIR_BASELINE / "refs"
DIR_BASELINE_REFS.mkdir(parents=True, exist_ok=True)
for provenance_src in sorted(DIR_REFS.glob("*.provenance.txt")):
    fields = dict(line.split(": ", 1) for line in provenance_src.read_text().splitlines() if ": " in line)
    artefact_src = next((p for p in sorted(DIR_REFS.glob(provenance_src.name.replace(".provenance.txt", ".*"))) if not p.name.endswith(".provenance.txt")), None)
    assert artefact_src is not None, f"{provenance_src.name} records the provenance of a stored reference that is not beside it; the citation cannot be bundled"
    measured_sha = sha256_file(artefact_src)
    assert measured_sha == fields.get("sha256", ""), f"stored reference {artefact_src.name} hashes {measured_sha[:16]} against the {fields.get('sha256', '')[:16]} its provenance record claims; the citation is not the document that was retrieved"
    for src in (artefact_src, provenance_src):
        dst = DIR_BASELINE_REFS / src.name
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)
        assert sha256_file(dst) == sha256_file(src), f"bundled reference {dst.name} differs from {src}; the run archive must carry the reviewed bytes"
        record_artifact(dst, producer="3 harness", sources=[src], note="cited reference bundled into the run baseline")
    reference_rows.append({"reference": artefact_src.name, "sha256": measured_sha, "retrieved_utc": fields.get("retrieved_at_utc", ""),
                           "source_url": fields.get("source_url", ""), "consumer": fields.get("consumer", ""),
                           "quoted_fact": fields.get("quoted_fact", ""), "bundled_to": str((DIR_BASELINE_REFS / artefact_src.name).relative_to(RUN_ROOT))})
assert reference_rows, f"no cited reference under {DIR_REFS}; the mass knob claims a stored citation and the bundle would not contain one"
reference_df = cudf.DataFrame(reference_rows)
atomic_write_text(DIR_BASELINE_REFS / "references.json", json.dumps(reference_rows, indent=2), producer="3 harness", note="every cited reference with its verified hash and the knob that consumes it")
print(f"cited references bundled: {len(reference_rows)} reference(s) hash-verified against their provenance records and copied into {DIR_BASELINE_REFS.relative_to(RUN_ROOT)} ({', '.join(r['reference'] for r in reference_rows)})")
display(reference_df)
'''


# ------------------------------------------------------------------------------------- mass distribution geometry
HULL_HELPERS = '''
# The volume, the centroid and the principal extents of one group's point cloud. Three things here are deliberate.
#
# The centroid is the volume-weighted centroid of the hull, not the mean of its vertices. The mean of the vertices is
# what the previous revision used, and it is biased towards whichever end of a component carries more hull vertices,
# which for a truss or a boom is the wrong end. Decomposing the hull into tetrahedra about an interior point and
# weighting by tetrahedron volume is the centroid of the solid, and the tetrahedra also sum to the volume, which is
# checked against Qhull's own answer as a second implementation of the same quantity.
#
# A hull that fails is not dropped. A flat group - a sunshield membrane is flat by design - has no convex volume, and
# the previous revision recorded zero volume for it, which silently removed that group from a volume-weighted mass
# distribution at info-log severity. Here it falls back to its oriented bounding box with each extent floored, and the
# floor is derived from the data rather than picked: it is a low quantile of the smallest principal extent across every
# group whose hull did resolve, so the flat groups are treated like the thinnest real structure on the observatory.
#
# The extents come from the principal axes of the cloud rather than from the world axes, because a boom lying diagonally
# across the stage has a world-axis bounding box several times its own volume, and those extents are what the group's
# own inertia is computed from.
def cloud_principal_frame(cloud):
    """Centre, principal axes as columns, and the extent along each axis, for one group's points."""
    centre = cloud.mean(axis=0)
    centred = cloud - centre
    # The covariance eigenvectors are the principal axes; a cloud with fewer than four points has no volume to
    # describe and falls back to the world axes so the caller still gets a box.
    if cloud.shape[0] >= 4:
        _, axes = np.linalg.eigh(np.cov(centred, rowvar=False))
    else:
        axes = np.eye(3)
    projected = centred @ axes
    extents = projected.max(axis=0) - projected.min(axis=0)
    return centre, axes, extents

def hull_measure(cloud):
    """Volume, centroid, principal axes and extents for one group, with the method that produced the volume."""
    centre, axes, extents = cloud_principal_frame(cloud)
    try:
        hull = ConvexHull(cloud)
    except Exception as hull_error:
        return {"volume": float("nan"), "centroid": centre, "axes": axes, "extents": extents,
                "method": "oriented_box", "reason": f"{type(hull_error).__name__}: {hull_error}"}
    interior = hull.points[hull.vertices].mean(axis=0)
    simplices = hull.points[hull.simplices]
    # Signed volume of each tetrahedron from the interior point to one hull facet; the interior point is inside a
    # convex hull by construction, so every tetrahedron is non-degenerate and the magnitudes sum to the volume.
    legs = simplices - interior
    tetra_volume = np.abs(np.linalg.det(legs)) / 6.0
    tetra_centroid = (simplices.sum(axis=1) + interior) / 4.0
    volume = float(tetra_volume.sum())
    if volume <= 0.0 or not np.isfinite(volume):
        return {"volume": float("nan"), "centroid": centre, "axes": axes, "extents": extents,
                "method": "oriented_box", "reason": "the hull decomposition summed to no volume"}
    centroid = (tetra_volume[:, None] * tetra_centroid).sum(axis=0) / tetra_volume.sum()
    return {"volume": volume, "centroid": centroid, "axes": axes, "extents": extents,
            "method": "convex_hull", "reason": "", "qhull_volume": float(hull.volume),
            "volume_agreement": abs(volume - float(hull.volume)) / max(float(hull.volume), 1e-30)}

def box_inertia(mass, extents, axes):
    """Inertia of a uniform box of these principal extents about its own centre, expressed in world axes."""
    a, b, c = [float(v) for v in extents]
    body = np.diag([mass * (b * b + c * c) / 12.0, mass * (a * a + c * c) / 12.0, mass * (a * a + b * b) / 12.0])
    return axes @ body @ axes.T
'''

AUTHORING_OLD = '''    try:
        hull = ConvexHull(cloud)
        volume, centroid = float(hull.volume), cloud[hull.vertices].mean(axis=0)
    except Exception as hull_err:
        volume, centroid = 0.0, cloud.mean(axis=0)
        logger.info(f"physics group {group}: degenerate hull ({hull_err}); zero volume recorded, centroid from the point cloud")
    group_rows.append({"group": group, "meshes": len(mass_groups[group]), "points": int(len(cloud)), "hull_volume": volume, "cx": float(centroid[0]), "cy": float(centroid[1]), "cz": float(centroid[2])})
total_volume = sum(r["hull_volume"] for r in group_rows)
assert total_volume > 0, "every mass group produced a degenerate hull; the geometry cannot carry a volume-weighted distribution"
for r in group_rows:
    r["mass_kg"] = JWST_OBSERVATORY_MASS_KG * r["hull_volume"] / total_volume
'''

AUTHORING_NEW = '''    measure = hull_measure(cloud)
    group_rows.append({"group": group, "meshes": len(mass_groups[group]), "points": int(len(cloud)),
                       "hull_volume": measure["volume"], "volume_method": measure["method"],
                       "volume_note": measure["reason"], "volume_agreement": measure.get("volume_agreement", 0.0),
                       "cx": float(measure["centroid"][0]), "cy": float(measure["centroid"][1]), "cz": float(measure["centroid"][2]),
                       "ex": float(measure["extents"][0]), "ey": float(measure["extents"][1]), "ez": float(measure["extents"][2])})
    group_axes[group] = measure["axes"]

# The tetrahedral decomposition and Qhull agree on the volume of every clean hull, or the centroid the mass
# distribution is built on is being read off a different solid than the volume that weights it.
_hull_rows = [r for r in group_rows if r["volume_method"] == "convex_hull"]
assert _hull_rows, "no mass group produced a convex hull; the geometry cannot carry a volume-weighted distribution at all"
_worst_volume_agreement = max(r["volume_agreement"] for r in _hull_rows)
assert _worst_volume_agreement < 1e-9, f"the tetrahedral decomposition of the group hulls disagrees with Qhull's own volume by {_worst_volume_agreement:.2e} at worst; the volume-weighted centroid is being computed over a different decomposition than the volume"

# The floor for a flat group's box, taken from the thinnest real structure rather than chosen. A group whose hull did
# not resolve gets the volume of its oriented box with every extent floored here, which keeps it in the distribution
# instead of dropping it at zero mass.
_clean_min_extent = np.array([min(r["ex"], r["ey"], r["ez"]) for r in _hull_rows])
physics_extent_floor = float(np.quantile(_clean_min_extent[_clean_min_extent > 0], PHYSICS_FLAT_EXTENT_FLOOR_Q)) if (_clean_min_extent > 0).any() else 0.0
assert physics_extent_floor > 0.0, "every group with a clean hull is flat in one direction, so no measured thickness exists to floor the degenerate groups with"
for r in group_rows:
    if r["volume_method"] != "convex_hull":
        floored = [max(r[k], physics_extent_floor) for k in ("ex", "ey", "ez")]
        r["hull_volume"] = float(floored[0] * floored[1] * floored[2])
        r["ex"], r["ey"], r["ez"] = [float(v) for v in floored]
total_volume = sum(r["hull_volume"] for r in group_rows)
assert total_volume > 0 and np.isfinite(total_volume), "the mass groups produced no finite total volume; the geometry cannot carry a volume-weighted distribution"
for r in group_rows:
    r["mass_kg"] = JWST_OBSERVATORY_MASS_KG * r["hull_volume"] / total_volume

# A group that ends with no mass is a group that left the distribution, which is exactly the failure the previous
# revision logged at info level and moved on from.
physics_volume_methods = {}
for r in group_rows:
    physics_volume_methods[r["volume_method"]] = physics_volume_methods.get(r["volume_method"], 0) + 1
physics_zero_mass_groups = [r["group"] for r in group_rows if not (r["mass_kg"] > 0.0)]
physics_fallback_frac = 1.0 - physics_volume_methods.get("convex_hull", 0) / len(group_rows)
assert len(physics_zero_mass_groups) <= int(PHYSICS_ZERO_MASS_GROUPS_MAX), f"{len(physics_zero_mass_groups)} mass group(s) carry no mass against the {PHYSICS_ZERO_MASS_GROUPS_MAX} allowed ({', '.join(physics_zero_mass_groups[:6])}); a group with zero mass is a part of the observatory that left the distribution silently"
assert physics_fallback_frac <= float(PHYSICS_HULL_FALLBACK_FRAC_MAX), f"{physics_fallback_frac:.1%} of the {len(group_rows)} mass group(s) took the oriented-box fallback instead of a convex hull, against the {float(PHYSICS_HULL_FALLBACK_FRAC_MAX):.0%} allowed; the fallback is honest for a membrane and a signal about the source geometry everywhere else"
print(f"group volumes: {physics_volume_methods.get('convex_hull', 0)} convex hull(s) and {len(group_rows) - physics_volume_methods.get('convex_hull', 0)} oriented-box fallback(s) over {len(group_rows)} group(s), extent floor {physics_extent_floor:.4f} su from the {PHYSICS_FLAT_EXTENT_FLOOR_Q:.0%} quantile of the thinnest clean-hull extent; hull-versus-Qhull volume agreement {_worst_volume_agreement:.1e} at worst")
'''

INERTIA_OLD = '''# Centre of mass and the point-mass inertia tensor about it, diagonalized into UsdPhysics principal-axes form.
masses = np.array([r["mass_kg"] for r in group_rows])
centroids = np.array([[r["cx"], r["cy"], r["cz"]] for r in group_rows])
physics_com = (masses[:, None] * centroids).sum(axis=0) / masses.sum()
inertia = np.zeros((3, 3))
for m, c in zip(masses, centroids):
    r_vec = c - physics_com
    inertia += m * (np.dot(r_vec, r_vec) * np.eye(3) - np.outer(r_vec, r_vec))
eigvals, eigvecs = np.linalg.eigh(inertia)
'''

INERTIA_NEW = '''# Centre of mass and the inertia tensor about it, diagonalized into UsdPhysics principal-axes form. Two terms, and the
# second one is why this section changed. The point-mass term treats each group as its mass concentrated at its own
# centroid, which is the parallel-axis contribution. On its own it is not a coarse approximation of this observatory,
# it is wrong: the largest groups are assemblies whose hulls span the structure and whose centroids therefore sit close
# to the observatory's own centre of mass, so a point-mass-only sum reported a 1.15 m radius of gyration for a body 28
# by 15 by 12 m and a tensor 500 times too small. The second term is each group's inertia about its own centroid,
# taken as a uniform box of the group's principal extents, which is the term the point-mass sum omits. Both are
# reported, and the ratio between them is the quantified statement about what the tier-1 approximation left out.
masses = np.array([r["mass_kg"] for r in group_rows])
centroids = np.array([[r["cx"], r["cy"], r["cz"]] for r in group_rows])
physics_com = (masses[:, None] * centroids).sum(axis=0) / masses.sum()
inertia_point_mass = np.zeros((3, 3))
inertia_self = np.zeros((3, 3))
for row, m, c in zip(group_rows, masses, centroids):
    r_vec = c - physics_com
    inertia_point_mass += m * (np.dot(r_vec, r_vec) * np.eye(3) - np.outer(r_vec, r_vec))
    inertia_self += box_inertia(m, [row["ex"], row["ey"], row["ez"]], group_axes[row["group"]])
inertia = inertia_point_mass + inertia_self if PHYSICS_INERTIA_METHOD_TIER2 == "component_point_mass_plus_hull_box" else inertia_point_mass
# The trace of an inertia tensor is twice the mass-weighted mean square distance from the centre of mass, so the radius
# of gyration is the square root of half of it over the mass. It comes out in stage units because the centroids and
# extents are in stage units, and the floor it is checked against is quoted in metres, so the conversion is explicit:
# on a stage authored in centimetres the two would differ by a factor of a hundred and the bar would mean nothing.
physics_meters_per_unit = float(audit_stage.GetMetadata("metersPerUnit") or 1.0)
physics_inertia_terms = {
    "point_mass_trace": float(np.trace(inertia_point_mass)), "self_trace": float(np.trace(inertia_self)),
    "self_share": float(np.trace(inertia_self) / max(np.trace(inertia), 1e-30)),
    "gyration_point_mass_m": float(np.sqrt(np.trace(inertia_point_mass) / (2.0 * masses.sum())) * physics_meters_per_unit),
    "gyration_m": float(np.sqrt(np.trace(inertia) / (2.0 * masses.sum())) * physics_meters_per_unit),
    "meters_per_unit": physics_meters_per_unit,
    "method": str(PHYSICS_INERTIA_METHOD_TIER2)}
eigvals, eigvecs = np.linalg.eigh(inertia)

# What has to be true of any inertia tensor, checked rather than assumed. It is symmetric positive definite, its
# principal moments obey the triangle inequality for a physical body, and the rotation the asset authors has to be the
# one that diagonalizes it, which is checked by rotating the tensor back and reading the residual off the diagonal.
assert np.allclose(inertia, inertia.T, rtol=0, atol=1e-6 * max(np.abs(inertia).max(), 1.0)), "the assembled inertia tensor is not symmetric; the parallel-axis and self terms are not being accumulated as tensors"
assert eigvals.min() > 0.0, f"the inertia tensor is not positive definite (smallest principal moment {eigvals.min():.6g} kg su^2); a rigid body with a non-positive principal moment cannot be simulated and PhysX would substitute its own"
_triangle_slack = min(eigvals[0] + eigvals[1] - eigvals[2], eigvals[0] + eigvals[2] - eigvals[1], eigvals[1] + eigvals[2] - eigvals[0])
assert _triangle_slack > 0.0, f"the principal moments {eigvals.round(1).tolist()} violate the triangle inequality by {_triangle_slack:.6g} kg su^2; no distribution of positive mass has these moments, so the tensor is not a mass distribution"
_gyration = physics_inertia_terms["gyration_m"]
assert _gyration >= float(PHYSICS_GYRATION_MIN_M), f"the authored inertia implies a radius of gyration of {_gyration:.3f} m on a body whose bounding box is 28 by 15 by 12 m, under the {PHYSICS_GYRATION_MIN_M} m floor; the mass distribution is concentrated at the centre of mass rather than spread over the structure"
'''

INERTIA_TAIL_OLD = '''mass_api.CreatePrincipalAxesAttr(quat)
phys_stage.GetRootLayer().Save()'''

INERTIA_TAIL_NEW = '''mass_api.CreatePrincipalAxesAttr(quat)

# The rotation authored beside the diagonal has to be the one that diagonalizes the tensor, or PhysX simulates a
# different body than the one measured here. Reconstructing it from the quaternion the asset carries and rotating the
# full tensor back into that frame is the only check that reads what was authored rather than what was computed.
_authored_rotation = np.asarray(Gf.Matrix3d(Gf.Quatd(quat.GetReal(), Gf.Vec3d(*[float(v) for v in quat.GetImaginary()])))).T
_rediagonalized = _authored_rotation.T @ inertia @ _authored_rotation
_offdiagonal = float(np.abs(_rediagonalized - np.diag(np.diag(_rediagonalized))).max() / max(np.abs(eigvals).max(), 1e-30))
assert _offdiagonal < 1e-6, f"rotating the inertia tensor by the principal-axes quaternion this asset authors leaves {_offdiagonal:.2e} of the largest principal moment off the diagonal; the authored rotation is not the one that diagonalizes the authored tensor"

# Free flight has no medium, so the rigid body says so explicitly. PhysX defaults angular damping to 0.05, which
# removes 1.3 percent of a one-second torque push; without these the tier-2 comparison against a closed form would be
# measuring an undeclared drag term and would read it as an inertia error. Sleeping is disabled for the same reason:
# a body that PhysX puts to sleep stops integrating and reports perfect conservation of nothing. The attributes are
# authored by name with the schema listed in apiSchemas, because the host environment carries OpenUSD without the
# PhysX schema library, and the container asserts the readback rather than reapplying them.
phys_root.AddAppliedSchema("PhysxRigidBodyAPI")
for _attr, _value, _type in (("physxRigidBody:linearDamping", float(PHYSICS_DAMPING_REQUIRED), Sdf.ValueTypeNames.Float),
                             ("physxRigidBody:angularDamping", float(PHYSICS_DAMPING_REQUIRED), Sdf.ValueTypeNames.Float),
                             ("physxRigidBody:sleepThreshold", 0.0, Sdf.ValueTypeNames.Float),
                             ("physxRigidBody:stabilizationThreshold", 0.0, Sdf.ValueTypeNames.Float),
                             ("physxRigidBody:maxAngularVelocity", 1.0e6, Sdf.ValueTypeNames.Float),
                             ("physxRigidBody:maxLinearVelocity", 1.0e6, Sdf.ValueTypeNames.Float),
                             ("physxRigidBody:disableGravity", True, Sdf.ValueTypeNames.Bool)):
    phys_root.CreateAttribute(_attr, _type, custom=False).Set(_value)
phys_stage.GetRootLayer().Save()'''


# --------------------------------------------------------------------------------- collider LOD layers, ray reference
LOD_CELL = '''%%step_checkpoint collider_lods only
# The collider level-of-detail candidates, and the ray bundle that will measure how far each one sits from the geometry
# a camera sees. Both are authored here, on the host, because both are decisions: a LOD is a USD overlay and a ray
# bundle is a seeded sample, and neither belongs inside a container whose job is to measure.
#
# The fidelity measurement is a ray cast. For every ray in one seeded bundle, the distance at which it first meets the
# render triangles is computed here with a Warp BVH, and the distance at which it first meets the cooked colliders is
# measured inside the container by the physics scene query. The difference between the two is the collider error in
# metres along a line of sight, which is a quantity a modeller can act on, unlike a hull count. It also carries a sign
# that has to hold: a convex approximation encloses the surface it approximates, so the collider can only be reached
# earlier than the triangles, never later, and the share of rays obeying that is its own bar.
TEL.set_phase("8.1 collider lods")
mlflow_task_start("G1-20-collider-lods", params={"lods": PHYSICS_COLLIDER_LODS, "rays": PHYSICS_LOD_RAYS})

collider_prim_paths = [str(p.GetPath()) for p in Usd.Stage.Open(str(physics_layer_path)).TraverseAll() if p.HasAPI(UsdPhysics.CollisionAPI)]
assert len(collider_prim_paths) == physics_collider_count, f"the physics overlay on disk carries {len(collider_prim_paths)} collision prim(s) against the {physics_collider_count} this run authored; the LOD overlays would be written against a different collider set than the audit measures"

# One overlay per level of detail: it sublayers the physics overlay and overrides only the approximation and, where the
# level names one, the hull vertex limit. Nothing else changes, so the levels differ in exactly one authored decision.
lod_specs = []
for token in [t.strip() for t in PHYSICS_COLLIDER_LODS.split(";") if t.strip()]:
    approximation, _, limit = token.partition(":")
    lod_specs.append({"lod": token, "approximation": approximation, "hull_vertex_limit": int(limit) if limit else 0})
assert lod_specs, "PHYSICS_COLLIDER_LODS names no level of detail, so the fidelity-versus-cost comparison has nothing to compare"
_physics_default_prim = str(Usd.Stage.Open(str(physics_layer_path)).GetDefaultPrim().GetPath())
lod_layer_paths = {}
for spec in lod_specs:
    lod_path = DIR_USD / ("physics_lod_" + spec["lod"].replace(":", "_") + ".usda")
    lod_stage = Usd.Stage.CreateNew(str(lod_path)) if not lod_path.exists() else Usd.Stage.Open(str(lod_path))
    lod_stage.GetRootLayer().subLayerPaths = [os.path.relpath(physics_layer_path, lod_path.parent)]
    lod_stage.SetDefaultPrim(lod_stage.OverridePrim(Sdf.Path(_physics_default_prim)))
    # Sdf's change block batches the overrides into one composition update; authored prim by prim through the Usd API
    # this loop costs minutes rather than seconds on 1,600 colliders.
    with Sdf.ChangeBlock():
        for path in collider_prim_paths:
            over = lod_stage.OverridePrim(Sdf.Path(path))
            UsdPhysics.MeshCollisionAPI.Apply(over).CreateApproximationAttr(spec["approximation"])
            if spec["hull_vertex_limit"]:
                over.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                over.CreateAttribute("physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, custom=False).Set(spec["hull_vertex_limit"])
    lod_stage.GetRootLayer().Save()
    lod_layer_paths[spec["lod"]] = lod_path
    record_artifact(lod_path, producer="8.1 collider lods", sources=[physics_layer_path], note=f"collider level of detail {spec['lod']}: {spec['approximation']} on every collider" + (f" with a {spec['hull_vertex_limit']}-vertex hull limit" if spec["hull_vertex_limit"] else ""))
print(f"collider levels of detail authored: {len(lod_specs)} overlay(s) over {len(collider_prim_paths)} collider(s) ({', '.join(s['lod'] for s in lod_specs)})")

# The ray bundle. Origins sit on a sphere of one and a half bounding radii so every ray starts outside the observatory;
# targets are drawn inside the bounding box so the rays graze structure rather than all passing through the centre.
lod_rng = np.random.RandomState(GLOBAL_SEED)
_bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(textured_stage.GetDefaultPrim()).ComputeAlignedRange()
ray_centre = np.array([float(v) for v in _bound.GetMidpoint()], dtype=np.float64)
ray_size = np.array([float(v) for v in _bound.GetSize()], dtype=np.float64)
ray_radius = float(np.linalg.norm(ray_size)) * 0.5
_directions = lod_rng.normal(size=(int(PHYSICS_LOD_RAYS), 3))
_directions /= np.linalg.norm(_directions, axis=1, keepdims=True)
ray_origins = ray_centre + _directions * ray_radius * 1.5
_targets = ray_centre + (lod_rng.uniform(-0.5, 0.5, size=(int(PHYSICS_LOD_RAYS), 3)) * ray_size)
ray_directions = _targets - ray_origins
ray_directions /= np.linalg.norm(ray_directions, axis=1, keepdims=True)
ray_max_t = float(ray_radius * 4.0)

# Ground truth: the same rays against the render triangles, on the device. The stage is fan-triangulated in world space
# from the same gather the geometry audit uses, and it is the textured release stage rather than the delivered source
# because that is the stage the physics overlay composes over: the triangles a ray meets here are the triangles the
# colliders were cooked from and the ones a camera sees.
_flat = gather_stage_geometry(textured_stage, "collider_lod_reference")
_counts, _starts = _flat["counts"].astype(np.int64), _flat["face_index_start"].astype(np.int64)
_corner_index = (_flat["indices"].astype(np.int64) + np.repeat(_flat["face_point_base"].astype(np.int64), _counts))
_mesh_of_face = _flat["mesh_of_face"].astype(np.int32)
_triangles, _triangle_mesh = [], []
for _offset in range(1, int(_counts.max()) - 1):
    _select = _counts >= _offset + 2
    if not _select.any():
        continue
    _base = _starts[_select]
    _triangles.append(np.stack([_corner_index[_base], _corner_index[_base + _offset], _corner_index[_base + _offset + 1]], axis=1))
    _triangle_mesh.append(_mesh_of_face[_select])
ray_triangles = np.concatenate(_triangles).astype(np.int32)
assert ray_triangles.shape[0] >= _counts.shape[0], f"fan triangulation produced {ray_triangles.shape[0]} triangle(s) from {_counts.shape[0]} face(s); a face cannot yield fewer than one triangle and the reference mesh is incomplete"

# Which prim each triangle came from, in the order the triangles were concatenated, so a ray's first hit can be
# attributed to a prim. That attribution separates two things a distance alone conflates: a collider that sits in the
# wrong place, and render geometry that carries no collider at all. The delivered asset has one of the latter, and
# without this the difference reads as collider error of several metres.
ray_mesh_of_triangle = np.concatenate(_triangle_mesh).astype(np.int64)
ray_mesh_paths = [entry["path"] for entry in _flat["meshes"]]
assert ray_mesh_of_triangle.shape[0] == ray_triangles.shape[0], f"the triangle-to-prim map covers {ray_mesh_of_triangle.shape[0]} triangle(s) against the {ray_triangles.shape[0]} in the reference mesh; the attribution below would name the wrong prims"

@wp.kernel
def ray_first_hit(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3),
                  max_t: float, distance: wp.array(dtype=wp.float32), face: wp.array(dtype=wp.int32)):
    """First intersection of one ray with the render triangles: the distance and the triangle, or -1 for a miss."""
    i = wp.tid()
    query = wp.mesh_query_ray(mesh, origins[i], directions[i], max_t)
    if query.result:
        distance[i] = query.t
        face[i] = query.face
    else:
        distance[i] = -1.0
        face[i] = -1

_t_rays = time.perf_counter()
_d_points = wp.array(_flat["points"], dtype=wp.vec3, device=warp_device)
_d_indices = wp.array(ray_triangles.reshape(-1), dtype=wp.int32, device=warp_device)
reference_mesh = wp.Mesh(points=_d_points, indices=_d_indices)
_d_origins = wp.array(ray_origins.astype(np.float32), dtype=wp.vec3, device=warp_device)
_d_directions = wp.array(ray_directions.astype(np.float32), dtype=wp.vec3, device=warp_device)
_d_distance = wp.zeros(int(PHYSICS_LOD_RAYS), dtype=wp.float32, device=warp_device)
_d_face = wp.zeros(int(PHYSICS_LOD_RAYS), dtype=wp.int32, device=warp_device)
wp.synchronize_device(warp_device)
_t_bvh = time.perf_counter()
wp.launch(ray_first_hit, dim=int(PHYSICS_LOD_RAYS), device=warp_device,
          inputs=[reference_mesh.id, _d_origins, _d_directions, ray_max_t], outputs=[_d_distance, _d_face])
wp.synchronize_device(warp_device)
ray_reference_distance = _d_distance.numpy().astype(np.float64)
ray_reference_face = _d_face.numpy().astype(np.int64)
ray_kernel_s = time.perf_counter() - _t_bvh
ray_build_s = _t_bvh - _t_rays

# A ray that hits the triangles has to hit them between the origin and the far side of the bounding sphere, and enough
# of the bundle has to hit at all for the comparison to have power.
ray_reference_hits = int((ray_reference_distance > 0).sum())
assert ray_reference_hits >= int(PHYSICS_LOD_RAYS) * 0.05, f"only {ray_reference_hits} of {int(PHYSICS_LOD_RAYS)} reference ray(s) meet the render triangles; the bundle is aimed past the observatory and the collider comparison would rest on a handful of rays"
_hit_distance = ray_reference_distance[ray_reference_distance > 0]
assert _hit_distance.max() <= ray_max_t, f"a reference ray reports a hit at {_hit_distance.max():.3f} su beyond its own {ray_max_t:.3f} su limit; the BVH query is returning a distance in different units than the ray was built in"

# Was the surface a ray met first a surface with a collider on it? Where it was not, the collider set cannot be
# expected to reproduce that hit, and the ray is excluded from the fidelity comparison and counted as its own finding.
_collider_set = set(collider_prim_paths)
_mesh_has_collider = np.array([path in _collider_set for path in ray_mesh_paths], dtype=bool)
ray_reference_mesh = np.where(ray_reference_face >= 0, ray_mesh_of_triangle[np.maximum(ray_reference_face, 0)], -1)
ray_reference_collidable = (ray_reference_distance > 0) & _mesh_has_collider[np.maximum(ray_reference_mesh, 0)]
ray_uncollided_hits = ray_reference_hits - int(ray_reference_collidable.sum())
ray_uncollided_prims = sorted({ray_mesh_paths[i] for i in np.unique(ray_reference_mesh[(ray_reference_distance > 0) & ~ray_reference_collidable]) if i >= 0})
ray_bundle_path = DIR_AUDIT / "collider_ray_bundle.npz"
np.savez(str(ray_bundle_path) + ".tmp.npz", origins=ray_origins.astype(np.float64), directions=ray_directions.astype(np.float64),
         reference_distance=ray_reference_distance, reference_face=ray_reference_face,
         reference_mesh=ray_reference_mesh, collidable=ray_reference_collidable)
os.replace(str(ray_bundle_path) + ".tmp.npz", ray_bundle_path)
record_artifact(ray_bundle_path, producer="8.1 collider lods", sources=[textured_stage_path], note=f"{int(PHYSICS_LOD_RAYS)} seeded rays with the Warp BVH first-hit distance, triangle and prim against the render geometry, plus the mask marking the rays whose first surface carries a collider; the reference every collider level of detail is measured against")
del _d_points, _d_indices, _d_origins, _d_directions, _d_distance, _d_face, reference_mesh, _flat, _corner_index, _triangles
mlflow_task_end("G1-20-collider-lods", metrics={"lods": len(lod_specs), "rays": int(PHYSICS_LOD_RAYS), "reference_hits": ray_reference_hits, "uncollided_hits": ray_uncollided_hits, "bvh_kernel_s": ray_kernel_s}, artifacts=[ray_bundle_path])
step_done("collider_lods", lods=len(lod_specs), rays=int(PHYSICS_LOD_RAYS), reference_hits=ray_reference_hits, uncollided=ray_uncollided_hits)
print(f"ray reference: {ray_reference_hits} of {int(PHYSICS_LOD_RAYS)} ray(s) meet the {ray_triangles.shape[0]:,} render triangle(s), median first hit {np.median(_hit_distance):.3f} su; Warp BVH build {ray_build_s * 1000:.0f}ms, {int(PHYSICS_LOD_RAYS)} queries in {ray_kernel_s * 1000:.1f}ms")
print(f"collider coverage along the rays: {ray_uncollided_hits} ray(s) ({ray_uncollided_hits / max(ray_reference_hits, 1):.2%} of hits) meet render geometry carrying no collider" + (f", on {len(ray_uncollided_prims)} prim(s): {', '.join(p.rsplit('/', 1)[-1] for p in ray_uncollided_prims[:4])}" if ray_uncollided_prims else "; every surface the bundle reaches is collidable"))
'''


# ------------------------------------------------------------------------------------------- contained physics script
# One Kit session, every physics measurement. A Kit start costs minutes on this image and the physics itself costs
# seconds, so splitting the rest smoke, the dynamics and the collider audit into separate launches would triple the
# only expensive part. The script takes every parameter from the job file and holds no numeric of its own.
PHYSICS_TIER2_SCRIPT = '''"""Physics measurement inside the pinned Isaac Sim container.

Four measurements over one stage plus one pass per collider level of detail, all reading their parameters from the job
file named by PHYSICS_SMOKE_JOB, in this order:

  rest        a body at rest under zero gravity stays at rest (the tier-1 smoke, unchanged in meaning)
  colliders   cooked shape count, shape-level overlaps, mean step cost, and ray distances against the ray bundle
  dynamics    known forces and torques against the closed forms for the integrator PhysX runs
  conserve    linear momentum, angular-momentum magnitude and kinetic energy across an unforced window

The order is not arbitrary. The rays are compared against triangles the host sampled at the authored pose, and the
applied loads leave the observatory displaced and a few degrees rotated, which moves its surfaces by about a metre; so
the collider audit runs before any load is applied, and the pose is restored and reported with every ray row anyway.

Nothing here decides anything. The bars live in the notebook, which is where they can be read beside the numbers they
gate; this process measures and writes one report.
"""
import json
import math
import os
import time

from isaacsim import SimulationApp

JOB = json.loads(open(os.environ["PHYSICS_SMOKE_JOB"]).read())
app = SimulationApp({"headless": True})

import numpy as np
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

T0 = time.time()
REPORT = {"stage": JOB["stage"], "root": JOB["root"], "dt": JOB["dt"], "steps": JOB["steps"]}


def log(message):
    print(f"physics_smoke: {message} [{time.time() - T0:.1f}s]", flush=True)


def quaternion_matrix(quaternion):
    """Rotation matrix in column-vector convention from a (w, x, y, z) quaternion.

    Gf builds its matrices for row vectors, so the transpose of what Gf returns is the matrix that takes a column
    vector from the body frame into the world frame. Getting this the wrong way round leaves the angular-momentum
    magnitude conserved while its direction wanders, which is the signature the vector bar below is watching for.
    """
    w, x, y, z = [float(v) for v in quaternion]
    return np.asarray(Gf.Matrix3d(Gf.Quatd(w, Gf.Vec3d(x, y, z)))).T


def open_and_start(stage_path, label):
    """Open one stage, cook its colliders, start physics with gravity zeroed, and hand back the body and the timings."""
    t_open = time.time()
    assert omni.usd.get_context().open_stage(stage_path), f"cannot open {stage_path}"
    stage = omni.usd.get_context().get_stage()
    open_s = time.time() - t_open
    from isaacsim.core.api import SimulationContext

    if hasattr(SimulationContext, "clear_instance"):
        SimulationContext.clear_instance()
    t_cook = time.time()
    sim = SimulationContext(physics_dt=JOB["dt"], rendering_dt=JOB["dt"], stage_units_in_meters=JOB["meters_per_unit"])
    # SimulationContext installs its own physics context with earth gravity regardless of the authored scene; it is
    # zeroed before physics initializes so the body never accelerates, and again afterwards because initialization
    # rebuilds the scene from the stage.
    context = sim.get_physics_context() if hasattr(sim, "get_physics_context") else sim._physics_context
    context.set_gravity(JOB["gravity"])
    sim.initialize_physics()
    context.set_gravity(JOB["gravity"])
    sim.play()
    sim.step(render=False)
    cook_s = time.time() - t_cook

    from isaacsim.core.prims import RigidPrim

    body = RigidPrim(prim_paths_expr=JOB["root"], name=f"body_{label}")
    body.initialize()
    shapes = getattr(body, "num_shapes", -1)
    shape_count = int(shapes if isinstance(shapes, (int, float)) else np.asarray(shapes).reshape(-1)[0])
    log(f"{label}: stage open {open_s:.2f}s, cook and first step {cook_s:.2f}s, {shape_count} cooked shape(s)")
    return {"stage": stage, "sim": sim, "body": body, "open_s": round(open_s, 3), "cook_s": round(cook_s, 3),
            "shapes": shape_count}


def pose(body):
    position, orientation = body.get_world_poses()
    return np.asarray(position[0], dtype=np.float64), np.asarray(orientation[0], dtype=np.float64)


def restore(body, sim, reference):
    """Put the body back at the pose the asset authors, with no velocity, and step twice to let PhysX take it up.

    The ray comparison measures where the colliders are against where the render triangles are, and the triangles were
    sampled on the host from the stage at its authored pose. Anything that has moved the body invalidates that
    comparison, and the amount matters: the applied-load experiments leave the observatory a few degrees off, which
    displaces its surfaces by about a metre and reads as collider error rather than as a pose difference. The measured
    pose is reported with every ray row so the notebook can refuse a comparison taken against a moved body.
    """
    body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))
    body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))
    body.set_world_poses(positions=np.array([reference[0]], dtype=np.float32),
                         orientations=np.array([reference[1]], dtype=np.float32))
    for _ in range(2):
        sim.step(render=False)
    position, orientation = pose(body)
    return {"position": position.tolist(), "orientation": orientation.tolist(),
            "offset": float(np.linalg.norm(position - reference[0])),
            "rotation_rad": 2.0 * math.acos(min(1.0, abs(float(np.dot(orientation, reference[1])))))}


def rest(body, sim):
    """A body at rest under zero gravity and zero applied force stays at rest: the tier-1 smoke."""
    body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))
    body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))
    p0, _ = pose(body)
    samples = [{"step": 0, "pos": p0.tolist(), "drift": 0.0}]
    max_drift, invalid = 0.0, False
    for step in range(1, JOB["steps"] + 1):
        sim.step(render=False)
        if step % JOB["sample_every"] and step != JOB["steps"]:
            continue
        position, _ = pose(body)
        if not np.isfinite(position).all():
            invalid = True
            log(f"INVALID transform at step {step}: {position.tolist()}")
            break
        drift = float(np.linalg.norm(position - p0))
        max_drift = max(max_drift, drift)
        samples.append({"step": step, "pos": position.tolist(), "drift": drift})
        log(f"rest step {step}/{JOB['steps']} drift {drift:.3e} su")
    return {"max_drift": max_drift, "invalid_transform": invalid, "samples": samples}


def dynamics(body, sim, mass, inertia_body):
    """Known force and known torques against the closed forms for the integrator PhysX runs.

    Velocity under a constant force is exact in semi-implicit Euler: each step adds a dt, so after n steps the
    velocity is a n dt with no discretization term at all. Position is not: it accumulates the velocity *after* the
    update, so it sums a dt^2 over 1..n and lands at half a t^2 times (1 + 1/n). Both forms are reported, and the
    continuum value is reported beside the discrete one so the difference is visible as a named term instead of
    disappearing into a tolerance.
    """
    push, drift = int(JOB["push_steps"]), int(JOB["drift_steps"])
    dt = float(JOB["dt"])
    t_push = push * dt
    discrete = 1.0 + 1.0 / push
    results = []

    def settle():
        body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))
        body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))
        for _ in range(2):
            sim.step(render=False)

    # Linear: a constant force along +x, then unforced ballistic drift.
    force = float(JOB["test_accel"]) * mass
    settle()
    p0, _ = pose(body)
    for _ in range(push):
        body.apply_forces_and_torques_at_pos(forces=np.array([[force, 0.0, 0.0]], dtype=np.float32), is_global=True)
        sim.step(render=False)
    velocity = np.asarray(body.get_linear_velocities()[0], dtype=np.float64)
    p_push, _ = pose(body)
    for _ in range(drift):
        sim.step(render=False)
    velocity_drift = np.asarray(body.get_linear_velocities()[0], dtype=np.float64)
    p_drift, _ = pose(body)
    acceleration = force / mass
    results.append({
        "experiment": "linear_force", "axis": "x", "magnitude": force, "unit": "N",
        "measured": float(velocity[0]), "closed_form": acceleration * t_push, "quantity": "velocity_m_s",
        "measured_vector": velocity.tolist(), "closed_form_vector": [acceleration * t_push, 0.0, 0.0]})
    results.append({
        "experiment": "linear_force", "axis": "x", "magnitude": force, "unit": "N",
        "measured": float((p_push - p0)[0]), "closed_form": 0.5 * acceleration * t_push ** 2 * discrete,
        "continuum": 0.5 * acceleration * t_push ** 2, "quantity": "displacement_m"})
    results.append({
        "experiment": "ballistic_drift", "axis": "x", "magnitude": float(velocity[0]), "unit": "m/s",
        "measured": float((p_drift - p_push)[0]), "closed_form": float(velocity[0]) * drift * dt,
        "quantity": "displacement_m", "residual_velocity": velocity_drift.tolist()})
    log(f"linear force {force:.1f} N: velocity {velocity[0]:.6f} against {acceleration * t_push:.6f} m/s, displacement {(p_push - p0)[0]:.6f} against {0.5 * acceleration * t_push ** 2 * discrete:.6f} m")

    # Angular: one torque per world axis, each sized from the world-frame inertia tensor so the push ends at the same
    # target rate about that axis. Because the tensor is not diagonal in world axes, the resulting angular velocity is
    # not parallel to the torque, which is what makes this a test of the whole tensor rather than of one moment.
    for index, name in enumerate("xyz"):
        settle()
        _, q0 = pose(body)
        rotation = quaternion_matrix(q0)
        inertia_world = rotation @ inertia_body @ rotation.T
        target = np.zeros(3)
        target[index] = float(JOB["target_omega"])
        torque = inertia_world @ target / t_push
        for _ in range(push):
            body.apply_forces_and_torques_at_pos(torques=np.array([torque], dtype=np.float32), is_global=True)
            sim.step(render=False)
        omega = np.asarray(body.get_angular_velocities()[0], dtype=np.float64)
        _, q1 = pose(body)
        angle = 2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
        rate = float(np.linalg.norm(target))
        alpha = rate / t_push
        results.append({
            "experiment": f"torque_{name}", "axis": name, "magnitude": float(np.linalg.norm(torque)), "unit": "N m",
            "measured": float(np.linalg.norm(omega)), "closed_form": rate,
            "quantity": "angular_velocity_rad_s", "measured_vector": omega.tolist(),
            "closed_form_vector": target.tolist(), "torque_vector": torque.tolist()})
        # The rotation is the one quantity PhysX does not integrate the way it integrates position: the measured angle
        # lands on the continuum half alpha t squared rather than on the (1 + 1/n) form that position obeys, so the
        # continuum value is the one compared and the discrete form is reported beside it.
        results.append({
            "experiment": f"torque_{name}", "axis": name, "magnitude": float(np.linalg.norm(torque)), "unit": "N m",
            "measured": angle, "closed_form": 0.5 * alpha * t_push ** 2,
            "discrete": 0.5 * alpha * t_push ** 2 * discrete, "quantity": "rotation_rad"})
        log(f"torque about {name} {np.linalg.norm(torque):.1f} N m: rate {np.linalg.norm(omega):.6f} against {np.linalg.norm(target):.6f} rad/s, angle {angle:.6f} rad")
    return results


def conserve(body, sim, mass, inertia_body):
    """Momentum and energy across an unforced window, with the spin deliberately off the principal axes.

    A spin about a principal axis is conserved by any integrator that does nothing, so the initial angular velocity has
    components on all three axes: the body then free-precesses and the solver has to integrate Euler's equations for
    the magnitude of angular momentum and the kinetic energy to come out constant.
    """
    body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))
    body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))
    for _ in range(2):
        sim.step(render=False)
    omega0 = np.array([float(JOB["target_omega"]) * f for f in (1.0, 0.6, 0.3)], dtype=np.float32)
    body.set_linear_velocities(np.array([[float(JOB["test_accel"]) * int(JOB["push_steps"]) * float(JOB["dt"]), 0.0, 0.0]], dtype=np.float32))
    body.set_angular_velocities(np.array([omega0], dtype=np.float32))
    series = []
    total = int(JOB["drift_steps"]) * 2
    for step in range(total + 1):
        if step:
            sim.step(render=False)
        if step % max(int(JOB["sample_every"]), 1) and step != total:
            continue
        velocity = np.asarray(body.get_linear_velocities()[0], dtype=np.float64)
        omega = np.asarray(body.get_angular_velocities()[0], dtype=np.float64)
        _, quaternion = pose(body)
        rotation = quaternion_matrix(quaternion)
        inertia_world = rotation @ inertia_body @ rotation.T
        momentum = mass * velocity
        angular_momentum = inertia_world @ omega
        series.append({"step": step, "momentum": momentum.tolist(), "angular_momentum": angular_momentum.tolist(),
                       "angular_momentum_norm": float(np.linalg.norm(angular_momentum)),
                       "energy": float(0.5 * mass * float(velocity @ velocity) + 0.5 * float(omega @ inertia_world @ omega))})
    first = series[0]
    momentum_scale = max(float(np.linalg.norm(first["momentum"])), 1e-30)
    angular_scale = max(first["angular_momentum_norm"], 1e-30)
    summary = {
        "samples": len(series), "steps": total,
        "momentum_drift": max(float(np.linalg.norm(np.array(s["momentum"]) - np.array(first["momentum"]))) / momentum_scale for s in series),
        "angular_momentum_norm_drift": max(abs(s["angular_momentum_norm"] - first["angular_momentum_norm"]) / angular_scale for s in series),
        "angular_momentum_vector_drift": max(float(np.linalg.norm(np.array(s["angular_momentum"]) - np.array(first["angular_momentum"]))) / angular_scale for s in series),
        "energy_drift": max(abs(s["energy"] - first["energy"]) / max(first["energy"], 1e-30) for s in series),
        "series": series}
    log(f"conservation over {total} unforced step(s): momentum drift {summary['momentum_drift']:.2e}, |L| drift {summary['angular_momentum_norm_drift']:.2e}, L vector drift {summary['angular_momentum_vector_drift']:.2e}, energy drift {summary['energy_drift']:.2e}")
    return summary


def overlaps(stage, paths):
    """How many of the sampled colliders overlap another collider, asked of PhysX at shape level.

    Every hull belongs to the one rigid body, so overlapping hulls generate no contact and cost nothing at runtime.
    They are still a statement about the source geometry, and an asset whose parts interpenetrate cannot be handed to
    anything that reasons about clearance.
    """
    result = {"method": "", "sampled": 0, "with_overlap": 0, "hits_total": 0, "error": ""}
    try:
        from omni.physx import get_physx_scene_query_interface
        from pxr import PhysicsSchemaTools

        query = get_physx_scene_query_interface()
        for path in paths:
            counter = {"hits": 0}

            def report_hit(hit, counter=counter, path=path):
                if str(hit.collision) != path:
                    counter["hits"] += 1
                return True

            encoded = PhysicsSchemaTools.encodeSdfPath(Sdf.Path(path))
            query.overlap_mesh(encoded[0], encoded[1], report_hit, False)
            result["sampled"] += 1
            result["hits_total"] += counter["hits"]
            result["with_overlap"] += 1 if counter["hits"] else 0
        result["method"] = "physx_overlap_mesh"
        log(f"collider overlaps: {result['with_overlap']} of {result['sampled']} sampled collider(s) overlap another shape, {result['hits_total']} overlapping pair(s) reported")
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        log(f"collider overlap query unavailable: {result['error']}")
    return result


def step_cost(sim, steps, body=None):
    """Mean wall time of one physics step with the collider set resident, from rest and after a warm-up step."""
    if body is not None:
        body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))
        body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))
    sim.step(render=False)
    t_cost = time.time()
    for _ in range(steps):
        sim.step(render=False)
    return round((time.time() - t_cost) / max(steps, 1) * 1000.0, 4)


def cast_rays(origins, directions, max_t):
    """First-hit distance of every ray against the cooked colliders, or -1 where the ray misses."""
    from omni.physx import get_physx_scene_query_interface

    query = get_physx_scene_query_interface()
    distance = np.full(origins.shape[0], -1.0, dtype=np.float64)
    t_ray = time.time()
    for index in range(origins.shape[0]):
        hit = query.raycast_closest(origins[index].tolist(), directions[index].tolist(), max_t, False)
        if hit and hit.get("hit"):
            distance[index] = float(hit["distance"])
    return distance, round(time.time() - t_ray, 3)


bundle = np.load(JOB["ray_bundle"])
ray_origins = bundle["origins"]
ray_directions = bundle["directions"]
ray_max_t = float(JOB["ray_max_t"])

baseline = open_and_start(JOB["stage"], "authored")
stage, sim, body = baseline["stage"], baseline["sim"], baseline["body"]
root = stage.GetPrimAtPath(JOB["root"])
assert root, f"rigid body root missing at {JOB['root']}"

# The free-flight properties have to be the ones the asset carries, read off the opened stage before anything here
# touches it. Re-applying them in this process would make the check pass without the deliverable being right.
physx_body = PhysxSchema.PhysxRigidBodyAPI(root)
REPORT["authored_damping"] = {
    "linear": float(physx_body.GetLinearDampingAttr().Get() if physx_body.GetLinearDampingAttr() else float("nan")),
    "angular": float(physx_body.GetAngularDampingAttr().Get() if physx_body.GetAngularDampingAttr() else float("nan")),
    "sleep_threshold": float(physx_body.GetSleepThresholdAttr().Get() if physx_body.GetSleepThresholdAttr() else float("nan")),
    "gravity_disabled": bool(physx_body.GetDisableGravityAttr().Get()) if physx_body.GetDisableGravityAttr() else False}
mass_api = UsdPhysics.MassAPI(root)
REPORT["authored_mass"] = {
    "mass": float(mass_api.GetMassAttr().Get()),
    "diagonal_inertia": [float(v) for v in mass_api.GetDiagonalInertiaAttr().Get()],
    "centre_of_mass": [float(v) for v in mass_api.GetCenterOfMassAttr().Get()]}

# What PhysX simulates, read back from the cooked body: the mass, and the inertia tensor in the body frame, which
# PhysX reconstructs from the diagonal and the principal-axes rotation the asset authored. Its eigenvalues are
# therefore the authored principal moments, and comparing them is how the asset is checked rather than the solver.
mass_measured = float(body.get_masses()[0])
inertia_body = np.asarray(body.get_inertias()).reshape(3, 3).astype(np.float64)
REPORT["physx_mass"] = {"mass": mass_measured, "inertia": inertia_body.tolist(),
                        "principal_moments": sorted(float(v) for v in np.linalg.eigvalsh(inertia_body)),
                        "centre_of_mass": [float(v) for v in np.asarray(body.get_coms()[0]).reshape(-1)[:3]]}
REPORT["colliders"] = {"authored": len(JOB["collider_paths"]), "cooked_shapes": baseline["shapes"],
                       "cook_s": baseline["cook_s"], "open_s": baseline["open_s"]}
log(f"mass readback: {mass_measured:.3f} kg, principal moments {[round(v, 3) for v in REPORT['physx_mass']['principal_moments']]} kg m^2 against authored {[round(v, 3) for v in sorted(REPORT['authored_mass']['diagonal_inertia'])]}")

authored_pose = pose(body)
REPORT["authored_pose"] = {"position": authored_pose[0].tolist(), "orientation": authored_pose[1].tolist()}

REPORT["rest"] = rest(body, sim)
REPORT["max_drift"] = REPORT["rest"]["max_drift"]
REPORT["invalid_transform"] = REPORT["rest"]["invalid_transform"]
REPORT["samples"] = REPORT["rest"]["samples"]

# The collider audit runs before anything applies a load, and the authored level is measured on the same footing as
# every candidate, so the comparison table has one row per level with no privileged entry. The pose is restored and
# reported first either way: a level opened fresh starts at the authored pose, and this one has stepped.
REPORT["overlaps"] = overlaps(stage, JOB["collider_paths"][: int(JOB["overlap_sample"])])
lod_rows = []
baseline_pose = restore(body, sim, authored_pose)
baseline_distance, baseline_ray_s = cast_rays(ray_origins, ray_directions, ray_max_t)
lod_rows.append({"lod": JOB["authored_lod"], "authored": True, "stage": JOB["stage"], "cook_s": baseline["cook_s"],
                 "open_s": baseline["open_s"], "shapes": baseline["shapes"], "pose": baseline_pose,
                 "step_cost_ms": step_cost(sim, int(JOB["cost_steps"]), body), "ray_query_s": baseline_ray_s,
                 "distance": baseline_distance.tolist()})
log(f"level {JOB['authored_lod']} (authored): {int((baseline_distance > 0).sum())} ray hit(s) at pose offset {baseline_pose['offset']:.2e} su, step {lod_rows[-1]['step_cost_ms']:.3f}ms")

# The applied loads come after the rays, and the body is put back afterwards so the next thing to read a pose reads the
# authored one.
REPORT["dynamics"] = dynamics(body, sim, mass_measured, inertia_body)
REPORT["conservation"] = conserve(body, sim, mass_measured, inertia_body)
restore(body, sim, authored_pose)
sim.stop()

for entry in JOB["lods"]:
    if entry["lod"] == JOB["authored_lod"]:
        continue
    try:
        level = open_and_start(entry["path"], entry["lod"].replace(":", "_"))
        level_pose = restore(level["body"], level["sim"], authored_pose)
        distance, ray_s = cast_rays(ray_origins, ray_directions, ray_max_t)
        lod_rows.append({"lod": entry["lod"], "authored": False, "stage": entry["path"], "cook_s": level["cook_s"],
                         "open_s": level["open_s"], "shapes": level["shapes"], "pose": level_pose,
                         "step_cost_ms": step_cost(level["sim"], int(JOB["cost_steps"]), level["body"]), "ray_query_s": ray_s,
                         "distance": distance.tolist()})
        level["sim"].stop()
        log(f"level {entry['lod']}: cook {level['cook_s']:.2f}s, step {lod_rows[-1]['step_cost_ms']:.3f}ms, {int((distance > 0).sum())} ray hit(s) at pose offset {level_pose['offset']:.2e} su")
    except Exception as error:
        lod_rows.append({"lod": entry["lod"], "authored": False, "stage": entry["path"], "error": f"{type(error).__name__}: {error}"})
        log(f"level {entry['lod']} failed: {type(error).__name__}: {error}")
REPORT["lods"] = lod_rows
REPORT["wall_s"] = round(time.time() - T0, 1)

tmp = JOB["out"] + ".tmp"
with open(tmp, "w") as handle:
    json.dump(REPORT, handle)
os.replace(tmp, JOB["out"])
log(f"done, rest drift {REPORT['max_drift']:.3e} su, {len(REPORT['dynamics'])} closed-form comparison(s), {len(lod_rows)} collider level(s), report {JOB['out']}")
app.close()
'''


# ------------------------------------------------------------------------------------------------- host: the job file
JOB_OLD = '''atomic_write_text(physics_job_path, json.dumps({
    "stage": str(physics_layer_path), "root": str(Usd.Stage.Open(str(physics_layer_path)).GetDefaultPrim().GetPath()),
    "steps": PHYSICS_SMOKE_STEPS, "dt": PHYSICS_SMOKE_DT, "sample_every": PHYSICS_SMOKE_SAMPLE_EVERY,
    "meters_per_unit": float(audit_stage.GetMetadata("metersPerUnit")), "gravity": float(PHYSICS_GRAVITY), "out": str(physics_report_path)}, indent=2), producer="8.1 physics")'''

JOB_NEW = '''physics_job = {
    "stage": str(physics_layer_path), "root": _physics_default_prim,
    "steps": PHYSICS_SMOKE_STEPS, "dt": PHYSICS_SMOKE_DT, "sample_every": PHYSICS_SMOKE_SAMPLE_EVERY,
    "meters_per_unit": float(audit_stage.GetMetadata("metersPerUnit")), "gravity": float(PHYSICS_GRAVITY),
    "push_steps": int(PHYSICS_PUSH_STEPS), "drift_steps": int(PHYSICS_DRIFT_STEPS),
    "test_accel": float(PHYSICS_TEST_ACCEL), "target_omega": float(PHYSICS_TARGET_OMEGA),
    "cost_steps": int(PHYSICS_SMOKE_STEPS), "overlap_sample": int(PHYSICS_OVERLAP_SAMPLE),
    "collider_paths": collider_prim_paths, "authored_lod": str(PHYSICS_COLLIDER_APPROXIMATION),
    "lods": [{"lod": spec["lod"], "path": str(lod_layer_paths[spec["lod"]])} for spec in lod_specs],
    "ray_bundle": str(ray_bundle_path), "ray_max_t": float(ray_max_t),
    "out": str(physics_report_path)}
atomic_write_text(physics_job_path, json.dumps(physics_job, indent=2), producer="8.1 physics")'''

SCRIPT_CALL_OLD_HEAD = '''physics_smoke_script = DIR_SRC / "physics_smoke.py"
atomic_write_text(physics_smoke_script, f\'\'\'"""Open the physics overlay headless, step the zero-gravity scene, and report centre-of-mass drift. Reads its job from PHYSICS_SMOKE_JOB."""'''

NOTE_OLD = '''note(f"physics smoke: {PHYSICS_SMOKE_STEPS} zero-gravity steps at dt {PHYSICS_SMOKE_DT:.5f}s on {physics_layer_path.name} in one contained Kit child; drift ceiling {PHYSICS_SMOKE_DRIFT_MAX} su; Kit startup takes a couple of minutes before step lines stream here (kit cache {'warm' if any(physics_cache.iterdir()) else 'cold'} at {physics_cache})")'''

NOTE_NEW = '''note(f"physics measurement: {PHYSICS_SMOKE_STEPS} zero-gravity rest steps at dt {PHYSICS_SMOKE_DT:.5f}s (drift ceiling {PHYSICS_SMOKE_DRIFT_MAX} su), then {PHYSICS_PUSH_STEPS}-step force and torque pushes against closed forms, {2 * int(PHYSICS_DRIFT_STEPS)} unforced steps for momentum and energy, a {PHYSICS_OVERLAP_SAMPLE}-collider overlap query, and {len(lod_specs)} collider level(s) each ray-cast against {int(PHYSICS_LOD_RAYS)} reference rays, all in one contained Kit child; Kit startup takes a couple of minutes before step lines stream here (kit cache {'warm' if any(physics_cache.iterdir()) else 'cold'} at {physics_cache})")'''


# --------------------------------------------------------------------------------------------- host: bars and tables
ANALYSIS = '''
# ---- what PhysX simulates against what the asset authored ----------------------------------------------------------
# The tier-1 verdict is unchanged in meaning: a body at rest under zero gravity stays at rest. Everything below is the
# part that was missing, and it starts with the only comparison that can make the rest of it meaningful. PhysX
# reconstructs the body-frame tensor from the diagonal and the principal-axes rotation the asset carries, so the
# eigenvalues it reports have to be the authored principal moments. If they are not, every closed form below is being
# compared against a different body than the one this notebook measured.
physics_authored_damping = physics_report["authored_damping"]
assert abs(physics_authored_damping["linear"] - float(PHYSICS_DAMPING_REQUIRED)) < 1e-9 and abs(physics_authored_damping["angular"] - float(PHYSICS_DAMPING_REQUIRED)) < 1e-9, f"the overlay opened in the container reports linear damping {physics_authored_damping['linear']} and angular damping {physics_authored_damping['angular']} against the {PHYSICS_DAMPING_REQUIRED} free flight requires; PhysX defaults angular damping to 0.05, which removes about 1.3 percent of a one-second torque push and would be read below as an inertia error"
_authored_moments = sorted(physics_report["authored_mass"]["diagonal_inertia"])
_physx_moments = sorted(physics_report["physx_mass"]["principal_moments"])
physics_mass_agreement = abs(physics_report["physx_mass"]["mass"] - physics_report["authored_mass"]["mass"]) / max(physics_report["authored_mass"]["mass"], 1e-30)
physics_inertia_agreement = max(abs(m - a) / max(abs(a), 1e-30) for m, a in zip(_physx_moments, _authored_moments))
assert physics_mass_agreement <= float(PHYSICS_INERTIA_AGREE_TOL) and physics_inertia_agreement <= float(PHYSICS_INERTIA_AGREE_TOL), f"PhysX simulates {physics_report['physx_mass']['mass']:.3f} kg with principal moments {[round(v, 1) for v in _physx_moments]} against the {physics_report['authored_mass']['mass']:.3f} kg and {[round(v, 1) for v in _authored_moments]} this run authored (mass {physics_mass_agreement:.2e}, moments {physics_inertia_agreement:.2e} relative, tolerance {PHYSICS_INERTIA_AGREE_TOL:.0e}); the asset does not simulate the mass properties it publishes"

# ---- known forces and torques against closed forms ------------------------------------------------------------------
# Each row is one measured quantity beside the value semi-implicit Euler produces for it. The discrete form is the bar;
# the continuum value is carried alongside so the discretization term is a number in the table rather than slack in a
# tolerance. Velocity carries no such term - the integrator adds a dt per step, exactly - which is why the velocity
# rows agree to seven digits and the displacement rows would sit 1.7 percent off if compared against half a t squared.
dynamics_rows = []
for entry in physics_report["dynamics"]:
    closed_form = float(entry["closed_form"])
    relative = abs(float(entry["measured"]) - closed_form) / max(abs(closed_form), 1e-30)
    # The rotation angle is held to its own bar. PhysX integrates position with the velocity it has after the update,
    # which puts displacement on the (1 + 1/n) form to eight digits, and integrates orientation to the continuum value
    # instead; the residual there grows with how much the axis precesses inside the push, so the two cannot share a
    # tolerance without one of them being slack.
    tolerance = float(PHYSICS_ROTATION_TOL) if entry["quantity"] == "rotation_rad" else float(PHYSICS_CLOSED_FORM_TOL)
    alternate = float(entry.get("continuum", entry.get("discrete", closed_form)))
    row = {"experiment": entry["experiment"], "quantity": entry["quantity"], "axis": entry["axis"],
           "applied": round(float(entry["magnitude"]), 4), "unit": entry["unit"],
           "measured": float(entry["measured"]), "closed_form": closed_form,
           "integrator": "continuum" if "discrete" in entry else ("fixed step, post-update velocity" if "continuum" in entry else "exact"),
           "alternate_form": alternate,
           "discretization_term": abs(closed_form - alternate) / max(abs(closed_form), 1e-30),
           "relative_error": relative, "tolerance": tolerance,
           "within_tolerance": bool(relative <= tolerance)}
    dynamics_rows.append(row)
dynamics_df = cudf.DataFrame([{k: v for k, v in r.items()} for r in dynamics_rows])
physics_closed_form_worst = max(r["relative_error"] for r in dynamics_rows)
_closed_form_failures = [r for r in dynamics_rows if not r["within_tolerance"]]
assert not _closed_form_failures, "the measured response disagrees with the closed form for " + "; ".join(f"{r['experiment']} {r['quantity']}: {r['measured']:.6g} against {r['closed_form']:.6g} ({r['relative_error']:.2%} against a {r['tolerance']:.0%} bar)" for r in _closed_form_failures[:4]) + ". PhysX integrates the same equations at the same step, so a breach is a mass property, an undeclared damping term or a frame error, not solver accuracy"

# ---- momentum and energy across an unforced window ------------------------------------------------------------------
# The spin is off the principal axes on purpose: a body spinning about a principal axis conserves its angular momentum
# under an integrator that does nothing at all, so the free-precession case is the one that carries information. The
# magnitude of angular momentum and the kinetic energy are frame-independent and gated; the vector is reconstructed on
# the reported orientation and is reported against a looser bar, because a frame error shows there as a factor rather
# than as a few percent.
conservation = physics_report["conservation"]
conservation_rows = [
    {"quantity": "linear momentum", "drift": conservation["momentum_drift"], "tolerance": float(PHYSICS_MOMENTUM_TOL), "frame": "world, invariant"},
    {"quantity": "angular momentum magnitude", "drift": conservation["angular_momentum_norm_drift"], "tolerance": float(PHYSICS_MOMENTUM_TOL), "frame": "world, invariant"},
    {"quantity": "kinetic energy", "drift": conservation["energy_drift"], "tolerance": float(PHYSICS_ENERGY_TOL), "frame": "world, invariant"},
    {"quantity": "angular momentum vector", "drift": conservation["angular_momentum_vector_drift"], "tolerance": float(PHYSICS_MOMENTUM_VECTOR_TOL), "frame": "world, reconstructed from the reported orientation"},
]
for row in conservation_rows:
    row["within_tolerance"] = bool(row["drift"] <= row["tolerance"])
conservation_df = cudf.DataFrame(conservation_rows)
_conservation_failures = [r for r in conservation_rows if not r["within_tolerance"]]
assert not _conservation_failures, "conserved quantities drift across an unforced window: " + "; ".join(f"{r['quantity']} by {r['drift']:.2e} against {r['tolerance']:.0e}" for r in _conservation_failures) + f". No force or torque is applied over these {conservation['steps']} step(s), so nothing in the scene has authority to change them"

# ---- the collider audit ----------------------------------------------------------------------------------------------
physics_colliders = physics_report["colliders"]
assert physics_colliders["cooked_shapes"] == physics_colliders["authored"], f"PhysX cooked {physics_colliders['cooked_shapes']} shape(s) from the {physics_colliders['authored']} collision prim(s) this run authored; a collider that does not cook is a part of the observatory with no physical extent"
physics_overlaps = physics_report["overlaps"]
physics_overlap_frac = physics_overlaps["with_overlap"] / max(physics_overlaps["sampled"], 1)
assert physics_overlaps["method"], f"the collider overlap query did not run ({physics_overlaps['error']}); the interpenetration of the 1,600 hulls would go unmeasured"

# Coverage the per-instance floor cannot see. That floor asks whether every resolved component instance has a collider
# somewhere in its subtree, and it passes at 1.0 while geometry belonging to no instance carries none at all. The rays
# find it because they hit it: one prim on the delivered asset, a two-metre cube at the origin left behind by the source
# authoring tool. It is reported as its own quantity, capped, and queued for the rebuild rather than folded into the
# collider distance error, where it would read as several metres of hull displacement.
physics_uncollided_frac = ray_uncollided_hits / max(ray_reference_hits, 1)
assert physics_uncollided_frac <= float(PHYSICS_UNCOLLIDED_RAY_FRAC_MAX), f"{ray_uncollided_hits} of {ray_reference_hits} reference-ray hit(s) ({physics_uncollided_frac:.2%}) land first on render geometry with no collider, over the {float(PHYSICS_UNCOLLIDED_RAY_FRAC_MAX):.0%} ceiling; the prim(s) are " + ", ".join(ray_uncollided_prims[:6]) + ". Component-instance collider coverage cannot see this, because geometry outside every instance is outside what that floor quantifies"

# ---- collider levels of detail: fidelity against cost ---------------------------------------------------------------
# Fidelity is a distance in metres along a line of sight: the same ray, the distance at which it first meets the cooked
# colliders, and the distance at which it first meets the render triangles. Three quantities come out of the pair.
# Whether the level agrees about being hit at all, how far its surface sits from the real one where both are hit, and
# whether it encloses the surface: a convex approximation wraps the geometry, so the collider can only be reached
# earlier, and a level that is reached later is inside its own mesh.
#
# Two things are held apart here that a distance alone conflates. Where a ray's first surface carries no collider, the
# collider set is not late, it is absent, and the ray is excluded from the distance and envelope statistics and counted
# as a coverage finding instead. And where the body has moved, the comparison is void rather than poor: the triangles
# were sampled at the authored pose, so a level measured at a different pose is checked before its numbers are read.
_pose_offsets = [float(entry["pose"]["offset"]) for entry in physics_report["lods"] if "pose" in entry]
assert _pose_offsets and max(_pose_offsets) <= float(PHYSICS_SMOKE_DRIFT_MAX), f"a collider level was ray-cast with the body {max(_pose_offsets or [0]):.3e} su from the pose the reference triangles were sampled at, over the {PHYSICS_SMOKE_DRIFT_MAX} su this run allows; at this scale a few degrees of rotation moves the observatory's surfaces by about a metre and would be read as collider error"
_reference_hit = ray_reference_distance > 0
lod_rows = []
for entry in physics_report["lods"]:
    row = {"lod": entry["lod"], "authored": bool(entry.get("authored")), "cook_s": entry.get("cook_s", float("nan")),
           "step_cost_ms": entry.get("step_cost_ms", float("nan")), "shapes": entry.get("shapes", 0),
           "pose_offset_su": float(entry["pose"]["offset"]) if "pose" in entry else float("nan"),
           "error": entry.get("error", "")}
    if "distance" in entry:
        collider_distance = np.asarray(entry["distance"], dtype=np.float64)
        collider_hit = collider_distance > 0
        both = collider_hit & ray_reference_collidable
        difference = collider_distance[both] - ray_reference_distance[both]
        row.update({
            "hit_agreement": float((collider_hit == _reference_hit).mean()), "shared_hits": int(both.sum()),
            "collider_only_hits": int((collider_hit & ~_reference_hit).sum()),
            "missed_hits": int((~collider_hit & ray_reference_collidable).sum()),
            "distance_p50_m": float(np.median(np.abs(difference))) if both.any() else float("nan"),
            "distance_p95_m": float(np.quantile(np.abs(difference), 0.95)) if both.any() else float("nan"),
            "distance_bias_m": float(np.mean(difference)) if both.any() else float("nan"),
            "envelope_frac": float((difference <= float(PHYSICS_LOD_ENVELOPE_SLACK_M)).mean()) if both.any() else 0.0,
            "envelope_worst_m": float(difference.max()) if both.any() else float("nan")})
        # Where the collider sits inside its mesh, which prim it was. A count says a level is imperfect; a prim name
        # says what to rebuild, and on this asset the answer is specific.
        _inside = np.zeros(collider_distance.shape[0], dtype=bool)
        _inside[np.flatnonzero(both)] = difference > float(PHYSICS_LOD_ENVELOPE_SLACK_M)
        _inside_meshes = {}
        for _index in np.flatnonzero(_inside):
            _path = ray_mesh_paths[int(ray_reference_mesh[_index])]
            _inside_meshes[_path] = max(_inside_meshes.get(_path, 0.0), float(collider_distance[_index] - ray_reference_distance[_index]))
        row["inside_prims"] = sorted(_inside_meshes.items(), key=lambda kv: -kv[1])
    row["cook_within_budget"] = bool(row["cook_s"] == row["cook_s"] and row["cook_s"] <= float(PHYSICS_COOK_S_MAX))
    row["selectable"] = bool(not row["error"] and row["cook_within_budget"]
                             and row.get("shared_hits", 0) > 0
                             and row.get("hit_agreement", 0.0) >= float(PHYSICS_LOD_HIT_AGREE_MIN)
                             and row.get("distance_p95_m", float("inf")) <= float(PHYSICS_LOD_FIDELITY_TOL_M)
                             and row.get("envelope_frac", 0.0) >= float(PHYSICS_LOD_ENVELOPE_MIN)
                             and row["step_cost_ms"] == row["step_cost_ms"])
    lod_rows.append(row)
lod_df = cudf.DataFrame([{k: v for k, v in r.items() if k not in ("error", "inside_prims")} for r in lod_rows])
_measured_lods = [r for r in lod_rows if not r["error"]]
assert len(_measured_lods) >= int(PHYSICS_LOD_MEASURED_MIN), f"only {len(_measured_lods)} of the {len(lod_rows)} collider level(s) were measured, under the {PHYSICS_LOD_MEASURED_MIN} a fidelity-versus-cost comparison needs: " + "; ".join(f"{r['lod']}: {r['error']}" for r in lod_rows if r["error"])[:400]
_authored_row = next((r for r in lod_rows if r["authored"]), None)
assert _authored_row is not None and not _authored_row["error"], f"the authored collider approximation {PHYSICS_COLLIDER_APPROXIMATION} was not measured, so the level this asset ships has no fidelity number"
assert _authored_row["envelope_frac"] >= float(PHYSICS_LOD_ENVELOPE_MIN), f"the authored {PHYSICS_COLLIDER_APPROXIMATION} colliders enclose the render surface on only {_authored_row['envelope_frac']:.1%} of collidable shared ray hits, under the {float(PHYSICS_LOD_ENVELOPE_MIN):.0%} floor, worst {_authored_row['envelope_worst_m']:.3f} m inside on " + ", ".join(f"{p.rsplit('/', 1)[-1]} ({d:.3f} m)" for p, d in _authored_row["inside_prims"][:4]) + f". A convex hull of a convex mesh cannot be inside that mesh, so beyond the {float(PHYSICS_LOD_ENVELOPE_SLACK_M)} m of cooked-hull quantization this is either non-convex geometry a single hull cannot represent or a transform disagreeing between the render and physics paths"

# Selection: the cheapest level that is faithful enough, cost first because that is what a level of detail is for, with
# the cook time breaking ties. The authored level is a candidate like any other, and the report says whether it won.
_selectable = sorted((r for r in lod_rows if r["selectable"]), key=lambda r: (r["step_cost_ms"], r["cook_s"]))
assert _selectable, f"no collider level of detail meets the selection criteria (p95 hit-distance error under {PHYSICS_LOD_FIDELITY_TOL_M} m, hit agreement over {float(PHYSICS_LOD_HIT_AGREE_MIN):.0%}, enclosing on {float(PHYSICS_LOD_ENVELOPE_MIN):.0%} of shared hits); the physics asset has no defensible collider level and the numbers per level are in the table above"
physics_lod_selected = _selectable[0]
_cost_spread = (max(r["step_cost_ms"] for r in lod_rows) / max(min(r["step_cost_ms"] for r in lod_rows), 1e-9)) if lod_rows else 1.0
physics_lod_recommendation = (f"keep the authored approximation; no coarser level is both faithful enough and cheaper, and the step cost across every level measured spans only {_cost_spread:.2f} times, so on this asset the step is paid for by the {physics_colliders['authored']}-shape broad phase rather than by hull complexity and coarsening the hulls buys fidelity loss for nothing"
                              if physics_lod_selected["authored"] else
                              f"switch to {physics_lod_selected['lod']}, which costs {_authored_row['step_cost_ms'] / max(physics_lod_selected['step_cost_ms'], 1e-9):.2f} times less per step at a p95 hit-distance error of {physics_lod_selected['distance_p95_m']:.3f} m against the authored {_authored_row['distance_p95_m']:.3f} m")

# The prims whose colliders sit furthest inside their own geometry, across every level that was measured. A convex hull
# cannot be inside a convex mesh, so a prim that appears here at more than the cooking tolerance is telling the rebuild
# that a single hull is the wrong primitive for it - which on this asset is the curved sunshield membranes, where the
# hull is a chord across the camber - and it is a per-prim recommendation rather than a per-asset one.
physics_hull_unsuited = {}
for _row in lod_rows:
    for _path, _depth in _row.get("inside_prims", []):
        physics_hull_unsuited[_path] = max(physics_hull_unsuited.get(_path, 0.0), _depth)
physics_hull_unsuited = sorted(physics_hull_unsuited.items(), key=lambda kv: -kv[1])
'''

ANALYSIS_TAIL = '''
physics_dynamics_state = "physics_dynamics_pass" if (not _closed_form_failures and not _conservation_failures
                                                     and physics_colliders["cooked_shapes"] == physics_colliders["authored"]
                                                     and _authored_row["step_cost_ms"] <= float(PHYSICS_STEP_COST_MS_MAX)
                                                     and _selectable) else "physics_dynamics_fail"
assert _authored_row["step_cost_ms"] <= float(PHYSICS_STEP_COST_MS_MAX), f"one physics step with the authored collider set costs {_authored_row['step_cost_ms']:.3f} ms against the {PHYSICS_STEP_COST_MS_MAX} ms of a 60 Hz frame; a twin that cannot step in real time cannot be driven by one"
physics_lane = {
    "rest": {"max_drift": physics_drift, "steps": physics_report["steps"], "ceiling": float(PHYSICS_SMOKE_DRIFT_MAX),
             "invalid_transform": physics_report["invalid_transform"], "state": physics_smoke_state},
    "mass_properties": {"authored": physics_report["authored_mass"], "physx": physics_report["physx_mass"],
                        "mass_agreement": physics_mass_agreement, "moment_agreement": physics_inertia_agreement,
                        "terms": physics_inertia_terms, "damping": physics_authored_damping},
    "closed_form": dynamics_rows, "conservation": conservation_rows,
    "colliders": {**physics_colliders, "overlap": physics_overlaps, "overlap_frac": physics_overlap_frac,
                  "step_cost_ms": _authored_row["step_cost_ms"]},
    "levels_of_detail": lod_rows, "selected": physics_lod_selected["lod"],
    "recommendation": physics_lod_recommendation, "hull_unsuited_prims": physics_hull_unsuited,
    "rays": {"count": int(PHYSICS_LOD_RAYS), "reference_hits": ray_reference_hits, "max_t": ray_max_t,
             "collidable_hits": int(ray_reference_collidable.sum()), "uncollided_hits": ray_uncollided_hits,
             "uncollided_frac": physics_uncollided_frac, "uncollided_prims": ray_uncollided_prims,
             "reference": "Warp BVH first hit against the world-space render triangles"},
    "state": physics_dynamics_state}
atomic_write_text(DIR_REPORTS / "physics_dynamics.json", json.dumps(physics_lane, indent=2, default=str), producer="8.1 physics", sources=[physics_report_path, ray_bundle_path])
physics_group_csv = DIR_REPORTS / "physics_mass_groups.csv"
physics_df.to_csv(str(physics_group_csv) + ".tmp", index=False)
os.replace(str(physics_group_csv) + ".tmp", physics_group_csv)
record_artifact(physics_group_csv, producer="8.1 physics", sources=[physics_layer_path], note="one row per mass group with its volume, the method that produced it, its centroid, its principal extents and its share of the cited mass")
'''


# --------------------------------------------------------------------------------------------------- host: the figure
FIGURE = '''
# Three panels, one per claim. The closed-form residuals say the mass properties are the ones being simulated; the
# conserved quantities say the unforced window is unforced; the fidelity-versus-cost plane says which collider level
# the physics asset should ship and what it costs to be that faithful.
_fig, _axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
_labels = [f"{r['experiment']}\\n{r['quantity'].split('_')[0]}" for r in dynamics_rows]
_errors = [max(r["relative_error"], 1e-9) for r in dynamics_rows]
_axes[0].barh(range(len(_errors)), _errors, color=["#76b900" if r["within_tolerance"] else "#c00000" for r in dynamics_rows])
_axes[0].axvline(float(PHYSICS_CLOSED_FORM_TOL), color="#333333", linestyle="--", label=f"rate tolerance {float(PHYSICS_CLOSED_FORM_TOL):.0%}")
_axes[0].axvline(float(PHYSICS_ROTATION_TOL), color="#888888", linestyle=":", label=f"rotation tolerance {float(PHYSICS_ROTATION_TOL):.0%}")
for _index, _row in enumerate(dynamics_rows):
    if _row["discretization_term"] > 0:
        _axes[0].plot([_row["discretization_term"]], [_index], marker="d", color="#0071c5", markersize=6,
                      label="continuum-versus-discrete term" if _index == next(i for i, r in enumerate(dynamics_rows) if r["discretization_term"] > 0) else None)
_axes[0].set_yticks(range(len(_labels)))
_axes[0].set_yticklabels(_labels, fontsize=7)
_axes[0].set_xscale("log")
_axes[0].set_xlabel("relative difference from the closed form")
_axes[0].set_title(f"applied force and torque against closed form\\nworst {physics_closed_form_worst:.1e}", fontsize=9)
_axes[0].legend(fontsize=7, loc="lower right")

_series = conservation["series"]
_steps = [s["step"] for s in _series]
_first = _series[0]
for _key, _label, _scale in (("momentum", "linear momentum", max(float(np.linalg.norm(_first["momentum"])), 1e-30)),
                             ("angular_momentum", "angular momentum", max(_first["angular_momentum_norm"], 1e-30))):
    _axes[1].plot(_steps, [float(np.linalg.norm(np.array(s[_key]) - np.array(_first[_key]))) / _scale for s in _series], label=_label)
_axes[1].plot(_steps, [abs(s["energy"] - _first["energy"]) / max(_first["energy"], 1e-30) for s in _series], label="kinetic energy")
_axes[1].axhline(float(PHYSICS_MOMENTUM_TOL), color="#333333", linestyle="--", label=f"momentum tolerance {float(PHYSICS_MOMENTUM_TOL):.0e}")
_axes[1].set_yscale("log")
_axes[1].set_xlabel("unforced step")
_axes[1].set_ylabel("relative drift from the first sample")
_axes[1].set_title(f"conserved quantities over {conservation['steps']} unforced steps\\nspin off the principal axes", fontsize=9)
_axes[1].legend(fontsize=7)

for _row in lod_rows:
    if _row["error"] or _row.get("shared_hits", 0) == 0:
        continue
    _axes[2].scatter([_row["step_cost_ms"]], [_row["distance_p95_m"]],
                     s=140 if _row["lod"] == physics_lod_selected["lod"] else 70,
                     marker="*" if _row["lod"] == physics_lod_selected["lod"] else ("o" if _row["selectable"] else "x"),
                     color="#76b900" if _row["selectable"] else "#c00000")
    _axes[2].annotate(f"{_row['lod']}\\n{_row['envelope_frac']:.0%} enclosing", (_row["step_cost_ms"], _row["distance_p95_m"]),
                      textcoords="offset points", xytext=(6, 4), fontsize=6.5)
_axes[2].axhline(float(PHYSICS_LOD_FIDELITY_TOL_M), color="#333333", linestyle="--", label=f"fidelity tolerance {PHYSICS_LOD_FIDELITY_TOL_M} m")
_axes[2].axvline(float(PHYSICS_STEP_COST_MS_MAX), color="#888888", linestyle=":", label=f"one 60 Hz frame {PHYSICS_STEP_COST_MS_MAX:.1f} ms")
_axes[2].set_xscale("log")
_axes[2].set_yscale("log")
_axes[2].set_xlabel("mean physics step cost (ms)")
_axes[2].set_ylabel("p95 ray hit-distance error against the triangles (m)")
_axes[2].set_title(f"collider fidelity against cost over {ray_reference_hits:,} reference hits\\nselected {physics_lod_selected['lod']}", fontsize=9)
_axes[2].legend(fontsize=7, loc="upper right")
physics_fig = save_fig(_fig, "physics_dynamics.png", data={
    "closed_form": dynamics_rows, "conservation": conservation_rows, "levels_of_detail": [{k: v for k, v in r.items() if k != "error"} for r in lod_rows],
    "selected_lod": physics_lod_selected["lod"], "rays": int(PHYSICS_LOD_RAYS)},
    sources=[physics_report_path, ray_bundle_path])
plt.close(_fig)
'''

PRINTS = '''
mlflow_task_end("G1-20-smoke", metrics={"max_drift": physics_drift, "wall_s": physics_report["wall_s"],
                                        "closed_form_worst": physics_closed_form_worst,
                                        "moment_agreement": physics_inertia_agreement,
                                        "step_cost_ms": _authored_row["step_cost_ms"],
                                        "overlap_frac": physics_overlap_frac}, artifacts=[physics_report_path])
step_done("physics_smoke", drift=f"{physics_drift:.2e}", closed_form=f"{physics_closed_form_worst:.1e}", lod=physics_lod_selected["lod"], state=physics_smoke_state)
print(f"physics rest {physics_smoke_state}: max centre-of-mass drift {physics_drift:.3e} su over {physics_report['steps']} steps ({physics_report['wall_s']}s wall for the whole session, ceiling {PHYSICS_SMOKE_DRIFT_MAX}), invalid transforms {physics_report['invalid_transform']}")
print(f"mass properties simulated as authored: {physics_report['physx_mass']['mass']:.1f} kg to {physics_mass_agreement:.1e} and principal moments {[round(v) for v in _physx_moments]} kg m^2 to {physics_inertia_agreement:.1e} relative (tolerance {PHYSICS_INERTIA_AGREE_TOL:.0e}); damping authored at {physics_authored_damping['linear']}/{physics_authored_damping['angular']} linear/angular, gravity disabled {physics_authored_damping['gravity_disabled']}")
print(f"closed forms {physics_dynamics_state}: {len(dynamics_rows)} comparison(s) over {PHYSICS_PUSH_STEPS}-step pushes, worst relative difference {physics_closed_form_worst:.2e}; the rate and displacement rows are held to {float(PHYSICS_CLOSED_FORM_TOL):.0%} and the rotation rows to {float(PHYSICS_ROTATION_TOL):.0%}, because PhysX puts displacement on the (1 + 1/n) fixed-step form to {max(r['relative_error'] for r in dynamics_rows if r['quantity'] == 'displacement_m'):.1e} and puts the rotation angle on the continuum form instead, a {max(r['discretization_term'] for r in dynamics_rows):.1%} difference reported as its own column")
print(f"conservation over {conservation['steps']} unforced step(s): linear momentum {conservation['momentum_drift']:.2e}, angular-momentum magnitude {conservation['angular_momentum_norm_drift']:.2e}, kinetic energy {conservation['energy_drift']:.2e}, angular-momentum vector {conservation['angular_momentum_vector_drift']:.2e} relative drift")
print(f"colliders: {physics_colliders['cooked_shapes']} of {physics_colliders['authored']} authored collision prim(s) cooked in {physics_colliders['cook_s']:.2f}s (cold cook; PhysX caches the result, so a repeat is under a second), one step costs {_authored_row['step_cost_ms']:.3f}ms (ceiling {PHYSICS_STEP_COST_MS_MAX} ms); {physics_overlaps['with_overlap']} of {physics_overlaps['sampled']} sampled collider(s) overlap another shape ({physics_overlap_frac:.0%}, {physics_overlaps['hits_total']} overlapping pair(s)) by {physics_overlaps['method']}")
print(f"collider level of detail: {physics_lod_recommendation}; authored {PHYSICS_COLLIDER_APPROXIMATION} sits at p95 {_authored_row['distance_p95_m']:.3f} m from the render triangles over {_authored_row['shared_hits']:,} collidable shared hit(s), encloses on {_authored_row['envelope_frac']:.1%}, agrees about being hit on {_authored_row['hit_agreement']:.1%}, ray-cast at {_authored_row['pose_offset_su']:.1e} su from the pose the reference was sampled at")
print(f"collider coverage along the rays: {ray_uncollided_hits} of {ray_reference_hits} hit(s) ({physics_uncollided_frac:.2%}, ceiling {float(PHYSICS_UNCOLLIDED_RAY_FRAC_MAX):.0%}) land first on render geometry with no collider" + (f" on {len(ray_uncollided_prims)} prim(s): {', '.join(ray_uncollided_prims)}" if ray_uncollided_prims else "; every surface the bundle reaches is collidable"))
print(f"prims a single hull does not suit: {len(physics_hull_unsuited)} prim(s) sit more than the {float(PHYSICS_LOD_ENVELOPE_SLACK_M)} m cooking tolerance inside their own collider across the measured levels" + (f", worst " + ", ".join(f"{p.rsplit('/', 1)[-1]} at {d:.3f} m" for p, d in physics_hull_unsuited[:4]) + "; a convex hull of a curved shell is a chord across its camber, so these are Week 3 candidates for a decomposed or signed-distance collider rather than a hull" if physics_hull_unsuited else "; every collider encloses its geometry"))
display(dynamics_df.to_pandas()[[c for c in ("experiment", "quantity", "axis", "applied", "unit", "measured", "closed_form", "integrator", "alternate_form", "relative_error", "tolerance") if c in dynamics_df.columns]])
display(conservation_df)
display(lod_df.to_pandas()[[c for c in ("lod", "authored", "shapes", "cook_s", "step_cost_ms", "hit_agreement", "distance_p50_m", "distance_p95_m", "distance_bias_m", "envelope_frac", "envelope_worst_m", "selectable") if c in lod_df.columns]])
display(physics_smoke_df.tail(6))
display(Markdown(f"**Observation.** The tier-1 result is still here and still necessary: {physics_drift:.2e} stage units of drift over {physics_report['steps']} zero-gravity steps. It is no longer the whole of the physics evidence. PhysX reports the mass this notebook authored to {physics_mass_agreement:.0e} and the principal moments to {physics_inertia_agreement:.0e}, so the closed-form comparisons are about this body rather than about a solver's defaults. Under a {dynamics_rows[0]['applied']:.0f} N force and torques sized from the world-frame inertia tensor, velocity, displacement, angular velocity and rotation angle all land within {physics_closed_form_worst:.1e} of the closed form for the integrator PhysX runs, and that qualifier is doing work: displacement follows the fixed-step (1 + 1/n) form to {max(r['relative_error'] for r in dynamics_rows if r['quantity'] == 'displacement_m'):.0e} while the rotation angle follows the continuum one, a {max(r['discretization_term'] for r in dynamics_rows):.1%} difference that appears as a column rather than as slack in a tolerance. Over {conservation['steps']} unforced steps with the spin deliberately off the principal axes, linear momentum holds to {conservation['momentum_drift']:.0e}, the magnitude of angular momentum to {conservation['angular_momentum_norm_drift']:.0e} and kinetic energy to {conservation['energy_drift']:.0e}. The mass distribution itself changed: adding each group's own inertia to the parallel-axis sum moved the implied radius of gyration from {physics_inertia_terms['gyration_point_mass_m']:.2f} m to {physics_inertia_terms['gyration_m']:.2f} m on a body 28 m across, and the self term is {physics_inertia_terms['self_share']:.0%} of the tensor, which is the size of what the tier-1 point-mass sum omitted. The colliders are now measured rather than counted: {physics_colliders['cooked_shapes']} hulls step in {_authored_row['step_cost_ms']:.2f} ms, {physics_overlap_frac:.0%} of a sampled {physics_overlaps['sampled']} overlap another hull, and against {int(ray_reference_collidable.sum()):,} collidable reference ray hits the authored level sits {_authored_row['distance_p95_m']:.2f} m from the render surface at p95 with a {_authored_row['distance_p50_m']:.2f} m median, enclosing it on {_authored_row['envelope_frac']:.0%}. The gap between that median and that p95 is the shape of the asset rather than a fault: a hull spans the openings between booms that the geometry leaves empty. The selection says: {physics_lod_recommendation}." + (f" The rays also found what the collider coverage floor cannot: {ray_uncollided_hits} of them meet render geometry with no collider at all, all of it {', '.join(ray_uncollided_prims)} — a two-metre cube at the origin, present in the delivered source, belonging to no component instance and therefore invisible to a per-instance coverage floor that reads 1.000. It is queued for Week 3." if ray_uncollided_prims else " Every surface the bundle reaches carries a collider.")))
'''





# --------------------------------------------------------------------------------------------------------- prose
MD_AUTHORING = '''<a id="sec8-1-5"></a>
### 8.1.5 Physics Reconstruction & Mass Properties

Task G1-20 [feature engineering; simulation parametrization]. Author the physics overlay over the flattened textured
stage: one rigid body at the assembly root, a knob-selected collision approximation on every mesh, the NASA-cited total
mass, and a mass distribution built from the geometry. Three things about that distribution are worth stating plainly,
because the previous revision stated none of them.

**The citation is bundled, and its scope is reconciled.** `docs/refs/nasa_webb_fact_sheet.provenance.txt` carries the
url, the retrieval time, the sha256 and the quoted fact, and section 3 now copies both the document and its provenance
record into `baseline/refs/` after checking that the document still hashes to what the record claims. The quoted fact is
*Total Payload Mass: Approx 6200 kg, including observatory, on-orbit consumables and launch vehicle adaptor*. Two of
those three the geometry does not represent: there is no propellant and no adaptor in this model. Distributing 6200 kg
over the structure that *is* modelled therefore biases every component's mass upward, and the direction of that bias is
recorded with the number rather than left for a reader to work out.

**No group leaves the distribution.** Each group's mass is its share of the total by convex-hull volume, and the hull
is where the previous revision lost parts of the observatory: a flat group - a sunshield membrane is flat by design -
has no convex volume, `ConvexHull` raised, and the handler recorded zero volume at info-log severity, which removed
that group from a volume-weighted distribution without anything failing. Here a group whose hull does not resolve falls
back to its oriented bounding box with every extent floored at a thickness taken from the data: the low quantile of the
thinnest principal extent across the groups whose hulls did resolve. The number of groups that needed the fallback is
reported and capped, a group ending at zero mass is a hard failure, and the centroid is now the volume-weighted
centroid of the hull rather than the mean of its vertices, which for a boom or a truss is a different point.

**The inertia tensor stopped being a point-mass sum.** Treating each group as its mass concentrated at its own centroid
gives the parallel-axis term and omits each group's inertia about its own centre. On this asset that omission is not a
coarse approximation, it is an error: the largest groups are assemblies whose hulls span the structure, so their
centroids sit near the observatory's own centre of mass, and the point-mass-only tensor implied a **1.15 m radius of
gyration for a body 28 by 15 by 12 m**. Adding each group's own inertia as a uniform box of its principal extents
restores the missing term. Both are reported, the ratio between them says how much was missing, and the radius of
gyration now has a floor it has to clear. The tensor is then checked for the properties any inertia tensor must have -
symmetry, positive definiteness, the triangle inequality on the principal moments - and the principal-axes quaternion
the asset publishes is checked by rotating the tensor back through it and reading the residual off the diagonal.
'''

MD_LOD = '''<a id="sec8-1-6"></a>
### 8.1.6 Collider Levels Of Detail & The Ray Reference

The overlay ships 1,600 convex hulls because that is what `PHYSICS_COLLIDER_APPROXIMATION` says, and nothing so far has
measured what that choice costs or how closely those hulls follow the geometry a camera sees. This section builds the
evidence for both, and the fidelity half of it is a distance in metres rather than a count of hulls.

One seeded bundle of rays is fired at the observatory. Origins sit on a sphere of one and a half bounding radii so
every ray starts outside the structure; targets are drawn inside the bounding box so the rays graze members instead of
all passing through the middle. For each ray, two distances: where it first meets the **render triangles**, computed
here on the device with an NVIDIA Warp BVH over the same world-space triangulation the geometry audit uses, and where
it first meets the **cooked colliders**, measured inside the container by the PhysX scene query. Their difference is
the collider error along a line of sight, which is a quantity a modeller can act on.

Three things come out of the pair, per collider level of detail. Whether the level agrees with the triangles about
being hit at all. How far its surface sits from the real one where both are hit, at the median and at p95. And whether
it *encloses* the surface: a convex approximation wraps the geometry it approximates, so a ray must reach the collider
no later than it reaches the triangles, and a level that is reached later is sitting inside its own mesh. That last one
is a property, not a preference, and the authored level has to satisfy it.

Two things are held apart that a distance alone conflates, and both were learned by getting them wrong first. Where a
ray's first surface carries no collider, the collider set is not late, it is absent; the Warp query returns the triangle
it hit as well as the distance, so that ray is attributed to a prim, excluded from the distance statistics and counted
as a coverage finding. This is what found `/root/Cube/Cube` — a two-metre cube at the origin, present in the delivered
source, belonging to no component instance and therefore invisible to a collider-coverage floor computed per instance,
which reads 1.000. And where the body has moved, the comparison is void rather than poor: the applied-load experiments
leave the observatory a few degrees rotated, which displaces its surfaces by about a metre, so the collider audit runs
before any load is applied, the pose is restored and reported with every ray row, and the notebook refuses a row whose
pose is not the one the reference triangles were sampled at.

Each candidate is one USD overlay that sublayers the physics overlay and changes exactly one authored decision — the
approximation, and where the level names one, the hull vertex limit — so the levels differ in nothing else.

The container cooks each of them, times the cook and the step, and casts the same rays. The selection is then stated
rather than assumed: the cheapest level whose fidelity clears the tolerance, with the cook time breaking ties, and the
authored level competing on the same terms.

Two valid UsdPhysics approximations are deliberately not in the sweep, for measured reasons rather than aesthetic ones.
`meshSimplification` is a triangle mesh, and PhysX refuses a triangle-mesh collision on a *dynamic* body: it emitted one
error-severity record per collider — 1,600 of them — silently substituted a convex hull, and returned results identical
to the default hull to the last digit. It is therefore not a level of detail on this asset, it is the default hull with
1,600 errors attached. `convexDecomposition` cooks a separate decomposition per mesh and this phase has not budgeted
that cook, which is a scope statement. The cook cost is worth stating for the levels that are here: 1,600 convex hulls
take **318 s to cook cold and 0.8 s** once PhysX's cooked-collision cache holds them, and that cache is mounted into the
container, so only the first run of a given level pays for it.
'''

MD_MEASURE = '''<a id="sec8-1-7"></a>
### 8.1.7 Contained Physics Measurement: Rest, Applied Loads, Conservation, Colliders

One Kit session, four measurements. A Kit start on this image costs minutes and the physics itself costs seconds, so
the rest smoke, the applied-load experiments, the conservation window and the collider audit all run in the same
contained child rather than paying that start four times.

**Rest.** The tier-1 result: open the overlay headless in the pinned container, step the zero-gravity scene, and
require the body at rest to stay at rest with centre-of-mass drift under the ratified ceiling and no invalid transform.
It is necessary and nearly tautological, which is why it is now the first of four rather than the whole lane.

**What is simulated is what was authored.** PhysX rebuilds the body-frame inertia tensor from the diagonal and the
principal-axes rotation the asset carries, so the eigenvalues it reports back must be the authored principal moments,
and the mass must be the authored mass. That comparison comes first because every closed form after it is only about
this observatory if it holds. The free-flight properties are read off the opened stage rather than applied here: PhysX
defaults angular damping to 0.05, which removes about 1.3 percent of a one-second torque push, and a check that
re-applied the property it was testing would pass while the shipped asset stayed wrong.

**Applied loads against closed forms.** A constant force sized from the cited mass, and one torque per world axis sized
from the world-frame inertia tensor so each push ends at the same target rate. Because that tensor is not diagonal in
world axes, the resulting angular velocity is not parallel to the torque, so the comparison exercises the whole tensor
rather than one moment. The closed forms are the ones for **semi-implicit Euler at a fixed step**, not the continuum
solutions: velocity is exact under that integrator, and position is not - it accumulates the post-update velocity, so
it lands at half a t squared times (1 + 1/n). Both are reported, so the discretization term appears as a column instead
of hiding inside a tolerance.

**Conservation.** An unforced window with the spin deliberately off the principal axes. A body spinning about a
principal axis conserves its angular momentum under an integrator that does nothing at all, so the free-precession case
is the one that carries information: the solver has to integrate Euler's equations for the magnitude of angular
momentum and the kinetic energy to stay put. The magnitude and the energy are frame-independent and gated; the vector
is reconstructed from the reported orientation and is reported against a looser bar, where a frame error would show as
a factor rather than as a few percent.

**Colliders.** How many of the authored collision prims actually cooked, how long that took, what a step costs with
them resident, how many of a seeded sample overlap another hull at shape level, and the ray distances for every level
of detail. The overlap number is a Week 3 input rather than a release bar: every hull belongs to the one rigid body, so
overlapping hulls generate no contact and cost nothing at runtime, and the number is a statement about the source
geometry rather than about this run.
'''

MD_REFS = '''
Cited references are bundled and hash-checked at this point too. The mass citation existed on disk with its url,
retrieval time, sha256 and quoted fact, and nothing copied it into the run, so the acceptance row pointed at a path a
reviewer unpacking the archive would not find. Every `*.provenance.txt` under `docs/refs/` is now verified against the
document beside it and both are copied into `baseline/refs/`, because a provenance record that is never checked is a
claim rather than a control.
'''


# --------------------------------------------------------------------------------------------------------- acceptance
ACCEPT_OLD = '''    {"id": "W2-M", "tier": "release", "criterion": f"G1-20 physics reconstruction tier 1: colliders on every component instance (floor {PHYSICS_COLLIDER_COVERAGE_FLOOR}), cited mass properties, zero-gravity smoke drift under {PHYSICS_SMOKE_DRIFT_MAX} stage units", "plan_ref": "plan revision 4, G1-20: collision approximations per component class, MassAPI with the cited observatory mass, zero-gravity load-and-step smoke",
     "evidence": "usd_files/physics_model_a.usda, reports/physics_report.json, docs/refs/nasa_webb_fact_sheet.provenance.txt", "measured": f"collider coverage {physics_collider_coverage:.3f} over {len(instance_members)} instances ({physics_collider_count} colliders), mass {physics_mass_kg} kg cited, smoke drift {physics_drift:.2e} su over {PHYSICS_SMOKE_STEPS} steps: {physics_smoke_state}", "status": "pass" if (physics_collider_coverage >= PHYSICS_COLLIDER_COVERAGE_FLOOR and physics_smoke_state == "physics_smoke_pass") else "fail", "owner": "Michal, Swapnil"},
]'''

ACCEPT_NEW = '''    {"id": "W2-M", "tier": "release", "criterion": f"G1-20 physics reconstruction tier 1: colliders on every component instance (floor {PHYSICS_COLLIDER_COVERAGE_FLOOR}), mass properties from the bundled citation with no group at zero mass and a radius of gyration over {PHYSICS_GYRATION_MIN_M} m, zero-gravity smoke drift under {PHYSICS_SMOKE_DRIFT_MAX} stage units", "plan_ref": "plan revision 4, G1-20: collision approximations per component class, MassAPI with the cited observatory mass, zero-gravity load-and-step smoke",
     "evidence": "usd_files/physics_model_a.usda, reports/physics_report.json, reports/physics_mass_groups.csv, baseline/refs/nasa_webb_fact_sheet.provenance.txt", "measured": f"collider coverage {physics_collider_coverage:.3f} over {len(instance_members)} instances ({physics_collider_count} colliders), mass {physics_mass_kg} kg cited and bundled, {len(physics_zero_mass_groups)} group(s) at zero mass, radius of gyration {physics_inertia_terms['gyration_m']:.2f} m ({physics_inertia_terms['gyration_point_mass_m']:.2f} m before the self-inertia term), smoke drift {physics_drift:.2e} su over {PHYSICS_SMOKE_STEPS} steps: {physics_smoke_state}", "status": "pass" if (physics_collider_coverage >= PHYSICS_COLLIDER_COVERAGE_FLOOR and physics_smoke_state == "physics_smoke_pass" and not physics_zero_mass_groups and physics_inertia_terms["gyration_m"] >= float(PHYSICS_GYRATION_MIN_M)) else "fail", "owner": "Michal, Swapnil"},
    {"id": "W2-P", "tier": "release", "criterion": f"G1-20 physics tier 2: PhysX simulates the authored mass and principal moments to {PHYSICS_INERTIA_AGREE_TOL:.0e}, applied force and torque match the fixed-step closed forms within {float(PHYSICS_CLOSED_FORM_TOL):.0%}, momentum and energy hold across an unforced window, and one collider level of detail is selectable on measured fidelity against cost", "plan_ref": "plan revision 4, G1-20: physics reconstruction beyond a rest state, with collider audit and level-of-detail selection",
     "evidence": "reports/physics_dynamics.json, audit/collider_ray_bundle.npz, figures/physics_dynamics.png", "measured": f"mass and moments agree to {physics_mass_agreement:.0e}/{physics_inertia_agreement:.0e}, {len(dynamics_rows)} closed-form comparison(s) worst {physics_closed_form_worst:.1e}, momentum {conservation['momentum_drift']:.0e} and energy {conservation['energy_drift']:.0e} drift, {physics_colliders['cooked_shapes']} hulls step in {_authored_row['step_cost_ms']:.2f} ms, selected level {physics_lod_selected['lod']} at p95 {physics_lod_selected['distance_p95_m']:.2f} m over {int(ray_reference_collidable.sum())} collidable ray hit(s) with {physics_uncollided_frac:.2%} of hits on uncollided geometry: {physics_dynamics_state}", "status": "pass" if physics_dynamics_state == "physics_dynamics_pass" else "fail", "owner": "Michal, Swapnil"},
]'''

STATE_ROW_OLD = '''    {"state": "physics_smoke", "value": physics_smoke_state, "evidence": f"max drift {physics_drift:.2e} su over {PHYSICS_SMOKE_STEPS} steps at zero gravity, ceiling {PHYSICS_SMOKE_DRIFT_MAX}"},'''

STATE_ROW_NEW = '''    {"state": "physics_smoke", "value": physics_smoke_state, "evidence": f"max drift {physics_drift:.2e} su over {PHYSICS_SMOKE_STEPS} steps at zero gravity, ceiling {PHYSICS_SMOKE_DRIFT_MAX}"},
    {"state": "physics_dynamics", "value": physics_dynamics_state, "evidence": f"mass and principal moments simulated as authored to {physics_mass_agreement:.0e}/{physics_inertia_agreement:.0e}, {len(dynamics_rows)} closed-form comparison(s) worst {physics_closed_form_worst:.1e}, momentum {conservation['momentum_drift']:.0e} and energy {conservation['energy_drift']:.0e} drift over {conservation['steps']} unforced steps, {physics_colliders['cooked_shapes']} collider(s) at {_authored_row['step_cost_ms']:.2f} ms per step, collider level {physics_lod_selected['lod']} selected on fidelity against cost"},'''

RESULTS_OLD = '''    "physics": {"mass_kg": physics_mass_kg, "com": physics_com, "inertia_diag": physics_inertia_diag, "collider_count": physics_collider_count, "collider_coverage": physics_collider_coverage, "smoke_state": physics_smoke_state'''

RESULTS_NEW = '''    "physics": {"mass_kg": physics_mass_kg, "com": physics_com, "inertia_diag": physics_inertia_diag, "collider_count": physics_collider_count, "collider_coverage": physics_collider_coverage, "smoke_state": physics_smoke_state,
                "inertia_terms": physics_inertia_terms, "volume_methods": physics_volume_methods, "extent_floor": physics_extent_floor,
                "zero_mass_groups": len(physics_zero_mass_groups), "mass_citation": reference_rows,
                "mass_agreement": physics_mass_agreement, "moment_agreement": physics_inertia_agreement,
                "closed_form_worst": physics_closed_form_worst, "closed_form": dynamics_rows,
                "conservation": conservation_rows, "collider_step_cost_ms": _authored_row["step_cost_ms"],
                "collider_overlap_frac": physics_overlap_frac, "levels_of_detail": [{k: v for k, v in r.items() if k != "error"} for r in lod_rows],
                "selected_lod": physics_lod_selected["lod"], "lod_recommendation": physics_lod_recommendation,
                "dynamics_state": physics_dynamics_state'''


# --------------------------------------------------------------------------------------------------------- apply
def _knobs(nbk):
    nbk.sub('''PHYSICS_MEM = knob("PHYSICS_MEM", "64G")''',
            '''PHYSICS_MEM = knob("PHYSICS_MEM", "64G")
''' + KNOBS.strip("\n"))
    nbk.sub(STATE_KNOB, STATE_KNOB_NEW)
    # A source directory rather than a run directory: the citations live with the notebook and are copied into the run.
    nbk.sub('''RELEASES_ROOT = P1_ROOT / "releases"''',
            '''RELEASES_ROOT = P1_ROOT / "releases"
DIR_REFS = P1_ROOT / "docs" / "refs"''')


def _references(nbk):
    nbk.sub('''logger.info(f"plan baseline {PLAN_HASH_STATE}: revision {PLAN_REVISION} sha {PLAN_SHA_MEASURED[:16]} snapshotted to {PLAN_SNAPSHOT.name}")''',
            REFERENCES.strip("\n") + '''
logger.info(f"plan baseline {PLAN_HASH_STATE}: revision {PLAN_REVISION} sha {PLAN_SHA_MEASURED[:16]} snapshotted to {PLAN_SNAPSHOT.name}")''')


def _authoring(nbk):
    # The hull helpers go in beside the grouping, before the loop that uses them.
    nbk.sub('''xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
hull_rng = np.random.RandomState(GLOBAL_SEED)
group_rows = []
collider_count = 0''',
            HULL_HELPERS.strip("\n") + '''

xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
hull_rng = np.random.RandomState(GLOBAL_SEED)
group_rows, group_axes = [], {}
collider_count = 0''')
    nbk.sub(AUTHORING_OLD, AUTHORING_NEW)
    nbk.sub(INERTIA_OLD, INERTIA_NEW)
    nbk.sub(INERTIA_TAIL_OLD, INERTIA_TAIL_NEW)
    # The mass-distribution note now says what the citation covers and which way the bias runs.
    nbk.sub('''note(f"physics authoring: rigid body + {PHYSICS_COLLIDER_APPROXIMATION} colliders over {textured_stage_path.name}; total mass {JWST_OBSERVATORY_MASS_KG} kg (NASA fact sheet, stored citation docs/refs/nasa_webb_fact_sheet.html) distributed by {PHYSICS_INERTIA_METHOD}; output {physics_layer_path.name}")''',
            '''note(f"physics authoring: rigid body + {PHYSICS_COLLIDER_APPROXIMATION} colliders over {textured_stage_path.name}; total mass {JWST_OBSERVATORY_MASS_KG} kg from the bundled citation {reference_rows[0]['bundled_to']} distributed by {PHYSICS_INERTIA_METHOD_TIER2}; the cited total covers the observatory plus on-orbit consumables and the launch vehicle adaptor, neither of which this geometry represents, so every component mass here is biased upward and the direction is recorded with the number; output {physics_layer_path.name}")''')
    nbk.sub('''print(f"mass properties: total {physics_mass_kg} kg (cited), centre of mass ({', '.join(f'{v:.3f}' for v in physics_com)}) stage units, diagonal inertia ({', '.join(f'{v:.0f}' for v in physics_inertia_diag)}) kg su^2 by {PHYSICS_INERTIA_METHOD}; the distribution is a documented geometric approximation, not a flight value")''',
            '''print(f"mass properties: total {physics_mass_kg} kg (cited, bundled at {reference_rows[0]['bundled_to']}), centre of mass ({', '.join(f'{v:.3f}' for v in physics_com)}) stage units, diagonal inertia ({', '.join(f'{v:.0f}' for v in physics_inertia_diag)}) kg su^2 by {PHYSICS_INERTIA_METHOD_TIER2}; the self-inertia term is {physics_inertia_terms['self_share']:.0%} of the tensor and moves the implied radius of gyration from {physics_inertia_terms['gyration_point_mass_m']:.2f} m to {physics_inertia_terms['gyration_m']:.2f} m against a 28 by 15 by 12 m envelope (floor {PHYSICS_GYRATION_MIN_M} m); the distribution is a documented geometric approximation over a cited total that includes consumables and an adaptor this geometry does not carry, not a flight value")''')
    nbk.sub('''display(physics_df.sort_values("mass_kg", ascending=False).head(15))''',
            '''display(physics_df.to_pandas().sort_values("mass_kg", ascending=False).head(15)[["group", "meshes", "points", "hull_volume", "volume_method", "cx", "cy", "cz", "ex", "ey", "ez", "mass_kg"]])''')
    # Prose for the authoring section, rewritten around what the distribution now measures.
    nbk.replace_cell("### 8.1.5 Physics Reconstruction & Mass Properties", MD_AUTHORING, cell_type="markdown")


def _lods(nbk):
    nbk.insert_after('''display(physics_df.to_pandas().sort_values("mass_kg", ascending=False)''',
                     [("markdown", MD_LOD), ("code", LOD_CELL)])
    nbk.replace_cell("### 8.1.6 Zero-G Load & Step Smoke", MD_MEASURE, cell_type="markdown")


SCRIPT_HEAD = 'physics_smoke_script = DIR_SRC / "physics_smoke.py"'
SCRIPT_TAIL = '\nphysics_report_path = DIR_REPORTS / "physics_report.json"'
# The script goes into the notebook as a plain literal rather than an interpolated one: nothing about it varies with a
# knob, every parameter arrives through the job file, and a literal is what check_embedded_scripts can compile before
# the notebook is written. That means the text may not carry the delimiter it is wrapped in.
assert "'''" not in PHYSICS_TIER2_SCRIPT and not PHYSICS_TIER2_SCRIPT.endswith("'"), "the contained physics script cannot be embedded as a plain triple-quoted literal"
SCRIPT_BLOCK = (
    "PHYSICS_TIER2_SCRIPT = '''" + PHYSICS_TIER2_SCRIPT + "'''\n"
    'physics_smoke_script = DIR_SRC / "physics_dynamics.py"\n'
    'write_container_script(physics_smoke_script, PHYSICS_TIER2_SCRIPT, "8.1 physics", '
    '"one contained Kit session: zero-gravity rest, applied force and torque against fixed-step closed forms, '
    'the unforced conservation window, and the collider audit with one cook-and-raycast pass per level of detail")\n'
    'print(f"physics measurement script written to {physics_smoke_script} ({physics_smoke_script.stat().st_size} bytes);'
    ' it holds no numeric of its own and reads every parameter from the job file below")\n'
)


def _script(nbk):
    index = nbk.find(SCRIPT_HEAD)
    head, _, rest = nbk.nb.cells[index].source.partition(SCRIPT_HEAD)
    cut = rest.find(SCRIPT_TAIL)
    assert cut > 0, "the physics cell no longer writes its report to physics_report.json right after the embedded script"
    nbk.nb.cells[index].source = head + SCRIPT_BLOCK + rest[cut + 1:]
    nbk.edits += 1
    nbk.sub(JOB_OLD, JOB_NEW)
    nbk.sub(NOTE_OLD, NOTE_NEW)


def _analysis(nbk):
    nbk.sub('''physics_smoke_df = cudf.DataFrame(physics_report["samples"])
record_artifact(physics_report_path, producer="8.1 physics", sources=[physics_layer_path], note="zero-gravity load-and-step smoke report with the drift series")''',
            '''physics_smoke_df = cudf.DataFrame(physics_report["samples"])
record_artifact(physics_report_path, producer="8.1 physics", sources=[physics_layer_path], note="one contained physics session: the zero-gravity rest series, the applied-load comparisons against closed forms, the conservation window, and the collider audit with one row per level of detail")
''' + ANALYSIS.strip("\n") + "\n" + ANALYSIS_TAIL.strip("\n") + "\n" + FIGURE.strip("\n"))
    old_tail = '''mlflow_task_end("G1-20-smoke", metrics={"max_drift": physics_drift, "wall_s": physics_report["wall_s"]}, artifacts=[physics_report_path])
step_done("physics_smoke", drift=f"{physics_drift:.2e}", state=physics_smoke_state)
print(f"physics smoke {physics_smoke_state}: max centre-of-mass drift {physics_drift:.3e} su over {physics_report['steps']} steps ({physics_report['wall_s']}s wall, ceiling {PHYSICS_SMOKE_DRIFT_MAX}), invalid transforms {physics_report['invalid_transform']}, implied mean velocity {physics_max_velocity:.3e} su/s")
display(physics_smoke_df.tail(8))'''
    nbk.sub(old_tail, PRINTS.strip("\n"))


def _reporting(nbk):
    nbk.sub(ACCEPT_OLD, ACCEPT_NEW)
    nbk.sub(STATE_ROW_OLD, STATE_ROW_NEW)
    nbk.sub(RESULTS_OLD, RESULTS_NEW)


def _checkpoints(nbk):
    nbk.sub('''        "physics_collider_coverage",
        "physics_collider_count"
    ],''',
            '''        "physics_collider_coverage",
        "physics_collider_count",
        "physics_inertia_terms",
        "physics_volume_methods",
        "physics_extent_floor",
        "physics_zero_mass_groups"
    ],''')
    nbk.sub('''    "physics_smoke": [
        "physics_smoke_df",
        "physics_drift",
        "physics_max_velocity",
        "physics_smoke_state",
        "physics_report_path"
    ],''',
            '''    "collider_lods": [
        "lod_specs",
        "lod_layer_paths",
        "collider_prim_paths",
        "ray_origins",
        "ray_directions",
        "ray_reference_distance",
        "ray_reference_hits",
        "ray_bundle_path",
        "ray_max_t",
        "ray_triangles",
        "ray_reference_collidable",
        "ray_uncollided_hits",
        "ray_uncollided_prims",
        "ray_mesh_paths",
        "ray_mesh_of_triangle",
        "ray_reference_mesh"
    ],
    "physics_smoke": [
        "physics_smoke_df",
        "physics_drift",
        "physics_max_velocity",
        "physics_smoke_state",
        "physics_report_path",
        "physics_report",
        "physics_dynamics_state",
        "dynamics_rows",
        "conservation",
        "conservation_rows",
        "lod_rows",
        "physics_lod_selected",
        "physics_lod_recommendation",
        "physics_closed_form_worst",
        "physics_mass_agreement",
        "physics_inertia_agreement",
        "physics_colliders",
        "physics_overlaps",
        "physics_overlap_frac",
        "physics_uncollided_frac"
    ],''')


def apply(nbk):
    _knobs(nbk)
    _references(nbk)
    _authoring(nbk)
    _lods(nbk)
    _script(nbk)
    _analysis(nbk)
    _reporting(nbk)
    _checkpoints(nbk)
