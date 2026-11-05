#!/usr/bin/env python3
"""W6: GPU geometry audit on NVIDIA Warp, validator severity and budget accounting, Week 3 rebuild handoff.

Closes P0-05 and P0-06.

P0-05 was severity conflation: the inventory summed every severity into a variable called warning_inventory, and
the same inherited defect was counted once per stage it composed into, so one 3,008-issue finding on the delivered
layer appeared as 21,056 issues across seven stages. The engine version also disagreed between the two validation
lanes and nothing noticed. This module separates severities, attributes every issue to the layer that authored the
prim it fires on, deduplicates by that attribution, gates each rule against its own budget rather than against a
single global count, pins both engines by version, and proves the two builds agree by executing the same contract
rules on both and comparing verdicts rule by rule.

P0-06 was the missing Week 3 handoff: the label-coverage, UV and mirroring findings were reported as counts with
no per-prim disposition, so the rebuild had nothing to work from. This module emits remediation_table.csv and
week3_rebuild_queue.csv, one row per affected prim, carrying the source layer, current and proposed class, the
component instance, the transform determinant and the repair operation, UV status and repair source, the validator
rules the prim trips, the owner and the regression test that will prove the repair.

The geometry facts behind both come from Warp kernels over the whole stage at once: per-face area from a fan
triangulation, authored-normal validity and orientation against the geometric face normal, and weld candidates
from a hash grid over every point. This is where a GPU is the right instrument in this notebook: 1,604 gprims
carry enough faces and points that the kernel time is short beside the USD read, and the numbers it produces are
exactly the ones WeldChecker and IndexedPrimvarChecker only count.
"""
TITLE = "Warp GPU geometry audit, per-rule validator budgets with layer-attributed deduplication, Week 3 rebuild queue"


# ---------------------------------------------------------------------------------------------- knobs
GEOM_KNOBS = '''# Warp geometry audit (section 8.1.4): the kernels that quantify what the validator only counts.
WARP_GEOMETRY_AUDIT = knob("WARP_GEOMETRY_AUDIT", "1", as_bool, source_note="GPU geometry audit gate; when off the remediation table and rebuild queue lose their per-face and per-vertex columns and the release gate reads a disabled geometry state, so it is on for every real run")
WARP_DEVICE = knob("WARP_DEVICE", "cuda:0", source_note="Warp device the geometry kernels launch on; cuda:0 is the device this process already holds through CUDA_VISIBLE_DEVICES, so the index is process-local and follows the Slurm allocation")
WARP_ZERO_AREA_M2 = knob("WARP_ZERO_AREA_M2", 1e-12, float, units="m^2", source_note="face area at or below which a face carries no surface. A square micrometre is twelve orders of magnitude below the smallest real feature on this observatory (the sunshield membranes are metres across) and comfortably above float32 rounding on the cross products the area comes from, so a face under it is a modelling artefact rather than a small face. Converted into stage units with metersPerUnit before it is applied")
WARP_NORMAL_UNIT_TOL = knob("WARP_NORMAL_UNIT_TOL", 1e-3, float, source_note="departure from unit length tolerated in an authored normal before it is counted invalid. Normals are stored as float32 and are usually normalised in double, so a part per thousand is loose enough not to flag rounding and tight enough to catch a normal that was never normalised or was scaled by a transform")
WARP_WELD_TOL_M = knob("WARP_WELD_TOL_M", 1e-5, float, units="m", source_note="distance under which two points of one mesh are weld candidates. Ten micrometres is the tolerance a conversion pipeline typically splits vertices below and is four orders under the millimetre features of the delivered asset, so a pair inside it is a split of one vertex rather than two distinct ones. Converted into stage units before the hash grid is built")
WARP_REFERENCE_MESHES = knob("WARP_REFERENCE_MESHES", moded(24, 8), int, units="meshes", source_note="meshes the kernel results are recomputed for on the host in double precision, so the GPU numbers are checked against an independent implementation rather than trusted. The sample is the largest meshes by face count, because that is where a float32 accumulation would drift if it were going to")
WARP_NORMAL_MATRIX_TOL = knob("WARP_NORMAL_MATRIX_TOL", 1e-6, float, source_note="largest one-minus-cosine accepted between the geometric face normal computed from world points and the local one carried through the matrix that carries authored normals into world space. The identity is exact in real arithmetic, so this is a double-precision rounding allowance and nothing else; it exists because two different wrong versions of that matrix each produced a plausible orientation count on this asset before the identity was checked")
WARP_AREA_AGREE_TOL = knob("WARP_AREA_AGREE_TOL", 2e-4, float, source_note="largest relative difference accepted between the Warp per-face area and the host double-precision recomputation on the sampled meshes. Float32 cross products over the coordinate magnitudes of this stage carry a few parts in 1e5; two parts in 1e4 leaves headroom for that without hiding a real indexing error, which would show up as order-unity")
GEOM_DEGENERATE_FACE_MAX = knob("GEOM_DEGENERATE_FACE_MAX", 800, int, units="faces", source_note="zero-area faces tolerated on a release-candidate stage. It is not zero and cannot honestly be: this notebook authors no geometry, it authors materials, semantics and physics on top of the delivered conversion, so the release candidate inherits the delivered mesh data exactly. The measured inherited count is 760 faces across 107 meshes; the bar is a ratchet just above it, and it is paired with a separate check that the release candidate carries no more of them than the delivered stage does, which is the part this notebook can actually be held to. Week 3 rebuilds the geometry and this bar goes to zero on the rebuilt candidate")
GEOM_NORMAL_INVALID_MAX = knob("GEOM_NORMAL_INVALID_MAX", 300, int, units="normals", source_note="non-finite or non-unit authored normals tolerated on a release-candidate stage, as a ratchet on the inherited count for the same reason as the zero-area bar. The measured inherited count is 279 non-unit and no non-finite normals, on the 91 meshes NormalsValidChecker independently flags; the audit and the validator agree on that mesh set exactly, which is what makes the number evidence")
GEOM_NORMAL_FLIP_FRAC_MAX = knob("GEOM_NORMAL_FLIP_FRAC_MAX", 0.02, float, source_note="fraction of scored face-vertices whose authored normal opposes the geometric face normal after the winding sign is applied, above which a mesh is queued as an orientation repair. It is not zero because a creased or double-sided part carries a few genuine oppositions; at two percent the delivered asset queues 10 of the 36 meshes that carry any, which together hold 259 opposing corners out of 1.48 million. The measurement is defined carefully because two easier definitions of it are wrong: the authored normal must be carried into world space through the inverse transpose of the prim's transform, or every part rotated past a right angle reads as reversed (16 percent of this asset), and the comparison must then be multiplied by the sign a renderer applies from the transform determinant, or all 98 mirrored prims read as fully reversed (53,446 corners) for doing nothing but being mirrored. Only corners on faces with a non-zero geometric normal are scored, so a mesh made of slivers cannot read as consistent by having nothing to compare")
GEOM_MIRROR_MIXED_MAX = knob("GEOM_MIRROR_MIXED_MAX", 8, int, units="meshes", source_note="mirrored meshes allowed to oppose their winding on some scored corners and not others. A mirroring transform applies uniformly across a prim, so a mixed prim is carrying normals that disagree among themselves rather than a handedness consequence; six of the delivered asset's 98 mirrored meshes are mixed and are queued as orientation repairs, and the ceiling sits just above that so the conversion changing under the run is caught")
GEOM_VALIDATOR_SLIVER_CEILING_M2 = knob("GEOM_VALIDATOR_SLIVER_CEILING_M2", 1e-9, float, units="m^2", source_note="ceiling on the smallest face area of a mesh ZeroAreaFaceChecker flags but the audit does not. The two tests are not the same test: the checker computes areas in the mesh's local space in float32 and flags an area that comes out exactly zero, while the audit computes them in world space against an explicit square-micrometre bar. The eight meshes where they differ carry smallest faces between 4e-11 and 8.4e-10 square metres, so this ceiling makes the disagreement a measured statement about thresholds rather than an unexplained gap; the audit finding a zero-area face the checker missed is a separate assertion and is not tolerated at all")
'''

VALIDATOR_KNOBS = '''VALIDATOR_RULE_BUDGETS = knob("VALIDATOR_RULE_BUDGETS", "ZeroAreaFaceChecker:120;NormalsValidChecker:95;WeldChecker:1550;IndexedPrimvarChecker:1350", source_note="per-rule ceilings on layer-attributed distinct issues across the release-candidate stages, as rule:max pairs. All four are inherited hygiene findings of the delivered conversion, held just above their measured counts (115 zero-area, 91 invalid-normal, 1,497 weld and 1,305 indexed-primvar findings) so they cannot grow unnoticed while the rebuild works them down. None of them is zero, because this notebook authors materials, semantics and physics over the delivered meshes rather than rebuilding them, and a bar of zero on an inherited defect would fail every run without the rebuild it is waiting for; what is gated at zero is the separate authored-layer bar below. A rule with no entry is inventoried and not gated")
VALIDATOR_AUTHORED_ISSUE_MAX = knob("VALIDATOR_AUTHORED_ISSUE_MAX", 0, int, units="findings", source_note="validator findings tolerated on layers this run authored, at any rule and any severity. Zero, and this is the bar the notebook is genuinely accountable to: the delivered conversion's defects are Week 3's, but a stage this run writes is this run's. It found two real defects when it went in, a UsdUVTexture rgb output declared color3f rather than the float3 the schema requires, which MaterialUsdPreviewSurfaceChecker reports at failure severity, and an annotation overlay rooted as a sibling of the default prim instead of under it; both are fixed rather than exempted")
VALIDATOR_WEAK_ATTRIBUTION_MAX = knob("VALIDATOR_WEAK_ATTRIBUTION_MAX", 0.02, float, source_note="fraction of issues allowed to be located by parsing their message rather than by reading the identifier the engine attaches. It is not zero because a rule that fires on a stage or a layer has no prim identifier to read and is legitimately located from its text; it is small because the identifier is what makes a prim attribution a measurement, and reading a repr instead put a file path where a prim path belonged and moved seventeen inherited findings into the authored column before this bar existed")
VALIDATOR_AUTHORED_EXEMPT = knob("VALIDATOR_AUTHORED_EXEMPT", "", source_note="rules exempt from the authored-layer bar, semicolon separated, for a finding that is a deliberate property of a check stage rather than a defect. Empty, because there is no such finding today; an entry that matches nothing is itself a failure, so the list cannot rot into a blanket suppression")
VALIDATOR_BUDGET_SEVERITIES = knob("VALIDATOR_BUDGET_SEVERITIES", "FAILURE,WARNING", source_note="severities a rule budget counts. Both, because the point of a budget is to stop a known hygiene finding from growing, and these rules report at warning severity on the stages that carry them")
VALIDATOR_ENGINE_PIN_KERNEL = knob("VALIDATOR_ENGINE_PIN_KERNEL", "1.19.3", source_note="version of the NVIDIA validation engine the in-kernel contract lane must execute on, pinned to the usd-validation-nvidia distribution in requirements.txt. Pinned rather than reported because the previous revision let the two lanes run different builds and nothing noticed")
VALIDATOR_ENGINE_PIN_CONTAINER = knob("VALIDATOR_ENGINE_PIN_CONTAINER", "1.19.0", source_note="version of the same engine shipped inside isaac-sim-6.0.1.sqsh as omni.asset_validator.core, which the container lane executes on. It is not the same build as the kernel lane and cannot be: 1.19.0 is not published on PyPI and the container image is fixed for this phase, so the two are pinned separately and what gets measured is whether they count the same defects on the same stages")
VALIDATOR_ENGINE_COMPARE_STAGES = knob("VALIDATOR_ENGINE_COMPARE_STAGES", moded("delivered_model_a,textured_release_stage", "delivered_model_a"), source_note="stages the built-in rules are re-run on with the kernel lane's engine build, so the two versions are compared on issue counts per rule rather than on a version string. The delivered stage carries every inherited finding and the textured stage is the release candidate, which is the pair the release verdict rests on; each costs about twenty seconds of host CPU")
VALIDATOR_ENGINE_AGREE_ON = knob("VALIDATOR_ENGINE_AGREE_ON", "budgeted", valid="budgeted|all|none", source_note="which rules the two engine builds are required to agree on exactly. budgeted covers the rules a release bar depends on, which is where a version difference would change a verdict; all is stricter than two different minor versions can be expected to be, since a newer build legitimately adds and refines rules; none reports the comparison without gating on it")
'''

REBUILD_KNOBS = '''# Week 3 handoff (section 8.2.9): who owns each finding and what proves it repaired.
REMEDIATION_OWNERS = knob("REMEDIATION_OWNERS", "WeldChecker:Swapnil;IndexedPrimvarChecker:Swapnil;ZeroAreaFaceChecker:Swapnil;NormalsValidChecker:Swapnil;ContractUvPresenceChecker:Swapnil;ContractHandednessChecker:Swapnil;ContractLabelCoverageChecker:Seema;ContractCanonicalClassChecker:Chenchen;ContractComponentCountChecker:Chenchen;ContractInstanceIdChecker:Seema;ContractZoneOrderChecker:Chenchen;ContractTextureColorSpaceChecker:Swapnil;ContractPhysicsChecker:Sarthak;ContractStageMetadataChecker:Swapnil", source_note="rule to owner, as rule:owner pairs. Conversion and geometry hygiene sit with the conversion owner, semantics and coverage with the semantics owner, taxonomy claims with the taxonomy owner, physics with the physics owner. A rule with no entry is assigned to the conversion owner and flagged in the table as unassigned, because an unowned remediation row is how a finding gets lost")
REMEDIATION_DEFAULT_OWNER = knob("REMEDIATION_DEFAULT_OWNER", "Swapnil", source_note="owner a rule with no explicit assignment falls to; the table marks the row so the gap is visible rather than silently absorbed")
REBUILD_TARGET_WEEK = knob("REBUILD_TARGET_WEEK", "week3", source_note="phase the remediation rows are scheduled into; every row carries it so the handoff is a schedule and not a list")
REBUILD_QUEUE_ROW_MAX = knob("REBUILD_QUEUE_ROW_MAX", 0, int, units="rows", source_note="zero writes every affected prim to the queue; a positive value truncates it, which is only ever appropriate for a smoke run and is recorded in the sidecar when used")
'''


def _knobs(nbk):
    nbk.sub('''VALIDATOR_RENDERER = knob("VALIDATOR_RENDERER"''',
            GEOM_KNOBS.rstrip("\n") + "\n" + VALIDATOR_KNOBS.rstrip("\n") + "\n" + REBUILD_KNOBS.rstrip("\n") + '''
VALIDATOR_RENDERER = knob("VALIDATOR_RENDERER"''')
    # Parsed forms live beside the knobs so a malformed table fails in section 4 rather than in section 8.
    nbk.sub('''ASSET_VALIDATOR = knob("ASSET_VALIDATOR", "1", as_bool''',
            '''VALIDATOR_RULE_BUDGET_TABLE = {_r.strip(): int(_v) for _r, _v in (_pair.split(":") for _pair in VALIDATOR_RULE_BUDGETS.split(";") if _pair.strip())}
VALIDATOR_BUDGET_SEVERITY_SET = [_s.strip() for _s in VALIDATOR_BUDGET_SEVERITIES.split(",") if _s.strip()]
VALIDATOR_AUTHORED_EXEMPT_SET = {_r.strip() for _r in VALIDATOR_AUTHORED_EXEMPT.split(";") if _r.strip()}
REMEDIATION_OWNER_TABLE = {_r.strip(): _o.strip() for _r, _o in (_pair.split(":") for _pair in REMEDIATION_OWNERS.split(";") if _pair.strip())}
assert VALIDATOR_RULE_BUDGET_TABLE, f"VALIDATOR_RULE_BUDGETS parsed to no rule from {VALIDATOR_RULE_BUDGETS!r}; every validator rule would then be ungated"
assert VALIDATOR_BUDGET_SEVERITY_SET, "VALIDATOR_BUDGET_SEVERITIES is empty, so no issue would count against any budget"
ASSET_VALIDATOR = knob("ASSET_VALIDATOR", "1", as_bool''')


# ---------------------------------------------------------------------------------------------- Warp kernels
WARP_CELL = '''# Geometry audit on the GPU. Three facts about every face and every point of the delivered stage and of the
# textured release candidate: the area of the face, whether the normals authored on it are usable and pointing the
# way the winding says, and whether the points it references are duplicates of each other within a weld tolerance.
# The validator counts issues; these are the quantities behind the counts, which is what a rebuild needs to act.
#
# The whole stage goes to the device in one set of flat arrays with per-mesh offsets, so there is one launch per
# question rather than one per mesh. That matters at this size: 1,604 gprims would otherwise pay kernel-launch
# latency 1,604 times over and the audit would be slower on the GPU than on the host, which is the failure mode
# this notebook's own dispatch measurements are meant to catch.
TEL.set_phase("8.1 geometry audit")
GEOMETRY_KERNELS_SCRIPT = \'\'\'# Warp kernels for the Phase 1 geometry audit. Written to src/ so the kernels are archived with the
# run and can be re-launched against a rebuilt stage without the notebook.
import warp as wp


@wp.kernel
def face_area_and_normal(points: wp.array(dtype=wp.vec3), indices: wp.array(dtype=wp.int32),
                         face_index_start: wp.array(dtype=wp.int32), face_vertex_count: wp.array(dtype=wp.int32),
                         face_point_base: wp.array(dtype=wp.int32), area_tol: float,
                         area_out: wp.array(dtype=wp.float32), normal_out: wp.array(dtype=wp.vec3),
                         degenerate_out: wp.array(dtype=wp.int32)):
    """Area vector of one face by fan triangulation about its first vertex. The magnitude is the area and the
    direction is the geometric normal the winding implies, so one pass answers both questions and the normal is
    area-weighted for free."""
    f = wp.tid()
    start = face_index_start[f]
    count = face_vertex_count[f]
    base = face_point_base[f]
    accum = wp.vec3(0.0, 0.0, 0.0)
    if count >= 3:
        v0 = points[base + indices[start]]
        for k in range(1, count - 1):
            v1 = points[base + indices[start + k]]
            v2 = points[base + indices[start + k + 1]]
            accum = accum + wp.cross(v1 - v0, v2 - v0)
    area = 0.5 * wp.length(accum)
    area_out[f] = area
    if area > area_tol:
        normal_out[f] = wp.normalize(accum)
        degenerate_out[f] = 0
    else:
        normal_out[f] = wp.vec3(0.0, 0.0, 0.0)
        degenerate_out[f] = 1


@wp.kernel
def normal_validity(normals: wp.array(dtype=wp.vec3), normals_world: wp.array(dtype=wp.vec3),
                    normal_lookup: wp.array(dtype=wp.int32),
                    face_of_corner: wp.array(dtype=wp.int32), face_normal: wp.array(dtype=wp.vec3),
                    mesh_of_face: wp.array(dtype=wp.int32), winding_sign: wp.array(dtype=wp.float32),
                    unit_tol: float,
                    bad_length: wp.array(dtype=wp.int32), non_finite: wp.array(dtype=wp.int32),
                    flipped: wp.array(dtype=wp.int32), flipped_adjusted: wp.array(dtype=wp.int32),
                    scored: wp.array(dtype=wp.int32)):
    """One face-vertex per thread. The lookup array is built on the host from the primvar's interpolation, so this
    kernel does not care whether the normals are faceVarying, vertex, uniform or constant: it is handed the index
    of the normal that applies to this corner either way.

    Two normal arrays rather than one, because the two questions live in different spaces. Unit length is a property
    of the authored data, so it is asked of the local-space value the asset actually carries. Orientation against the
    winding is a property of the surface, so it is asked of the world-space value, which the host produced with the
    inverse transpose of the prim's transform; comparing an authored local normal against a world-space face normal
    would score every part rotated more than a right angle as reversed.

    Orientation is counted twice. The raw count asks whether the authored normal and the world-space winding point the
    same way. The adjusted count first multiplies by the winding sign the host derived from the transform determinant
    and the mesh's orientation attribute, which is the convention a renderer applies, so it isolates a genuine
    normal-against-winding defect from the known consequence of a mirroring transform. On this asset the difference is
    the whole story: every mirrored prim opposes its winding on every corner and is consistent once the sign is
    applied."""
    c = wp.tid()
    index = normal_lookup[c]
    n = normals[index]
    face = face_of_corner[c]
    m = mesh_of_face[face]
    length = wp.length(n)
    if length != length or length > 1.0e18:
        wp.atomic_add(non_finite, m, 1)
        return
    if wp.abs(length - 1.0) > unit_tol:
        wp.atomic_add(bad_length, m, 1)
    g = face_normal[face]
    nw = normals_world[index]
    if wp.length(g) > 0.0 and wp.length(nw) > 0.0:
        # Scored corners are counted so the fractions below have the right denominator: a corner on a zero-area face
        # has no geometric normal to compare against, and dividing by every corner would report a mesh made of
        # slivers as mostly consistent.
        wp.atomic_add(scored, m, 1)
        alignment = wp.dot(nw, g)
        if alignment < 0.0:
            wp.atomic_add(flipped, m, 1)
        if alignment * winding_sign[m] < 0.0:
            wp.atomic_add(flipped_adjusted, m, 1)


@wp.kernel
def weld_candidates(grid: wp.uint64, points: wp.array(dtype=wp.vec3), mesh_of_point: wp.array(dtype=wp.int32),
                    radius: float, duplicate_of: wp.array(dtype=wp.int32), per_mesh: wp.array(dtype=wp.int32)):
    """A point is a weld candidate when another point of the same mesh sits inside the radius and carries a lower
    index. Counting only the higher index of a pair makes the per-mesh total the number of points a weld would
    remove rather than the number it would touch, which is the number the rebuild budgets against."""
    i = wp.tid()
    p = points[i]
    m = mesh_of_point[i]
    query = wp.hash_grid_query(grid, p, radius)
    j = int(0)
    lowest = int(-1)
    while wp.hash_grid_query_next(query, j):
        if j < i and mesh_of_point[j] == m:
            if wp.length(points[j] - p) <= radius:
                if lowest < 0 or j < lowest:
                    lowest = j
    duplicate_of[i] = lowest
    if lowest >= 0:
        wp.atomic_add(per_mesh, m, 1)
\'\'\'
warp_kernels_path = DIR_SRC / "warp_geometry.py"
atomic_write_text(warp_kernels_path, GEOMETRY_KERNELS_SCRIPT, producer="8.1 geometry audit", note="Warp kernels for the per-face, per-normal and per-point geometry audit")

_prev_dwb = sys.dont_write_bytecode
sys.dont_write_bytecode = True
_warp_spec = importlib.util.spec_from_file_location("warp_geometry", warp_kernels_path)
warp_geometry_mod = importlib.util.module_from_spec(_warp_spec)
_warp_spec.loader.exec_module(warp_geometry_mod)
sys.dont_write_bytecode = _prev_dwb

wp.init()
warp_device = wp.get_device(WARP_DEVICE)
assert warp_device.is_cuda, f"Warp resolved {WARP_DEVICE} to {warp_device}, which is not a CUDA device; the audit would silently run on the host and its timing would mean nothing"
t_warp_module = time.time()
wp.load_module(warp_geometry_mod, device=warp_device)
warp_module_load_s = time.time() - t_warp_module
note(f"Warp {wp.config.version} on {warp_device} ({warp_device.name}); kernel module compiled or loaded from cache in {warp_module_load_s:.2f}s")

def gather_stage_geometry(stage, label):
    """Flatten every mesh on one stage into the arrays the kernels take: points in world space, face indices, and
    the offsets that say which mesh each face and each point belongs to. World space rather than local, because a
    face area in local space is not an area on the observatory and a mirroring transform would hide in it."""
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes, points, indices, counts = [], [], [], []
    point_base, index_base, face_base = 0, 0, 0
    normals_flat, normals_world_flat, normal_lookup = [], [], []
    normal_base = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        fvc = mesh.GetFaceVertexCountsAttr().Get()
        fvi = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not fvc or not fvi:
            continue
        local_to_world = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        pts_local = np.asarray(pts, dtype=np.float64)
        pts_world = np.concatenate([pts_local, np.ones((pts_local.shape[0], 1))], axis=1) @ local_to_world
        linear = local_to_world[:3, :3]
        determinant = float(np.linalg.det(linear))
        # USD matrices are row-vector, so a point goes p @ M and a normal goes n @ inv(M).T: the transpose is what
        # makes a normal stay perpendicular to the surface under a non-uniform scale, and for a pure rotation it
        # reduces to n @ M, which is the check that the sign of the dot product below is meaningful at all.
        # Degenerate transforms cannot be inverted, and a mesh under one has no world-space normal to compare, so its
        # orientation goes unscored rather than being scored against a fabricated matrix.
        normal_matrix = np.linalg.inv(linear).T if abs(determinant) > 1e-30 else None
        fvc_np, fvi_np = np.asarray(fvc, dtype=np.int32), np.asarray(fvi, dtype=np.int32)
        assert int(fvi_np.max()) < pts_local.shape[0], f"{prim.GetPath()} indexes vertex {int(fvi_np.max())} of {pts_local.shape[0]} point(s); the mesh is malformed and the audit would read another mesh's points"
        # The normal that applies to each corner, resolved here so the kernel is interpolation-agnostic. A stage may
        # author normals as the schema attribute or as a primvar, and either may be indexed, so both are asked.
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
        authored, interpolation = None, ""
        if primvar.IsDefined() and primvar.HasValue():
            flattened = primvar.ComputeFlattened()
            if flattened:
                authored, interpolation = np.asarray(flattened, dtype=np.float32), str(primvar.GetInterpolation())
        if authored is None:
            attr_normals = mesh.GetNormalsAttr().Get()
            if attr_normals:
                authored, interpolation = np.asarray(attr_normals, dtype=np.float32), str(mesh.GetNormalsInterpolation())
        corner_lookup = None
        if authored is not None and authored.size:
            corners = int(fvc_np.sum())
            if authored.shape[0] == corners:
                corner_lookup = np.arange(corners, dtype=np.int32)
            elif authored.shape[0] == pts_local.shape[0]:
                corner_lookup = fvi_np.astype(np.int32)
            elif authored.shape[0] == fvc_np.shape[0]:
                corner_lookup = np.repeat(np.arange(fvc_np.shape[0], dtype=np.int32), fvc_np)
            elif authored.shape[0] == 1:
                corner_lookup = np.zeros(corners, dtype=np.int32)
        if authored is not None:
            authored = authored.reshape(-1, 3)
        if corner_lookup is not None and normal_matrix is None:
            corner_lookup = None
        authored_world = None
        if corner_lookup is not None:
            authored_world = (authored.astype(np.float64) @ normal_matrix).astype(np.float32)
        # The sign a renderer applies to the winding: a mirroring transform reverses it, and so does a mesh that
        # declares leftHanded orientation. Both are legal and neither is a defect on its own.
        orientation = str(mesh.GetOrientationAttr().Get() or UsdGeom.Tokens.rightHanded)
        winding_sign = (-1.0 if determinant < 0.0 else 1.0) * (-1.0 if orientation == UsdGeom.Tokens.leftHanded else 1.0)
        entry = {"path": str(prim.GetPath()), "name": prim.GetName(), "points": int(pts_local.shape[0]),
                 "faces": int(fvc_np.shape[0]), "corners": int(fvc_np.sum()),
                 "triangles": int((fvc_np - 2).clip(min=0).sum()), "determinant": determinant,
                 "mirrored": determinant < 0.0, "orientation": orientation, "winding_sign": winding_sign, "normal_interpolation": interpolation if authored is not None else "none",
                 "authored_normals": int(authored.shape[0]) if authored is not None else 0,
                 "normal_lookup_resolved": corner_lookup is not None,
                 "point_base": point_base, "index_base": index_base, "face_base": face_base,
                 "normal_base": normal_base if corner_lookup is not None else -1,
                 "has_uv": any(UsdGeom.PrimvarsAPI(prim).HasPrimvar(n) for n in UV_PRIMVAR_NAMES),
                 "bound_material": (lambda b: b.GetPrim().GetName() if b else "")(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]),
                 "purpose": str(UsdGeom.Imageable(prim).ComputePurpose())}
        points.append(pts_world[:, :3].astype(np.float32))
        indices.append(fvi_np)
        counts.append(fvc_np)
        if corner_lookup is not None:
            normals_flat.append(authored)
            normals_world_flat.append(authored_world)
            normal_lookup.append(corner_lookup + normal_base)
            normal_base += authored.shape[0]
        else:
            normal_lookup.append(np.full(int(fvc_np.sum()), -1, dtype=np.int32))
        meshes.append(entry)
        point_base += int(pts_local.shape[0])
        index_base += int(fvi_np.size)
        face_base += int(fvc_np.shape[0])
    assert meshes, f"no active mesh with points and faces on {label}; the geometry audit has nothing to measure"
    flat = {
        "meshes": meshes,
        "points": np.concatenate(points),
        "indices": np.concatenate(indices),
        "counts": np.concatenate(counts),
        "normals": np.concatenate(normals_flat) if normals_flat else np.zeros((1, 3), dtype=np.float32),
        "normals_world": np.concatenate(normals_world_flat) if normals_world_flat else np.zeros((1, 3), dtype=np.float32),
        "normal_lookup": np.concatenate(normal_lookup),
    }
    flat["face_point_base"] = np.repeat(np.array([m["point_base"] for m in meshes], dtype=np.int32),
                                       np.array([m["faces"] for m in meshes], dtype=np.int32))
    flat["mesh_of_face"] = np.repeat(np.arange(len(meshes), dtype=np.int32),
                                    np.array([m["faces"] for m in meshes], dtype=np.int32))
    flat["mesh_of_point"] = np.repeat(np.arange(len(meshes), dtype=np.int32),
                                     np.array([m["points"] for m in meshes], dtype=np.int32))
    # Faces and their vertex indices are concatenated in the same order, so one face's indices begin at the running
    # total of every earlier face's vertex count, across meshes as well as within them.
    flat["face_index_start"] = np.concatenate([[0], np.cumsum(flat["counts"], dtype=np.int64)[:-1]]).astype(np.int32)
    flat["face_of_corner"] = np.repeat(np.arange(flat["counts"].shape[0], dtype=np.int32), flat["counts"])
    return flat

def audit_stage_geometry(stage, label, area_tol_units, weld_tol_units):
    """Launch the three kernels over one flattened stage and return per-mesh rows plus the kernel timing."""
    flat = gather_stage_geometry(stage, label)
    faces, corners, npoints = int(flat["counts"].shape[0]), int(flat["face_of_corner"].shape[0]), int(flat["points"].shape[0])
    d_points = wp.array(flat["points"], dtype=wp.vec3, device=warp_device)
    d_indices = wp.array(flat["indices"], dtype=wp.int32, device=warp_device)
    d_counts = wp.array(flat["counts"], dtype=wp.int32, device=warp_device)
    d_face_start = wp.array(flat["face_index_start"], dtype=wp.int32, device=warp_device)
    d_face_point_base = wp.array(flat["face_point_base"], dtype=wp.int32, device=warp_device)
    d_area = wp.zeros(faces, dtype=wp.float32, device=warp_device)
    d_normal = wp.zeros(faces, dtype=wp.vec3, device=warp_device)
    d_degenerate = wp.zeros(faces, dtype=wp.int32, device=warp_device)
    wp.synchronize_device(warp_device)
    t0 = time.perf_counter()
    wp.launch(warp_geometry_mod.face_area_and_normal, dim=faces, device=warp_device,
              inputs=[d_points, d_indices, d_face_start, d_counts, d_face_point_base, float(area_tol_units)],
              outputs=[d_area, d_normal, d_degenerate])
    wp.synchronize_device(warp_device)
    area_kernel_s = time.perf_counter() - t0

    # Only the corners whose normal was resolved take part; a mesh with no authored normals contributes none.
    resolved = flat["normal_lookup"] >= 0
    d_bad_len = wp.zeros(len(flat["meshes"]), dtype=wp.int32, device=warp_device)
    d_non_finite = wp.zeros(len(flat["meshes"]), dtype=wp.int32, device=warp_device)
    d_flipped = wp.zeros(len(flat["meshes"]), dtype=wp.int32, device=warp_device)
    d_flipped_adjusted = wp.zeros(len(flat["meshes"]), dtype=wp.int32, device=warp_device)
    d_scored = wp.zeros(len(flat["meshes"]), dtype=wp.int32, device=warp_device)
    normal_kernel_s, normal_corners = 0.0, int(resolved.sum())
    if normal_corners:
        d_normals = wp.array(flat["normals"], dtype=wp.vec3, device=warp_device)
        d_normals_world = wp.array(flat["normals_world"], dtype=wp.vec3, device=warp_device)
        d_lookup = wp.array(flat["normal_lookup"][resolved].astype(np.int32), dtype=wp.int32, device=warp_device)
        d_corner_face = wp.array(flat["face_of_corner"][resolved].astype(np.int32), dtype=wp.int32, device=warp_device)
        d_mesh_of_face = wp.array(flat["mesh_of_face"], dtype=wp.int32, device=warp_device)
        d_winding = wp.array(np.array([m["winding_sign"] for m in flat["meshes"]], dtype=np.float32), dtype=wp.float32, device=warp_device)
        wp.synchronize_device(warp_device)
        t0 = time.perf_counter()
        wp.launch(warp_geometry_mod.normal_validity, dim=normal_corners, device=warp_device,
                  inputs=[d_normals, d_normals_world, d_lookup, d_corner_face, d_normal, d_mesh_of_face, d_winding,
                          float(WARP_NORMAL_UNIT_TOL)],
                  outputs=[d_bad_len, d_non_finite, d_flipped, d_flipped_adjusted, d_scored])
        wp.synchronize_device(warp_device)
        normal_kernel_s = time.perf_counter() - t0

    # The hash grid is sized so a cell is a few weld tolerances across: too fine and the grid is mostly empty, too
    # coarse and every query walks the whole neighbourhood.
    extent = float(np.ptp(flat["points"], axis=0).max()) or 1.0
    cells = int(min(max(round(extent / max(weld_tol_units * WARP_GRID_CELLS_PER_TOL, 1e-9)), 32), WARP_GRID_MAX_CELLS))
    grid = wp.HashGrid(cells, cells, cells, device=warp_device)
    d_mesh_of_point = wp.array(flat["mesh_of_point"], dtype=wp.int32, device=warp_device)
    d_duplicate = wp.zeros(npoints, dtype=wp.int32, device=warp_device)
    d_weld_per_mesh = wp.zeros(len(flat["meshes"]), dtype=wp.int32, device=warp_device)
    wp.synchronize_device(warp_device)
    t0 = time.perf_counter()
    grid.build(points=d_points, radius=float(weld_tol_units))
    wp.synchronize_device(warp_device)
    grid_build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    wp.launch(warp_geometry_mod.weld_candidates, dim=npoints, device=warp_device,
              inputs=[grid.id, d_points, d_mesh_of_point, float(weld_tol_units)],
              outputs=[d_duplicate, d_weld_per_mesh])
    wp.synchronize_device(warp_device)
    weld_kernel_s = time.perf_counter() - t0

    areas, degenerate = d_area.numpy(), d_degenerate.numpy()
    bad_len, non_finite, flipped, weld = d_bad_len.numpy(), d_non_finite.numpy(), d_flipped.numpy(), d_weld_per_mesh.numpy()
    flipped_adjusted, scored_corners = d_flipped_adjusted.numpy(), d_scored.numpy()
    rows = []
    for m_index, entry in enumerate(flat["meshes"]):
        face_slice = slice(entry["face_base"], entry["face_base"] + entry["faces"])
        mesh_areas = areas[face_slice]
        corner_count = max(int(scored_corners[m_index]), 1)
        rows.append({**{k: v for k, v in entry.items() if not k.endswith("_base")},
                     "stage": label,
                     "area_total": float(mesh_areas.sum()), "area_min": float(mesh_areas.min()),
                     "area_median": float(np.median(mesh_areas)), "area_max": float(mesh_areas.max()),
                     "degenerate_faces": int(degenerate[face_slice].sum()),
                     "normals_non_unit": int(bad_len[m_index]), "normals_non_finite": int(non_finite[m_index]),
                     "normals_opposing_winding": int(flipped[m_index]),
                     "normals_opposing_after_handedness": int(flipped_adjusted[m_index]),
                     "corners_scored_for_orientation": int(scored_corners[m_index]),
                     "normal_flip_frac_raw": round(float(flipped[m_index]) / corner_count, 5),
                     "normal_flip_frac": round(float(flipped_adjusted[m_index]) / corner_count, 5),
                     "weld_candidate_points": int(weld[m_index]),
                     "weld_candidate_frac": round(float(weld[m_index]) / max(entry["points"], 1), 5)})
    timing = {"stage": label, "meshes": len(flat["meshes"]), "faces": faces, "corners": corners, "points": npoints,
              "triangles": int(sum(m["triangles"] for m in flat["meshes"])),
              "area_kernel_s": round(area_kernel_s, 5), "normal_kernel_s": round(normal_kernel_s, 5),
              "grid_build_s": round(grid_build_s, 5), "weld_kernel_s": round(weld_kernel_s, 5),
              "grid_cells_per_axis": cells, "normal_corners_checked": normal_corners,
              "faces_per_s": int(faces / area_kernel_s) if area_kernel_s > 0 else 0,
              "points_per_s": int(npoints / weld_kernel_s) if weld_kernel_s > 0 else 0}
    return rows, timing, flat, areas
'''

# The kernels, the device and the two functions above are shared setup rather than step work: section 8.1 casts rays at
# the same world-space triangulation to measure collider fidelity, so the gather has to exist even on a resume that
# restores the audit from its checkpoint. Compiling the module costs seconds against a warm cache and nothing on the
# device is held across cells, so the setup is cheap to repeat and the checkpoint starts here, at the measurement.
WARP_AUDIT_CELL = '''%%step_checkpoint warp_geometry only
# Stage units, not metres: the tolerances are quoted physically and the kernels work in the stage's own units.
warp_meters_per_unit = float(audit_stage.GetMetadata("metersPerUnit") or 1.0)
warp_area_tol_units = float(WARP_ZERO_AREA_M2) / (warp_meters_per_unit ** 2)
warp_weld_tol_units = float(WARP_WELD_TOL_M) / warp_meters_per_unit

geometry_audit_stages = [("delivered_model_a", audit_stage), ("textured_release_stage", textured_stage)]
warp_rows, warp_timings, warp_flat_by_stage, warp_areas_by_stage = [], [], {}, {}
if WARP_GEOMETRY_AUDIT:
    mlflow_task_start("G1-05-geometry", params={"device": str(warp_device), "weld_tol_m": WARP_WELD_TOL_M})
    for label, stage in geometry_audit_stages:
        t_stage = time.time()
        rows, timing, flat, areas = audit_stage_geometry(stage, label, warp_area_tol_units, warp_weld_tol_units)
        timing["host_prepare_and_read_s"] = round(time.time() - t_stage - timing["area_kernel_s"] - timing["normal_kernel_s"] - timing["grid_build_s"] - timing["weld_kernel_s"], 3)
        warp_rows += rows
        warp_timings.append(timing)
        warp_flat_by_stage[label], warp_areas_by_stage[label] = flat, areas
        print(f"geometry audit {label}: {timing['meshes']} mesh(es), {timing['faces']} face(s), {timing['points']} point(s); area kernel {timing['area_kernel_s'] * 1000:.1f}ms, normal kernel {timing['normal_kernel_s'] * 1000:.1f}ms, grid build {timing['grid_build_s'] * 1000:.1f}ms, weld kernel {timing['weld_kernel_s'] * 1000:.1f}ms, USD read and host prepare {timing['host_prepare_and_read_s']:.1f}s")

    # The kernel is checked against an independent host implementation in double precision on the largest meshes,
    # because a fan triangulation indexed wrongly still produces plausible numbers and only a second implementation
    # would notice.
    warp_reference_rows = []
    warp_row_by_key = {(r["stage"], r["path"]): r for r in warp_rows}
    warp_stage_by_label = dict(geometry_audit_stages)
    area_tol_for_reference = warp_area_tol_units

    def normal_matrix_check(stage, path):
        """Prove the matrix that carries an authored normal into world space, using only the points. A cross product
        transforms as cross(a @ M, b @ M) = det(M) * (cross(a, b) @ inv(M).T), so the geometric face normal computed
        from world points must equal the local one carried through that same matrix, up to the sign of the
        determinant. Nothing here reads an authored normal, so it tests the matrix rather than agreeing with it, and
        it is the check that catches a missing transpose: without it, the orientation count on this asset read 16
        percent with the normals left in local space and 63 percent with the transpose dropped, both plausible enough
        to publish."""
        prim = stage.GetPrimAtPath(path)
        mesh_local = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh_local.GetPointsAttr().Get(), dtype=np.float64)
        fvc = np.asarray(mesh_local.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        fvi = np.asarray(mesh_local.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        matrix = np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim), dtype=np.float64)
        linear_local = matrix[:3, :3]
        det_local = float(np.linalg.det(linear_local))
        if abs(det_local) <= 1e-30:
            return 0.0, 0
        carried = np.linalg.inv(linear_local).T
        pts_world_local = (np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1) @ matrix)[:, :3]
        worst, checked, cursor = 0.0, 0, 0
        for count in fvc:
            fan = fvi[cursor:cursor + count]
            cursor += count
            if count < 3:
                continue
            def accumulate(source):
                total = np.zeros(3)
                for k in range(1, count - 1):
                    total = total + np.cross(source[fan[k]] - source[fan[0]], source[fan[k + 1]] - source[fan[0]])
                return total
            local_normal, world_normal = accumulate(pts), accumulate(pts_world_local)
            if np.linalg.norm(local_normal) <= 0.0 or np.linalg.norm(world_normal) <= 0.0:
                continue
            expected = (local_normal @ carried) * np.sign(det_local)
            if np.linalg.norm(expected) <= 0.0:
                continue
            cosine = float(np.dot(expected / np.linalg.norm(expected), world_normal / np.linalg.norm(world_normal)))
            worst = max(worst, 1.0 - cosine)
            checked += 1
        return worst, checked
    for label, flat in warp_flat_by_stage.items():
        areas = warp_areas_by_stage[label]
        for entry in sorted(flat["meshes"], key=lambda m: -m["faces"])[:int(WARP_REFERENCE_MESHES)]:
            pts = flat["points"][entry["point_base"]:entry["point_base"] + entry["points"]].astype(np.float64)
            counts = flat["counts"][entry["face_base"]:entry["face_base"] + entry["faces"]]
            idx = flat["indices"][entry["index_base"]:entry["index_base"] + int(counts.sum())]
            # The corner ordering is the index ordering, so a mesh's corners begin where its indices begin.
            lookup = flat["normal_lookup"][entry["index_base"]:entry["index_base"] + int(counts.sum())]
            host_areas, cursor, host_flips, host_flips_adjusted = np.zeros(counts.shape[0]), 0, 0, 0
            winding = float(entry["winding_sign"])
            for f_index, n in enumerate(counts):
                fan = idx[cursor:cursor + n]
                corner_lookup_slice = lookup[cursor:cursor + n]
                cursor += n
                v0 = pts[fan[0]]
                accum = np.zeros(3)
                for k in range(1, n - 1):
                    accum = accum + np.cross(pts[fan[k]] - v0, pts[fan[k + 1]] - v0)
                host_areas[f_index] = 0.5 * float(np.linalg.norm(accum))
                if host_areas[f_index] > area_tol_for_reference:
                    for normal_index in corner_lookup_slice:
                        if normal_index < 0:
                            continue
                        world = flat["normals_world"][normal_index].astype(np.float64)
                        if float(np.linalg.norm(world)) <= 0.0:
                            continue
                        alignment = float(np.dot(world, accum))
                        host_flips += alignment < 0.0
                        host_flips_adjusted += alignment * winding < 0.0
            device_areas = areas[entry["face_base"]:entry["face_base"] + entry["faces"]].astype(np.float64)
            scale = max(float(host_areas.max()), 1e-30)
            device_row = warp_row_by_key[(label, entry["path"])]
            matrix_worst, matrix_checked = normal_matrix_check(warp_stage_by_label[label], entry["path"])
            warp_reference_rows.append({"stage": label, "path": entry["path"], "faces": int(counts.shape[0]),
                                        "host_area_total": float(host_areas.sum()), "device_area_total": float(device_areas.sum()),
                                        "max_abs_rel_diff": float(np.abs(device_areas - host_areas).max() / scale),
                                        "host_degenerate": int((host_areas <= area_tol_for_reference).sum()),
                                        "device_degenerate": int(device_row["degenerate_faces"]),
                                        "boundary_faces": int(((host_areas > area_tol_for_reference * (1.0 - 1e-3)) & (host_areas < area_tol_for_reference * (1.0 + 1e-3))).sum()),
                                        "host_opposing": int(host_flips),
                                        "device_opposing": int(device_row["normals_opposing_winding"]),
                                        "host_opposing_adjusted": int(host_flips_adjusted),
                                        "device_opposing_adjusted": int(device_row["normals_opposing_after_handedness"]),
                                        "normal_matrix_worst_one_minus_cos": matrix_worst,
                                        "normal_matrix_faces_checked": matrix_checked})
    warp_reference_df = cudf.DataFrame(warp_reference_rows)
    warp_area_agreement = max((r["max_abs_rel_diff"] for r in warp_reference_rows), default=0.0)
    assert warp_area_agreement <= float(WARP_AREA_AGREE_TOL), f"the Warp per-face areas disagree with the host double-precision recomputation by {warp_area_agreement:.2e} relative on the sampled meshes, against the {WARP_AREA_AGREE_TOL:.0e} tolerance; a difference this large is an indexing or offset error rather than float32 rounding, and every count below would inherit it"
    # The counted quantities are compared exactly rather than to a tolerance: a count is either the same integer on
    # both implementations or one of them is indexing something other than what it claims. The orientation count is
    # the reason this check exists in the form it does, because comparing an authored local-space normal against a
    # world-space face normal produced a plausible-looking sixteen percent before a second implementation disagreed.
    # A face whose area sits on the tolerance itself may fall either side of it between float32 and float64, so those
    # meshes are excluded from the count comparison rather than allowed to fail it spuriously.
    _degenerate_mismatch = [r for r in warp_reference_rows if not r["boundary_faces"] and r["host_degenerate"] != r["device_degenerate"]]
    _opposing_mismatch = [r for r in warp_reference_rows
                          if r["host_opposing"] != r["device_opposing"] or r["host_opposing_adjusted"] != r["device_opposing_adjusted"]]
    assert not _degenerate_mismatch, f"the zero-area face count disagrees with the host recomputation on {len(_degenerate_mismatch)} sampled mesh(es), first {_degenerate_mismatch[0]['path']} at device {_degenerate_mismatch[0]['device_degenerate']} against host {_degenerate_mismatch[0]['host_degenerate']}"
    assert not _opposing_mismatch, f"the opposing-normal count disagrees with the host recomputation on {len(_opposing_mismatch)} sampled mesh(es), first {_opposing_mismatch[0]['path']} at device {_opposing_mismatch[0]['device_opposing']} against host {_opposing_mismatch[0]['host_opposing']}; the two implementations are not answering the same question about normal orientation"
    warp_normal_matrix_worst = max((r["normal_matrix_worst_one_minus_cos"] for r in warp_reference_rows), default=0.0)
    _matrix_faces_checked = sum(r["normal_matrix_faces_checked"] for r in warp_reference_rows)
    assert _matrix_faces_checked, "the normal-matrix check ran over no face, so the transform that carries authored normals into world space is unverified and the orientation count below rests on it"
    assert warp_normal_matrix_worst <= float(WARP_NORMAL_MATRIX_TOL), f"the matrix used to carry authored normals into world space disagrees with the transform of the points themselves by {warp_normal_matrix_worst:.2e} in one minus cosine over {_matrix_faces_checked} sampled face(s), against the {WARP_NORMAL_MATRIX_TOL:.0e} tolerance; the orientation count is then measuring the transform rather than the asset"

    warp_geometry_df = cudf.DataFrame(warp_rows)
    warp_timing_df = cudf.DataFrame(warp_timings)
    geometry_by_stage = {}
    for label, _ in geometry_audit_stages:
        stage_rows = [r for r in warp_rows if r["stage"] == label]
        geometry_by_stage[label] = {
            "meshes": len(stage_rows), "faces": sum(r["faces"] for r in stage_rows),
            "triangles": sum(r["triangles"] for r in stage_rows), "points": sum(r["points"] for r in stage_rows),
            "degenerate_faces": sum(r["degenerate_faces"] for r in stage_rows),
            "meshes_with_degenerate_faces": sum(1 for r in stage_rows if r["degenerate_faces"]),
            "normals_non_unit": sum(r["normals_non_unit"] for r in stage_rows),
            "normals_non_finite": sum(r["normals_non_finite"] for r in stage_rows),
            # Per-mesh counts as well as per-normal, because the validator reports one issue per offending mesh and
            # these are the quantities the two can be compared on.
            "meshes_with_invalid_normals": sum(1 for r in stage_rows if r["normals_non_unit"] or r["normals_non_finite"]),
            "meshes_without_authored_normals": sum(1 for r in stage_rows if r["authored_normals"] == 0),
            "meshes_with_unresolved_normal_layout": sum(1 for r in stage_rows if r["authored_normals"] and not r["normal_lookup_resolved"]),
            "normals_opposing_winding": sum(r["normals_opposing_winding"] for r in stage_rows),
            "normals_opposing_after_handedness": sum(r["normals_opposing_after_handedness"] for r in stage_rows),
            "meshes_over_flip_fraction": sum(1 for r in stage_rows if r["normal_flip_frac"] > float(GEOM_NORMAL_FLIP_FRAC_MAX)),
            "meshes_over_flip_fraction_raw": sum(1 for r in stage_rows if r["normal_flip_frac_raw"] > float(GEOM_NORMAL_FLIP_FRAC_MAX)),
            "mirrored_meshes_fully_opposing": sum(1 for r in stage_rows if r["mirrored"] and r["corners_scored_for_orientation"] and r["normals_opposing_winding"] == r["corners_scored_for_orientation"]),
            "left_handed_meshes": sum(1 for r in stage_rows if r["orientation"] == "leftHanded"),
            "weld_candidate_points": sum(r["weld_candidate_points"] for r in stage_rows),
            "meshes_with_weld_candidates": sum(1 for r in stage_rows if r["weld_candidate_points"]),
            "mirrored_meshes": sum(1 for r in stage_rows if r["mirrored"]),
            "meshes_without_uv": sum(1 for r in stage_rows if not r["has_uv"]),
            "bound_meshes_without_uv": sum(1 for r in stage_rows if r["bound_material"] and not r["has_uv"]),
            "total_area_stage_units": sum(r["area_total"] for r in stage_rows),
        }
    # Two bars, because there are two questions and only one of them is this notebook's to answer. The ratchet holds
    # the inherited defect count where it was measured, so it cannot grow while the rebuild works it down. The
    # no-growth check is the one that tests this notebook: it authors materials, semantics and physics over the
    # delivered geometry and must not add a single degenerate face or invalid normal while doing so.
    release_geometry = geometry_by_stage["textured_release_stage"]
    delivered_geometry = geometry_by_stage["delivered_model_a"]
    assert release_geometry["degenerate_faces"] <= int(GEOM_DEGENERATE_FACE_MAX), f"the textured release candidate carries {release_geometry['degenerate_faces']} zero-area face(s) across {release_geometry['meshes_with_degenerate_faces']} mesh(es) against the {GEOM_DEGENERATE_FACE_MAX} ratchet; a face with no surface renders nothing and breaks the area weighting of every normal that touches it, and a count above the ratchet means the inherited total grew rather than shrank"
    assert release_geometry["normals_non_unit"] + release_geometry["normals_non_finite"] <= int(GEOM_NORMAL_INVALID_MAX), f"the textured release candidate carries {release_geometry['normals_non_unit']} non-unit and {release_geometry['normals_non_finite']} non-finite authored normal(s) against the {GEOM_NORMAL_INVALID_MAX} ratchet; a normal that is not a unit vector is not a direction and every shading term assumes it is"
    _added = {key: release_geometry[key] - delivered_geometry[key]
              for key in ("degenerate_faces", "normals_non_unit", "normals_non_finite", "weld_candidate_points", "faces", "points")
              if release_geometry[key] > delivered_geometry[key]}
    # The mirroring accounts for nearly all of the raw orientation count, and saying so is a measurement rather than a
    # claim: a prim under a negative determinant opposes its winding on every scored corner, which is what the
    # determinant does and not a defect in the normals. A handful are mixed, opposing on some corners and not others,
    # and those are a genuine per-prim inconsistency that no transform explains; they are counted and queued.
    _mirror_mixed = delivered_geometry["mirrored_meshes"] - delivered_geometry["mirrored_meshes_fully_opposing"]
    assert _mirror_mixed <= int(GEOM_MIRROR_MIXED_MAX), f"{_mirror_mixed} of the {delivered_geometry['mirrored_meshes']} mirrored mesh(es) oppose their winding on some corners and not others, against the {GEOM_MIRROR_MIXED_MAX} expected; a mirroring transform is uniform across a prim, so a mixed prim carries normals that disagree with each other and the count growing means the conversion changed"
    assert not _added, "the release candidate carries more geometry defects than the delivered stage it composes: " + ", ".join(f"{k} up by {v}" for k, v in sorted(_added.items())) + ". This notebook authors materials, semantics and physics over the delivered meshes and must not change the mesh data; an increase means the authoring path is rewriting points, indices or normals rather than layering over them"
    assert not release_geometry["meshes_with_unresolved_normal_layout"], f"{release_geometry['meshes_with_unresolved_normal_layout']} mesh(es) on the release candidate author normals whose count matches neither their corners, their points, their faces nor one; the audit cannot say which normal applies where, so it would be reporting a check it did not perform"
    geometry_audit_state = "geometry_audit_pass"
    geometry_audit = {
        "generated_utc": utc_now(), "warp_version": str(wp.config.version), "device": str(warp_device),
        "device_name": warp_device.name, "module_load_s": round(warp_module_load_s, 3),
        "tolerances": {"zero_area_m2": float(WARP_ZERO_AREA_M2), "zero_area_stage_units": warp_area_tol_units,
                       "weld_m": float(WARP_WELD_TOL_M), "weld_stage_units": warp_weld_tol_units,
                       "normal_unit": float(WARP_NORMAL_UNIT_TOL), "meters_per_unit": warp_meters_per_unit},
        "kernel_timing": warp_timings, "per_stage": geometry_by_stage,
        "host_reference_check": {"meshes": len(warp_reference_rows), "max_abs_rel_diff": warp_area_agreement,
                                 "tolerance": float(WARP_AREA_AGREE_TOL),
                                 "counted_quantities_compared": ["degenerate_faces", "normals_opposing_winding", "normals_opposing_after_handedness"],
                                 "normal_matrix_worst_one_minus_cos": warp_normal_matrix_worst,
                                 "normal_matrix_tolerance": float(WARP_NORMAL_MATRIX_TOL),
                                 "normal_matrix_faces_checked": _matrix_faces_checked,
                                 "note": "per-face areas recomputed on the host in double precision over the largest meshes by face count, the zero-area and opposing-normal counts compared as exact integers, and the normal transform proved against the point transform through the cross-product identity; the comparisons are what make the device numbers evidence rather than output"},
        "bars": {"degenerate_faces_max": int(GEOM_DEGENERATE_FACE_MAX), "normals_invalid_max": int(GEOM_NORMAL_INVALID_MAX),
                 "normal_flip_frac_max": float(GEOM_NORMAL_FLIP_FRAC_MAX), "applies_to": "textured_release_stage"},
        "state": geometry_audit_state,
    }
    atomic_write_text(DIR_REPORTS / "geometry_audit.json", json.dumps(geometry_audit, indent=2, default=str), producer="8.1 geometry audit", sources=[MODEL_A_USDC, textured_stage_path])
    geometry_csv = DIR_REPORTS / "geometry_audit.csv"
    warp_geometry_df.to_csv(str(geometry_csv) + ".tmp", index=False)
    os.replace(str(geometry_csv) + ".tmp", geometry_csv)
    record_artifact(geometry_csv, producer="8.1 geometry audit", sources=[MODEL_A_USDC, textured_stage_path], note="per-mesh GPU geometry audit: face areas, normal validity, weld candidates, mirroring, UV presence")
    mlflow_task_end("G1-05-geometry", metrics={"delivered_weld_candidates": geometry_by_stage["delivered_model_a"]["weld_candidate_points"],
                                              "delivered_degenerate_faces": geometry_by_stage["delivered_model_a"]["degenerate_faces"],
                                              "release_degenerate_faces": release_geometry["degenerate_faces"],
                                              "area_kernel_ms": warp_timings[0]["area_kernel_s"] * 1000.0},
                    artifacts=[geometry_csv, DIR_REPORTS / "geometry_audit.json"])
    # The flattened arrays are tens of megabytes of points and indices and nothing downstream reads them, so they
    # go before the checkpoint pickles this step's state; the per-mesh rows are the result worth carrying.
    del warp_flat_by_stage, warp_areas_by_stage
    step_done("warp_geometry", meshes=len(warp_rows), weld_candidates=geometry_by_stage["delivered_model_a"]["weld_candidate_points"], state=geometry_audit_state)
    display(warp_timing_df)
    display(warp_geometry_df.to_pandas().nlargest(GEOMETRY_TABLE_ROWS, "weld_candidate_points")[["stage", "name", "faces", "points", "degenerate_faces", "normals_non_unit", "normals_opposing_after_handedness", "normal_flip_frac", "weld_candidate_points", "weld_candidate_frac", "mirrored", "has_uv"]])
    _delivered = geometry_by_stage["delivered_model_a"]
    display(Markdown(f"**Observation.** The audit is a measurement of the delivered conversion, not a restatement of it. Across {_delivered['meshes']} active mesh(es) carrying {_delivered['faces']:,} faces and {_delivered['points']:,} points, {_delivered['weld_candidate_points']:,} point(s) on {_delivered['meshes_with_weld_candidates']} mesh(es) sit within {WARP_WELD_TOL_M * 1e6:.0f} micrometres of another point of the same mesh, which is the quantity WeldChecker reports as {_delivered['meshes_with_weld_candidates']} unquantified issues; {_delivered['degenerate_faces']:,} face(s) carry no area across {_delivered['meshes_with_degenerate_faces']} mesh(es); and {_delivered['normals_non_unit']:,} authored normal(s) on {_delivered['meshes_with_invalid_normals']} mesh(es) are not unit vectors. Orientation is reported twice because the two numbers mean different things: {_delivered['normals_opposing_winding']:,} face-vertex normal(s) oppose their world-space winding, but {_delivered['mirrored_meshes_fully_opposing']} of the {_delivered['mirrored_meshes']} mesh(es) under a mirroring transform account for that by opposing on every corner, which is what a negative determinant does rather than a defect; applying the winding sign a renderer applies leaves {_delivered['normals_opposing_after_handedness']:,} genuine opposition(s) on {_delivered['meshes_over_flip_fraction']} mesh(es) above the {GEOM_NORMAL_FLIP_FRAC_MAX:.0%} band, and those are what the rebuild queue carries. {_delivered['bound_meshes_without_uv']} bound mesh(es) carry no texture coordinates. The textured release candidate inherits every one of these unchanged, which is itself the check: this notebook authors materials, semantics and physics over the delivered meshes and a single added defect would fail the no-growth bar. Every kernel result was reproduced on the host in double precision, the areas to {warp_area_agreement:.1e} relative on the largest {len(warp_reference_rows)} mesh(es), the zero-area and orientation counts as exact integers, and the transform that carries a normal into world space proved against the transform of the points to {warp_normal_matrix_worst:.0e}. The three kernels together take {sum(t['area_kernel_s'] + t['normal_kernel_s'] + t['weld_kernel_s'] for t in warp_timings) * 1000:.0f}ms against {sum(t['host_prepare_and_read_s'] for t in warp_timings):.0f}s of USD reading, which is the honest split: the GPU is not the bottleneck here, the stage traversal is."))
else:
    geometry_audit_state = "geometry_audit_disabled"
    warp_geometry_df = cudf.DataFrame({"stage": [], "path": [], "faces": [], "points": []})
    warp_timing_df, warp_reference_df = warp_geometry_df, warp_geometry_df
    geometry_by_stage, geometry_audit, warp_area_agreement = {}, {"state": geometry_audit_state}, float("nan")
    step_done("warp_geometry", state=geometry_audit_state)
    print("geometry audit disabled by DT_P1_WARP_GEOMETRY_AUDIT; the rebuild queue will carry no per-face or per-point columns")
'''


def _warp_cell(nbk):
    nbk.insert_after('# Component instance identity, independent of semantic class.',
                     [("markdown", GEOM_MD), ("code", WARP_CELL), ("code", WARP_AUDIT_CELL)])
    # Warp joins the import block and the audit needs its own progress step and table width.
    nbk.sub('''import cupyx.scipy.ndimage as cndi                 # GPU windowed filters for the SSIM maps''',
            '''import cupyx.scipy.ndimage as cndi                 # GPU windowed filters for the SSIM maps
import warp as wp                                  # GPU kernels for the per-face, per-normal and per-point geometry audit''')
    nbk.sub('''INSTANCE_TABLE_ROWS = knob("INSTANCE_TABLE_ROWS"''',
            '''GEOMETRY_TABLE_ROWS = knob("GEOMETRY_TABLE_ROWS", 12, int, units="rows", source_note="rows of the per-mesh geometry audit displayed inline, ordered by weld candidates; the full table is written to geometry_audit.csv")
WARP_GRID_CELLS_PER_TOL = knob("WARP_GRID_CELLS_PER_TOL", 4.0, float, source_note="hash-grid cell size in weld tolerances. A cell a few tolerances across keeps the neighbour walk short without making the grid mostly empty; at one tolerance per cell the grid over this stage's extent would need more cells than the ceiling below allows")
WARP_GRID_MAX_CELLS = knob("WARP_GRID_MAX_CELLS", 512, int, units="cells per axis", source_note="ceiling on hash-grid resolution per axis. 512 cubed is 134 million cells of index storage, which is the largest grid worth building for a few million points; beyond it the build dominates the query it is meant to accelerate")
INSTANCE_TABLE_ROWS = knob("INSTANCE_TABLE_ROWS"''')


GEOM_MD = '''### 8.1.4 GPU Geometry Audit (NVIDIA Warp)

The validator says *that* 1,497 meshes trip `WeldChecker` and 1,305 trip `IndexedPrimvarChecker`. Neither number
says how many vertices a weld would remove, how much surface the zero-area faces represent, or which meshes carry
normals that oppose their own winding, and a rebuild cannot be scheduled from a count of issues. This section
measures the underlying geometry directly, on the device, with three NVIDIA Warp kernels launched once over the
whole stage rather than once per mesh:

- **Face area and geometric normal** by fan triangulation about each face's first vertex. The magnitude of the
  accumulated cross-product vector is the area, its direction is the normal the winding implies, so one pass
  answers both and the normal is area-weighted without a second launch. Areas come out in stage units and the
  zero-area threshold is quoted in square metres and converted through `metersPerUnit`.
- **Authored-normal validity and orientation**, one thread per face-vertex. The interpolation of the normals
  primvar is resolved on the host into a per-corner lookup, so the kernel is the same whether the stage authors
  faceVarying, vertex, uniform or constant normals; it counts non-finite normals, normals that are not unit
  vectors, and normals whose direction opposes the geometric face normal.
- **Weld candidates** from a Warp hash grid over every point of every mesh. A point counts when another point of
  the *same* mesh lies inside the weld tolerance and carries a lower index, which makes the per-mesh total the
  number of points a weld would remove rather than the number it would touch.

Two properties make these numbers evidence rather than output. The points go to the device in **world space**, so
an area is an area on the observatory and a mirroring transform cannot hide inside a local-space measurement. And
every per-face area is recomputed on the host in double precision for the largest meshes by face count and
compared, because a fan triangulation with a wrong offset still produces plausible areas and only a second
implementation notices.

The kernel timings are reported beside the USD read time deliberately. The read dominates. That is the honest
result for a stage of this size, and it is the same measurement this notebook applies to every other backend
choice in section 13: the GPU earns its place on the per-point work, not on the traversal.
'''


# ---------------------------------------------------------------------------------------------- validator lane
CONTAINER_ISSUE_DETAIL = '''
def issue_location(issue, stage):
    """Prim path, authoring layers and how they were obtained, for one issue.

    The engine reports a structured identifier rather than a string: a PrimId carries the Sdf path, a PrimvarId wraps
    a PrimId, and either can list the layers that carry a spec for it. Reading those is the difference between
    attributing a finding to a prim and parsing a repr, which on this asset produced a file path where a prim path
    belonged and moved seventeen inherited findings into the authored column. The attribution method comes back with
    the row so a silent fall back to the regex can be gated rather than absorbed."""
    at = getattr(issue, "at", None)
    prim_path, method = "", "none"
    holder = at
    for attribute in ("prim_id", "primId"):
        nested = getattr(at, attribute, None)
        if nested is not None:
            holder = nested
            break
    path_object = getattr(holder, "path", None)
    if path_object is not None:
        prim_path, method = str(getattr(path_object, "GetPrimPath", lambda: path_object)()), "identifier"
    elif at is not None and hasattr(at, "GetPath"):
        prim_path, method = str(at.GetPath()), "usd_object"
    elif at is not None:
        found = re.search(r"Sdf\\.Path\\('([^']+)'\\)", str(at)) or re.search(r"</?([A-Za-z0-9_/]+)>", str(at))
        if found:
            candidate = found.group(1)
            prim_path, method = ("/" + candidate.lstrip("/")).split(".", 1)[0], "message_regex"
    layers = []
    for attribute in ("get_layer_ids", "getLayerIds"):
        getter = getattr(holder, attribute, None) or getattr(at, attribute, None)
        if callable(getter):
            try:
                layers = [str(getattr(l, "identifier", l)) for l in getter()]
            except Exception:
                layers = []
            break
    if not layers and prim_path and stage is not None:
        prim = stage.GetPrimAtPath(prim_path)
        if prim and prim.IsValid():
            layers = [spec.layer.identifier for spec in prim.GetPrimStack()]
    if not layers and stage is not None:
        layers = [stage.GetRootLayer().identifier]
    return prim_path, layers, method

def message_fingerprint(message):
    """A message with its numbers and paths removed, so the same defect reported on many prims groups into one
    finding without collapsing two different defects of one rule.

    Paths are scrubbed in two passes because the rules quote them two ways: inside angle brackets, and bare or in
    single quotes as "Mesh '/World/Target/...'". Missing the second form left the mount prefix inside the
    fingerprint, which defeated the subject normalisation for one rule and doubled its count."""
    text = re.sub(r"</?[A-Za-z0-9_/.:]+>", "<path>", str(message))
    text = re.sub(r"/[A-Za-z0-9_.\\-]+(?:/[A-Za-z0-9_.\\-]+)+", "<path>", text)
    text = re.sub(r"[-+]?\\d*\\.?\\d+(e[-+]?\\d+)?", "#", text, flags=re.I)
    return re.sub(r"\\s+", " ", text).strip()[:160]

def mount_prefixes(stage):
    """The prefixes under which an external asset attaches to this stage, longest first.

    One mesh of the delivered conversion is reached at /root/... when that asset is validated on its own and at
    /World/Target/... on a scene that references it. Keying a finding on the composed path therefore counts a single
    source defect once per stage and, worse, makes the second copy look like something this run authored. A mount is
    either the stage's default prim or a prim carrying a reference or payload arc, which is where a composed asset
    can attach; stripping the longest matching mount leaves a path that means the same thing on every stage."""
    if stage is None:
        return []
    prefixes = set()
    default_prim = stage.GetDefaultPrim()
    if default_prim and default_prim.IsValid():
        prefixes.add(str(default_prim.GetPath()))
    for prim in stage.TraverseAll():
        has_reference = getattr(prim, "HasAuthoredReferences", lambda: False)()
        has_payload = getattr(prim, "HasAuthoredPayloads", None) or getattr(prim, "HasPayload", lambda: False)
        if has_reference or has_payload():
            prefixes.add(str(prim.GetPath()))
    return sorted((p for p in prefixes if p and p != "/"), key=len, reverse=True)

def asset_subject(prim_path, prefixes):
    """A prim path with its mount prefix removed: the subject of a finding, independent of how it was composed."""
    for prefix in prefixes:
        if prim_path == prefix:
            return "/"
        if prim_path.startswith(prefix + "/"):
            return prim_path[len(prefix):]
    return prim_path
'''

CONTAINER_ISSUE_ROWS = '''    stage_for_paths = None
    try:
        stage_for_paths = Usd.Stage.Open(job["path"])
    except Exception as open_error:
        print(f"asset_validate: {{job['name']}} could not be reopened for layer attribution ({{open_error}}); issues will carry the root layer only", flush=True)
    prefixes = mount_prefixes(stage_for_paths)
    issue_rows = []
    for issue in issues:
        prim_path, layers, method = issue_location(issue, stage_for_paths)
        issue_rows.append({{"rule": issue.rule.__name__, "severity": issue.severity.name, "prim_path": prim_path,
                           "subject": asset_subject(prim_path, prefixes) if prim_path else "",
                           "source_layer": layers[0] if layers else "", "source_layers": layers,
                           "attribution": method, "fingerprint": message_fingerprint(issue.message),
                           "message": str(issue.message)[:240]}})
    by_rule_severity = {{}}
    for row in issue_rows:
        by_rule_severity.setdefault(row["rule"], {{}})
        by_rule_severity[row["rule"]][row["severity"]] = by_rule_severity[row["rule"]].get(row["severity"], 0) + 1
'''

CROSS_ENGINE = '''
# The rule set this build registers, by name, so the kernel lane can be compared against it rather than against a
# version string. Two minor versions of one engine can differ in which rules exist, and the previous revision let
# that difference go unnoticed.
summary["registered_rules"] = sorted(r for rules in rules_by_category.values() for r in rules)
'''


def _container(nbk):
    # Issue-level detail: severity, prim, authoring layer and a message fingerprint, which is what the host needs
    # to stop counting one inherited defect once per stage.
    nbk.sub('''import json
import os
import time
from collections import Counter

from isaacsim import SimulationApp''',
            '''import json
import os
import re
import time
from collections import Counter

from isaacsim import SimulationApp''')
    nbk.sub('''import omni.asset_validator.core as validator_core

categories''',
            '''import omni.asset_validator.core as validator_core
from pxr import Usd
''' + CONTAINER_ISSUE_DETAIL.strip("\n") + '''

categories''')
    nbk.sub('''    failures = [{{"rule": i.rule.__name__, "message": str(i.message), "at": str(i.at)}} for i in issues if i.severity.name == {json.dumps(VALIDATOR_FAIL_SEVERITY)}]
    report = {{"name": job["name"], "path": job["path"], "role": job["role"], "elapsed_s": round(time.time() - t0, 3),
              "issue_count": len(issues), "by_severity": dict(by_severity), "by_rule": dict(by_rule), "failures": failures,''',
            '''    failures = [{{"rule": i.rule.__name__, "message": str(i.message), "at": str(i.at)}} for i in issues if i.severity.name == {json.dumps(VALIDATOR_FAIL_SEVERITY)}]
''' + CONTAINER_ISSUE_ROWS.rstrip("\n") + '''
    report = {{"name": job["name"], "path": job["path"], "role": job["role"], "elapsed_s": round(time.time() - t0, 3),
              "issue_count": len(issues), "by_severity": dict(by_severity), "by_rule": dict(by_rule),
              "by_rule_severity": by_rule_severity, "issues": issue_rows, "failures": failures,''')
    nbk.sub('''    summary["stages"].append({{k: report[k] for k in ("name", "path", "role", "elapsed_s", "issue_count", "by_severity", "by_rule")}})''',
            '''    summary["stages"].append({{k: report[k] for k in ("name", "path", "role", "elapsed_s", "issue_count", "by_severity", "by_rule", "by_rule_severity")}})''')
    nbk.sub('''summary_path = os.path.join(JOBS["out_dir"], "asset_validator_summary.json")''',
            CROSS_ENGINE.strip("\n") + '''

summary_path = os.path.join(JOBS["out_dir"], "asset_validator_summary.json")''')


# ---------------------------------------------------------------------------------------------- host accounting
INVENTORY = '''    # Severity is not a detail. The previous revision summed every severity into one number and called it a
    # warning inventory, so a failure and a hygiene note were the same row. Here each issue keeps its severity,
    # its prim and the layer that authored that prim, and the inventory is built from those.
    validator_issue_rows = []
    for stage_entry in validator_summary["stages"]:
        report = json.loads((DIR_AUDIT / f"asset_validator_{stage_entry['name']}.json").read_text())
        for issue in report.get("issues", []):
            validator_issue_rows.append({**issue, "stage": stage_entry["name"], "role": stage_entry["role"],
                                         "release_candidate": stage_entry["name"] in release_validator_names})
    assert validator_issue_rows or validator_summary["stages"] and all(s["issue_count"] == 0 for s in validator_summary["stages"]), "the validator reported issues per stage but wrote no issue rows; the severity-separated inventory has nothing to read and the budgets below would pass vacuously"

    # The attribution has to come from the engine's identifiers rather than from parsing a message, so a fall back to
    # the regex is a measured fraction with a bar on it. It is not zero because a rule that fires on a stage rather
    # than a prim has no identifier to read, and those are legitimately located by their message.
    _attribution = {}
    for row in validator_issue_rows:
        _attribution[row.get("attribution", "none")] = _attribution.get(row.get("attribution", "none"), 0) + 1
    _weak_attribution = sum(count for method, count in _attribution.items() if method not in ("identifier", "usd_object"))
    _weak_fraction = _weak_attribution / max(len(validator_issue_rows), 1)
    assert _weak_fraction <= float(VALIDATOR_WEAK_ATTRIBUTION_MAX), f"{_weak_attribution} of {len(validator_issue_rows)} issue(s) ({_weak_fraction:.1%}) were located by parsing their message rather than by reading the engine's identifier, against the {float(VALIDATOR_WEAK_ATTRIBUTION_MAX):.0%} allowed; the identifier API changed under the container and every prim attribution below is a guess"

    # One finding, counted once. The identity is the rule, the severity, the subject and the shape of the message, and
    # deliberately not the stage, the layer or the composed prim path. An issue on a prim the delivered asset authored
    # surfaces on every stage that composes it and again in the flattened release candidate, where the layer
    # identifier is a file this run wrote; the same 3,008 were previously counted once per stage for exactly that
    # reason. The subject is the composed path with its mount prefix removed, because the delivered asset reports
    # /root/... while a scene referencing it reports /World/Target/..., which otherwise doubles the count and moves
    # the second copy into the authored column. Two genuinely different defects of one rule on one subject keep
    # different fingerprints and stay separate.
    def issue_identity(row):
        return (row["rule"], row["severity"], row.get("subject") or row["prim_path"], row["fingerprint"])

    # Origin follows from the delivered asset carrying the finding, not from the layer identifier. Layer paths cannot
    # answer it: flattening the delivered geometry into a release candidate writes those prims into a file under the
    # run directory, so a layer test calls an inherited defect authored. The delivered stage is validated as shipped
    # in the same pass, which makes "does it appear there" a direct measurement.
    _delivered_names = [s["name"] for s in validator_summary["stages"] if s["name"] not in release_validator_names]
    _delivered_identities = {issue_identity(r) for r in validator_issue_rows if r["stage"] in _delivered_names}
    assert _delivered_names, "no validated stage is the delivered asset, so nothing distinguishes an inherited finding from one this run authored and the authored-stage bar would fail on the whole inventory"

    validator_distinct = {}
    for row in validator_issue_rows:
        identity = issue_identity(row)
        entry = validator_distinct.setdefault(identity, {**row, "stages": [], "release_stages": [], "layers": set(),
                                                        "origin": "inherited" if identity in _delivered_identities else "authored"})
        entry["stages"].append(row["stage"])
        entry["layers"].update(row.get("source_layers") or ([row["source_layer"]] if row["source_layer"] else []))
        if row["release_candidate"]:
            entry["release_stages"].append(row["stage"])
    for entry in validator_distinct.values():
        entry["layers"] = sorted(entry["layers"])
    validator_inventory_rows = []
    for rule in sorted({r["rule"] for r in validator_issue_rows}):
        for severity in sorted({r["severity"] for r in validator_issue_rows if r["rule"] == rule}):
            occurrences = [r for r in validator_issue_rows if r["rule"] == rule and r["severity"] == severity]
            distinct = [e for k, e in validator_distinct.items() if k[0] == rule and k[1] == severity]
            release_distinct = [e for e in distinct if e["release_stages"]]
            authored_distinct = [e for e in distinct if e["origin"] == "authored"]
            budget = VALIDATOR_RULE_BUDGET_TABLE.get(rule)
            counted = len(release_distinct) if severity in VALIDATOR_BUDGET_SEVERITY_SET else 0
            validator_inventory_rows.append({
                "rule": rule, "severity": severity, "occurrences_across_stages": len(occurrences),
                "distinct_findings": len(distinct), "distinct_on_release_candidates": len(release_distinct),
                "distinct_authored_here": len(authored_distinct),
                "distinct_inherited": len(distinct) - len(authored_distinct),
                "stages_affected": len({r["stage"] for r in occurrences}),
                "layers_affected": len({layer for e in distinct for layer in e["layers"]}),
                "prims_affected": len({r["prim_path"] for r in occurrences if r["prim_path"]}),
                "inflation_factor": round(len(occurrences) / max(len(distinct), 1), 2),
                "budget": budget if budget is not None else float("nan"),
                "counted_against_budget": counted,
                "within_budget": bool(budget is None or counted <= budget)})
    validator_inventory_df = cudf.DataFrame(validator_inventory_rows)
    validator_budget_breaches = [r for r in validator_inventory_rows if not r["within_budget"]]
    validator_ungated_rules = sorted({r["rule"] for r in validator_inventory_rows if r["budget"] != r["budget"]})
    _budget_unseen = [rule for rule in VALIDATOR_RULE_BUDGET_TABLE if rule not in {r["rule"] for r in validator_inventory_rows}]
    for rule in _budget_unseen:
        validator_inventory_rows.append({"rule": rule, "severity": "none", "occurrences_across_stages": 0,
                                         "distinct_findings": 0, "distinct_on_release_candidates": 0,
                                         "stages_affected": 0, "layers_affected": 0, "prims_affected": 0,
                                         "inflation_factor": 0.0, "budget": VALIDATOR_RULE_BUDGET_TABLE[rule],
                                         "counted_against_budget": 0, "within_budget": True})
    assert not validator_budget_breaches, "rule budget(s) exceeded on the release candidates: " + "; ".join(f"{r['rule']} at {r['severity']} severity has {r['counted_against_budget']} distinct finding(s) against a budget of {r['budget']}" for r in validator_budget_breaches) + ". A budget is a ratchet on a known inherited finding, so a breach means the count grew rather than shrank; raise it only with the finding investigated and the reason recorded in the knob's source note"

    # The bar this notebook is actually held to. Every ratchet above is a statement about the delivered conversion,
    # which Week 3 rebuilds; a layer this run authored has no such excuse, so a finding on one is a defect in the
    # authoring code and is gated at zero regardless of rule or severity. Two of them were live when this bar went
    # in and both were real: a UsdUVTexture whose rgb output was declared color3f instead of float3, which
    # MaterialUsdPreviewSurfaceChecker reports at failure severity, and an annotation overlay rooted at /Overlay as
    # a sibling of the default prim rather than under it.
    validator_authored_findings = sorted((e for e in validator_distinct.values() if e["origin"] == "authored"),
                                         key=lambda e: (e["severity"], e["rule"], e["prim_path"]))
    validator_authored_exempt = [e for e in validator_authored_findings if e["rule"] in VALIDATOR_AUTHORED_EXEMPT_SET]
    validator_authored_gated = [e for e in validator_authored_findings if e["rule"] not in VALIDATOR_AUTHORED_EXEMPT_SET]
    assert len(validator_authored_gated) <= int(VALIDATOR_AUTHORED_ISSUE_MAX), f"{len(validator_authored_gated)} validator finding(s) appear only on stages this run authored, against the {VALIDATOR_AUTHORED_ISSUE_MAX} allowed: " + "; ".join(f"{e['rule']} at {e['severity']} on {e['prim_path'] or '(stage)'} of {', '.join(sorted(set(e['stages'])))} — {e['message']}" for e in validator_authored_gated[:6]) + ". These are defects in this notebook's authoring code rather than inherited from the delivered conversion, so they are fixed here rather than ratcheted or queued for the rebuild"
    _unused_exemptions = sorted(VALIDATOR_AUTHORED_EXEMPT_SET - {e["rule"] for e in validator_authored_exempt})
    assert not _unused_exemptions, f"the authored-layer exemption list names {_unused_exemptions}, which no authored finding matched; an exemption that exempts nothing is a stale claim about the asset and hides the next real finding of that rule"

    # One engine per lane, both pinned, and their agreement measured rather than assumed. The container lane runs
    # the build inside the image and the kernel lane the distribution from requirements.txt; they are different
    # versions and the previous revision reported both without noticing. The engines cannot be made identical, so
    # the same built-in rules are re-run here on the kernel lane's build and the issue counts are compared rule by
    # rule. What a release bar depends on is that the two builds count the same defects, not that they share a
    # version string.
    container_engine_version = str(validator_summary.get("validator_version", ""))
    assert container_engine_version == VALIDATOR_ENGINE_PIN_CONTAINER, f"the container validation engine is {container_engine_version} against the pinned {VALIDATOR_ENGINE_PIN_CONTAINER}; the image changed under the run and every count in this section came from a different engine than the pins were measured on"
    assert contract_engine_version == VALIDATOR_ENGINE_PIN_KERNEL, f"the in-kernel validation engine is {contract_engine_version} against the pinned {VALIDATOR_ENGINE_PIN_KERNEL}; requirements.txt and the installed environment disagree about which build authors the contract rules"
    _stage_path_by_name = {s["name"]: s["path"] for s in validator_summary["stages"]}
    _compare_names = [s.strip() for s in VALIDATOR_ENGINE_COMPARE_STAGES.split(",") if s.strip() in _stage_path_by_name]
    # The two builds do not always spell a rule the same way: 1.19.0 registers OmniMaterialUsdPreviewSurfaceChecker
    # and OmniDefaultPrimChecker where 1.19.3 registers the same checks without the prefix. Comparing raw names would
    # report those as one build finding a defect the other missed, which is the opposite of what happened, so names
    # are canonicalised first and the renames are recorded as renames.
    _kernel_rule_names = {n for n in dir(usd_validation_nvidia) if n.endswith("Checker") or n.endswith("Validator")}
    _container_rule_names = set(validator_summary.get("registered_rules", []))
    _rule_aliases = {n: n[4:] for n in _container_rule_names
                     if n.startswith("Omni") and n not in _kernel_rule_names and n[4:] in _kernel_rule_names}
    def canonical_rule(name):
        return _rule_aliases.get(name, name)
    kernel_builtin_rows, cross_engine_rows = [], []
    for stage_name in _compare_names:
        t_engine = time.time()
        _engine = usd_validation_nvidia.ValidationEngine(init_rules=True)
        _issues = list(_engine.validate(_stage_path_by_name[stage_name]).issues())
        # Only the built-in rules: the JWST:Contract rules are registered in this process and are the other lane's
        # subject, so counting them here would be comparing two different question sets.
        _builtin = [i for i in _issues if not i.rule.__name__.startswith("Contract")]
        _counts = {}
        for issue in _builtin:
            _key = (canonical_rule(issue.rule.__name__), issue.severity.name)
            _counts[_key] = _counts.get(_key, 0) + 1
        kernel_builtin_rows.append({"stage": stage_name, "elapsed_s": round(time.time() - t_engine, 2),
                                    "issues": len(_builtin), "counts": {f"{r}|{s}": c for (r, s), c in _counts.items()}})
        _container = json.loads((DIR_AUDIT / f"asset_validator_{stage_name}.json").read_text()).get("by_rule_severity", {})
        _container_counts = {}
        for rule, per in _container.items():
            for severity, count in per.items():
                _key = (canonical_rule(rule), severity)
                _container_counts[_key] = _container_counts.get(_key, 0) + count
        for key in sorted(set(_counts) | set(_container_counts)):
            rule, severity = key
            budgeted = rule in VALIDATOR_RULE_BUDGET_TABLE
            cross_engine_rows.append({"stage": stage_name, "rule": rule, "severity": severity,
                                      "kernel_count": _counts.get(key, 0), "container_count": _container_counts.get(key, 0),
                                      "agrees": _counts.get(key, 0) == _container_counts.get(key, 0),
                                      "budgeted": budgeted,
                                      "gated": bool(VALIDATOR_ENGINE_AGREE_ON == "all" or (VALIDATOR_ENGINE_AGREE_ON == "budgeted" and budgeted))})
    cross_engine_df = cudf.DataFrame(cross_engine_rows) if cross_engine_rows else cudf.DataFrame({"stage": [], "rule": [], "agrees": []})
    _engine_disagreements = [r for r in cross_engine_rows if r["gated"] and not r["agrees"]]
    assert not _engine_disagreements, "the two validation engine builds count different numbers of the same defect on rules a release bar depends on: " + "; ".join(f"{r['stage']} {r['rule']} at {r['severity']}: kernel {contract_engine_version} counts {r['kernel_count']}, container {container_engine_version} counts {r['container_count']}" for r in _engine_disagreements[:6]) + ". A budget measured on one build is not a budget on the other, so either the pins move together or the rule leaves the budget table with the reason recorded"
    validator_engines = {
        "kernel_lane": {"module": "usd_validation_nvidia", "version": contract_engine_version, "pin": VALIDATOR_ENGINE_PIN_KERNEL,
                        "executes": "the JWST:Contract rules over every check stage, and the built-in rules over the comparison stages"},
        "container_lane": {"module": "omni.asset_validator.core", "version": container_engine_version, "pin": VALIDATOR_ENGINE_PIN_CONTAINER,
                           "executes": f"the {validator_summary['rule_count']} built-in rules over every validated stage"},
        "agreement": {"stages": _compare_names, "gate": VALIDATOR_ENGINE_AGREE_ON,
                      "rule_severity_pairs_compared": len(cross_engine_rows),
                      "pairs_agreeing": sum(1 for r in cross_engine_rows if r["agrees"]),
                      "gated_pairs": sum(1 for r in cross_engine_rows if r["gated"]),
                      "kernel_runs": kernel_builtin_rows,
                      "rule_renames": _rule_aliases,
                      "rules_kernel_only": sorted(_kernel_rule_names - {canonical_rule(n) for n in _container_rule_names}),
                      "rules_container_only": sorted({canonical_rule(n) for n in _container_rule_names} - _kernel_rule_names),
                      "note": "the same built-in rules re-executed on the kernel lane's build over the comparison stages; issue counts compared per rule and severity, with the rules a release budget depends on gated and the rest reported"},
        "why_two": "1.19.0 ships inside isaac-sim-6.0.1.sqsh, is not published on PyPI, and the image is fixed for this phase, so the two lanes cannot share a build; both versions are pinned and the comparison above is what licenses reading one set of counts",
    }
'''

GEOMETRY_AGREEMENT = '''    # The audit and the validator are made to check each other on the delivered stage, per mesh, because each covers
    # the other's weakness: the validator has a curated rule set and no quantity, the audit has quantities and no
    # independent authority. Agreeing on which meshes carry a defect is what makes both trustworthy; the one rule
    # where they legitimately differ is quantified rather than waved through.
    geometry_validator_agreement = []
    if WARP_GEOMETRY_AUDIT and validator_issue_rows:
        _delivered_layer_rows = [r for r in warp_rows if r["stage"] == "delivered_model_a"]
        _area_min_by_path = {r["path"]: r["area_min"] for r in _delivered_layer_rows}
        _audit_sets = {
            "ZeroAreaFaceChecker": {r["path"] for r in _delivered_layer_rows if r["degenerate_faces"]},
            "NormalsValidChecker": {r["path"] for r in _delivered_layer_rows if r["normals_non_unit"] or r["normals_non_finite"]},
            "WeldChecker": {r["path"] for r in _delivered_layer_rows if r["weld_candidate_points"]},
        }
        _audit_quantity = {
            "ZeroAreaFaceChecker": sum(r["degenerate_faces"] for r in _delivered_layer_rows),
            "NormalsValidChecker": sum(r["normals_non_unit"] + r["normals_non_finite"] for r in _delivered_layer_rows),
            "WeldChecker": sum(r["weld_candidate_points"] for r in _delivered_layer_rows),
        }
        for rule, audit_paths in _audit_sets.items():
            validator_paths = {r["prim_path"] for r in validator_issue_rows
                               if r["rule"] == rule and r["stage"] == "delivered_model_a" and r["prim_path"]}
            audit_only = sorted(audit_paths - validator_paths)
            validator_only = sorted(validator_paths - audit_paths)
            _worst = max((_area_min_by_path.get(p, float("inf")) for p in validator_only), default=0.0)
            geometry_validator_agreement.append({
                "rule": rule, "audit_meshes": len(audit_paths), "validator_meshes": len(validator_paths),
                "both": len(audit_paths & validator_paths), "audit_only": len(audit_only),
                "validator_only": len(validator_only),
                "audit_quantity": _audit_quantity[rule],
                "validator_only_worst_area_min_stage_units": _worst if validator_only else 0.0,
                "audit_only_paths": audit_only[:5], "validator_only_paths": [p.rsplit("/", 1)[-1] for p in validator_only[:8]]})
            assert not audit_only, f"the GPU audit flags {len(audit_only)} mesh(es) under {rule} that the validator does not, first {audit_only[0]}; the audit is the stricter test only where its threshold is tighter, so a mesh it flags and a curated rule misses means one of the two is measuring the wrong thing"
        _zero_row = next((r for r in geometry_validator_agreement if r["rule"] == "ZeroAreaFaceChecker"), None)
        if _zero_row and _zero_row["validator_only"]:
            _ceiling_units = float(GEOM_VALIDATOR_SLIVER_CEILING_M2) / (warp_meters_per_unit ** 2)
            assert _zero_row["validator_only_worst_area_min_stage_units"] <= _ceiling_units, f"ZeroAreaFaceChecker flags {_zero_row['validator_only']} mesh(es) the audit does not, and the largest smallest-face among them is {_zero_row['validator_only_worst_area_min_stage_units']:.2e} stage units squared, above the {_ceiling_units:.2e} ceiling; below the ceiling the difference is the checker's exact-zero test in local float32 against the audit's explicit world-space bar, above it the two rules are disagreeing about a face large enough to matter"
        for _rule in ("NormalsValidChecker", "WeldChecker"):
            _row = next((r for r in geometry_validator_agreement if r["rule"] == _rule), None)
            assert _row is None or (not _row["audit_only"] and not _row["validator_only"]), f"the audit and the validator disagree on which meshes {_rule} applies to: {_row['audit_only']} audit-only and {_row['validator_only']} validator-only of {_row['audit_meshes']} and {_row['validator_meshes']}. These two tests are the same test computed two ways, so the mesh sets are expected to match exactly and a difference is a defect in one implementation"
        geometry_agreement_df = cudf.DataFrame(geometry_validator_agreement)
        display(geometry_agreement_df.to_pandas()[["rule", "audit_meshes", "validator_meshes", "both", "audit_only", "validator_only", "audit_quantity"]])
        _agree_note = "; ".join(f"{r['rule']} {r['both']}/{r['validator_meshes']} matched, audit quantifies {r['audit_quantity']:,}" for r in geometry_validator_agreement)
        print(f"audit against validator on the delivered stage, per mesh: {_agree_note}")
'''

VALIDATOR_TAIL = '''    validator_lane = {"engines": validator_engines, "inventory": validator_inventory_rows,
                      "engine_comparison": cross_engine_rows, "budgets": VALIDATOR_RULE_BUDGET_TABLE,
                      "budget_severities": VALIDATOR_BUDGET_SEVERITY_SET,
                      "distinct_findings": len(validator_distinct), "issue_occurrences": len(validator_issue_rows),
                      "authored_findings": len(validator_authored_findings),
                      "authored_findings_gated": len(validator_authored_gated),
                      "authored_issue_max": int(VALIDATOR_AUTHORED_ISSUE_MAX),
                      "authored_exempt_rules": sorted(VALIDATOR_AUTHORED_EXEMPT_SET),
                      "geometry_agreement": geometry_validator_agreement,
                      "ungated_rules": validator_ungated_rules,
                      "attribution_methods": _attribution,
                      "origin_rule": "inherited when the delivered stage carries the same rule, severity, subject and message shape; authored otherwise",
                      "dedup_key": "rule, severity, subject (composed prim path with its mount prefix removed), message fingerprint"}
    atomic_write_text(DIR_REPORTS / "validator_inventory.json", json.dumps(validator_lane, indent=2, default=str), producer="8.2 asset validator", sources=[summary_path])
'''


def _validator_host(nbk):
    nbk.sub('''    warning_inventory = {}
    for stage_entry in validator_summary["stages"]:
        for rule_name, count in stage_entry["by_rule"].items():
            warning_inventory[rule_name] = warning_inventory.get(rule_name, 0) + count
    warning_df = cudf.DataFrame([{"rule": k, "issues_across_stages": v} for k, v in sorted(warning_inventory.items(), key=lambda kv: -kv[1])])
    record_artifact(DIR_AUDIT / "asset_validator_summary.json", producer="8.2 asset validator", note="asset validator summary across every validated stage")''',
            INVENTORY.rstrip("\n") + "\n" + GEOMETRY_AGREEMENT.rstrip("\n") + "\n" + VALIDATOR_TAIL.rstrip("\n") + '''
    record_artifact(DIR_AUDIT / "asset_validator_summary.json", producer="8.2 asset validator", note="asset validator summary across every validated stage")''')
    # The release-candidate name list is now read before the inventory, so it moves above it.
    nbk.sub('''    validator_df = cudf.DataFrame(validator_rows)
    release_validator_names = [j["name"] for j in validator_jobs if not j["role"].startswith("delivered source asset")]''',
            '''    validator_df = cudf.DataFrame(validator_rows)
    release_validator_names = [j["name"] for j in validator_jobs if not j["role"].startswith("delivered source asset")]
    _ = release_validator_names''')
    nbk.sub('''    display(validator_df)
    display(warning_df)''',
            '''    display(validator_df)
    display(validator_inventory_df.to_pandas().sort_values(["distinct_findings"], ascending=False).head(VALIDATOR_INVENTORY_ROWS))
    if cross_engine_rows:
        display(cross_engine_df)
    print(f"severity-separated inventory: {len(validator_issue_rows)} issue occurrence(s) across {len(validator_summary['stages'])} stage(s) reduce to {len(validator_distinct)} distinct finding(s) once identified by rule, severity, mount-independent subject and message shape, an inflation of {len(validator_issue_rows) / max(len(validator_distinct), 1):.1f} times that the previous revision reported as the issue count; {_attribution} by attribution method")
    print(f"rule budgets: {len(VALIDATOR_RULE_BUDGET_TABLE)} rule(s) gated at {VALIDATOR_BUDGET_SEVERITY_SET} severity on the release candidates, " + ", ".join(f"{r['rule']} {r['counted_against_budget']}/{int(r['budget'])}" for r in validator_inventory_rows if r["budget"] == r["budget"] and r["severity"] in VALIDATOR_BUDGET_SEVERITY_SET) + f"; {len(validator_ungated_rules)} rule(s) inventoried without a budget")
    print(f"engines: kernel lane {contract_engine_version} (pinned {VALIDATOR_ENGINE_PIN_KERNEL}), container lane {container_engine_version} (pinned {VALIDATOR_ENGINE_PIN_CONTAINER}); re-running the built-in rules on the kernel build over {_compare_names} agrees on {sum(1 for r in cross_engine_rows if r['agrees'])}/{len(cross_engine_rows)} rule-and-severity pair(s), of which {sum(1 for r in cross_engine_rows if r['gated'])} are gated by VALIDATOR_ENGINE_AGREE_ON={VALIDATOR_ENGINE_AGREE_ON}")
    print(f"authored-stage bar: {len(validator_authored_findings)} finding(s) appear only on stages this run wrote, {len(validator_authored_gated)} of them gated against a ceiling of {VALIDATOR_AUTHORED_ISSUE_MAX}" + (f" ({len(validator_authored_exempt)} exempt under {sorted(VALIDATOR_AUTHORED_EXEMPT_SET)})" if VALIDATOR_AUTHORED_EXEMPT_SET else ""))
    _agreement_phrase = ", ".join("{} ({} of {})".format(r["rule"], r["both"], r["validator_meshes"]) for r in geometry_validator_agreement) or "no rule (the audit is disabled)"
    display(Markdown(f"**Observation.** The inventory is four separate statements where it used to be one conflated number. Severity is kept: {sum(r['occurrences_across_stages'] for r in validator_inventory_rows if r['severity'] == 'FAILURE')} failure-severity and {sum(r['occurrences_across_stages'] for r in validator_inventory_rows if r['severity'] == 'WARNING')} warning-severity occurrence(s), never summed into each other. Attribution is kept: those occurrences reduce to {len(validator_distinct)} distinct finding(s) identified by rule, severity, subject and message shape, because a defect on a prim the delivered asset carries surfaces on every stage that composes it and again in the flattened release candidate, and was previously counted once per stage, which is where the {len(validator_issue_rows) / max(len(validator_distinct), 1):.1f}-times inflation came from. The subject is the composed prim path with its mount prefix removed, since one mesh is reached at `/root/…` on the delivered asset and at `/World/Target/…` on a scene referencing it; keying on the composed path doubled the count and made the second copy look authored. Ownership is separated by measurement rather than by file path: {sum(r['distinct_inherited'] for r in validator_inventory_rows)} finding(s) also appear on the delivered asset validated as shipped and are inherited, each of the {len(VALIDATOR_RULE_BUDGET_TABLE)} budgeted rules ratcheted at its measured count so it cannot grow while Week 3 works it down, while the {len(validator_authored_findings)} finding(s) that appear only on stages this run wrote are gated at {VALIDATOR_AUTHORED_ISSUE_MAX} — that bar is what this notebook is accountable to, and it found two real authoring defects when it went in. And the counts are cross-checked rather than trusted: the GPU audit and the validator agree mesh-for-mesh on {_agreement_phrase} on the delivered stage, with the audit supplying the quantity the rule omits. The two engine builds are pinned separately because the container image cannot ship the PyPI distribution, and their agreement is measured by re-running the built-in rules on the other build over {len(_compare_names)} stage(s) and comparing {len(cross_engine_rows)} rule-and-severity pair(s), rather than assumed from a version string."))''')
    nbk.sub('''    warning_df = validator_df
    release_failures, delivered_failures, validator_summary = 0, 0, {"validator_version": "", "rule_count": 0, "categories": {}, "stages": []}''',
            '''    validator_inventory_df, cross_engine_df = validator_df, validator_df
    validator_issue_rows, validator_inventory_rows, cross_engine_rows, validator_distinct = [], [], [], {}
    validator_authored_findings, validator_authored_gated, validator_authored_exempt = [], [], []
    geometry_validator_agreement = []
    validator_engines, container_engine_version = {"state": "disabled"}, ""
    release_failures, delivered_failures, validator_summary = 0, 0, {"validator_version": "", "rule_count": 0, "categories": {}, "stages": []}''')
    nbk.sub('''VALIDATOR_WARNING_EXAMPLES = knob("VALIDATOR_WARNING_EXAMPLES"''',
            '''VALIDATOR_INVENTORY_ROWS = knob("VALIDATOR_INVENTORY_ROWS", 14, int, units="rows", source_note="rows of the severity-separated validator inventory displayed inline, ordered by distinct findings; the whole table goes to validator_inventory.json and the per-prim rows to the remediation table")
VALIDATOR_WARNING_EXAMPLES = knob("VALIDATOR_WARNING_EXAMPLES"''')


# ---------------------------------------------------------------------------------------------- rebuild queue
REBUILD_CELL = '''%%step_checkpoint rebuild_queue only
# The Week 3 handoff. Everything above measured something; this turns those measurements into work with an owner,
# a disposition, a target phase and a test that will prove it done. Two files: a remediation table keyed by rule
# and prim, which is the accounting view, and a rebuild queue keyed by prim, which is the working view a modeller
# opens. Nothing here is a new measurement, and that is deliberate: a handoff that measures its own inputs is a
# handoff nobody can reconcile against the report.
TEL.set_phase("8.2 rebuild queue")
mlflow_task_start("G1-06-rebuild-queue", params={"target_week": REBUILD_TARGET_WEEK})

def remediation_owner(rule):
    """Owner for a rule, and whether the assignment was explicit; an unowned row is a finding that gets lost."""
    return (REMEDIATION_OWNER_TABLE[rule], True) if rule in REMEDIATION_OWNER_TABLE else (REMEDIATION_DEFAULT_OWNER, False)

# Disposition is a statement about what happens to the finding, and there are only three honest ones this phase: the
# rebuild repairs it, this notebook repairs it here, or it is accepted with a reason. Which one applies follows from
# the origin the inventory measured — whether the delivered asset validated as shipped carries the same finding — and
# from whether a release candidate composes it. It deliberately does not read the layer identifier: flattening the
# delivered geometry into a release candidate writes those prims into a file this run wrote, and a layer test would
# hand the rebuild's work back to this notebook.
def disposition_for(rule, on_release_candidate, origin):
    if origin == "authored":
        return f"authored by this pipeline; repair here, gated at {VALIDATOR_AUTHORED_ISSUE_MAX} by the authored-stage bar"
    budget = VALIDATOR_RULE_BUDGET_TABLE.get(rule)
    if on_release_candidate and budget is not None:
        return f"inherited and composed into a release candidate; repair in the rebuild, ratcheted at {budget}"
    if on_release_candidate:
        return "inherited and composed into a release candidate; repair in the rebuild, inventoried without a budget"
    return "inherited from the delivered conversion; repair in the rebuild"

REGRESSION_TESTS = {
    "WeldChecker": "warp_geometry weld_candidate_points for the prim returns to zero and the asset validator rule count drops by the queued amount",
    "IndexedPrimvarChecker": "the primvar is authored indexed and IndexedPrimvarChecker reports no issue on the prim",
    "ZeroAreaFaceChecker": "warp_geometry degenerate_faces for the prim is zero and the release-candidate bar stays at zero",
    "NormalsValidChecker": "warp_geometry normals_non_unit and normals_non_finite for the prim are zero",
    "ContractUvPresenceChecker": "the prim carries one of UV_PRIMVAR_NAMES and the contract UV rule passes on the release pass",
    "ContractHandednessChecker": "the prim's world transform determinant is positive and the handedness rule passes with HANDEDNESS_FLIPS_ALLOWED at zero",
    "ContractLabelCoverageChecker": "scene label coverage reaches LABEL_COVERAGE_FLOOR with the prim under exactly one canonical labeled root",
    "ContractCanonicalClassChecker": "the prim carries one canonical class from the taxonomy and no labeled ancestor",
    "ContractInstanceIdChecker": "the prim's component_instance_id is unique and its class reaches its required instance count",
}

def regression_test_for(rule):
    return REGRESSION_TESTS.get(rule, f"{rule} reports no issue on the prim on the release pass")

# Rule-and-prim accounting. Every distinct validator finding becomes one row; a rule that fires on a stage rather
# than a prim (label coverage, component counts) carries the stage as its subject, because the finding is real and
# dropping it for want of a prim path is how a coverage gap disappears from a handoff.
remediation_rows = []
for (rule, severity, subject, fingerprint), entry in sorted(validator_distinct.items()):
    owner, explicit = remediation_owner(rule)
    remediation_rows.append({
        "prim_path": subject or f"(stage) {entry['stage']}", "rule": rule, "severity": severity,
        "composed_path": entry["prim_path"],
        "count": len(entry["stages"]), "origin": entry["origin"],
        "source_layers": "|".join(sorted({Path(str(l)).name for l in entry["layers"] if l})),
        "stages_affected": "|".join(sorted(set(entry["stages"]))),
        "on_release_candidate": bool(entry["release_stages"]),
        "owner": owner, "owner_assigned": explicit,
        "disposition": disposition_for(rule, bool(entry["release_stages"]), entry["origin"]),
        "target_week": REBUILD_TARGET_WEEK, "regression_test": regression_test_for(rule),
        "finding": fingerprint})
# The contract lane's own release failures are findings too, and they are the ones the acceptance rows quote, so
# they belong in the same table rather than in a second list nobody reconciles against it.
for row in [r for r in contract_rule_rows if r["gates"] == "release" and r["result"] == "fail"]:
    owner, explicit = remediation_owner(row["rule"])
    remediation_rows.append({
        "prim_path": f"(stage) {row['stage']}", "rule": row["rule"], "severity": "FAILURE",
        "count": int(row["failures"]), "origin": "authored",
        "source_layers": Path(str(CHECK_STAGES.get(row["stage"], row["stage"]))).name,
        "stages_affected": row["stage"], "on_release_candidate": True, "owner": owner, "owner_assigned": explicit,
        "disposition": "contract rule failing on a release pass; the rebuild owns it",
        "target_week": REBUILD_TARGET_WEEK, "regression_test": regression_test_for(row["rule"]),
        "finding": str(row["messages"])[:160]})
remediation_df = cudf.DataFrame(remediation_rows) if remediation_rows else cudf.DataFrame({"prim_path": [], "rule": [], "severity": [], "count": []})
remediation_path = DIR_REPORTS / "remediation_table.csv"
remediation_df.to_csv(str(remediation_path) + ".tmp", index=False)
os.replace(str(remediation_path) + ".tmp", remediation_path)
record_artifact(remediation_path, producer="8.2 rebuild queue", sources=[MODEL_A_USDC], note="one row per distinct validator or contract finding with subject prim, rule, severity, origin, source layers, owner, disposition, target week and regression test")

# The working view: one row per prim the rebuild has to open, carrying every fact a modeller needs before touching
# it. The union is deliberately wider than the validator's, because a prim with no label and no UV trips no rule
# on its own and is still rebuild work: the 706-of-1604 coverage gap and the 52 UV-less bound meshes are exactly
# that population.
geometry_by_path = {r["path"]: r for r in warp_rows if r["stage"] == "delivered_model_a"}
labelled_paths = {p for paths in class_assembly_paths.values() for p in paths}
def label_state(path):
    """Whether this prim sits under a canonical labeled root, and which class if so."""
    for cls, paths in class_assembly_paths.items():
        if any(path == p or path.startswith(p + "/") for p in paths):
            return cls
    return ""
proposed_class = {}
for row in assembly_detail_rows:
    proposed_class.setdefault(row["assembly_path"], row["class"])

rebuild_rows = []
for path, geometry in sorted(geometry_by_path.items()):
    rules_here = sorted({r["rule"] for r in validator_issue_rows if r["prim_path"] in (path, wrapper_path(path))})
    current = label_state(path)
    proposed = current or next((cls for anc, cls in proposed_class.items() if path == anc or path.startswith(anc + "/")), "")
    needs = []
    if not current:
        needs.append("label")
    if geometry["bound_material"] and not geometry["has_uv"]:
        needs.append("uv")
    if geometry["mirrored"]:
        needs.append("handedness")
    if geometry["degenerate_faces"]:
        needs.append("degenerate_faces")
    if geometry["weld_candidate_points"]:
        needs.append("weld")
    if geometry["normal_flip_frac"] > float(GEOM_NORMAL_FLIP_FRAC_MAX):
        needs.append("normal_orientation")
    if geometry["normals_non_unit"] or geometry["normals_non_finite"]:
        needs.append("normal_validity")
    if not needs and not rules_here:
        continue
    owner, explicit = remediation_owner(rules_here[0] if rules_here else ("ContractLabelCoverageChecker" if not current else "WeldChecker"))
    rebuild_rows.append({
        "prim_path": path, "mesh_name": geometry["name"], "source_layer": MODEL_A_USDC.name,
        "current_class": current or "unlabeled", "proposed_class": proposed or "unassigned, taxonomy review owns it",
        "component_instance": mesh_owner.get(path, ""), "faces": geometry["faces"], "points": geometry["points"],
        "transform_determinant": round(geometry["determinant"], 6),
        "transform_repair": "re-author the mirroring transform as a rotation and reverse the winding" if geometry["mirrored"] else "none",
        "uv_status": ("present" if geometry["has_uv"] else ("missing on a bound mesh" if geometry["bound_material"] else "missing, unbound")),
        "uv_repair_source": ("none" if geometry["has_uv"] else ("re-unwrap in the rebuild; the bound material needs texture coordinates" if geometry["bound_material"] else "none required until the mesh is bound")),
        "degenerate_faces": geometry["degenerate_faces"], "weld_candidate_points": geometry["weld_candidate_points"],
        "normals_invalid": geometry["normals_non_unit"] + geometry["normals_non_finite"],
        "normals_opposing_after_handedness": geometry["normals_opposing_after_handedness"],
        "normal_flip_frac": geometry["normal_flip_frac"],
        "mirror_orientation_mixed": bool(geometry["mirrored"] and geometry["corners_scored_for_orientation"]
                                         and geometry["normals_opposing_winding"] != geometry["corners_scored_for_orientation"]),
        "validator_rules": "|".join(rules_here), "repairs_needed": "|".join(needs),
        "owner": owner, "owner_assigned": explicit, "target_week": REBUILD_TARGET_WEEK,
        "regression_tests": "|".join(sorted({regression_test_for(r) for r in rules_here} | ({"scene label coverage reaches LABEL_COVERAGE_FLOOR with this prim under exactly one canonical labeled root"} if not current else set()))),
    })
if int(REBUILD_QUEUE_ROW_MAX) > 0:
    rebuild_rows = sorted(rebuild_rows, key=lambda r: -len(r["repairs_needed"]))[:int(REBUILD_QUEUE_ROW_MAX)]
rebuild_df = cudf.DataFrame(rebuild_rows) if rebuild_rows else cudf.DataFrame({"prim_path": [], "repairs_needed": []})
rebuild_path = DIR_REPORTS / "week3_rebuild_queue.csv"
rebuild_df.to_csv(str(rebuild_path) + ".tmp", index=False)
os.replace(str(rebuild_path) + ".tmp", rebuild_path)
record_artifact(rebuild_path, producer="8.2 rebuild queue", sources=[MODEL_A_USDC, remediation_path], note="one row per prim the Week 3 rebuild must open, with class, instance, transform, UV, geometry and validator state plus its regression tests")

repair_counts = {}
for row in rebuild_rows:
    for repair in row["repairs_needed"].split("|"):
        if repair:
            repair_counts[repair] = repair_counts.get(repair, 0) + 1
owner_counts = {}
for row in rebuild_rows:
    owner_counts[row["owner"]] = owner_counts.get(row["owner"], 0) + 1
unassigned_rules = sorted({r["rule"] for r in remediation_rows if not r["owner_assigned"]})
rebuild_queue_summary = {
    "generated_utc": utc_now(), "target_week": REBUILD_TARGET_WEEK,
    "remediation_rows": len(remediation_rows), "queue_rows": len(rebuild_rows),
    "prims_on_stage": len(geometry_by_path), "repairs": repair_counts, "owners": owner_counts,
    "rules_without_explicit_owner": unassigned_rules,
    "coverage": {"labeled": sum(1 for r in warp_rows if r["stage"] == "delivered_model_a" and label_state(r["path"])),
                 "unlabeled": sum(1 for r in rebuild_rows if r["current_class"] == "unlabeled"),
                 "measured_label_coverage": round(scene_label_coverage, 4), "floor": float(LABEL_COVERAGE_FLOOR)},
    "truncated_to": int(REBUILD_QUEUE_ROW_MAX) or None,
    "note": "no measurement of its own; every column is carried from the geometry audit, the validator inventory, the semantics layer or the component instance identity, so the handoff and the report cannot disagree",
}
atomic_write_text(DIR_REPORTS / "week3_rebuild_queue.json", json.dumps(rebuild_queue_summary, indent=2, default=str), producer="8.2 rebuild queue", sources=[remediation_path, rebuild_path])
assert all(r["owner"] for r in remediation_rows), "a remediation row carries no owner; an unowned finding is one nobody is scheduled to repair"
assert not [r for r in rebuild_rows if r["repairs_needed"] == "" and not r["validator_rules"]], "a rebuild queue row names neither a repair nor a validator rule, so it would be work with no reason attached"
rebuild_queue_state = "rebuild_queue_ready" if rebuild_rows else "rebuild_queue_empty"
mlflow_task_end("G1-06-rebuild-queue", metrics={"remediation_rows": len(remediation_rows), "queue_rows": len(rebuild_rows), **{f"repair_{k}": v for k, v in repair_counts.items()}}, artifacts=[remediation_path, rebuild_path])
step_done("rebuild_queue", remediation=len(remediation_rows), queue=len(rebuild_rows), state=rebuild_queue_state)
print(f"remediation table: {len(remediation_rows)} row(s) over {len({r['rule'] for r in remediation_rows})} rule(s), every one with an owner, a disposition, a target phase and a regression test; {len(unassigned_rules)} rule(s) fell to the default owner")
print(f"week 3 rebuild queue: {len(rebuild_rows)} of {len(geometry_by_path)} delivered mesh(es) need work: " + ", ".join(f"{k} {v}" for k, v in sorted(repair_counts.items(), key=lambda kv: -kv[1])) + "; by owner " + ", ".join(f"{k} {v}" for k, v in sorted(owner_counts.items(), key=lambda kv: -kv[1])))
display(remediation_df.to_pandas().groupby(["rule", "severity", "disposition"], as_index=False)["count"].sum().sort_values("count", ascending=False).head(REBUILD_TABLE_ROWS))
display(rebuild_df.to_pandas()[["prim_path", "current_class", "proposed_class", "component_instance", "uv_status", "transform_determinant", "weld_candidate_points", "repairs_needed", "owner"]].head(REBUILD_TABLE_ROWS))
display(Markdown(f"**Observation.** The two files are the Week 3 scope, stated per prim rather than per count. {len(rebuild_rows)} of the {len(geometry_by_path)} delivered meshes need at least one repair: {repair_counts.get('label', 0)} carry no canonical class against a coverage floor of {LABEL_COVERAGE_FLOOR:.0%} currently measured at {scene_label_coverage:.3f}, {repair_counts.get('uv', 0)} are bound to a material with no texture coordinates, {repair_counts.get('handedness', 0)} sit under a mirroring transform whose determinant is negative, {repair_counts.get('weld', 0)} carry duplicate points inside the weld tolerance, and {repair_counts.get('normal_orientation', 0)} carry normals that oppose their winding beyond the {GEOM_NORMAL_FLIP_FRAC_MAX:.0%} band. Each row names its owner, the repair, and the test that will prove the repair, and each column is carried from a measurement above rather than recomputed here, so the handoff cannot drift from the report it came with."))
'''

REBUILD_MD = '''### 8.2.9 Remediation Table & Week 3 Rebuild Queue

A finding that is only a count cannot be scheduled. This section converts every distinct validator finding, every
failing contract rule and every geometry defect measured in section 8.1.4 into two files that the Week 3 rebuild
works from directly:

- **`outputs/reports/remediation_table.csv`** — the accounting view, one row per distinct finding: prim path (or
  the stage, when the rule fires on a stage rather than a prim), rule, severity, occurrence count, the layer that
  authored the prim, the stages affected, whether a release candidate carries it, owner, disposition, target phase
  and the regression test that will prove it repaired.
- **`outputs/reports/week3_rebuild_queue.csv`** — the working view, one row per prim a modeller has to open:
  current and proposed class, component instance, face and point counts, world-transform determinant with the
  repair operation implied by it, UV status and the repair source, the geometry defect counts from the Warp audit,
  the validator rules the prim trips, the repairs needed, the owner, and the regression tests.

The queue's population is deliberately wider than the validator's. A prim with no canonical label and no texture
coordinates trips no rule *on its own* and is still rebuild work, which is exactly the shape of the two largest
findings in this phase: the label coverage gap and the bound meshes without UVs. Dispositions are limited to the
three that are honest at this point — the rebuild repairs it, this notebook already authored the repair, or it is
accepted with a reason — and every row carries an owner, with rules that fell to the default owner reported rather
than absorbed.

Nothing in this section measures anything. Every column is carried from the geometry audit, the severity-separated
validator inventory, the semantics layer or the component instance identity, so the handoff and the report cannot
disagree about the same asset.
'''


def _rebuild_cell(nbk):
    nbk.insert_after('# Omniverse Asset Validator inside the container: the delivered stage, the authored material library',
                     [("markdown", REBUILD_MD), ("code", REBUILD_CELL)])
    nbk.sub('''INSTANCE_TABLE_ROWS = knob("INSTANCE_TABLE_ROWS"''',
            '''REBUILD_TABLE_ROWS = knob("REBUILD_TABLE_ROWS", 15, int, units="rows", source_note="rows of the remediation table and rebuild queue displayed inline; both files are written whole and are the artifact of record")
INSTANCE_TABLE_ROWS = knob("INSTANCE_TABLE_ROWS"''')


def _pipeline_steps(nbk):
    nbk.sub('''    "nk_audit", "solar_starmap_audit", "lighting_model", "radiometric_calibration", "brdf_calibration",''',
            '''    "nk_audit", "solar_starmap_audit", "lighting_model", "radiometric_calibration", "brdf_calibration", "warp_geometry", "rebuild_queue",''')
    # The checkpoint contract for the two regions this workstream guards, derived by ckpt_provides.py: the per-mesh
    # audit rows the rebuild queue reads, and the queue frame the reports read. The validator step changes too: it
    # now hands the queue its issue rows and their deduplication, and no longer produces the conflated warning
    # frame, so a resumed run would otherwise restore a name that is gone and lose the two it needs.
    nbk.sub('''    "asset_validator": [
        "validator_rows",
        "validator_df",
        "warning_df",
        "validator_summary",''',
            '''    "warp_geometry": [
        "warp_rows",
        "warp_geometry_df",
        "warp_meters_per_unit"
    ],
    "rebuild_queue": [
        "rebuild_df"
    ],
    "asset_validator": [
        "validator_rows",
        "validator_df",
        "validator_summary",
        "validator_issue_rows",
        "validator_distinct",
        "validator_inventory_rows",
        "validator_engines",''')


def _authored_stage_fixes(nbk):
    """The two defects the authored-layer bar found. Both are real and both are fixed at the point of authoring
    rather than exempted: the annotation overlay was rooted beside the default prim instead of under it, which
    DefaultPrimChecker reports on the annotated check stage, and the texture readers on the material plates declared
    their rgb output as color3f where UsdUVTexture specifies float3, which MaterialUsdPreviewSurfaceChecker reports
    at failure severity."""
    nbk.sub('''overlay_root = UsdGeom.Scope.Define(overlay_stage, "/Overlay")''',
            '''# Rooted under /World rather than beside it: a sublayer whose content sits outside the composed stage's
# default prim makes every prim of this overlay a sibling of that default prim, which DefaultPrimChecker reports
# on the annotated check stage and which breaks any consumer that opens the stage by its default prim.
overlay_world = UsdGeom.Xform.Define(overlay_stage, "/World")
overlay_stage.SetDefaultPrim(overlay_world.GetPrim())
overlay_root = UsdGeom.Scope.Define(overlay_stage, "/World/Overlay")''')
    for old, new in (
        ('cyl = UsdGeom.Cylinder.Define(overlay_stage, f"/Overlay/{name}")',
         'cyl = UsdGeom.Cylinder.Define(overlay_stage, f"/World/Overlay/{name}")'),
        ('UsdGeom.Scope.Define(overlay_stage, "/Overlay/Materials")',
         'UsdGeom.Scope.Define(overlay_stage, "/World/Overlay/Materials")'),
        ('shell_mat = UsdShade.Material.Define(overlay_stage, "/Overlay/Materials/ShellMat")',
         'shell_mat = UsdShade.Material.Define(overlay_stage, "/World/Overlay/Materials/ShellMat")'),
        ('shell_pbr = UsdShade.Shader.Define(overlay_stage, "/Overlay/Materials/ShellMat/pbr")',
         'shell_pbr = UsdShade.Shader.Define(overlay_stage, "/World/Overlay/Materials/ShellMat/pbr")'),
        ('shell = UsdGeom.Sphere.Define(overlay_stage, f"/Overlay/Shell{name}")',
         'shell = UsdGeom.Sphere.Define(overlay_stage, f"/World/Overlay/Shell{name}")'),
        ('author_line(overlay_stage, f"/Overlay/FrustumEdge{i}"',
         'author_line(overlay_stage, f"/World/Overlay/FrustumEdge{i}"'),
        ('author_line(overlay_stage, f"/Overlay/FrustumRect{i}"',
         'author_line(overlay_stage, f"/World/Overlay/FrustumRect{i}"'),
        ('author_line(overlay_edit, "/Overlay/SunVector"',
         'author_line(overlay_edit, "/World/Overlay/SunVector"'),
        ('sun_tip = UsdGeom.Cone.Define(overlay_edit, "/Overlay/SunVectorTip")',
         'sun_tip = UsdGeom.Cone.Define(overlay_edit, "/World/Overlay/SunVectorTip")'),
        ('if path.startswith("/Overlay") or path.startswith("/World/SafetyZones")',
         'if path.startswith("/World/Overlay") or path.startswith("/World/SafetyZones")'),
    ):
        nbk.sub(old, new)
    # UsdUVTexture's rgb output is float3 in the schema. Authoring it as color3f, or letting a connection from a
    # color3f input create it implicitly, is a failure-severity finding and a real type error in the shading graph.
    nbk.sub('''    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")''',
            '''    tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    assert tex_rgb.GetTypeName() == Sdf.ValueTypeNames.Float3, f"the texture reader's rgb output came out as {tex_rgb.GetTypeName()} rather than float3; UsdUVTexture specifies float3 and MaterialUsdPreviewSurfaceChecker reports the mismatch at failure severity"
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")''')


def apply(nbk):
    _knobs(nbk)
    _warp_cell(nbk)
    _container(nbk)
    _validator_host(nbk)
    _rebuild_cell(nbk)
    _authored_stage_fixes(nbk)
    _pipeline_steps(nbk)
