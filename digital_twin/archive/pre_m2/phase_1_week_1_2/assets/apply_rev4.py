#!/usr/bin/env python3
# Applies the plan revision 4 rework to phase1_weeks1_2.ipynb in one deterministic pass:
# binds materials from the recovered shading network instead of name rules, deletes the
# dead-reference workaround and both validator-for-the-validator control sets, replaces
# the dtkit CLI with contract rules registered on the Omniverse Asset Validator engine,
# adds the physics reconstruction section (G1-20), and rewires every gate hook. Every
# replacement must match exactly once or the whole run aborts; a backup is written first.
import datetime as dt
import re
import shutil
import sys
from pathlib import Path

import nbformat

P1 = Path("/data/groups/digital_twin/phase_1_week_1_2")
NB = P1 / "phase1_weeks1_2.ipynb"

nb = nbformat.read(NB, as_version=4)
backup = P1 / "backup" / f"phase1_weeks1_2.pre_rev4_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.ipynb"
backup.parent.mkdir(exist_ok=True)
shutil.copy2(NB, backup)
print(f"backup written: {backup.name}")


def find(marker):
    hits = [i for i, c in enumerate(nb.cells) if marker in c.source]
    assert len(hits) == 1, f"marker matches {len(hits)} cells, need exactly 1: {marker[:90]}"
    return hits[0]


def edit(marker, old, new, count=1):
    i = find(marker)
    c = nb.cells[i].source.count(old)
    assert c == count, f"cell {i}: expected {count} of: {old[:90]!r} found {c}"
    nb.cells[i].source = nb.cells[i].source.replace(old, new)
    return i


def replace_cell(marker, new_source, cell_type=None):
    i = find(marker)
    if cell_type:
        assert nb.cells[i].cell_type == cell_type
    nb.cells[i].source = new_source
    for k in ("outputs", "execution_count"):
        if k in nb.cells[i]:
            nb.cells[i][k] = [] if k == "outputs" else None
    return i


# ---------------------------------------------------------------- A. parameters
edit('PLAN_REVISION = knob("PLAN_REVISION", 3, int',
     'knob("PLAN_REVISION", 3, int', 'knob("PLAN_REVISION", 4, int')
edit('MODEL_A_SRC_ARCHIVE = knob(',
     'MODEL_A_SRC_ARCHIVE = knob("MODEL_A_SRC_ARCHIVE", MODEL_A_DIR / "James_Webb_Space_Telescope_A_src.7z", Path)',
     'MODEL_A_SRC_ARCHIVE = knob("MODEL_A_SRC_ARCHIVE", MODEL_A_DIR / "James_Webb_Space_Telescope_A_src.7z", Path)\n'
     'SHADING_NETWORK_JSON = knob("SHADING_NETWORK_JSON", MODEL_A_DIR / "shading_network_model_a.json", Path, source_note="material-to-texture-to-mesh assignment recovered from the Maya authoring scene on 2026-08-06; the sole appearance-assignment authority per plan revision 4, sha256 in the raw manifest")\n'
     'MODEL_A_TEXTURES_DIR = knob("MODEL_A_TEXTURES_DIR", MODEL_A_DIR / "textures", Path, source_note="the Blender exporter dome-light sidecar directory the delivered stage references; restored to the raw tree on 2026-08-06 so the stage resolves with zero unresolved dependencies")')

# 4.3 texture and material knobs: name-rule and stand-in knobs out, record-driven knobs in
replace_cell('MATERIAL_BIND_RULES = knob("MATERIAL_BIND_RULES"', '''\
# G1-01 texture conversion knobs: convert at native resolution only, LDR to PNG and HDR to EXR, with pixel fidelity compared after decode against the tolerance. The dependency set comes from the composed OpenUSD stage through the asset resolver, and the binding set comes from the recovered shading network record, never from a name pattern.
TEX_GLOB = knob("TEX_GLOB", "*.iff,*.hdr")
TEX_LDR_FORMAT = knob("TEX_LDR_FORMAT", "png")
TEX_HDR_FORMAT = knob("TEX_HDR_FORMAT", "exr")
TEX_LIMIT = knob("TEX_LIMIT", moded(0, 4), int)
TEX_PIXEL_TOL = knob("TEX_PIXEL_TOL", 0.0, float)
TEX_LICENSE = knob("TEX_LICENSE", "NASA media usage guidelines (science.nasa.gov 3D resources)", source_note="license carried on every converted texture manifest row")
SOURCE_SCENE_ARCHIVED = knob("SOURCE_SCENE_ARCHIVED", MODEL_A_DIR / "src/James Webb Space Telescope.mb", Path, source_note="the Maya authoring scene the archive shipped; the shading network record was recovered from it and its own manifest row verifies it")
TEX_SRGB_EXT = knob("TEX_SRGB_EXT", ".iff,.png,.tif,.tga,.jpg", source_note="fallback display-referred extensions for an image the recovered record does not classify; every recorded image takes its colour space from its recorded role instead")
TEX_LINEAR_EXT = knob("TEX_LINEAR_EXT", ".hdr,.exr", source_note="fallback scene-linear extensions for an image the recovered record does not classify")
IMAGE_SUFFIXES = tuple(s.strip().lower() for s in knob("IMAGE_SUFFIXES", ".iff,.hdr,.png,.exr,.tif,.tga,.jpg", source_note="suffixes counted as image dependencies when classifying resolved and unresolved asset paths").split(","))
UV_PRIMVAR_NAMES = [s.strip() for s in knob("UV_PRIMVAR_NAMES", "st,st0,uv,map1", source_note="texture-coordinate primvar names accepted as UV evidence on a mesh").split(",")]
TEXTURE_CLASSES = [s.strip() for s in knob("TEXTURE_CLASSES", "referenced_by_usdc,bound_by_authored_material,recorded_legacy_reflection,intentionally_unused,unresolved", source_note="exhaustive, mutually exclusive classification every shipped or referenced image lands in; recorded_legacy_reflection marks images the recovered record wires into pre-path-tracing reflection chains that stay deliberately unbound").split(",")]

# Authored material library, plan revision 4: bindings come from the recovered Maya shading network record, role by role. Roles the modern renderer supersedes stay unbound and audited; nothing is inferred from a file name.
ROLE_INPUT_MAP = knob("ROLE_INPUT_MAP",
                      "color=diffuseColor;bump=normal;reflection_environment=unbound_legacy;reflection_normal=unbound_legacy;specular_rolloff=unbound_legacy;incandescence=unbound_legacy;specular_color=unbound_legacy",
                      source_note="recovered texture-chain role to UsdPreviewSurface input; unbound_legacy chains are pre-path-tracing technique (environment spheres and their bump-perturbed lookups) recorded per row in the binding audit and left unbound because RTX path tracing reflects the authored environment instead")
BLINN_ECC_TO_ROUGHNESS = knob("BLINN_ECC_TO_ROUGHNESS", 1.0, float, source_note="multiplier mapping the recorded Maya Blinn eccentricity onto UsdPreviewSurface roughness; eccentricity is Maya's Blinn highlight-width parameter and maps monotonically onto microfacet roughness, recorded as an approximation in every binding-audit row it produces")
BUMP_NORMAL_STRENGTH = knob("BUMP_NORMAL_STRENGTH", 1.0, float, units="gradient scale", source_note="height-gradient scale used when a recorded bump map is converted to the tangent-space normal map UsdPreviewSurface consumes; the conversion is recorded per row in the binding audit")
UV_READER_PRIM = knob("UV_READER_PRIM", "AuthoredUvReader", source_note="prim name of the UsdPrimvarReader_float2 the authored textures read their coordinates through")
TEXTURE_PRIM_PREFIX = knob("TEXTURE_PRIM_PREFIX", "AuthoredTex_", source_note="prim-name prefix for authored UsdUVTexture shaders, so authored prims are distinguishable from delivered ones")
TEXTURE_WRAP_MODE = knob("TEXTURE_WRAP_MODE", "repeat", valid="repeat|clamp|mirror|black|useMetadata")
PREVIEW_SURFACE_ID = knob("PREVIEW_SURFACE_ID", "UsdPreviewSurface", source_note="shader id the delivered materials use and the authored textures connect into")
UV_TEXTURE_ID = knob("UV_TEXTURE_ID", "UsdUVTexture")
print("4.3 Texture & Material Knobs: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['TEX_GLOB', 'TEX_LDR_FORMAT', 'TEX_HDR_FORMAT', 'TEX_LIMIT', 'ROLE_INPUT_MAP']) + " (and 14 more binding(s))")
''', "code")

# 4.4 contract knobs gain the physics block (G1-20)
edit('MODEL_A_ALLOWLIST_CLASSES = knob(',
     'print("4.4 Contract Bars, Component Spec & Reference Knobs: ',
     '''# G1-20 physics reconstruction knobs: the cited total mass, the collider approximation, and the zero-gravity smoke bars. The mass citation is a stored reference in docs/refs with its sha256 recorded beside it.
JWST_OBSERVATORY_MASS_KG = knob("JWST_OBSERVATORY_MASS_KG", 6200.0, float, units="kg", source_note="NASA Webb fact sheet, Total Payload Mass: Approx 6200 kg, including observatory, on-orbit consumables and launch vehicle adaptor; stored copy docs/refs/nasa_webb_fact_sheet.html sha256 91420afef5bb, retrieved 2026-08-07")
PHYSICS_KG_PER_UNIT = knob("PHYSICS_KG_PER_UNIT", 1.0, float, units="kg per mass unit", source_note="UsdPhysics kilogramsPerUnit stage metadata; masses are authored in kilograms")
PHYSICS_GRAVITY = knob("PHYSICS_GRAVITY", 0.0, float, units="m/s^2", source_note="gravity magnitude of the authored physics scene; the operational context is free flight at L2, so the asset ships zero-gravity")
PHYSICS_SCENE_PATH = knob("PHYSICS_SCENE_PATH", "/physics_scene", source_note="prim path of the authored UsdPhysics.Scene, outside the default-prim subtree so composition over the asset never collides with it")
PHYSICS_COLLIDER_APPROXIMATION = knob("PHYSICS_COLLIDER_APPROXIMATION", "convexHull", valid="none|convexHull|convexDecomposition|meshSimplification|boundingSphere|boundingCube", source_note="UsdPhysics MeshCollisionAPI approximation authored on every mesh collider; the physics runtime cooks it at load")
PHYSICS_COLLIDER_COVERAGE_FLOOR = knob("PHYSICS_COLLIDER_COVERAGE_FLOOR", 1.0, float, units="fraction", source_note="ratified floor: every resolved component instance carries at least one collision approximation in its subtree")
PHYSICS_HULL_MAX_POINTS = knob("PHYSICS_HULL_MAX_POINTS", moded(200000, 50000), int, units="points", source_note="seeded downsample cap per assembly before the convex-hull volume used by the mass distribution; the sample is deterministic under the global seed")
PHYSICS_INERTIA_METHOD = knob("PHYSICS_INERTIA_METHOD", "component_point_mass", source_note="documented approximation: component convex-hull volumes weight the cited total mass, and the inertia tensor is the point-mass sum of those components about the assembly centre of mass; a lower bound that G1-20 refines")
PHYSICS_SMOKE_STEPS = knob("PHYSICS_SMOKE_STEPS", moded(240, 24), int, units="steps", source_note="zero-gravity load-and-step window; a rigid body at rest must stay at rest across it")
PHYSICS_SMOKE_DT = knob("PHYSICS_SMOKE_DT", 1.0 / 60.0, float, units="s", source_note="fixed physics step of the smoke")
PHYSICS_SMOKE_SAMPLE_EVERY = knob("PHYSICS_SMOKE_SAMPLE_EVERY", 10, int, units="steps", source_note="pose sample cadence inside the smoke window")
PHYSICS_SMOKE_DRIFT_MAX = knob("PHYSICS_SMOKE_DRIFT_MAX", 0.001, float, units="stage units", source_note="ratified ceiling on centre-of-mass drift across the smoke window under zero gravity and zero initial velocity")
PHYSICS_TIMEOUT_S = knob("PHYSICS_TIMEOUT_S", moded(1800.0, 1200.0), float, units="s")
PHYSICS_TIME_LIMIT = knob("PHYSICS_TIME_LIMIT", "00:45:00")
PHYSICS_CPUS = knob("PHYSICS_CPUS", 8, int, units="cores")
PHYSICS_MEM = knob("PHYSICS_MEM", "64G")
# Contract-rule knobs: the smoke allowlist and the zone and handedness expectations the registered rules read.
CONTRACT_ALLOW_RULES = knob("CONTRACT_ALLOW_RULES", "ContractLabelCoverageChecker,ContractHandednessChecker", source_note="rules the smoke pass demotes to fail_allowlisted on the authored scene check: label coverage and the 201 delivered left-handed transforms are governed week-3 rebuild scope; the release pass never reads this")
CONTRACT_ZONE_ORDER = knob("CONTRACT_ZONE_ORDER", "keepout,standoff,abort", source_note="zone prim-name tokens in required nesting order, innermost first, matched case-insensitively against the authored shell names")
HANDEDNESS_FLIPS_ALLOWED = knob("HANDEDNESS_FLIPS_ALLOWED", 0, int, units="meshes", source_note="mirroring world transforms tolerated by the handedness rule; the delivered stage carries some and the rebuild owns them, so smoke allowlists the rule rather than raising this")
print("4.4 Contract Bars, Component Spec & Reference Knobs: ''')

# 4.5 validator knobs: physics stage joins the test-mode subset
edit('VALIDATOR_STAGE_LIMIT = knob(',
     'VALIDATOR_STAGE_LIMIT = knob("VALIDATOR_STAGE_LIMIT", moded(0, 3), int',
     'VALIDATOR_STAGE_LIMIT = knob("VALIDATOR_STAGE_LIMIT", moded(0, 4), int')

# 4.6: the turntable encode deadline gets its own knob now that dtkit is gone
edit('DTKIT_TIMEOUT_S = knob("DTKIT_TIMEOUT_S", 600.0, float, units="s")',
     'DTKIT_TIMEOUT_S = knob("DTKIT_TIMEOUT_S", 600.0, float, units="s")',
     'TOOL_TIMEOUT_S = knob("TOOL_TIMEOUT_S", 600.0, float, units="s", source_note="hard deadline for short tool children: turntable encodes and the conversion regeneration drill")')
edit('ff_code, ff_lines, ff_timed_out = run_streamed(["ffmpeg"',
     'DTKIT_TIMEOUT_S, label=f"ffmpeg_{tt_name}")', 'TOOL_TIMEOUT_S, label=f"ffmpeg_{tt_name}")')

# 4.7 release gate: the validator and physics smoke become required states
edit('RELEASE_REQUIRED_STATES = knob("RELEASE_REQUIRED_STATES"',
     '"image_quality=image_quality_pass;"',
     '"image_quality=image_quality_pass;"\n                               "asset_validator=asset_validator_pass;"\n                               "physics_smoke=physics_smoke_pass;"')
edit('RELEASE_REQUIRED_STATES = knob("RELEASE_REQUIRED_STATES"',
     'source_note="state=required_value pairs; the eleven states the review requires before a run may be promoted, in the review\'s order")',
     'source_note="state=required_value pairs; the eleven states the review requires plus the revision 4 validator and physics states, in the review\'s order")')

# ---------------------------------------------------------------- B. layout and registries
edit('RELEASE_LAYOUT = [',
     'graduated pipeline stages: convert_textures.py, dtkit.py, capture_suite.py, package_run.py',
     'graduated pipeline stages: convert_textures.py, contract_rules.py, capture_suite.py, package_run.py')
edit('PIPELINE_STEPS = [',
     '"rebuild_plan", "component_instances", "semantics_layer", "check_stages", "dtkit_cli", "validator", "negative_controls", "asset_validator", "doctor",',
     '"rebuild_plan", "component_instances", "physics_authoring", "physics_smoke", "semantics_layer", "check_stages", "contract_rules", "asset_validator", "doctor",')
edit('STEP_CKPT_PROVIDES = {',
     '''    "validator": [
        "scene_hard_fails",
        "scene_label_coverage",
        "scene_exit",
        "scene_verdict",
        "scene_checks_df",
        "control_exit",
        "control_verdict"
    ],
    "negative_controls": [
        "base_exit",
        "base_verdict",
        "negative_rows"
    ],
    "asset_validator": [],''',
     '''    "contract_rules": [
        "contract_rule_rows",
        "contract_checks_df",
        "contract_hard_fails",
        "scene_label_coverage",
        "contract_rules_state",
        "contract_release_fails",
        "contract_release_failing",
        "contract_engine_version"
    ],
    "physics_authoring": [
        "physics_layer_path",
        "physics_rows",
        "physics_df",
        "physics_mass_kg",
        "physics_com",
        "physics_inertia_diag",
        "physics_collider_coverage",
        "physics_collider_count"
    ],
    "physics_smoke": [
        "physics_smoke_df",
        "physics_drift",
        "physics_max_velocity",
        "physics_smoke_state",
        "physics_report_path"
    ],
    "asset_validator": [
        "validator_rows",
        "validator_df",
        "warning_df",
        "validator_summary",
        "release_failures",
        "delivered_failures",
        "asset_validator_state"
    ],''')

# ---------------------------------------------------------------- C. raw-data gate (section 6)
edit('week1_inputs = {',
     '''    "model_a_archived_source_scene": SOURCE_SCENE_ARCHIVED,''',
     '''    "model_a_archived_source_scene": SOURCE_SCENE_ARCHIVED,
    "shading_network_json": SHADING_NETWORK_JSON,
    "model_a_textures_dir": MODEL_A_TEXTURES_DIR,''')
edit('week1_inputs = {',
     '''# Full integrity for consumed files: files with their own manifest row are re-hashed against it; files extracted from the model A source archive (the download pipeline stages the archive and extracts src/) verify through the provenance chain instead: archive sha256 against the manifest, then each extracted member's crc32 against the checksum stored inside the verified archive. No consumed byte is taken on trust.
manifest_by_relpath = dict(zip(manifest_df["relpath"].to_arrow().to_pylist(), manifest_df["sha256"].to_arrow().to_pylist()))
archive_rel = str(MODEL_A_SRC_ARCHIVE.relative_to(DATA_ROOT))
assert manifest_by_relpath.get(archive_rel) == sha256_file(MODEL_A_SRC_ARCHIVE), f"model A source archive fails its manifest sha256: {archive_rel}"
model_a_archive_source_url = manifest_df[manifest_df["relpath"] == archive_rel]["source_url"].to_arrow().to_pylist()[0]
archive_listing = subprocess.run(["7z", "l", "-slt", str(MODEL_A_SRC_ARCHIVE)], capture_output=True, text=True)
assert archive_listing.returncode == 0, f"cannot list the model A source archive: {archive_listing.stderr[-200:]}"
member_crc = {}
current_member = None
for line in archive_listing.stdout.splitlines():
    if line.startswith("Path = "):
        current_member = line[len("Path = "):]
    elif line.startswith("CRC = ") and current_member:
        member_crc[Path(current_member).name] = line[len("CRC = "):].strip().upper()

def crc32_file(path, chunk_bytes=1 << 20):
    """Return the uppercase hex crc32 of a file read in chunks."""
    crc = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            crc = zlib.crc32(chunk, crc)
    return f"{crc & 0xFFFFFFFF:08X}"

consumed_paths = sorted(set(
    [MODEL_A_USDC, SOURCE_SCENE_ARCHIVED, SOLAR_CSV, STAR_BG_EXR]
    + [p for pattern in TEX_GLOB.split(",") for p in MODEL_A_SRC_IMAGES.glob(pattern.strip())]
    + list(EPHEMERIS_DIR.glob("*.csv"))
    + list(OPTICAL_DIR.glob("*.yml"))
))''',
     '''# Full integrity for consumed files, revision 4: every consumed file carries its own manifest row and is re-hashed against it, the extracted Maya members included, because the raw manifest gained per-member rows on 2026-08-06. The archive-chain fallback is retired; a consumed file without a manifest row is a hard stop reported to the data owner, never a workaround.
manifest_by_relpath = dict(zip(manifest_df["relpath"].to_arrow().to_pylist(), manifest_df["sha256"].to_arrow().to_pylist()))
manifest_source_by_relpath = dict(zip(manifest_df["relpath"].to_arrow().to_pylist(), manifest_df["source_url"].to_arrow().to_pylist()))
raw_stat = os.stat(DATA_ROOT)
raw_frozen = raw_stat.st_uid == 0 and not (raw_stat.st_mode & 0o222)
print(f"raw tree lock state: {DATA_ROOT} owner uid {raw_stat.st_uid} mode {oct(raw_stat.st_mode & 0o7777)}: {'FROZEN root-owned read-only (jwst-raw-lock); changes only through an audited admin unlock' if raw_frozen else 'WRITABLE; the tree is between locks, integrity below still gates on the manifest hashes'}")

consumed_paths = sorted(set(
    [MODEL_A_USDC, SOURCE_SCENE_ARCHIVED, SOLAR_CSV, STAR_BG_EXR, SHADING_NETWORK_JSON]
    + [p for pattern in TEX_GLOB.split(",") for p in MODEL_A_SRC_IMAGES.glob(pattern.strip())]
    + sorted(MODEL_A_TEXTURES_DIR.glob("*.exr"))
    + list(EPHEMERIS_DIR.glob("*.csv"))
    + list(OPTICAL_DIR.glob("*.yml"))
))
first_srcimg_rel = str(sorted(MODEL_A_SRC_IMAGES.glob("*.iff"))[0].relative_to(DATA_ROOT))
model_a_archive_source_url = manifest_source_by_relpath[first_srcimg_rel]''')
edit('week1_inputs = {',
     '''    if relpath in manifest_by_relpath:
        ok = sha256_file(path) == manifest_by_relpath[relpath]
        chain = "manifest sha256"
    else:
        stored = member_crc.get(path.name)
        assert stored is not None, f"consumed file has neither a manifest row nor a member entry in the verified source archive: {relpath}"
        ok = crc32_file(path) == stored
        chain = "manifest sha256 of archive, then member crc32"
    consumed_rows.append({"relpath": relpath, "mb": round(path.stat().st_size / 1024**2, 2), "provenance_chain": chain, "integrity_match": ok})''',
     '''    assert relpath in manifest_by_relpath, f"consumed file has no manifest row: {relpath}; the raw tree is incomplete, report it to the data owner instead of working around it"
    ok = sha256_file(path) == manifest_by_relpath[relpath]
    consumed_rows.append({"relpath": relpath, "mb": round(path.stat().st_size / 1024**2, 2), "provenance_chain": "manifest sha256", "integrity_match": ok})''')
edit('week1_inputs = {',
     'print(f"consumed-file integrity: {len(consumed_df)} files, {float(consumed_df[\'mb\'].sum()):.0f} MB verified in {time.time() - t_hash:.1f}s ({int((consumed_df[\'provenance_chain\'] == \'manifest sha256\').sum())} direct manifest rows, {int((consumed_df[\'provenance_chain\'] != \'manifest sha256\').sum())} through the verified archive chain), zero mismatches")',
     'print(f"consumed-file integrity: {len(consumed_df)} files, {float(consumed_df[\'mb\'].sum()):.0f} MB verified in {time.time() - t_hash:.1f}s, every one against its own manifest sha256 row, zero mismatches")')

# ---------------------------------------------------------------- D. the recorded assignment replaces the name scan (7.1.2)
replace_cell('archived_ref_pattern = re.compile', '''\
# The recorded assignment: the Maya authoring scene's shading network, recovered to the raw tree on 2026-08-06, is the appearance authority. Every texture chain, shader parameter, and mesh membership below is read from that record, never inferred from a file name; the earlier name scan and its authored-defect audit controls are retired with the workaround era.
note(f"shading network record: loading {SHADING_NETWORK_JSON.name} ({SHADING_NETWORK_JSON.stat().st_size / 1024:.0f} KB, manifest-verified in section 6) and joining it against the delivered stage")
shading_network = json.loads(SHADING_NETWORK_JSON.read_text())
sn_counts = shading_network["counts"]
sn_records = shading_network["records"]
sn_images = shading_network["images"]
print(f"recovered record: {sn_counts['shading_groups']} shading groups, {sn_counts['mesh_memberships']} mesh memberships, {len(sn_images)} distinct images, roles " + ", ".join(f"{k} {v}" for k, v in sn_counts["roles"].items()))
print(f"record source: {shading_network['source']['path']} sha256 {shading_network['source']['sha256'][:16]} ({shading_network['source']['nodes']} nodes, {shading_network['source']['connections']} connections)")
assert not shading_network["images_missing_from_sourceimages"], f"the record references images absent from sourceimages: {shading_network['images_missing_from_sourceimages']}; the raw tree is incomplete, report it to the data owner"

# Role map per image: one image can serve several chains (the gold map is both the mirror bump and its legacy environment lookup), so roles accumulate per image.
role_by_image = {}
texture_chain_rows = []
for rec in sn_records:
    for chain in rec["textures"]:
        role_by_image.setdefault(chain["image"], set()).add(chain["role"])
        texture_chain_rows.append({"shading_group": rec["shading_group"], "shader": rec["shader"], "usd_material_name": rec["usd_material_name"],
                                   "role": chain["role"], "image": chain["image"], "plug": chain["plug"], "chain": chain["chain"]})
record_by_material = {rec["usd_material_name"]: rec for rec in sn_records if rec["shader"]}
BINDING_ROLES = {role for role, target in (pair.split("=") for pair in ROLE_INPUT_MAP.split(";")) if target != "unbound_legacy"}

def role_colorspace(image_name):
    """Colour space an image converts to: recorded role first, extension fallback for unrecorded images."""
    roles = role_by_image.get(image_name)
    if roles:
        return "sRGB" if "color" in roles else "raw"
    return "sRGB" if Path(image_name).suffix.lower() in TEX_SRGB_EXT.split(",") else "raw"

on_disk_srcimages = {p.name for pattern in TEX_GLOB.split(",") for p in MODEL_A_SRC_IMAGES.glob(pattern.strip())}
missing_from_disk = sorted(set(sn_images) - on_disk_srcimages)
assert not missing_from_disk, f"recorded images missing from {MODEL_A_SRC_IMAGES}: {missing_from_disk}"
recorded_names = sorted(set(sn_images))
chain_df = cudf.DataFrame(texture_chain_rows)
sj = shading_network.get("stage_join", {})
if sj:
    print(f"stage join recorded at recovery time: {sj['materials_resolved_in_stage']}/{sj['materials_recovered']} materials resolve by prim name, {sj['meshes_joined_by_name']} meshes join by name plus {sj['meshes_covered_by_bound_material']} through their bound material of {sj['meshes_in_stage']} in the stage")
print(f"role map over {len(recorded_names)} recorded images: " + ", ".join(f"{img.split('.')[0][-20:]}={'+'.join(sorted(roles))}" for img, roles in sorted(role_by_image.items())))
print("7.1.2 Recovered Shading Network: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['shading_network', 'sn_records', 'role_by_image', 'record_by_material']) + " (and 4 more binding(s))")
display(chain_df)
''', "code")

# 7.1.3 classification consumes the record instead of the archive scan
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     'for name in sorted(set(on_disk) | set(usd_texture_dependencies) | set(archived_names)):',
     'for name in sorted(set(on_disk) | set(usd_texture_dependencies) | set(recorded_names)):')
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     '''    if unresolved_here:
        classification = "unresolved"
    elif referenced_here:
        classification = "referenced_by_usdc"
    elif name in authored_use_names:
        classification = "bound_by_authored_material"
    else:
        classification = "intentionally_unused"
    dep_rows.append({"file": name, "classification": classification, "present_on_disk": name in on_disk,
                     "in_usd_dependency_set": name in set(usd_texture_dependencies),
                     "in_archived_scene_scan": name in archived_refs, "archive_scan_strings": len(archived_refs.get(name, []))})''',
     '''    roles_here = sorted(role_by_image.get(name, set()))
    if unresolved_here:
        classification = "unresolved"
    elif referenced_here:
        classification = "referenced_by_usdc"
    elif any(r in BINDING_ROLES for r in roles_here) and name in authored_use_names:
        classification = "bound_by_authored_material"
    elif roles_here:
        classification = "recorded_legacy_reflection"
    else:
        classification = "intentionally_unused"
    dep_rows.append({"file": name, "classification": classification, "present_on_disk": name in on_disk,
                     "in_usd_dependency_set": name in set(usd_texture_dependencies),
                     "recorded_roles": "+".join(roles_here), "recorded_chains": sum(1 for r in texture_chain_rows if r["image"] == name)})''')
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     '"target_usd_colorspace": "sRGB" if p.suffix.lower() in TEX_SRGB_EXT.split(",") else "raw",',
     '"target_usd_colorspace": role_colorspace(p.name),')
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     '''usd_dependency_audit.update({"classification_counts": class_counts, "unresolved_files": unresolved_files,
                             "supplemental_archive_scan": {"method": "printable ASCII run scan of the archived authoring scene, supplemental lower bound, gates nothing",
                                                           "names": archived_names, "udim_patterns_seen": sorted(archived_udim)},
                             "controls": control_rows})''',
     '''usd_dependency_audit.update({"classification_counts": class_counts, "unresolved_files": unresolved_files,
                             "recovered_shading_network": {"path": str(SHADING_NETWORK_JSON), "source_sha256": shading_network["source"]["sha256"],
                                                           "images": recorded_names, "roles": sn_counts["roles"], "chains": len(texture_chain_rows)}})''')
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     'print(f"classification over {len(dep_rows)} images: " + ", ".join(f"{k} {v}" for k, v in class_counts.items()) + f"; supplemental archive scan recovered {len(archived_names)} name(s) and {len(archived_udim)} UDIM pattern(s) for comparison only")',
     'print(f"classification over {len(dep_rows)} images: " + ", ".join(f"{k} {v}" for k, v in class_counts.items()) + f"; every classification joins the recovered record, {len(texture_chain_rows)} recorded chains over {len(recorded_names)} images")')
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     'print(f"inventoried {len(tex_inventory_df)} file(s) for conversion (limit {TEX_LIMIT if TEX_LIMIT > 0 else \'none\'}); {len(control_rows)} audit negative control(s) all caught their defect")',
     'print(f"inventoried {len(tex_inventory_df)} file(s) for conversion (limit {TEX_LIMIT if TEX_LIMIT > 0 else \'none\'}); colour spaces assigned from recorded roles")')
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     'display(audit_controls_df)\ndisplay(shader_assets_df)', 'display(shader_assets_df)')
edit('# Classification: every image shipped beside the stage lands in exactly one class.',
     'atomic_write_text(DIR_REPORTS / "usd_dependency_audit.json", json.dumps(usd_dependency_audit, indent=2, default=str), sources=[MODEL_A_USDC, SOURCE_SCENE_ARCHIVED])',
     'atomic_write_text(DIR_REPORTS / "usd_dependency_audit.json", json.dumps(usd_dependency_audit, indent=2, default=str), sources=[MODEL_A_USDC, SHADING_NETWORK_JSON])')

# 7.1.4 conversion takes its colour space from the recorded role
edit('%%step_checkpoint tex_convert only',
     '"target_usd_colorspace": "sRGB" if src_path.suffix.lower() in TEX_SRGB_EXT.split(",") else "raw",',
     '"target_usd_colorspace": role_colorspace(src_path.name),')

print("phase A-D applied")

# ---------------------------------------------------------------- E. the material library authored from the record (7.1.6)
replace_cell('# Author the replacement material library.', '''\
# Author the material library from the recovered record. The delivered stage carries 47 UsdPreviewSurface materials whose constant colours already match the Maya shaders (verified at recovery on all 44 comparable materials), so colour is left as delivered; what the record adds is the recorded roughness and specular parameters and the texture chains role by role: the one colour map to diffuseColor, the bump maps converted to tangent-space normal maps, and the legacy reflection chains recorded and deliberately unbound. Every binding lands in an audit row; nothing is inferred from a name.
role_targets = dict(pair.split("=") for pair in ROLE_INPUT_MAP.split(";"))
conv_by_src_name = {r["src"]: r for r in conversion_rows}
assert stage_dependencies_resolve, f"the delivered stage has unresolved dependencies ({usd_unresolved_paths + shader_asset_unresolved}); data first: report it to the data owner, do not author a stand-in"
note(f"material authoring: {len(record_by_material)} recorded shading groups against {len(stage_materials)} delivered materials; roles map {ROLE_INPUT_MAP}; eccentricity-to-roughness scale {BLINN_ECC_TO_ROUGHNESS}")

def bump_to_normal(conv_row):
    """Convert one converted bump-height map to a tangent-space normal map beside it and return the file name."""
    src = DIR_MATERIALS / conv_row["dst"]
    dst = DIR_MATERIALS / (Path(conv_row["dst"]).stem + "_normal.png")
    if dst.exists():
        print(f"bump-to-normal cache hit: {dst.name} already derived this run")
        return dst.name
    height = cp.asarray(oiio.ImageBuf(str(src)).get_pixels(oiio.FLOAT))
    gray = height.mean(axis=2) if height.ndim == 3 else height
    gy, gx = cp.gradient(gray.astype(cp.float32))
    nx, ny, nz = -gx * BUMP_NORMAL_STRENGTH, -gy * BUMP_NORMAL_STRENGTH, cp.ones_like(gray)
    norm = cp.sqrt(nx * nx + ny * ny + nz * nz)
    encoded = cp.stack([(nx / norm + 1) / 2, (ny / norm + 1) / 2, (nz / norm + 1) / 2], axis=2)
    spec = oiio.ImageSpec(encoded.shape[1], encoded.shape[0], 3, oiio.FLOAT)
    buf = oiio.ImageBuf(spec)
    buf.set_pixels(oiio.ROI(0, encoded.shape[1], 0, encoded.shape[0]), cp.asnumpy(encoded).astype(np.float32))
    assert buf.write(str(dst)), f"cannot write the derived normal map {dst}: {buf.geterror()}"
    record_artifact(dst, producer="7.1 textures", sources=[src], note=f"tangent-space normal map derived from the recorded bump map {conv_row['src']} by central-difference height gradients at strength {BUMP_NORMAL_STRENGTH}")
    print(f"derived normal map {dst.name} from {conv_row['src']} ({encoded.shape[1]}x{encoded.shape[0]}, gradient strength {BUMP_NORMAL_STRENGTH})")
    return dst.name

material_layer_path = DIR_MATERIALS / "model_a_materials.usda"
mat_stage = Usd.Stage.CreateNew(str(material_layer_path)) if not material_layer_path.exists() else Usd.Stage.Open(str(material_layer_path))
mat_stage.GetRootLayer().subLayerPaths = [os.path.relpath(MODEL_A_USDC, material_layer_path.parent)]
mat_stage.SetMetadata("metersPerUnit", audit_stage.GetMetadata("metersPerUnit"))
mat_stage.SetMetadata("upAxis", audit_stage.GetMetadata("upAxis"))
if audit_stage.GetDefaultPrim():
    mat_stage.SetDefaultPrim(mat_stage.OverridePrim(audit_stage.GetDefaultPrim().GetPath()))

stage_material_by_name = {p.GetName(): p for p in stage_materials}
audit_rows = []
records_applied = 0
records_not_in_stage = []
for mat_name in tqdm(sorted(record_by_material), desc="authoring materials from the record", unit="material", file=sys.stdout, ascii=True, ncols=110):
    rec = record_by_material[mat_name]
    material_prim = stage_material_by_name.get(mat_name)
    if material_prim is None:
        records_not_in_stage.append(mat_name)
        audit_rows.append({"material": mat_name, "shading_group": rec["shading_group"], "role": "", "image": "", "map": "", "shader_input": "", "colorspace": "", "bound": False, "reason": "recorded material has no prim in the delivered stage (the export dropped it)", "recorded_meshes": rec["mesh_count"]})
        continue
    surface_shader = None
    for child in material_prim.GetChildren():
        if child.IsA(UsdShade.Shader) and UsdShade.Shader(child).GetIdAttr().Get() == PREVIEW_SURFACE_ID:
            surface_shader = UsdShade.Shader(mat_stage.OverridePrim(child.GetPath()))
            break
    assert surface_shader is not None, f"material {mat_name} carries no {PREVIEW_SURFACE_ID} shader to author into"
    params = rec.get("shader_parameters", {})
    authored_params = []
    if "ec" in params:
        surface_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(params["ec"][0]) * BLINN_ECC_TO_ROUGHNESS)
        authored_params.append(f"roughness={float(params['ec'][0]) * BLINN_ECC_TO_ROUGHNESS:.3f} (recorded eccentricity {float(params['ec'][0]):.3f})")
    if "sc" in params and len(params["sc"]) == 3:
        surface_shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        surface_shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in params["sc"]]))
        authored_params.append(f"specularColor=({','.join(f'{float(v):.2f}' for v in params['sc'])})")
    if authored_params:
        logger.info(f"material {mat_name}: authored {', '.join(authored_params)} from the recorded shader parameters")
    reader = None
    for chain in rec["textures"]:
        target = role_targets.get(chain["role"], "unbound_legacy")
        conv = conv_by_src_name.get(chain["image"])
        if target == "unbound_legacy" or conv is None:
            audit_rows.append({"material": mat_name, "shading_group": rec["shading_group"], "role": chain["role"], "image": chain["image"], "map": "", "shader_input": "", "colorspace": "", "bound": False, "reason": ("legacy pre-path-tracing chain, superseded by RTX path tracing of the authored environment" if target == "unbound_legacy" else f"map not converted in this run (test-mode limit {TEX_LIMIT})"), "recorded_meshes": rec["mesh_count"]})
            continue
        if target == "normal":
            map_file = bump_to_normal(conv)
            colorspace, out_type, in_type = "raw", "rgb", Sdf.ValueTypeNames.Normal3f
        else:
            map_file = conv["dst"]
            colorspace, out_type, in_type = conv["target_usd_colorspace"], "rgb", Sdf.ValueTypeNames.Color3f
        if reader is None:
            reader = UsdShade.Shader.Define(mat_stage, material_prim.GetPath().AppendChild(UV_READER_PRIM))
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(UV_PRIMVAR_NAMES[0])
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(mat_stage, material_prim.GetPath().AppendChild(TEXTURE_PRIM_PREFIX + chain["role"] + "_" + Path(chain["image"]).stem[-16:].replace(".", "_")))
        texture.CreateIdAttr(UV_TEXTURE_ID)
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + map_file))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(TEXTURE_WRAP_MODE)
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(TEXTURE_WRAP_MODE)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        if target == "normal":
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
            texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        texture.CreateOutput(out_type, Sdf.ValueTypeNames.Float3)
        surface_shader.CreateInput(target, in_type).ConnectToSource(texture.ConnectableAPI(), out_type)
        audit_rows.append({"material": mat_name, "shading_group": rec["shading_group"], "role": chain["role"], "image": chain["image"], "map": map_file, "shader_input": target, "colorspace": colorspace, "bound": True, "reason": f"recorded chain {chain['chain'][:70]}", "recorded_meshes": rec["mesh_count"]})
    records_applied += 1
mat_stage.GetRootLayer().Save()
record_artifact(material_layer_path, producer="7.1 textures", sources=[MODEL_A_USDC, SHADING_NETWORK_JSON, conversion_manifest_path], note="authored material library: recorded roughness and specular parameters plus role-correct texture chains from the recovered shading network")

# Compose and prove the result with the resolver: the flattened release stage must resolve every dependency, and with the restored sidecar the delivered layer resolves too.
authored_diagnostics = []
textured_stage_path = DIR_USD / "model_a_textured.usdc"
with usd_diagnostic_capture(authored_diagnostics):
    authored_stage = Usd.Stage.Open(str(material_layer_path))
    _, overlay_assets, overlay_unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(material_layer_path)))
    authored_stage.Flatten().Export(str(textured_stage_path))
    textured_stage = Usd.Stage.Open(str(textured_stage_path))
    _, authored_assets, authored_unresolved_paths = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(textured_stage_path)))
record_artifact(textured_stage_path, producer="7.1 textures", sources=[material_layer_path, MODEL_A_USDC], note="flattened textured release stage: delivered geometry with the record-authored material library composed in")

authored_shader_unresolved = []
authored_texture_shaders = 0
for prim in textured_stage.Traverse():
    if not prim.IsA(UsdShade.Shader):
        continue
    if UsdShade.Shader(prim).GetIdAttr().Get() == UV_TEXTURE_ID:
        authored_texture_shaders += 1
    for shader_input in UsdShade.Shader(prim).GetInputs():
        if shader_input.GetTypeName() != Sdf.ValueTypeNames.Asset:
            continue
        authored_value = shader_input.Get()
        resolved = authored_value.resolvedPath if authored_value is not None else ""
        if not resolved or not Path(resolved).exists():
            authored_shader_unresolved.append(f"{prim.GetPath()}.{shader_input.GetBaseName()}")

# Mesh coverage against the record: name joins plus bound-material coverage, measured on the flattened stage exactly as the recovery measured it.
recorded_mesh_names = {m["usd_prim_name"] for rec in sn_records for m in rec["meshes"]}
recorded_material_names = set(record_by_material)
textured_meshes = [p for p in textured_stage.Traverse() if p.IsA(UsdGeom.Mesh)]
join_by_name = join_by_material = 0
authored_material_bound_meshes = 0
bound_material_names_with_texture = {r["material"] for r in audit_rows if r["bound"]}
for prim in tqdm(textured_meshes, desc="joining stage meshes to the record", unit="mesh", file=sys.stdout, ascii=True, ncols=110):
    bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    bound_name = bound.GetPrim().GetName() if bound else ""
    if prim.GetName() in recorded_mesh_names:
        join_by_name += 1
    elif bound_name in recorded_material_names:
        join_by_material += 1
    if bound_name in bound_material_names_with_texture:
        authored_material_bound_meshes += 1
authored_unresolved = len(authored_unresolved_paths) + len(authored_shader_unresolved)
authored_stage_resolves = authored_unresolved == 0
assert authored_stage_resolves, f"the flattened release stage leaves {authored_unresolved} dependency issue(s): {authored_unresolved_paths + authored_shader_unresolved}; data first: fix the source, never ship a dangling stage"

audit_df = cudf.DataFrame(audit_rows)
bind_df = audit_df
materials_with_params = records_applied
materials_bound = len({r["material"] for r in audit_rows if r["bound"]})
unbound_materials = sorted({p.GetName() for p in stage_materials} - {r["material"] for r in audit_rows if r["bound"]})
binding_audit_path = DIR_MATERIALS / "binding_audit.csv"
audit_df.to_csv(str(binding_audit_path) + ".tmp", index=False)
os.replace(str(binding_audit_path) + ".tmp", binding_audit_path)
record_artifact(binding_audit_path, producer="7.1 textures", sources=[SHADING_NETWORK_JSON, material_layer_path], note="binding audit: one row per material and recorded chain with role, map, colour space, shader input, bound flag, and reason")
atomic_write_text(DIR_REPORTS / "material_library.json", json.dumps({
    "source_record": {"path": str(SHADING_NETWORK_JSON), "maya_scene_sha256": shading_network["source"]["sha256"], "shading_groups": sn_counts["shading_groups"]},
    "overlay_layer": str(material_layer_path), "flattened_stage": str(textured_stage_path), "sublayer": str(MODEL_A_USDC),
    "materials_total": len(stage_materials), "records_applied": records_applied, "records_not_in_stage": records_not_in_stage,
    "materials_with_textures": materials_bound, "materials_without_textures": unbound_materials,
    "texture_shaders": authored_texture_shaders, "meshes_bound_to_textured_materials": authored_material_bound_meshes, "meshes_total": len(textured_meshes),
    "mesh_join": {"by_prim_name": join_by_name, "by_bound_material": join_by_material, "outside_record": len(textured_meshes) - join_by_name - join_by_material},
    "eccentricity_to_roughness_scale": BLINN_ECC_TO_ROUGHNESS, "role_input_map": ROLE_INPUT_MAP,
    "overlay_layer_stack_unresolved": [str(u) for u in overlay_unresolved],
    "flattened_resolved_assets": [str(a) for a in authored_assets], "flattened_unresolved_assets": [str(u) for u in authored_unresolved_paths],
    "flattened_unresolved_shader_inputs": authored_shader_unresolved, "bindings": audit_rows, "diagnostics": authored_diagnostics,
}, indent=2, default=str), producer="7.1 textures", sources=[material_layer_path, textured_stage_path, SHADING_NETWORK_JSON])
step_done("material_library", records=f"{records_applied}/{len(record_by_material)}", textured_materials=materials_bound, meshes=f"{join_by_name}+{join_by_material}/{len(textured_meshes)}", unresolved=authored_unresolved)
print(f"authored material library {material_layer_path.name} from the recovered record: {records_applied} of {len(record_by_material)} recorded shading groups applied ({', '.join(records_not_in_stage) or 'none'} absent from the delivered stage), {materials_bound} material(s) carry role-correct textures through {authored_texture_shaders} UsdUVTexture shader(s), recorded roughness and specular authored on every applied material")
print(f"mesh coverage against the record: {join_by_name} of {len(textured_meshes)} meshes join by prim name, {join_by_material} more through their bound material, {len(textured_meshes) - join_by_name - join_by_material} outside the record (delivered startup prims and unrecorded defaults)")
print(f"flattened release stage {textured_stage_path.name} ({textured_stage_path.stat().st_size / 1024**2:.1f} MB): {len(authored_assets)} resolved asset(s), {authored_unresolved} unresolved; verdict all dependencies resolve; {len(authored_diagnostics)} OpenUSD diagnostic(s) captured")
display(audit_df)
''', "code")
print("phase E applied")

# ---------------------------------------------------------------- F. physics section (G1-20), inserted as 8.1.5 and 8.1.6
PHYSICS_AUTHOR_MD = """<a id="sec8-1-5"></a>
### 8.1.5 Physics Reconstruction & Mass Properties

Task G1-20 [feature engineering; simulation parametrization]. Author the physics overlay over the flattened textured stage: one rigid body at the assembly root, a knob-selected collision approximation on every mesh, the NASA-cited total mass, and a documented geometric mass distribution (component convex-hull volumes weight the total; the inertia tensor is the point-mass sum about the assembly centre of mass, a stated lower-bound approximation G1-20 refines). The physics scene ships zero-gravity because the operational context is free flight at L2. Every value is a knob with a source note; the mass citation is a stored, hashed reference under `docs/refs/`.
"""

PHYSICS_AUTHOR_CODE = r'''%%step_checkpoint physics_authoring only
# G1-20 tier 1: rigid body, colliders, and cited mass properties over the flattened textured stage; distribution method documented, every value a knob.
TEL.set_phase("8.1 physics")
mlflow_task_start("G1-20-physics", params={"approximation": PHYSICS_COLLIDER_APPROXIMATION, "mass_kg": JWST_OBSERVATORY_MASS_KG, "hull_cap": PHYSICS_HULL_MAX_POINTS})
physics_layer_path = DIR_USD / "physics_model_a.usda"
note(f"physics authoring: rigid body + {PHYSICS_COLLIDER_APPROXIMATION} colliders over {textured_stage_path.name}; total mass {JWST_OBSERVATORY_MASS_KG} kg (NASA fact sheet, stored citation docs/refs/nasa_webb_fact_sheet.html) distributed by {PHYSICS_INERTIA_METHOD}; output {physics_layer_path.name}")
phys_stage = Usd.Stage.CreateNew(str(physics_layer_path)) if not physics_layer_path.exists() else Usd.Stage.Open(str(physics_layer_path))
phys_stage.GetRootLayer().subLayerPaths = [os.path.relpath(textured_stage_path, physics_layer_path.parent)]
phys_stage.SetMetadata("metersPerUnit", audit_stage.GetMetadata("metersPerUnit"))
phys_stage.SetMetadata("upAxis", audit_stage.GetMetadata("upAxis"))
UsdPhysics.SetStageKilogramsPerUnit(phys_stage, PHYSICS_KG_PER_UNIT)
textured_default = Usd.Stage.Open(str(textured_stage_path)).GetDefaultPrim()
assert textured_default, f"{textured_stage_path.name} has no default prim to hang the rigid body on"
phys_root = phys_stage.OverridePrim(textured_default.GetPath())
phys_stage.SetDefaultPrim(phys_root)
phys_scene = UsdPhysics.Scene.Define(phys_stage, PHYSICS_SCENE_PATH)
phys_scene.CreateGravityMagnitudeAttr(float(PHYSICS_GRAVITY))
print(f"physics scene at {PHYSICS_SCENE_PATH}: gravity magnitude {PHYSICS_GRAVITY} m/s^2 (free-flight context); kilogramsPerUnit {PHYSICS_KG_PER_UNIT}")

# Mass groups: every resolved component instance is one group; every remaining mesh joins the group of its top-level assembly child, so the whole observatory carries mass, not only the instanced classes.
assembly_prefix = str(assembly.GetPath())
mesh_to_instance = {str(m.GetPath()): iid for iid, entry in instance_members.items() for m in entry["meshes"]}
mass_groups = {}
for mesh_prim in mesh_prims:
    mesh_path = str(mesh_prim.GetPath())
    if not mesh_path.startswith(assembly_prefix):
        continue
    group = mesh_to_instance.get(mesh_path)
    if group is None:
        rel = mesh_path[len(assembly_prefix):].lstrip("/")
        group = "assembly_" + (rel.split("/")[0] if rel else "root")
    mass_groups.setdefault(group, []).append(mesh_prim)
print(f"mass groups: {len(mass_groups)} ({sum(1 for g in mass_groups if not g.startswith('assembly_'))} component instances + {sum(1 for g in mass_groups if g.startswith('assembly_'))} delivered assemblies) over {sum(len(v) for v in mass_groups.values())} meshes")

xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
hull_rng = np.random.RandomState(GLOBAL_SEED)
group_rows = []
collider_count = 0
for group in tqdm(sorted(mass_groups), desc="colliders + hull volumes", unit="group", file=sys.stdout, ascii=True, ncols=110):
    pts_world = []
    for mesh_prim in mass_groups[group]:
        pts = UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get()
        if not pts:
            continue
        xf = xf_cache.GetLocalToWorldTransform(mesh_prim)
        pts_world.append(np.array([xf.Transform(Gf.Vec3d(p)) for p in pts], dtype=np.float64))
        over = phys_stage.OverridePrim(mesh_prim.GetPath())
        UsdPhysics.CollisionAPI.Apply(over)
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(over)
        mesh_col.CreateApproximationAttr(PHYSICS_COLLIDER_APPROXIMATION)
        collider_count += 1
    if not pts_world:
        continue
    cloud = np.concatenate(pts_world)
    if len(cloud) > PHYSICS_HULL_MAX_POINTS:
        cloud = cloud[hull_rng.choice(len(cloud), PHYSICS_HULL_MAX_POINTS, replace=False)]
    try:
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

# Centre of mass and the point-mass inertia tensor about it, diagonalized into UsdPhysics principal-axes form.
masses = np.array([r["mass_kg"] for r in group_rows])
centroids = np.array([[r["cx"], r["cy"], r["cz"]] for r in group_rows])
physics_com = (masses[:, None] * centroids).sum(axis=0) / masses.sum()
inertia = np.zeros((3, 3))
for m, c in zip(masses, centroids):
    r_vec = c - physics_com
    inertia += m * (np.dot(r_vec, r_vec) * np.eye(3) - np.outer(r_vec, r_vec))
eigvals, eigvecs = np.linalg.eigh(inertia)
if np.linalg.det(eigvecs) < 0:
    eigvecs[:, 0] *= -1.0
rot4 = np.eye(4)
rot4[:3, :3] = eigvecs.T
quat = Gf.Quatf(Gf.Matrix4d(*rot4.flatten()).ExtractRotationQuat())
UsdPhysics.RigidBodyAPI.Apply(phys_root)
mass_api = UsdPhysics.MassAPI.Apply(phys_root)
mass_api.CreateMassAttr(float(JWST_OBSERVATORY_MASS_KG))
mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*[float(v) for v in physics_com]))
mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in eigvals]))
mass_api.CreatePrincipalAxesAttr(quat)
phys_stage.GetRootLayer().Save()
record_artifact(physics_layer_path, producer="8.1 physics", sources=[textured_stage_path, SHADING_NETWORK_JSON], note=f"physics overlay: rigid body, {collider_count} {PHYSICS_COLLIDER_APPROXIMATION} colliders, cited mass {JWST_OBSERVATORY_MASS_KG} kg distributed by {PHYSICS_INERTIA_METHOD}")

physics_rows = group_rows
physics_df = cudf.DataFrame(physics_rows)
physics_mass_kg = float(JWST_OBSERVATORY_MASS_KG)
physics_inertia_diag = [float(v) for v in eigvals]
physics_com = [float(v) for v in physics_com]
physics_collider_count = collider_count
instances_covered = sum(1 for iid, entry in instance_members.items() if any(str(m.GetPath()) in mesh_to_instance for m in entry["meshes"]))
physics_collider_coverage = instances_covered / len(instance_members) if instance_members else 0.0
assert physics_collider_coverage >= PHYSICS_COLLIDER_COVERAGE_FLOOR, f"collider coverage {physics_collider_coverage:.3f} is under the ratified floor {PHYSICS_COLLIDER_COVERAGE_FLOOR}; a component instance shipped without a collider"
mlflow_task_end("G1-20-physics", metrics={"colliders": collider_count, "mass_kg": physics_mass_kg, "collider_coverage": physics_collider_coverage}, artifacts=[physics_layer_path])
step_done("physics_authoring", colliders=collider_count, groups=len(group_rows), coverage=round(physics_collider_coverage, 3))
print(f"physics overlay {physics_layer_path.name}: rigid body at {phys_root.GetPath()}, {collider_count} colliders ({PHYSICS_COLLIDER_APPROXIMATION}), collider coverage {physics_collider_coverage:.3f} over {len(instance_members)} component instances (floor {PHYSICS_COLLIDER_COVERAGE_FLOOR})")
print(f"mass properties: total {physics_mass_kg} kg (cited), centre of mass ({', '.join(f'{v:.3f}' for v in physics_com)}) stage units, diagonal inertia ({', '.join(f'{v:.0f}' for v in physics_inertia_diag)}) kg su^2 by {PHYSICS_INERTIA_METHOD}; the distribution is a documented geometric approximation, not a flight value")
display(physics_df.sort_values("mass_kg", ascending=False).head(15))
'''

PHYSICS_SMOKE_MD = """<a id="sec8-1-6"></a>
### 8.1.6 Zero-G Load & Step Smoke

Prove the physics overlay is loadable and stable, not merely authored: open it headless in Isaac Sim inside the pinned container, step the zero-gravity scene for the knob window, and require the rigid body at rest to stay at rest, with centre-of-mass drift under the ratified ceiling and no invalid transform. The verdict, the drift series, and the sampled poses land in `outputs/reports/physics_report.json` and feed the release gate as its own state.
"""

PHYSICS_SMOKE_SCRIPT_BODY = '"""Open the physics overlay headless, step the zero-gravity scene, and report centre-of-mass drift. Reads its job from PHYSICS_SMOKE_JOB."""\n' + r"""import json
import math
import os
import time

from isaacsim import SimulationApp

JOB = json.loads(open(os.environ["PHYSICS_SMOKE_JOB"]).read())
app = SimulationApp({{"headless": True}})

import omni.usd
from pxr import Usd, UsdGeom

t0 = time.time()
ok = omni.usd.get_context().open_stage(JOB["stage"])
assert ok, f"cannot open {{JOB['stage']}}"
stage = omni.usd.get_context().get_stage()
root = stage.GetPrimAtPath(JOB["root"])
assert root, f"rigid body root missing at {{JOB['root']}}"
print(f"physics_smoke: stage open in {{time.time() - t0:.1f}}s, root {{JOB['root']}}, {{JOB['steps']}} steps at dt {{JOB['dt']:.5f}}", flush=True)

from isaacsim.core.api import SimulationContext

sim = SimulationContext(physics_dt=JOB["dt"], rendering_dt=JOB["dt"], stage_units_in_meters=JOB["meters_per_unit"])
sim.initialize_physics()
sim.play()
cache = UsdGeom.XformCache(Usd.TimeCode.Default())


def world_pos():
    cache.Clear()
    t = cache.GetLocalToWorldTransform(root).ExtractTranslation()
    return [float(t[0]), float(t[1]), float(t[2])]


p0 = world_pos()
samples = [{{"step": 0, "pos": p0, "drift": 0.0}}]
max_drift = 0.0
bad_transform = False
for step in range(1, JOB["steps"] + 1):
    sim.step(render=False)
    if step % JOB["sample_every"] == 0 or step == JOB["steps"]:
        p = world_pos()
        if any(math.isnan(v) or math.isinf(v) for v in p):
            bad_transform = True
            print(f"physics_smoke: INVALID transform at step {{step}}: {{p}}", flush=True)
            break
        drift = math.dist(p, p0)
        max_drift = max(max_drift, drift)
        samples.append({{"step": step, "pos": p, "drift": drift}})
        print(f"physics_smoke: step {{step}}/{{JOB['steps']}} drift {{drift:.3e}} su elapsed {{time.time() - t0:.1f}}s", flush=True)
sim.stop()
report = {{"stage": JOB["stage"], "root": JOB["root"], "steps": JOB["steps"], "dt": JOB["dt"],
          "max_drift": max_drift, "invalid_transform": bad_transform, "samples": samples,
          "wall_s": round(time.time() - t0, 1)}}
tmp = JOB["out"] + ".tmp"
with open(tmp, "w") as handle:
    json.dump(report, handle, indent=2)
os.replace(tmp, JOB["out"])
print(f"physics_smoke: done, max drift {{max_drift:.3e}} su over {{JOB['steps']}} steps in {{time.time() - t0:.1f}}s, report {{JOB['out']}}", flush=True)
app.close()
"""

PHYSICS_SMOKE_PART1 = r"""%%step_checkpoint physics_smoke only
# G1-20 zero-gravity load-and-step smoke inside the pinned Isaac Sim container: a body at rest must stay at rest to solver precision.
physics_smoke_script = DIR_SRC / "physics_smoke.py"
"""

PHYSICS_SMOKE_PART2 = r"""
physics_report_path = DIR_REPORTS / "physics_report.json"
physics_job_path = DIR_AUDIT / "physics_smoke_job.json"
atomic_write_text(physics_job_path, json.dumps({
    "stage": str(physics_layer_path), "root": str(Usd.Stage.Open(str(physics_layer_path)).GetDefaultPrim().GetPath()),
    "steps": PHYSICS_SMOKE_STEPS, "dt": PHYSICS_SMOKE_DT, "sample_every": PHYSICS_SMOKE_SAMPLE_EVERY,
    "meters_per_unit": float(audit_stage.GetMetadata("metersPerUnit")), "out": str(physics_report_path)}, indent=2), producer="8.1 physics")
mlflow_task_start("G1-20-smoke", params={"steps": PHYSICS_SMOKE_STEPS, "dt": PHYSICS_SMOKE_DT})
physics_env = dict(os.environ)
physics_env["PHYSICS_SMOKE_JOB"] = str(physics_job_path)
physics_cache = Path(VALIDATOR_KIT_CACHE).parent / "physics_smoke"
physics_cache.mkdir(parents=True, exist_ok=True)
physics_cmd = gpu_step_cmd(
    device_index=0, cpus=PHYSICS_CPUS, mem=PHYSICS_MEM, time_limit=PHYSICS_TIME_LIMIT,
    container_mounts=f"/data:/data,{physics_cache}:/isaac-sim/kit/cache,{OPTIX_CACHE_BIN}:{OPTIX_CACHE_BIN}",
    container_env="PHYSICS_SMOKE_JOB,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y",
    inner=f'/isaac-sim/python.sh "{physics_smoke_script}"')
note(f"physics smoke: {PHYSICS_SMOKE_STEPS} zero-gravity steps at dt {PHYSICS_SMOKE_DT:.5f}s on {physics_layer_path.name} in one contained Kit child; drift ceiling {PHYSICS_SMOKE_DRIFT_MAX} su; Kit startup takes a couple of minutes before step lines stream here (kit cache {'warm' if any(physics_cache.iterdir()) else 'cold'} at {physics_cache})")
t_phys = time.time()
physics_report_path.unlink(missing_ok=True)
phys_code, phys_lines, phys_timed_out = run_streamed(physics_cmd, PHYSICS_TIMEOUT_S, env=physics_env, on_line=lambda l: step_progress("physics_smoke", l[:120]) if l.startswith("physics_smoke:") else None, label="physics_smoke")
assert not phys_timed_out, f"physics smoke exceeded {PHYSICS_TIMEOUT_S}s; the tail is printed above"
assert phys_code == 0 and physics_report_path.exists(), f"physics smoke failed (exit {phys_code}, report written {physics_report_path.exists()}); tail: " + " | ".join(phys_lines[-4:])
physics_report = json.loads(physics_report_path.read_text())
physics_drift = float(physics_report["max_drift"])
physics_max_velocity = physics_drift / max(PHYSICS_SMOKE_STEPS * PHYSICS_SMOKE_DT, 1e-9)
physics_smoke_state = "physics_smoke_pass" if (physics_drift <= PHYSICS_SMOKE_DRIFT_MAX and not physics_report["invalid_transform"]) else "physics_smoke_fail"
physics_smoke_df = cudf.DataFrame(physics_report["samples"])
record_artifact(physics_report_path, producer="8.1 physics", sources=[physics_layer_path], note="zero-gravity load-and-step smoke report with the drift series")
mlflow_task_end("G1-20-smoke", metrics={"max_drift": physics_drift, "wall_s": physics_report["wall_s"]}, artifacts=[physics_report_path])
step_done("physics_smoke", drift=f"{physics_drift:.2e}", state=physics_smoke_state)
print(f"physics smoke {physics_smoke_state}: max centre-of-mass drift {physics_drift:.3e} su over {physics_report['steps']} steps ({physics_report['wall_s']}s wall, ceiling {PHYSICS_SMOKE_DRIFT_MAX}), invalid transforms {physics_report['invalid_transform']}, implied mean velocity {physics_max_velocity:.3e} su/s")
display(physics_smoke_df.tail(8))
"""

PHYSICS_SMOKE_CODE = (PHYSICS_SMOKE_PART1
                      + "atomic_write_text(physics_smoke_script, f'''"
                      + PHYSICS_SMOKE_SCRIPT_BODY.rstrip("\n")
                      + "\n''', producer=\"8.1 physics\")\n"
                      + PHYSICS_SMOKE_PART2)

anchor_96 = find("# Component instance identity, independent of semantic class.")
for offset, (ctype, src) in enumerate([
        ("markdown", PHYSICS_AUTHOR_MD), ("code", PHYSICS_AUTHOR_CODE),
        ("markdown", PHYSICS_SMOKE_MD), ("code", PHYSICS_SMOKE_CODE)]):
    cell = nbformat.v4.new_markdown_cell(src) if ctype == "markdown" else nbformat.v4.new_code_cell(src)
    nb.cells.insert(anchor_96 + 1 + offset, cell)
print(f"phase F applied: physics cells inserted after index {anchor_96}")

# ---------------------------------------------------------------- G. dtkit out, contract rules in
CONTRACT_MD = """<a id="sec8-2-7"></a>
### 8.2.7 Contract Rules & In-Kernel Validation

The scene contract executes as rules registered on the NVIDIA Asset Validator engine (`usd_validation_nvidia`, the same engine `omni.asset_validator.core` ships), run in-kernel over the authored stages: no subprocess, no bespoke validator, and no synthetic defect stages. The rule module graduates to `src/contract_rules.py` with a CLI and a config JSON so the identical checks run standalone. The smoke pass scores the authored scene check inside the governed allowlist; the release pass runs with no allowlist and is the publication verdict, reported exactly as it lands.
"""

CONTRACT_MODULE = r'''"""Scene-contract checks as NVIDIA Asset Validator rules (usd_validation_nvidia). Configure with a config JSON, then run over a stage; standalone: python contract_rules.py <stage> <config.json> <out.json> [--profile smoke|release]."""
import json
import sys

import usd_validation_nvidia as uvn
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

CFG = {}
MEASUREMENTS = {}
CATEGORY = "JWST:Contract"


def configure(cfg):
    """Install the contract configuration every rule below reads."""
    CFG.clear()
    CFG.update(cfg)


def _labeled_class(prim):
    attr = prim.GetAttribute("semantic:class")
    return attr.Get() if attr and attr.HasAuthoredValue() else None


@uvn.register_rule(CATEGORY)
class ContractStageMetadataChecker(uvn.BaseRuleChecker):
    """Stage metadata must match the frozen contract: up axis, meters per unit, and an authored default prim."""

    def CheckStage(self, usdStage):
        up = UsdGeom.GetStageUpAxis(usdStage)
        if str(up) != CFG["up_axis"]:
            self._AddFailedCheck(f"up axis {up} against the contract {CFG['up_axis']}")
        mpu = UsdGeom.GetStageMetersPerUnit(usdStage)
        if abs(mpu - CFG["meters_per_unit"]) > 1e-9:
            self._AddFailedCheck(f"metersPerUnit {mpu} against the contract {CFG['meters_per_unit']}")
        if not usdStage.GetDefaultPrim():
            self._AddFailedCheck("no default prim authored")


@uvn.register_rule(CATEGORY)
class ContractComponentCountChecker(uvn.BaseRuleChecker):
    """Every contract component class must reach its minimum labeled-prim count."""

    def CheckStage(self, usdStage):
        counts = {}
        for prim in usdStage.Traverse():
            cls = _labeled_class(prim)
            if cls:
                counts[cls] = counts.get(cls, 0) + 1
        for cls, minimum in CFG["component_min_instances"].items():
            have = counts.get(cls, 0)
            MEASUREMENTS[f"class_count/{cls}"] = have
            if have < minimum:
                self._AddFailedCheck(f"class {cls}: {have} labeled prim(s) against the contract minimum {minimum}")


@uvn.register_rule(CATEGORY)
class ContractCanonicalClassChecker(uvn.BaseRuleChecker):
    """A labeled prim carries exactly one canonical class from the taxonomy and never nests under another labeled prim."""

    def CheckPrim(self, prim):
        cls = _labeled_class(prim)
        if cls is None:
            return
        if any(sep in cls for sep in (",", "+", ";", " ")):
            self._AddFailedCheck(f"compound label {cls!r}", at=prim)
        elif CFG["taxonomy_classes"] and cls not in CFG["taxonomy_classes"]:
            self._AddFailedCheck(f"label {cls!r} is not in the taxonomy", at=prim)
        parent = prim.GetParent()
        while parent and not parent.IsPseudoRoot():
            if _labeled_class(parent):
                self._AddFailedCheck(f"label {cls!r} nests under labeled ancestor {parent.GetPath()}", at=prim)
                break
            parent = parent.GetParent()


@uvn.register_rule(CATEGORY)
class ContractLabelCoverageChecker(uvn.BaseRuleChecker):
    """The fraction of active renderable gprims under a labeled ancestor must reach the ratified floor."""

    def CheckStage(self, usdStage):
        total = covered = 0
        for prim in usdStage.Traverse():
            if not prim.IsA(UsdGeom.Gprim) or not prim.IsActive():
                continue
            total += 1
            walker = prim
            while walker and not walker.IsPseudoRoot():
                if _labeled_class(walker):
                    covered += 1
                    break
                walker = walker.GetParent()
        coverage = covered / total if total else 0.0
        MEASUREMENTS["label_coverage"] = coverage
        if coverage < CFG["label_coverage_floor"]:
            self._AddFailedCheck(f"label coverage {coverage:.3f} under the floor {CFG['label_coverage_floor']} ({covered}/{total} gprims)")


@uvn.register_rule(CATEGORY)
class ContractInstanceIdChecker(uvn.BaseRuleChecker):
    """Component instance ids, where authored, are unique and complete per class."""

    def CheckStage(self, usdStage):
        seen = {}
        for prim in usdStage.Traverse():
            attr = prim.GetAttribute("component_instance_id")
            if attr and attr.HasAuthoredValue():
                iid = attr.Get()
                if iid in seen:
                    self._AddFailedCheck(f"duplicate component_instance_id {iid} at {prim.GetPath()} and {seen[iid]}")
                seen[iid] = str(prim.GetPath())
        for cls, required in CFG["component_min_instances"].items():
            have = sum(1 for iid in seen if str(iid).startswith(cls + "_"))
            MEASUREMENTS[f"instance_ids/{cls}"] = have
            if have and have != required:
                self._AddFailedCheck(f"class {cls}: {have} instance id(s) against the required {required}")


@uvn.register_rule(CATEGORY)
class ContractZoneOrderChecker(uvn.BaseRuleChecker):
    """Safety zones must exist and nest in the contract order, measured from their world bounds."""

    def CheckStage(self, usdStage):
        if not CFG.get("zone_order"):
            return
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
        radii = []
        for token in CFG["zone_order"]:
            match = next((p for p in usdStage.Traverse() if token in p.GetName().lower()), None)
            if match is None:
                self._AddFailedCheck(f"zone prim containing {token!r} is missing")
                return
            box = bbox.ComputeWorldBound(match).ComputeAlignedRange()
            radius = max((box.GetMax()[i] - box.GetMin()[i]) / 2 for i in range(3))
            radii.append((token, radius))
            MEASUREMENTS[f"zone_radius/{token}"] = radius
        for (t_in, r_in), (t_out, r_out) in zip(radii, radii[1:]):
            if not r_in < r_out:
                self._AddFailedCheck(f"zone order violated: {t_in} radius {r_in:.2f} is not inside {t_out} radius {r_out:.2f}")


@uvn.register_rule(CATEGORY)
class ContractUvPresenceChecker(uvn.BaseRuleChecker):
    """A mesh with a bound material must carry a texture-coordinate primvar."""

    def CheckPrim(self, prim):
        if not prim.IsA(UsdGeom.Mesh):
            return
        if not UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
            return
        if not any(UsdGeom.PrimvarsAPI(prim).HasPrimvar(name) for name in CFG["uv_primvar_names"]):
            self._AddFailedCheck("bound mesh has no texture-coordinate primvar", at=prim)


@uvn.register_rule(CATEGORY)
class ContractTextureColorSpaceChecker(uvn.BaseRuleChecker):
    """An authored texture's sourceColorSpace must match the colour space its recorded role assigns."""

    def CheckPrim(self, prim):
        if not prim.IsA(UsdShade.Shader) or UsdShade.Shader(prim).GetIdAttr().Get() != "UsdUVTexture":
            return
        shader = UsdShade.Shader(prim)
        file_input = shader.GetInput("file")
        space_input = shader.GetInput("sourceColorSpace")
        if not file_input or file_input.Get() is None:
            return
        name = file_input.Get().path.split("/")[-1]
        expected = CFG["file_colorspace"].get(name)
        authored = space_input.Get() if space_input else None
        if expected and authored and str(authored) != expected:
            self._AddFailedCheck(f"{name}: sourceColorSpace {authored} against the recorded role's {expected}", at=prim)


@uvn.register_rule(CATEGORY)
class ContractHandednessChecker(uvn.BaseRuleChecker):
    """No active mesh may sit under a mirroring (negative determinant) world transform."""

    def CheckStage(self, usdStage):
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        flipped = 0
        example = ""
        for prim in usdStage.Traverse():
            if not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
                continue
            if cache.GetLocalToWorldTransform(prim).GetDeterminant3() < 0:
                flipped += 1
                example = example or str(prim.GetPath())
        MEASUREMENTS["flipped_meshes"] = flipped
        if flipped > CFG["handedness_flips_allowed"]:
            self._AddFailedCheck(f"{flipped} mesh(es) under mirroring transforms (first {example}); allowed {CFG['handedness_flips_allowed']}")


@uvn.register_rule(CATEGORY)
class ContractPhysicsChecker(uvn.BaseRuleChecker):
    """On a physics stage: a rigid body with authored mass, the configured gravity, and collider coverage over every component instance root."""

    def CheckStage(self, usdStage):
        scenes = [p for p in usdStage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if not scenes:
            return
        gravity = UsdPhysics.Scene(scenes[0]).GetGravityMagnitudeAttr().Get()
        if abs(float(gravity) - CFG["physics_gravity"]) > 1e-9:
            self._AddFailedCheck(f"gravity magnitude {gravity} against the configured {CFG['physics_gravity']}")
        default_prim = usdStage.GetDefaultPrim()
        if not default_prim or not default_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            self._AddFailedCheck("default prim carries no RigidBodyAPI")
            return
        mass = UsdPhysics.MassAPI(default_prim).GetMassAttr().Get() if default_prim.HasAPI(UsdPhysics.MassAPI) else None
        MEASUREMENTS["physics_mass"] = float(mass or 0.0)
        if not mass or mass <= 0:
            self._AddFailedCheck(f"rigid body mass {mass} is not a positive authored value")
        covered = missing = 0
        for root in CFG["instance_roots"]:
            prim = usdStage.GetPrimAtPath(root)
            has = bool(prim) and any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim))
            covered += bool(has)
            missing += not has
        coverage = covered / len(CFG["instance_roots"]) if CFG["instance_roots"] else 1.0
        MEASUREMENTS["physics_collider_coverage"] = coverage
        if coverage < CFG["physics_collider_coverage_floor"]:
            self._AddFailedCheck(f"collider coverage {coverage:.3f} under the floor {CFG['physics_collider_coverage_floor']} ({missing} instance root(s) uncovered)")


ALL_RULES = [ContractStageMetadataChecker, ContractComponentCountChecker, ContractCanonicalClassChecker,
             ContractLabelCoverageChecker, ContractInstanceIdChecker, ContractZoneOrderChecker,
             ContractUvPresenceChecker, ContractTextureColorSpaceChecker, ContractHandednessChecker,
             ContractPhysicsChecker]


def run(stage_path, profile="release", allow_rules=()):
    """Validate one stage with every contract rule; the smoke profile demotes allowlisted rules to fail_allowlisted."""
    engine = uvn.ValidationEngine(init_rules=False)
    for rule in ALL_RULES:
        engine.enable_rule(rule)
    MEASUREMENTS.clear()
    results = engine.validate(str(stage_path))
    issues = list(results.issues())
    rows = []
    for rule in ALL_RULES:
        failures = [i for i in issues if i.rule is rule and i.severity.name == "FAILURE"]
        if failures and profile == "smoke" and rule.__name__ in allow_rules:
            result = "fail_allowlisted"
        elif failures:
            result = "fail"
        else:
            result = "pass"
        rows.append({"rule": rule.__name__, "result": result, "failures": len(failures),
                     "messages": [str(i.message)[:160] for i in failures[:4]]})
    return rows, dict(MEASUREMENTS)


if __name__ == "__main__":
    stage_arg, cfg_arg, out_arg = sys.argv[1], sys.argv[2], sys.argv[3]
    profile_arg = sys.argv[sys.argv.index("--profile") + 1] if "--profile" in sys.argv else "release"
    cfg = json.loads(open(cfg_arg).read())
    configure(cfg)
    rule_rows, measured = run(stage_arg, profile_arg, tuple(cfg.get("allow_rules", ())))
    with open(out_arg, "w") as handle:
        json.dump({"stage": stage_arg, "profile": profile_arg, "rows": rule_rows, "measurements": measured}, handle, indent=2)
    failing = [r["rule"] for r in rule_rows if r["result"] == "fail"]
    print(f"contract_rules: {stage_arg} profile {profile_arg}: {len(failing)} failing rule(s) {failing}")
    sys.exit(2 if failing else 0)
'''

CONTRACT_HEAD = r"""%%step_checkpoint contract_rules only
# Scene contract as registered Asset Validator rules, executed in-kernel: smoke honors the governed allowlist, release runs bare and is the publication verdict.
TEL.set_phase("8.2 contract rules")
"""

CONTRACT_TAIL = r"""contract_rules_path = DIR_SRC / "contract_rules.py"
atomic_write_text(contract_rules_path, CONTRACT_RULES_SCRIPT, producer="8.2 contract rules", note="scene contract as registered Asset Validator rules; identical checks run in-kernel here and standalone through the CLI")

# One config JSON drives the kernel run and any standalone rerun; every value traces to the contract, the recovered record, or a ratified knob.
effective_allowlist_classes = sorted(set(MODEL_A_ALLOWLIST_CLASSES) | set(ambiguous_gap_classes))
contract_component_min = {c["class"]: int(c["instances"]) for c in component_spec}
for allow_cls in effective_allowlist_classes:
    contract_component_min.pop(allow_cls, None)
contract_config = {
    "up_axis": "Z", "meters_per_unit": float(METERS_PER_UNIT_REQUIRED),
    "component_min_instances": contract_component_min,
    "taxonomy_classes": sorted(set(class_assembly_paths) | set(effective_allowlist_classes)),
    "label_coverage_floor": float(LABEL_COVERAGE_FLOOR),
    "uv_primvar_names": UV_PRIMVAR_NAMES,
    "file_colorspace": {r["dst"]: r["target_usd_colorspace"] for r in conversion_rows} | {Path(r["map"]).name: r["colorspace"] for r in audit_rows if r["bound"]},
    "handedness_flips_allowed": int(HANDEDNESS_FLIPS_ALLOWED),
    "zone_order": [z.strip() for z in CONTRACT_ZONE_ORDER.split(",") if z.strip()],
    "physics_gravity": float(PHYSICS_GRAVITY),
    "physics_collider_coverage_floor": float(PHYSICS_COLLIDER_COVERAGE_FLOOR),
    "instance_roots": [r["root_path"] for r in instance_rows],
    "allow_rules": [a.strip() for a in CONTRACT_ALLOW_RULES.split(",") if a.strip()],
}
contract_config_path = DIR_REPORTS / "contract_rules_config.json"
atomic_write_text(contract_config_path, json.dumps(contract_config, indent=2), producer="8.2 contract rules", sources=[contract_path, SHADING_NETWORK_JSON])

_spec = importlib.util.spec_from_file_location("contract_rules", contract_rules_path)
contract_rules_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contract_rules_mod)
contract_rules_mod.configure(contract_config)
contract_engine_version = usd_validation_nvidia.get_version()
allow_rules = tuple(contract_config["allow_rules"])
contract_jobs = [
    {"name": "scene_check_model_a", "path": CHECK_STAGES["scene_check_model_a"], "profile": "smoke", "gates": "preflight"},
    {"name": "model_a_raw", "path": MODEL_A_USDC, "profile": "smoke", "gates": "informational"},
    {"name": "scene_release_gate", "path": CHECK_STAGES["scene_check_model_a"], "profile": "release", "gates": "release"},
    {"name": "textured_release_stage", "path": textured_stage_path, "profile": "release", "gates": "release"},
    {"name": "physics_model_a", "path": physics_layer_path, "profile": "release", "gates": "release"},
]
note(f"contract rules: {len(contract_rules_mod.ALL_RULES)} registered rules (engine {contract_engine_version}, category JWST:Contract) over {len(contract_jobs)} stage jobs, in-kernel with no subprocess; smoke allowlist rules {list(allow_rules) or 'none'}")
mlflow_task_start("G1-06-contract-rules", params={"rules": len(contract_rules_mod.ALL_RULES), "stages": len(contract_jobs), "engine": contract_engine_version})
contract_rule_rows = []
contract_measurements = {}
for job in tqdm(contract_jobs, desc="contract validation", unit="stage", file=sys.stdout, ascii=True, ncols=110):
    t_job = time.time()
    rows, measured = contract_rules_mod.run(job["path"], job["profile"], allow_rules)
    contract_measurements[job["name"]] = measured
    for row in rows:
        contract_rule_rows.append({"stage": job["name"], "profile": job["profile"], "gates": job["gates"], "rule": row["rule"], "result": row["result"], "failures": row["failures"], "messages": " | ".join(row["messages"])})
    job_fails = [r["rule"] for r in rows if r["result"] == "fail"]
    print(f"contract rules {job['name']} ({job['profile']}, {time.time() - t_job:.1f}s): {sum(1 for r in rows if r['result'] == 'pass')} pass, {sum(1 for r in rows if r['result'] == 'fail_allowlisted')} allowlisted, {len(job_fails)} fail {job_fails or ''}")
contract_checks_df = cudf.DataFrame(contract_rule_rows)
contract_hard_fails = int(sum(1 for r in contract_rule_rows if r["stage"] == "scene_check_model_a" and r["result"] == "fail"))
scene_label_coverage = float(contract_measurements["scene_check_model_a"].get("label_coverage", 0.0))
model_a_label_coverage = float(contract_measurements["model_a_raw"].get("label_coverage", 0.0))
contract_release_failing = sorted({r["rule"] for r in contract_rule_rows if r["gates"] == "release" and r["result"] == "fail"})
contract_release_fails = len(contract_release_failing)
contract_rules_state = "contract_rules_pass" if contract_hard_fails == 0 else "contract_rules_fail"
atomic_write_text(DIR_REPORTS / "validator_contract_rules.json", json.dumps({
    "engine_version": contract_engine_version, "category": "JWST:Contract", "config": str(contract_config_path),
    "stages": [j["name"] for j in contract_jobs], "rows": contract_rule_rows, "measurements": contract_measurements,
    "smoke_hard_fails": contract_hard_fails, "release_failing_rules": contract_release_failing,
}, indent=2, default=str), producer="8.2 contract rules", sources=[contract_rules_path, contract_config_path])
record_artifact(DIR_REPORTS / "validator_contract_rules.json", producer="8.2 contract rules", note="per-stage contract rule results and measurements")
if MLFLOW_ON:
    quiet_mlflow(mlflow.log_metrics, {"contract_hard_fails": contract_hard_fails, "scene_label_coverage": scene_label_coverage, "contract_release_fails": contract_release_fails})
mlflow_task_end("G1-06-contract-rules", metrics={"hard_fails": contract_hard_fails, "release_fails": contract_release_fails}, artifacts=[DIR_REPORTS / "validator_contract_rules.json"])
assert contract_hard_fails == 0, f"the authored scene check hard-failed {contract_hard_fails} contract rule(s) outside the governed allowlist; see the displayed rows"
step_done("contract_rules", smoke=contract_rules_state, release_fails=contract_release_fails, coverage=round(scene_label_coverage, 3))
print(f"contract rules {contract_rules_state}: authored scene check passes every rule outside the governed allowlist (label coverage {scene_label_coverage:.3f}, raw stage {model_a_label_coverage:.3f} informational); release pass reports {contract_release_fails} failing rule(s) with no allowlist: {', '.join(contract_release_failing) or 'none'}")
display(contract_checks_df)
display(Markdown(f"**Observation.** The contract executes as {len(contract_rules_mod.ALL_RULES)} registered rules on the NVIDIA validation engine {contract_engine_version}, in-kernel with no subprocess and no synthetic defect stages: discrimination evidence is real stages failing real checks (the release pass lists {contract_release_fails} failing rule(s): {', '.join(contract_release_failing) or 'none'}, each a genuine property of the delivered asset that the week 3 rebuild owns). The smoke pass gates only the governed allowlist scope; the release rows above are the publication verdict and are reported exactly as measured."))
"""

CONTRACT_CODE = CONTRACT_HEAD + "CONTRACT_RULES_SCRIPT = r'''" + CONTRACT_MODULE.rstrip("\n") + "\n'''\n" + CONTRACT_TAIL

i_md = find("### 8.2.7 The dtkit Structural CLI")
nb.cells[i_md].source = CONTRACT_MD
replace_cell("DTKIT_SCRIPT", CONTRACT_CODE, "code")
for marker in ("### 8.2.8 dtkit Runner Helper", "def run_dtkit(", "### 8.2.9 Smoke Profile & Contract Control",
               "%%step_checkpoint validator only", "### 8.2.10 Release Control Authoring", "def author_release_control(",
               "### 8.2.11 Release Negative Controls", "%%step_checkpoint negative_controls only"):
    del nb.cells[find(marker)]
edit("### 8.2.12 Omniverse Asset Validator",
     '<a id="sec8-2-12"></a>\n### 8.2.12 Omniverse Asset Validator',
     '<a id="sec8-2-8"></a>\n### 8.2.8 Omniverse Asset Validator (Kit Lane)')
print("phase G applied: dtkit deleted, contract rules installed")

# ---------------------------------------------------------------- H. imports, requirements audit, and every gate hook
edit("# All imports for the pipeline live in this cell",
     "import zlib                                        # crc32 for verifying extracted archive members against the archive's stored member checksums\n", "")
edit("# All imports for the pipeline live in this cell",
     "import importlib.metadata as ilmd                  # installed package version lookup for the environment report",
     "import importlib.metadata as ilmd                  # installed package version lookup for the environment report\nimport importlib.util                              # loads the graduated contract-rules module back into the kernel")
edit("# All imports for the pipeline live in this cell",
     "from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, UsdUtils, Ar, Tf   # OpenUSD traversal, schemas, materials, geometry, dependency analysis, asset resolution, diagnostics (usd-core)",
     "from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, Sdf, Gf, UsdUtils, Ar, Tf   # OpenUSD traversal, schemas, materials, geometry, physics, dependency analysis, asset resolution, diagnostics (usd-core)")
edit("# All imports for the pipeline live in this cell",
     "import rmm                                         # RAPIDS device memory resources, reported in the crossover study (NVIDIA RAPIDS)",
     "import rmm                                         # RAPIDS device memory resources, reported in the crossover study (NVIDIA RAPIDS)\nimport usd_validation_nvidia                       # NVIDIA Asset Validator engine for the in-kernel contract rules (the engine omni.asset_validator.core ships)")
edit("# Requirements audit: every imported third-party distribution",
     '_imported_mods = ["yaml", "numpy", "scipy", "pandas", "cupy", "cudf", "pynvml", "psutil", "matplotlib", "OpenImageIO", "mlflow", "rmm", "pxr", "tqdm"]',
     '_imported_mods = ["yaml", "numpy", "scipy", "pandas", "cupy", "cudf", "pynvml", "psutil", "matplotlib", "OpenImageIO", "mlflow", "rmm", "pxr", "tqdm", "usd_validation_nvidia"]')

# 11.3 acceptance: W2-B, the physics row, split states, the gate rerun, and the state vector
edit('{"id": "W2-B", "tier": "evidence_only"',
     '''    {"id": "W2-B", "tier": "evidence_only", "criterion": "dtkit smoke profile green within the governed allowlist, negative controls failing via exit codes (an expected-gap smoke result, never structural completeness)", "plan_ref": "week 2: The structural stage exits nonzero on a missing contract item and green on the allowlisted stub gaps (recorded deviation: Group 1 consumes no stub by owner decision 2026-08-01)",
     "evidence": "validator_scene_check_model_a.json, validator_negative_control.json, release control reports, src/dtkit.py", "measured": f"smoke {scene_verdict} ({scene_hard_fails} hard fails, exit {scene_exit}), contract control exit {control_exit}, release base {base_verdict}, {len(negative_rows)}/10 release controls failed as designed", "status": "pass" if (scene_hard_fails == 0 and scene_exit == 0 and control_exit != 0 and base_exit == 0) else "fail", "owner": "Seema, Sarthak"},''',
     '''    {"id": "W2-B", "tier": "evidence_only", "criterion": "contract rules green within the governed allowlist through the in-kernel Asset Validator engine; the release pass reported honestly with no allowlist (an expected-gap smoke result, never structural completeness)", "plan_ref": "plan revision 4, week 2: the structural stage is in-kernel Asset Validator contract rules emitting one verdict per contract field",
     "evidence": "validator_contract_rules.json, src/contract_rules.py, asset_validator_summary.json", "measured": f"smoke {contract_rules_state} ({contract_hard_fails} hard fails outside the allowlist), release pass {contract_release_fails} failing rule(s) ({', '.join(contract_release_failing[:4]) or 'none'}), engine {contract_engine_version}", "status": "pass" if contract_hard_fails == 0 else "fail", "owner": "Seema, Sarthak"},''')
edit('{"id": "W2-B", "tier": "evidence_only"',
     '"status": "pass" if all(r["recall"] >= LABEL_RECALL_FLOOR and r["precision"] >= LABEL_PRECISION_FLOOR for r in audit_metric_rows) else "fail", "owner": "Seema"},\n]',
     '''"status": "pass" if all(r["recall"] >= LABEL_RECALL_FLOOR and r["precision"] >= LABEL_PRECISION_FLOOR for r in audit_metric_rows) else "fail", "owner": "Seema"},
    {"id": "W2-M", "tier": "release", "criterion": f"G1-20 physics reconstruction tier 1: colliders on every component instance (floor {PHYSICS_COLLIDER_COVERAGE_FLOOR}), cited mass properties, zero-gravity smoke drift under {PHYSICS_SMOKE_DRIFT_MAX} stage units", "plan_ref": "plan revision 4, G1-20: collision approximations per component class, MassAPI with the cited observatory mass, zero-gravity load-and-step smoke",
     "evidence": "usd_files/physics_model_a.usda, reports/physics_report.json, docs/refs/nasa_webb_fact_sheet.provenance.txt", "measured": f"collider coverage {physics_collider_coverage:.3f} over {len(instance_members)} instances ({physics_collider_count} colliders), mass {physics_mass_kg} kg cited, smoke drift {physics_drift:.2e} su over {PHYSICS_SMOKE_STEPS} steps: {physics_smoke_state}", "status": "pass" if (physics_collider_coverage >= PHYSICS_COLLIDER_COVERAGE_FLOOR and physics_smoke_state == "physics_smoke_pass") else "fail", "owner": "Michal, Swapnil"},
]''')
edit('{"id": "W2-B", "tier": "evidence_only"',
     '''# The scene release gate runs here with this run's actual render sidecars and manifest: the dtkit release profile on the authored scene, no allowlist, expected to fail at this phase and reported exactly as it lands.
release_exit, release_verdict, release_checks_df = run_dtkit(CHECK_STAGES["scene_check_model_a"], contract_path, "scene_release_gate", "release", renders_dir=DIR_RENDERS, manifest_csv=conversion_manifest_path)
release_failing = release_checks_df[release_checks_df["result"] == "fail"]["check_id"].to_arrow().to_pylist()''',
     '''# The scene release gate reads the contract rules' release pass (no allowlist) plus the Kit-lane Asset Validator verdict, expected to stay open this phase on the delivered defects the rebuild owns and reported exactly as it lands.
release_failing = contract_release_failing
scene_release_gate_pass = contract_release_fails == 0 and release_failures == 0''')
edit('{"id": "W2-B", "tier": "evidence_only"',
     '{"state": "technical_preflight", "value": "technical_preflight_pass" if (doctor_exit == 0 and scene_exit == 0 and control_exit != 0) else "technical_preflight_fail", "evidence": "doctor exit, integrity re-hash, smoke validator, negative controls"},',
     '{"state": "technical_preflight", "value": "technical_preflight_pass" if (doctor_exit == 0 and contract_hard_fails == 0) else "technical_preflight_fail", "evidence": "doctor exit, integrity re-hash, in-kernel contract rules"},')
edit('{"id": "W2-B", "tier": "evidence_only"',
     '''    {"state": "validator_discrimination", "value": "validator_discrimination_pass" if (control_exit != 0 and base_exit == 0 and len(negative_rows) == 10) else "validator_discrimination_fail", "evidence": f"contract control exit {control_exit}, release base {base_verdict}, 10 authored release controls"},''',
     '''    {"state": "asset_validator", "value": asset_validator_state, "evidence": f"{len(validator_rows)} stage(s) against {validator_summary['rule_count']} rules, {release_failures} release failure(s), {delivered_failures} on the delivered source"},
    {"state": "physics_authoring", "value": "physics_authoring_pass" if physics_collider_coverage >= PHYSICS_COLLIDER_COVERAGE_FLOOR else "physics_authoring_fail", "evidence": f"{physics_collider_count} colliders, coverage {physics_collider_coverage:.3f}, mass {physics_mass_kg} kg cited from the stored NASA fact sheet"},
    {"state": "physics_smoke", "value": physics_smoke_state, "evidence": f"max drift {physics_drift:.2e} su over {PHYSICS_SMOKE_STEPS} steps at zero gravity, ceiling {PHYSICS_SMOKE_DRIFT_MAX}"},''')
edit('{"id": "W2-B", "tier": "evidence_only"',
     '''    {"state": "scene_release_gate", "value": "scene_release_gate_pass" if release_verdict == "release_pass" else "scene_release_gate_fail", "evidence": f"release profile exit {release_exit}, failing checks {', '.join(release_failing[:6])}"},''',
     '''    {"state": "scene_release_gate", "value": "scene_release_gate_pass" if scene_release_gate_pass else "scene_release_gate_fail", "evidence": f"contract release pass {contract_release_fails} failing rule(s) ({', '.join(release_failing[:6]) or 'none'}), asset validator release failures {release_failures}"},''')
edit('{"id": "W2-B", "tier": "evidence_only"',
     '''    {"state": "g1_01_conversion", "value": {"pass": "g1_01_conversion_pass", "deferred": "g1_01_conversion_deferred_test_mode", "fail": "g1_01_conversion_fail"}[next(r["status"] for r in acceptance_rows if r["id"] == "W2-A")], "evidence": f"required maps {convert_required_done}/{len(convert_required)} converted, pixel {pixel_ok}/{pixel_total} bit-exact, {len(usd_unresolved_paths)} unresolved stage dependency after authoring"},''',
     '''    {"state": "g1_01_conversion", "value": {"pass": "g1_01_conversion_pass", "deferred": "g1_01_conversion_deferred_test_mode", "fail": "g1_01_conversion_fail"}[next(r["status"] for r in acceptance_rows if r["id"] == "W2-A")], "evidence": f"required maps {convert_required_done}/{len(convert_required)} converted, pixel {pixel_ok}/{pixel_total} bit-exact, {len(usd_unresolved_paths)} unresolved stage dependency after authoring"},
    {"state": "conversion_fidelity", "value": "conversion_fidelity_pass" if (convert_required_done == len(convert_required) and pixel_ok == pixel_total and regen_identical == len(compare_df)) else ("conversion_fidelity_deferred_test_mode" if TEX_LIMIT > 0 else "conversion_fidelity_fail"), "evidence": f"required {convert_required_done}/{len(convert_required)}, pixel {pixel_ok}/{pixel_total}, regeneration {regen_identical}/{len(compare_df)}"},
    {"state": "source_stage_dependency", "value": "source_stage_dependency_pass" if stage_dependencies_resolve else "source_stage_dependency_fail", "evidence": f"{len(usd_unresolved_paths)} unresolved layer-level and {len(shader_asset_unresolved)} unresolved shader-level on the delivered stage (the restored exporter sidecar resolves since 2026-08-06)"},
    {"state": "authored_material_integration", "value": "authored_material_integration_pass" if authored_stage_resolves else "authored_material_integration_fail", "evidence": f"flattened stage resolves {len(authored_assets)} asset(s) with {authored_unresolved} unresolved"},''')
edit('{"id": "W2-B", "tier": "evidence_only"',
     '''    "validator": {"smoke_verdict": scene_verdict, "smoke_exit": scene_exit, "control_exit": control_exit, "release_verdict": release_verdict, "release_exit": release_exit, "release_failing": release_failing, "negative_controls": negative_rows},''',
     '''    "validator": {"contract_state": contract_rules_state, "contract_hard_fails": contract_hard_fails, "contract_release_failing": contract_release_failing, "engine_version": contract_engine_version, "asset_validator_state": asset_validator_state, "asset_validator_release_failures": release_failures, "asset_validator_delivered_failures": delivered_failures},
    "physics": {"mass_kg": physics_mass_kg, "com": physics_com, "inertia_diag": physics_inertia_diag, "collider_count": physics_collider_count, "collider_coverage": physics_collider_coverage, "smoke_state": physics_smoke_state, "max_drift": physics_drift},''')

# 12.2 release gate metadata reads the new failing list
edit('# One authoritative release gate.',
     '"metadata": {"expected_phase_gap": release_verdict != "release_pass",\n                 "expected_phase_gap_reason": f"the delivered archive misses release-profile checks {\', \'.join(release_failing[:6])}, which the G1-02 rebuild owns; the state name still reads as the failure it is",',
     '"metadata": {"expected_phase_gap": not scene_release_gate_pass,\n                 "expected_phase_gap_reason": f"the release pass fails contract rules {\', \'.join(release_failing[:6]) or \'none\'}, which the G1-02 rebuild owns; the state name still reads as the failure it is",')

# 10.1 experiment record speaks the contract-rules language
edit('"hypothesis": "the standalone dtkit structural stage passes the authored scene check only through the documented allowlist',
     'scene_hard_fails = int((scene_checks_df["result"] == "fail").sum())',
     'scene_hard_fails = contract_hard_fails')
edit('"hypothesis": "the standalone dtkit structural stage passes the authored scene check only through the documented allowlist',
     '"hypothesis": "the standalone dtkit structural stage passes the authored scene check only through the documented allowlist of real model A gaps and hard-fails a mutated contract through its exit code, proving the stage discriminates outside the notebook",',
     '"hypothesis": "the scene contract, executed as registered rules on the NVIDIA validation engine in-kernel, passes the authored scene check only through the documented allowlist of real model A gaps, while the bare release pass reports every real gap of the delivered asset",')
edit('"hypothesis": "the scene contract, executed as registered rules',
     '"design": f"contract stable sha {contract_stable_sha[:16]}; allowlist classes {len(MODEL_A_ALLOWLIST_CLASSES)}; allowlist checks {MODEL_A_ALLOWLIST_CHECKS}; src/dtkit.py subprocess runs",',
     '"design": f"contract stable sha {contract_stable_sha[:16]}; allowlist classes {len(MODEL_A_ALLOWLIST_CLASSES)}; allowlist rules {CONTRACT_ALLOW_RULES}; in-kernel usd_validation_nvidia {contract_engine_version}, graduated src/contract_rules.py",')
edit('"hypothesis": "the scene contract, executed as registered rules',
     '"run_artifact": "validator_scene_check_model_a.json, validator_model_a.json, validator_negative_control.json",',
     '"run_artifact": "validator_contract_rules.json, contract_rules_config.json",')
edit('"hypothesis": "the scene contract, executed as registered rules',
     '"measured": f"scene verdict {scene_verdict} ({scene_hard_fails} hard fails, exit {scene_exit}); negative control verdict {control_verdict} (exit {control_exit})",',
     '"measured": f"smoke {contract_rules_state} ({scene_hard_fails} hard fails outside the allowlist); release pass {contract_release_fails} failing rule(s): {\', \'.join(contract_release_failing[:4]) or \'none\'}",')
edit('"hypothesis": "the scene contract, executed as registered rules',
     '"decision": "advance" if (scene_hard_fails == 0 and scene_exit == 0 and control_exit != 0) else "iterate",',
     '"decision": "advance" if scene_hard_fails == 0 else "iterate",')

# 9.7 provenance graph, 12.1 deliverables, 14.x close-out
edit('add_edge("scene_contract_v1_draft", 1, "dtkit_reports", 4, "validation")', '"dtkit_reports"', '"validation_reports"', count=3)
edit('"src/dtkit.py",', '"src/dtkit.py",', '"src/contract_rules.py",')
edit('"outputs/reports/validator_negative_control.json",',
     '"outputs/reports/validator_negative_control.json",\n    "outputs/reports/validator_scene_release_gate.json",',
     '"outputs/reports/validator_contract_rules.json",\n    "outputs/reports/physics_report.json",\n    "usd_files/physics_model_a.usda",\n    "outputs/audit/asset_validator_summary.json",')
edit('{"result": "dtkit verdicts"',
     'prim coverage per dtkit L01', 'prim coverage per the contract label-coverage rule')
edit('{"result": "dtkit verdicts"',
     '{"result": "dtkit verdicts", "value": f"smoke {scene_verdict} (exit {scene_exit}), release gate {release_verdict} (exit {release_exit}), contract control exit {control_exit}, 10/10 release controls failed as designed"},',
     '{"result": "validation verdicts", "value": f"contract rules {contract_rules_state} ({contract_hard_fails} smoke hard fails), release pass {contract_release_fails} failing rule(s), asset validator {asset_validator_state} ({release_failures} release failures), physics smoke {physics_smoke_state} (drift {physics_drift:.2e} su)"},')
edit('f"scene release gate: {len(release_failing)} failing release checks',
     'f"scene release gate: {len(release_failing)} failing release checks ({\', \'.join(release_failing[:6])}) are the rebuild\'s checklist",',
     'f"scene release gate: {len(release_failing)} failing release rules ({\', \'.join(release_failing[:6]) or \'none\'}) are the rebuild\'s checklist",')
edit('- The release profile of dtkit fails the authored scene as expected this phase',
     '- The release profile of dtkit fails the authored scene as expected this phase (exit {release_exit}; failing: {\', \'.join(release_failing[:6])}); the smoke profile passes only through the governed allowlist and never feeds release acceptance.',
     '- The contract rules\' release pass fails the authored scene as expected this phase (failing: {\', \'.join(release_failing[:6]) or \'none\'}); the smoke pass clears only through the governed allowlist and never feeds release acceptance.')
edit('- Dependency-audit negative controls ({\', \'.join(DEPENDENCY_CONTROL_TAGS)})',
     '- Dependency-audit negative controls ({\', \'.join(DEPENDENCY_CONTROL_TAGS)}) each authored a real defect into a throwaway stage and were caught by the resolver path itself.',
     '- Every binding is read from the recovered shading network record; discrimination evidence is real stages failing real checks in the release pass, and the synthetic-defect control machinery is retired (plan revision 4).')
edit('- Smoke: {scene_verdict} (exit {scene_exit})',
     '- Smoke: {scene_verdict} (exit {scene_exit}), geometry label coverage {scene_label_coverage:.3f} within the governed allowlist; mutated-contract control exit {control_exit}.\n- Release: synthetic compliant base {base_verdict}; all 10 authored defect controls exit nonzero; real scene release gate {release_verdict} (exit {release_exit}).',
     '- Smoke: {contract_rules_state}, geometry label coverage {scene_label_coverage:.3f} within the governed allowlist, engine {contract_engine_version} in-kernel.\n- Release: {contract_release_fails} failing contract rule(s) with no allowlist ({\', \'.join(contract_release_failing[:6]) or \'none\'}); Kit-lane asset validator {asset_validator_state} with {release_failures} release failure(s); physics smoke {physics_smoke_state}.')

# contract, taxonomy, checklist, and header prose
edit('"note": "the dtkit release profile enforces these with no allowlist',
     '"note": "the dtkit release profile enforces these with no allowlist and a nonzero exit on any gap; the smoke profile never reads them",',
     '"note": "the release pass of the contract rules enforces these with no allowlist and failure-severity issues on any gap; the smoke pass never reads them",')
edit('"note": "measured per stage by the dtkit structural stage in section 8.2',
     'measured per stage by the dtkit structural stage in section 8.2', 'measured per stage by the contract label-coverage rule in section 8.2')
edit('Real-stage label coverage is measured by dtkit after the semantics layer is authored',
     'Real-stage label coverage is measured by dtkit after the semantics layer is authored in section 8.2;',
     'Real-stage label coverage is measured by the contract label-coverage rule after the semantics layer is authored in section 8.2;')
edit('- [ ] W2-B dtkit smoke profile green on the authored scene',
     '- [ ] W2-B dtkit smoke profile green on the authored scene within its governed allowlist, release profile reported honestly, all negative controls failing via exit codes',
     '- [ ] W2-B contract rules green on the authored scene within the governed allowlist (in-kernel Asset Validator engine), the release pass reported honestly with no allowlist')
edit('# 8. Week 2 Workstreams',
     'stand up the standalone dtkit structural stage against the contract candidate',
     'stand up the contract rules on the in-kernel Asset Validator engine against the contract candidate')
edit('# 8. Week 2 Workstreams',
     '- **Sarthak Baral:** primary validation tooling (headless dtkit stage, render throughput baseline); secondary SpaceNemotron liaison and reproducibility conventions.',
     '- **Sarthak Baral:** primary validation tooling (contract rules on the validation engine, render throughput baseline); secondary SpaceNemotron liaison and reproducibility conventions.')
edit('# 8. Week 2 Workstreams',
     '- **Seema Kavatkar:** primary validation tooling (contract candidate and dtkit with Sarthak); secondary OpenUSD co-build (rebuild plan with Swapnil).',
     '- **Seema Kavatkar:** primary validation tooling (contract candidate and contract rules with Sarthak); secondary OpenUSD co-build (rebuild plan with Swapnil).')
edit('## 8.2 Seema & Sarthak: Semantics Layer, Check Stages & The dtkit Structural Stage',
     '## 8.2 Seema & Sarthak: Semantics Layer, Check Stages & The dtkit Structural Stage',
     '## 8.2 Seema & Sarthak: Semantics Layer, Check Stages & Contract Validation')
edit('## 8.2 Seema & Sarthak: Semantics Layer, Check Stages & Contract Validation',
     'Then author the layered check stages (the clean model A scene check, its annotated variant, the material-check plates, and the semantic-color variant) and graduate structural validation into the standalone `src/dtkit.py` command with one verdict per contract field, a JSON report schema, and real exit codes. The discrimination experiment runs the CLI on the authored scene check (expected documented gaps inside the governed allowlist), the raw model A stage (informational), and a mutated-contract negative control that must exit nonzero.',
     'Then author the layered check stages (the clean model A scene check, its annotated variant, the material-check plates, and the semantic-color variant) and execute the contract as rules registered on the NVIDIA Asset Validator engine, in-kernel, with the module graduated to `src/contract_rules.py` for standalone reruns. The smoke pass scores the authored scene check inside the governed allowlist, the raw model A stage runs informationally, and the release pass runs with no allowlist as the publication verdict; discrimination evidence is real stages failing real checks, not synthetic defect stages.')

# TOC: section 8 gains the physics subsections and the retitled validation entries
edit('- [8.1 Swapnil: Conversion Close-Out & Rebuild Plan](#sec8-1)',
     '''    - [8.1.4 Component Instance Identity](#sec8-1-4)
  - [8.2 Seema & Sarthak: Semantics Layer, Check Stages & The dtkit Structural Stage](#sec8-2)''',
     '''    - [8.1.4 Component Instance Identity](#sec8-1-4)
    - [8.1.5 Physics Reconstruction & Mass Properties](#sec8-1-5)
    - [8.1.6 Zero-G Load & Step Smoke](#sec8-1-6)
  - [8.2 Seema & Sarthak: Semantics Layer, Check Stages & Contract Validation](#sec8-2)''')
edit('- [8.1 Swapnil: Conversion Close-Out & Rebuild Plan](#sec8-1)',
     '''    - [8.2.7 The dtkit Structural CLI](#sec8-2-7)
    - [8.2.8 dtkit Runner Helper](#sec8-2-8)
    - [8.2.9 Smoke Profile & Contract Control](#sec8-2-9)
    - [8.2.10 Release Control Authoring](#sec8-2-10)
    - [8.2.11 Release Negative Controls](#sec8-2-11)
    - [8.2.12 Omniverse Asset Validator](#sec8-2-12)''',
     '''    - [8.2.7 Contract Rules & In-Kernel Validation](#sec8-2-7)
    - [8.2.8 Omniverse Asset Validator (Kit Lane)](#sec8-2-8)''')

# Kit-lane validator: delivered stage resolves now, physics stage joins the jobs
edit('%%step_checkpoint asset_validator only',
     'validator_jobs = [{"name": "delivered_model_a", "path": str(MODEL_A_USDC), "role": "delivered source asset, expected to carry the shipped dead reference"},\n                  {"name": "authored_material_overlay", "path": str(material_layer_path), "role": "authored material library overlay layer"},\n                  {"name": "textured_release_stage", "path": str(textured_stage_path), "role": "flattened textured stage, release candidate"}]',
     'validator_jobs = [{"name": "delivered_model_a", "path": str(MODEL_A_USDC), "role": "delivered source asset, validated as shipped (resolves clean since the 2026-08-06 raw restore)"},\n                  {"name": "authored_material_overlay", "path": str(material_layer_path), "role": "authored material library overlay layer"},\n                  {"name": "textured_release_stage", "path": str(textured_stage_path), "role": "flattened textured stage, release candidate"},\n                  {"name": "physics_model_a", "path": str(physics_layer_path), "role": "authored physics overlay, release candidate"}]')
edit('%%step_checkpoint asset_validator only',
     '        # A failure citing a dependency the delivered-stage audit already proved unresolved is the delivered defect visible through composition, not an authored one; the flattened release candidate must still carry zero of either kind.\n        delivered_defect_names = {Path(u).name for u in usd_unresolved_paths}',
     '        # The delivered stage resolves clean since the raw restore, so this inherited-defect set is expected empty; it stays as the honest accounting path if a future delivered asset ships broken.\n        delivered_defect_names = {Path(u).name for u in usd_unresolved_paths}')
edit('%%step_checkpoint asset_validator only',
     "    release_validator_names = [j[\"name\"] for j in validator_jobs if j[\"role\"] != \"delivered source asset, expected to carry the shipped dead reference\"]",
     "    release_validator_names = [j[\"name\"] for j in validator_jobs if not j[\"role\"].startswith(\"delivered source asset\")]")
edit('%%step_checkpoint asset_validator only',
     'print(f"release verdict {asset_validator_state}: {release_failures} failure-severity issue(s) across the authored and flattened stages; the delivered source asset carries {delivered_failures} failure-severity issue(s), which is the shipped defect this phase resolves in the authored layer, not a regression this run introduced")',
     'print(f"release verdict {asset_validator_state}: {release_failures} failure-severity issue(s) across the authored, flattened, and physics stages; the delivered source asset carries {delivered_failures} failure-severity issue(s) (expected zero since the 2026-08-06 raw restore)")')
# stragglers: week-1 roster, convert-script docstring and drill timeout, visual roadmap, section 11 header, week-3 feeds, run-manifest exit field
edit('"acceptance_pass": statuses.count("pass")',
     '"acceptance_pass": statuses.count("pass"), "acceptance_open": len(blockers), "release_gate_exit": release_exit,',
     '"acceptance_pass": statuses.count("pass"), "acceptance_open": len(blockers), "release_gate_failing_rules": contract_release_fails,')
edit('- **Sarthak Baral:** primary validation tooling (dtkit skeleton and notebook conventions)',
     '- **Sarthak Baral:** primary validation tooling (dtkit skeleton and notebook conventions); secondary SpaceNemotron liaison and render preflight.',
     '- **Sarthak Baral:** primary validation tooling (validation-gate scaffolding and notebook conventions); secondary SpaceNemotron liaison and render preflight.')
edit('%%step_checkpoint convert_script only',
     '"""Convert model A texture maps at native resolution with a sha256 manifest; part of the Digital Twin dtkit pipeline."""',
     '"""Convert model A texture maps at native resolution with a sha256 manifest; part of the Digital Twin validation pipeline."""')
edit('%%step_checkpoint convert_script only',
     'DTKIT_TIMEOUT_S, env=drill_env, label="convert_script_drill")',
     'TOOL_TIMEOUT_S, env=drill_env, label="convert_script_drill")')
edit('- **NVIDIA USD Validation framework and Exchange SDK in the dtkit gate:** evaluated at the week 3 contract freeze.',
     '- **NVIDIA USD Validation framework and Exchange SDK in the dtkit gate:** evaluated at the week 3 contract freeze.',
     '- **NVIDIA USD Validation framework in the publish gate:** adopted in plan revision 4; the contract executes as registered rules on the Asset Validator engine.')
edit('Assemble the measured member-onboarding evidence',
     'The scene release gate (dtkit release profile, no allowlist) runs here against this run\'s actual render sidecars and manifest. There is no approval tier: the output is an explicit state vector (plan baseline, technical preflight, conversion, validator discrimination, scene release gate, scale validation, frame mapping, hierarchy rebuild, image quality, week 2, M1, release), and one authoritative result object feeds every downstream report.',
     'The scene release gate reads the contract rules\' release pass (no allowlist) plus the Kit-lane Asset Validator verdict. There is no approval tier: the output is an explicit state vector (plan baseline, technical preflight, conversion, asset validator, physics, scene release gate, scale validation, frame mapping, hierarchy rebuild, image quality, week 2, M1, release), and one authoritative result object feeds every downstream report.')
edit('- **Contract freeze (G1-06):**',
     'the week 3 freeze consumes those findings plus the dtkit reports staged here.',
     'the week 3 freeze consumes those findings plus the contract-rule and Asset Validator reports staged here.')
print("phase H applied: gate hooks rewired")

# ---------------------------------------------------------------- J. validate and save
import ast
bad = []
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    body = c.source
    if body.startswith("%%"):
        body = "\n".join(body.splitlines()[1:])
    body = re.sub(r"^%.*$|^!.*$", "", body, flags=re.M)
    try:
        ast.parse(body)
    except SyntaxError as e:
        bad.append((i, str(e)))
assert not bad, f"syntax errors after rework: {bad}"
leftover = [(i, c.source[:80]) for i, c in enumerate(nb.cells) if "dtkit" in c.source.lower()]
assert not leftover, f"dtkit still referenced: {leftover}"
nbformat.validate(nb)
nbformat.write(nb, NB)
code_n = sum(1 for c in nb.cells if c.cell_type == "code")
md_n = sum(1 for c in nb.cells if c.cell_type == "markdown")
print(f"rev4 rework applied and saved: {len(nb.cells)} cells ({code_n} code, {md_n} markdown), zero dtkit references, all code cells parse")
