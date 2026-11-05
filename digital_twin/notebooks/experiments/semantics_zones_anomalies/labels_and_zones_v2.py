# %% [markdown]
# # 1. Labels & Zones V2
# Extend G1-03 with explicit target-frame zones, boundary fixtures, full-body conservative clearance, component survey regions, and taxonomy and mask checks. Read real scene and mask artifacts through an input manifest. Preserve the historical v1 proof set and write all candidates into a new private output directory.
# This CPU audit consumes existing renders; it does not regenerate images or certify exact collision distances. A swept enclosing sphere against every target mesh bounding box gives conservative clearance: a clear result certifies separation under the stated rigid, static-target assumptions; a blocked result requires finer collision analysis. Optical visibility remains a separate measurement.
# The executed notebook is the run of record: the package batch script prepares the input manifest from the published release and executes this notebook in a scheduled CPU allocation. Edit this percent-format source and regenerate the notebook with jwst-nb; the protocol `labels_and_zones_v2.md` states the inputs, the declared exceptions and the acceptance rule.

# %% [markdown]
# ## Contents
# - [2. Setup & Inputs](#2-setup--inputs)
# - [3. Geometry & Taxonomy](#3-geometry--taxonomy)
# - [4. Zones & Frame Checks](#4-zones--frame-checks)
# - [5. Survey Regions & Visualization](#5-survey-regions--visualization)
# - [6. Inspector Clearance](#6-inspector-clearance)
# - [7. Rendered Label Checks](#7-rendered-label-checks)
# - [8. Acceptance & Evidence](#8-acceptance--evidence)

# %% [markdown]
# ## 2. Setup & Inputs
# ### 2.1 Imports & Parameters
# Set DT_V2_INPUTS to a JSON manifest conforming to labels_and_zones_v2.inputs.schema.json and DT_V2_OUTPUT to a new private attempt output directory. Paths in the manifest resolve relative to that manifest. Use a CPU allocation and the pinned `jwst-dt` kernel. Full and test modes use identical scientific inputs; test mode never substitutes for proof.

# %%
# Import the existing workstation stack and resolve every tuning knob before processing.
import getpass  # invoking account
import hashlib  # artifact identity
import itertools  # box corners
import json  # manifests
import os  # environment knobs
import platform  # runtime version
import random  # reproducible fixtures
import sys  # runtime identity
import time  # phase timing
from pathlib import Path  # filesystem paths
import jsonschema  # input contract validation
import matplotlib.pyplot as plt  # evidence plots
import numpy as np  # geometry arrays
import pandas as pd  # evidence tables
import psutil  # CPU telemetry
from dtlib import encounter_trajectory  # one bound for meshes and analytic shapes
from dtlib import report  # one-line definition reports
from IPython.display import display  # notebook tables
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # scene inspection and authoring
from tqdm.auto import tqdm  # progress

START = time.perf_counter()
print(f"Setup starting python={sys.executable} pid={os.getpid()} host={platform.node()}", flush=True)
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
TOL_M = float(os.environ.get("DT_V2_TOL_M", "0.000001"))
BOUNDARY_OFFSET_M = float(os.environ.get("DT_V2_BOUNDARY_OFFSET_M", "0.001"))
FIGURE_DPI = int(os.environ.get("DT_V2_FIGURE_DPI", "140"))
PLOT_POINTS = int(os.environ.get("DT_V2_PLOT_POINTS", "48"))
HEARTBEAT_S = float(os.environ.get("DT_V2_HEARTBEAT_S", "5"))
NEGATIVE_CONTROL_RATIO = float(os.environ.get("DT_V2_NEGATIVE_CONTROL_RATIO", "0.5"))
DISTANCE_CHUNK = int(os.environ.get("DT_V2_DISTANCE_CHUNK", "5000"))
SHELL_DIRECTIONS = int(os.environ.get("DT_V2_SHELL_DIRECTIONS", "20000"))
SOURCE_PATH = Path(os.environ.get('DT_V2_SOURCE', __file__ if '__file__' in globals() else 'labels_and_zones_v2.py')).resolve()
INPUT_PATH = Path(os.environ["DT_V2_INPUTS"]).expanduser().resolve()
OUTPUT = Path(os.environ["DT_V2_OUTPUT"]).expanduser().resolve()
random.seed(SEED)
np.random.seed(SEED)
if RUN_MODE not in {"full", "test"} or not (0 < TOL_M < BOUNDARY_OFFSET_M):
    raise ValueError("Expected full/test mode and 0 < DT_V2_TOL_M < DT_V2_BOUNDARY_OFFSET_M")
if PLOT_POINTS < 4 or HEARTBEAT_S <= 0:
    raise ValueError("Plot resolution and heartbeat cadence must be positive and usable")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Execute this audit in a scheduled CPU allocation; see student_README.md section 6.1")
private_roots = (Path.home().resolve(), Path('/data/scratch2') / getpass.getuser(), Path('/data/scratch') / getpass.getuser())
if not any(OUTPUT.is_relative_to(p) for p in private_roots) or OUTPUT == INPUT_PATH.parent:
    raise ValueError("DT_V2_OUTPUT must be a separate private attempt output directory")
print(f"Setup mode={RUN_MODE} seed={SEED} python={platform.python_version()} usd={Usd.GetVersion()} job={os.environ['SLURM_JOB_ID']} output={OUTPUT} negative_control_ratio={NEGATIVE_CONTROL_RATIO} distance_chunk={DISTANCE_CHUNK} shell_directions={SHELL_DIRECTIONS}", flush=True)

# %% [markdown]
# ### 2.2 Evidence Helpers
# #### 2.2.1 Atomic Artifacts & Progress
# Record input hashes, per-phase telemetry, and all acceptance findings. Create a fresh output directory to prevent accidental replacement of another run. Read-only USD geometry inspection and existing-mask analysis need no GPU context.

# %%
# Define evidence and geometry helpers without starting scene work.
ARTIFACTS = []
INPUTS = []
GATES = []
TELEMETRY = []
PROCESS = psutil.Process()

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def resolve_input(value):
    path = Path(value).expanduser()
    path = (INPUT_PATH.parent / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Required real input is unavailable: {path}")
    if not any(row['path'] == str(path) for row in INPUTS):
        INPUTS.append({'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size})
        print(f"Input path={path} bytes={path.stat().st_size} sha256={INPUTS[-1]['sha256']}", flush=True)
    return path

def save_json(name, value):
    path = OUTPUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
    ARTIFACTS.append(path)
    print(f"Saved path={path} bytes={path.stat().st_size}", flush=True)
    return path

def save_table(name, rows):
    frame = pd.DataFrame(rows)
    path = OUTPUT / name
    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)
    ARTIFACTS.append(path)
    display(frame)
    return frame

def gate(name, condition, detail):
    GATES.append({'gate': name, 'verdict': 'BLOCKED' if condition is None else ('PASS' if condition else 'FAIL'), 'detail': detail})
    print(f"Gate name={name} verdict={GATES[-1]['verdict']} detail={detail}", flush=True)

def sample(phase):
    io = PROCESS.io_counters()
    net = psutil.net_io_counters()
    TELEMETRY.append({'phase': phase, 'elapsed_s': time.perf_counter() - START, 'cpu_s': sum(PROCESS.cpu_times()[:2]), 'rss_bytes': PROCESS.memory_info().rss, 'read_bytes': io.read_bytes, 'write_bytes': io.write_bytes, 'host_network_bytes': net.bytes_sent + net.bytes_recv, 'gpu_context_opened': False})
    print(f"Progress phase={phase} elapsed_s={TELEMETRY[-1]['elapsed_s']:.3f} rss_bytes={TELEMETRY[-1]['rss_bytes']}", flush=True)

def inherited_label(prim, attribute):
    while prim and not prim.IsPseudoRoot():
        value = prim.GetAttribute(attribute).Get()
        if value:
            return str(value)
        prim = prim.GetParent()
    return ''

def corners(lo, hi):
    return np.array(list(itertools.product(*zip(lo, hi))), dtype=float)

def transform_points(points, matrix):
    return np.array([tuple(matrix.Transform(Gf.Vec3d(*map(float, p)))) for p in points])

def classify_sphere(points, centre, radius, tolerance):
    signed = np.linalg.norm(np.asarray(points) - centre, axis=-1) - radius
    return np.where(signed < -tolerance, 'inside', np.where(signed > tolerance, 'outside', 'boundary'))

def segment_hits_boxes(start, end, lows, highs, expansion):
    low, high = lows - expansion, highs + expansion
    enter, leave = np.zeros(len(low)), np.ones(len(low))
    valid = np.ones(len(low), dtype=bool)
    delta = np.asarray(end) - start
    for axis in range(3):
        if delta[axis] == 0:
            valid &= (start[axis] >= low[:, axis]) & (start[axis] <= high[:, axis])
        else:
            a = (low[:, axis] - start[axis]) / delta[axis]
            b = (high[:, axis] - start[axis]) / delta[axis]
            enter = np.maximum(enter, np.minimum(a, b))
            leave = np.minimum(leave, np.maximum(a, b))
    return valid & (enter <= leave)

report.defined("HELPERS", evidence="digest resolve_input save_json save_table gate sample", geometry="inherited_label corners transform_points classify_sphere segment_hits_boxes", segment_contact="boundary contact counts as a hit")

# %% [markdown]
# ### 2.3 Input Contract & Provenance
# Read stable class identifiers from the supplied taxonomy. Require explicit explanations for optional classes and additional subtrees. Keep zone assumptions, component selection, minimum clearance, and optical criteria in the input manifest rather than embedding scientific content in source.

# %%
# Validate the manifest before creating a run directory.
print(f"Input contract starting manifest={INPUT_PATH} source={SOURCE_PATH}", flush=True)
SPEC = json.loads(INPUT_PATH.read_text())
SCHEMA_PATH = SOURCE_PATH.with_name('labels_and_zones_v2.inputs.schema.json')
jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text())).validate(SPEC)
if not {'keep_out', 'standoff', 'approach'} <= {zone['role'] for zone in SPEC['zones'].values()}:
    raise ValueError('Declare keep_out, standoff, and approach roles explicitly')
if len({entry['view'] for entry in SPEC['masks']}) != len(SPEC['masks']):
    raise ValueError('Render view identifiers must be unique')
required = {'scene', 'target_prim', 'taxonomy', 'required_subtrees', 'optional_classes', 'extra_subtrees', 'instance_exceptions', 'zones', 'survey_regions', 'inspector', 'trajectory', 'clearance_m', 'clearance_evidence', 'masks'}
if required - SPEC.keys():
    raise ValueError(f"Missing manifest fields: {sorted(required - SPEC.keys())}")
if not SPEC['clearance_evidence'] or not np.isfinite(SPEC['clearance_m']) or SPEC['clearance_m'] < 0:
    raise ValueError('Clearance must be finite, nonnegative, and supported by evidence')
OUTPUT.mkdir(parents=True, exist_ok=False)
resolve_input(str(INPUT_PATH))
resolve_input(str(SOURCE_PATH))
resolve_input(str(SCHEMA_PATH))
SCENE_PATH = resolve_input(SPEC['scene'])
TAXONOMY_PATH = resolve_input(SPEC['taxonomy'])
TAXONOMY = json.loads(TAXONOMY_PATH.read_text())
CLASSES = TAXONOMY['classes']
ATTRIBUTE = TAXONOMY['label_attribute']
exception_ids = [item['renderer_id'] for item in SPEC['instance_exceptions']]
if len(exception_ids) != len(set(exception_ids)) or any(item['class'] not in CLASSES for item in SPEC['instance_exceptions']):
    raise ValueError('Instance exceptions need unique renderer IDs and a taxonomy class each')
stage = Usd.Stage.Open(str(SCENE_PATH))
if stage is None:
    raise RuntimeError(f"USD stage could not open: {SCENE_PATH}")
for layer in tqdm(stage.GetUsedLayers(), desc='Scene layers'):
    if layer.realPath:
        resolve_input(layer.realPath)
TARGET = stage.GetPrimAtPath(SPEC['target_prim'])
if not TARGET:
    raise ValueError(f"Target prim missing: {SPEC['target_prim']}")
UNIT_M = float(UsdGeom.GetStageMetersPerUnit(stage))
XCACHE = UsdGeom.XformCache(Usd.TimeCode.Default())
TARGET_WORLD = XCACHE.GetLocalToWorldTransform(TARGET)
TARGET_INVERSE = TARGET_WORLD.GetInverse()
target_basis = np.array(TARGET_WORLD)[:3, :3]
if not np.allclose(target_basis @ target_basis.T, np.eye(3), rtol=0, atol=TOL_M):
    raise ValueError('Target frame must be rigid; bake scale/shear into geometry before this audit')
if not np.isfinite(UNIT_M) or UNIT_M <= 0 or abs(TARGET_WORLD.GetDeterminant()) == 0:
    raise ValueError('Invalid scene units or singular target frame')
save_json('inputs.json', INPUTS)
save_json('configuration.json', {'input': SPEC, 'mode': RUN_MODE, 'seed': SEED, 'tolerance_m': TOL_M, 'boundary_offset_m': BOUNDARY_OFFSET_M, 'job_id': os.environ['SLURM_JOB_ID'], 'python': sys.version, 'usd': list(Usd.GetVersion()), 'numpy': np.__version__, 'source_sha256': digest(SOURCE_PATH)})
sample('inputs')
print(f"Input contract valid scene={SCENE_PATH} target={TARGET.GetPath()} unit_m={UNIT_M} classes={len(CLASSES)} zones={len(SPEC['zones'])} views={len(SPEC['masks'])} optional_classes={sorted(SPEC['optional_classes'])} instance_exceptions={[item['renderer_id'] for item in SPEC['instance_exceptions']]} hashed_inputs={len(INPUTS)}", flush=True)

# %% [markdown]
# ## 3. Geometry & Taxonomy
# ### 3.1 Full Mesh Inventory
# Transform every active target mesh vertex into the declared target frame. Preserve full geometry for bounding calculations and include thin meshes. Reject animated geometry because this audit certifies only a static target. Stable component and instance identifiers use full prim paths scoped to the input scene hash.

# %%
# Inventory complete target geometry and compare inherited labels with the vocabulary.
print(f"Geometry inventory starting target={TARGET.GetPath()} label_attribute={ATTRIBUTE} heartbeat_s={HEARTBEAT_S}", flush=True)
MESHES = []
EXCLUDED_VOLUMES = []
last_heartbeat = time.perf_counter()
for prim in tqdm(list(Usd.PrimRange(TARGET, Usd.TraverseInstanceProxies())), desc='Target geometry'):
    if inherited_label(prim, ATTRIBUTE) in TAXONOMY.get('zone_classes', {}):
        EXCLUDED_VOLUMES.append({'path': str(prim.GetPath()), 'reason': 'Declared safety/task volume, not spacecraft surface geometry'})
        continue
    if prim.IsActive() and prim.IsA(UsdGeom.Boundable) and not prim.IsA(UsdGeom.Mesh):
        raise ValueError(f'Convert non-mesh target geometry before auditing: {prim.GetPath()}')
    if not prim.IsActive() or not prim.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(prim)
    if mesh.GetPointsAttr().ValueMightBeTimeVarying():
        raise ValueError(f"Animated mesh requires temporal clearance analysis: {prim.GetPath()}")
    ancestor = prim
    while ancestor and not ancestor.IsPseudoRoot():
        if UsdGeom.Xformable(ancestor) and UsdGeom.Xformable(ancestor).TransformMightBeTimeVarying():
            raise ValueError(f"Animated transform requires temporal clearance analysis: {ancestor.GetPath()}")
        ancestor = ancestor.GetParent()
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError(f"Invalid points on mesh {prim.GetPath()}")
    local = transform_points(points, XCACHE.GetLocalToWorldTransform(prim) * TARGET_INVERSE) * UNIT_M
    label = inherited_label(prim, ATTRIBUTE)
    owner = prim
    while owner.GetParent() and owner.GetParent() != TARGET and inherited_label(owner.GetParent(), ATTRIBUTE) == label:
        owner = owner.GetParent()
    MESHES.append({'path': str(prim.GetPath()), 'class': label, 'component_id': str(owner.GetPath()), 'instance_id': str(prim.GetPath()), 'min_m': local.min(axis=0).tolist(), 'max_m': local.max(axis=0).tolist(), 'vertices': len(points)})
    if time.perf_counter() - last_heartbeat >= HEARTBEAT_S:
        sample('geometry')
        last_heartbeat = time.perf_counter()
if not MESHES:
    raise ValueError('The target subtree has no mesh geometry')
LOW = np.array([row['min_m'] for row in MESHES])
HIGH = np.array([row['max_m'] for row in MESHES])
CENTRE = (LOW.min(axis=0) + HIGH.max(axis=0)) / 2
RADIUS_M = float(np.linalg.norm(HIGH.max(axis=0) - LOW.min(axis=0)) / 2)
MESH_TABLE = save_table('mesh_inventory.csv', MESHES)
save_table('excluded_volumes.csv', EXCLUDED_VOLUMES)
save_json('component_instances_v2.json', {'schema': 'labels-zones-component-instances-v2', 'scene_sha256': digest(SCENE_PATH), 'target_prim': str(TARGET.GetPath()), 'meshes': MESHES})
print(f"Geometry meshes={len(MESHES)} centre_m={CENTRE.tolist()} radius_m={RADIUS_M}")

# %% [markdown]
# ### 3.2 Required Classes & Explained Exceptions
# Require every class unless a documented optional-class exception exists. Additional taxonomy subtrees need their own explanation. Preserve class IDs exactly, and reject labels that are absent from the taxonomy.

# %%
# Score vocabulary coverage independently of the older aggregate coverage gate.
print(f"Taxonomy audit starting classes={len(CLASSES)} labelled_meshes={len(MESHES)} optional_classes={SPEC['optional_classes']}", flush=True)
ids = [entry['id'] for entry in CLASSES.values()]
present = {row['class'] for row in MESHES}
unknown = sorted(present - set(CLASSES))
optional = SPEC['optional_classes']
extra = SPEC['extra_subtrees']
subtrees = {entry['subtree'] for entry in CLASSES.values()}
required_subtrees = set(SPEC['required_subtrees'])
exceptions_ok = all(isinstance(reason, str) and reason.strip() for reason in [*optional.values(), *extra.values()]) and set(optional) <= set(CLASSES) and set(extra) <= subtrees
unexplained = sorted(subtrees - required_subtrees - set(extra))
missing = sorted(set(CLASSES) - set(optional) - present)
gate('taxonomy_ids', all(type(i) is int and i >= 0 for i in ids) and len(ids) == len(set(ids)) and TAXONOMY['background_id'] not in ids, 'Unique integer class IDs distinct from background')
gate('taxonomy_subtrees', bool(required_subtrees) and required_subtrees <= subtrees and not unexplained and exceptions_ok, f"unexplained={unexplained}")
gate('geometry_labels', not unknown and not missing, f"unknown={unknown}; missing_required={missing}")
save_table('taxonomy_audit.csv', [{'class': name, 'id': entry['id'], 'subtree': entry['subtree'], 'present': name in present, 'optional_reason': optional.get(name, ''), 'extra_subtree_reason': extra.get(entry['subtree'], '')} for name, entry in CLASSES.items()])
sample('taxonomy')
print(f"Taxonomy audit done present={len(present)} unknown={unknown} missing_required={missing} optional_absent={sorted(set(optional) - present)} unexplained_subtrees={unexplained}", flush=True)

# %% [markdown]
# ## 4. Zones & Frame Checks
# ### 4.1 Target-Relative Candidate Layer
# Create a separate candidate zone subtree beneath the target. Apply the measured centre and unit conversion explicitly. Spherical approach envelopes remain conservative assumptions, not directional corridor models. Store their meaning and provenance in the manifest and USD attributes; never silently replace the original zones.

# %%
# Author translated zones and validate their source parameters.
print(f"Zone authoring starting zones={sorted(SPEC['zones'])} target_radius_m={RADIUS_M} centre_m={CENTRE.tolist()} unit_m={UNIT_M}", flush=True)
ZONE_PATH = OUTPUT / 'zones_v2.usda'
zone_layer = Usd.Stage.CreateInMemory()
UsdGeom.SetStageUpAxis(zone_layer, UsdGeom.GetStageUpAxis(stage))
UsdGeom.SetStageMetersPerUnit(zone_layer, UNIT_M)
zone_root = str(TARGET.GetPath()) + '/InspectionZonesV2'
if stage.GetPrimAtPath(zone_root):
    raise ValueError(f"Candidate zone root already exists: {zone_root}")
UsdGeom.Scope.Define(zone_layer, zone_root)
ZONE_ROWS = []
if not SPEC['zones']:
    raise ValueError('At least one documented zone is required')
for name, spec in tqdm(SPEC['zones'].items(), desc='Zone authoring'):
    if not Sdf.Path.IsValidIdentifier(name) or not spec['assumption'] or not spec['role']:
        raise ValueError(f"Zone requires a valid prim identifier, role and assumption: {name}")
    ratio = float(spec['envelope_ratio'])
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"Invalid envelope ratio: {name}")
    radius = RADIUS_M * ratio
    if spec['role'] == 'keep_out':
        gate('keep_out_encloses_target:' + name, radius >= RADIUS_M + TOL_M, 'Conservative full target bounding sphere containment')
    if radius <= BOUNDARY_OFFSET_M:
        raise ValueError(f'Zone radius must exceed boundary fixture offset: {name}')
    sphere = UsdGeom.Sphere.Define(zone_layer, zone_root + '/' + name)
    sphere.GetRadiusAttr().Set(radius / UNIT_M)
    sphere.AddTranslateOp().Set(Gf.Vec3d(*map(float, CENTRE / UNIT_M)))
    sphere.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    for key, value in {'zone:role': spec['role'], 'zone:assumption': spec['assumption'], 'zone:frame': str(TARGET.GetPath())}.items():
        sphere.GetPrim().CreateAttribute(key, Sdf.ValueTypeNames.String).Set(value)
    sphere.GetPrim().CreateAttribute('zone:radiusMeters', Sdf.ValueTypeNames.Double).Set(radius)
    ZONE_ROWS.append({'name': name, 'path': str(sphere.GetPath()), 'role': spec['role'], 'radius_m': radius, 'centre_m': CENTRE.tolist(), 'assumption': spec['assumption']})
zone_layer.GetRootLayer().Export(str(ZONE_PATH.with_suffix('.tmp.usda')))
ZONE_PATH.with_suffix('.tmp.usda').replace(ZONE_PATH)
ARTIFACTS.append(ZONE_PATH)
CANDIDATE_PATH = OUTPUT / 'scene_zones_v2_candidate.usda'
candidate = Usd.Stage.CreateInMemory()
candidate.GetRootLayer().subLayerPaths = [str(ZONE_PATH), str(SCENE_PATH)]
UsdGeom.SetStageMetersPerUnit(candidate, UNIT_M)
UsdGeom.SetStageUpAxis(candidate, UsdGeom.GetStageUpAxis(stage))
if stage.GetDefaultPrim():
    candidate.SetDefaultPrim(candidate.GetPrimAtPath(stage.GetDefaultPrim().GetPath()))
candidate.GetRootLayer().Export(str(CANDIDATE_PATH.with_suffix('.tmp.usda')))
CANDIDATE_PATH.with_suffix('.tmp.usda').replace(CANDIDATE_PATH)
ARTIFACTS.append(CANDIDATE_PATH)
save_table('zones.csv', ZONE_ROWS)
print(f"Candidate layer={ZONE_PATH} scene={CANDIDATE_PATH}")

# %% [markdown]
# ### 4.2 Boundary Fixtures & Frame Invariance
# Test inside, boundary, and outside points along each signed target axis. Verify the reloaded authored sphere and its actual composed transform. Apply a seeded rigid frame change and demand identical classifications after the inverse transform. Check required zone ordering through explicit contains relationships.

# %%
# Verify the saved candidate rather than only the in-memory authoring values.
print(f"Candidate verification starting candidate={CANDIDATE_PATH} zones={len(ZONE_ROWS)} offset_m={BOUNDARY_OFFSET_M} tolerance_m={TOL_M} seed={SEED}", flush=True)
checked = Usd.Stage.Open(str(CANDIDATE_PATH))
checked_cache = UsdGeom.XformCache()
FIXTURES = []
rng = np.random.default_rng(SEED)
rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
rotation[:, 0] *= np.linalg.det(rotation)
shift = rng.normal(size=3) * RADIUS_M
for row in tqdm(ZONE_ROWS, desc='Boundary fixtures'):
    prim = checked.GetPrimAtPath(row['path'])
    sphere = UsdGeom.Sphere(prim)
    world = checked_cache.GetLocalToWorldTransform(prim)
    observed_centre = np.array(world.ExtractTranslation())
    expected_centre = np.array(TARGET_WORLD.Transform(Gf.Vec3d(*map(float, CENTRE / UNIT_M))))
    authored_radius = float(sphere.GetRadiusAttr().Get()) * UNIT_M
    gate('zone_geometry:' + row['name'], bool(np.allclose(observed_centre, expected_centre, rtol=0, atol=TOL_M / UNIT_M)) and abs(authored_radius - row['radius_m']) <= TOL_M, row['path'])
    for direction in np.concatenate([np.eye(3), -np.eye(3)]):
        for sign, expected in [(-1, 'inside'), (0, 'boundary'), (1, 'outside')]:
            local_point = direction * (authored_radius + sign * BOUNDARY_OFFSET_M)
            world_point = transform_points([local_point / UNIT_M], world)[0]
            recovered = transform_points([world_point], world.GetInverse())[0] * UNIT_M
            moved_matrix = Gf.Matrix4d(1)
            moved_matrix.SetRotate(Gf.Rotation(Gf.Vec3d(*map(float, rotation[:, 0])), float(rng.uniform(-180, 180))))
            moved_matrix.SetTranslateOnly(Gf.Vec3d(*map(float, shift / UNIT_M)))
            moved_point = transform_points([world_point], moved_matrix)[0]
            recovered_moved = transform_points([moved_point], (world * moved_matrix).GetInverse())[0] * UNIT_M
            actual = str(classify_sphere(recovered, np.zeros(3), authored_radius, TOL_M))
            moved = str(classify_sphere(recovered_moved, np.zeros(3), authored_radius, TOL_M))
            FIXTURES.append({'zone': row['name'], 'direction': direction.tolist(), 'expected': expected, 'actual': actual, 'after_frame_change': moved, 'pass': actual == expected == moved})
    for inner in SPEC['zones'][row['name']].get('contains', []):
        inner_rows = [r for r in ZONE_ROWS if r['name'] == inner]
        gate('zone_order:' + row['name'] + ':' + inner, bool(inner_rows) and row['radius_m'] > inner_rows[0]['radius_m'] + TOL_M, 'Strict nested-envelope order')
gate('boundary_fixtures', all(row['pass'] for row in FIXTURES), 'Reloaded USD, signed axes, and rigid frame changes')
save_table('boundary_fixtures.csv', FIXTURES)
sample('zones')
print(f"Candidate verification done fixtures={len(FIXTURES)} fixture_failures={sum(not row['pass'] for row in FIXTURES)}", flush=True)

# %% [markdown]
# ## 5. Survey Regions & Visualization
# ### 5.1 Component Surface Registry
# Associate each survey region with explicit taxonomy classes and the complete set of matching mesh paths. Record a component bounding region separately from its optical visibility criteria. These regions describe task surfaces; they do not weaken safety boundaries or claim visibility from a particular camera.

# %%
# Derive distinct survey regions from component geometry and preserve optical criteria as a separate contract.
print(f"Survey registry starting regions={sorted(SPEC['survey_regions'])} meshes={len(MESHES)}", flush=True)
SURVEYS = []
for name, spec in tqdm(SPEC['survey_regions'].items(), desc='Survey regions'):
    selected = [i for i, row in enumerate(MESHES) if row['class'] in spec['classes']]
    valid = bool(selected) and bool(spec['optical_criteria']) and set(spec['classes']) <= set(CLASSES)
    gate('survey:' + name, valid, f"meshes={len(selected)}; optical criteria recorded, not evaluated")
    if valid:
        SURVEYS.append({'name': name, 'classes': spec['classes'], 'mesh_paths': [MESHES[i]['path'] for i in selected], 'min_m': LOW[selected].min(axis=0).tolist(), 'max_m': HIGH[selected].max(axis=0).tolist(), 'optical_criteria': spec['optical_criteria'], 'visibility_status': 'NOT_EVALUATED'})
gate('survey_registry', bool(SURVEYS), 'At least one component-grounded survey region')
save_json('surface_registry_v2.json', {'schema': 'surface-registry-v2', 'frame': str(TARGET.GetPath()), 'regions': SURVEYS})
print(f"Survey regions={len(SURVEYS)}")

# %% [markdown]
# ### 5.2 Geometry & Zone Overlay
# Display every mesh bounding box, the target axes, and the centred zone shells. Bounding boxes conservatively represent geometry in this diagnostic; they are not a photorealistic spacecraft render.

# %%
# Draw a traceable 3D diagnostic without opening a renderer context.
print(f"Overlay starting mesh_boxes={len(LOW)} zones={len(ZONE_ROWS)} surveys={len(SURVEYS)} plot_points={PLOT_POINTS} dpi={FIGURE_DPI}", flush=True)
plt.rcParams.update({'figure.facecolor': '#121212', 'axes.facecolor': '#121212', 'text.color': '#e8e8e8', 'axes.labelcolor': '#e8e8e8', 'xtick.color': '#e8e8e8', 'ytick.color': '#e8e8e8'})
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
for lo, hi in zip(LOW, HIGH):
    pts = corners(lo, hi)
    for a, b in itertools.combinations(range(len(pts)), 2):
        if np.count_nonzero(pts[a] != pts[b]) == 1:
            ax.plot(*np.array([pts[a], pts[b]]).T, color='#3a3a3a', linewidth=0.5)
theta = np.linspace(0, 2 * np.pi, PLOT_POINTS)
for row in ZONE_ROWS:
    ax.plot(CENTRE[0] + row['radius_m'] * np.cos(theta), CENTRE[1] + row['radius_m'] * np.sin(theta), np.full_like(theta, CENTRE[2]), label=row['name'])
for survey in SURVEYS:
    pts = corners(survey['min_m'], survey['max_m'])
    ax.scatter(*pts.T, label=survey['name'])
for index, name in enumerate('XYZ'):
    axis = np.eye(3)[index] * RADIUS_M
    ax.quiver(0, 0, 0, *axis, color='#76b900')
    ax.text(*axis, name)
ax.set(xlabel='Target X (m)', ylabel='Target Y (m)', zlabel='Target Z (m)')
ax.set_box_aspect((1, 1, 1))
limit = max(r['radius_m'] for r in ZONE_ROWS)
ax.set_xlim(CENTRE[0] - limit, CENTRE[0] + limit)
ax.set_ylim(CENTRE[1] - limit, CENTRE[1] + limit)
ax.set_zlim(CENTRE[2] - limit, CENTRE[2] + limit)
ax.legend()
figure_path = OUTPUT / 'zones_v2.png'
fig.savefig(figure_path, dpi=FIGURE_DPI)
ARTIFACTS.append(figure_path)
save_json('zones_v2.sidecar.json', {'mesh_inventory': 'mesh_inventory.csv', 'zones': ZONE_ROWS, 'surveys': SURVEYS, 'frame': str(TARGET.GetPath()), 'representation': 'all mesh bounding boxes'})
plt.show()
sample('visualization')
print(f"Overlay saved figure={figure_path} bytes={figure_path.stat().st_size}", flush=True)

# %% [markdown]
# ## 6. Inspector Clearance
# ### 6.1 Full-Body Envelope & Continuous Sweep
# Read the complete inspector mesh geometry in its declared body frame and bound its radius about the trajectory origin. Expand each target mesh box by that radius plus the documented clearance. Intersect entire trajectory segments against these expanded boxes, including zero-length segments and contact. This covers all body orientations conservatively and prevents a thin structure being skipped between waypoints. A possible intersection is a failed conservative clearance gate, not proof of an exact mesh collision.

# %%
# Require actual inspector geometry and trajectory evidence instead of guessing inspector size.
print(f"Clearance starting inspector={SPEC['inspector']} trajectory={SPEC['trajectory']} clearance_m={SPEC['clearance_m']}", flush=True)
CLEARANCE_ROWS = []
if SPEC['inspector'] is None or SPEC['trajectory'] is None:
    gate('swept_clearance', None, 'Supply inspector scene/body prim and trajectory CSV to measure full-body clearance')
else:
    inspector_spec = SPEC['inspector']
    inspector_path = resolve_input(inspector_spec['scene'])
    inspector_stage = Usd.Stage.Open(str(inspector_path))
    if inspector_stage is None:
        raise ValueError(f"Inspector stage failed to open: {inspector_path}")
    body = inspector_stage.GetPrimAtPath(inspector_spec['body_prim'])
    if not body:
        raise ValueError('Inspector body prim is missing')
    icache = UsdGeom.XformCache()
    inverse_body = icache.GetLocalToWorldTransform(body).GetInverse()
    iunit = float(UsdGeom.GetStageMetersPerUnit(inspector_stage))
    body_basis = np.array(icache.GetLocalToWorldTransform(body))[:3, :3]
    if not np.isfinite(iunit) or iunit <= 0 or not np.allclose(body_basis @ body_basis.T, np.eye(3), rtol=0, atol=TOL_M):
        raise ValueError('Inspector body frame must be rigid with positive finite units')
    inspector_radius = 0.0
    inspector_meshes = 0
    inspector_shapes = 0
    inspector_emitters = 0
    for prim in tqdm(list(Usd.PrimRange(body, Usd.TraverseInstanceProxies())), desc='Inspector geometry'):
        if prim.IsActive() and prim.IsA(UsdLux.BoundableLightBase):
            # a lamp's emitter is not collision geometry, but its extent still counts toward the swept radius, which only makes the check stricter
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
            if extent is None or len(extent) != 2:
                raise ValueError(f'Inspector light has no computable extent: {prim.GetPath()}')
            local = transform_points(np.asarray(list(itertools.product(*zip(extent[0], extent[1], strict=True)))), icache.GetLocalToWorldTransform(prim) * inverse_body) * iunit
            inspector_radius = max(inspector_radius, float(np.linalg.norm(local, axis=1).max()))
            inspector_emitters += 1
            continue
        if prim.IsActive() and prim.IsA(UsdGeom.Boundable) and not prim.IsA(UsdGeom.Gprim):
            raise ValueError(f'Convert instanced inspector geometry before auditing: {prim.GetPath()}')
        if prim.IsA(UsdGeom.Gprim) and prim.IsActive():
            ancestor = prim
            while ancestor and not ancestor.IsPseudoRoot():
                if UsdGeom.Xformable(ancestor) and UsdGeom.Xformable(ancestor).TransformMightBeTimeVarying():
                    raise ValueError('Animated inspector transforms require a deployment envelope')
                ancestor = ancestor.GetParent()
            # a mesh gives its vertices and an analytic shape the corners of its computed extent, which enclose it
            points = encounter_trajectory.gprim_local_points(prim)
            if points.ndim != 2 or not len(points) or not np.isfinite(points).all():
                raise ValueError(f"Invalid inspector geometry: {prim.GetPath()}")
            local = transform_points(points, icache.GetLocalToWorldTransform(prim) * inverse_body) * iunit
            inspector_radius = max(inspector_radius, float(np.linalg.norm(local, axis=1).max()))
            if prim.IsA(UsdGeom.Mesh):
                inspector_meshes += 1
            else:
                inspector_shapes += 1
    if not inspector_meshes + inspector_shapes or inspector_radius <= 0:
        raise ValueError('No usable full inspector geometry')
    print(f"Inspector geometry meshes={inspector_meshes} shapes={inspector_shapes} emitters={inspector_emitters} radius_about_body_origin_m={inspector_radius:.4f} unit_m={iunit}", flush=True)
    for layer in inspector_stage.GetUsedLayers():
        if layer.realPath:
            resolve_input(layer.realPath)
    trajectory = pd.read_csv(resolve_input(SPEC['trajectory']))
    points = trajectory[['x_m', 'y_m', 'z_m']].to_numpy(float)
    times = trajectory['time_s'].to_numpy(float)
    if len(points) < 2 or not np.isfinite(points).all() or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Trajectory requires finite target-frame positions and strictly increasing times')
    margin = inspector_radius + float(SPEC['clearance_m']) + TOL_M

    def sweep_segments(path, desc, per_segment=True):
        """The segments of a body-origin path whose sweep meets an expanded target mesh box, per segment or as a count and a mask of the boxes met."""
        contacts, met, meeting = {}, np.zeros(len(LOW), dtype=bool), 0
        last_heartbeat = time.perf_counter()
        for index in tqdm(range(len(path) - 1), desc=desc):
            hits = segment_hits_boxes(path[index], path[index + 1], LOW, HIGH, margin)
            if hits.any():
                meeting += 1
                met |= hits
                if per_segment:
                    contacts[index] = np.flatnonzero(hits)
            if time.perf_counter() - last_heartbeat >= HEARTBEAT_S:
                sample('clearance')
                last_heartbeat = time.perf_counter()
        return contacts if per_segment else (meeting, met)

    CONTACTS = sweep_segments(points, 'Continuous swept clearance')
    # each step's distance to the nearest target mesh box, Euclidean for the physical clearance and per axis for the gate,
    # whose expanded boxes a point enters exactly when it is within the margin of a box along every axis
    step_box_m, step_gate_m = np.empty(len(points)), np.empty(len(points))
    step_box_mesh, step_gate_mesh = np.empty(len(points), dtype=int), np.empty(len(points), dtype=int)
    for start in tqdm(range(0, len(points), DISTANCE_CHUNK), desc='Step to mesh-box distance'):
        chunk = points[start:start + DISTANCE_CHUNK, None, :]
        gap = np.maximum(np.maximum(LOW[None] - chunk, chunk - HIGH[None]), 0.0)
        euclidean, per_axis = np.sqrt((gap * gap).sum(axis=2)), gap.max(axis=2)
        step_box_m[start:start + len(chunk)], step_box_mesh[start:start + len(chunk)] = euclidean.min(axis=1), euclidean.argmin(axis=1)
        step_gate_m[start:start + len(chunk)], step_gate_mesh[start:start + len(chunk)] = per_axis.min(axis=1), per_axis.argmin(axis=1)
    for index in range(len(points) - 1):
        hits = CONTACTS.get(index, ())
        CLEARANCE_ROWS.append({'segment': index, 'time_start_s': times[index], 'time_end_s': times[index + 1], 'clear': not len(hits), 'possible_contact_meshes': [MESHES[i]['path'] for i in hits], 'inspector_radius_m': inspector_radius, 'clearance_m': SPEC['clearance_m'], 'start_box_distance_m': step_box_m[index], 'start_gate_distance_m': step_gate_m[index]})
    gate('swept_clearance', all(row['clear'] for row in CLEARANCE_ROWS), 'Conservative continuous static-target clearance; piecewise-linear body-origin trajectory')
    save_table('swept_clearance.csv', CLEARANCE_ROWS)
sample('clearance')
print(f"Clearance done verdict={GATES[-1]['verdict']} segments={len(CLEARANCE_ROWS)} blocked_segments={sum(not row['clear'] for row in CLEARANCE_ROWS)}", flush=True)

# %% [markdown]
# ### 6.2 Path Scope
# State what the swept verdict covers, in the physical and in the gate's own terms. Physically, the inspector's enclosing sphere keeps the step's Euclidean distance to the nearest mesh box less its radius. The gate instead expands every box by the margin along each axis, so it can fail only for a body origin within the reach of those expanded boxes from the zone centre, and a point's standing against it is its per-axis distance to the nearest box. Record both, the reach, the share of each zone shell that falls inside an expanded box over seeded directions, and the clearance any path outside the standoff shell keeps by construction: every mesh box lies inside the target bounding sphere, so a body origin outside the standoff shell is at least the standoff radius less the target radius from every box.

# %%
# measure where the recorded path flies relative to the zone shells, the target mesh boxes and the gate's expanded boxes
print(f"Scope starting zones={len(ZONE_ROWS)} mesh_boxes={len(LOW)} chunk={DISTANCE_CHUNK} target_radius_m={RADIUS_M} shell_directions={SHELL_DIRECTIONS}", flush=True)
SCOPE = {}
if SPEC['trajectory'] is None:
    gate('standoff_shell_clearance_bound', None, 'Supply inspector geometry and a trajectory to bound clearance at the standoff shell')
else:
    radial = np.linalg.norm(points - CENTRE, axis=1)
    closest, gate_closest = int(np.argmin(step_box_m)), int(np.argmin(step_gate_m))
    expanded_low, expanded_high = LOW - margin, HIGH + margin
    reach = float(np.linalg.norm(np.maximum(np.abs(expanded_low - CENTRE), np.abs(expanded_high - CENTRE)), axis=1).max())
    directions = np.random.default_rng(SEED).normal(size=(SHELL_DIRECTIONS, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    shell_fraction = {}
    for row in tqdm(ZONE_ROWS, desc='Shell directions inside expanded boxes'):
        shell = CENTRE + row['radius_m'] * directions
        inside = ((shell[:, None, :] >= expanded_low[None]) & (shell[:, None, :] <= expanded_high[None])).all(axis=2).any(axis=1)
        shell_fraction[row['name']] = float(inside.mean())
    standoff = next(row for row in ZONE_ROWS if row['role'] == 'standoff')
    SCOPE = {
        'points': int(len(points)),
        'radial_from_centre_m': {'min': float(radial.min()), 'median': float(np.median(radial)), 'max': float(radial.max())},
        'steps_not_outside': {row['name']: int((classify_sphere(points, CENTRE, row['radius_m'], TOL_M) != 'outside').sum()) for row in ZONE_ROWS},
        'sphere_clearance_m': float(step_box_m[closest] - inspector_radius),
        'closest_box_distance_m': float(step_box_m[closest]),
        'closest_box_mesh': MESHES[int(step_box_mesh[closest])]['path'],
        'closest_box_step': closest,
        'closest_box_time_s': float(times[closest]),
        'gate_margin_m': float(margin),
        'gate_closest_approach_m': float(step_gate_m[gate_closest]),
        'gate_closest_mesh': MESHES[int(step_gate_mesh[gate_closest])]['path'],
        'gate_closest_step': gate_closest,
        'gate_headroom_m': float(step_gate_m[gate_closest] - margin),
        'gate_reach_from_centre_m': reach,
        'shell_directions': SHELL_DIRECTIONS,
        'shell_fraction_inside_expanded_boxes': shell_fraction,
        'target_radius_m': RADIUS_M,
        'standoff_radius_m': standoff['radius_m'],
        'standoff_bound_m': float(standoff['radius_m'] - RADIUS_M - inspector_radius),
        'rules': {
            'sphere_clearance': 'the Euclidean distance from the step to the nearest mesh box less the inspector radius about its body origin, the physical clearance of the enclosing sphere',
            'gate_closest_approach': 'the per-axis distance from the step to the nearest mesh box; the gate meets that box when it is at most the margin, the inspector radius plus the policy clearance and the tolerance',
            'gate_reach': 'the largest distance from the zone centre of any point of any expanded box; the gate cannot fail for a body origin farther out',
            'standoff_bound': 'every mesh box lies inside the target bounding sphere, so a body origin outside the standoff shell keeps at least the standoff radius less the target radius from every box; less the inspector radius, that is the clearance any such path keeps',
        },
    }
    gate('standoff_shell_clearance_bound', SCOPE['standoff_bound_m'] > float(SPEC['clearance_m']) + TOL_M and reach < standoff['radius_m'], f"standoff {standoff['radius_m']:.3f} m less target radius {RADIUS_M:.3f} m less inspector radius {inspector_radius:.4f} m is {SCOPE['standoff_bound_m']:.3f} m against clearance {SPEC['clearance_m']} m, and the gate's expanded boxes reach {reach:.3f} m from the centre, inside the standoff shell")
    save_json('path_scope.json', SCOPE)
sample('clearance')
print(f"Scope done radial_m={SCOPE.get('radial_from_centre_m')} steps_not_outside={SCOPE.get('steps_not_outside')} sphere_clearance_m={SCOPE.get('sphere_clearance_m')} gate_closest_m={SCOPE.get('gate_closest_approach_m')} gate_headroom_m={SCOPE.get('gate_headroom_m')} gate_reach_m={SCOPE.get('gate_reach_from_centre_m')} shell_fraction={SCOPE.get('shell_fraction_inside_expanded_boxes')} standoff_bound_m={SCOPE.get('standoff_bound_m')}", flush=True)

# %% [markdown]
# ### 6.3 Negative & Standoff Controls
# Sweep the same recorded path, scaled radially about the zone centre, four more times on the real target boxes. Its closest approach is placed at half the keep-out radius, where the sweep must fail and name the meshes it meets; on the keep-out shell and on the outer survey shell, where the outcome is recorded rather than required; and on the standoff shell, where it must clear. They are geometric controls of the check, not flown trajectories.

# %%
# sweep the recorded path pulled inside the keep-out shell (must fail), on the keep-out and survey shells (recorded) and on the standoff shell (must clear)
print(f"Controls starting negative_control_ratio={NEGATIVE_CONTROL_RATIO} mesh_boxes={len(LOW)} clearance_m={SPEC['clearance_m']}", flush=True)
CONTROLS = []
if SPEC['trajectory'] is None:
    gate('swept_clearance_negative_control', None, 'Supply inspector geometry and a trajectory to run the negative control')
    gate('swept_clearance_standoff_control', None, 'Supply inspector geometry and a trajectory to run the standoff control')
else:
    keep_out = next(row for row in ZONE_ROWS if row['role'] == 'keep_out')
    survey_radius = max(row['radius_m'] for row in ZONE_ROWS if row['role'] == 'survey')
    closest_radial = float(radial.min())
    placements = [('negative_control', keep_out['radius_m'] * NEGATIVE_CONTROL_RATIO, 'fail'), ('keep_out_shell_probe', keep_out['radius_m'], 'record'), ('survey_shell_probe', survey_radius, 'record'), ('standoff_control', standoff['radius_m'], 'clear')]
    for label, placed_at_m, must in tqdm(placements, desc='Clearance controls'):
        scale = placed_at_m / closest_radial
        scaled = CENTRE + scale * (points - CENTRE)
        meeting, mask = sweep_segments(scaled, f'{label} sweep', per_segment=False)
        met = sorted(MESHES[i]['path'] for i in np.flatnonzero(mask))
        CONTROLS.append({'control': label, 'must': must, 'closest_approach_from_centre_m': placed_at_m, 'radial_scale': scale, 'segments': len(scaled) - 1, 'segments_meeting_boxes': meeting, 'meshes_met': len(met), 'first_meshes_met': met[:8]})
        if must != 'record':
            gate('swept_clearance_' + label, meeting > 0 if must == 'fail' else meeting == 0, f"closest approach {placed_at_m:.3f} m from the zone centre, {meeting} of {len(scaled) - 1} segments meet {len(met)} mesh boxes")
        # written after each control so the table on disk always holds every control finished so far
        save_table('clearance_controls.csv', CONTROLS)
sample('clearance')
print(f"Controls done controls={[(row['control'], row['segments_meeting_boxes'], row['meshes_met']) for row in CONTROLS]}", flush=True)

# %% [markdown]
# ## 7. Rendered Label Checks
# ### 7.1 Class, Instance & Component Correspondence
# Mapping JSON requires scene_sha256, semantic_ids (renderer ID to class), instance_ids (renderer ID to class, mesh_path and component_id), semantic_background_ids, and instance_background_ids. Export these from actual renderer metadata; never guess mappings.
# Read existing full-resolution semantic and instance arrays plus an explicit per-render mapping file. Renderer IDs are not assumed to equal taxonomy IDs. Require every observed foreground ID to map to a known class, every instance to map to a real mesh/component, and semantic pixels to agree with their instance classes. Record per-class visibility across all views rather than accepting an aggregate class count.
# An instance without a scene mesh fails the view unless the input manifest declares it in `instance_exceptions` with a class and a reason. A declared exception passes a view only when every foreground pixel it covers carries that one class; it is reported by name in its own table and gate, and a declaration no view needs fails that gate. No instance is ever bound to a mesh by inference.

# %%
# Validate every pixel and mapping in each supplied real render.
EXCEPTIONS = {int(item['renderer_id']): item for item in SPEC['instance_exceptions']}
MASK_ROWS = []
EXCEPTION_ROWS = []
SEEN = set()
mesh_by_path = {row['path']: row for row in MESHES}
print(f"Mask audit starting views={len(SPEC['masks'])} scene_meshes={len(mesh_by_path)} declared_instance_exceptions={sorted(EXCEPTIONS)}", flush=True)
for entry in tqdm(SPEC['masks'], desc='Rendered label checks'):
    semantic = np.load(resolve_input(entry['semantic']), allow_pickle=False)
    instance = np.load(resolve_input(entry['instance']), allow_pickle=False)
    mapping = json.loads(resolve_input(entry['mapping']).read_text())
    if semantic.shape != instance.shape or semantic.ndim != 2 or semantic.dtype.kind not in 'iu' or instance.dtype.kind not in 'iu':
        raise ValueError(f"Expected matching 2D integer masks for {entry['view']}")
    if mapping['scene_sha256'] != digest(SCENE_PATH):
        raise ValueError(f"Mask scene hash differs from the audited scene: {entry['view']}")
    semantic_map = mapping['semantic_ids']
    instance_map = mapping['instance_ids']
    semantic_background = set(mapping['semantic_background_ids'])
    instance_background = set(mapping['instance_background_ids'])
    if semantic_background & {int(x) for x in semantic_map} or instance_background & {int(x) for x in instance_map}:
        raise ValueError('Background and foreground ID declarations overlap')
    issues = []
    applied = []
    for value in np.unique(semantic):
        if int(value) in semantic_background:
            continue
        label = semantic_map.get(str(int(value)))
        if label not in CLASSES:
            issues.append(f"Unknown semantic id/class: {int(value)}={label}")
        else:
            SEEN.add(label)
            MASK_ROWS.append({'view': entry['view'], 'class': label, 'taxonomy_id': CLASSES[label]['id'], 'renderer_id': int(value), 'pixels': int(np.count_nonzero(semantic == value))})
    for value in np.unique(instance):
        pixels = instance == value
        if int(value) in instance_background:
            if not np.isin(semantic[pixels], list(semantic_background)).all():
                issues.append(f"Instance background {int(value)} covers semantic foreground")
            continue
        item = instance_map.get(str(int(value)))
        semantic_labels = sorted({semantic_map.get(str(int(sid))) for sid in np.unique(semantic[pixels]) if int(sid) not in semantic_background}, key=str)
        declared = EXCEPTIONS.get(int(value))
        if declared is not None and not (item or {}).get('mesh_path'):
            if semantic_labels == [declared['class']]:
                applied.append(int(value))
                EXCEPTION_ROWS.append({'view': entry['view'], 'renderer_id': int(value), 'class': declared['class'], 'pixels': int(np.count_nonzero(pixels)), 'reason': declared['reason']})
            else:
                issues.append(f"Declared exception {int(value)} covers classes {semantic_labels}, not only {declared['class']}")
            continue
        if not item or item.get('mesh_path') not in mesh_by_path:
            issues.append(f"Unknown instance id/path: {int(value)}")
            continue
        mesh = mesh_by_path[item['mesh_path']]
        if item['class'] != mesh['class'] or item['component_id'] != mesh['component_id']:
            issues.append(f"Instance component/class mismatch: {int(value)}")
        for sid in np.unique(semantic[pixels]):
            if int(sid) in semantic_background:
                continue
            if semantic_map.get(str(int(sid))) != item['class']:
                issues.append(f"Semantic/instance pixel mismatch: instance={int(value)} semantic={int(sid)}")
    gate('mask:' + entry['view'], not issues, json.dumps({'issues': issues, 'declared_exceptions': applied}))
    sample('masks:' + entry['view'])
missing_rendered = sorted(set(CLASSES) - set(optional) - SEEN)
gate('rendered_required_classes', not missing_rendered if SPEC['masks'] else None, f"missing_required={missing_rendered}")
exception_detail = {rid: {'class': EXCEPTIONS[rid]['class'], 'views': sum(row['renderer_id'] == rid for row in EXCEPTION_ROWS), 'pixels': sum(row['pixels'] for row in EXCEPTION_ROWS if row['renderer_id'] == rid)} for rid in sorted(EXCEPTIONS)}
gate('instance_exceptions', all(detail['views'] for detail in exception_detail.values()), json.dumps(exception_detail))
if EXCEPTION_ROWS:
    save_table('instance_exceptions.csv', EXCEPTION_ROWS)
if MASK_ROWS:
    mask_frame = save_table('mask_class_coverage.csv', MASK_ROWS)
    display(mask_frame.pivot_table(index='class', columns='view', values='pixels', aggfunc='sum', fill_value=0))
print(f"Mask audit views={len(SPEC['masks'])} observed_classes={len(SEEN)} exception_views={len(EXCEPTION_ROWS)} exceptions={exception_detail}")

# %% [markdown]
# ## 8. Acceptance & Evidence
# ### 8.1 Findings & Compute
# Persist every verdict before raising. A FAIL stops the run. A BLOCKED gate is a check that could not be evaluated for lack of named evidence, so it is listed as an open item and never counted as a pass; the verdict reads PASS only when every gate passed and PASS_WITH_BLOCKED when the only non-passing gates are blocked. Test-mode outputs cannot certify a run. Candidate artifacts stay private and do not alter the published interface; the run summary and acceptance record under `reports/` are what the batch script and the proof-set collector read.

# %%
# Close the evidence record and make blocked or failed gates visible.
print(f"Acceptance starting gates={len(GATES)} telemetry_samples={len(TELEMETRY)} artifacts={len(ARTIFACTS)}", flush=True)
sample('complete')
acceptance = save_table('acceptance.csv', GATES)
telemetry = save_table('telemetry.csv', TELEMETRY)
fig, axes = plt.subplots(3, 1, sharex=True)
axes[0].plot(telemetry.elapsed_s, telemetry.cpu_s, label='Process CPU seconds')
axes[1].plot(telemetry.elapsed_s, telemetry.rss_bytes, label='Process RAM bytes')
for column in ['read_bytes', 'write_bytes', 'host_network_bytes']:
    axes[2].plot(telemetry.elapsed_s, telemetry[column] - telemetry[column].iloc[0], label=column)
for axis in axes:
    axis.legend()
axes[2].set_xlabel('Elapsed seconds; GPU compute/VRAM not used by this CPU audit')
compute_path = OUTPUT / 'compute.png'
fig.savefig(compute_path, dpi=FIGURE_DPI)
ARTIFACTS.append(compute_path)
save_json('compute.sidecar.json', {'source': 'telemetry.csv', 'gpu': 'not used', 'network_scope': 'host-wide counters, not process attribution'})
plt.show()
failed = [row['gate'] for row in GATES if row['verdict'] == 'FAIL']
blocked = [row['gate'] for row in GATES if row['verdict'] == 'BLOCKED']
passed = not failed and not blocked
verdict = 'FAIL' if failed else ('PASS_WITH_BLOCKED' if blocked else 'PASS')
green = RUN_MODE == 'full' and not failed
save_json('summary.json', {'passed': passed, 'verdict': verdict, 'failed': failed, 'blocked': blocked, 'proof_run': green, 'mode': RUN_MODE, 'elapsed_s': time.perf_counter() - START, 'candidate': str(CANDIDATE_PATH), 'output': str(OUTPUT), 'gates': GATES, 'limitations': ['conservative mesh boxes and full-body enclosing sphere', 'static target and rigid inspector only', 'piecewise-linear body-origin path', 'optical visibility not evaluated', 'existing renders audited, no new renders generated']})
(OUTPUT / 'reports').mkdir(exist_ok=True)
save_json('reports/run_summary.json', {'run_id': OUTPUT.name, 'slurm_job_id': os.environ['SLURM_JOB_ID'], 'run_mode': RUN_MODE, 'verdict': verdict, 'green': green, 'output': str(OUTPUT)})
save_json('reports/acceptance.json', {'green': green, 'verdict': verdict, 'failed': failed, 'blocked': blocked, 'gates': len(GATES), 'passed_gates': sum(row['verdict'] == 'PASS' for row in GATES)})
save_json('inputs.json', INPUTS)
save_json('manifest.json', [{'path': str(p.relative_to(OUTPUT)), 'sha256': digest(p), 'bytes': p.stat().st_size} for p in dict.fromkeys(ARTIFACTS)])
print(f"Finished verdict={verdict} green={green} failed={failed} blocked_open_items={blocked} elapsed_s={time.perf_counter() - START:.3f} evidence={OUTPUT}")
if failed:
    raise RuntimeError(f"V2 acceptance failed on {failed}; inspect {OUTPUT / 'acceptance.csv'}")
