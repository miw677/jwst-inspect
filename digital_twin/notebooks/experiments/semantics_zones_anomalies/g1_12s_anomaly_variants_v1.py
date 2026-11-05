# %% [markdown]
# # 1. Mission Setup & Parameters
# Build isolated USD anomaly variants and paired, labelled close-up captures for the G1-12S pilot.
#
# ## Contents
# - [1. Mission Setup & Parameters](#1-mission-setup--parameters)
# - [2. Source & Reproducibility](#2-source--reproducibility)
# - [3. USD Variant Authoring](#3-usd-variant-authoring)
# - [4. Truth & Label Validation](#4-truth--label-validation)
# - [5. Paired Renders & Group 2 Handoff](#5-paired-renders--group-2-handoff)
#
# **Goal:** provide physically interpretable damage examples and trustworthy labels for learned inspection.
# **Deliverables:** variant layers, taxonomy-linked truth records, matched healthy/damaged renders, detectability notes, and sample masks.
# **Acceptance:** each anomaly selects through a variantSet, the original semantic labels remain unchanged, and the Group 2 capture contains the corresponding class and instance masks.

# %% [markdown]
# Consent: use only the approved `/data/shared/raw/inspector_refs/` sources under the NVIDIA-sponsored Harvard Capstone agreement.

# %% [markdown]
# ## 2. Source & Reproducibility
# Keep the commissioning event facts separate from the synthetic surface geometry. The report identifies the C3 event and its optical consequence, but gives no crater diameter or exterior-camera detectability.

# %%
# Load the file, hashing, geometry, and USD APIs used by this experiment.
import copy  # copy published camera presets before attaching anomaly variants
import csv  # read published asset and observability manifests
import heapq  # grow connected face patches
import hashlib  # bind truth to exact inputs
import json  # read contracts and write truth artifacts
import os  # read documented run parameters
import re  # select the uniquely named C3 mirror prim
import subprocess  # allocate an attempt and launch the existing capture suite
import sys  # launch the current Python interpreter
import dtlib  # locate the installed personal package
from tqdm.auto import tqdm  # report loop progress
from dtlib import container  # launch captures in the allocation
from dtlib import spectral  # derive the exposed-substrate colour from measured n and k
from programs.anomaly_surface import surface_candidate, replace_face, substrate_material  # replace real source surfaces
from programs.anomaly_visibility import matched_views, measure_pair, ReferenceVisibility  # measure capture observability
from programs.fault_inject import _band  # classify achieved physical size
from programs.segment_frame import flight_labels  # place segments at cited flight positions
import time  # stamp records and report elapsed time
from pathlib import Path  # manage project and artifact paths

import numpy as np  # bridge USD arrays and deterministic selection
import cupy as cp  # batch geometry reductions on the allocated GPU
import jsonschema  # validate family-specific truth contracts
import yaml  # read the published G1-24 registry
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSemantics  # compose and label OpenUSD variants

TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
PACKAGE_ROOT = TEAM_ROOT
REPO_ROOT = TEAM_ROOT.parent
SRC_ROOT = TEAM_ROOT / "src"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
STUDY = "semantics_zones_anomalies"
EXPERIMENT = "g1_12s_anomaly_variants_v1"
REGISTRY_PATH = Path(os.environ.get("DT_G1_12S_REGISTRY", str(TEAM_ROOT / "config/targets/jwst/fault_registry.yaml")))
TAXONOMY_PATH = Path(os.environ.get("DT_G1_12S_TAXONOMY", str(TEAM_ROOT / "config/targets/jwst/taxonomy.yaml")))
FOOTPRINT_PATH = Path(os.environ.get("DT_G1_12S_FOOTPRINT", str(TEAM_ROOT / "interface/v2/pixel_footprint_v1.csv")))
ASSET_INDEX = Path(os.environ.get("DT_ASSET_INDEX", "/data/shared/assets/CURRENT.csv"))
MLI_LIGHTING = os.environ.get("G1_12S_MLI_LIGHTING", "sunshield_backlit")
SEVERITY = os.environ.get("G1_12S_SEVERITY", "moderate")
SEED = int(os.environ.get("DT_SEED", "50"))
C3_MAPPING_PATH = Path(os.environ.get("G1_12S_C3_MAPPING", str(PACKAGE_ROOT / "config/targets/jwst/c3_segment_mapping.json")))
FLIGHT_LAYOUT_PATH = Path(os.environ.get("G1_12S_FLIGHT_LAYOUT", str(PACKAGE_ROOT / "config/targets/jwst/primary_mirror_flight_layout.json")))
C3_SUBSTRATE_TABLE = Path(os.environ.get("G1_12S_C3_SUBSTRATE_TABLE", "/data/shared/raw/env_lighting/optical_constants/Be_Rakic-LD.yml"))
C3_DAMAGE_ROUGHNESS = float(os.environ.get("G1_12S_C3_DAMAGE_ROUGHNESS", "0.6"))
RAW_MANIFEST = Path(os.environ.get("DT_RAW_MANIFEST", "/data/shared/raw/manifest.csv"))
CIE_DIR = Path(os.environ.get("DT_CIE_DIR", "/data/groups/digital_twin/data/cie"))
CIE_CMF = CIE_DIR / os.environ.get("DT_CIE_CMF", "CIE_xyz_1931_2deg.csv")
CIE_ILLUMINANT = CIE_DIR / os.environ.get("DT_CIE_ILLUMINANT", "CIE_std_illum_D65.csv")
VARIANT_SET = "G1_12S_Anomaly"
PATCH_SEGMENTS = int(os.environ.get("G1_12S_PATCH_SEGMENTS", "24"))
PATCH_RINGS = int(os.environ.get("G1_12S_PATCH_RINGS", "4"))
C3_RELIEF_RATIO = float(os.environ.get("G1_12S_C3_RELIEF_RATIO", "0.01"))
TEAR_WIDTH_RATIO = float(os.environ.get("G1_12S_TEAR_WIDTH_RATIO", "0.08"))
TEAR_LIFT_RATIO = float(os.environ.get("G1_12S_TEAR_LIFT_RATIO", "0.1"))
TRUTH_SCHEMA = PACKAGE_ROOT / "config/targets/jwst/anomaly_truth.schema.json"
ANOMALY_FAMILIES = ("c3_micrometeoroid", "sunshield_tear", "mli_missing")

if not PACKAGE_ROOT.is_dir():
    raise FileNotFoundError(f"personal Digital Twin package is absent: {PACKAGE_ROOT}")
REQUIRED_INPUTS = (REGISTRY_PATH, TAXONOMY_PATH, FOOTPRINT_PATH, ASSET_INDEX, FLIGHT_LAYOUT_PATH, C3_SUBSTRATE_TABLE, RAW_MANIFEST, CIE_CMF, CIE_ILLUMINANT)
if not all(path.is_file() for path in REQUIRED_INPUTS):
    missing = [str(path) for path in REQUIRED_INPUTS if not path.is_file()]
    raise FileNotFoundError(f"required published inputs are absent: {missing}")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("geometry and capture require the notebook kernel inside a Slurm GPU allocation")
if cp.cuda.runtime.getDeviceCount() != int(os.environ.get("G1_12S_EXPECTED_GPUS", "1")):
    raise RuntimeError("GPU count differs from G1_12S_EXPECTED_GPUS")
print(f"[G1-12S GPU] job={os.environ['SLURM_JOB_ID']} device={cp.cuda.runtime.getDeviceProperties(0)['name']} runtime={cp.cuda.runtime.runtimeGetVersion()}", flush=True)
print(f"[G1-12S start] study={STUDY} experiment={EXPERIMENT} severity={SEVERITY} seed={SEED} repo={REPO_ROOT}", flush=True)

# %% [markdown]
# Read the pinned current JWST scene, G1-24 registry, severity bands, footprint table, semantic taxonomy, and the released close-up presets. Record hashes before authoring any layer.

# %%
# Resolve immutable scene inputs and allocate a private attempt directory.
started = time.perf_counter()
asset_rows = list(csv.DictReader(ASSET_INDEX.open(encoding="utf-8", newline="")))
asset_row = next((row for row in asset_rows if row["group"] == "digital_twin" and row["deliverable"] == "jwst_inspect_scene"), None)
if asset_row is None:
    raise RuntimeError("jwst_inspect_scene is absent from the published asset index")
RELEASE_ROOT = Path(asset_row["pin_path"])
stage_candidates = sorted(RELEASE_ROOT.glob("jwst_inspect_scene_*.usd*"))
if len(stage_candidates) != 1:
    raise RuntimeError(f"expected one root JWST stage under {RELEASE_ROOT}, found {stage_candidates}")
TARGET_STAGE = stage_candidates[0]
RENDER_REFERENCE = RELEASE_ROOT / "validation_renders" / "mirror_specular"
REFERENCE_VIEWS = RENDER_REFERENCE / "views.json"
REFERENCE_SIDECAR = RENDER_REFERENCE / "mirror_closeup.sidecar.json"
REFERENCE_CONTRACT = RENDER_REFERENCE / "kit_contract.json"
for path in (TARGET_STAGE, REFERENCE_VIEWS, REFERENCE_SIDECAR, REFERENCE_CONTRACT):
    if not path.is_file():
        raise FileNotFoundError(f"published scene input is absent: {path}")

registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
taxonomy = json.loads((RELEASE_ROOT / "semantic_labels_v1.json").read_text(encoding="utf-8"))
families = registry["families"]["visual"]
bands = registry["severity_bands"]
if SEVERITY not in bands:
    raise ValueError(f"unknown severity {SEVERITY}; available={sorted(bands)}")
for family_id in tqdm(ANOMALY_FAMILIES, desc="Anomaly families"):
    if family_id not in families:
        raise ValueError(f"family {family_id} is absent from {REGISTRY_PATH}")

if os.environ.get("DT_ATTEMPT_ROOT"):
    ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
else:
    allocation = subprocess.run(
        [sys.executable, str(PACKAGE_ROOT / "tools" / "allocate_attempt.py"), "--study", STUDY, "--experiment", EXPERIMENT,
         "--input", str(REGISTRY_PATH), "--input", str(TAXONOMY_PATH), "--input", str(TARGET_STAGE)],
        cwd=PACKAGE_ROOT, check=True, text=True, capture_output=True,
    )
    ATTEMPT_ROOT = Path(allocation.stdout.strip().splitlines()[-1]).resolve()
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
USD_ROOT = OUTPUT_ROOT / "usd"
TRUTH_ROOT = OUTPUT_ROOT / "truth"
RENDER_ROOT = OUTPUT_ROOT / "renders"
for directory in (USD_ROOT, TRUTH_ROOT, RENDER_ROOT):
    directory.mkdir(parents=True, exist_ok=True)

def sha256_file(path: Path) -> str:
    """Return the digest of one immutable input file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()

mli_reference_root = RELEASE_ROOT / "validation_renders" / MLI_LIGHTING
mli_reference = json.loads((mli_reference_root / "bus_detail.sidecar.json").read_text())
mli_reference_inputs = [mli_reference_root / "bus_detail.sidecar.json", mli_reference_root / mli_reference["labels_json"], *[mli_reference_root / mli_reference["buffers"][name]["path"] for name in ("rgb", "distance_to_camera", "instance_segmentation")]]
input_hashes = {str(path): sha256_file(path) for path in (REGISTRY_PATH, TAXONOMY_PATH, FOOTPRINT_PATH, TARGET_STAGE, REFERENCE_VIEWS, REFERENCE_SIDECAR, REFERENCE_CONTRACT, C3_MAPPING_PATH, FLIGHT_LAYOUT_PATH, C3_SUBSTRATE_TABLE, CIE_CMF, CIE_ILLUMINANT, TRUTH_SCHEMA, *mli_reference_inputs)}
# Measured inputs must match the digests their manifests recorded at retrieval.
raw_rows = {row["relpath"]: row for row in csv.DictReader(RAW_MANIFEST.open(encoding="utf-8", newline=""))}
cie_manifest = json.loads((CIE_DIR / "manifest.json").read_text(encoding="utf-8"))
substrate_row = raw_rows.get(str(C3_SUBSTRATE_TABLE.relative_to(RAW_MANIFEST.parent)))
if substrate_row is None or substrate_row["sha256"] != input_hashes[str(C3_SUBSTRATE_TABLE)]:
    raise RuntimeError(f"substrate optical constants differ from {RAW_MANIFEST}: {C3_SUBSTRATE_TABLE}")
for cie_path in (CIE_CMF, CIE_ILLUMINANT):
    if cie_manifest.get(cie_path.name, {}).get("sha256") != input_hashes[str(cie_path)]:
        raise RuntimeError(f"CIE table differs from {CIE_DIR / 'manifest.json'}: {cie_path}")
print(f"[G1-12S measured inputs] substrate={C3_SUBSTRATE_TABLE.name} url={substrate_row['source_url']} retrieved={substrate_row['retrieved_at_utc']} cie={CIE_CMF.name},{CIE_ILLUMINANT.name}", flush=True)
source_event = {
    "source_document": "/data/shared/raw/inspector_refs/jwst_commissioning_performance_2207.05632.pdf",
    "source_sha256": sha256_file(Path("/data/shared/raw/inspector_refs/jwst_commissioning_performance_2207.05632.pdf")),
    "citation": "Commissioning Performance of the James Webb Space Telescope, Section 4.7, Micrometeoroids",
    "event_window_utc": "2022-05-22/2022-05-24",
    "segment": "C3",
    "wavefront_error_before_nm_rms": 56,
    "wavefront_error_after_impact_nm_rms": 280,
    "wavefront_error_after_mirror_command_nm_rms": 178,
    "reported_crater_diameter": False,
    "reported_exterior_camera_detectability": False,
}
print(f"[G1-12S inputs] scene={TARGET_STAGE} scene_version={asset_row['current_version']} stage_sha256={input_hashes[str(TARGET_STAGE)]} attempt={ATTEMPT_ROOT}", flush=True)
print(f"[G1-12S C3 evidence] event={source_event['event_window_utc']} segment=C3 WFE_nm_rms={source_event['wavefront_error_before_nm_rms']}->{source_event['wavefront_error_after_impact_nm_rms']}->{source_event['wavefront_error_after_mirror_command_nm_rms']} crater_size=not_reported", flush=True)

# %% [markdown]
# ## 3. USD Variant Authoring
# Use G1-24 severity bands and the published pixel-footprint table. Treat crater size, impact location, crater roughness, tear shape, and tear lift as synthetic design assumptions; do not interpret them as recovered JWST dimensions.
# The registry defines the C3 parameter as the diameter of the damaged coating region and represents it as a displaced and re-shaded region. The segments are gold-coated beryllium (Menzel et al. 2023, PASP 135:058002, section 4.1.1), so the crater bowl carries an exposed-beryllium material whose colour is the CIE integration of the Rakic 1998 n and k table, the same derivation the measured material library uses for gold.
# Draw the tear and C3 sites only from faces the published close-up preset sees in frame, unoccluded, and lit, the rule the MLI patch already follows.

# %%
# Define geometry and label helpers that preserve the composed target's original labels.
print(f"[G1-12S geometry start] scene={TARGET_STAGE}", flush=True)
def semantic_class(prim: Usd.Prim) -> str:
    """Read the frozen semantic class label from the prim."""
    api = UsdSemantics.LabelsAPI(prim, "class")
    values = api.GetLabelsAttr().Get() if prim.HasAPI(UsdSemantics.LabelsAPI, "class") else None
    if values:
        return str(values[0])
    attribute = prim.GetAttribute("semantics:labels:class")
    value = attribute.Get() if attribute else None
    return str(value[0]) if value else ""


def classed_meshes(stage: Usd.Stage, label: str) -> list[Usd.Prim]:
    """Return mesh prims whose published semantic class matches label."""
    return [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh) and semantic_class(prim) == label]


def face_geometry(prim: Usd.Prim, cache: UsdGeom.XformCache) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Return world-space face centroids, areas in scene units, and face corners."""
    mesh = UsdGeom.Mesh(prim)
    points = cp.asarray(mesh.GetPointsAttr().Get(), dtype=cp.float64)
    counts = cp.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=cp.int64)
    indices = cp.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=cp.int64)
    matrix = cp.asarray(cache.GetLocalToWorldTransform(prim), dtype=cp.float64)
    world = (cp.concatenate((points, cp.ones((len(points), 1))), axis=1) @ matrix)[:, :3]
    if not bool(cp.all(counts == 3)):
        raise RuntimeError(f"expected triangulated published mesh: {prim.GetPath()}")
    corners = world[indices.reshape(-1, 3)]
    centroids = corners.mean(axis=1)
    areas = cp.linalg.norm(cp.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]), axis=1)/2
    return cp.asnumpy(centroids), cp.asnumpy(areas), cp.asnumpy(corners)


def face_frame(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a stable tangent frame from one non-degenerate polygon face."""
    center = corners.mean(axis=0)
    normal = None
    for index in range(1, len(corners) - 1):
        candidate = np.cross(corners[index] - corners[0], corners[index + 1] - corners[0])
        if np.linalg.norm(candidate) > 0:
            normal = candidate / np.linalg.norm(candidate)
            break
    if normal is None:
        raise ValueError("selected face has zero area")
    tangent = corners[1] - corners[0]
    tangent -= np.dot(tangent, normal) * normal
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    bitangent /= np.linalg.norm(bitangent)
    return center, tangent, bitangent


def author_labeled_mesh(stage: Usd.Stage, path: Sdf.Path, points: list[np.ndarray], counts: list[int], indices: list[int], label: str, family_id: str, color: tuple[float, float, float]) -> Usd.Prim:
    """Author a synthetic anomaly mesh with both frozen class labels and separate fault identity."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in points])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    prim = mesh.GetPrim()
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    prim.CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(label)
    prim.CreateAttribute("semanticClass", Sdf.ValueTypeNames.Token).Set(label)
    UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr([label])
    prim.CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token).Set(family_id)
    prim.CreateAttribute("anomaly:source_status", Sdf.ValueTypeNames.String).Set("synthetic geometry assumption")
    return prim


def source_label_map(stage: Usd.Stage) -> dict[str, str]:
    """Snapshot labels on all source prims before variant geometry is added."""
    return {str(prim.GetPath()): semantic_class(prim) for prim in stage.Traverse() if semantic_class(prim)}


# Keep the stage alive while its prim range is traversed.
source_stage = Usd.Stage.Open(str(TARGET_STAGE))
if not source_stage:
    raise RuntimeError(f"could not open published source stage: {TARGET_STAGE}")
source_mesh_count = sum(1 for prim in tqdm(source_stage.Traverse(), desc="Source meshes") if prim.IsA(UsdGeom.Mesh))
print(f"[G1-12S geometry] source_meshes={source_mesh_count} families={','.join(ANOMALY_FAMILIES)} variant_set={VARIANT_SET}", flush=True)

# %%
# Build isolated fault selections and truth records using the registry's severity and observability contracts.
print(f"[G1-12S helper setup] severity={SEVERITY}", flush=True)
def seeded_rng(family_id: str) -> np.random.Generator:
    """Derive a family-specific deterministic generator from the registry and project seed."""
    family_salt = int(hashlib.sha256(f"{family_id}:{SEVERITY}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([int(registry["seed_base"]), SEED, family_salt])


def resolve_ranges(size_m: float) -> tuple[list[float], list[float]]:
    """Classify size against the published per-range footprint table."""
    with FOOTPRINT_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    resolvable = [float(row["range_m"]) for row in rows if size_m >= float(row["resolvable_m"])]
    below = [float(row["range_m"]) for row in rows if size_m < float(row["resolvable_m"])]
    return resolvable, below


def choose_surface(label: str, rng: np.random.Generator, stage: Usd.Stage, cache: UsdGeom.XformCache, required_path: str | None = None) -> tuple[Usd.Prim, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Choose a labelled face deterministically, optionally constraining the prim path."""
    candidates = classed_meshes(stage, label)
    if required_path:
        candidates = [prim for prim in candidates if str(prim.GetPath()) == required_path]
    if not candidates:
        raise RuntimeError(f"no labelled mesh found for class={label} path={required_path or 'any'}")
    prim = candidates[int(rng.integers(len(candidates)))]
    centroids, areas, corners = face_geometry(prim, cache)
    valid = np.flatnonzero(areas > 0)
    if not valid.size:
        raise RuntimeError(f"labelled mesh has no non-degenerate faces: {prim.GetPath()}")
    face_index = int(valid[int(rng.integers(len(valid)))])
    center, tangent, bitangent = face_frame(corners[face_index])
    normal = np.cross(tangent, bitangent)
    normal /= np.linalg.norm(normal)
    return prim, face_index, center, tangent, bitangent, normal


def choose_mli_patch(stage: Usd.Stage, cache: UsdGeom.XformCache, rng: np.random.Generator, meters_per_unit: float) -> dict:
    """Select a contiguous MLI face patch whose removed area lands inside the requested severity band."""
    family = families["mli_missing"]
    band = bands[SEVERITY]
    target_size = float(rng.uniform(float(band["min_size_m"]), float(band["max_size_m"])))
    min_faces = int(family["injection"]["min_faces_in_patch"])
    candidates = []
    reference_visibility = ReferenceVisibility(RELEASE_ROOT / "validation_renders" / MLI_LIGHTING, "bus_detail")
    for prim in tqdm(classed_meshes(stage, family["semantic_class"]), desc="MLI candidates"):
        centroids, areas_scene, _ = face_geometry(prim, cache)
        areas_m2 = areas_scene * meters_per_unit**2
        if areas_m2.sum() >= target_size**2:
            visible_faces = reference_visibility.visible(str(prim.GetPath()), centroids)
            if len(visible_faces):
                candidates.append((prim, centroids, areas_m2, visible_faces))
    if not candidates:
        raise RuntimeError(f"no MLI mesh can represent {SEVERITY} patch size {target_size:.6g} m")
    lower_m2 = float(band["min_size_m"])**2
    upper_m2 = float(band["max_size_m"])**2
    chosen = None
    for patch_attempt in range(int(family["injection"]["max_attempts"])):
        prim, centroids, areas_m2, visible_faces = candidates[int(rng.integers(len(candidates)))]
        seed_face = int(visible_faces[int(rng.integers(len(visible_faces)))])
        indices = list(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get())
        edge_faces = {}
        neighbors = [set() for _ in range(len(centroids))]
        for face in range(len(centroids)):
            vertices = indices[face*3:face*3+3]
            for edge in zip(vertices, vertices[1:]+vertices[:1]):
                key = tuple(sorted(edge))
                for other in edge_faces.get(key, []):
                    neighbors[face].add(other)
                    neighbors[other].add(face)
                edge_faces.setdefault(key, []).append(face)
        distances = cp.asnumpy(cp.linalg.norm(cp.asarray(centroids)-cp.asarray(centroids[seed_face]),axis=1))
        pending, seen, ordered = [(0.0, seed_face)], {seed_face}, []
        while pending:
            _, face = heapq.heappop(pending)
            ordered.append(face)
            for other in sorted(neighbors[face]-seen):
                seen.add(other)
                heapq.heappush(pending,(float(distances[other]),other))
        order = np.asarray(ordered, dtype=np.int64)
        cumulative = cp.asnumpy(cp.cumsum(cp.asarray(areas_m2)[cp.asarray(order)]))
        inside = np.flatnonzero((cumulative >= lower_m2) & (cumulative < upper_m2) & (np.arange(1, len(cumulative) + 1) >= min_faces))
        if inside.size:
            count = int(inside[np.argmin(np.abs(cumulative[inside] - target_size**2))]) + 1
            chosen = prim, centroids, areas_m2, np.sort(order[:count])
            break
    if chosen is None:
        raise RuntimeError(f"no deterministic MLI face patch landed in severity band {SEVERITY}")
    prim, centroids, areas_m2, holes = chosen
    _, _, corners = face_geometry(prim, cache)
    triangles = [(corners[int(face)] * meters_per_unit).tolist() for face in holes]
    return {"triangles_world_m": triangles, "patch_attempt": patch_attempt, "prim": prim, "holes": holes, "area_m2": float(areas_m2[holes].sum()), "size_m": float(np.sqrt(areas_m2[holes].sum())), "centroid_m": (centroids[holes].mean(axis=0) * meters_per_unit).tolist()}


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write one JSON artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


print(f"[G1-12S helpers] severity_band_m=[{bands[SEVERITY]['min_size_m']},{bands[SEVERITY]['max_size_m']}) patch_segments={PATCH_SEGMENTS} patch_rings={PATCH_RINGS}", flush=True)

# %% [markdown]
# ## 4. Truth & Label Validation
# Load the C3 mapping from `config/targets/jwst/c3_segment_mapping.json` and verify the original model name against scene metadata. Then place every segment in the JWST V frame, derived from the scene's primary, secondary, and sunshield per the JDox definition, and require the mapped segment to sit at the C3 position of the cited flight layout in `config/targets/jwst/primary_mirror_flight_layout.json`. Override the mapping file with `G1_12S_C3_MAPPING`, or supply another reviewed mesh path with `G1_12S_C3_PRIM_PATH`. Retain mapping, layout, and derived position in the C3 truth record.
# Validate each record with `config/targets/jwst/anomaly_truth.schema.json`. Common fields follow `fault_truth_v1`; family extensions describe crater relief, membrane opening, or removed blanket faces. `damaged_root` selects the family and `override` locates the shared variant layer relative to the truth directory.
# Author only under `/World` in the experiment layer. Keep target class labels stable and store fault identity in truth-only metadata for supervision and evaluation.

# %%
# Compose the anomaly variantSet over the published scene and write one truth record per family.
stage_layer_path = USD_ROOT / "g1_12s_anomaly_variants.usda"
root_layer = Sdf.Layer.CreateNew(str(stage_layer_path))
root_layer.subLayerPaths = [os.path.relpath(TARGET_STAGE, USD_ROOT)]
root_layer.defaultPrim = "World"
stage = Usd.Stage.Open(root_layer)
UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source_stage))
UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source_stage))
if not stage:
    raise RuntimeError(f"could not open anomaly root layer: {stage_layer_path}")
world = stage.GetPrimAtPath("/World")
if not world:
    raise RuntimeError(f"published stage has no /World variant owner: {TARGET_STAGE}")
meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
if meters_per_unit != UsdGeom.GetStageMetersPerUnit(source_stage) or UsdGeom.GetStageUpAxis(stage) != UsdGeom.GetStageUpAxis(source_stage):
    raise RuntimeError("generated stage metadata differs from the published source")
print(f"[G1-12S metadata] meters_per_unit={meters_per_unit} up_axis={UsdGeom.GetStageUpAxis(stage)}", flush=True)
source_labels = source_label_map(stage)
if not source_labels:
    raise RuntimeError("published stage has no semantic class labels")

lighting_owner = stage.GetPrimAtPath("/World/Environment")
if not lighting_owner:
    raise RuntimeError(f"published stage has no /World/Environment lighting owner: {TARGET_STAGE}")
lighting_set = lighting_owner.GetVariantSets().GetVariantSet("lighting")
if "mirror_specular" not in lighting_set.GetVariantNames():
    raise RuntimeError(f"mirror_specular lighting variant is absent on {lighting_owner.GetPath()}: {lighting_set.GetVariantNames()}")
if not lighting_set.SetVariantSelection("mirror_specular"):
    raise RuntimeError(f"lighting selection refused on {lighting_owner.GetPath()}: mirror_specular")
print(f"[G1-12S lighting] owner={lighting_owner.GetPath()} selection={lighting_set.GetVariantSelection()}", flush=True)
lighting_set.ClearVariantSelection()
variant_set = world.GetVariantSets().AddVariantSet(VARIANT_SET)
for selection in tqdm(("healthy", *ANOMALY_FAMILIES), desc="Variant selections"):
    variant_set.AddVariant(selection)

primary_mirror_meshes = classed_meshes(stage, families["c3_micrometeoroid"]["semantic_class"])
c3_mapping = json.loads(C3_MAPPING_PATH.read_text(encoding="utf-8"))
configured_c3_path = os.environ.get("G1_12S_C3_PRIM_PATH", c3_mapping["prim_path"])
if configured_c3_path:
    c3_candidates = [prim for prim in primary_mirror_meshes if str(prim.GetPath()) == configured_c3_path]
else:
    c3_candidates = [prim for prim in primary_mirror_meshes if re.search(r"(?:^|[/_])c3(?:$|[/_])", str(prim.GetPath()), re.IGNORECASE)]
if len(c3_candidates) != 1:
    available_paths = [str(prim.GetPath()) for prim in primary_mirror_meshes]
    raise RuntimeError(f"C3 flight-segment mapping is unresolved: configured_path={configured_c3_path!r}, matches={[str(prim.GetPath()) for prim in c3_candidates]}. Set G1_12S_C3_PRIM_PATH to a verified C3 mesh path; numeric Segment names do not establish flight identity. Available primary mirror meshes: {available_paths}")
c3_prim_path = str(c3_candidates[0].GetPath())
c3_source_path = c3_candidates[0].GetParent().GetAttribute("segment:sourcePath").Get()
if configured_c3_path == c3_mapping["prim_path"] and (not c3_source_path or Path(c3_source_path).name != c3_mapping["source_name"]):
    raise RuntimeError(f"C3 source identity mismatch: expected={c3_mapping['source_name']} detected={c3_source_path}")
flight_layout = json.loads(FLIGHT_LAYOUT_PATH.read_text(encoding="utf-8"))
segment_positions = flight_labels(source_stage, flight_layout)
c3_position = segment_positions[str(c3_candidates[0].GetParent().GetPath())]
if c3_position["flight"] != c3_mapping["segment"]:
    raise RuntimeError(f"mapped prim sits at flight position {c3_position['flight']}, not {c3_mapping['segment']}: {c3_prim_path}")
c3_identity_verified = bool(c3_mapping.get("flight_identity_verified")) and c3_position["flight"] == source_event["segment"]
print(f"[G1-12S C3 target] prim={c3_prim_path} source_path={c3_source_path} flight={c3_position['flight']} ring_radius_m={c3_position['radius_m']:.4f} angle_deg={c3_position['angle_deg']:.2f} miss_deg={c3_position['miss_deg']:.2f} segments_placed={len(segment_positions)} mapping={C3_MAPPING_PATH}", flush=True)
substrate_colour = spectral.reflectance_to_linear_rgb(spectral.read_nk(C3_SUBSTRATE_TABLE), spectral.load_cmf(CIE_CMF), spectral.load_illuminant(CIE_ILLUMINANT))
print(f"[G1-12S C3 substrate] table={C3_SUBSTRATE_TABLE.name} rgb_linear={tuple(round(v, 4) for v in substrate_colour['rgb_linear'])} extrapolated_fraction={substrate_colour['extrapolated_fraction']:.3f} roughness={C3_DAMAGE_ROUGHNESS}", flush=True)
truth_records = {}
reference_by_name = {view["name"]: view for view in json.loads(REFERENCE_VIEWS.read_text())}
truth_schema = json.loads(TRUTH_SCHEMA.read_text())

for family_id in tqdm(ANOMALY_FAMILIES, desc="Anomaly families"):
    variant_set.SetVariantSelection(family_id)
    with variant_set.GetVariantEditContext():
        cache = UsdGeom.XformCache()
        anomaly_scope = UsdGeom.Scope.Define(stage, "/World/G1_12S_Anomalies").GetPrim()
        anomaly_scope.CreateAttribute("anomaly:scope", Sdf.ValueTypeNames.Token).Set("target_damage")
        family = families[family_id]
        band = bands[SEVERITY]
        rng = seeded_rng(family_id)
        common = {
            "schema": "fault_truth_v1", "registry": str(REGISTRY_PATH), "registry_sha256": sha256_file(REGISTRY_PATH),
            "family": family_id, "kind": family["kind"], "severity_requested": SEVERITY, "seed": SEED,
            "target_stage": str(TARGET_STAGE), "target_stage_sha256": input_hashes[str(TARGET_STAGE)],
            "semantic_class": family["semantic_class"], "truth_access": registry["truth_access"]["register_field"],
            "variant_set": VARIANT_SET, "variant_selection": family_id,
            "meters_per_unit": meters_per_unit, "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
            "authored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if family_id == "mli_missing":
            patch = choose_mli_patch(stage, cache, rng, meters_per_unit)
            mesh = UsdGeom.Mesh(patch["prim"])
            existing_holes = list(mesh.GetHoleIndicesAttr().Get() or [])
            mesh.CreateHoleIndicesAttr().Set(sorted(set(existing_holes + [int(index) for index in patch["holes"]])))
            patch["prim"].CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token).Set(family_id)
            patch["prim"].CreateAttribute("anomaly:source_status", Sdf.ValueTypeNames.String).Set(family["source_status"])
            resolvable, below = resolve_ranges(patch["size_m"])
            record = {**common, "prim": str(patch["prim"].GetPath()), "hole_face_indices": patch["holes"].tolist(), "removed_triangles_world_m": patch["triangles_world_m"],
                      "lighting_preset": MLI_LIGHTING, "site_selection": "seed face verified against published bus_detail instance, depth, and minimum RGB signal", "patch_attempt": patch["patch_attempt"], "faces_removed": len(patch["holes"]), "removed_area_m2": patch["area_m2"], "characteristic_size_m": patch["size_m"],
                      "centroid_world_m": patch["centroid_m"], "severity_achieved": _band(patch["size_m"], bands),
                      "resolvable_at_ranges_m": resolvable, "below_resolution_at_ranges_m": below,
                      "source_status": family["source_status"], "representation": "UsdGeom.Mesh holeIndices in an isolated variant"}
        elif family_id == "c3_micrometeoroid":
            prim = stage.GetPrimAtPath(c3_prim_path)
            diameter = float(rng.uniform(float(band["min_size_m"]), float(band["max_size_m"])))
            prim, face_index, center, tangent, bitangent, normal, corners = surface_candidate(stage, [prim], diameter, reference_by_name["mirror_closeup"]["position"], rng, visible=ReferenceVisibility(RENDER_REFERENCE, "mirror_closeup").visible)
            anomaly_path = Sdf.Path("/World/G1_12S_Anomalies/C3MMODSurface")
            prim.CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token).Set(family_id)
            prim.CreateAttribute("anomaly:source_status", Sdf.ValueTypeNames.String).Set(family["source_status"])
            UsdGeom.Scope.Define(stage, anomaly_path)
            substrate = substrate_material(stage, str(anomaly_path.AppendChild("ExposedSubstrate")), substrate_colour["rgb_linear"], C3_DAMAGE_ROUGHNESS, C3_SUBSTRATE_TABLE.name)
            damage_prim, surface_truth = replace_face(stage, prim, face_index, center, tangent, bitangent, normal, corners, anomaly_path.AppendChild("ReliefProxy"), diameter, "crater", C3_RELIEF_RATIO, TEAR_WIDTH_RATIO, TEAR_LIFT_RATIO, PATCH_SEGMENTS, PATCH_RINGS, damage_material=substrate)
            for labelled in (damage_prim, *damage_prim.GetChildren()):
                UsdSemantics.LabelsAPI.Apply(labelled, "class").CreateLabelsAttr([family["semantic_class"]])
            damage_prim.CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token).Set(family_id)
            resolvable, below = resolve_ranges(diameter)
            record = {**common, **surface_truth, "patch_attempt": 0, "characteristic_size_m": diameter, "centroid_world_m": (center * meters_per_unit).tolist(), "prim": c3_prim_path, "anomaly_prim": str(anomaly_path.AppendChild("ReliefProxy")),
                      "site_selection": "face centre verified against published mirror_closeup instance, depth, and minimum RGB signal",
                      "segment_mapping": {"path": str(C3_MAPPING_PATH), "sha256": sha256_file(C3_MAPPING_PATH), "record": c3_mapping, "override_used": "G1_12S_C3_PRIM_PATH" in os.environ, "resolved_source_path": c3_source_path,
                                          "flight_layout": {"path": str(FLIGHT_LAYOUT_PATH), "sha256": sha256_file(FLIGHT_LAYOUT_PATH)}, "derived_position": c3_position},
                      "source_event": {**source_event, "scene_segment_identity_verified": c3_identity_verified}, "crater_centre_world_m": (center * meters_per_unit).tolist(),
                      "crater_diameter_m": diameter, "relief_ratio_assumption": C3_RELIEF_RATIO,
                      "damage_material": {"path": str(substrate.GetPath()), "substrate": "beryllium", "substrate_source": "Menzel et al. 2023, PASP 135:058002, section 4.1.1", "optical_constants": str(C3_SUBSTRATE_TABLE), "optical_constants_sha256": input_hashes[str(C3_SUBSTRATE_TABLE)], "optical_constants_url": substrate_row["source_url"],
                                          "cie_linear_rgb": list(substrate_colour["rgb_linear"]), "cie_illuminant": CIE_ILLUMINANT.stem, "roughness_assumption": C3_DAMAGE_ROUGHNESS},
                      "severity_achieved": _band(diameter, bands), "resolvable_at_ranges_m": resolvable, "below_resolution_at_ranges_m": below,
                      "geometry_status": "synthetic crater in a replaced source face whose bowl exposes the beryllium substrate; report does not specify crater dimensions or visibility",
                      "source_status": family["source_status"]}
        else:
            tear_length = float(rng.uniform(float(band["min_size_m"]), float(band["max_size_m"])))
            footprint_diameter = tear_length * (1 + TEAR_WIDTH_RATIO**2)**0.5
            prim, face_index, center, tangent, bitangent, normal, corners = surface_candidate(stage, classed_meshes(stage, family["semantic_class"]), footprint_diameter, reference_by_name["sunshield_closeup"]["position"], rng, visible=ReferenceVisibility(RENDER_REFERENCE, "sunshield_closeup").visible)
            anomaly_path = Sdf.Path("/World/G1_12S_Anomalies/SunshieldTear")
            prim.CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token).Set(family_id)
            prim.CreateAttribute("anomaly:source_status", Sdf.ValueTypeNames.String).Set(family["source_status"])
            damage_prim, surface_truth = replace_face(stage, prim, face_index, center, tangent, bitangent, normal, corners, anomaly_path, tear_length, "tear", C3_RELIEF_RATIO, TEAR_WIDTH_RATIO, TEAR_LIFT_RATIO, PATCH_SEGMENTS, PATCH_RINGS)
            UsdSemantics.LabelsAPI.Apply(damage_prim, "class").CreateLabelsAttr([family["semantic_class"]])
            damage_prim.CreateAttribute("anomaly:family", Sdf.ValueTypeNames.Token).Set(family_id)
            resolvable, below = resolve_ranges(tear_length)
            half_length = normal * 0.0 + tangent * (tear_length / meters_per_unit / 2.0)
            record = {**common, **surface_truth, "patch_attempt": 0, "characteristic_size_m": tear_length, "centroid_world_m": (center * meters_per_unit).tolist(), "prim": str(prim.GetPath()), "anomaly_prim": str(anomaly_path),
                      "tear_endpoints_world_m": [((center - half_length) * meters_per_unit).tolist(), ((center + half_length) * meters_per_unit).tolist()],
                      "tear_length_m": tear_length, "tear_width_ratio_assumption": TEAR_WIDTH_RATIO, "tear_lift_ratio_assumption": TEAR_LIFT_RATIO,
                      "site_selection": "face centre verified against published sunshield_closeup instance, depth, and minimum RGB signal",
                      "severity_achieved": _band(tear_length, bands), "resolvable_at_ranges_m": resolvable, "below_resolution_at_ranges_m": below,
                      "geometry_status": "synthetic slit and lifted flaps replacing a source membrane face", "source_status": family["source_status"]}
        if family_id != "mli_missing":
            record["surface_tangent_world"] = tangent.tolist()
            record["surface_bitangent_world"] = bitangent.tolist()
        record["truth_path"] = str(TRUTH_ROOT / family_id / "fault_truth.json")
        record["override"] = os.path.relpath(stage_layer_path, Path(record["truth_path"]).parent)
        record["damaged_root"] = "damaged_target.usda"
        jsonschema.validate(record, truth_schema)
        write_json_atomic(Path(record["truth_path"]), record)
        truth_records[family_id] = record
    print(f"[G1-12S variant] family={family_id} selection={family_id} target={record['prim']} severity={record['severity_achieved']} truth={record['truth_path']}", flush=True)

variant_set.SetVariantSelection("healthy")
root_layer.Save()
for family_id, record in truth_records.items():
    selector_path = Path(record["truth_path"]).parent / record["damaged_root"]
    selector = Sdf.Layer.CreateNew(str(selector_path))
    selector.subLayerPaths = [record["override"]]
    selector.defaultPrim = "World"
    selected = Usd.Stage.Open(selector)
    UsdGeom.SetStageMetersPerUnit(selected, meters_per_unit)
    UsdGeom.SetStageUpAxis(selected, UsdGeom.GetStageUpAxis(stage))
    selected.GetPrimAtPath("/World").GetVariantSets().GetVariantSet(VARIANT_SET).SetVariantSelection(family_id)
    selector.Save()
print(f"[G1-12S layer] path={stage_layer_path} selections={','.join(variant_set.GetVariantNames())} meters_per_unit={meters_per_unit}", flush=True)

# %%
# Switch every variant and verify the original semantic label map remains byte-for-byte equivalent.
for selection in tqdm(("healthy", *ANOMALY_FAMILIES), desc="Variant selections"):
    if not variant_set.SetVariantSelection(selection):
        raise RuntimeError(f"variant selection refused: {VARIANT_SET}={selection}")
    current_labels = source_label_map(stage)
    mismatches = {path: (label, current_labels.get(path)) for path, label in source_labels.items() if current_labels.get(path) != label}
    if mismatches:
        raise RuntimeError(f"source semantic labels changed under {selection}: {list(mismatches.items())[:5]}")
    for prim in stage.Traverse():
        family_id = prim.GetAttribute("anomaly:family").Get() if prim.GetAttribute("anomaly:family") else None
        if family_id == selection and not semantic_class(prim):
            raise RuntimeError(f"anomaly prim is missing its frozen semantic class: {prim.GetPath()}")
    print(f"[G1-12S label check] selection={selection} source_labels={len(source_labels)} status=PASS", flush=True)

variant_set.SetVariantSelection("healthy")
root_layer.Save()
validation_rows = []
for family_id, record in truth_records.items():
    selector_path = Path(record["truth_path"]).parent / record["damaged_root"]
    selected = Usd.Stage.Open(str(selector_path))
    if UsdGeom.GetStageMetersPerUnit(selected) != meters_per_unit or UsdGeom.GetStageUpAxis(selected) != UsdGeom.GetStageUpAxis(source_stage):
        raise RuntimeError(f"selector metadata mismatch: {selector_path}")
    if selected.GetPrimAtPath("/World").GetVariantSets().GetVariantSet(VARIANT_SET).GetVariantSelection() != family_id:
        raise RuntimeError(f"selector did not activate {family_id}")
    actual_holes = set(UsdGeom.Mesh(selected.GetPrimAtPath(record["prim"])).GetHoleIndicesAttr().Get() or [])
    if not set(record["hole_face_indices"]).issubset(actual_holes):
        raise RuntimeError(f"damage holes absent under {family_id}")
    jsonschema.validate(record, truth_schema)
    validation_rows.append({"family":family_id,"metadata_match":True,"selector_match":True,"source_labels_unchanged":True,"truth_schema_valid":True,"surface_area_error_m2":record.get("projected_area_error_m2")})
write_json_atomic(OUTPUT_ROOT / "geometry_validation.json", {"source_stage":str(TARGET_STAGE),"meters_per_unit":meters_per_unit,"up_axis":str(UsdGeom.GetStageUpAxis(stage)),"variants":validation_rows})
print(f"[G1-12S geometry validation] families={len(validation_rows)} report={OUTPUT_ROOT / 'geometry_validation.json'}", flush=True)
acceptance_path = RELEASE_ROOT / "acceptance_report.json"
acceptance_record = {"path": str(acceptance_path), "sha256": sha256_file(acceptance_path)} if acceptance_path.is_file() else {"path": str(acceptance_path), "available": False}
truth_index = {"schema": "fault_truth_index_v1", "variant_stage": str(stage_layer_path), "variant_set": VARIANT_SET,
               "source_stage_sha256": input_hashes[str(TARGET_STAGE)], "source_acceptance_report": acceptance_record,
               "families": {family_id: record["truth_path"] for family_id, record in truth_records.items()},
               "truth_access": registry["truth_access"]["register_field"], "policy_inputs_exclude_truth": True}
write_json_atomic(TRUTH_ROOT / "truth_index.json", truth_index)
print(f"[G1-12S truth] records={len(truth_records)} index={TRUTH_ROOT / 'truth_index.json'} acceptance_report_sha256={acceptance_record.get('sha256', 'absent')}", flush=True)

# %% [markdown]
# ## 5. Paired Renders & Group 2 Handoff
# Launch the pinned Isaac Sim container through `dtlib.container` within the existing Slurm allocation, using the published Kit contract. Retain subprocess output in `renders/capture.log`; `G1_12S_CAPTURE_HEARTBEAT_S` controls progress prints and the shared wrapper retains its silence-stall checks without an absolute elapsed-time cutoff.
# Read fixed exposure settings from the published reference sidecar; the scene does not supply the custom exposure attributes required by stage mode.
# Render healthy and damaged variants from the same camera, lighting preset, exposure, resolution, and path-tracing sample count. The existing capture suite writes RGB, depth, normals, semantic/instance masks, label maps, and per-view sidecars.
# Label a pair visible only when enough damage-mask pixels change by more than the upper quantile of change on the same prim in a band just outside the mask. That band carries the pair's own path-tracing noise, so a positive cannot rest on noise alone; the quantile, band width, guard, chance multiple, and minimum band size are `G1_12S_CONTRAST_*` knobs.

# %%
# Create matched close-up views from the published scene presets and capture the Group 2 mask payload.
reference_views = json.loads(REFERENCE_VIEWS.read_text(encoding="utf-8"))
reference_by_name = {view["name"]: view for view in reference_views}
family_camera = {"c3_micrometeoroid": "mirror_closeup", "sunshield_tear": "sunshield_closeup", "mli_missing": "bus_detail"}
for record in truth_records.values():
    record["capture_reference_fx"] = json.loads(REFERENCE_SIDECAR.read_text())["camera_intrinsics"]["fx"]
views, capture_pairs = matched_views(truth_records, reference_by_name, family_camera, VARIANT_SET)

views_path = OUTPUT_ROOT / "g1_12s_matched_views.json"
write_json_atomic(views_path, views)
render_reference = json.loads(REFERENCE_SIDECAR.read_text(encoding="utf-8"))
resolution = render_reference["camera_params"]["renderProductResolution"]
width, height = int(resolution[0]), int(resolution[1])
total_spp = int(render_reference["total_spp"])
reference_exposure = render_reference["exposure"]
job_id = os.environ.get("SLURM_JOB_ID", "")
visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not job_id or not visible_devices:
    raise RuntimeError("labelled renders require an active Slurm GPU allocation; start the notebook in the project-approved job profile before executing this cell")

capture_command = [
    container.PYTHON, "-m", "programs.capture_suite", "--stage", str(stage_layer_path), "--out-dir", str(RENDER_ROOT),
    "--views", str(views_path), "--width", str(width), "--height", str(height), "--total-spp", str(total_spp),
    "--report", str(RENDER_ROOT / "capture_report.json"), "--contract", str(REFERENCE_CONTRACT), "--exposure-mode", "fixed", "--png", "container",
    "--exposure-time-s", str(reference_exposure["exposure_time_s"]),
    "--tonemap-op", str(reference_exposure["tonemap_op"]),
    "--film-iso", str(reference_exposure["film_iso"]),
    "--f-number", str(reference_exposure["f_number"]),
    "--responsivity", str(reference_exposure["responsivity"]),
    "--srgb-to-gamma" if reference_exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
    "--annotators", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation",
    "--semantic-types", "class", "--require-semantic-classes", os.environ.get("G1_12S_MIN_SEMANTIC_CLASSES", "2"),
    "--variant-prim", "/World", "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8"),
]
capture_log = RENDER_ROOT / "capture.log"
print(f"[G1-12S capture start] job_id={job_id} visible_devices={visible_devices} views={len(views)} resolution={width}x{height} spp={total_spp} image={container.DEFAULT_IMAGE} contract={REFERENCE_CONTRACT} log={capture_log}", flush=True)
capture_step = container.run_step(
    capture_command, log_path=capture_log, job_id=job_id, workdir=PACKAGE_ROOT,
    mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
    env={"DT_KIT_CONTRACT": str(REFERENCE_CONTRACT)}, cache_name=EXPERIMENT,
    timeout_s=float("inf"), heartbeat_s=float(os.environ.get("G1_12S_CAPTURE_HEARTBEAT_S", "30")), check=True,
)
capture_report = json.loads((RENDER_ROOT / "capture_report.json").read_text(encoding="utf-8"))
if capture_report.get("status") != "MEASURED":
    raise RuntimeError(f"capture report did not pass: status={capture_report.get('status')} failure={capture_report.get('failure')} log={capture_log}")

group2_mapping = taxonomy["classes"]
handoff = {
    "schema": "g1_12s_group2_handoff_v1", "task_card": "G1-12S", "downstream_task_card": "G1-24",
    "recipients": ["Yaimara Gonzalez Pineiro", "Arturo Gamboa"], "variant_stage": str(stage_layer_path),
    "variant_set": VARIANT_SET, "capture_report": str(RENDER_ROOT / "capture_report.json"),
    "truth_index": str(TRUTH_ROOT / "truth_index.json"), "truth_field": registry["truth_access"]["register_field"],
    "truth_is_supervision_only": True, "samples": {},
}
for pair in tqdm(capture_pairs, desc="Measure visibility"):
    family_id = pair["family"]
    record = truth_records[family_id]
    measured = measure_pair(RENDER_ROOT, pair, record)
    record.setdefault("capture_observations", {})[pair["id"]] = measured
    write_json_atomic(Path(record["truth_path"]), record)
    handoff["samples"][pair["id"]] = {
        **pair, "semantic_class": record["semantic_class"],
        "group2_mask": group2_mapping[record["semantic_class"]]["group2_mask"],
        "truth_record": record["truth_path"], "detectability": measured,
        "physical_damage_present": True, "observable_positive": measured["observable_positive"],
        "label": measured["label"],
    }
    print(f"[G1-12S visibility] pair={pair['id']} label={measured['label']} pixels={measured['damage_pixels']} contrast_pixels={measured['contrast_pixels']} contrast_fraction={measured['contrast_fraction']:.3f} required={measured['contrast_fraction_required']:.3f} band_pixels={measured['contrast_band_pixels']} rgb_mae={measured['rgb_mae_damage']} band_mae={measured['rgb_mae_band']}", flush=True)
write_json_atomic(OUTPUT_ROOT / "group2_handoff.json", handoff)
visible_families = {row["family"] for row in handoff["samples"].values() if row["purpose"] == "closeup" and row["observable_positive"]}
statuses = {row["detectability"]["status"] for row in handoff["samples"].values()}
visibility_acceptance = {"all_families_visible": visible_families == set(ANOMALY_FAMILIES), "occluded_control": "occluded" in statuses, "below_resolution_control": "below_resolution" in statuses, "flight_identity_verified": c3_identity_verified}
write_json_atomic(OUTPUT_ROOT / "visibility_acceptance.json", visibility_acceptance)
if not all(visibility_acceptance[key] for key in ("all_families_visible", "occluded_control", "below_resolution_control")):
    raise RuntimeError(f"visibility acceptance failed; inspect {OUTPUT_ROOT / 'visibility_acceptance.json'}: {visibility_acceptance}")
print(f"[G1-12S capture done] sidecars={len(views)} report={RENDER_ROOT / 'capture_report.json'} handoff={OUTPUT_ROOT / 'group2_handoff.json'} elapsed_s={time.perf_counter() - started:.1f}", flush=True)

# %% [markdown]
# Preserve the attempt record, truth-only split, input digests, render report, and handoff manifest together. Send the generated handoff manifest to the named G1-24 recipients through the project channel; this notebook does not transmit messages.

# %%
# Report completion separately from publication and flight-identity verification.
print(f"[g1_12s_anomaly_variants_v1 done] pairs={len(capture_pairs)} observable={sum(row['observable_positive'] for row in handoff['samples'].values())} elapsed_s={time.perf_counter()-started:.1f} attempt={ATTEMPT_ROOT}", flush=True)
