# %% [markdown]
# # 1. G1-24 Core Visual Pack V4
# Render the visual half of the JWST core fault pack on the pinned JWST scene v4: the anomaly scenes v3 release's damage layers, each stage re-based onto the pinned scene with a proof that nothing but its base changed, under fault registry v3. One variant for every cell the physics fills in the three visual families, each seen at the inspector's close-up and survey clearances, below resolution and behind other geometry, healthy and damaged from the same camera, light, exposure and samples, passed through the inspector camera model and measured for location and detection with the confirmed rule. Cells the physics leaves empty are named gaps with their reasons.
#
# ## Contents
# - [1. G1-24 Core Visual Pack V4](#1-g1-24-core-visual-pack-v4)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Inputs](#3-inputs)
# - [4. Core Cells & Gaps](#4-core-cells--gaps)
# - [5. Matched Views](#5-matched-views)
# - [6. Captures](#6-captures)
# - [7. Camera Model & Measurements](#7-camera-model--measurements)
# - [8. Acceptance, Handoff & Figures](#8-acceptance-handoff--figures)
# - [9. Summary](#9-summary)
#
# **Goal:** for task card G1-24, publish the visual core on the current JWST scene, drawn with the damage of the release that replaced the retracted v2 variants, with every cell either drawn from sealed physics or named as a gap, and every matched capture labelled from what its own image and instance buffer show.
# **Deliverables:** the cell table with its gaps, the matched views and the occlusion search, the captures with their reports, the camera-model images, a measurement and a label per capture, per-variant truth records, a Group 2 handoff, the visibility acceptance, figures with sidecars, run metadata and a compute plot.
# **Acceptance:** every drawn cell has all four matched purposes rendered healthy and damaged; every location is confirmed in the close-up; every below-resolution control is below resolution; every occlusion control is hidden both by the ray test and in the rendered instance buffer; no capture of uncorrected memory is kept.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU, record its memory-integrity state and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the scene, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import concurrent.futures as futures  # capture launches in parallel lanes
import hashlib  # capture input digests
import json  # records, sidecars and reports
import os  # documented knobs
import subprocess  # device, memory-integrity and git queries
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # GPU arrays
import matplotlib.pyplot as plt  # figures
import numpy as np  # geometry
import pandas as pd  # tables
import psutil  # host resources
import yaml  # registry and scene configuration
from IPython.display import display  # tables
from pxr import Sdf, Usd, UsdGeom  # stage composition and layer inspection
from scipy.spatial import cKDTree  # camera clearance from the observatory's surface samples
from tqdm.auto import tqdm  # loop progress

from dtlib import anomaly_scene as scene_lib  # pins, camera model, footprint ranges and views
from dtlib import (
    container,  # Kit capture steps inside this allocation
    sensor_model,  # inspector camera model
    telemetry,  # background compute sampler
)
from dtlib import defect_confirm as dc  # location and detection measures
from programs.anomaly_surface import world_triangles  # scene triangles in world units
from programs.anomaly_visibility import _segment_hits, occluding_viewpoints  # GPU segment tests against the scene triangles

print(f"[core imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} yaml={yaml.__version__}", flush=True)
print(f"[core imports] defect_confirm={dc.__file__} anomaly_scene={scene_lib.__file__} container image={container.DEFAULT_IMAGE}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every pin, rule and limit is a knob with its default here; the inputs are sealed records and published versions, never working paths.

# %%
# Resolve the parameters and the output tree.
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
EXPERIMENT = "g1_24_core_visual_v4"
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
PACKAGE = Path(os.environ.get("DT_PACKAGE_ROOT", Path.cwd()))
REPO_ROOT = PACKAGE.parent
ASSETS_ROOT = Path(os.environ.get("DT_ASSETS_ROOT", "/data/shared/assets"))
RELEASE_PIN = {"group": "digital_twin", "deliverable": "jwst_anomaly_scenes", "version": os.environ.get("DT_CORE_RELEASE_VERSION", "v3"), "file": "labels/damage_labels.csv"}
FAULT_PACK_PIN = {"group": "digital_twin", "deliverable": "fault_pack", "version": os.environ.get("DT_CORE_FAULT_PACK_VERSION", "v3"), "file": "tables/fault_families.csv"}
REGISTRY_PATH = PACKAGE / os.environ.get("DT_CORE_REGISTRY", "config/targets/jwst/fault_registry_v3.yaml")
SCENE_CONFIG = PACKAGE / os.environ.get("DT_CORE_SCENE_CONFIG", "config/targets/jwst/anomaly_scenes.yaml")
SOURCES_ATTEMPT = Path(os.environ["DT_DAMAGE_SOURCES_ATTEMPT"])  # sealed catalog holding the C3 impact-energy fact
TEAR_MAP_ATTEMPT = Path(os.environ["DT_TEAR_ENERGY_MAP_ATTEMPT"])  # sealed map of impact bands to tear growth
PERFORATION_DRAW_RANK = int(os.environ.get("DT_CORE_PERFORATION_DRAW_RANK", "0"))  # rank by hole size among one band's draws at one site; 0 is the release's median draw
BELOW_PX = float(os.environ.get("DT_CORE_BELOW_RESOLUTION_PX", "0.5"))  # footprint of the below-resolution control
OCCLUSION_DIRECTIONS = int(os.environ.get("DT_CORE_OCCLUSION_DIRECTIONS", "2048"))  # directions searched around each site
OCCLUSION_MAX_RANGE_M = float(os.environ.get("DT_CORE_OCCLUSION_MAX_RANGE_M", "60"))  # farthest occlusion camera
OCCLUSION_STEP_M = float(os.environ.get("DT_CORE_OCCLUSION_STEP_M", "0.5"))  # range step of the occlusion search
OCCLUSION_TOLERANCE_M = float(os.environ.get("DT_SCENES_OCCLUSION_TOLERANCE_M", "0.01"))  # hits this close to the site belong to the site
CLEARANCE_SAMPLE_M = float(os.environ.get("DT_CORE_CLEARANCE_SAMPLE_M", "0.25"))  # spacing of the surface samples the camera clearance is read from
OCCLUSION_MARGIN_PX = float(os.environ.get("DT_CORE_OCCLUSION_MARGIN_PX", "2"))  # pixels beyond the location tolerance the blocker must also cover
OCCLUSION_RING_POINTS = int(os.environ.get("DT_CORE_OCCLUSION_RING_POINTS", "16"))  # rays to the ring around the site
QUERY_WORKERS = int(os.environ.get("DT_CORE_QUERY_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))  # threads of the clearance query
CAPTURE_WORKERS = int(os.environ.get("DT_CORE_CAPTURE_WORKERS", "1"))  # capture launches running at once in this allocation
CAPTURE_HEARTBEAT_S = float(os.environ.get("DT_CAPTURE_HEARTBEAT_S", "60"))
TEST_VARIANTS = int(os.environ.get("DT_CORE_TEST_VARIANTS", "1"))  # variants rendered in test mode
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES, RENDERS, TRUTH, CHECKPOINTS = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures", OUTPUT_ROOT / "renders", OUTPUT_ROOT / "truth", ATTEMPT_ROOT / "checkpoints"
SENSOR_ROOT = RENDERS / "sensor" / dc.SENSOR_STOP
for folder in tqdm((TABLES, FIGURES, RENDERS, TRUTH, CHECKPOINTS, SENSOR_ROOT), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
cp.random.seed(SEED)
print(f"[core params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} package={PACKAGE} release={RELEASE_PIN['deliverable']}@{RELEASE_PIN['version']} fault_pack={FAULT_PACK_PIN['deliverable']}@{FAULT_PACK_PIN['version']}", flush=True)
print(f"[core params] perforation_draw_rank={PERFORATION_DRAW_RANK} below_px={BELOW_PX} occlusion directions={OCCLUSION_DIRECTIONS} max_range_m={OCCLUSION_MAX_RANGE_M} step_m={OCCLUSION_STEP_M} clearance_sample_m={CLEARANCE_SAMPLE_M} capture_workers={CAPTURE_WORKERS}", flush=True)

# %% [markdown]
# ### 2.3 Device, Memory Integrity & Compute Sampler
# Assert the scheduled GPU, record its ECC state and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation, snapshot ECC and start the sampler.
ECC_QUERY = "uuid,name,memory.total,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.pending,remapped_rows.failure"


def ecc_snapshot() -> dict:
    """The granted card's identity and memory-integrity counters."""
    fields = [f.strip() for f in subprocess.run(["nvidia-smi", f"--query-gpu={ECC_QUERY}", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip().split(",")]
    return dict(zip(ECC_QUERY.split(","), fields, strict=True))


JOB_ID, VISIBLE = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not JOB_ID or not VISIBLE:
    raise RuntimeError("labelled renders require an active Slurm GPU allocation; SLURM_JOB_ID or CUDA_VISIBLE_DEVICES is empty")
device = cp.cuda.Device()
ecc_start = ecc_snapshot()
budget = subprocess.run(["jwst-gpu-budget"], capture_output=True, text=True, check=False).stdout.strip().splitlines()
print(f"[core device] job={JOB_ID} device={cp.cuda.runtime.getDeviceProperties(device.id)['name'].decode()} vram_gib={device.mem_info[1] / 2**30:.1f} ecc={ecc_start}", flush=True)
print(f"[core device] budget={budget[-1] if budget else 'unreported'}", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[core compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Inputs
# Read the release, the published fault pack's family table, registry v3, the scene and camera pins, and the sealed physics each cell rests on.

# %% [markdown]
# ### 3.1 Pins & Registry
# Resolve every published input at its `versions/<version>` path with its manifest digest, and the registry's visual families.

# %%
# Resolve the release, the fault pack, the scene and the inspector camera.
scene_config = yaml.safe_load(SCENE_CONFIG.read_text(encoding="utf-8"))
registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
pins = {name: scene_lib.resolve_pin(pin, ASSETS_ROOT, ASSETS_ROOT / "CURRENT.csv") for name, pin in
        (("release", RELEASE_PIN), ("fault_pack", FAULT_PACK_PIN), ("scene", scene_config["scene_pin"]), ("camera", scene_config["inspector_camera"]))}
for name, pin in tqdm(pins.items(), desc="pins"):
    print(f"[core pin] {name}: {pin['deliverable']}@{pin['version']} path={pin['versions_path']} manifest_sha256={pin['manifest_sha256'][:12]} current={pin['current_version']} pin_is_current={pin['pin_is_current']}", flush=True)
if Path(registry["target_stage"]).resolve() != Path(pins["scene"]["file"]).resolve():
    raise RuntimeError(f"registry v3 target stage {registry['target_stage']} differs from the scene pin {pins['scene']['file']}")
RELEASE = Path(pins["release"]["versions_path"])
reproduce = json.loads((RELEASE / "REPRODUCE.json").read_text(encoding="utf-8"))
labels = pd.read_csv(pins["release"]["file"])
families = pd.read_csv(pins["fault_pack"]["file"])
families = families[families.target == registry["target"]].reset_index(drop=True)
inspector = scene_lib.camera_model(Path(pins["camera"]["file"]))
ranges = scene_lib.footprint_ranges(PACKAGE / scene_config["footprint_table"], scene_config["ranges"])
spec = yaml.safe_load((PACKAGE / scene_config["inspector_spec"]).read_text(encoding="utf-8"))
spec_v11 = yaml.safe_load((PACKAGE / registry["inspector_spec"]).read_text(encoding="utf-8"))
RESOLVABLE_PX = float(os.environ.get("G1_12S_RESOLVABLE_PIXELS", str(spec_v11["observability"]["resolvable_pixels"]["value"])))
CLOSEUP_M, SURVEY_M = float(ranges["closeup"]["range_m"]), float(ranges["survey"]["range_m"])
print(f"[core registry] {REGISTRY_PATH.name} schema={registry['schema']} status={registry['status']} visual families={list(registry['families']['visual'])} matched purposes={registry['sample_budget']['visual']['matched_pairs_per_variant']}", flush=True)
print(f"[core camera] {inspector['width']}x{inspector['height']} focal {inspector['focal_length_mm']} mm fx {inspector['fx_px']:.2f} px IFOV {inspector['ifov_rad']:.6g} rad; resolvable {RESOLVABLE_PX:g} px; close-up {CLOSEUP_M} m ({ranges['closeup']['range_source']}), survey {SURVEY_M} m ({ranges['survey']['range_source']})", flush=True)
print(f"[core release] {reproduce['deliverable']}@{reproduce['version']} commit {reproduce['commit'][:12]}: {len(labels)} label rows, {int((labels.drawn.astype(str) == 'True').sum())} drawn; fault pack families for {registry['target']}: {len(families)}", flush=True)
display(families[["family", "kind", "status", "severity_basis", "recurrence_bands", "gates_passed", "gates_total"]])

# %% [markdown]
# ### 3.2 Sealed Physics Behind The Cells
# Read the impact energy of each crater's physics case from its own sealed run, the sourced C3 energy range, and the tear energy map's verdict on every impact band.

# %%
# Read the crater energies, the C3 energy fact and the tear energy map.
RECORDS = Path(os.environ.get("DT_RECORDS_ROOT", "/data/groups/digital_twin/records/runs"))
facts = pd.read_csv(SOURCES_ATTEMPT / "outputs/tables/facts.csv")
c3_fact = facts[facts.fact == "c3_energy_j"].iloc[0]
c3_range_j = [float(v) for v in json.loads(c3_fact["values"].replace("'", '"'))]
print(f"[core physics] C3 energy range {c3_range_j} J from {c3_fact.source_id} p.{c3_fact.page}: {c3_fact.meaning}", flush=True)
tear_summary = json.loads((TEAR_MAP_ATTEMPT / "outputs/run_summary.json").read_text(encoding="utf-8"))
tear_margins = pd.read_csv(TEAR_MAP_ATTEMPT / "outputs/tables/margins.csv")
if tear_summary.get("run_mode") != "full" or tear_summary.get("gates_passed") != tear_summary.get("gates"):
    raise RuntimeError(f"the tear energy map {TEAR_MAP_ATTEMPT} is not a passing full run: {tear_summary.get('run_mode')} {tear_summary.get('gates_passed')}/{tear_summary.get('gates')}")
print(f"[core physics] tear energy map {TEAR_MAP_ATTEMPT.parent.name}: rows={tear_summary['rows']} tears that grow={tear_summary['tears_that_grow']} smallest margin={tear_summary['smallest_margin']:.0f} gates={tear_summary['gates_passed']}/{tear_summary['gates']}", flush=True)
release_truth = {}
for scene in tqdm(sorted(labels.scene.unique()), desc="truth"):
    path = RELEASE / ("single" if (RELEASE / "single" / scene).is_dir() else "combined") / scene / "truth/simulator_truth.json"
    if path.is_file():
        for record in json.loads(path.read_text(encoding="utf-8"))["simulator_truth"]["damage_labels"]:
            release_truth[(scene, record["anomaly_key"])] = record
crater_energy = {}
for (scene, key), record in tqdm(release_truth.items(), desc="crater energies"):
    if record.get("family_class") == "micrometeoroid_crater" and record.get("physics", {}).get("attempt_id"):
        scenarios = pd.read_csv(RECORDS / "semantics_zones_anomalies" / record["physics"]["attempt_id"] / "attempt/outputs/tables/scenarios.csv")
        case = scenarios[scenarios.name == record["physics"]["case"]].iloc[0]
        crater_energy[(scene, key)] = {"case": case["name"], "case_kind": case["kind"], "energy_j": float(case["energy_j"]), "speed_m_s": float(case["speed"]), "projectile": case["projectile"], "run": record["physics"]["attempt_id"]}
for (scene, key), row in crater_energy.items():
    print(f"[core physics] crater {scene} {key}: case {row['case']} ({row['case_kind']}) {row['energy_j']:.4g} J at {row['speed_m_s'] / 1e3:.1f} km/s, {row['projectile']}, run {row['run']}", flush=True)

# %% [markdown]
# ## 4. Core Cells & Gaps
# Lay the registry's visual families against its recurrence bands and the published fault pack's family status, place each drawn release variant in the cell its sealed physics puts it, and name every cell no physics fills.

# %% [markdown]
# ### 4.1 Cell Table
# A crater cell is its physics case's impact energy against the band intervals; a perforation carries its band; a tear is a recorded or an arrested state, and the tear energy map says what each impact band does to the film.

# %%
# Build the cells and the gaps.
bands = registry["families"]["visual"]["film_perforation_spray"]["severity"]["bands"]


def band_of(energy_j: float) -> str | None:
    """The registry band whose energy interval holds an energy, or none."""
    hits = [b["id"] for b in bands if b["energy_k_interval_j"][0] <= energy_j <= b["energy_k_interval_j"][1]]
    return hits[0] if len(hits) == 1 else None


drawn = labels[(labels.drawn.astype(str) == "True") & (labels.scene_kind == "single")].copy()
family_of_class = {f["family_class"]: name for name, f in registry["families"]["visual"].items()}
drawn["registry_family"] = drawn.family_class.map(family_of_class)
cells, gaps = [], []
for name, family in tqdm(registry["families"]["visual"].items(), desc="families"):
    status = families[(families.family == name) & (families.kind == "target_damage")]
    state = status.status.iloc[0] if len(status) else "absent"
    channel = sorted(family.get("channels", {}))
    if state != "assembled" or "visible" not in channel:
        reason = status.reason.iloc[0] if len(status) and isinstance(status.reason.iloc[0], str) else f"fault pack status {state}; channels {channel}"
        gaps.append({"family": name, "cell": "all", "kind": "family", "reason": reason if state != "assembled" else f"no camera channel: {channel}"})
        print(f"[core gap] {name}: family not in the visual core ({state}; channels {channel})", flush=True)
        continue
    members = drawn[drawn.registry_family == name]
    if name == "mirror_crater":
        for (scene, key), energy in sorted(crater_energy.items()):
            if ((members.scene == scene) & (members.anomaly_key == key)).any():
                cells.append({"family": name, "cell": f"{energy['case_kind']}_case", "scene": scene, "anomaly_key": key, "band": band_of(energy["energy_j"]), "energy_j": energy["energy_j"],
                              "basis": f"physics case {energy['case']} of {energy['run']}"})
        for band in bands:
            gaps.append({"family": name, "cell": band["id"], "kind": "band", "reason": f"no crater run at {band['energy_k_interval_j'][0]:.3g} to {band['energy_k_interval_j'][1]:.3g} J; the family ships at the C3 energy only (D-apmc5-488), and the C3 case's {max(e['energy_j'] for e in crater_energy.values() if e['case_kind'] == 'c3'):.3g} J lies in the sourced C3 range {c3_range_j} J"})
    elif name == "film_perforation_spray":
        for row in members.itertuples():
            cells.append({"family": name, "cell": row.severity_band, "scene": row.scene, "anomaly_key": row.anomaly_key, "band": row.severity_band, "energy_j": float(row.impact_energy_j), "basis": "drawn in its band by the release's perforation run (D-apmc5-398: band severities from a test-mode run)"})
    elif name == "membrane_tear":
        for row in members.itertuples():
            sizes = sorted(drawn[(drawn.scene == row.scene) & (drawn.registry_family == name)].characteristic_size_m.astype(float))
            cells.append({"family": name, "cell": "arrested" if float(row.characteristic_size_m) == sizes[-1] and len(set(sizes)) > 1 else "recorded", "scene": row.scene, "anomaly_key": row.anomaly_key, "band": None,
                          "energy_j": float("nan"), "basis": "pd_tear_v1 at design tension, recorded and arrested at a rip-stop"})
        grow = tear_margins.groupby("band").margin_over_design.min() if "margin_over_design" in tear_margins else pd.Series(dtype=float)
        for band in bands:
            gaps.append({"family": name, "cell": band["id"], "kind": "band", "reason": f"an impact in this band leaves its perforation and no tear: the smallest Griffith margin over the design tension is {grow.get(band['id'], float('nan')):.0f} (tear energy map {TEAR_MAP_ATTEMPT.parent.name})"})
cells = pd.DataFrame(cells)
gaps = pd.DataFrame(gaps)
print(f"[core cells] {len(cells)} drawn variants in {cells.groupby(['family', 'cell']).ngroups} cells; {len(gaps)} gaps", flush=True)
display(cells.groupby(["family", "cell"]).size().rename("drawn_variants").reset_index())
display(gaps)

# %% [markdown]
# ### 4.2 One Variant Per Cell
# Keep the registry's one seeded variant per cell: the drawn variant with the lowest global anomaly id, and for a perforation band the draw at the configured size rank of the site with the lowest id. Each variant is rendered on its own release stage under its family's capture preset.

# %%
# Select the variants and their stages.
cells = cells.merge(drawn[["scene", "anomaly_key", "global_anomaly_id", "characteristic_size_m", "x_m", "y_m", "z_m", "parts", "family_class"]], on=["scene", "anomaly_key"])
picked = []
for (family, cell), group in tqdm(cells.groupby(["family", "cell"], sort=False), desc="cells"):
    if family == "film_perforation_spray":
        site = group.loc[group.global_anomaly_id.idxmin(), "scene"].split("_jwst_")[0]
        group = group[group.scene.str.startswith(site + "_")].sort_values("characteristic_size_m")
        picked.append(group.iloc[min(PERFORATION_DRAW_RANK, len(group) - 1)])
    else:
        picked.append(group.loc[group.global_anomaly_id.idxmin()])
    print(f"[core pick] {family} {cell}: {picked[-1]['scene']} {picked[-1]['anomaly_key']} of {len(group)} drawn", flush=True)
variants = pd.DataFrame(picked).reset_index(drop=True)


def stage_of(scene: str, key: str) -> tuple[Path, Path]:
    """The release anomaly stage that sublayers the variant's damage layers, and its scene's healthy stage."""
    folder = RELEASE / "single" / scene
    layer = release_truth[(scene, key)]["damage_layer"]
    wanted = {leaf["layer"] for leaf in layer.get("leaves", {}).values()} or {layer["layer"]}
    stages = []
    for path in sorted(folder.glob("anomaly_scene*.usda")):
        layer_handle = Sdf.Layer.FindOrOpen(str(path))
        if "labeled" not in path.name and wanted <= {Path(sub).name for sub in list(layer_handle.subLayerPaths)}:
            stages.append(path)
    if len(stages) != 1:
        raise RuntimeError(f"{scene} {key}: {len(stages)} release stages sublayer {sorted(wanted)}")
    return stages[0], folder / "healthy_scene.usda"


def capture_preset(scene: str) -> str:
    """The preset the release marks as the family's own capture light for a scene."""
    presets = [p["preset"] for p in json.loads((RELEASE / "single" / scene / "lighting_presets.json").read_text(encoding="utf-8"))["presets"] if p["role"] == "family_capture"]
    if len(presets) != 1:
        raise RuntimeError(f"{scene} marks {len(presets)} family capture presets")
    return presets[0]


variants["vid"] = variants.scene + "__" + variants.anomaly_key
variants["damaged_stage"], variants["healthy_stage"] = zip(*(stage_of(s, k) for s, k in zip(variants.scene, variants.anomaly_key, strict=True)), strict=True)
variants["preset"] = variants.scene.map(capture_preset)
variants["footprint_closeup_px"] = variants.characteristic_size_m.astype(float) * inspector["fx_px"] / CLOSEUP_M
if RUN_MODE != "full":
    variants = variants.head(TEST_VARIANTS)
for row in tqdm(variants.itertuples(), total=len(variants), desc="variants"):
    print(f"[core variant] {row.family} {row.cell}: {row.scene} {row.anomaly_key} (id {row.global_anomaly_id}) size {row.characteristic_size_m * 1e3:.4g} mm, {row.footprint_closeup_px:.3g} px at {CLOSEUP_M:g} m; stage {row.damaged_stage.name}; preset {row.preset}", flush=True)
display(variants[["family", "cell", "scene", "anomaly_key", "band", "energy_j", "characteristic_size_m", "footprint_closeup_px", "preset"]])

# %% [markdown]
# ### 4.3 Stages On The Pinned Scene
# Copy each release stage the captures render into the attempt with its base scene sublayer pointed at the pinned scene and every other sublayer anchored to the release file it names. The copy must export to the release stage's own text once its sublayers and scene pin are restored, and compose the same prims with no composition error, so the captures differ from the release's only by the scene underneath.

# %%
# Re-base the release stages onto the pinned scene and prove nothing else changed.
STAGES = OUTPUT_ROOT / "stages"
SCENE_FILE = Path(pins["scene"]["file"]).resolve()
SCENE_VERSIONS = Path(pins["scene"]["versions_path"]).resolve().parent
SCENE_PIN = f"{pins['scene']['deliverable']}@{pins['scene']['version']}"
print(f"[core rebase] base {SCENE_FILE} ({SCENE_PIN}, manifest {pins['scene']['manifest_sha256'][:12]}); release stages from {RELEASE}; re-based copies under {STAGES}", flush=True)


def rebase_stage(source: Path) -> dict:
    """Write a release stage over the pinned scene and prove the copy differs from it by its base sublayer and scene pin alone."""
    release_layer = Sdf.Layer.FindOrOpen(str(source))
    paths = list(release_layer.subLayerPaths)
    bases = [p for p in paths if Path(p).is_absolute() and Path(p).resolve().is_relative_to(SCENE_VERSIONS)]
    if len(bases) != 1:
        raise RuntimeError(f"{source}: {len(bases)} base scene sublayers under {SCENE_VERSIONS}")
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(release_layer)
    layer.subLayerPaths = [str(SCENE_FILE) if p == bases[0] else p if Path(p).is_absolute() else str((source.parent / p).resolve()) for p in paths]
    layer.customLayerData = {**dict(release_layer.customLayerData), "scene_pin": SCENE_PIN, "scene_manifest_sha256": pins["scene"]["manifest_sha256"],
                             "rebased_from": str(source), "rebased_from_sha256": scene_lib.sha256_file(source)}
    target = STAGES / source.parent.name / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + ".partial.usda")
    layer.Export(str(partial))
    partial.replace(target)
    check = Sdf.Layer.OpenAsAnonymous(str(target))
    check.subLayerPaths, check.customLayerData = paths, dict(release_layer.customLayerData)
    if check.ExportToString() != release_layer.ExportToString():
        raise RuntimeError(f"{target}: the re-based stage differs from {source} beyond its sublayer paths and scene pin")
    rebased_stage, release_stage = Usd.Stage.Open(str(target)), Usd.Stage.Open(str(source))
    errors = [str(e) for e in rebased_stage.GetCompositionErrors()]
    prims, release_prims = [str(p.GetPath()) for p in rebased_stage.TraverseAll()], [str(p.GetPath()) for p in release_stage.TraverseAll()]
    if errors or prims != release_prims:
        raise RuntimeError(f"{target}: composition errors {errors[:3]}; prims {len(prims)} against the release's {len(release_prims)}")
    return {"scene": source.parent.name, "stage": source.name, "release": str(source), "release_sha256": scene_lib.sha256_file(source), "rebased": str(target), "rebased_sha256": scene_lib.sha256_file(target),
            "base_from": bases[0], "base_to": str(SCENE_FILE), "scene_pin_from": release_layer.customLayerData.get("scene_pin"), "scene_pin_to": SCENE_PIN, "prims": len(prims), "composition_errors": 0,
            "proof": "export equals the release stage with its sublayers and scene pin restored; same prims"}


rebased = {}
for path in tqdm(sorted({*variants.damaged_stage, *variants.healthy_stage}), desc="re-based stages"):
    rebased[path] = rebase_stage(Path(path))
    r = rebased[path]
    print(f"[core rebase] {r['scene']}/{r['stage']}: {r['scene_pin_from']} -> {r['scene_pin_to']} prims={r['prims']} composition_errors=0 sha256 {r['release_sha256'][:12]} -> {r['rebased_sha256'][:12]}", flush=True)
pd.DataFrame(rebased.values()).to_csv(TABLES / "rebased_stages.csv", index=False)
variants["release_damaged_stage"], variants["release_healthy_stage"] = variants.damaged_stage, variants.healthy_stage
variants["damaged_stage"] = variants.release_damaged_stage.map(lambda p: Path(rebased[p]["rebased"]))
variants["healthy_stage"] = variants.release_healthy_stage.map(lambda p: Path(rebased[p]["rebased"]))
print(f"[core rebase] {len(rebased)} stages re-based and proven; table {TABLES / 'rebased_stages.csv'}", flush=True)
display(pd.DataFrame(rebased.values())[["scene", "stage", "scene_pin_from", "scene_pin_to", "prims", "composition_errors"]])

# %% [markdown]
# ## 5. Matched Views
# Place the four matched purposes for each variant: the release's own close-up and survey cameras, a below-resolution camera on the close-up line, and an occlusion camera found by searching around the site.

# %% [markdown]
# ### 5.1 Scene Geometry & Clearance
# Gather the pinned scene's triangles for the segment tests and sample its surfaces into a tree the camera clearance is read from; a camera stands at least the inspector's minimum clearance from every surface.

# %%
# Gather the scene triangles and build the clearance tree.
sampler.set_phase("views")
print(f"[core geometry] opening {pins['scene']['file']} for triangles and clearance samples at {CLEARANCE_SAMPLE_M} m spacing", flush=True)
stage = Usd.Stage.Open(pins["scene"]["file"])
METERS_PER_UNIT = float(UsdGeom.GetStageMetersPerUnit(stage))
cache, blocks, prims_per_triangle = UsdGeom.XformCache(), [], []
for prim in tqdm([p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible], desc="scene triangles"):
    block = world_triangles(prim, cache)
    blocks.append(block)
    prims_per_triangle.extend([str(prim.GetPath())] * len(block))
scene_triangles = np.concatenate(blocks)
prims_per_triangle = np.asarray(prims_per_triangle, dtype=object)
tri_m = scene_triangles * METERS_PER_UNIT
areas = 0.5 * np.linalg.norm(np.cross(tri_m[:, 1] - tri_m[:, 0], tri_m[:, 2] - tri_m[:, 0]), axis=1)
counts = np.ceil(areas / CLEARANCE_SAMPLE_M**2).astype(np.int64)
rng = np.random.default_rng(SEED)
owner = np.repeat(np.arange(len(tri_m)), counts)
r1, r2 = rng.random(len(owner)), rng.random(len(owner))
flip = r1 + r2 > 1
r1, r2 = np.where(flip, 1 - r1, r1), np.where(flip, 1 - r2, r2)
interior = tri_m[owner, 0] + r1[:, None] * (tri_m[owner, 1] - tri_m[owner, 0]) + r2[:, None] * (tri_m[owner, 2] - tri_m[owner, 0])
surface = np.concatenate([tri_m.reshape(-1, 3), interior])
tree = cKDTree(surface)
print(f"[core geometry] meters_per_unit={METERS_PER_UNIT} triangles={len(scene_triangles)} meshes={len(blocks)} surface area={areas.sum():.1f} m2 clearance samples={len(surface)} spacing={CLEARANCE_SAMPLE_M} m", flush=True)

# %% [markdown]
# ### 5.2 Close-Up, Survey & Below Resolution
# Take the close-up and survey cameras from the release scene's own views, and put the below-resolution camera on the close-up line where the variant spans the configured fraction of a pixel, never nearer than the close-up.

# %%
# Build the close-up, survey and below-resolution views.
print(f"[core views] close-up and survey from each release scene's views.json; below resolution at {BELOW_PX:g} px, never nearer than {CLOSEUP_M:g} m", flush=True)
CAPTURE_KEYS = ("position", "look_at", "up", "focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm", "require_semantic_classes")
views = {}
for row in tqdm(variants.itertuples(), total=len(variants), desc="views"):
    release_views = {v["name"]: v for v in json.loads((RELEASE / "single" / row.scene / "views.json").read_text(encoding="utf-8"))}
    close, survey = release_views["closeup"], release_views["survey"]
    if abs(close["focal_length_mm"] - inspector["focal_length_mm"]) > 1e-6 or abs(survey["focal_length_mm"] - inspector["focal_length_mm"]) > 1e-6:
        raise RuntimeError(f"{row.scene}: release close-up or survey is not at the inspector lens")
    site = np.asarray([row.x_m, row.y_m, row.z_m], dtype=float) / METERS_PER_UNIT
    direction = np.asarray(close["position"], dtype=float) - np.asarray(close["look_at"], dtype=float)
    direction /= np.linalg.norm(direction)
    below_m = max(CLOSEUP_M, inspector["fx_px"] * float(row.characteristic_size_m) / BELOW_PX)
    below = {**{k: v for k, v in close.items() if k in CAPTURE_KEYS}, "position": (site + direction * below_m / METERS_PER_UNIT).tolist(), "look_at": site.tolist()}
    views[row.vid] = {"closeup": {k: v for k, v in close.items() if k in CAPTURE_KEYS} | {"range_m": CLOSEUP_M},
                      "reference": {k: v for k, v in survey.items() if k in CAPTURE_KEYS} | {"range_m": SURVEY_M},
                      "below_resolution": below | {"range_m": below_m}}
    print(f"[core views] {row.vid}: close-up {CLOSEUP_M:g} m ({row.footprint_closeup_px:.3g} px), survey {SURVEY_M:g} m ({row.characteristic_size_m * inspector['fx_px'] / SURVEY_M:.3g} px), below resolution {below_m:.4g} m ({row.characteristic_size_m * inspector['fx_px'] / below_m:.3g} px)", flush=True)

# %% [markdown]
# ### 5.3 Occlusion Search
# Cast a ray from each site in many directions against the scene with the variant's own host meshes removed; where other geometry crosses it, step a camera out along the ray to the first range that keeps the inspector's minimum clearance from every surface, keep the nearest such camera, and confirm with the camera-to-site segment test that other geometry hides the site.

# %%
# Search each site for the nearest occluded camera with clearance.
prim_names = prims_per_triangle.astype(str)
UP = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[str(UsdGeom.GetStageUpAxis(stage))]]
UP_GUARD = float(os.environ.get("DT_CORE_UP_GUARD_COS", "0.98"))  # look-at is undefined along the stage up axis
golden = np.pi * (3 - np.sqrt(5))
k = np.arange(OCCLUSION_DIRECTIONS)
zc = 1 - 2 * (k + 0.5) / OCCLUSION_DIRECTIONS
directions = np.stack([np.sqrt(1 - zc**2) * np.cos(golden * k), np.sqrt(1 - zc**2) * np.sin(golden * k), zc], axis=1)
steps = np.arange(CLOSEUP_M, OCCLUSION_MAX_RANGE_M + OCCLUSION_STEP_M / 2, OCCLUSION_STEP_M)
chunk = int(os.environ.get("G1_12S_RAY_CHUNK", "65536"))
occlusion = {}
for row in tqdm(variants.itertuples(), total=len(variants), desc="occlusion search"):
    record = release_truth[(row.scene, row.anomaly_key)]
    leaves = record["damage_layer"].get("leaves", {})
    hosts = sorted({leaf["host_prim"] for name, leaf in leaves.items() if name != "deposit"} or {record["prim"]})
    own = np.zeros(len(prims_per_triangle), dtype=bool)
    for host in hosts:
        own |= (prim_names == host) | np.char.startswith(prim_names, host + "/")
    site_m = np.asarray([row.x_m, row.y_m, row.z_m], dtype=float)
    site = site_m / METERS_PER_UNIT
    start = site + directions * OCCLUSION_TOLERANCE_M / METERS_PER_UNIT
    hit, which, _ = _segment_hits(start, site + directions * OCCLUSION_MAX_RANGE_M / METERS_PER_UNIT, scene_triangles[~own], chunk)
    hit_m = np.where(np.isfinite(hit), hit * METERS_PER_UNIT + OCCLUSION_TOLERANCE_M, np.inf)
    crossed = np.isfinite(hit_m)
    beyond = steps[None, :] > hit_m[crossed][:, None]
    cams = site_m[None, None, :] + directions[crossed][:, None, :] * steps[None, :, None]
    nearest = np.zeros(beyond.shape)
    nearest[beyond] = tree.query(cams[beyond], distance_upper_bound=CLOSEUP_M + CLEARANCE_SAMPLE_M, workers=QUERY_WORKERS)[0]
    clear = beyond & (nearest >= CLOSEUP_M + CLEARANCE_SAMPLE_M)
    found = sorted(((float(steps[clear[i].argmax()]), directions[crossed][i], float(hit_m[crossed][i])) for i in np.flatnonzero(clear.any(axis=1))), key=lambda f: f[0])
    plan = None
    tangent, bitangent = np.asarray(record["surface_tangent_world"], dtype=float), np.asarray(record["surface_bitangent_world"], dtype=float)
    angles = np.linspace(0, 2 * np.pi, OCCLUSION_RING_POINTS, endpoint=False)
    tried = 0
    for range_m, d, first in found:
        if abs(float(d @ UP)) > UP_GUARD:
            continue
        tried += 1
        position = (site_m + d * range_m) / METERS_PER_UNIT
        blocked = occluding_viewpoints(scene_triangles[~own], prims_per_triangle[~own], site, hosts[0], [("occlusion", position)], OCCLUSION_TOLERANCE_M / METERS_PER_UNIT)
        if not blocked:
            continue
        # the blocker must also cover every pixel the location test could read, so the variant's own prims cannot show beside the hidden centre
        ring_px = 0.5 * float(row.characteristic_size_m) * inspector["fx_px"] / range_m + dc.HIT_TOL_PX + OCCLUSION_MARGIN_PX
        ring_m = ring_px * range_m * inspector["ifov_rad"]
        ring = site_m + ring_m * (np.cos(angles)[:, None] * tangent + np.sin(angles)[:, None] * bitangent)
        ring_hit, _, ring_len = _segment_hits(np.repeat(position[None], len(ring), axis=0), ring / METERS_PER_UNIT, scene_triangles[~own], chunk)
        if not bool(np.all(np.isfinite(ring_hit) & (ring_hit < ring_len - OCCLUSION_TOLERANCE_M / METERS_PER_UNIT))):
            continue
        plan = {"position": position.tolist(), "range_m": range_m, "first_crossing_m": first, "blocker_prim": blocked[0]["blocker_prim"], "clearance_m": float(tree.query(site_m + d * range_m)[0]),
                "ring_radius_px": ring_px, "ring_radius_m": ring_m, "candidates_tried": tried, "hosts_removed": hosts}
        break
    if plan is None:
        raise RuntimeError(f"{row.vid}: no camera within {OCCLUSION_MAX_RANGE_M} m both hidden by other geometry and {CLOSEUP_M} m clear of every surface")
    occlusion[row.vid] = plan
    views[row.vid]["occlusion_control"] = {**{k: v for k, v in views[row.vid]["closeup"].items() if k in CAPTURE_KEYS}, "position": plan["position"], "look_at": site.tolist(), "range_m": plan["range_m"]}
    blocked = {b["source_view"]: b["blocker_prim"] for b in occluding_viewpoints(scene_triangles[~own], prims_per_triangle[~own], site, hosts[0], [(p, v["position"]) for p, v in views[row.vid].items()], OCCLUSION_TOLERANCE_M / METERS_PER_UNIT)}
    for purpose, view in views[row.vid].items():
        view["ray_blocked_by"] = blocked.get(purpose)
    print(f"[core occlusion] {row.vid}: {int(np.isfinite(hit_m).sum())}/{OCCLUSION_DIRECTIONS} directions cross other geometry, {len(found)} keep clearance, {plan['candidates_tried']} tried; camera at {plan['range_m']:.2f} m, clearance {plan['clearance_m']:.2f} m, hidden by {plan['blocker_prim']} over a {plan['ring_radius_px']:.2f} px ring", flush=True)
pd.DataFrame([{"vid": vid, **{k: v for k, v in plan.items() if k not in ('position', 'hosts_removed')}, "hosts_removed": json.dumps(plan["hosts_removed"])} for vid, plan in occlusion.items()]).to_csv(TABLES / "occlusion_plans.csv", index=False)
print(f"[core occlusion] plans for {len(occlusion)} variants written to {TABLES / 'occlusion_plans.csv'}", flush=True)

# %% [markdown]
# ### 5.4 View Geometry
# Plot every camera around the observatory with its site, so the reader sees where each purpose stands.

# %%
# Draw the view geometry with its sidecar.
print(f"[core figure] drawing {sum(len(v) for v in views.values())} cameras over {min(len(surface), 40000)} surface samples", flush=True)
figure = plt.figure(figsize=(11, 8))
axis = figure.add_subplot(projection="3d")
shown = surface[rng.choice(len(surface), size=min(len(surface), 40000), replace=False)]
axis.scatter(*shown.T, s=0.2, c="#9a9a9a", alpha=0.25)
colors = {"closeup": "#76b900", "reference": "#1f77b4", "below_resolution": "#9467bd", "occlusion_control": "#d62728"}
geometry_rows = []
for row in tqdm(variants.itertuples(), total=len(variants), desc="geometry figure"):
    axis.scatter(row.x_m, row.y_m, row.z_m, s=30, c="black", marker="x")
    for purpose, view in views[row.vid].items():
        position = np.asarray(view["position"]) * METERS_PER_UNIT
        if view["range_m"] <= OCCLUSION_MAX_RANGE_M:
            axis.plot(*np.stack([position, [row.x_m, row.y_m, row.z_m]]).T, c=colors[purpose], lw=0.8)
        geometry_rows.append({"vid": row.vid, "purpose": purpose, "range_m": view["range_m"], "position_m": position.tolist(), "site_m": [row.x_m, row.y_m, row.z_m]})
axis.set_title("Matched cameras within the occlusion search radius: close-up green, survey blue, below resolution purple, occlusion red")
axis.set_xlabel("x m")
axis.set_ylabel("y m")
axis.set_zlabel("z m")
figure.tight_layout()
figure.savefig(FIGURES / "view_geometry.png", dpi=100)
(FIGURES / "view_geometry.sidecar.json").write_text(json.dumps(geometry_rows, indent=2))
print(f"[core figure] wrote {FIGURES / 'view_geometry.png'} with {len(geometry_rows)} cameras", flush=True)
plt.show()

# %% [markdown]
# ## 6. Captures
# Render each release stage once per state with the family preset's published Kit contract, exposure and sample count, calibrated on the view that preset itself probed; a launch whose report passed on identical inputs is reused.

# %% [markdown]
# ### 6.1 Launch Plan
# One healthy launch per scene holds every variant of that scene; one damaged launch per stage.

# %%
# Plan the launches and write their view lists.
sampler.set_phase("render")


def preset_settings(preset: str) -> dict:
    """The published preset's contract, exposure, sample count and calibration camera, refusing a preset whose views disagree."""
    root = Path(pins["scene"]["versions_path"]) / "validation_renders" / preset
    sidecars = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*.sidecar.json"))]
    exposures = {json.dumps(s["exposure"]["readback"] if "readback" in s["exposure"] else s["exposure"], sort_keys=True) for s in sidecars}
    spps = {int(s["total_spp"]) for s in sidecars}
    if len(spps) != 1 or len(exposures) != 1:
        raise RuntimeError(f"preset {preset}: {len(spps)} sample counts and {len(exposures)} exposures across its published views")
    probe = {v["name"]: v for v in json.loads((root / "views.json").read_text(encoding="utf-8"))}[sidecars[0]["exposure"]["probe"]["view"]]
    return {"contract": root / "kit_contract.json", "exposure": sidecars[0]["exposure"], "spp": spps.pop(), "calibration": {k: v for k, v in probe.items() if k in CAPTURE_KEYS} | {"tag": f"published {probe['name']}"}}


settings = {preset: preset_settings(preset) for preset in tqdm(sorted(variants.preset.unique()), desc="presets")}
for preset, s in settings.items():
    print(f"[core preset] {preset}: spp {s['spp']} exposure_s {s['exposure']['exposure_time_s']} iso {s['exposure']['film_iso']} f/{s['exposure']['f_number']} contract {s['contract']}", flush=True)
launches = []
plan = [(("healthy", k), g) for k, g in variants.groupby("healthy_stage", sort=False)] + [(("damaged", k), g) for k, g in variants.groupby("damaged_stage", sort=False)]
for (state, stage_path), group in tqdm(plan, desc="launches"):
    presets = sorted(group.preset.unique())
    if len(presets) != 1:
        raise RuntimeError(f"stage {stage_path} carries variants under {presets}; one preset per launch")
    preset = presets[0]
    name = f"{state}__{Path(stage_path).parent.name}__{Path(stage_path).stem}"
    aux = [{"prim": "/World/Environment", "set": "lighting", "selection": preset}]
    rows = [{**settings[preset]["calibration"], "name": f"{name}__calibration", "auxiliary_variants": aux}]
    rows += [{**{k: v for k, v in view.items() if k in CAPTURE_KEYS}, "name": f"{state}__{vid}__{purpose}", "tag": f"G1-24 core {purpose}", "require_semantic_classes": 1, "auxiliary_variants": aux}
             for vid in group.vid for purpose, view in views[vid].items()]
    launches.append({"launch": name, "state": state, "stage": Path(stage_path), "preset": preset, "rows": rows})
for launch in tqdm(launches, desc="launch plan"):
    print(f"[core launch] {launch['launch']}: stage {launch['stage'].relative_to(STAGES)} preset {launch['preset']} views {len(launch['rows'])}", flush=True)
display(pd.DataFrame([{"launch": launch["launch"], "state": launch["state"], "stage": str(launch["stage"].relative_to(STAGES)), "preset": launch["preset"], "views": len(launch["rows"])} for launch in launches]))

# %% [markdown]
# ### 6.2 Render
# Run the launches in the configured number of lanes; each lane is its own container step in this allocation, and a launch's report is its verdict.

# %%
# Run every launch, reusing a passed launch on identical inputs.
probe_path = TABLES / "gpu_probe.json"
probe = subprocess.Popen(["jwst-gpu-preflight", "probe", "--seconds", os.environ.get("DT_CORE_PROBE_S", "300"), "--uuid", ecc_start["uuid"], "--out", str(probe_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(f"[core probe start] pid={probe.pid} out={probe_path}", flush=True)


def run_launch(launch: dict) -> dict:
    """One capture launch, or its cached report when its inputs are unchanged."""
    name, rows, s = launch["launch"], launch["rows"], settings[launch["preset"]]
    views_path = RENDERS / f"views_{name}.json"
    views_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    exposure = s["exposure"]
    command = [container.PYTHON, "-m", "programs.capture_suite", "--stage", str(launch["stage"]), "--out-dir", str(RENDERS), "--views", str(views_path), "--width", str(inspector["width"]), "--height", str(inspector["height"]),
               "--total-spp", str(s["spp"]), "--report", str(RENDERS / f"capture_report_{name}.json"), "--contract", str(s["contract"]), "--exposure-mode", "fixed", "--exposure-calibration-view", rows[0]["name"],
               "--png", "container", "--exposure-time-s", str(exposure["exposure_time_s"]), "--tonemap-op", str(exposure["tonemap_op"]), "--film-iso", str(exposure["film_iso"]), "--f-number", str(exposure["f_number"]),
               "--responsivity", str(exposure["responsivity"]), "--srgb-to-gamma" if exposure["srgb_to_gamma"] else "--no-srgb-to-gamma",
               "--annotators", "rgb,HdrColor,distance_to_camera,normals,semantic_segmentation,instance_segmentation,instance_id_segmentation", "--semantic-types", "class",
               "--variant-settle-updates", os.environ.get("DT_VARIANT_SETTLE_UPDATES", "8")]
    digest = hashlib.sha256(scene_lib.sha256_file(launch["stage"]).encode() + views_path.read_bytes() + json.dumps(command).encode()).hexdigest()
    stamp, report_path = RENDERS / f"capture_{name}.inputs_sha256", RENDERS / f"capture_report_{name}.json"
    if stamp.is_file() and stamp.read_text().strip() == digest and report_path.is_file() and json.loads(report_path.read_text(encoding="utf-8")).get("status") == "MEASURED":
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print(f"[core capture cache hit] {name} inputs {digest[:12]} report {report_path} saved_s={report.get('elapsed_s')}", flush=True)
        return report
    print(f"[core capture start] {name} views={len(rows)} preset={launch['preset']} spp={s['spp']} log={RENDERS / f'capture_{name}.log'}", flush=True)
    t0 = time.perf_counter()
    step = container.run_step(command, log_path=RENDERS / f"capture_{name}.log", job_id=JOB_ID, workdir=PACKAGE, mounts=(*container.default_mounts(EXPERIMENT), (REPO_ROOT, REPO_ROOT)),
                              env={"DT_KIT_CONTRACT": str(s["contract"]), "DT_CAPTURE_STAGE_RECORD": "relative"}, cache_name=EXPERIMENT, timeout_s=float("inf"), heartbeat_s=CAPTURE_HEARTBEAT_S, check=False)
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {"status": "NO_REPORT"}
    log_text = (RENDERS / f"capture_{name}.log").read_text(encoding="utf-8", errors="replace")
    close_after_report = log_text.rfind("[KIT close] start") > log_text.rfind("[CAPTURE report]") >= 0
    if report.get("status") != "MEASURED" or (step.returncode != 0 and not close_after_report):
        raise RuntimeError(f"capture did not pass: {name} returncode={step.returncode} status={report.get('status')} failure={report.get('failure')}")
    stamp.write_text(digest + "\n", encoding="utf-8")
    print(f"[core capture done] {name} views={len(rows)} elapsed_s={time.perf_counter() - t0:.1f} peak_process_mib={report.get('memory_peak', {}).get('peak_process_mib')}", flush=True)
    return report


reports = {}
with futures.ThreadPoolExecutor(max_workers=CAPTURE_WORKERS) as pool:
    pending = {pool.submit(run_launch, launch): launch["launch"] for launch in launches}
    for done in tqdm(futures.as_completed(pending), total=len(pending), desc="capture launches"):
        reports[pending[done]] = done.result()
        print(f"[core capture progress] {len(reports)}/{len(launches)} launches passed", flush=True)
output, _ = probe.communicate()
print(f"[core probe done] returncode={probe.returncode} out={probe_path} tail={output.strip().splitlines()[-2:] if output else []}", flush=True)

# %% [markdown]
# ### 6.3 Capture Cost
# Tabulate the render time of every view and the elapsed time and peak memory of every launch.

# %%
# Tabulate time and memory per view and launch.
print(f"[core cost] reading {sum(len(launch['rows']) for launch in launches)} sidecars from {RENDERS}", flush=True)
cost = []
for launch in tqdm(launches, desc="cost"):
    for row in launch["rows"]:
        sidecar = json.loads((RENDERS / f"{row['name']}.sidecar.json").read_text(encoding="utf-8"))
        cost.append({"launch": launch["launch"], "state": launch["state"], "view": row["name"], "render_s": sidecar["timing"]["render_s"], "spp": sidecar.get("total_spp"),
                     "launch_elapsed_s": reports[launch["launch"]].get("elapsed_s"), "peak_process_mib": reports[launch["launch"]].get("memory_peak", {}).get("peak_process_mib"),
                     "peak_device_used_mib": reports[launch["launch"]].get("memory_peak", {}).get("peak_device_used_mib")})
cost = pd.DataFrame(cost)
cost.to_csv(TABLES / "gpu_cost.csv", index=False)
gpu_probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.is_file() else {}
print(f"[core cost] {len(cost)} views over {len(launches)} launches: render median {cost.render_s.median():.1f} s max {cost.render_s.max():.1f} s; launch elapsed median {cost.groupby('launch').launch_elapsed_s.first().median():.0f} s; probe keys {sorted(gpu_probe)[:8]}", flush=True)
display(cost.groupby("launch").agg(views=("view", "size"), render_s=("render_s", "sum"), launch_elapsed_s=("launch_elapsed_s", "first"), peak_process_mib=("peak_process_mib", "first")).reset_index())

# %% [markdown]
# ## 7. Camera Model & Measurements
# Pass every capture through the inspector camera model with its own seeded draw, then measure location and detection with the confirmed rule and label each capture from what it shows.

# %% [markdown]
# ### 7.1 Camera Model
# One seeded draw per state, variant and purpose at the sheet exposure.

# %%
# Make the camera-model images.
sampler.set_phase("sensor")
cam_model = sensor_model.camera_model(spec)
print(f"[core camera model] {len(variants) * 4 * 2} images through the inspector camera model at exposure {cam_model['exposure_s']} s, stop {dc.SENSOR_STOP}", flush=True)
draws = []
for row in tqdm(variants.itertuples(), total=len(variants), desc="camera model"):
    for purpose in views[row.vid]:
        for state in ("healthy", "damaged"):
            name = f"{state}__{row.vid}__{purpose}"
            draw = sensor_model.sensor_view(RENDERS, SENSOR_ROOT, name, cam_model, 1.0, sensor_model.draw_seed(SEED, int(row.global_anomaly_id), row.preset, purpose, state, dc.SENSOR_STOP))
            draws.append({"vid": row.vid, "purpose": purpose, "state": state, "mean_signal_e": draw["mean_signal_e"], "saturated_fraction": draw["saturated_fraction"]})
draws = pd.DataFrame(draws)
draws.to_csv(TABLES / "camera_model_draws.csv", index=False)
print(f"[core camera model] {len(draws)} images at exposure {cam_model['exposure_s']} s into {SENSOR_ROOT}; damaged saturation max {draws[draws.state == 'damaged'].saturated_fraction.max():.4f}", flush=True)

# %% [markdown]
# ### 7.2 Location, Detection & Labels
# A capture is occluded when other geometry crosses the segment from its camera to the site and none of the variant's prims lie at the projected centre; below resolution when its footprint spans fewer than the resolvable pixels; visible when it is resolved and detected; detected but unresolved when the change is found at a footprint under the resolvable size, which is never an observable positive (D-apmc5-346).

# %%
# Measure every matched capture and label it.
sampler.set_phase("measure")
measures = []
for i, row in enumerate(tqdm(variants.itertuples(), total=len(variants), desc="measure")):
    parts = json.loads(row.parts)
    part_roots, patch_roots = list(parts.values()), [v for name, v in parts.items() if name != "deposit"]
    for purpose in views[row.vid]:
        stems = {state: RENDERS / f"{state}__{row.vid}__{purpose}" for state in ("damaged", "healthy")}
        capture = dc.Capture(row.scene, row.anomaly_key, row.preset, purpose, stems["damaged"], stems["healthy"], SENSOR_ROOT / f"{stems['damaged'].name}__rgb.npy", SENSOR_ROOT / f"{stems['healthy'].name}__rgb.npy")
        seed = SEED + 1000 * i + len(measures)
        m = dc.measure(capture, (float(row.x_m), float(row.y_m), float(row.z_m)), float(row.characteristic_size_m), part_roots, patch_roots, inspector, CLOSEUP_M, seed)
        resolved = bool(m["in_frame"] and m["footprint_px"] >= RESOLVABLE_PX)
        ray_blocked = views[row.vid][purpose]["ray_blocked_by"] is not None
        if not m["in_frame"]:
            label = "out_of_frame"
        elif ray_blocked and not m["location_confirmed"]:
            label = "occluded"
        elif m["detected"] and resolved:
            label = "visible"
        elif m["detected"]:
            label = "detected_unresolved"
        elif not resolved:
            label = "below_resolution"
        else:
            label = "unresolved"
        m |= {"vid": row.vid, "family": row.family, "cell": row.cell, "purpose": purpose, "seed": seed, "resolved": resolved, "ray_blocked_by": views[row.vid][purpose]["ray_blocked_by"], "label": f"damaged_{label}", "observable_positive": label == "visible",
              "frame_control_z": json.dumps([round(float(z), 4) for z in m.get("frame_control_z") or []])}
        measures.append(m)
        print(f"[core measure] {row.vid} {purpose}: range {m['range_m']:.4g} m footprint {m['footprint_px']:.3g} px located={m['location_confirmed']} z={m.get('peak_z', float('nan')):.2f} detected={m['detected']} label={m['label']}", flush=True)
measures = pd.DataFrame(measures)
measures.to_parquet(TABLES / "captures.parquet")
measures.drop(columns=["frame_control_z"]).to_csv(TABLES / "captures.csv", index=False)
print(f"[core measure] {len(measures)} captures: labels {measures.label.value_counts().to_dict()}", flush=True)
display(measures.pivot_table(index=["family", "cell", "vid"], columns="purpose", values="label", aggfunc="first"))

# %% [markdown]
# ## 8. Acceptance, Handoff & Figures
# Check every matched purpose against what it must show, write the truth records and the Group 2 handoff, and draw the captures.

# %% [markdown]
# ### 8.1 Acceptance
# The close-up confirms the location; the below-resolution control is below resolution; the occlusion control is hidden by the ray test and shows none of the variant at its centre.

# %%
# Apply the visibility acceptance.
rows = []
for vid, group in tqdm(measures.groupby("vid", sort=False), desc="acceptance"):
    by = group.set_index("purpose")
    rows.append({"vid": vid, "family": group.family.iloc[0], "cell": group.cell.iloc[0], "purposes": sorted(by.index), "all_purposes": set(by.index) == set(registry["sample_budget"]["visual"]["matched_pairs_per_variant"]),
                 "closeup_located": bool(by.loc["closeup", "location_confirmed"]), "closeup_label": by.loc["closeup", "label"],
                 "below_resolution_as_declared": not bool(by.loc["below_resolution", "resolved"]) and bool(by.loc["below_resolution", "in_frame"]),
                 "occlusion_as_declared": by.loc["occlusion_control", "label"] == "damaged_occluded" and not bool(by.loc["occlusion_control", "detected"]),
                 "open_purposes_clear": all(by.loc[p, "ray_blocked_by"] is None for p in ("closeup", "reference", "below_resolution")),
                 "detected_purposes": sorted(by.index[by.detected.astype(bool)]), "observable_purposes": sorted(by.index[by.observable_positive.astype(bool)])})
acceptance = pd.DataFrame(rows)
acceptance["passed"] = acceptance.all_purposes & acceptance.closeup_located & acceptance.below_resolution_as_declared & acceptance.occlusion_as_declared & acceptance.open_purposes_clear
acceptance.to_csv(TABLES / "visibility_acceptance.csv", index=False)
(OUTPUT_ROOT / "visibility_acceptance.json").write_text(json.dumps({"variants": acceptance.to_dict(orient="records"), "all_passed": bool(acceptance.passed.all())}, indent=2, default=str))
for row in acceptance.itertuples():
    print(f"[core acceptance] {row.vid}: purposes={len(row.purposes)} closeup located={row.closeup_located} ({row.closeup_label}) below={row.below_resolution_as_declared} occluded={row.occlusion_as_declared} detected={row.detected_purposes} passed={row.passed}", flush=True)
display(acceptance[["family", "cell", "vid", "closeup_label", "below_resolution_as_declared", "occlusion_as_declared", "detected_purposes", "passed"]])
if not acceptance.passed.all():
    raise RuntimeError(f"visibility acceptance failed for {acceptance[~acceptance.passed].vid.tolist()}; inspect {TABLES / 'visibility_acceptance.csv'}")

# %% [markdown]
# ### 8.2 Truth Records & Handoff
# Each variant's release truth record travels with its cell, its matched views and the label of every capture; truth is supervision only.

# %%
# Write the truth records and the Group 2 handoff.
handoff = {"schema": "g1_24_core_visual_handoff_v3", "task_card": "G1-24", "target": registry["target"], "registry": str(REGISTRY_PATH.relative_to(PACKAGE)), "registry_sha256": scene_lib.sha256_file(REGISTRY_PATH),
           "release": {k: pins["release"][k] for k in ("deliverable", "version", "versions_path", "manifest_sha256")}, "truth_field": registry["truth_access"]["register_field"], "truth_is_supervision_only": True,
           "capture_reports": {name: f"renders/capture_report_{name}.json" for name in reports}, "gaps": gaps.to_dict(orient="records"), "samples": {}}
for row in tqdm(variants.itertuples(), total=len(variants), desc="truth records"):
    record = {**release_truth[(row.scene, row.anomaly_key)], "core_cell": {"family": row.family, "cell": row.cell, "band": row.band, "energy_j": None if row.energy_j != row.energy_j else row.energy_j, "basis": row.basis},
              "matched_views": views[row.vid], "occlusion_plan": occlusion[row.vid], "capture_preset": row.preset,
              "capture_observations": {m["purpose"]: {k: m[k] for k in ("label", "range_m", "footprint_px", "location_confirmed", "detected", "peak_z", "resolved", "observable_positive", "image_source")} for m in measures[measures.vid == row.vid].to_dict(orient="records")}}
    path = TRUTH / row.vid / "fault_truth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    for m in measures[measures.vid == row.vid].to_dict(orient="records"):
        handoff["samples"][f"{row.vid}__{m['purpose']}"] = {"family": row.family, "cell": row.cell, "purpose": m["purpose"], "healthy_view": f"healthy__{row.vid}__{m['purpose']}", "damaged_view": f"damaged__{row.vid}__{m['purpose']}",
                                                           "render_root": "renders", "sensor_root": str(SENSOR_ROOT.relative_to(OUTPUT_ROOT)), "truth_record": str(path.relative_to(OUTPUT_ROOT)), "label": m["label"], "observable_positive": bool(m["observable_positive"]),
                                                           "physical_damage_present": True}
    print(f"[core truth] {row.vid}: {path} with {len(views[row.vid])} purposes", flush=True)
(OUTPUT_ROOT / "group2_handoff.json").write_text(json.dumps(handoff, indent=2, default=str), encoding="utf-8")
print(f"[core handoff] {len(handoff['samples'])} samples, {len(handoff['gaps'])} gaps written to {OUTPUT_ROOT / 'group2_handoff.json'}", flush=True)

# %% [markdown]
# ### 8.3 Capture Sheet
# For every variant and purpose, crop the camera-model images around the projected centre: healthy, damaged and their difference, titled with the capture's label and numbers.

# %%
# Draw the capture sheet with its sidecar.
print(f"[core figure] capture sheet of {len(measures)} captures from the camera-model images in {SENSOR_ROOT}", flush=True)
HALF = int(os.environ.get("DT_CORE_SHEET_HALF_PX", "24"))
purposes = list(registry["sample_budget"]["visual"]["matched_pairs_per_variant"])
figure, axes = plt.subplots(len(variants) * len(purposes), 3, figsize=(10, 2.6 * len(variants) * len(purposes)), squeeze=False)
sheet = []
ordered = measures.assign(order=measures.purpose.map({p: j for j, p in enumerate(purposes)})).sort_values(["vid", "order"])
for i, m in enumerate(tqdm(ordered.to_dict(orient="records"), desc="sheet")):
    images = [np.load(SENSOR_ROOT / f"{state}__{m['vid']}__{m['purpose']}__rgb.npy")[..., :3].astype(np.float32) for state in ("healthy", "damaged")]
    u, v = (int(np.clip(m[c], HALF, (images[0].shape[1] if c == "u_px" else images[0].shape[0]) - HALF)) for c in ("u_px", "v_px"))
    crop = (slice(v - HALF, v + HALF), slice(u - HALF, u + HALF))
    lo, hi = np.percentile(images[0][crop], 1), max(np.percentile(images[0][crop], 99.5), 1.0)
    diff = (images[1] - images[0]).mean(axis=-1)[crop]
    lim = max(float(np.abs(diff).max()), 1.0)
    for j, (img, cmap, title) in enumerate(((np.clip((images[0][crop] - lo) / (hi - lo), 0, 1), None, "healthy"), (np.clip((images[1][crop] - lo) / (hi - lo), 0, 1), None, "damaged"), (diff, "RdBu", "difference"))):
        axes[i][j].imshow(img, cmap=cmap, vmin=-lim if cmap else None, vmax=lim if cmap else None, interpolation="nearest")
        axes[i][j].set_title(f"{m['vid']} {m['purpose']}: {m['label']}, {m['range_m']:.3g} m, {m['footprint_px']:.2g} px, z {m.get('peak_z', float('nan')):.1f}" if j == 0 else title, fontsize=6)
        axes[i][j].axis("off")
    sheet.append({k: m[k] for k in ("vid", "purpose", "label", "range_m", "footprint_px", "peak_z", "location_confirmed", "detected")} | {"crop_centre_px": [u, v], "half_px": HALF})
figure.tight_layout()
figure.savefig(FIGURES / "capture_sheet.png", dpi=90)
(FIGURES / "capture_sheet.sidecar.json").write_text(json.dumps(sheet, indent=2, default=str))
print(f"[core figure] wrote {FIGURES / 'capture_sheet.png'} with {len(sheet)} captures", flush=True)
plt.show()

# %% [markdown]
# ### 8.4 Detectability By Range
# Plot each variant's change over noise against the camera range, with its footprint on the second axis, so the ranges the inspector can and cannot detect it from are read at a glance.

# %%
# Draw detection against range with its sidecar.
print(f"[core figure] change over noise and footprint against range for {measures.vid.nunique()} variants", flush=True)
figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5))
for vid, group in tqdm(measures.groupby("vid", sort=False), desc="range figure"):
    group = group.sort_values("range_m")
    left.plot(group.range_m, group.peak_z, "o-", label=vid)
    right.plot(group.range_m, group.footprint_px, "o-", label=vid)
left.axhline(dc.DETECT_SIGMA, color="#3a3a3a", ls="--", label=f"detection {dc.DETECT_SIGMA:g} sigma")
right.axhline(RESOLVABLE_PX, color="#3a3a3a", ls="--", label=f"resolvable {RESOLVABLE_PX:g} px")
for axis, label in ((left, "change over noise (sigma)"), (right, "footprint (px)")):
    axis.set_xscale("log")
    axis.set_yscale("symlog" if axis is left else "log")
    axis.set_xlabel("camera range (m)")
    axis.set_ylabel(label)
left.legend(fontsize=6)
figure.tight_layout()
figure.savefig(FIGURES / "detection_by_range.png", dpi=100)
(FIGURES / "detection_by_range.sidecar.json").write_text(measures[["vid", "purpose", "range_m", "footprint_px", "peak_z", "detected", "label"]].to_json(orient="records", indent=2))
print(f"[core figure] wrote {FIGURES / 'detection_by_range.png'}", flush=True)
plt.show()

# %% [markdown]
# ### 8.5 Change From The Scene V2 Run
# Join every capture to the same variant and purpose in the sealed run of record on the release's own scene v2, so the label, detection and change over noise each capture gains or loses on the pinned scene are read directly; the cameras stand where the v2 run put them when the two scenes share their geometry.

# %%
# Compare each capture with the scene v2 run of record.
PREVIOUS = Path(os.environ["DT_CORE_PREVIOUS_VISUAL_ATTEMPT"])
previous = pd.read_csv(PREVIOUS / "outputs/tables/captures.csv")
previous_plans = pd.read_csv(PREVIOUS / "outputs/tables/occlusion_plans.csv").set_index("vid")
if RUN_MODE != "full":
    previous = previous[previous.vid.isin(measures.vid)]
    print(f"[core change] test mode compares only the {measures.vid.nunique()} variants it rendered", flush=True)
print(f"[core change] previous run {PREVIOUS.parent.name}: {len(previous)} captures, {previous.vid.nunique()} variants", flush=True)
keys = ["vid", "purpose"]
change = measures[keys + ["range_m", "footprint_px", "location_confirmed", "peak_z", "detected", "label"]].merge(
    previous[keys + ["range_m", "footprint_px", "location_confirmed", "peak_z", "detected", "label"]], on=keys, how="outer", suffixes=("", "_v2"), indicator=True)
if (change._merge != "both").any():
    raise RuntimeError(f"captures without a counterpart in the v2 run: {change[change._merge != 'both'][keys].to_dict(orient='records')}")
change["range_moved_m"] = (change.range_m - change.range_m_v2).abs()
change["label_changed"] = change.label != change.label_v2
change["detection_changed"] = change.detected.astype(bool) != change.detected_v2.astype(bool)
change["location_changed"] = change.location_confirmed.astype(bool) != change.location_confirmed_v2.astype(bool)
change["peak_z_delta"] = change.peak_z - change.peak_z_v2
change.drop(columns="_merge").to_csv(TABLES / "change_from_scene_v2.csv", index=False)
occlusion_moved = {vid: abs(float(plan["range_m"]) - float(previous_plans.loc[vid, "range_m"])) for vid, plan in occlusion.items() if vid in previous_plans.index}
for row in tqdm(change.itertuples(), total=len(change), desc="change rows"):
    print(f"[core change] {row.vid} {row.purpose}: {row.label_v2} -> {row.label}; z {row.peak_z_v2:.3g} -> {row.peak_z:.3g}; detected {row.detected_v2} -> {row.detected}; range moved {row.range_moved_m:.3g} m", flush=True)
print(f"[core change] captures={len(change)} labels changed={int(change.label_changed.sum())} detections changed={int(change.detection_changed.sum())} locations changed={int(change.location_changed.sum())} largest range move={change.range_moved_m.max():.3g} m largest occlusion camera move={max(occlusion_moved.values(), default=0.0):.3g} m table={TABLES / 'change_from_scene_v2.csv'}", flush=True)
figure, axis = plt.subplots(figsize=(6.5, 6))
for purpose, group in change.groupby("purpose"):
    axis.scatter(group.peak_z_v2, group.peak_z, label=purpose, s=28)
limit = max(float(change[["peak_z", "peak_z_v2"]].abs().max().max()), dc.DETECT_SIGMA) * 1.2
axis.plot([-limit, limit], [-limit, limit], color="#3a3a3a", lw=0.8)
axis.axhline(dc.DETECT_SIGMA, color="#76b900", ls="--", lw=0.8)
axis.axvline(dc.DETECT_SIGMA, color="#76b900", ls="--", lw=0.8)
axis.set_xscale("symlog")
axis.set_yscale("symlog")
axis.set_xlabel("change over noise on scene v2 (sigma)")
axis.set_ylabel("change over noise on the pinned scene (sigma)")
axis.legend(fontsize=7)
figure.tight_layout()
figure.savefig(FIGURES / "change_from_scene_v2.png", dpi=100)
(FIGURES / "change_from_scene_v2.sidecar.json").write_text(change.drop(columns="_merge").to_json(orient="records", indent=2, default_handler=str))
print(f"[core figure] wrote {FIGURES / 'change_from_scene_v2.png'}", flush=True)
display(change[keys + ["label_v2", "label", "peak_z_v2", "peak_z", "detected_v2", "detected", "range_moved_m"]])
plt.show()

# %% [markdown]
# ## 9. Summary
# Close the sampler, check the memory-integrity counters, draw the compute plot and write the run metadata the core pack reads.

# %%
# Summarise the run.
sampler.set_phase("summary")
ecc_end = ecc_snapshot()
clean = ecc_end["ecc.errors.uncorrected.volatile.total"] == ecc_start["ecc.errors.uncorrected.volatile.total"] and ecc_end["remapped_rows.pending"] == ecc_start["remapped_rows.pending"]
if not clean:
    raise RuntimeError(f"uncorrected memory errors or a pending remap rose during the run: start {ecc_start} end {ecc_end}")
compute = sampler.stop()
sampler.write(OUTPUT_ROOT / "compute.parquet")
compute["minutes"] = compute.elapsed_s / 60
figure, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
series = (("cpu_pct", "host CPU percent"), ("ram_used_gib", "host RAM GiB"), ("gpu_util_pct", "device util percent"), ("gpu_mem_mib", "device memory MiB"), ("disk_write_mib", "disk written MiB"), ("net_recv_mib", "network received MiB"))
for axis, (column, label) in zip(axes, series, strict=True):
    axis.plot(compute.minutes, compute[column], color="#76b900")
    axis.set_ylabel(label)
    for name, group in compute.groupby("phase", sort=False):
        axis.axvspan(group.minutes.min(), group.minutes.max(), alpha=0.08, color="#3a3a3a")
        if column == "cpu_pct":
            axis.text(group.minutes.min(), axis.get_ylim()[1] * 0.9, name, fontsize=7)
axes[-1].set_xlabel("minutes")
figure.tight_layout()
figure.savefig(FIGURES / "compute_usage.png", dpi=110)
phase_cost = compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), gpu_util_median=("gpu_util_pct", "median"), gpu_mem_peak_mib=("gpu_mem_mib", "max")).reset_index()
(FIGURES / "compute_usage.sidecar.json").write_text(phase_cost.to_json(orient="records", indent=2))
display(phase_cost)
plt.show()
commit = subprocess.run(["git", "-C", str(PACKAGE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
metadata = {"experiment": EXPERIMENT, "attempt_id": ATTEMPT_ROOT.name, "run_mode": RUN_MODE, "seed": SEED, "slurm_job_id": JOB_ID, "commit": commit, "target": registry["target"], "registry": str(REGISTRY_PATH.relative_to(PACKAGE)),
            "registry_sha256": scene_lib.sha256_file(REGISTRY_PATH), "pins": pins, "sources_attempt": str(SOURCES_ATTEMPT), "tear_energy_map_attempt": str(TEAR_MAP_ATTEMPT), "previous_visual_attempt": str(PREVIOUS), "rebased_stages": list(rebased.values()), "variants": len(variants),
            "cells": variants[["family", "cell", "vid"]].to_dict(orient="records"), "gaps": len(gaps), "capture_workers": CAPTURE_WORKERS, "launches": len(launches), "ecc_start": ecc_start, "ecc_end": ecc_end,
            "clean_memory": clean, "elapsed_s": round(time.perf_counter() - started, 1)}
(OUTPUT_ROOT / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
summary = {"run_mode": RUN_MODE, "variants": len(variants), "captures": len(measures), "labels": measures.label.value_counts().to_dict(), "acceptance_passed": int(acceptance.passed.sum()),
           "detected_closeups": sorted(measures[(measures.purpose == "closeup") & measures.detected.astype(bool)].vid), "gaps": len(gaps), "elapsed_s": metadata["elapsed_s"], "attempt": str(ATTEMPT_ROOT),
           "rebased_stages": len(rebased), "previous_run": str(PREVIOUS), "labels_changed_from_scene_v2": int(change.label_changed.sum()), "detections_changed_from_scene_v2": int(change.detection_changed.sum()),
           "locations_changed_from_scene_v2": int(change.location_changed.sum()), "largest_range_move_m": float(change.range_moved_m.max())}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print(f"[core ecc] start {ecc_start['ecc.errors.corrected.volatile.total']}/{ecc_start['ecc.errors.uncorrected.volatile.total']} end {ecc_end['ecc.errors.corrected.volatile.total']}/{ecc_end['ecc.errors.uncorrected.volatile.total']} clean={clean}", flush=True)
print(f"[g1_24_core_visual_v4 done] {summary}", flush=True)
