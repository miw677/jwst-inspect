# %% [markdown]
# # Appearance Audit V1
#
# Materials and radiometry study, stage `appearance_audit_v1`. A telescope rebuilt from an outreach model inherits the model's shortcuts, and an inspector trained on them learns those artifacts as the healthy appearance. This stage audits one composed release, prim by prim, against the target's appearance specification: which material every mesh renders with, whether that material has a physical basis, whether its textures are what the shader reads them as, whether two surfaces fight for the same pixels, and where each finding shows in the release's own validation renders.
#
# The release, its renders and the specification come from the target layer (`DT_TARGET`). Protocol `research/studies/materials_radiometry/protocols/appearance_audit_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inputs & Evidence](#3-inputs--evidence)
# - [4. Audit](#4-audit)
# - [5. Defects Shown](#5-defects-shown)
# - [6. Family Evidence](#6-family-evidence)
# - [7. Report & Close-Out](#7-report--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness every stage starts from.

# %%
# imports
import hashlib  # release and inventory digests
import json  # label files, summaries and sidecars
import os  # environment knobs and attempt binding
import platform  # runtime identity for the provenance row
import sys  # interpreter identity
import time  # wall-clock for the stage and each phase
from pathlib import Path  # every path in this stage

import matplotlib.pyplot as plt  # every figure
import numpy as np  # buffers, masks and curves
import pandas as pd  # evidence tables
import yaml  # the appearance specification file
from IPython.display import display  # dataframe display
from PIL import Image  # renders, photographs and texture maps
from pxr import Usd, UsdGeom  # mesh attributes for the texture-coordinate plot

import dtlib  # package root for the checkout location
from dtlib import allocation, appearance_audit, appearance_spec, component_register, config, figures, perf, report, run, spectral, telemetry, thinfilm  # harness

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "appearance_audit_v1"
STUDY = "materials_radiometry"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
TARGET = os.environ.get("DT_TARGET", "jwst")
Image.MAX_IMAGE_PIXELS = None

report.defined("ENV", experiment=EXPERIMENT, study=STUDY, target=TARGET, python=platform.python_version(), executable=sys.executable, platform=platform.platform(terse=True), numpy=np.__version__, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The stage runs inside a shard grant; normal-map decoding and pixel attribution use the granted device where one is visible.

# %%
# read the granted allocation and the live slice size from the site knobs
GRANTED = allocation.detect()
display(pd.DataFrame([{
    "job_id": GRANTED.job_id or "absent",
    "source": GRANTED.source,
    "shards_granted": GRANTED.shards,
    "slice_mib": GRANTED.slice_mib,
    "budget_mib": GRANTED.budget_mib,
    "cpus": GRANTED.cpus,
    "devices": len(GRANTED.device_uuids),
    "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"),
}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, devices=len(GRANTED.device_uuids))

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The stage binds to the attempt `tools/allocate_attempt.py` allocated for it and seeds every library that takes a seed.

# %%
# bind this run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol=ATTEMPT["protocol"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler for the whole stage
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common layer, the target layer and this experiment's layer, then frozen. The release under audit, its renders, the specification and the optical classes are target data; the rules and their limits are this experiment's.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / TARGET / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
PACKAGE_PATH = config.path_resolver(TEAM_ROOT)
AUDIT_STAGE = K("AUDIT_STAGE", "", config.as_path)
RENDER_DIR = K("AUDIT_RENDER_DIR", "", config.as_path)
LOOKDEV_EVIDENCE = K("AUDIT_LOOKDEV_EVIDENCE", "", note="a lookdev_review_v1 run's reports/colour_evidence.csv for the audited stage; empty leaves the register's photo verdicts unmeasured")
EXAMPLE_VIEWS = K("AUDIT_EXAMPLE_VIEWS", "", config.as_str_list)
SPEC_PATH = K("APPEARANCE_SPEC", f"config/targets/{TARGET}/appearance_spec.yaml", PACKAGE_PATH)
OPTICAL_CLASSES = set(K("APPEARANCE_OPTICAL_CLASSES", "", config.as_str_list))
FACETING_CLASSES = set(K("APPEARANCE_FACETING_CLASSES", "", config.as_str_list))
SHADING_NETWORK = K("SHADING_NETWORK_JSON", "", config.as_path)
OPTICAL_CONSTANTS_DIR = K("OPTICAL_CONSTANTS_DIR", "/data/shared/raw/env_lighting/optical_constants", config.as_path)
LABEL_ATTRIBUTE = K("CONTRACT_LABEL_ATTRIBUTE", "semantic:class")
LIBRARY_ROOT = K("LIBRARY_ROOT", "/World/Looks/MaterialLibrary")
MEASURED_ROOT = K("MEASURED_ROOT", "/World/Looks/MeasuredMaterials")
THRESHOLDS = appearance_audit.Thresholds(
    grayscale_spread_max=K("AUDIT_GRAYSCALE_SPREAD_MAX", 0.02, float, units="fraction"),
    below_surface_fraction_max=K("AUDIT_BELOW_SURFACE_MAX", 0.01, float, units="fraction"),
    uv_abs_max=K("AUDIT_UV_ABS_MAX", 100.0, float, units="texture units"),
    coincident_tolerance_m=K("AUDIT_COINCIDENT_TOLERANCE_M", 0.001, float, units="m"),
    footprint_iou_min=K("AUDIT_FOOTPRINT_IOU_MIN", 0.8, float, units="fraction"),
    tint_hue_low_deg=K("AUDIT_TINT_HUE_LOW_DEG", 250.0, float, units="deg"),
    tint_hue_high_deg=K("AUDIT_TINT_HUE_HIGH_DEG", 355.0, float, units="deg"),
    tint_saturation_min=K("AUDIT_TINT_SATURATION_MIN", 0.05, float, units="fraction"),
    faceted_fraction_max=K("AUDIT_FACETED_FRACTION_MAX", 0.1, float, units="fraction"),
    faceted_angle_deg=K("AUDIT_FACETED_ANGLE_DEG", 1.0, float, units="deg"),
    faceted_crease_deg=K("AUDIT_FACETED_CREASE_DEG", 30.0, float, units="deg"),
)
COATED_FAMILIES = set(K("AUDIT_COATED_FAMILIES", "", config.as_str_list))
OVERLAY_ALPHA = K("AUDIT_OVERLAY_ALPHA", 0.55, float, units="fraction")
FIGURE_DPI = K("AUDIT_FIGURE_DPI", 140, int, units="dpi")
FIXTURE_RECESS_M = K("AUDIT_FIXTURE_RECESS_M", 0.006, float, units="m")
DEVICE_CHECKS = K("AUDIT_DEVICE_CHECKS", True, config.as_bool) and bool(GRANTED.device_uuids)
SPEC_RAW = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
# every family parameter resolves through its knob here, so an override moves the colours shown in section 6
RESOLVED = appearance_spec.resolve(SPEC_RAW, K)
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} target={TARGET} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} stage={AUDIT_STAGE} renders={RENDER_DIR} spec={SPEC_PATH} device_checks={DEVICE_CHECKS}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory tree under the attempt; every table and figure below lands in it.

# %%
# open the run
RUNS_ROOT = Path(os.environ.get("DT_RUNS_ROOT", WORKSPACE / "runs"))
RUN = run.Run.open(EXPERIMENT, RUNS_ROOT, CONFIG_HASH, run_mode=RUN_MODE, resolved_config_yaml=K.to_yaml())
SHOWN: dict[str, str] = {}
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Inputs & Evidence
#
# ### 3.1 The Release Under Audit
#
# The composed release root and its manifest, identified by digest so the findings below name exactly what was audited.

# %%
# identify the release under audit by its root, manifest and publication record
SAMPLER.set_phase("inputs")


def sha256_of(path: Path) -> str:
    """sha256 of one file, streamed."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


if not AUDIT_STAGE.is_file():
    raise FileNotFoundError(f"release under audit is absent: {AUDIT_STAGE}")
RELEASE_ROOT = AUDIT_STAGE.parent
MANIFEST_PATH = RELEASE_ROOT / "PUBLICATION_MANIFEST.csv" if (RELEASE_ROOT / "PUBLICATION_MANIFEST.csv").is_file() else RELEASE_ROOT / "asset_manifest.csv"
PUBLICATION = json.loads((RELEASE_ROOT / "PUBLICATION.json").read_text(encoding="utf-8")) if (RELEASE_ROOT / "PUBLICATION.json").is_file() else {}
RELEASE = {
    "stage": str(AUDIT_STAGE),
    "stage_sha256": sha256_of(AUDIT_STAGE),
    "manifest": str(MANIFEST_PATH),
    "manifest_sha256": sha256_of(MANIFEST_PATH) if MANIFEST_PATH.is_file() else "absent",
    "publication_request": PUBLICATION.get("request_id", PUBLICATION.get("request", "none")),
    "render_dir": str(RENDER_DIR),
    "render_views": len(list(RENDER_DIR.glob("*.labels.json"))),
}
display(pd.DataFrame([RELEASE]).T.rename(columns={0: "value"}))
print(f"[RELEASE] stage_sha256={RELEASE['stage_sha256'][:16]} manifest_sha256={RELEASE['manifest_sha256'][:16]} views={RELEASE['render_views']} request={RELEASE['publication_request']}")

# %% [markdown]
# ### 3.2 The Appearance Specification
#
# The target's specification is validated against its declared sources before its bindings are read. Every family states how its colour is derived and on what basis; the verdicts record why a family was chosen where the delivered colour misleads.

# %%
# validate the specification and show its families, sources and verdicts
stage = report.start("SPEC", path=SPEC_PATH, families=len(SPEC_RAW.get("families", {})), bindings=len(SPEC_RAW.get("bindings", [])))
SPEC_PROBLEMS = appearance_spec.validate(SPEC_RAW, SPEC_PATH)
SPEC = SPEC_RAW if not SPEC_PROBLEMS else None
if SPEC is None:
    raise ValueError(f"{SPEC_PATH} fails validation: {SPEC_PROBLEMS}")
SPEC_BINDINGS = appearance_spec.bindings(SPEC)
FAMILY_ROWS = []
for name, body in SPEC["families"].items():
    bases = [entry["basis"] for entry in body.values() if isinstance(entry, dict) and "basis" in entry]
    stage.step(family=name, optics=body["optics"], parameters=len(bases))
    FAMILY_ROWS.append({"family": name, "optics": body["optics"], "layer": body["layer"], "measured": bases.count("measured"), "public_source": bases.count("public_source"), "design_assumption": bases.count("design_assumption"), "derived": bases.count("derived"), "evidence": ",".join(body["evidence"])})
FAMILIES_TABLE = pd.DataFrame(FAMILY_ROWS)
SOURCES_TABLE = pd.DataFrame([{"source": key, "kind": value["kind"], "where": value.get("path") or value.get("url"), "shows_or_states": value.get("shows") or "; ".join(value.get("statements", [])) or value.get("note", "")} for key, value in SPEC["sources"].items()])
VERDICTS = pd.DataFrame(appearance_spec.verdicts(SPEC))
display(FAMILIES_TABLE)
display(SOURCES_TABLE)
display(VERDICTS)
stage.done("VALIDATED", problems=len(SPEC_PROBLEMS), families=len(FAMILIES_TABLE), bindings=len(SPEC_BINDINGS), sources=len(SOURCES_TABLE), verdicts=len(VERDICTS))

# %% [markdown]
# ### 3.3 Reference Photographs
#
# The flight-hardware photographs the specification cites, with the components each one shows. They are appearance evidence for the verdicts; no number in the scene is read from a photograph.

# %%
# show the cited reference photographs as one sheet
PHOTOS = SOURCES_TABLE[SOURCES_TABLE["kind"] == "photo"].reset_index(drop=True)
print(f"[PHOTOS start] count={len(PHOTOS)} root=/data/shared/raw/telescope_photos")
columns = 3
rows = int(np.ceil(len(PHOTOS) / columns)) if len(PHOTOS) else 1
fig, axes = plt.subplots(rows, columns, figsize=(15, 4.2 * rows))
for axis in np.atleast_1d(axes).ravel():
    axis.axis("off")
for index, photo in PHOTOS.iterrows():
    with Image.open(photo["where"]) as image:
        image.draft("RGB", (900, 900))
        thumb = image.convert("RGB")
        thumb.thumbnail((900, 900))
    axis = np.atleast_1d(axes).ravel()[index]
    axis.imshow(thumb)
    axis.set_title(f"{photo['source']}\n{Path(photo['where']).name}", fontsize=8)
    axis.text(0.01, -0.06, str(photo["shows_or_states"])[:110], transform=axis.transAxes, fontsize=7, va="top", wrap=True)
    print(f"[PHOTOS step] {index + 1}/{len(PHOTOS)} {Path(photo['where']).name} {thumb.size[0]}x{thumb.size[1]}")
fig.suptitle(f"Reference photographs cited by the {TARGET} appearance specification")
fig.tight_layout()
FIGURE_PHOTOS = figures.publish(fig, RUN.dir("figures") / "reference_photographs.png", subject=f"the flight-hardware photographs the {TARGET} appearance specification cites as evidence", sidecar={"photos": PHOTOS.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[PHOTOS done] figure={FIGURE_PHOTOS}")

# %% [markdown]
# ## 4. Audit
#
# ### 4.1 Rule Fixtures
#
# Before the release is read, each rule is exercised on fixtures written into the run: a grayscale height map must be refused and a flat tangent-space normal map accepted, and two faces sharing a plane must be flagged while the same pair with the recess the corrected release applies must not.

# %%
# exercise the normal-map and coincidence rules on in-run fixtures
SAMPLER.set_phase("audit")
FIXTURE_DIR = RUN.dir("tables") / "fixtures"
FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
height = (np.random.default_rng(run.PROJECT_SEED).random((256, 256)) * 255).astype(np.uint8)
Image.fromarray(np.stack([height] * 3, axis=2)).save(FIXTURE_DIR / "height_map.png")
flat = np.zeros((256, 256, 3), dtype=np.uint8)
flat[..., 0], flat[..., 1], flat[..., 2] = 128, 128, 255
Image.fromarray(flat).save(FIXTURE_DIR / "flat_normal_map.png")
height_check = appearance_audit.normal_map_check(str(FIXTURE_DIR / "height_map.png"), thresholds=THRESHOLDS, device=DEVICE_CHECKS)
flat_check = appearance_audit.normal_map_check(str(FIXTURE_DIR / "flat_normal_map.png"), thresholds=THRESHOLDS, device=DEVICE_CHECKS)
face = {"prim": "/fixture/face", "class": sorted(OPTICAL_CLASSES)[0], "x0": 0.0, "y0": 0.0, "z0": 0.0, "x1": 0.18, "y1": 1.5, "z1": 1.3}
shared = dict(face, prim="/fixture/body_shared", **{"class": "fixture_body"}, x0=0.07)
recessed = dict(shared, prim="/fixture/body_recessed", x0=0.07 - FIXTURE_RECESS_M, x1=0.18 - FIXTURE_RECESS_M)
shared_pairs = appearance_audit.coincident_pairs(pd.DataFrame([face, shared]), optical_classes=OPTICAL_CLASSES, thresholds=THRESHOLDS)
recessed_pairs = appearance_audit.coincident_pairs(pd.DataFrame([face, recessed]), optical_classes=OPTICAL_CLASSES, thresholds=THRESHOLDS)
FIXTURES = pd.DataFrame([
    {"fixture": "grayscale height map", "expected": "refused", "observed": "refused" if not height_check["valid"] else "accepted", "detail": f"spread={height_check['median_channel_spread']} below={height_check['below_surface_fraction']}"},
    {"fixture": "flat tangent-space normal map", "expected": "accepted", "observed": "accepted" if flat_check["valid"] else "refused", "detail": f"spread={flat_check['median_channel_spread']} below={flat_check['below_surface_fraction']}"},
    {"fixture": "faces sharing a plane", "expected": "flagged", "observed": "flagged" if len(shared_pairs) else "clear", "detail": f"pairs={len(shared_pairs)}"},
    {"fixture": f"face with a {FIXTURE_RECESS_M * 1000:.0f} mm recessed body", "expected": "clear", "observed": "flagged" if len(recessed_pairs) else "clear", "detail": f"pairs={len(recessed_pairs)}"},
])
FIXTURES["passed"] = FIXTURES["expected"] == FIXTURES["observed"]
display(FIXTURES)
print(f"[FIXTURES] passed={int(FIXTURES['passed'].sum())}/{len(FIXTURES)} device={DEVICE_CHECKS}")

# %% [markdown]
# ### 4.2 Audit The Release
#
# Every renderable mesh and material subset of the composed release, with the source shading group its own reference arc resolves to and the family the specification requires for it.

# %%
# run the audit over the composed release
stage = report.start("AUDIT", release=AUDIT_STAGE, classes=len({row["class"] for row in SPEC["bindings"]}), optical=",".join(sorted(OPTICAL_CLASSES)), faceting=",".join(sorted(FACETING_CLASSES)), device=DEVICE_CHECKS)
audit_started = time.perf_counter()
RESULT = appearance_audit.audit(
    AUDIT_STAGE,
    evaluable_classes={row["class"] for row in SPEC["bindings"]},
    optical_classes=OPTICAL_CLASSES,
    label_attribute=LABEL_ATTRIBUTE,
    measured_root=MEASURED_ROOT,
    library_root=LIBRARY_ROOT,
    thresholds=THRESHOLDS,
    shading_network=SHADING_NETWORK if SHADING_NETWORK and Path(SHADING_NETWORK).is_file() else None,
    spec_bindings=SPEC_BINDINGS,
    coated_families=COATED_FAMILIES,
    faceting_classes=FACETING_CLASSES,
    device=DEVICE_CHECKS,
)
AUDIT_S = time.perf_counter() - audit_started
SUMMARY_ROW = {key: value for key, value in RESULT.summary.items() if key not in ("normal_map_checks", "findings_by_kind")}
display(pd.DataFrame([SUMMARY_ROW]).T.rename(columns={0: "value"}))
display(pd.DataFrame([RESULT.summary["findings_by_kind"]]).T.rename(columns={0: "findings"}))
UNAUDITED = int((RESULT.prims["semantic_class"] == "").sum()) if not RESULT.prims.empty else 0
stage.done("MEASURED", meshes=RESULT.summary["meshes"], bindings=RESULT.summary["bindings_checked"], findings=RESULT.summary["findings_total"], coincident_pairs=RESULT.summary["coincident_pairs"], unlabelled=UNAUDITED, elapsed_s=round(AUDIT_S, 1))

# %% [markdown]
# ### 4.3 Findings By Kind & Class
#
# Where the findings sit. A clean release shows an empty chart and a zero count of every kind.

# %%
# chart the findings by kind and class
print(f"[KINDS start] findings={RESULT.summary['findings_total']} kinds={sum(1 for v in RESULT.summary['findings_by_kind'].values() if v)}")
fig, axis = plt.subplots(figsize=(13, 5))
if RESULT.findings.empty:
    axis.text(0.5, 0.5, "no findings: the release is clean under every rule", ha="center", va="center", fontsize=13)
    axis.axis("off")
else:
    table = RESULT.findings.groupby(["kind", "class"]).size().unstack(fill_value=0)
    table.plot(kind="barh", stacked=True, ax=axis, colormap="tab20")
    axis.set_xlabel("findings (bindings or pairs)")
    axis.legend(fontsize=7, ncol=2, loc="lower right")
axis.set_title(f"{TARGET} appearance findings by kind and class, {RESULT.summary['findings_total']} in total")
fig.tight_layout()
FIGURE_KINDS = figures.publish(fig, RUN.dir("figures") / "findings_by_kind.png", subject="appearance findings per kind and semantic class", sidecar={"findings_by_kind": RESULT.summary["findings_by_kind"], "stage": str(AUDIT_STAGE)}, dpi=FIGURE_DPI)
print(f"[FIGURE] {FIGURE_KINDS}")

# %% [markdown]
# ### 4.4 Inventory
#
# The findings, the per-prim rows, the materials, the pairs and the pixel attribution, written and registered with their digests.

# %%
# write and register the inventory tables
stage = report.start("INVENTORY", root=RUN.dir("reports"), tables=5)
ATTRIBUTION = appearance_audit.render_attribution(RENDER_DIR, RESULT.findings) if RENDER_DIR.is_dir() else pd.DataFrame(columns=["view", "prim", "instance_id", "pixels", "fraction"])
INVENTORY = {}
for name, frame in (("findings", RESULT.findings), ("prims", RESULT.prims), ("materials", RESULT.materials), ("pairs", RESULT.pairs), ("attribution", ATTRIBUTION)):
    path = RUN.dir("reports") / f"{name}.csv"
    frame.to_csv(path, index=False)
    RUN.register(path, role="report")
    INVENTORY[name] = {"path": str(path), "rows": int(len(frame)), "sha256": sha256_of(path)}
    stage.step(table=name, rows=len(frame), path=path, sha256=INVENTORY[name]["sha256"][:16])
SUMMARY_JSON = RUN.write_json(RUN.dir("reports") / "audit_summary.json", {"release": RELEASE, "spec": str(SPEC_PATH), "summary": RESULT.summary, "fixtures": FIXTURES.to_dict(orient="records"), "inventory": INVENTORY, "audit_s": round(AUDIT_S, 2)}, role="report")
display(pd.DataFrame(INVENTORY).T)
stage.done("AUTHORED", tables=len(INVENTORY), summary=SUMMARY_JSON)

# %% [markdown]
# ### 4.5 Component Register
#
# One row per component and source shading group: the family bound and the family specified, the optics model and the basis of every parameter that sets the colour, the detail texture and whether the mesh carries texture coordinates for it, roughness and metallic response, the photographs cited and what look-dev measured against them, the joints the component moves through, how it collides and what it weighs, every finding against it, and a status. A defect row names what is wrong; an unevidenced row rests on design assumptions no photograph has checked.

# %%
# build and write the component register
stage = report.start("REGISTER", stage=AUDIT_STAGE.name, evidence=LOOKDEV_EVIDENCE or "none")
PHYSICS = component_register.physics_rows(AUDIT_STAGE)
JOINTS = component_register.joint_rows(AUDIT_STAGE)
EVIDENCE = pd.read_csv(LOOKDEV_EVIDENCE) if LOOKDEV_EVIDENCE else None
REGISTER = component_register.build(RESULT, SPEC, physics=PHYSICS, joints=JOINTS, evidence=EVIDENCE)
REGISTER_PATH = RUN.dir("reports") / "component_register.csv"
REGISTER.to_csv(REGISTER_PATH, index=False)
RUN.register(REGISTER_PATH, role="report")
INVENTORY["component_register"] = {"path": str(REGISTER_PATH), "rows": int(len(REGISTER)), "sha256": sha256_of(REGISTER_PATH)}
for status, count in REGISTER["status"].value_counts().items():
    stage.step(status=status, rows=int(count))
display(REGISTER)
stage.done("AUTHORED", rows=len(REGISTER), defects=int((REGISTER["status"] == "defect").sum()), unevidenced=int((REGISTER["status"] == "unevidenced").sum()), joints=len(JOINTS), meshes_with_colliders=int((PHYSICS["collider"] != "none").sum()), path=REGISTER_PATH)

# %% [markdown]
# ## 5. Defects Shown
#
# Each finding kind the audit reports, shown where it lands: on the release's own validation renders, on the texture a shader decodes, or on the mesh attribute at fault.
#
# ### 5.1 Coincident Optical Surfaces
#
# Two surfaces drawn on one plane fight for every pixel of it. The chart pairs each optical face with the mesh sharing its plane; the render shows which class actually wins the pixels in the retained view.

# %%
# show coincident pairs, their plane gaps and the pixels each side wins
SAMPLER.set_phase("defects")


def view_arrays(view: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """RGB, instance buffer and label payload of one retained view."""
    rgb = np.asarray(Image.open(RENDER_DIR / f"{view}__rgb.png").convert("RGB"))
    instance = np.load(RENDER_DIR / f"{view}__instance_segmentation.npy")
    labels = json.loads((RENDER_DIR / f"{view}.labels.json").read_text(encoding="utf-8"))
    return rgb, instance, labels


def overlay(rgb: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """The render with the masked pixels tinted."""
    out = rgb.astype(np.float32).copy()
    out[mask] = (1.0 - OVERLAY_ALPHA) * out[mask] + OVERLAY_ALPHA * np.asarray(colour, dtype=np.float32)
    return out.astype(np.uint8)


if not RESULT.pairs.empty:
    display(RESULT.pairs)
    view = next((v for v in EXAMPLE_VIEWS if (RENDER_DIR / f"{v}.labels.json").is_file()), None)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    if view:
        rgb, instance, labels = view_arrays(view)
        a_mask = appearance_audit.finding_mask(RENDER_DIR, view, set(RESULT.pairs["a"]))
        b_mask = appearance_audit.finding_mask(RENDER_DIR, view, set(RESULT.pairs["b"]))
        axes[0].imshow(rgb)
        axes[0].set_title(f"{view}: the release as rendered")
        axes[1].imshow(overlay(overlay(rgb, a_mask, (40, 220, 90)), b_mask, (230, 50, 50)))
        axes[1].set_title("green: optical face wins; red: the coincident mesh wins")
        axes[2].bar(["optical face", "coincident mesh"], [int(a_mask.sum()), int(b_mask.sum())], color=["#28dc5a", "#e63232"])
        axes[2].set_ylabel("pixels in the view")
        axes[2].set_title("who owns the shared plane")
        print(f"[COINCIDENT view] {view} face_px={int(a_mask.sum())} coincident_px={int(b_mask.sum())}")
    for axis in axes[:2]:
        axis.axis("off")
    fig.suptitle(f"{len(RESULT.pairs)} coincident optical pairs; largest plane gap {RESULT.pairs['plane_gap_m'].max() * 1000:.3f} mm")
    fig.tight_layout()
    FIGURE_COINCIDENT = figures.publish(fig, RUN.dir("figures") / "coincident_surfaces.png", subject="coincident optical surfaces and the pixels each side of the shared plane wins in a retained view", sidecar={"pairs": RESULT.pairs.to_dict(orient="records"), "view": view}, dpi=FIGURE_DPI)
    SHOWN["coincident_optical_surface"] = str(FIGURE_COINCIDENT)
    print(f"[COINCIDENT] pairs={len(RESULT.pairs)} figure={FIGURE_COINCIDENT}")
else:
    print("[COINCIDENT] no coincident optical pair in this release")

# %% [markdown]
# ### 5.2 Maps Decoded As Normals
#
# A tangent-space normal map is blue-dominant with its decoded z pointing out of the surface. A grayscale height map or a colour reflection map fed into a normal input decodes to normals tilted far off the surface, many of them below it, and the surface shades as smudges.

# %%
# show every checked normal map with its decoded z field and the share below the surface
checks = [c for c in RESULT.summary["normal_map_checks"] if c.get("exists")]
if checks:
    display(pd.DataFrame(checks))
    fig, axes = plt.subplots(2, len(checks), figsize=(3.2 * len(checks), 6.4), squeeze=False)
    for index, check in enumerate(checks):
        with Image.open(check["map"]) as image:
            rgb = np.asarray(image.convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0
        z = 2.0 * rgb[..., 2] - 1.0
        axes[0, index].imshow(rgb)
        axes[0, index].set_title(Path(check["map"]).name[:28], fontsize=7)
        shown = axes[1, index].imshow(z, cmap="coolwarm_r", vmin=-1, vmax=1)
        axes[1, index].set_title(f"decoded z; {check['below_surface_fraction']:.0%} below; {'valid' if check['valid'] else 'INVALID'}", fontsize=7)
        for axis in axes[:, index]:
            axis.axis("off")
    fig.colorbar(shown, ax=axes[1, :].tolist(), shrink=0.7, label="decoded normal z")
    fig.suptitle("Normal inputs as the shader decodes them: top the map, bottom its decoded z")
    FIGURE_NORMALS = figures.publish(fig, RUN.dir("figures") / "normal_map_checks.png", subject="every normal-input texture of the release decoded as a tangent-space normal map", sidecar={"checks": checks}, dpi=FIGURE_DPI)
    SHOWN["invalid_normal_map"] = str(FIGURE_NORMALS)
    print(f"[NORMALS] maps={len(checks)} invalid={sum(1 for c in checks if not c['valid'])} figure={FIGURE_NORMALS}")
else:
    print("[NORMALS] the release binds no normal-input texture")

# %% [markdown]
# ### 5.3 Placeholder Bindings & Specification Mismatches
#
# Which (class, source group) pairs render with a family other than the one the specification requires, how many bindings each covers, and where the mismatched prims sit in the retained views.

# %%
# tabulate the mismatches and overlay the mismatched prims on the example views
mismatch = RESULT.prims[(RESULT.prims["expected_family"] != "") & (RESULT.prims["family"] != RESULT.prims["expected_family"])]
placeholders = RESULT.findings[RESULT.findings["kind"] == "placeholder_material"]
if not mismatch.empty or not placeholders.empty:
    table = mismatch.groupby(["semantic_class", "shading_group", "family", "expected_family"]).size().rename("bindings").reset_index().sort_values("bindings", ascending=False)
    display(table)
    views = [v for v in EXAMPLE_VIEWS if (RENDER_DIR / f"{v}.labels.json").is_file()]
    fig, axes = plt.subplots(1, max(len(views), 1), figsize=(6 * max(len(views), 1), 4.2), squeeze=False)
    flagged = set(mismatch["prim"]) | set(placeholders["prim"])
    for index, view in enumerate(views):
        rgb, _, _ = view_arrays(view)
        mask = appearance_audit.finding_mask(RENDER_DIR, view, flagged)
        axes[0, index].imshow(overlay(rgb, mask, (255, 170, 0)))
        axes[0, index].set_title(f"{view}: {mask.mean():.1%} of the frame on a wrong or placeholder family", fontsize=9)
        axes[0, index].axis("off")
        print(f"[MISMATCH view] {view} flagged_fraction={mask.mean():.4f}")
    fig.suptitle(f"{len(mismatch)} bindings off specification, {len(placeholders)} on placeholder materials (orange)")
    fig.tight_layout()
    FIGURE_MISMATCH = figures.publish(fig, RUN.dir("figures") / "spec_mismatch.png", subject="prims whose bound family differs from the appearance specification, overlaid on retained views", sidecar={"table": table.to_dict(orient="records"), "views": views}, dpi=FIGURE_DPI)
    SHOWN["spec_mismatch"] = str(FIGURE_MISMATCH)
    SHOWN["placeholder_material"] = str(FIGURE_MISMATCH)
    print(f"[MISMATCH] bindings={len(mismatch)} placeholders={len(placeholders)} pairs={len(table)} figure={FIGURE_MISMATCH}")
else:
    print("[MISMATCH] every binding renders with the family the specification requires")

# %% [markdown]
# ### 5.4 Texture Coordinates
#
# A textured mesh whose coordinates run into the thousands samples a repeat-wrapped map as noise, and one with none samples a single texel. The table lists each such mesh; the plot shows the worst one against the unit square.

# %%
# list meshes with missing or blown-up texture coordinates and plot the worst
uv_rows = RESULT.findings[RESULT.findings["kind"].isin(["uv_missing", "uv_blowup"])]
if not uv_rows.empty:
    display(uv_rows.groupby(["kind", "class"]).size().rename("bindings").reset_index())
    worst = RESULT.prims[RESULT.prims["has_textures"]].sort_values("st_abs_max", ascending=False).iloc[0]
    stage = Usd.Stage.Open(str(AUDIT_STAGE))
    st = np.asarray(UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(worst["mesh"])).GetPrimvar("st").Get() or [], dtype=np.float64)
    fig, axis = plt.subplots(figsize=(6.5, 5.5))
    if st.size:
        axis.scatter(st[:, 0], st[:, 1], s=2, color="#e5c07b")
    axis.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="#76b900", linewidth=2, label="unit square"))
    axis.set_title(f"{worst['mesh'].rsplit('/', 2)[-2]}: st reaches {worst['st_abs_max']:.3g}", fontsize=9)
    axis.legend()
    FIGURE_UV = figures.publish(fig, RUN.dir("figures") / "uv_defects.png", subject="texture coordinates of the worst textured mesh against the unit square", sidecar={"mesh": worst["mesh"], "st_abs_max": float(worst["st_abs_max"]), "findings": int(len(uv_rows))}, dpi=FIGURE_DPI)
    SHOWN["uv_blowup"] = SHOWN["uv_missing"] = str(FIGURE_UV)
    print(f"[UV] findings={len(uv_rows)} worst={worst['mesh']} st_abs_max={worst['st_abs_max']:.3g} figure={FIGURE_UV}")
else:
    print("[UV] every textured mesh carries texture coordinates inside the limit")

# %% [markdown]
# ### 5.5 Faceted Mirror Faces & Tints
#
# Faceted normals on a curved mirror face break its reflection into flat tiles. A violet-to-pink colour on a family without a declared coating is a tint with no physical basis.

# %%
# chart faceting on the mirror classes and list undeclared tints
faceted = RESULT.prims[RESULT.prims["semantic_class"].isin(FACETING_CLASSES)][["mesh", "semantic_class", "faceted_fraction"]].drop_duplicates()
tints = RESULT.findings[RESULT.findings["kind"] == "unsupported_tint"]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
if not faceted.empty:
    axes[0].bar(range(len(faceted)), faceted["faceted_fraction"], color="#61afef")
    axes[0].axhline(THRESHOLDS.faceted_fraction_max, color="#e06c75", linestyle="--", label="limit")
    axes[0].set_xticks(range(len(faceted)))
    axes[0].set_xticklabels([m.rsplit("/", 2)[-2] for m in faceted["mesh"]], rotation=90, fontsize=6)
    axes[0].set_ylabel("faceted share of smooth-region corners")
    axes[0].legend()
axes[0].set_title("faceting on the mirror classes")
materials = RESULT.materials.dropna(subset=["hue_deg"]) if not RESULT.materials.empty else RESULT.materials
if not materials.empty:
    axes[1].scatter(materials["hue_deg"], materials["saturation"], c=[np.clip(np.asarray(c if c is not None else (0.5, 0.5, 0.5)), 0, 1) ** (1 / 2.2) for c in materials["colour"]], s=60, edgecolors="white")
    axes[1].axvspan(THRESHOLDS.tint_hue_low_deg, THRESHOLDS.tint_hue_high_deg, alpha=0.12, color="#c678dd", label="violet-to-pink band")
    axes[1].axhline(THRESHOLDS.tint_saturation_min, color="#e06c75", linestyle="--", label="tint floor")
    axes[1].set_xlabel("hue (deg)")
    axes[1].set_ylabel("display saturation")
    axes[1].legend(fontsize=8)
axes[1].set_title(f"bound material colours; {tints['material'].nunique() if not tints.empty else 0} undeclared tints")
fig.tight_layout()
FIGURE_FACETS = figures.publish(fig, RUN.dir("figures") / "facets_and_tints.png", subject="faceted normals on mirror faces and bound material colours against the undeclared-tint band", sidecar={"faceted": faceted.to_dict(orient="records"), "tints": tints.to_dict(orient="records")}, dpi=FIGURE_DPI)
if not faceted.empty:
    SHOWN["faceted_optical_face"] = str(FIGURE_FACETS)
if not tints.empty:
    SHOWN["unsupported_tint"] = str(FIGURE_FACETS)
    display(tints.groupby(["class", "material"]).size().rename("bindings").reset_index())
print(f"[FACETS] mirror_meshes={len(faceted)} over_limit={int((faceted['faceted_fraction'] > THRESHOLDS.faceted_fraction_max).sum()) if not faceted.empty else 0} tints={len(tints)} figure={FIGURE_FACETS}")

# %% [markdown]
# ### 5.6 Remaining Kinds
#
# Unbound and unlabelled meshes, listed when present.

# %%
# list unbound and unlabelled meshes
rest = RESULT.findings[RESULT.findings["kind"].isin(["unbound", "unlabelled"])]
if not rest.empty:
    display(rest)
    for kind in rest["kind"].unique():
        SHOWN[kind] = "table: remaining kinds"
print(f"[REMAINING] unbound={int((rest['kind'] == 'unbound').sum())} unlabelled={int((rest['kind'] == 'unlabelled').sum())}")

# %% [markdown]
# ## 6. Family Evidence
#
# ### 6.1 Colours From The Measured Tables
#
# The colour every family renders with, integrated from its reflectance curve under the CIE D65 illuminant; for a coated family the curve is the thin-film reflectance of the coating on its substrate.

# %%
# integrate every family's reflectance to its colour and plot the curves and swatches
SAMPLER.set_phase("families")
CMF = spectral.load_cmf(TEAM_ROOT / "data/cie/CIE_xyz_1931_2deg.csv")
ILLUMINANT = spectral.load_illuminant(TEAM_ROOT / "data/cie/CIE_std_illum_D65.csv")
GRID = thinfilm.integration_grid(CMF, ILLUMINANT)
stage = report.start("FAMILIES", families=len(RESOLVED), grid_nm=f"{GRID[0]:.0f}-{GRID[-1]:.0f}", tables=OPTICAL_CONSTANTS_DIR)
colour_rows, fig = [], plt.figure(figsize=(15, 5))
curve_axis, swatch_axis = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
for family in RESOLVED:
    colour = appearance_spec.family_colour(family, GRID, OPTICAL_CONSTANTS_DIR, CMF, ILLUMINANT, device=DEVICE_CHECKS)
    if colour["curve"] is not None:
        curve_axis.plot(GRID, colour["curve"], label=family.name)
    colour_rows.append({"family": family.name, "optics": family.optics, "rgb_linear": colour["rgb_linear"], "luminous_reflectance": colour["luminous_reflectance"], "outside_fraction": colour["outside_fraction"], "metallic": family.metallic, "roughness": family.roughness})
    stage.step(family=family.name, optics=family.optics, rgb=colour["rgb_linear"], luminous=colour["luminous_reflectance"])
COLOURS = pd.DataFrame(colour_rows)
curve_axis.set_xlabel("wavelength (nm)")
curve_axis.set_ylabel("normal-incidence reflectance")
curve_axis.legend(fontsize=6, ncol=2)
swatches = [np.clip(np.asarray(c), 0, 1) ** (1 / 2.2) if c is not None else np.array([0.5, 0.5, 0.5]) for c in COLOURS["rgb_linear"]]
swatch_axis.imshow(np.asarray(swatches)[np.newaxis, :, :], aspect="auto")
swatch_axis.set_xticks(range(len(COLOURS)))
swatch_axis.set_xticklabels(COLOURS["family"], rotation=45, ha="right", fontsize=7)
swatch_axis.set_yticks([])
swatch_axis.set_title("display colour of each family (colour-map families shown grey)")
fig.tight_layout()
FIGURE_FAMILIES = figures.publish(fig, RUN.dir("figures") / "family_evidence.png", subject="reflectance curves and integrated colours of every appearance family", sidecar={"families": COLOURS.to_dict(orient="records"), "spec": str(SPEC_PATH)}, dpi=FIGURE_DPI)
display(COLOURS)
stage.done("MEASURED", families=len(COLOURS), figure=FIGURE_FAMILIES)

# %% [markdown]
# ### 6.2 Coating Thickness Sensitivity
#
# For every thin-film family, the colour across the film thickness range the specification states, with the chosen value marked, so the effect of each thickness assumption is visible rather than hidden in one number.

# %%
# sweep each film family's thickness across its stated range and plot the colour it gives
film_families = [f for f in RESOLVED if f.optics in ("overcoated_metal", "film_on_substrate")]
stage = report.start("SWEEP", families=len(film_families), steps=24)
fig, axes = plt.subplots(1, max(len(film_families), 1), figsize=(5 * max(len(film_families), 1), 3.2), squeeze=False)
sweep_rows = []
for index, family in enumerate(film_families):
    body = SPEC["families"][family.name]["film_thickness_nm"]
    low, high = body.get("range", [body["value"], body["value"]])
    thicknesses = np.linspace(float(low), float(high), 24)
    strip = []
    for thickness in thicknesses:
        trial = appearance_spec.ResolvedFamily(**{**family.__dict__, "parameters": {**family.parameters, "film_thickness_nm": float(thickness)}})
        rgb = appearance_spec.family_colour(trial, GRID, OPTICAL_CONSTANTS_DIR, CMF, ILLUMINANT)["rgb_linear"]
        strip.append(np.clip(np.asarray(rgb), 0, 1) ** (1 / 2.2))
        sweep_rows.append({"family": family.name, "thickness_nm": float(thickness), "rgb_linear": rgb})
    axes[0, index].imshow(np.asarray(strip)[np.newaxis, :, :], aspect="auto", extent=(low, high, 0, 1))
    axes[0, index].axvline(family.parameters["film_thickness_nm"], color="white", linewidth=2)
    axes[0, index].set_yticks([])
    axes[0, index].set_xlabel("film thickness (nm)")
    axes[0, index].set_title(f"{family.name}: {body['basis']}", fontsize=8)
    stage.step(family=family.name, range_nm=f"{low}-{high}", chosen_nm=family.parameters["film_thickness_nm"])
fig.tight_layout()
FIGURE_SWEEP = figures.publish(fig, RUN.dir("figures") / "coating_sensitivity.png", subject="colour of each thin-film family across its stated thickness range", sidecar={"sweep": sweep_rows}, dpi=FIGURE_DPI)
stage.done("MEASURED", families=len(film_families), figure=FIGURE_SWEEP)

# %% [markdown]
# ## 7. Report & Close-Out
#
# ### 7.1 Acceptance
#
# The protocol's five criteria, each computed from this run's own records. The integrity verdict beside them is the result of the audit, not a condition of it.

# %%
# evaluate the acceptance criteria and state the integrity verdict
present_kinds = sorted(k for k, v in RESULT.summary["findings_by_kind"].items() if v > 0)
registered = {Path(a.path).name for a in RUN.artifacts} if hasattr(RUN, "artifacts") else set()
ACCEPTANCE = pd.DataFrame([
    {"id": "AA-01", "criterion": "every renderable mesh and subset audited", "detected": f"{RESULT.summary['bindings_checked']} bindings over {RESULT.summary['meshes']} meshes", "required": "at least one binding per mesh", "passed": RESULT.summary["bindings_checked"] >= RESULT.summary["meshes"] > 0},
    {"id": "AA-02", "criterion": "rule fixtures behave", "detected": f"{int(FIXTURES['passed'].sum())}/{len(FIXTURES)}", "required": f"{len(FIXTURES)}/{len(FIXTURES)}", "passed": bool(FIXTURES["passed"].all())},
    {"id": "AA-03", "criterion": "every reported kind shown", "detected": str({k: (k in SHOWN) for k in present_kinds}), "required": "all true", "passed": all(k in SHOWN for k in present_kinds)},
    {"id": "AA-04", "criterion": "inventory written and registered", "detected": str({k: v["rows"] for k, v in INVENTORY.items()}), "required": "five tables and the summary registered", "passed": all(Path(v["path"]).name in registered for v in INVENTORY.values()) and Path(SUMMARY_JSON).is_file()},
    {"id": "AA-05", "criterion": "specification validates against its sources", "detected": f"{len(SPEC_PROBLEMS)} problems", "required": "0", "passed": not SPEC_PROBLEMS},
])
INTEGRITY = "CLEAN" if RESULT.summary["findings_total"] == 0 else "FINDINGS"
display(ACCEPTANCE)
ACCEPTANCE_PATH = RUN.dir("reports") / "acceptance.csv"
ACCEPTANCE.to_csv(ACCEPTANCE_PATH, index=False)
RUN.register(ACCEPTANCE_PATH, role="report")
print(f"[ACCEPTANCE] passed={int(ACCEPTANCE['passed'].sum())}/{len(ACCEPTANCE)} " + " ".join(f"{r.id}={'pass' if r.passed else 'FAIL'}" for r in ACCEPTANCE.itertuples()))
print(f"[INTEGRITY] verdict={INTEGRITY} findings={RESULT.summary['findings_total']} kinds={present_kinds}")

# %% [markdown]
# ### 7.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this stage", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 7.3 Close-Out
#
# What the audit found and where the inventory, figures and summary live.

# %%
# close the run with the verdict and the artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "target": TARGET,
    "release_stage": str(AUDIT_STAGE),
    "release_stage_sha256": RELEASE["stage_sha256"],
    "integrity": INTEGRITY,
    "findings_total": RESULT.summary["findings_total"],
    "findings_by_kind": RESULT.summary["findings_by_kind"],
    "coincident_pairs": RESULT.summary["coincident_pairs"],
    "acceptance_passed": int(ACCEPTANCE["passed"].sum()),
    "acceptance_total": len(ACCEPTANCE),
    "figures": {"photos": str(FIGURE_PHOTOS), "kinds": str(FIGURE_KINDS), "families": str(FIGURE_FAMILIES), "sweep": str(FIGURE_SWEEP), "compute": str(FIGURE_COMPUTE), **SHOWN},
    "inventory": {k: v["path"] for k, v in INVENTORY.items()},
    "device_uuid": GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent",
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE] target={TARGET} integrity={INTEGRITY} findings={SUMMARY['findings_total']} acceptance={SUMMARY['acceptance_passed']}/{SUMMARY['acceptance_total']} summary={SUMMARY_PATH}")
print(f"[{EXPERIMENT} done] status=MEASURED green={SUMMARY['acceptance_passed'] == SUMMARY['acceptance_total']} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
