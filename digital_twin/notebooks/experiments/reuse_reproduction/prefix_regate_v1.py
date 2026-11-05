# %% [markdown]
# # Pre-Fix Re-Gate V1
#
# Reuse and reproduction study, experiment `prefix_regate_v1`, open item OI-02 under task cards G1-06 and G1-14. Re-examine, as shipped and read-only, every package the release gate certified before its packaged-root fix, and record whether the frames each package shipped match renders of the same views from that package's own root. Where they do not, separate the part the composition explains from the part the rendering pipeline explains, and list the published files that cite the frames. Protocol `research/studies/reuse_reproduction/protocols/prefix_regate_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Inventory](#3-inventory)
# - [4. Package Integrity](#4-package-integrity)
# - [5. Renders](#5-renders)
# - [6. Differences](#6-differences)
# - [7. Impact](#7-impact)
# - [8. Acceptance & Close-Out](#8-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness. The per-class differences run on the granted device; the captures run as container steps inside the same allocation.

# %%
# imports
import json  # sidecars, reports and records
import os  # environment knobs and attempt binding
import platform  # runtime identity
import re  # run identifiers inside acceptance reports
import subprocess  # git ancestry and content of the gate at each commit
import sys  # interpreter identity
import time  # wall-clock per phase
from datetime import datetime, timezone  # certification times against the fix commit
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import numpy as np  # host arrays for loading buffers
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from pxr import Usd  # the layer-walk control against USD's own composition

import dtlib  # package root
from dtlib import acceptance, allocation, config, figures, perf, regate, renderstage, report, run, telemetry  # harness
from programs import regression_check  # the frozen G1-18 instrument for the cross-check

try:
    import cupy as cp  # device arrays for the per-class differences
except ImportError:
    cp = None

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "prefix_regate_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
REPO = TEAM_ROOT.parent
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, numpy=np.__version__, pandas=pd.__version__, cupy=(cp.__version__ if cp else "absent"), team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# A missing device stops the run here rather than moving per-pixel work to the host.

# %%
# read the granted allocation and pin the array module to the granted device
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "slice_mib": GRANTED.slice_mib, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent"), "helper_says": allocation.budget_from_helper()}]).T.rename(columns={0: "value"}))
DEVICE = bool(GRANTED.in_allocation and GRANTED.device_uuids and cp is not None)
if not DEVICE:
    raise RuntimeError(f"no granted device: in_allocation={GRANTED.in_allocation} device_uuids={GRANTED.device_uuids} cupy={'present' if cp else 'absent'}; run inside a shard grant")
xp = cp
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=DEVICE, array_module=xp.__name__)

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt `tools/allocate_attempt.py` allocated for this experiment.

# %%
# bind the run to its allocated attempt and seed every library
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
cp.random.seed(run.PROJECT_SEED)
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, seeded=",".join(f"{k}:{v}" for k, v in SEEDED.items()), code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler bound to the granted device
TELEMETRY_INTERVAL_S = float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5"))
SAMPLER = telemetry.Sampler(interval_s=TELEMETRY_INTERVAL_S, device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common pipeline layer, the JWST target layer and this experiment's layer, then frozen. A reviewer changes any of them with a `DT_<NAME>` variable and re-runs.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "targets" / "jwst" / "target.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
ASSETS_ROOT = K("REGATE_ASSETS_ROOT", "/data/shared/assets/digital_twin", config.as_path)
RECORDS_ROOT = K("REGATE_RECORDS_ROOT", "/data/groups/digital_twin/records/runs/reuse_reproduction", config.as_path)
GATE_NOTEBOOK = K("REGATE_GATE_NOTEBOOK", "digital_twin/notebooks/experiments/reuse_reproduction/release_gate_v1.py")
FIX_COMMIT = str(K("REGATE_FIX_COMMIT", "68433307"))
FIX_MARKER = K("REGATE_FIX_MARKER", "rendered here from the packaged release root")
CONTAINMENT_MARKER = K("REGATE_CONTAINMENT_MARKER", "RELEASE_EXTERNAL_ROOTS")
CONTROL_PACKAGE = K("REGATE_CONTROL_PACKAGE", "roman_inspect_scene/versions/v0_2")
RELOCATIONS = tuple(tuple(pair.split("=", 1)) for pair in K("REGATE_RELOCATIONS", "/data/groups/digital_twin/=/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/", config.as_str_list))
VARIANT_PRIM = K("REGATE_VARIANT_PRIM", "/World/Environment")
VARIANT_SET = K("REGATE_VARIANT_SET", "lighting")
DETECT_RATIO = K("REGATE_DETECT_RATIO", 3.0, float, units="ratio")
MIN_CLASS_PIXELS = K("REGATE_MIN_CLASS_PIXELS", 500, int, units="px")
GOLDEN_SET = K("REGATE_GOLDEN_SET", "/data/shared/assets/digital_twin/render_regression_golden/versions/v2", config.as_path)
GOLDEN_PRESET = K("REGATE_GOLDEN_PRESET", "mirror_specular")
IMPACT_ROOTS = [Path(p) for p in K("REGATE_IMPACT_ROOTS", "/data/shared/assets", config.as_str_list)]
IMPACT_ARG_CHUNK = K("REGATE_IMPACT_ARG_CHUNK", 200, int, units="files", note="hit files handed to one grep when a citation is assigned to its package")
IMPACT_SUFFIXES = tuple(K("REGATE_IMPACT_SUFFIXES", ".json,.csv,.yaml,.yml,.md,.usda,.txt,.py,.ipynb,.html", config.as_str_list))
CAPTURE_WORKERS = K("REGATE_CAPTURE_WORKERS", 1, int, units="workers")
REQUIRED_MIB = K("REGATE_REQUIRED_MIB", 8200, int, units="MiB")
CAPTURE_TIMEOUT_S = K("REGATE_CAPTURE_TIMEOUT_S", 7200.0, float, units="s")
REPEATS = K("REGATE_REPEATS", 4, int, units="launches", note="independent repeat launches of each root; a class's floor is the largest repeat-to-root difference")
CLAIM_MIN_FRAMES = K("REGATE_CLAIM_MIN_FRAMES", 2, int, units="frames", note="fewest decidable frames a class needs in a package before a class claim is made of it")
KNOCKIN_LAUNCHES = K("REGATE_KNOCKIN_LAUNCHES", 2, int, units="launches", note="independent launches of each knock-in copy; two tell a residual the copy carries from one a single launch happened to land on")
NEAREST_MIN_LEVELS = K("REGATE_NEAREST_MIN_LEVELS", 1.0, float, units="8-bit levels", note="smallest composition difference at which a shipped frame is asked which render it sits nearer; below it drift decides and the answer is noise")
PREDICTED_CLASSES = tuple(c for c in K("REGATE_PREDICTED_CLASSES", "", str, note="classes the protocol predicted, before this run, to differ in every frame they appear in").split(",") if c)
CACHE_FAMILY = K("REGATE_CACHE_FAMILY", "prefix_regate", note="the Kit cache family every capture shares per worker lane")
ANNOTATORS = K("REGATE_ANNOTATORS", "rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation")
VIEW_NAMES = K("REGATE_VIEW_NAMES", "", config.as_str_list, test=K("REGATE_VIEW_NAMES_TEST", "mirror_face_on,bus_detail", config.as_str_list))
PRESETS = K("REGATE_PRESETS", "", config.as_str_list, test=K("REGATE_PRESETS_TEST", "mirror_specular", config.as_str_list))
# the capture contract's pipeline knobs; the exposure ones are replaced per preset by the contract its frames shipped with
KIT_EXPERIENCE = K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
KIT_WARMUP_STEPS = K("KIT_WARMUP_STEPS", 2, int, units="steps")
RENDER_DENOISER = K("RENDER_DENOISER", True, config.as_bool)
EXPOSURE_TONEMAP_OP = K("EXPOSURE_TONEMAP_OP", 1, int)
EXPOSURE_FILM_ISO = K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
EXPOSURE_F_NUMBER = K("EXPOSURE_F_NUMBER", 5.0, float)
EXPOSURE_RESPONSIVITY = K("EXPOSURE_RESPONSIVITY", 1.0, float)
EXPOSURE_SRGB_TO_GAMMA = K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
EXPOSURE_LADDER = K("EXPOSURE_LADDER", "2.0,2e-9,1")
EXPOSURE_LADDER_SPP = K("EXPOSURE_LADDER_SPP", 32, int, units="samples")
EXPOSURE_BAND_LOW = K("EXPOSURE_BAND_LOW", 0.05, float, units="fraction")
EXPOSURE_BAND_HIGH = K("EXPOSURE_BAND_HIGH", 0.90, float, units="fraction")
EXPOSURE_TARGET_MEDIAN = K("EXPOSURE_TARGET_MEDIAN", 0.2121, float, units="fraction")
EXPOSURE_CLIPPED_MAX = K("EXPOSURE_CLIPPED_MAX", 0.25, float, units="fraction")
EXPOSURE_SUBJECT_MIN_FRACTION = K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float, units="fraction")
EXPOSURE_DEPTH_BACKGROUND_FACTOR = K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float)
EXPOSURE_PROBE_STOPS = K("EXPOSURE_PROBE_STOPS", 2.0, float, units="stops")
EXPOSURE_SETTLE_STEPS = K("EXPOSURE_SETTLE_STEPS", 1, int, units="steps")
CONFIG_HASH = K.freeze()
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} knobs={len(K.rows())} fix={FIX_COMMIT} detect_ratio={DETECT_RATIO} min_class_px={MIN_CLASS_PIXELS} relocations={len(RELOCATIONS)} presets={PRESETS or 'all'} views={VIEW_NAMES or 'all'} workers={CAPTURE_WORKERS}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory under the attempt so every table, render and figure registers against one run id.

# %%
# open the run this experiment writes through
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("renders", "usd", "reports", "figures", "logs"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")


def write_table(frame: pd.DataFrame, name: str) -> Path:
    """Write one table under the run's reports and register it."""
    return RUN.write_text(RUN.dir("reports") / name, frame.to_csv(index=False), role="report")


# %% [markdown]
# ## 3. Inventory
#
# ### 3.1 The Fix And How A Certification Is Classified
#
# A certification is classified by the gate code that ran it: git ancestry of the fix commit, confirmed by the fix's own text in the gate file at that commit. The two must agree, or the classification stops. Both halves of the fix must be present for a certification to count as post-fix.

# %%
# read the fix commit's time and define the classifier every certification goes through
SAMPLER.set_phase("inventory")


def git(*args: str) -> subprocess.CompletedProcess:
    """Run one git command in the clone and return it uninterpreted."""
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


FIX_TIME = datetime.fromisoformat(git("show", "-s", "--format=%cI", FIX_COMMIT).stdout.strip())
CLASSIFIED: dict[str, dict] = {}


def classify(commit: str) -> dict:
    """Pre-fix or post-fix for one commit, by ancestry and by the gate's own content, which must agree."""
    if commit in CLASSIFIED:
        return CLASSIFIED[commit]
    ancestry = git("merge-base", "--is-ancestor", FIX_COMMIT, commit)
    if ancestry.returncode not in (0, 1):
        raise RuntimeError(f"git merge-base failed for {commit!r}: {ancestry.stderr.strip()}")
    gate = git("show", f"{commit}:{GATE_NOTEBOOK}")
    if gate.returncode != 0:
        raise RuntimeError(f"cannot read {GATE_NOTEBOOK} at {commit}: {gate.stderr.strip()}")
    render_half = FIX_MARKER in gate.stdout
    if (ancestry.returncode == 0) != render_half:
        raise RuntimeError(f"ancestry and content disagree for {commit}: ancestor={ancestry.returncode == 0} marker={render_half}")
    CLASSIFIED[commit] = {"commit": commit, "render_half": render_half, "containment_half": CONTAINMENT_MARKER in gate.stdout, "post_fix": render_half and CONTAINMENT_MARKER in gate.stdout}
    return CLASSIFIED[commit]


print(f"[FIX] commit={FIX_COMMIT} committed={FIX_TIME.isoformat()} render_marker={FIX_MARKER!r} containment_marker={CONTAINMENT_MARKER!r}")
report.defined("CLASSIFIER", rule="pre-fix unless the fix commit is an ancestor and the gate file carries its marker; post-fix only with both halves", gate_file=GATE_NOTEBOOK, repo=REPO)

# %% [markdown]
# ### 3.2 Sealed Gate Runs
#
# Every release-gate run sealed in the records, with the code that ran it, its verdict and where it promoted.

# %%
# classify every sealed release-gate run by the code that ran it
runs_rows = []
gate_runs = sorted(p for p in RECORDS_ROOT.glob("*/attempt/outputs/runs/*_release_gate_v1_full") if not p.name.startswith("."))
stage = report.start("GATE RUNS", root=str(RECORDS_ROOT), runs=len(gate_runs))
for path in report.track(stage, gate_runs, total=len(gate_runs)):
    attempt_dir = path.parents[2]
    commit = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))["source"]["commit"]
    verdict = classify(commit)
    accept = json.loads((path / "reports" / "acceptance.json").read_text(encoding="utf-8")) if (path / "reports" / "acceptance.json").exists() else {}
    runs_rows.append({"run": path.name, "attempt": attempt_dir.parent.name, "commit": commit[:8], "render_half": verdict["render_half"], "containment_half": verdict["containment_half"], "post_fix": verdict["post_fix"], "green": accept.get("green"), "path": str(path)})
GATE_RUNS = pd.DataFrame(runs_rows)
GATE_RUNS_PATH = write_table(GATE_RUNS, "gate_runs.csv")
display(GATE_RUNS.drop(columns=["path"]))
stage.done("MEASURED", runs=len(GATE_RUNS), pre_fix=int((~GATE_RUNS["render_half"]).sum()), render_half_only=int((GATE_RUNS["render_half"] & ~GATE_RUNS["containment_half"]).sum()), post_fix=int(GATE_RUNS["post_fix"].sum()), table=GATE_RUNS_PATH.name)

# %% [markdown]
# ### 3.3 Packages
#
# Every package that carries the gate's acceptance report and shipped validation frames, published or sealed. A sealed package takes its attempt's code; a published one takes the code of the sealed run its report names, or, when no sealed run exists, is pre-fix if it was certified before the fix commit existed.

# %%
# find every gate-certified package and classify the code that certified it
RUN_ID = re.compile(r"(\d{8}T\d{6}Z)_[a-z0-9_]+_full")


def package_dirs():
    """Candidate package directories, published versions first, then sealed copies."""
    for path in sorted(ASSETS_ROOT.glob("*/versions/*")):
        yield path, "published"
    for path in sorted(RECORDS_ROOT.glob("*/attempt/outputs/publish/*")):
        yield path, "sealed"


def certified_by(path: Path, location: str) -> dict:
    """The code that certified one package, or the time it was certified when no sealed run names it."""
    if location == "sealed":
        commit = json.loads((path.parents[2] / "attempt.json").read_text(encoding="utf-8"))["source"]["commit"]
        return {"basis": "sealed_attempt", **classify(commit)}
    text = (path / "acceptance_report.json").read_text(encoding="utf-8")
    named = sorted(set(RUN_ID.findall(text)))
    sealed = GATE_RUNS[GATE_RUNS["run"].str.slice(0, 16).isin(named)]
    if len(sealed):
        attempt_json = Path(sealed.iloc[0]["path"]).parents[2] / "attempt.json"
        return {"basis": "sealed_run", **classify(json.loads(attempt_json.read_text(encoding="utf-8"))["source"]["commit"])}
    published = json.loads((path / "PUBLICATION.json").read_text(encoding="utf-8")).get("published_utc") if (path / "PUBLICATION.json").exists() else None
    # run identifiers and publication stamps are UTC; the fix time carries its own offset, so the comparison is exact
    times = [datetime.strptime(t, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc) for t in named]
    if published:
        times.append(datetime.fromisoformat(published))
    if not times:
        raise RuntimeError(f"{path} names no run and no publication time; its certification cannot be placed against the fix")
    certified = min(times)
    return {"basis": "certified_before_fix_existed" if certified < FIX_TIME else "undetermined", "commit": "", "render_half": False, "containment_half": False, "post_fix": False, "certified_utc": certified.isoformat()}


pkg_rows = []
candidates = list(package_dirs())
stage = report.start("PACKAGES", candidates=len(candidates))
for path, location in report.track(stage, candidates, total=len(candidates)):
    roots = list(path.glob("*.usda"))
    sidecars = sorted(path.rglob("*.sidecar.json"))
    if not (path / "acceptance_report.json").exists() or len(roots) != 1 or not sidecars:
        continue
    basis = certified_by(path, location)
    if basis["basis"] == "undetermined":
        raise RuntimeError(f"{path} was certified after the fix commit existed but no sealed run names its code")
    deliverable = path.parent.parent.name if location == "published" else re.sub(r"^\.|\.retired_.*$", "", path.name)
    pkg_rows.append({"package": f"{deliverable}@{path.name}", "deliverable": deliverable, "version": path.name, "location": location, "root": str(roots[0]), "root_sha": regate.sha256_file(roots[0]), "composition": regate.composition_identity(path), "frames": len(sidecars), "control": str(path).endswith(CONTROL_PACKAGE), **{k: basis.get(k) for k in ("basis", "commit", "render_half", "containment_half", "post_fix")}, "path": str(path)})
PACKAGES = pd.DataFrame(pkg_rows)
PACKAGES["in_scope"] = ~PACKAGES["post_fix"]
PACKAGES_PATH = write_table(PACKAGES, "inventory.csv")
display(PACKAGES[["package", "location", "frames", "root_sha", "composition", "basis", "commit", "render_half", "containment_half", "post_fix", "control", "in_scope"]].assign(root_sha=lambda d: d["root_sha"].str.slice(0, 12), composition=lambda d: d["composition"].str.slice(0, 12)))
if not PACKAGES["control"].any() or not bool(PACKAGES.loc[PACKAGES["control"], "post_fix"].all()):
    raise RuntimeError(f"the control package {CONTROL_PACKAGE} is absent or not classified post-fix; the classifier cannot be trusted")
SCOPE = PACKAGES[PACKAGES["in_scope"]].reset_index(drop=True)
stage.done("MEASURED", packages=len(PACKAGES), in_scope=len(SCOPE), published_in_scope=int((SCOPE["location"] == "published").sum()), sealed_in_scope=int((SCOPE["location"] == "sealed").sum()), distinct_roots=SCOPE["root_sha"].nunique(), distinct_compositions=SCOPE["composition"].nunique(), control_post_fix=True, table=PACKAGES_PATH.name)

# %% [markdown]
# ### 3.4 Frame Provenance, As A Screen
#
# The stage each shipped sidecar names, classified by file name. A frame that names its root's file is not thereby shown to have rendered from its root's bytes; this decides only which frames have an upstream stage to render, never a verdict. The control's frames must all name its root.

# %%
# classify every shipped frame by the stage its sidecar names, the control included
prov_rows = []
screened = pd.concat([SCOPE, PACKAGES[PACKAGES["control"]]], ignore_index=True)
stage = report.start("PROVENANCE", packages=len(screened))
for pkg in report.track(stage, screened.itertuples(), total=len(screened)):
    root = Path(pkg.root)
    for sidecar in sorted(Path(pkg.path).rglob("*.sidecar.json")):
        named = json.loads(sidecar.read_text(encoding="utf-8")).get("stage", "")
        prov_rows.append({"package": pkg.package, "control": pkg.control, "preset": sidecar.parent.name, "view": sidecar.name[: -len(".sidecar.json")], "provenance": regate.frame_provenance(sidecar, root), "named_stage": named, "sidecar": str(sidecar)})
PROVENANCE = pd.DataFrame(prov_rows)
PROVENANCE_PATH = write_table(PROVENANCE.drop(columns=["sidecar"]), "provenance.csv")
display(PROVENANCE.groupby(["package", "provenance"]).size().unstack(fill_value=0))
control_frames = PROVENANCE[PROVENANCE["control"]]
if not len(control_frames) or (control_frames["provenance"] != "package_root").any():
    raise RuntimeError(f"the control's frames do not all name its root: {control_frames['provenance'].value_counts().to_dict()}; the screen is not separating")
stage.done("MEASURED", frames=len(PROVENANCE), upstream=int((PROVENANCE["provenance"] == "upstream_stage").sum()), control_package_root=f"{len(control_frames)}/{len(control_frames)}", table=PROVENANCE_PATH.name)

# %% [markdown]
# ## 4. Package Integrity
#
# ### 4.1 Fixity
#
# Every manifest row of every in-scope package hashed against the sha256 it recorded. A sealed package is checked through its seal's record, because sealing rewrote private paths to an account-neutral token after the package's own manifest was written; such a file is intact when its bytes match the seal's hash and its manifest hash is the seal's source hash.

# %%
# hash every manifest row of every in-scope package
SAMPLER.set_phase("integrity")
fix_rows = []
stage = report.start("FIXITY", packages=len(SCOPE))
for pkg in report.track(stage, SCOPE.itertuples(), total=len(SCOPE)):
    counts = regate.package_fixity(Path(pkg.path))
    seal = regate.seal_of(Path(pkg.path))
    fix_rows.append({"package": pkg.package, "checked_through": "seal" if seal else "own_manifest", **counts, "intact": counts["missing"] == 0 and counts["mismatched"] == 0})
FIXITY = pd.DataFrame(fix_rows)
FIXITY_PATH = write_table(FIXITY, "fixity.csv")
display(FIXITY)
stage.done("MEASURED", packages=len(FIXITY), rows=int(FIXITY["rows"].sum()), intact=int(FIXITY["intact"].sum()), rewritten_by_seal=int(FIXITY["rewritten_by_seal"].sum()), table=FIXITY_PATH.name)

# %% [markdown]
# ### 4.2 Composition & Self-Containment
#
# A root composes its layers relative to where it sits, so two packages with byte-identical roots can compose different scenes; the unit here is each distinct composition by the manifest's own hashes of the root and every file under its layers. Each one's graph as a member can resolve it, with the layer walk checked against USD's own composition. A root with an arc no member can read cannot be rendered from its own bytes and is not rendered.

# %%
# walk every distinct in-scope root and check the walk against USD's own composition
root_rows, ROOT_GRAPHS = [], {}
distinct_roots = SCOPE.drop_duplicates("composition")
stage = report.start("ROOTS", roots=len(distinct_roots))
for pkg in report.track(stage, distinct_roots.itertuples(), total=len(distinct_roots)):
    graph = regate.walk(Path(pkg.root), RELOCATIONS)
    ROOT_GRAPHS[pkg.composition] = graph
    usd_layers = None
    if graph.complete:
        composed = Usd.Stage.Open(pkg.root, Usd.Stage.LoadNone)
        usd_layers = sorted({Path(layer.realPath or layer.identifier).name for layer in composed.GetUsedLayers() if not layer.anonymous})
    reasons = pd.Series([u["reason"] for u in graph.unresolved]).value_counts().to_dict() if graph.unresolved else {}
    root_rows.append({"composition": pkg.composition, "deliverable": pkg.deliverable, "root": Path(pkg.root).name, "complete": graph.complete, "layers": len(graph.layers), "remaps": len(graph.remaps), "unresolved": len(graph.unresolved), "unresolved_reasons": json.dumps(reasons), "unresolved_assets": json.dumps(sorted({u["asset"] for u in graph.unresolved})), "walk_matches_usd": (sorted(graph.layers) == usd_layers) if usd_layers is not None else None})
ROOTS = pd.DataFrame(root_rows)
ROOTS_PATH = write_table(ROOTS, "roots.csv")
display(ROOTS.drop(columns=["unresolved_assets"]).assign(composition=lambda d: d["composition"].str.slice(0, 12)))
if (ROOTS["walk_matches_usd"] == False).any():  # noqa: E712
    raise RuntimeError("the layer walk does not reproduce USD's composition of a complete root; the composition measurements cannot be trusted")
stage.done("MEASURED", roots=len(ROOTS), complete=int(ROOTS["complete"].sum()), unrenderable=int((~ROOTS["complete"]).sum()), walk_control="held", table=ROOTS_PATH.name)

# %% [markdown]
# #### 4.2.1 What Rendered The Frames Against The Root
#
# For every upstream stage the frames name, resolved as it resolved when it rendered: layers on one side only, shared layers whose bytes differ, layer pairs in swapped strength order and whether either of a swapped pair authors an opinion the other does, and a content signature that collapses stages differing only in the directories their arcs name.

# %%
# compare every named upstream stage with its package root
comp_rows, UPSTREAM, ROOT_ONLY, SHARED_DIFFER = [], {}, {}, {}
upstream_frames = PROVENANCE[(PROVENANCE["provenance"] == "upstream_stage") & ~PROVENANCE["control"]]
named = upstream_frames.merge(SCOPE[["package", "composition", "root"]], on="package").drop_duplicates(["composition", "preset", "named_stage"])
stage = report.start("COMPOSITION", stages=len(named))
for row in report.track(stage, named.itertuples(), total=len(named)):
    root_graph = ROOT_GRAPHS[row.composition]
    graph = regate.walk(Path(row.named_stage), RELOCATIONS)
    entry = {"composition": row.composition, "preset": row.preset, "named_stage": row.named_stage, "complete": graph.complete, "unresolved_reasons": json.dumps(pd.Series([u["reason"] for u in graph.unresolved]).value_counts().to_dict() if graph.unresolved else {})}
    if graph.complete and root_graph.complete:
        verdict = regate.compare_graphs(root_graph, graph)
        pairs = regate.swapped_pairs(regate.strength_order(Path(row.root), RELOCATIONS), regate.strength_order(Path(row.named_stage), RELOCATIONS))
        overlaps = [regate.order_overlap(root_graph.layers[a], root_graph.layers[b]) for a, b in pairs]
        signature = regate.content_signature(graph)
        UPSTREAM.setdefault((row.composition, row.preset, signature), Path(row.named_stage))
        ROOT_ONLY[(row.composition, row.preset, signature)] = verdict["root_only"]
        SHARED_DIFFER[(row.composition, row.preset, signature)] = verdict["shared_bytes_differ"]
        entry.update({"root_only": json.dumps(verdict["root_only"]), "stage_only": json.dumps(verdict["other_only"]), "shared": verdict["shared"], "shared_bytes_differ": json.dumps(verdict["shared_bytes_differ"]), "swapped_pairs": json.dumps(pairs), "swapped_conflicts": sum(o["properties_both_differ"] + o["prim_metadata_conflicts"] for o in overlaps), "signature": signature[:16]})
    comp_rows.append(entry)
COMPOSITION = pd.DataFrame(comp_rows)
COMPOSITION_PATH = write_table(COMPOSITION, "composition.csv")
display(COMPOSITION.drop(columns=["named_stage"]).assign(composition=lambda d: d["composition"].str.slice(0, 12)))
stage.done("MEASURED", named_stages=len(COMPOSITION), complete=int(COMPOSITION["complete"].sum()) if len(COMPOSITION) else 0, distinct_upstream=len(UPSTREAM), table=COMPOSITION_PATH.name)

# %% [markdown]
# ## 5. Renders
#
# ### 5.1 Views, Lens & Exposure As Shipped
#
# Each renderable composition's views, lens, frame size, sample count, exposure and the probe view its frames were checked against come from the sidecars its packages shipped; the probe view is always rendered, since a fixed-exposure launch re-checks it. Every package sharing a root must have shipped the same views under the same contract, or this section stops.

# %%
# read the shipped capture contract per renderable root and preset
SAMPLER.set_phase("render_plan")
RENDERABLE = set(ROOTS.loc[ROOTS["complete"], "composition"])
CONTRACT_KEYS = ("width", "height", "total_spp", "renderer", "denoiser")
EXPOSURE_KEYS = ("exposure_time_s", "tonemap_op", "film_iso", "f_number", "responsivity", "srgb_to_gamma")
VIEWSETS, view_rows = {}, []
stage = report.start("VIEWS", roots=len(RENDERABLE))
for composition in sorted(RENDERABLE):
    frames = PROVENANCE.merge(SCOPE[["package", "composition"]], on="package")
    frames = frames[frames["composition"] == composition]
    if PRESETS:
        frames = frames[frames["preset"].isin(PRESETS)]
    for preset, group in frames.groupby("preset"):
        by_package = {}
        for pkg, rows in group.groupby("package"):
            views = []
            # the probe view the frames were checked against is part of what they shipped with, and a fixed-exposure launch re-checks it
            calibration = {json.loads(Path(s).read_text(encoding="utf-8"))["exposure"]["probe"]["view"] for s in rows["sidecar"]}
            if len(calibration) != 1:
                raise RuntimeError(f"{pkg} {preset} frames name {len(calibration)} probe views; one is required")
            calibration_view = calibration.pop()
            for r in rows.itertuples():
                if VIEW_NAMES and r.view not in VIEW_NAMES and r.view != calibration_view:
                    continue
                side = json.loads(Path(r.sidecar).read_text(encoding="utf-8"))
                view = {"name": side["view"], "position": side["position"], "look_at": side["look_at"], "focal_length_mm": float(side["focal_length_mm"]), "horizontal_aperture_mm": float(side["horizontal_aperture_mm"]), "variant": {"set": VARIANT_SET, "selection": preset}}
                if side.get("up"):
                    view["up"] = side["up"]
                contract = {k: side[k] for k in CONTRACT_KEYS} | {k: side["exposure"][k] for k in EXPOSURE_KEYS} | {"calibration_view": calibration_view}
                views.append((view, contract))
            by_package[pkg] = sorted(views, key=lambda v: v[0]["name"])
        signatures = {pkg: json.dumps(v, sort_keys=True) for pkg, v in by_package.items()}
        if len(set(signatures.values())) != 1:
            raise RuntimeError(f"packages sharing root {composition[:12]} shipped different {preset} views or contracts: {sorted(signatures)}")
        views = next(iter(by_package.values()))
        contracts = {json.dumps(c, sort_keys=True) for _, c in views}
        if len(contracts) != 1:
            raise RuntimeError(f"{preset} of root {composition[:12]} was shipped under more than one contract; one exposure per launch is required")
        contract = views[0][1]
        if contract["renderer"] != "PathTracing":
            raise RuntimeError(f"{preset} of root {composition[:12]} shipped renderer {contract['renderer']}, which this stage does not reproduce")
        VIEWSETS[(composition, preset)] = {"views": [v for v, _ in views], "contract": contract}
        view_rows.append({"composition": composition[:12], "preset": preset, "views": len(views), "packages": len(by_package), **contract})
        stage.step(root=composition[:12], preset=preset, views=len(views), packages=len(by_package))
VIEWS_TABLE = pd.DataFrame(view_rows)
display(VIEWS_TABLE)
stage.done("MEASURED", viewsets=len(VIEWSETS), views=int(VIEWS_TABLE["views"].sum()) if len(VIEWS_TABLE) else 0)

# %% [markdown]
# ### 5.2 Relocated Upstream Stages
#
# Each distinct upstream stage that carries a relocated arc is copied with its arcs pointed at the moved files, then walked again without any remapping: the copy must compose completely and to the same content signature as the original.

# %%
# relocate each distinct upstream stage into this run and verify the copy
RELOCATED, reloc_rows = {}, []
stage = report.start("RELOCATE", stages=len(UPSTREAM))
for (composition, preset, signature), named_stage in report.track(stage, UPSTREAM.items(), total=len(UPSTREAM)):
    if (composition, preset) not in VIEWSETS:
        continue
    original = regate.walk(named_stage, RELOCATIONS)
    if original.remaps:
        copy, applied = regate.relocate_graph(named_stage, RELOCATIONS, RUN.dir("usd") / f"{composition[:8]}_{preset}_{signature[:8]}")
    else:
        copy, applied = named_stage, []
    check = regate.walk(copy)
    same = regate.content_signature(check) == signature
    if not (check.complete and not check.remaps and same):
        raise RuntimeError(f"relocated {named_stage.name} does not compose as written to the original's content: complete={check.complete} remaps={len(check.remaps)} same_content={same}")
    RELOCATED[(composition, preset, signature)] = copy
    reloc_rows.append({"composition": composition[:12], "preset": preset, "signature": signature[:16], "original": str(named_stage), "copy": str(copy), "arcs_rewritten": len(applied), "composes_as_written": True, "same_content": same})
RELOCATION = pd.DataFrame(reloc_rows, columns=["composition", "preset", "signature", "original", "copy", "arcs_rewritten", "composes_as_written", "same_content"])
RELOCATION_PATH = write_table(RELOCATION, "relocation.csv")
display(RELOCATION.drop(columns=["original", "copy"]))
stage.done("AUTHORED", relocated=len(RELOCATED), arcs=int(RELOCATION["arcs_rewritten"].sum()) if len(RELOCATION) else 0, table=RELOCATION_PATH.name)

# %% [markdown]
# #### 5.2.1 Knock-In Stages
#
# Where an upstream stage lacks layers its root composes, a second copy is authored with those layers inserted after the same neighbour the root composes them after. If the missing layers are the whole difference, this copy rendered today matches the root; it is also the one case where the rendered comparison can come out as describing.

# %%
# author a knock-in copy of each upstream stage that lacks layers of its root
KNOCKED, knock_rows = {}, []
stage = report.start("KNOCK-IN", stages=len(RELOCATED))
for (composition, preset, signature), copy in report.track(stage, RELOCATED.items(), total=len(RELOCATED)):
    missing = ROOT_ONLY.get((composition, preset, signature), [])
    if not missing:
        continue
    root = Path(SCOPE.loc[SCOPE["composition"] == composition, "root"].iloc[0])
    knocked, inserted = regate.knock_in(copy, root, missing, RUN.dir("usd") / f"{composition[:8]}_{preset}_{signature[:8]}_knockin")
    check = regate.walk(knocked)
    left = regate.compare_graphs(ROOT_GRAPHS[composition], check) if check.complete else {"root_only": ["<incomplete>"], "shared_bytes_differ": []}
    # the copy must lack nothing of the root and differ from it in no layer its upstream stage did not already differ in
    already = SHARED_DIFFER.get((composition, preset, signature), [])
    if not check.complete or left["root_only"] or sorted(left["shared_bytes_differ"]) != sorted(already):
        raise RuntimeError(f"knock-in of {missing} into {copy.name} does not compose every layer of the root: complete={check.complete} root_only={left['root_only']} differ={left['shared_bytes_differ']} already_differing={already}")
    KNOCKED[(composition, preset, signature)] = knocked
    knock_rows.append({"composition": composition[:12], "preset": preset, "signature": signature[:16], "inserted": json.dumps([f"{r['layer']} after {r['after']} into {r['into']}" for r in inserted]), "stage_only_left": json.dumps(left["other_only"]), "shared_bytes_differ": json.dumps(left["shared_bytes_differ"]), "copy": str(knocked)})
KNOCK_IN = pd.DataFrame(knock_rows, columns=["composition", "preset", "signature", "inserted", "stage_only_left", "shared_bytes_differ", "copy"])
KNOCK_IN_PATH = write_table(KNOCK_IN, "knock_in.csv")
display(KNOCK_IN.drop(columns=["copy"]))
stage.done("AUTHORED", knocked=len(KNOCKED), table=KNOCK_IN_PATH.name)

# %% [markdown]
# ### 5.3 Arms & Budget
#
# For each renderable composition and preset: the root, independent repeat launches of the root whose largest difference from it is the floor, and each distinct upstream stage. The root and its repeats render from a wrapper that sublayers the packaged root unchanged and authors the preset, so they open already in it, as the upstream and knock-in stages do; a root loaded in its default preset and switched at render time does not render quite the same frame (protocol 5.5). That switched root is kept as an arm of its own, so the effect is measured here. The budget is asserted before the first capture; a shortfall blocks the section and never trims views, samples or resolution.

# %%
# declare every arm and assert the allocation carries the configured concurrency
ARMS, opened_rows = {}, []
stage = report.start("ARMS", viewsets=len(VIEWSETS), upstream=len(RELOCATED))
for (composition, preset), viewset in report.track(stage, VIEWSETS.items(), total=len(VIEWSETS)):
    root = Path(SCOPE.loc[SCOPE["composition"] == composition, "root"].iloc[0])
    opened = regate.author_selection(root, VARIANT_PRIM, VARIANT_SET, preset, RUN.dir("usd") / f"{composition[:8]}_{preset}_root_opened" / f"{root.stem}__{preset}.usda")
    check = regate.walk(opened)
    same = regate.compare_graphs(ROOT_GRAPHS[composition], check) if check.complete else {"root_only": ["<incomplete>"], "other_only": [], "shared_bytes_differ": []}
    extra = sorted(set(check.layers) - set(ROOT_GRAPHS[composition].layers))
    if not check.complete or same["root_only"] or same["shared_bytes_differ"] or extra != [opened.name]:
        raise RuntimeError(f"the preset wrapper of {root.name} composes something other than the root: complete={check.complete} root_only={same['root_only']} extra={extra} differ={same['shared_bytes_differ']}")
    # the stage is held for as long as its prim is read; a prim outlives nothing
    as_shipped = Usd.Stage.Open(str(root), Usd.Stage.LoadNone)
    default = as_shipped.GetPrimAtPath(VARIANT_PRIM).GetVariantSets().GetVariantSelection(VARIANT_SET)
    opened_rows.append({"composition": composition[:12], "preset": preset, "root_default_preset": default, "switch_needed": default != preset, "wrapper": str(opened)})
    ARMS[(composition, preset, "root")] = opened
    for i in range(1, REPEATS + 1):
        ARMS[(composition, preset, f"repeat_{i}")] = opened
    ARMS[(composition, preset, "switched")] = root
    for (r, p, signature), copy in RELOCATED.items():
        if (r, p) == (composition, preset):
            ARMS[(composition, preset, f"upstream_{signature[:8]}")] = copy
    for (r, p, signature), knocked in KNOCKED.items():
        if (r, p) == (composition, preset):
            for i in range(1, KNOCKIN_LAUNCHES + 1):
                ARMS[(composition, preset, f"knockin{'' if i == 1 else i}_{signature[:8]}")] = knocked
stage.done("AUTHORED", arms=len(ARMS), root_wrappers=len(opened_rows))
OPENED = pd.DataFrame(opened_rows, columns=["composition", "preset", "root_default_preset", "switch_needed", "wrapper"])
OPENED_PATH = write_table(OPENED, "root_opened.csv")
display(OPENED.drop(columns=["wrapper"]))
PLAN = pd.DataFrame([{"composition": r[:12], "preset": p, "arm": a, "stage": s.name, "views": len(VIEWSETS[(r, p)]["views"])} for (r, p, a), s in ARMS.items()])
display(PLAN)
RENDER_BLOCKER = ""
try:
    allocation.require(GRANTED, REQUIRED_MIB * CAPTURE_WORKERS, what=f"{CAPTURE_WORKERS} concurrent capture(s) at the shipped frame size")
except allocation.AllocationError as exc:
    RENDER_BLOCKER = str(exc)
print(f"[PLAN] arms={len(ARMS)} launches={len(ARMS)} frames={int(PLAN['views'].sum()) if len(PLAN) else 0} workers={CAPTURE_WORKERS} required_mib={REQUIRED_MIB * CAPTURE_WORKERS} granted_mib={GRANTED.budget_mib} blocker={RENDER_BLOCKER or 'none'}")

# %% [markdown]
# ### 5.4 Capture
#
# One Kit launch per arm, under the exposure contract its frames shipped with. No capture cache is consulted: batch jobs on the shared card are preempted and requeued into the same attempt, and a requeued run that resumed earlier arms from a cache would report frames it did not render. Every arm is a fresh launch of the execution that reports it.

# %%
# render every arm as an in-allocation container step
SAMPLER.set_phase("capture")
RESULTS = {}
if RENDER_BLOCKER:
    report.blocked("CAPTURE", "admission_failed", detail=RENDER_BLOCKER)
else:
    requests = {}
    building = report.start("REQUESTS", arms=len(ARMS))
    for (composition, preset, arm), stage_path in report.track(building, ARMS.items(), total=len(ARMS)):
        contract = VIEWSETS[(composition, preset)]["contract"]
        knobs = {**K.values(), "EXPOSURE_TONEMAP_OP": contract["tonemap_op"], "EXPOSURE_FILM_ISO": contract["film_iso"], "EXPOSURE_F_NUMBER": contract["f_number"], "EXPOSURE_RESPONSIVITY": contract["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": contract["srgb_to_gamma"], "RENDER_DENOISER": bool(contract["denoiser"])}
        requests[f"{composition[:8]}__{preset}__{arm}"] = {
            "name": f"regate_{composition[:8]}_{preset}_{arm}", "stage_path": stage_path, "views": VIEWSETS[(composition, preset)]["views"], "out_dir": RUN.dir("renders") / composition[:8] / preset / arm, "log_path": RUN.dir("logs") / f"capture_{composition[:8]}_{preset}_{arm}.log",
            "width": int(contract["width"]), "height": int(contract["height"]), "total_spp": int(contract["total_spp"]), "knobs": knobs, "exposure_mode": "fixed", "exposure_time_s": float(contract["exposure_time_s"]), "calibration_view": contract["calibration_view"],
            # one warm Kit cache per worker lane across every arm, rather than a cold cache per launch name
            "annotators": ANNOTATORS, "timeout_s": CAPTURE_TIMEOUT_S, "cache": None, "extra_flags": ["--variant-prim", VARIANT_PRIM], "cache_family": CACHE_FAMILY,
        }
    building.done("AUTHORED", requests=len(requests))
    print(f"[CAPTURE start] requests={len(requests)} workers={CAPTURE_WORKERS}", flush=True)
    RESULTS = renderstage.capture_many(requests, workers=CAPTURE_WORKERS)
CAPTURE_TABLE = pd.DataFrame([{"arm": key, "status": res.status, "views": res.report.get("views", 0), "elapsed_s": round(res.elapsed_s, 1), "peak_process_mib": (res.report.get("memory_peak") or {}).get("peak_process_mib"), "kit_startup_s": (res.report.get("kit") or {}).get("startup_s"), "reason": res.reason or ""} for key, res in RESULTS.items()])
CAPTURE_PATH = write_table(CAPTURE_TABLE, "captures.csv")
display(CAPTURE_TABLE)
FAILED = [key for key, res in RESULTS.items() if not res.ok]
print(f"[CAPTURE] arms={len(RESULTS)} ok={sum(r.ok for r in RESULTS.values())} rendered={int((CAPTURE_TABLE['status'] != 'CACHED').sum()) if len(CAPTURE_TABLE) else 0} cached={int((CAPTURE_TABLE['status'] == 'CACHED').sum()) if len(CAPTURE_TABLE) else 0} failed={FAILED or 'none'} table={CAPTURE_PATH.name}")
if RENDER_BLOCKER or FAILED:
    raise RuntimeError(f"captures did not complete: blocker={RENDER_BLOCKER or 'none'} failed={FAILED}; see the capture logs under {RUN.dir('logs')}")

# %% [markdown]
# ## 6. Differences
#
# ### 6.1 Per Class On The Device
#
# For every frame of every in-scope package with a renderable composition, per semantic class on that class's pixels in the root render's segmentation: each repeat against the root, the upstream stage against the root, and the shipped frames against the same composition rendered today. A class's floor is the largest of its repeat differences.

# %%
# measure every pair per class on the granted device
SAMPLER.set_phase("differences")


def load_rgb(directory: Path, view: str):
    """One frame's RGB on the device, scaled to the unit interval."""
    return xp.asarray(np.load(directory / f"{view}__rgb.npy")[..., :3]).astype(xp.float32) / 255.0


diff_rows = []
work = [(pkg, preset) for pkg in SCOPE.itertuples() if pkg.composition in RENDERABLE for (r, preset) in VIEWSETS if r == pkg.composition]
stage = report.start("CLASS DIFF", pairs=len(work), detect_ratio=DETECT_RATIO, min_class_px=MIN_CLASS_PIXELS, device=xp.__name__)
for pkg, preset in report.track(stage, work, total=len(work)):
    base = RUN.dir("renders") / pkg.composition[:8] / preset
    upstream_arms = sorted(p.name for p in base.iterdir() if p.name.startswith("upstream_"))
    shipped_from = PROVENANCE[(PROVENANCE["package"] == pkg.package) & (PROVENANCE["preset"] == preset)]["provenance"].unique().tolist()
    for view in [v["name"] for v in VIEWSETS[(pkg.composition, preset)]["views"]]:
        labels = json.loads((base / "root" / f"{view}.labels.json").read_text(encoding="utf-8"))["annotators"]["semantic_segmentation"]["idToLabels"]
        names = {int(k): v["class"] for k, v in labels.items()}
        semantic = xp.asarray(np.load(base / "root" / f"{view}__semantic_segmentation.npy"))
        shipped, root_rgb = load_rgb(Path(pkg.path) / "validation_renders" / preset, view), load_rgb(base / "root", view)
        pairs = {f"repeat_{i}_floor": regate.class_mad(xp, load_rgb(base / f"repeat_{i}", view), root_rgb, semantic, names, MIN_CLASS_PIXELS) for i in range(1, REPEATS + 1)}
        pairs["shipped_root"] = regate.class_mad(xp, shipped, root_rgb, semantic, names, MIN_CLASS_PIXELS)
        if (base / "switched").is_dir():
            pairs["switched_root"] = regate.class_mad(xp, load_rgb(base / "switched", view), root_rgb, semantic, names, MIN_CLASS_PIXELS)
        for arm in upstream_arms:
            up = load_rgb(base / arm, view)
            pairs["upstream_root"] = regate.class_mad(xp, up, root_rgb, semantic, names, MIN_CLASS_PIXELS)
            pairs["shipped_upstream"] = regate.class_mad(xp, shipped, up, semantic, names, MIN_CLASS_PIXELS)
        for arm in sorted(p.name for p in base.iterdir() if p.name.startswith("knockin_")):
            first = load_rgb(base / arm, view)
            pairs["knockin_root"] = regate.class_mad(xp, first, root_rgb, semantic, names, MIN_CLASS_PIXELS)
            for second in sorted(p.name for p in base.iterdir() if p.name.startswith("knockin2_")):
                again = load_rgb(base / second, view)
                pairs["knockin2_root"] = regate.class_mad(xp, again, root_rgb, semantic, names, MIN_CLASS_PIXELS)
                pairs["knockin_pair"] = regate.class_mad(xp, again, first, semantic, names, MIN_CLASS_PIXELS)
        for cls, (value, pixels) in pairs["shipped_root"].items():
            row = {"package": pkg.package, "preset": preset, "view": view, "class": cls, "pixels": pixels, "frames_named": ",".join(shipped_from), "upstream_arm": upstream_arms[0] if upstream_arms else "", **{name: values[cls][0] for name, values in pairs.items() if cls in values}}
            diff_rows.append(row)
CLASS_DIFF = pd.DataFrame(diff_rows)
REPEAT_COLS = [f"repeat_{i}_floor" for i in range(1, REPEATS + 1)]
CLASS_DIFF["floor"] = CLASS_DIFF[REPEAT_COLS].max(axis=1)
CLASS_DIFF["floor_spread"] = CLASS_DIFF[REPEAT_COLS].max(axis=1) / CLASS_DIFF[REPEAT_COLS].min(axis=1).replace(0.0, np.nan)
CLASS_DIFF["zero_floor"] = CLASS_DIFF["floor"] == 0.0
CLASS_DIFF_PATH = write_table(CLASS_DIFF, "class_diff.csv")
display(CLASS_DIFF.groupby(["package", "preset"]).agg(frames=("view", "nunique"), classes=("class", "nunique"), zero_floor_rows=("zero_floor", "sum"), floor_spread_median=("floor_spread", "median")).reset_index())
stage.done("MEASURED", rows=len(CLASS_DIFF), frames=CLASS_DIFF.groupby(["package", "preset", "view"]).ngroups if len(CLASS_DIFF) else 0, repeats=REPEATS, zero_floor_rows=int(CLASS_DIFF["zero_floor"].sum()) if len(CLASS_DIFF) else 0, table=CLASS_DIFF_PATH.name)

# %% [markdown]
# ### 6.2 Do The Frames Describe Their Package
#
# The verdict is composition only, both sides rendered today on one pipeline (protocol sections 5.1 and 5.2). Frames that name an upstream stage describe their package when that stage, rendered today, differs from the root in no class by more than the detection ratio times the floor. Frames that name their package's own root describe it by construction when the package is intact, since the stage they rendered from is the root itself. A class whose every repeat is bit-identical to the root has a zero floor; it is reported and never decides. A package whose root no member can render is unrenderable, with its unresolved arcs as the evidence.

# %%
# decide every frame and every package on composition alone
compared = CLASS_DIFF[CLASS_DIFF["upstream_arm"] != ""].copy()
compared["composition_differs"] = (~compared["zero_floor"]) & (compared["upstream_root"] > DETECT_RATIO * compared["floor"])
FRAMES = compared.groupby(["package", "preset", "view"]).agg(classes=("class", "nunique"), differing=("composition_differs", "sum"), differing_classes=("class", lambda s: ",".join(sorted(s[compared.loc[s.index, "composition_differs"]]))), zero_floor=("zero_floor", "sum")).reset_index()
FRAMES["describes"] = FRAMES["differing"] == 0
intact = FIXITY.set_index("package")["intact"]
verdict_rows = []
deciding = report.start("VERDICTS", packages=len(SCOPE), frames_with_upstream=len(FRAMES))
for pkg in report.track(deciding, SCOPE.itertuples(), total=len(SCOPE)):
    if pkg.composition not in RENDERABLE:
        r = ROOTS.set_index("composition").loc[pkg.composition]
        verdict_rows.append({"package": pkg.package, "location": pkg.location, "verdict": "unrenderable", "basis": "unresolved_arcs", "frames_compared": 0, "frames_describing": 0, "differing_classes": "", "evidence": f"{r['unresolved']} unresolved arcs {r['unresolved_reasons']}: {r['unresolved_assets']}"})
        continue
    frames = FRAMES[FRAMES["package"] == pkg.package]
    named = PROVENANCE[PROVENANCE["package"] == pkg.package]["provenance"]
    if len(frames):
        classes = ",".join(sorted({c for cs in frames["differing_classes"] for c in cs.split(",") if c}))
        verdict_rows.append({"package": pkg.package, "location": pkg.location, "verdict": "describes" if bool(frames["describes"].all()) else "does_not_describe", "basis": "upstream_rendered_today", "frames_compared": len(frames), "frames_describing": int(frames["describes"].sum()), "differing_classes": classes, "evidence": str(CLASS_DIFF_PATH)})
    elif len(named) and bool((named == "package_root").all()):
        # a sealed package's frames name a packaged root inside its own sealed attempt; the same composition there is the root by bytes, not by name
        stages = PROVENANCE.loc[PROVENANCE["package"] == pkg.package, "named_stage"].unique()
        resolved = [regate.sealed_named_stage(s, Path(pkg.path)) for s in stages] if pkg.location == "sealed" else [None]
        by_bytes = all(r is not None for r in resolved) and all(regate.composition_identity(r.parent) == pkg.composition for r in resolved)
        how = "by_bytes" if by_bytes else "by_name"
        ok = bool(intact[pkg.package])
        verdict_rows.append({"package": pkg.package, "location": pkg.location, "verdict": "describes" if ok else "does_not_describe", "basis": f"rendered_from_own_root_{how}_and_intact" if ok else f"rendered_from_own_root_{how}_not_intact", "frames_compared": 0, "frames_describing": 0, "differing_classes": "", "evidence": str(FIXITY_PATH)})
    else:
        raise RuntimeError(f"{pkg.package} names an upstream stage that composed incompletely and has no upstream arm; it cannot be decided")
deciding.done("MEASURED", packages=len(verdict_rows))
VERDICTS = pd.DataFrame(verdict_rows)
VERDICTS_PATH = write_table(VERDICTS, "verdicts.csv")
write_table(FRAMES, "frame_verdicts.csv")
# how far each decided class sits from the threshold, so a call near it is never read like one far from it
decided = compared[~compared["zero_floor"]].assign(ratio=lambda d: d["upstream_root"] / d["floor"])
MARGINS = decided.groupby(["package", "class"]).agg(frames=("view", "nunique"), differing_frames=("composition_differs", "sum"), ratio_median=("ratio", "median"), ratio_min=("ratio", "min"), ratio_max=("ratio", "max"), near_threshold=("ratio", lambda r: int(((r > DETECT_RATIO / 1.5) & (r < DETECT_RATIO * 1.5)).sum()))).reset_index()
MARGINS_PATH = write_table(MARGINS, "decision_margins.csv")
display(MARGINS[MARGINS["package"] == MARGINS["package"].iloc[0]].sort_values("ratio_median", ascending=False) if len(MARGINS) else MARGINS)
print(f"[MARGINS] decisions={len(decided)} near_threshold={int(MARGINS['near_threshold'].sum()) if len(MARGINS) else 0} window={DETECT_RATIO / 1.5:.1f}x-{DETECT_RATIO * 1.5:.1f}x table={MARGINS_PATH.name}")
# a class is claimed of a package only on every decidable frame it appears in; a mixed class is reported and not claimed
claiming = report.start("CLASS CLAIMS", decisions=len(decided), min_frames=CLAIM_MIN_FRAMES, predicted=",".join(PREDICTED_CLASSES) or "none")
claim_rows = []
for (package, cls), rows in report.track(claiming, decided.groupby(["package", "class"]), total=decided.groupby(["package", "class"]).ngroups):
    n, differing = len(rows), int(rows["composition_differs"].sum())
    claim = "too_few_frames" if n < CLAIM_MIN_FRAMES else "differs_in_every_frame" if differing == n else "differs_in_no_frame" if differing == 0 else "differs_in_some_frames"
    claim_rows.append({"package": package, "class": cls, "decidable_frames": n, "differing_frames": differing, "ratio_min": float(rows["ratio"].min()), "ratio_median": float(rows["ratio"].median()), "ratio_max": float(rows["ratio"].max()), "levels_min": float(rows["upstream_root"].min() * 255.0), "levels_median": float(rows["upstream_root"].median() * 255.0), "levels_max": float(rows["upstream_root"].max() * 255.0), "claim": claim, "predicted": cls in PREDICTED_CLASSES})
CLAIMS = pd.DataFrame(claim_rows, columns=["package", "class", "decidable_frames", "differing_frames", "ratio_min", "ratio_median", "ratio_max", "levels_min", "levels_median", "levels_max", "claim", "predicted"])
CLAIMS_PATH = write_table(CLAIMS, "class_claims.csv")
CLAIMED = CLAIMS[CLAIMS["claim"] == "differs_in_every_frame"]
PREDICTION = pd.DataFrame([{"package": package, "predicted_and_claimed": int((g["predicted"] & (g["claim"] == "differs_in_every_frame")).sum()), "predicted": int(g["predicted"].sum()), "claimed_not_predicted": ",".join(sorted(g.loc[~g["predicted"] & (g["claim"] == "differs_in_every_frame"), "class"]))} for package, g in CLAIMS.groupby("package")], columns=["package", "predicted_and_claimed", "predicted", "claimed_not_predicted"])
PREDICTION_PATH = write_table(PREDICTION, "class_prediction.csv")
display(CLAIMS.sort_values(["package", "ratio_min"], ascending=[True, False]))
display(PREDICTION)
claiming.done("MEASURED", claims=len(CLAIMS), claimed=len(CLAIMED), by_claim=CLAIMS["claim"].value_counts().to_dict() if len(CLAIMS) else {}, tables=f"{CLAIMS_PATH.name},{PREDICTION_PATH.name}")
display(VERDICTS)
print(f"[VERDICTS] packages={len(VERDICTS)} {VERDICTS['verdict'].value_counts().to_dict()} frames_compared={int(VERDICTS['frames_compared'].sum())} frames_describing={int(VERDICTS['frames_describing'].sum())} table={VERDICTS_PATH.name}")

# %% [markdown]
# #### 6.2.1 Knock-In, Nearest Render & Null
#
# Four checks on the verdict, none of which decides it. The switched root, loaded in its default preset and switched at render time, is scored against the root that opened in the preset: what it shows is the cost of switching, which the root arms no longer carry. The knock-in copy carries the layers the upstream stage lacked: where it matches the root, those layers are the whole difference. It is launched more than once, so a residual both launches share can be told from one a single launch happened to land on. Each shipped frame is asked which render of today it sits nearer, the upstream stage or the root, wherever the two differ by at least the nearest-render minimum. Each repeat is scored against the root exactly as an upstream arm is, with the other repeats as its floor: anything it flags is a false positive of the rule.

# %%
# score the knock-in copy, place each shipped frame between the two renders, and measure the rule's false positives
controls = report.start("CONTROLS", decisions=len(decided), nearest_min_levels=NEAREST_MIN_LEVELS, repeats=REPEATS)
knock = decided[decided["knockin_root"].notna()].copy() if "knockin_root" in decided else decided.iloc[0:0].copy()
for column, flag in (("knockin_root", "knockin_differs"), ("knockin2_root", "knockin2_differs"), ("knockin_pair", "pair_differs")):
    knock[flag] = (knock[column] > DETECT_RATIO * knock["floor"]) if column in knock else False
knock_cols = ["package", "frames", "frames_matching_root", "class_rows", "class_rows_differing", "second_launch_rows_differing", "rows_differing_in_both", "launches_differing_from_each_other", "upstream_rows_differing", "knockin_levels_max", "second_launch_levels_max", "between_launches_levels_max", "upstream_levels_max", "differing_classes"]
KNOCK_VERDICT = pd.DataFrame([{"package": package, "frames": g.groupby(["preset", "view"]).ngroups, "frames_matching_root": int((~g.groupby(["preset", "view"])["knockin_differs"].any()).sum()), "class_rows": len(g), "class_rows_differing": int(g["knockin_differs"].sum()), "second_launch_rows_differing": int(g["knockin2_differs"].sum()), "rows_differing_in_both": int((g["knockin_differs"] & g["knockin2_differs"]).sum()), "launches_differing_from_each_other": int(g["pair_differs"].sum()), "upstream_rows_differing": int(g["composition_differs"].sum()), "knockin_levels_max": float(g["knockin_root"].max() * 255.0), "second_launch_levels_max": float(g["knockin2_root"].max() * 255.0) if "knockin2_root" in g else float("nan"), "between_launches_levels_max": float(g["knockin_pair"].max() * 255.0) if "knockin_pair" in g else float("nan"), "upstream_levels_max": float(g["upstream_root"].max() * 255.0), "differing_classes": ",".join(sorted(set(g.loc[g["knockin_differs"], "class"])))} for package, g in knock.groupby("package")], columns=knock_cols)
KNOCK_VERDICT_PATH = write_table(KNOCK_VERDICT, "knock_in_verdict.csv")
sized = decided[decided["upstream_root"] * 255.0 >= NEAREST_MIN_LEVELS].copy()
sized["nearer_upstream"] = sized["shipped_upstream"] < sized["shipped_root"]
NEAREST = pd.DataFrame([{"package": package, "class": cls, "frames": len(g), "nearer_upstream": int(g["nearer_upstream"].sum()), "nearer_root": int((~g["nearer_upstream"]).sum())} for (package, cls), g in sized.groupby(["package", "class"])], columns=["package", "class", "frames", "nearer_upstream", "nearer_root"])
NEAREST_PATH = write_table(NEAREST, "nearest_render.csv")
null_rows = []
for left in report.track(controls, REPEAT_COLS, total=len(REPEAT_COLS)):
    others = [c for c in REPEAT_COLS if c != left]
    floor = CLASS_DIFF[others].max(axis=1)
    usable = CLASS_DIFF[floor > 0.0].assign(null_floor=floor[floor > 0.0], left_out=left)
    usable = usable.drop_duplicates(["preset", "view", "class", "left_out", left, "null_floor"])
    usable["flagged"] = usable[left] > DETECT_RATIO * usable["null_floor"]
    usable["levels"] = usable[left] * 255.0
    null_rows.append(usable[["package", "preset", "view", "class", "left_out", "flagged", "levels"]])
NULL = pd.concat(null_rows, ignore_index=True) if len(REPEAT_COLS) > 1 else pd.DataFrame(columns=["package", "preset", "view", "class", "left_out", "flagged", "levels"])
null_frames = NULL.groupby(["package", "preset", "view", "left_out"])["flagged"].any() if len(NULL) else pd.Series(dtype=bool)
null_claims = NULL.groupby(["package", "class", "left_out"])["flagged"].agg(["sum", "size"]) if len(NULL) else pd.DataFrame(columns=["sum", "size"])
NULL_SUMMARY = pd.DataFrame([{"class_rows": len(NULL), "class_rows_flagged": int(NULL["flagged"].sum()) if len(NULL) else 0, "frames": len(null_frames), "frames_flagged": int(null_frames.sum()) if len(null_frames) else 0, "class_claims_possible": int((null_claims["size"] >= CLAIM_MIN_FRAMES).sum()) if len(null_claims) else 0, "class_claims_made": int(((null_claims["sum"] == null_claims["size"]) & (null_claims["size"] >= CLAIM_MIN_FRAMES)).sum()) if len(null_claims) else 0, "largest_null_levels": float(NULL["levels"].max()) if len(NULL) else float("nan")}])
NULL_PATH = write_table(NULL_SUMMARY, "null_control.csv")
switch = CLASS_DIFF[(~CLASS_DIFF["zero_floor"]) & CLASS_DIFF["switched_root"].notna()].drop_duplicates(["preset", "view", "class", "switched_root", "floor"]) if "switched_root" in CLASS_DIFF else CLASS_DIFF.iloc[0:0]
switch = switch.merge(SCOPE[["package", "composition"]], on="package").assign(composition=lambda d: d["composition"].str.slice(0, 12)).merge(OPENED[["composition", "preset", "root_default_preset", "switch_needed"]], on=["composition", "preset"])
SWITCH = pd.DataFrame([{"composition": c, "preset": preset, "switch_needed": bool(needed), "class_rows": len(g), "class_rows_flagged": int((g["switched_root"] > DETECT_RATIO * g["floor"]).sum()), "frames": g["view"].nunique(), "frames_flagged": int(g.assign(f=g["switched_root"] > DETECT_RATIO * g["floor"]).groupby("view")["f"].any().sum()), "levels_max": float(g["switched_root"].max() * 255.0), "levels_median": float(g["switched_root"].median() * 255.0), "floor_levels_max": float(g["floor"].max() * 255.0)} for (c, preset, needed), g in switch.groupby(["composition", "preset", "switch_needed"])], columns=["composition", "preset", "switch_needed", "class_rows", "class_rows_flagged", "frames", "frames_flagged", "levels_max", "levels_median", "floor_levels_max"])
SWITCH_PATH = write_table(SWITCH, "switch_effect.csv")
display(SWITCH)
display(KNOCK_VERDICT)
display(NEAREST)
display(NULL_SUMMARY)
controls.done("MEASURED", knock_in_packages=len(KNOCK_VERDICT), knock_in_frames_matching=int(KNOCK_VERDICT["frames_matching_root"].sum()) if len(KNOCK_VERDICT) else 0, knock_in_frames=int(KNOCK_VERDICT["frames"].sum()) if len(KNOCK_VERDICT) else 0, nearest_rows=int(NEAREST["frames"].sum()) if len(NEAREST) else 0, nearer_upstream=int(NEAREST["nearer_upstream"].sum()) if len(NEAREST) else 0, null_rows_flagged=int(NULL_SUMMARY["class_rows_flagged"].iloc[0]), null_claims_made=int(NULL_SUMMARY["class_claims_made"].iloc[0]), switch_rows_flagged=int(SWITCH["class_rows_flagged"].sum()) if len(SWITCH) else 0, tables=f"{KNOCK_VERDICT_PATH.name},{NEAREST_PATH.name},{NULL_PATH.name},{SWITCH_PATH.name}")

# %% [markdown]
# ### 6.3 Pipeline Drift & Attribution
#
# Per class, the median over frames of each difference as a multiple of its floor. Upstream against root is the composition; shipped against the same composition rendered today is how far the rendering pipeline has moved since the frames were made, which no verdict here reads but which decides whether archived frames can be compared with fresh renders at all.

# %%
# compare the composition part and the pipeline drift per class
decidable = CLASS_DIFF[~CLASS_DIFF["zero_floor"]].copy()
decidable["drift"] = np.where(decidable["upstream_arm"] != "", decidable.get("shipped_upstream", np.nan), decidable["shipped_root"])
measures = [c for c in ("shipped_root", "upstream_root", "drift") if c in decidable]
attributing = report.start("ATTRIBUTION", rows=len(decidable), measures=",".join(measures))
for c in report.track(attributing, measures, total=len(measures)):
    decidable[f"{c}_x_floor"] = decidable[c] / decidable["floor"]
attributing.done("MEASURED", measures=len(measures))
ATTRIBUTION = decidable.groupby(["package", "preset", "class"]).agg(frames=("view", "nunique"), pixels=("pixels", "sum"), floor_spread=("floor_spread", "median"), **{f"{c}_x_floor": (f"{c}_x_floor", "median") for c in ("shipped_root", "upstream_root", "drift") if f"{c}_x_floor" in decidable}).reset_index()
ATTRIBUTION_PATH = write_table(ATTRIBUTION, "attribution.csv")
DRIFT = ATTRIBUTION.groupby("package").agg(classes=("class", "nunique"), drift_median_x_floor=("drift_x_floor", "median"), drift_max_x_floor=("drift_x_floor", "max")).reset_index()
DRIFT_PATH = write_table(DRIFT, "pipeline_drift.csv")
display(ATTRIBUTION.sort_values("drift_x_floor", ascending=False).head(30))
display(DRIFT)
print(f"[ATTRIBUTION] rows={len(ATTRIBUTION)} packages={ATTRIBUTION['package'].nunique()} drift_median_x_floor={DRIFT['drift_median_x_floor'].median():.1f} excluded_zero_floor_rows={int(CLASS_DIFF['zero_floor'].sum())} tables={ATTRIBUTION_PATH.name},{DRIFT_PATH.name}")

# ### 6.4 Frozen G1-18 Cross-Check
#
# Where a package's root is the root the published golden set was rendered from, its shipped frames of the golden preset are checked by the frozen regression instrument with its preregistered thresholds.

# %%
# run the frozen regression check where the golden set shares the package's root
golden_stage = Path(json.loads(next((GOLDEN_SET / "golden").glob("*.sidecar.json")).read_text(encoding="utf-8"))["stage"])
if not golden_stage.is_file():
    raise RuntimeError(f"the golden set names a stage no member can read: {golden_stage}")
# a root's bytes do not fix what it composes, so eligibility is the composition of the package the golden set rendered
GOLDEN_ROOT_SHA = regate.composition_identity(golden_stage.parent)
cross_rows = []
eligible = SCOPE[(SCOPE["composition"] == GOLDEN_ROOT_SHA) & SCOPE["path"].map(lambda p: (Path(p) / "validation_renders" / GOLDEN_PRESET).is_dir())]
stage = report.start("G1-18 CROSS-CHECK", golden_composition=GOLDEN_ROOT_SHA[:12], packages=len(eligible))
for pkg in report.track(stage, eligible.itertuples(), total=len(eligible)):
    out = RUN.dir("reports") / f"g1_18_{pkg.deliverable}_{pkg.version.lstrip('.')[:40]}"
    rep = regression_check.check(GOLDEN_SET / "golden", GOLDEN_SET / "repeat", Path(pkg.path) / "validation_renders" / GOLDEN_PRESET, GOLDEN_SET / "golden_thresholds_v2.json", GOLDEN_SET / "expected_changes_v1.yaml", None, out, embed=True)
    cross_rows.append({"package": pkg.package, "views": rep["views"], "failed_views": rep["failed_views"], "verdicts": json.dumps(rep["verdicts"]), "embedding_checked": rep["embedding_checked"], "report": str(out / "check_report.json")})
CROSS = pd.DataFrame(cross_rows)
if bool((SCOPE["composition"] == GOLDEN_ROOT_SHA).any()) and CROSS.empty:
    raise RuntimeError(f"the golden set was rendered from an in-scope composition {GOLDEN_ROOT_SHA[:12]} and no package was cross-checked")
CROSS_PATH = write_table(CROSS, "g1_18_cross_check.csv")
display(CROSS)
stage.done("MEASURED", packages=len(CROSS), failed_views=int(CROSS["failed_views"].sum()) if len(CROSS) else 0, table=CROSS_PATH.name)

# %% [markdown]
# #### 6.4.1 The Same Check Without Pipeline Drift
#
# The cross-check above compares frames made in September with a golden set made later, so it cannot separate composition from pipeline drift. Here the frozen instrument and its preregistered thresholds are applied inside this run: the root rendered today is the reference and one repeat its floor, and the candidates are a second repeat, which must pass, the upstream stage, and the knock-in copy.

# %%
# apply the frozen regression check to this run's own arms on the golden preset
free_rows = []
bases = [RUN.dir("renders") / c[:8] / GOLDEN_PRESET for c in sorted({c for (c, p) in VIEWSETS if p == GOLDEN_PRESET}) if any(q.name.startswith("upstream_") for q in (RUN.dir("renders") / c[:8] / GOLDEN_PRESET).iterdir())] if REPEATS >= 2 else []
stage = report.start("DRIFT-FREE CHECK", compositions=len(bases), preset=GOLDEN_PRESET)
for base in report.track(stage, bases, total=len(bases)):
    candidates = [("null_repeat", base / "repeat_2")] + [(q.name.split("_")[0], q) for q in sorted(base.iterdir()) if q.name.startswith(("upstream_", "knockin", "switched"))]
    for role, candidate in candidates:
        out = RUN.dir("reports") / f"drift_free_{base.parent.name}_{candidate.name}"
        rep = regression_check.check(base / "root", base / "repeat_1", candidate, GOLDEN_SET / "golden_thresholds_v2.json", GOLDEN_SET / "expected_changes_v1.yaml", None, out, embed=True)
        free_rows.append({"composition": base.parent.name, "candidate": role, "arm": candidate.name, "views": rep["views"], "failed_views": rep["failed_views"], "verdicts": json.dumps(rep["verdicts"]), "report": str(out / "check_report.json")})
DRIFT_FREE = pd.DataFrame(free_rows, columns=["composition", "candidate", "arm", "views", "failed_views", "verdicts", "report"])
DRIFT_FREE_PATH = write_table(DRIFT_FREE, "drift_free_check.csv")
display(DRIFT_FREE.drop(columns=["report"]))
stage.done("MEASURED", checks=len(DRIFT_FREE), null_failed_views=int(DRIFT_FREE.loc[DRIFT_FREE["candidate"] == "null_repeat", "failed_views"].sum()) if len(DRIFT_FREE) else 0, upstream_failed_views=int(DRIFT_FREE.loc[DRIFT_FREE["candidate"] == "upstream", "failed_views"].sum()) if len(DRIFT_FREE) else 0, knockin_failed_views=int(DRIFT_FREE.loc[DRIFT_FREE["candidate"] == "knockin", "failed_views"].sum()) if len(DRIFT_FREE) else 0, table=DRIFT_FREE_PATH.name)

# %% [markdown]
# ### 6.5 Where The Frames Differ
#
# Per package and preset, each class's median difference as a multiple of its floor, for the composition and for the pipeline drift, on a log axis.

# %%
# plot the per-class multiples of the floor and publish the figure with its numbers
panels = ATTRIBUTION.groupby(["package", "preset"])
print(f"[FIGURE start] panels={len(panels)} series={','.join(c for c in ATTRIBUTION.columns if c.endswith('_x_floor'))} detect_ratio={DETECT_RATIO}")
fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.2 * max(1, len(panels))), squeeze=False)
for axis, ((package, preset), frame) in zip(axes[:, 0], panels):
    frame = frame.sort_values("drift_x_floor", ascending=False)
    x = np.arange(len(frame))
    cols = [c for c in frame.columns if c.endswith("_x_floor")]
    width = 0.8 / max(1, len(cols))
    for i, c in enumerate(cols):
        axis.bar(x + i * width, frame[c], width, label=c.replace("_x_floor", ""))
    axis.axhline(DETECT_RATIO, linestyle="--", linewidth=1, color="black", label=f"detection ratio {DETECT_RATIO}")
    axis.set_yscale("log")
    axis.set_xticks(x + width * (len(cols) - 1) / 2)
    axis.set_xticklabels(frame["class"], rotation=40, ha="right", fontsize=8)
    axis.set_ylabel("multiple of floor")
    axis.set_title(f"{package}  {preset}", fontsize=9)
    axis.legend(fontsize=7)
fig.tight_layout()
FIGURE_CLASSES = figures.publish(fig, RUN.dir("figures") / "class_multiples.png", subject="per-class difference as a multiple of the floor: shipped against today's root, upstream against today's root (composition) and shipped against the same composition today (pipeline drift)", sidecar={"rows": ATTRIBUTION.to_dict(orient="records"), "detect_ratio": DETECT_RATIO})
print(f"[FIGURE] panels={len(panels)} path={FIGURE_CLASSES}")

# %% [markdown]
# ## 7. Impact
#
# ### 7.1 Files That Cite The Frames
#
# Every text file under the impact roots that names the validation renders of a package whose frames do not describe it or cannot be checked. A hit is definite; an absence is a search result, not proof that nothing consumed the frames.

# %%
# search the impact roots for citations of non-matching packages' frames
SAMPLER.set_phase("impact")
flagged = VERDICTS[VERDICTS["verdict"] != "describes"].merge(SCOPE[["package", "deliverable", "version", "location", "path"]], on=["package", "location"])
patterns = {}
for pkg in flagged.itertuples():
    keys = [f"{pkg.deliverable}/versions/{pkg.version}/validation_renders", f"{pkg.deliverable}_{pkg.version}/validation_renders"] if pkg.location == "published" else [f"{pkg.path}/validation_renders", f"publish/{pkg.version}/validation_renders"]
    patterns[pkg.package] = (keys, Path(pkg.path))
impact_rows, scanned, unreadable = [], 0, 0
all_keys = sorted({k for keys, _ in patterns.values() for k in keys})
stage = report.start("IMPACT", roots=",".join(str(r) for r in IMPACT_ROOTS), suffixes=",".join(IMPACT_SUFFIXES), packages=len(patterns), keys=len(all_keys))
for root in report.track(stage, IMPACT_ROOTS, total=len(IMPACT_ROOTS)):
    if not root.is_dir():
        raise RuntimeError(f"impact root {root} is not a directory")
    includes = [f"--include=*{s}" for s in IMPACT_SUFFIXES]
    counted = subprocess.run(["find", str(root), "-type", "f", "(", *[a for s in IMPACT_SUFFIXES for a in ("-name", f"*{s}", "-o")][:-1], ")"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    scanned += len(counted.stdout.splitlines())
    # grep reads every matching file once for every key; a file it cannot read is counted, never silently skipped
    found = subprocess.run(["grep", "-rlF", *includes, *[a for k in all_keys for a in ("-e", k)], str(root)], capture_output=True, text=True, stdin=subprocess.DEVNULL) if all_keys else None
    # a folder neither tool may enter is counted once, from the search itself; any other complaint from either tool stops the run
    errors = [line for line in (found.stderr if found else "").splitlines() if line.strip()]
    denied = [line for line in errors if "Permission denied" in line]
    other = [line for line in errors if "Permission denied" not in line] + [line for line in counted.stderr.splitlines() if line.strip() and "Permission denied" not in line]
    unreadable += len(denied)
    if other or (found is not None and found.returncode not in (0, 1, 2)):
        raise RuntimeError(f"the impact search failed under {root}: rc={found.returncode if found else None} {other[-3:]}")
    hits_here = 0
    hit_files = found.stdout.splitlines() if found else []
    # which package each hit file cites is asked of grep again, file by file in a stream; the hit files run to gigabytes and are never read into memory
    for package, (keys, own) in patterns.items():
        theirs = [f for f in hit_files if own not in Path(f).parents]
        for at in range(0, len(theirs), IMPACT_ARG_CHUNK):
            cited = subprocess.run(["grep", "-lF", *[a for k in keys for a in ("-e", k)], "--", *theirs[at : at + IMPACT_ARG_CHUNK]], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if cited.returncode not in (0, 1):
                raise RuntimeError(f"assigning citations of {package} failed under {root}: rc={cited.returncode} {cited.stderr.strip()[-300:]}")
            for path in cited.stdout.splitlines():
                first = subprocess.run(["grep", "-oF", "-m", "1", *[a for k in keys for a in ("-e", k)], "--", path], capture_output=True, text=True, stdin=subprocess.DEVNULL)
                impact_rows.append({"package": package, "root": str(root), "file": path, "pattern": first.stdout.splitlines()[0] if first.stdout else keys[0]})
                hits_here += 1
    stage.step(root=str(root), files=len(counted.stdout.splitlines()), citations=hits_here, unreadable=len(denied))
IMPACT = pd.DataFrame(impact_rows, columns=["package", "root", "file", "pattern"]).drop_duplicates(["package", "file"])
IMPACT_PATH = write_table(IMPACT, "impact.csv")
display(IMPACT.groupby(["package", "root"]).size().rename("citing_files").reset_index() if len(IMPACT) else pd.DataFrame([{"package": p, "citing_files": 0} for p in patterns]))
stage.done("MEASURED", files_scanned=scanned, unreadable=unreadable, packages=len(patterns), citations=len(IMPACT), table=IMPACT_PATH.name)

# %% [markdown]
# ## 8. Acceptance & Close-Out
#
# ### 8.1 Acceptance Sheet
#
# OI-02's done-when and the protocol's controls, each decided by a measurement above.

# %%
# record every acceptance criterion against its measurement
# a sealed package never became published when no published version anywhere carries its root's bytes
PUBLISHED_ROOT_SHAS = {regate.sha256_file(r) for r in ASSETS_ROOT.glob("*/versions/*/*.usda")}
superseded = []
checking = report.start("SUPERSEDED", flagged=len(flagged), published_roots=len(PUBLISHED_ROOT_SHAS))
for pkg in report.track(checking, flagged.itertuples(), total=len(flagged)):
    if pkg.location == "published":
        superseded.append((ASSETS_ROOT / pkg.deliverable / "current").resolve().name != pkg.version)
    else:
        superseded.append(SCOPE.loc[SCOPE["package"] == pkg.package, "composition"].iloc[0] not in PUBLISHED_ROOT_SHAS)
checking.done("MEASURED", superseded=sum(superseded), flagged=len(flagged))
# the upstream arm lacks a layer its root composes, so the composition comparison must see it, or it is blind
upstream_detected = bool((compared["composition_differs"]).any()) if len(compared) else None
# a package rendered from its own root is the natural control for the verdict: it must not be called non-describing
own_root_controls = VERDICTS[VERDICTS["basis"].str.startswith("rendered_from_own_root")]
by_bytes = int(VERDICTS["basis"].str.startswith("rendered_from_own_root_by_bytes").sum())
ACCEPT.record("OI02-01", "Every package, published or staged for publication, whose certifying attempt sits at a pre-fix commit is listed as a candidate and placed by what its frames were rendered from, and the post-fix control classifies as post-fix with every frame naming its own root", passed=len(SCOPE) > 0 and bool((control_frames["provenance"] == "package_root").all()), measured=f"candidates={len(SCOPE)} published={int((SCOPE['location'] == 'published').sum())} sealed={int((SCOPE['location'] == 'sealed').sum())} rendered_from_upstream_stage={int((VERDICTS['basis'] == 'upstream_rendered_today').sum())} rendered_from_own_root_by_bytes={by_bytes} rendered_from_own_root_by_name={int(VERDICTS['basis'].str.startswith('rendered_from_own_root_by_name').sum())} unrenderable={int((VERDICTS['verdict'] == 'unrenderable').sum())} control_frames_root={len(control_frames)}", evidence=str(PACKAGES_PATH))
ACCEPT.record("OI02-02", "Every in-scope package is intact: every manifest row hashes to its recorded sha256", passed=bool(FIXITY["intact"].all()), measured=f"packages={len(FIXITY)} rows={int(FIXITY['rows'].sum())} missing={int(FIXITY['missing'].sum())} mismatched={int(FIXITY['mismatched'].sum())}", evidence=str(FIXITY_PATH))
ACCEPT.record("OI02-03", "Every in-scope package has a verdict on whether its shipped frames describe its own root: by its upstream stage against its root, both rendered today, by provenance and fixity when the frames were rendered from the root, or shown unrenderable from its own bytes", passed=len(VERDICTS) == len(SCOPE) and set(VERDICTS["verdict"]) <= {"describes", "does_not_describe", "unrenderable"}, measured=" ".join(f"{k}={v}" for k, v in VERDICTS["verdict"].value_counts().items()), evidence=str(VERDICTS_PATH))
ACCEPT.record("OI02-04", "Every package that does not match is superseded: a published one is no longer its deliverable's current version, and a sealed one never became a published version", passed=all(superseded), measured=f"flagged={len(flagged)} superseded={sum(superseded)}", evidence=str(VERDICTS_PATH))
ACCEPT.record("OI02-05", "An impact list is produced for every package that does not match, from a search of the impact roots", passed=scanned > 0 and len(patterns) == len(flagged), measured=f"roots={len(IMPACT_ROOTS)} files_scanned={scanned} unreadable={unreadable} packages={len(patterns)} citations={len(IMPACT)} by_root={IMPACT.groupby('root').size().to_dict() if len(IMPACT) else {}}", evidence=str(IMPACT_PATH))
ACCEPT.record("OI02-06", "The controls hold: the layer walk reproduces USD's composition of every complete root, the composition comparison detects the layer the upstream arms are known to lack, and every package rendered from its own root is called describing", passed=bool(ROOTS.loc[ROOTS["complete"], "walk_matches_usd"].all()) and upstream_detected is not False and bool((own_root_controls["verdict"] == "describes").all()), measured=f"walk_matches_usd={int(ROOTS.loc[ROOTS['complete'], 'walk_matches_usd'].sum())}/{int(ROOTS['complete'].sum())} upstream_detected={upstream_detected} own_root_controls_describing={int((own_root_controls['verdict'] == 'describes').sum())}/{len(own_root_controls)}", evidence=str(VERDICTS_PATH))
ACCEPT.record("OI02-07", "Pipeline drift is measured for every package with renderable frames: the shipped frames against the same composition rendered today, as a multiple of the floor", passed=len(DRIFT) > 0 and bool(DRIFT["drift_median_x_floor"].notna().all()), measured=" ".join(f"{r.package.split('@')[-1][:28]}={r.drift_median_x_floor:.1f}x" for r in DRIFT.itertuples()), evidence=str(DRIFT_PATH))
ACCEPT.record("OI02-08", "Every class of every package with an upstream arm has a class claim, made only on every decidable frame the class appears in, and the protocol's prediction is reported confirmed or refuted per package", passed=len(CLAIMS) > 0 and len(PREDICTION) == CLAIMS["package"].nunique() and len(PREDICTED_CLASSES) > 0, measured=" ".join(f"{r.package.split('@')[-1][:28]}={r.predicted_and_claimed}/{r.predicted}+[{r.claimed_not_predicted}]" for r in PREDICTION.itertuples()), evidence=str(CLAIMS_PATH))
with_upstream = compared["package"].nunique() if len(compared) else 0
ACCEPT.record("OI02-09", "Every package whose upstream stage lacks layers of its root has a knock-in arm rendered and scored against the root, and each shipped frame is placed between the two renders", passed=len(KNOCK_VERDICT) == with_upstream and len(NEAREST) > 0, measured=" ".join(f"{r.package.split('@')[-1][:28]}=match {r.frames_matching_root}/{r.frames} max {r.knockin_levels_max:.3f} lv (upstream {r.upstream_levels_max:.1f})" for r in KNOCK_VERDICT.itertuples()) + f" nearer_upstream={int(NEAREST['nearer_upstream'].sum()) if len(NEAREST) else 0}/{int(NEAREST['frames'].sum()) if len(NEAREST) else 0}", evidence=str(KNOCK_VERDICT_PATH))
needed, spared = SWITCH[SWITCH["switch_needed"]], SWITCH[~SWITCH["switch_needed"]]
ACCEPT.record("OI02-11", "Every root arm opens in its preset from a wrapper that composes the packaged root and nothing else, and the effect of switching the preset at render time is measured for every renderable composition and preset", passed=len(OPENED) == len(VIEWSETS) and len(SWITCH) == len(VIEWSETS), measured=f"wrappers={len(OPENED)} switched_presets={len(needed)} max {needed['levels_max'].max() if len(needed) else float('nan'):.3f} lv, flagged rows {int(needed['class_rows_flagged'].sum())}/{int(needed['class_rows'].sum())}; default_presets={len(spared)} max {spared['levels_max'].max() if len(spared) else float('nan'):.3f} lv, flagged rows {int(spared['class_rows_flagged'].sum())}/{int(spared['class_rows'].sum())}", evidence=str(SWITCH_PATH))
null_free = DRIFT_FREE[DRIFT_FREE["candidate"] == "null_repeat"]
free = DRIFT_FREE.pivot_table(index="composition", columns="candidate", values="failed_views", aggfunc="max") if len(DRIFT_FREE) else pd.DataFrame()
separated = len(free) > 0 and {"null_repeat", "upstream"} <= set(free.columns) and bool((free["null_repeat"] < free["upstream"]).all())
ACCEPT.record("OI02-10", "The null controls hold: a repeat scored like an upstream arm yields no class claim, and under the frozen regression check a repeat fails fewer views than the upstream stage in every composition", passed=int(NULL_SUMMARY["class_claims_made"].iloc[0]) == 0 and separated, measured=f"null_class_rows_flagged={int(NULL_SUMMARY['class_rows_flagged'].iloc[0])}/{int(NULL_SUMMARY['class_rows'].iloc[0])} null_frames_flagged={int(NULL_SUMMARY['frames_flagged'].iloc[0])}/{int(NULL_SUMMARY['frames'].iloc[0])} null_claims={int(NULL_SUMMARY['class_claims_made'].iloc[0])}/{int(NULL_SUMMARY['class_claims_possible'].iloc[0])} frozen_failed_views_by_composition={free.to_dict('index') if len(free) else {}}", evidence=str(NULL_PATH))
display(ACCEPT.frame())
ACCEPT_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} sheet={ACCEPT_PATH}")

# %% [markdown]
# ### 8.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across every phase.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this run", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES)), "peak_gpu_mib": round(SAMPLER.peak_gpu_mib(), 1)})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 8.3 Close-Out
#
# The headline numbers and the artifact paths a restart or a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {
    **RUN.identity(),
    "attempt": ATTEMPT["attempt_id"],
    "protocol_sha256": ATTEMPT["protocol_sha256"],
    "fix_commit": FIX_COMMIT,
    "gate_runs": len(GATE_RUNS),
    "gate_runs_pre_fix": int((~GATE_RUNS["render_half"]).sum()),
    "packages_in_scope": len(SCOPE),
    "verdicts": VERDICTS["verdict"].value_counts().to_dict(),
    "frames_compared": int(VERDICTS["frames_compared"].sum()),
    "frames_describing": int(VERDICTS["frames_describing"].sum()),
    "repeats": REPEATS,
    "class_claims": CLAIMS["claim"].value_counts().to_dict() if len(CLAIMS) else {},
    "verdict_bases": VERDICTS["basis"].value_counts().to_dict(),
    "knock_in_frames_matching_root": int(KNOCK_VERDICT["frames_matching_root"].sum()) if len(KNOCK_VERDICT) else 0,
    "knock_in_frames": int(KNOCK_VERDICT["frames"].sum()) if len(KNOCK_VERDICT) else 0,
    "impact_files_unreadable": unreadable,
    "switch_effect_levels_max": float(SWITCH.loc[SWITCH["switch_needed"], "levels_max"].max()) if len(SWITCH) and SWITCH["switch_needed"].any() else None,
    "pipeline_drift_median_x_floor": {r.package: round(float(r.drift_median_x_floor), 2) for r in DRIFT.itertuples()},
    "captures": len(RESULTS),
    "captures_rendered": int((CAPTURE_TABLE["status"] != "CACHED").sum()) if len(CAPTURE_TABLE) else 0,
    "citations": len(IMPACT),
    "acceptance_green": ACCEPT.green,
    "acceptance_counts": ACCEPT.counts,
    "device_uuid": GRANTED.device_uuids[0],
    "peak_gpu_mib_sampled": round(SAMPLER.peak_gpu_mib(), 1),
    "elapsed_s": round(ELAPSED_S, 1),
}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE artifacts] drift={DRIFT_PATH} inventory={PACKAGES_PATH} gate_runs={GATE_RUNS_PATH} fixity={FIXITY_PATH} roots={ROOTS_PATH} composition={COMPOSITION_PATH} captures={CAPTURE_PATH} class_diff={CLASS_DIFF_PATH} verdicts={VERDICTS_PATH} attribution={ATTRIBUTION_PATH} cross_check={CROSS_PATH} impact={IMPACT_PATH} renders={RUN.dir('renders')}")
print(f"[{EXPERIMENT} done] green={ACCEPT.green} in_scope={len(SCOPE)} verdicts={SUMMARY['verdicts']} frames_describing={SUMMARY['frames_describing']}/{SUMMARY['frames_compared']} citations={len(IMPACT)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
