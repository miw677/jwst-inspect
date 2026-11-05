# %% [markdown]
# # Telescope Package Handoff V1
#
# Reuse and reproduction study, experiment `telescope_package_handoff_v1`, task cards G1-07 and G1-25, with receipts in the G1-29 format. This run hands the published JWST v1.1 and Roman v0.1 packages, the flight stages, the target-swap benchmark and the inspector package to the consuming groups. It carries evidence that every file matches its manifest and that every stage loads the way a consumer loads it inside the pinned container. Protocol `research/studies/reuse_reproduction/protocols/telescope_package_handoff_v1.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Package Identity & Fixity](#3-package-identity--fixity)
# - [4. Receiving Loads](#4-receiving-loads)
# - [5. Contract Checks](#5-contract-checks)
# - [6. Receipts](#6-receipts)
# - [7. Acceptance & Close-Out](#7-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness.

# %%
# imports
import csv  # package manifests
import hashlib  # file digests for the fixity walk
import json  # publication records, receipts and reports
import os  # environment knobs and attempt binding
import platform  # runtime identity
import sys  # interpreter identity
import time  # wall-clock per phase
from concurrent.futures import ThreadPoolExecutor  # concurrent file hashing
from functools import partial  # bind each package to the row check
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import pandas as pd  # tables
from IPython.display import display  # dataframe display
from pxr import Sdf, Usd, UsdShade  # the dependency case layers over a published stage

import dtlib  # package root
from dtlib import acceptance, allocation, config, container, figures, perf, renderstage, report, run, telemetry  # harness
from dtlib import handoff as handoff_rules  # stage checks and receipt results
from programs import receiving_load  # the loader, run on the host for the fixture self-test

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "telescope_package_handoff_v1"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The receiving load runs as a container step inside this allocation, on the granted device, because a consumer composes these stages in the same container image.

# %%
# read the granted allocation
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, devices=len(GRANTED.device_uuids))

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to its allocated attempt and seeds every library from the project seed.

# %%
# bind the run to its allocated attempt
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
if ATTEMPT["experiment"] != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT['attempt_id']} was allocated for {ATTEMPT['experiment']}, not {EXPERIMENT}")
WORKSPACE = ATTEMPT_ROOT / "outputs"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SEEDED = run.seed_everything()
GIT = run.git_identity(TEAM_ROOT)
report.defined("ATTEMPT", attempt=ATTEMPT["attempt_id"], protocol_sha256=ATTEMPT["protocol_sha256"][:16], seed=run.PROJECT_SEED, code_commit=GIT["commit"][:12], worktree=GIT["state"])

# %% [markdown]
# ### 1.4 Telemetry
#
# Compute sampling runs from here to the close-out cell.

# %%
# start the compute sampler
SAMPLER = telemetry.Sampler(interval_s=float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5")), device_uuid=GRANTED.device_uuids[0] if GRANTED.device_uuids else "").start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid or 'host only'}")

# %% [markdown]
# ## 2. Parameters
#
# Every tunable, resolved from the common layer and this experiment's layer, then frozen.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
PACKAGES = handoff_rules.pairs(K("HANDOFF_PACKAGES", "", config.as_str_list))
STAGES = handoff_rules.pairs(K("HANDOFF_STAGES", "", config.as_str_list))
LABEL_SETS = handoff_rules.pairs(K("HANDOFF_LABEL_SETS", "", config.as_str_list))
LABEL_SOURCE = handoff_rules.pairs(K("HANDOFF_STAGE_LABEL_SOURCE", "", config.as_str_list))
NATIVE_MODULES = set(K("HANDOFF_NATIVE_MODULES", "OmniPBR.mdl,OmniPBR_ClearCoat.mdl,OmniSurface.mdl", config.as_str_list))
ALLOWED_ROOTS = tuple(root.rstrip("/") for root in K("HANDOFF_ALLOWED_ROOTS", "/data/shared/assets,/data/shared/raw", config.as_str_list))
NATIVE_ROOTS = tuple(root.rstrip("/") for root in K("HANDOFF_NATIVE_ROOTS", "/isaac-sim", config.as_str_list))
CONSUMER_MOUNTS = tuple(Path(root) for root in K("HANDOFF_CONSUMER_MOUNTS", "/data/shared", config.as_str_list))
HANDOFF_IDS = K("HANDOFF_IDS", "", config.as_str_list)
HANDOFF_RECIPIENTS = handoff_rules.pairs(K("HANDOFF_RECIPIENTS", "", config.as_str_list))
HANDOFF_DUE = handoff_rules.pairs(K("HANDOFF_DUE", "", config.as_str_list))
HANDOFF_PACKAGE_SETS = handoff_rules.pairs(K("HANDOFF_PACKAGE_SETS", "", config.as_str_list))
HANDOFF_FOLLOW_UP = handoff_rules.pairs(K("HANDOFF_FOLLOW_UP", "", config.as_str_list))
MANIFEST_SELF = set(K("HANDOFF_MANIFEST_SELF", "asset_manifest.csv,PUBLICATION_MANIFEST.csv,PUBLICATION.json", config.as_str_list))
HASH_WORKERS = K("HANDOFF_HASH_WORKERS", 8, int, units="workers")
TIMEOUT_S = K("HANDOFF_TIMEOUT_S", 3600.0, float, units="s")
CONTRACT_UP_AXIS = K("CONTRACT_UP_AXIS", "Z")
CONTRACT_METERS_PER_UNIT = K("CONTRACT_METERS_PER_UNIT", 1.0, float, units="m/unit")
CONTRACT_DEFAULT_PRIM = K("CONTRACT_DEFAULT_PRIM", "World")
DEPENDENCY_CASE_STAGE = K("HANDOFF_DEPENDENCY_CASE_STAGE", "inspector_microsat_v2/inspector_microsat_v2.usd")
DEPENDENCY_CASES = handoff_rules.pairs(K("HANDOFF_DEPENDENCY_CASES", "", config.as_str_list))
DEPENDENCY_EXPECT = handoff_rules.pairs(K("HANDOFF_DEPENDENCY_CASE_EXPECT", "", config.as_str_list))
CONFIG_HASH = K.freeze()
# every handoff names its recipients, due date and packages, and every package it names is one this run verifies
HANDOFFS = [{"handoff": hid, "task_card": hid, "recipients": HANDOFF_RECIPIENTS[hid].split("|"), "due": HANDOFF_DUE[hid], "packages": HANDOFF_PACKAGE_SETS[hid].split("|")} for hid in HANDOFF_IDS]
unknown = sorted({p for card in HANDOFFS for p in card["packages"]} - set(PACKAGES))
if unknown:
    raise ValueError(f"handoffs name packages this run does not verify: {unknown}")
display(pd.DataFrame(K.rows()))
print(f"[PARAMS frozen] run_mode={RUN_MODE} config_sha256={CONFIG_HASH[:16]} packages={len(PACKAGES)} stages={len(STAGES)} handoffs={len(HANDOFFS)} allowed_roots={','.join(ALLOWED_ROOTS)} consumer_mounts={','.join(map(str, CONSUMER_MOUNTS))} hash_workers={HASH_WORKERS}")

# %% [markdown]
# ### 2.1 Run Identity
#
# The run opens its own directory so every report and receipt registers against one run id.

# %%
# open the run
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("receipts",), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
display(pd.DataFrame([RUN.identity()]).T.rename(columns={0: "value"}))
print(f"[RUN open] run_id={RUN.run_id} root={RUN.root} job={os.environ.get('SLURM_JOB_ID', 'absent')}")

# %% [markdown]
# ## 3. Package Identity & Fixity
#
# ### 3.1 Publication Records
#
# Each package's publication record, where it has one. A package republished in place under the same name carries the later record, so the record, not the name, identifies what a consumer receives.

# %%
# read every publication record
SAMPLER.set_phase("identity")
identity_rows = []
for name, root in PACKAGES.items():
    publication = Path(root) / "PUBLICATION.json"
    record = json.loads(publication.read_text(encoding="utf-8")) if publication.is_file() else {}
    identity_rows.append({"package": name, "root": root, "request_id": record.get("request_id", "none: published before the asset-publication record existed"), "published_utc": record.get("published_utc", ""), "files_declared": record.get("files", ""), "manifest_sha256": record.get("manifest_sha256", "")})
IDENTITY = pd.DataFrame(identity_rows)
display(IDENTITY)
print(f"[IDENTITY] packages={len(IDENTITY)} with_publication_record={int((IDENTITY['published_utc'] != '').sum())}")

# %% [markdown]
# ### 3.2 Fixity Walk
#
# Every file each manifest lists is re-hashed and compared on bytes and sha256; files on disk that no manifest row lists are reported.

# %%
# re-hash every listed file and list the files no manifest row names
def file_sha256(path: Path) -> str:
    """Streaming sha256 of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()

def manifest_rows(root: Path) -> tuple[Path, list[dict]]:
    """The package's manifest and its rows, preferring the publication manifest."""
    for name in ("PUBLICATION_MANIFEST.csv", "asset_manifest.csv"):
        path = root / name
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                return path, list(csv.DictReader(handle))
    raise FileNotFoundError(f"{root} carries no package manifest")

def check_listed(name: str, root: Path, row: dict) -> dict:
    """One manifest row against the file on disk, on bytes and sha256."""
    path = root / row["path"]
    if not path.is_file():
        return {"package": name, "path": row["path"], "status": "missing"}
    size_ok = int(row["bytes"]) == path.stat().st_size
    digest_ok = file_sha256(path) == row["sha256"]
    return {"package": name, "path": row["path"], "status": "verified" if size_ok and digest_ok else "mismatch"}

fixity_rows, unlisted_rows, manifest_digests = [], [], {}
stage = report.start("FIXITY", packages=len(PACKAGES), workers=HASH_WORKERS)
for name, root_text in report.track(stage, list(PACKAGES.items()), total=len(PACKAGES)):
    root = Path(root_text)
    manifest_path, rows = manifest_rows(root)
    # the manifest's own digest is the package pointer, including for a package published before the publication record
    manifest_digests[name] = {"manifest_file": manifest_path.name, "manifest_file_sha256": file_sha256(manifest_path)}
    with ThreadPoolExecutor(max_workers=HASH_WORKERS) as pool:
        results = list(pool.map(partial(check_listed, name, root), rows))
    fixity_rows.extend(results)
    listed = {row["path"] for row in rows}
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and rel not in listed:
            unlisted_rows.append({"package": name, "path": rel, "allowed": rel in MANIFEST_SELF})
    stage.step(package=name, manifest=manifest_path.name, listed=len(rows), verified=sum(r["status"] == "verified" for r in results))
FIXITY = pd.DataFrame(fixity_rows)
UNLISTED = pd.DataFrame(unlisted_rows, columns=["package", "path", "allowed"])
FIXITY_SUMMARY = FIXITY.groupby(["package", "status"]).size().unstack(fill_value=0).reset_index()
display(FIXITY_SUMMARY)
display(UNLISTED if len(UNLISTED) else pd.DataFrame([{"unlisted": 0}]))
FIXITY_PATH = RUN.write_text(RUN.dir("reports") / "fixity.csv", FIXITY.to_csv(index=False), role="table")
IDENTITY = IDENTITY.assign(manifest_file=IDENTITY["package"].map(lambda n: manifest_digests[n]["manifest_file"]), manifest_file_sha256=IDENTITY["package"].map(lambda n: manifest_digests[n]["manifest_file_sha256"]))
IDENTITY["record_agrees"] = [(not rec) or rec == computed for rec, computed in zip(IDENTITY["manifest_sha256"], IDENTITY["manifest_file_sha256"], strict=True)]
display(IDENTITY[["package", "manifest_file", "manifest_file_sha256", "manifest_sha256", "record_agrees"]])
stage.done("MEASURED", files=len(FIXITY), verified=int((FIXITY["status"] == "verified").sum()), mismatched=int((FIXITY["status"] == "mismatch").sum()), missing=int((FIXITY["status"] == "missing").sum()), unlisted_disallowed=int((~UNLISTED["allowed"]).sum()) if len(UNLISTED) else 0, table=FIXITY_PATH.name)

# %% [markdown]
# ## 4. Receiving Loads
#
# ### 4.1 Container Step
#
# One container step receives every stage under its consumer mount prim with the container's own USD build. The step sees only the consumer mounts, the clone and the attempt root, the view a consuming group's step has, so a file in a private tree does not resolve for it; and every dependency is classified against the published roots, so a reference outside them is a miss whoever runs the check.

# %%
# run the receiving load inside the pinned container with a consumer's view of the host
SAMPLER.set_phase("receiving_load")
RECEIPT_RAW = RUN.dir("reports") / "receiving_load.json"
STEP_MOUNTS = container.consumer_mounts((*CONSUMER_MOUNTS, TEAM_ROOT, ATTEMPT_ROOT), "receiving_load")
argv = [container.PYTHON, "-m", "programs.receiving_load", "--out", str(RECEIPT_RAW)]
for root in ALLOWED_ROOTS:
    argv += ["--allowed-root", root]
for root in NATIVE_ROOTS:
    argv += ["--native-root", root]
stage = report.start("RECEIVE", stages=len(STAGES), image=str(container.DEFAULT_IMAGE), timeout_s=TIMEOUT_S, allowed_roots=",".join(ALLOWED_ROOTS), data_mounts=",".join(str(src) for src, dst in STEP_MOUNTS if src == dst and src.is_dir()), native_roots=",".join(NATIVE_ROOTS))
for stage_rel, mount in report.track(stage, list(STAGES.items()), total=len(STAGES)):
    package, stage_file = stage_rel.split("/", 1)
    argv += ["--stage", str(Path(PACKAGES[package]) / stage_file), "--mount", mount, "--package-root", PACKAGES[package]]
STEP = container.run_step(argv, log_path=RUN.dir("logs") / "receiving_load.log", mounts=STEP_MOUNTS, timeout_s=TIMEOUT_S, check=False, cache_name="receiving_load")
if STEP.returncode != 0 or not RECEIPT_RAW.is_file():
    raise RuntimeError(f"the receiving load did not complete: returncode={STEP.returncode} log={STEP.log_path}")
RECEIVED_REPORT = json.loads(RECEIPT_RAW.read_text(encoding="utf-8"))
RECEIVED = RECEIVED_REPORT["receipts"]
DEVICE_MEMORY = RECEIVED_REPORT.get("device_memory") or {}
outside_kit = [Path(r["stage"]).name for r in RECEIVED if not r["context"].get("kit_application")]
if outside_kit:
    raise RuntimeError(f"receipts written outside a headless Isaac Sim application are not consumer loads: {outside_kit}")
RUN.register(RECEIPT_RAW, role="report")
IMAGE_IDENTITY = renderstage.image_identity()
CONSUMER_VIEW = {"data_mounts": [str(src) for src, dst in STEP_MOUNTS if src == dst and src.is_dir()], "allowed_roots": list(ALLOWED_ROOTS), "native_roots": list(NATIVE_ROOTS)}
stage.done("MEASURED", stages=len(RECEIVED), elapsed_s=round(STEP.elapsed_s, 1), usd=RECEIVED[0]["context"]["usd_version"] if RECEIVED else "none", image=IMAGE_IDENTITY, out_of_root_sites=sum(len(r["out_of_root_sites"]) for r in RECEIVED), locked_dependencies=sum(len(r["dependency_lock"]) for r in RECEIVED), peak_process_mib=DEVICE_MEMORY.get("peak_process_mib"), memory_attribution=DEVICE_MEMORY.get("attribution", "unmeasured"))

# %% [markdown]
# ### 4.2 What Each Stage Carries
#
# Prims, meshes, materials, layers and assets per stage as the consumer composes it.

# %%
# tabulate the receipts
LOADS = pd.DataFrame([{"stage": Path(r["stage"]).name, "mount": r["mount_prim"], "default_prim": r["default_prim"], "up_axis": r["up_axis"], "meters_per_unit": r["meters_per_unit"], "prims": r["prims"], "meshes": r["meshes"], "materials": r["materials"], "layers": r["layers"], "assets": r["assets"], "unresolved": len(r["unresolved"]), "composition_errors": r["composition_errors"], "out_of_root_sites": len(r["out_of_root_sites"]), "locked_dependencies": len(r["dependency_lock"]), "classes": len(r["semantic_classes"]), "stage_sha256": r["stage_sha256"][:16], "elapsed_s": r["elapsed_s"]} for r in RECEIVED])
display(LOADS)
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.barh(LOADS["stage"], LOADS["prims"], color=figures.ACCENT, label="prims")
ax.barh(LOADS["stage"], LOADS["meshes"], color="#e5c07b", label="meshes")
ax.set_xscale("log")
ax.set_xlabel("count, log scale")
ax.set_title("What each published stage carries under its consumer mount")
ax.legend()
fig.tight_layout()
FIGURE_LOADS = figures.publish(fig, RUN.dir("figures") / "receiving_loads.png", subject="prims and meshes per received stage", sidecar={"loads": LOADS.to_dict(orient="records")})
print(f"[LOADS] stages={len(LOADS)} total_prims={int(LOADS['prims'].sum())} composition_errors={int(LOADS['composition_errors'].sum())} figure={FIGURE_LOADS.name}")

# %% [markdown]
# ## 5. Contract Checks
#
# ### 5.1 Units, Axis, Default Prim, Composition, Dependencies & Published Roots
#
# Inside the container the renderer's module path already resolves every bare renderer module name, so a reference the container step leaves unresolved is a real miss whatever it names, and the renderer-native list applies only to host-side checks. A dependency outside the published roots and the renderer's own install fails whether or not it resolved for this run, because a consumer's job cannot open it. A stage that references a scene package is held to that package's label set.

# %%
# check each stage against the scene contract, the dependency rule, the published-root rule and its label set
check_rows = []
stage = report.start("CHECKS", stages=len(RECEIVED), up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT, default_prim=CONTRACT_DEFAULT_PRIM, allowed_roots=",".join(ALLOWED_ROOTS))
for receipt in report.track(stage, RECEIVED, total=len(RECEIVED)):
    stage_path = Path(receipt["stage"])
    package = next(name for name, root in PACKAGES.items() if str(stage_path).startswith(root))
    label_package = LABEL_SOURCE.get(stage_path.name, package)
    declared = handoff_rules.declared_classes(json.loads((Path(PACKAGES[label_package]) / LABEL_SETS[label_package]).read_text(encoding="utf-8"))) if label_package in LABEL_SETS else None
    # the container resolves renderer modules itself, so nothing it leaves unresolved is exempt
    row = handoff_rules.stage_check(receipt, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT, default_prim=CONTRACT_DEFAULT_PRIM, native_modules=set(), declared=declared)
    check_rows.append({"stage": stage_path.name, "package": package, "stage_sha256": receipt["stage_sha256"], "label_set": f"{label_package}/{LABEL_SETS[label_package]}" if label_package in LABEL_SETS else "none", **row, "passes": handoff_rules.stage_passes(row)})
    stage.step(stage=stage_path.name, passes=check_rows[-1]["passes"], out_of_root_sites=row["out_of_root_sites"], composition_errors=receipt["composition_errors"])
CHECKS = pd.DataFrame(check_rows)
display(CHECKS.drop(columns=["stage_sha256", "out_of_root_targets"]))
CHECKS_PATH = RUN.write_text(RUN.dir("reports") / "checks.csv", CHECKS.to_csv(index=False), role="table")
stage.done("MEASURED", stages=len(CHECKS), passing=int(CHECKS["passes"].sum()), units_axis_ok=int(CHECKS["units_axis_ok"].sum()), default_prim_ok=int(CHECKS["default_prim_ok"].sum()), composition_ok=int(CHECKS["composition_ok"].sum()), dependencies_ok=int(CHECKS["dependencies_ok"].sum()), published_roots_ok=int(CHECKS["published_roots_ok"].sum()), labels_checked=int(CHECKS["labels_ok"].notna().sum()), table=CHECKS_PATH.name)

# %% [markdown]
# ### 5.2 Where A Consumer Loses Geometry
#
# Every reference site outside the published roots, by stage and prim, so the recipients see which components do not load for them.

# %%
# list every out-of-root reference site
SITES = pd.DataFrame([{"stage": Path(r["stage"]).name, **site} for r in RECEIVED for site in r["out_of_root_sites"]], columns=["stage", "layer", "prim", "arc", "target"])
SITES_PATH = RUN.write_text(RUN.dir("reports") / "out_of_root_sites.csv", SITES.to_csv(index=False), role="table")
if len(SITES):
    display(SITES.groupby(["stage", "target"]).size().rename("sites").reset_index())
    display(SITES.assign(component=SITES["prim"].str.split("/").str[:4].str.join("/")).groupby(["stage", "component"]).size().rename("sites").reset_index())
else:
    display(pd.DataFrame([{"out_of_root_sites": 0}]))
print(f"[SITES] sites={len(SITES)} stages_affected={SITES['stage'].nunique() if len(SITES) else 0} targets={SITES['target'].nunique() if len(SITES) else 0} table={SITES_PATH.name}")

# %% [markdown]
# ### 5.3 Dependency Lock
#
# Every resolved dependency outside its own package, with its origin (a published root, or the renderer's own install inside the image), its bytes and its sha256, so the fixity of what a stage composes from is recorded as well as the fixity of the package itself.

# %%
# record the out-of-package dependencies each stage composes from
LOCK = pd.DataFrame([{"stage": Path(r["stage"]).name, **item} for r in RECEIVED for item in r["dependency_lock"]], columns=["stage", "path", "kind", "origin", "allowed", "bytes", "sha256"])
LOCK_PATH = RUN.write_text(RUN.dir("reports") / "dependency_lock.csv", LOCK.to_csv(index=False), role="table")
display(LOCK.assign(sha256=LOCK["sha256"].str[:16]) if len(LOCK) else pd.DataFrame([{"locked_dependencies": 0}]))
print(f"[LOCK] dependencies={len(LOCK)} unique_files={LOCK['path'].nunique() if len(LOCK) else 0} by_origin={LOCK['origin'].value_counts().to_dict() if len(LOCK) else {}} table={LOCK_PATH.name}")

# %% [markdown]
# ### 5.4 The Rule Discriminates
#
# The same loader, run here on two small fixture packages written into this run: one whose stage references a layer outside its allowed root and one that stays inside. The first must fail the published-root rule at both reference sites and the second must pass, which shows the check does not depend on who runs it.

# %%
# write two fixture packages and receive them with the same loader and rules
FIXTURE_ROOT = RUN.dir("fixtures")
def fixture_layer(path: Path, body: str) -> Path:
    """Write one fixture USDA layer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#usda 1.0\n" + body, encoding="utf-8")
    return path

def fixture_stage(name: str, outside: bool) -> tuple[Path, Path]:
    """A fixture package whose stage references one in-package layer and, when asked, one layer outside the allowed root and one that does not exist."""
    root = FIXTURE_ROOT / "published" / name
    fixture_layer(root / "layers" / "part.usda", 'def Mesh "Part"\n{\n    point3f[] points = [(0, 0, 0)]\n}\n')
    arcs = ['def Xform "Inside" (\n        prepend references = @./layers/part.usda@</Part>\n    )\n    {\n    }']
    if outside:
        private = fixture_layer(FIXTURE_ROOT / "private" / "geometry.usda", 'def Mesh "Geo"\n{\n    point3f[] points = [(1, 0, 0)]\n}\n')
        arcs += [f'def Xform "Outside" (\n        prepend references = @{private}@</Geo>\n    )\n    {{\n    }}', f'def Xform "Missing" (\n        prepend references = @{FIXTURE_ROOT / "private" / "absent.usda"}@</Geo>\n    )\n    {{\n    }}']
    body = f'(\n    defaultPrim = "{CONTRACT_DEFAULT_PRIM}"\n    metersPerUnit = {CONTRACT_METERS_PER_UNIT}\n    upAxis = "{CONTRACT_UP_AXIS}"\n)\ndef Xform "{CONTRACT_DEFAULT_PRIM}"\n{{\n    ' + "\n    ".join(arcs) + "\n}\n"
    return root, fixture_layer(root / "stage.usda", body)

fixture_rows = []
stage = report.start("FIXTURES", fixtures=2, allowed_root=str(FIXTURE_ROOT / "published"))
for name, outside in report.track(stage, [("out_of_root", True), ("clean", False)], total=2):
    root, stage_file = fixture_stage(name, outside)
    got = receiving_load.receive(stage_file, "/World/envs/env_0/Fixture", package_root=root, allowed_roots=(str((FIXTURE_ROOT / "published").resolve()),))
    row = handoff_rules.stage_check(got, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT, default_prim=CONTRACT_DEFAULT_PRIM, native_modules=NATIVE_MODULES, declared=None)
    fixture_rows.append({"fixture": name, "expected_pass": not outside, "passes": handoff_rules.stage_passes(row), "out_of_root_sites": row["out_of_root_sites"], "out_of_root_prims": row["out_of_root_prims"], "published_roots_ok": row["published_roots_ok"]})
FIXTURES = pd.DataFrame(fixture_rows)
FIXTURES["as_expected"] = FIXTURES["passes"] == FIXTURES["expected_pass"]
display(FIXTURES)
FIXTURES_PATH = RUN.write_text(RUN.dir("reports") / "rule_fixtures.csv", FIXTURES.to_csv(index=False), role="table")
stage.done("MEASURED", fixtures=len(FIXTURES), as_expected=int(FIXTURES["as_expected"].sum()), flagged_sites=int(FIXTURES["out_of_root_sites"].sum()), table=FIXTURES_PATH.name)

# %% [markdown]
# ### 5.5 The Dependency Rule In The Container
#
# One real published stage received again in a second container step, under scratch layers that each point one of its shaders, one that already authors the module by bare name, at one form of that module's path: an absolute private path, a file URI into the renderer's install, an omniverse URI, the bare name, and the name through a directory. The container's own composition says which forms resolve, and every one it leaves unresolved is a real miss. The table also carries what the host-side rule, which cannot see the renderer's module path, decides for each form. The step's allowed roots are the case layers' own and the published roots, apart from the real stages' step.

# %%
# point one shader of a published stage at each dependency case and receive every case inside the container
SAMPLER.set_phase("dependency_cases")
case_package, case_file = DEPENDENCY_CASE_STAGE.split("/", 1)
CASE_SOURCE = Path(PACKAGES[case_package]) / case_file
source_stage = Usd.Stage.Open(str(CASE_SOURCE))
# every case names one module, and the overridden shader already authors it by bare name, so only the path's form changes
CASE_MODULE = {asset.rsplit("/", 1)[-1] for asset in DEPENDENCY_CASES.values()}
native_shaders = sorted(str(prim.GetPath()) for prim in source_stage.Traverse() if prim.IsA(UsdShade.Shader) and prim.GetAttribute("info:mdl:sourceAsset") and prim.GetAttribute("info:mdl:sourceAsset").Get() is not None and {prim.GetAttribute("info:mdl:sourceAsset").Get().path} == CASE_MODULE)
if len(CASE_MODULE) != 1 or not CASE_MODULE <= NATIVE_MODULES or not native_shaders or set(DEPENDENCY_CASES) != set(DEPENDENCY_EXPECT):
    raise ValueError(f"the dependency cases need one native module, a shader in {CASE_SOURCE} authoring it by bare name and one expectation per case: modules={sorted(CASE_MODULE)} shaders={len(native_shaders)} cases={sorted(DEPENDENCY_CASES)} expectations={sorted(DEPENDENCY_EXPECT)}")
CASE_SHADER = native_shaders[0]
CASE_ROOT = RUN.dir("dependency_cases")
source_layer = source_stage.GetRootLayer()
CASE_STAGES = {}
stage = report.start("DEPENDENCY CASES", cases=len(DEPENDENCY_CASES), stage=DEPENDENCY_CASE_STAGE, shader=CASE_SHADER, module=next(iter(CASE_MODULE)), image=str(container.DEFAULT_IMAGE))
for name, asset in report.track(stage, list(DEPENDENCY_CASES.items()), total=len(DEPENDENCY_CASES)):
    (CASE_ROOT / name).mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(CASE_ROOT / name / "stage.usda"))
    layer.subLayerPaths.append(str(CASE_SOURCE))
    layer.defaultPrim, layer.customLayerData = source_layer.defaultPrim, {"dependency_case": name}
    for key in ("metersPerUnit", "upAxis"):
        layer.pseudoRoot.SetInfo(key, source_layer.pseudoRoot.GetInfo(key))
    spec = Sdf.CreatePrimInLayer(layer, CASE_SHADER)
    Sdf.AttributeSpec(spec, "info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath(asset)
    layer.Save()
    CASE_STAGES[name] = CASE_ROOT / name / "stage.usda"
    stage.step(case=name, source_asset=asset, expect=DEPENDENCY_EXPECT[name], layer=str(CASE_STAGES[name]))
CASE_RAW = RUN.dir("reports") / "dependency_cases_receiving_load.json"
case_argv = [container.PYTHON, "-m", "programs.receiving_load", "--out", str(CASE_RAW), "--allowed-root", str(CASE_ROOT.resolve())]
for root in ALLOWED_ROOTS:
    case_argv += ["--allowed-root", root]
for root in NATIVE_ROOTS:
    case_argv += ["--native-root", root]
for name, path in CASE_STAGES.items():
    case_argv += ["--stage", str(path), "--mount", f"/World/envs/env_0/Case_{name}", "--package-root", str(path.parent)]
CASE_STEP = container.run_step(case_argv, log_path=RUN.dir("logs") / "dependency_cases.log", mounts=STEP_MOUNTS, timeout_s=TIMEOUT_S, check=False, cache_name="receiving_load")
if CASE_STEP.returncode != 0 or not CASE_RAW.is_file():
    raise RuntimeError(f"the dependency case load did not complete: returncode={CASE_STEP.returncode} log={CASE_STEP.log_path}")
RUN.register(CASE_RAW, role="report")
case_rows = []
for receipt in json.loads(CASE_RAW.read_text(encoding="utf-8"))["receipts"]:
    name = Path(receipt["stage"]).parent.name
    authored = DEPENDENCY_CASES[name]
    row = handoff_rules.stage_check(receipt, up_axis=CONTRACT_UP_AXIS, meters_per_unit=CONTRACT_METERS_PER_UNIT, default_prim=CONTRACT_DEFAULT_PRIM, native_modules=set(), declared=None)
    left_unresolved = authored in receipt["unresolved"]
    case_rows.append({"case": name, "source_asset": authored, "kit_application": bool(receipt["context"].get("kit_application")), "container_unresolved": left_unresolved,
                      "host_rule_native": handoff_rules.native_module(authored, NATIVE_MODULES), "dependencies_ok": row["dependencies_ok"], "real_misses": row["real_misses"],
                      "unresolved_in_step": ";".join(receipt["unresolved"]), "composition_errors": receipt["composition_errors"], "expect": DEPENDENCY_EXPECT[name]})
CASES = pd.DataFrame(case_rows)
# a case expected to fail must fail the dependency rule, and one expected to pass must pass it with the container resolving the path itself
CASES["as_expected"] = [(r.expect == "fail" and not r.dependencies_ok) or (r.expect == "pass" and r.dependencies_ok and not r.container_unresolved) or r.expect == "record" for r in CASES.itertuples()]
display(CASES)
CASES_PATH = RUN.write_text(RUN.dir("reports") / "dependency_cases.csv", CASES.to_csv(index=False), role="table")
stage.done("MEASURED", cases=len(CASES), as_expected=int(CASES["as_expected"].sum()), container_unresolved=int(CASES["container_unresolved"].sum()), refused=int((~CASES["dependencies_ok"]).sum()), elapsed_s=round(CASE_STEP.elapsed_s, 1), table=CASES_PATH.name, log=str(CASE_STEP.log_path))

# %% [markdown]
# ## 6. Receipts
#
# ### 6.1 One Receipt Per Handoff
#
# Each receipt names the producer version, the consumer environment and its view of the host, the input digests, the dependency lock, the command, the result and the open issues, the G1-29 shape. The recipients, due dates and package sets come from the experiment's config layer, taken from the task cards. A receipt is accepted only when every file verifies and every stage passes; otherwise it carries result issues, names every failing stage and the prims a consumer loses, and says what follows. A receipt records the technical result and does not require the recipient to run the command (D-109 to D-112).

# %%
# write one receipt per handoff
RECEIPT_PATHS, RECEIPT_RESULTS = [], []
stage = report.start("RECEIPTS", handoffs=len(HANDOFFS))
for card in report.track(stage, HANDOFFS, total=len(HANDOFFS)):
    packages = card["packages"]
    fix = FIXITY[FIXITY["package"].isin(packages)]
    chk = CHECKS[CHECKS["package"].isin(packages)]
    result, issues = handoff_rules.receipt_result([(row["stage"], row) for row in chk.to_dict(orient="records")], int((fix["status"] != "verified").sum()))
    stage_names = set(chk["stage"])
    receipt = {
        "schema": "group1-handoff-receipt-v1",
        "handoff": card["handoff"],
        "task_card": card["task_card"],
        "recipients": card["recipients"],
        "due": card["due"],
        "producer": [IDENTITY[IDENTITY["package"] == p].to_dict(orient="records")[0] for p in packages],
        "consumer_environment": {"container_image": IMAGE_IDENTITY, "usd_version": RECEIVED[0]["context"]["usd_version"], "job_id": os.environ.get("SLURM_JOB_ID", ""), **CONSUMER_VIEW},
        "inputs": {p: {"files": int((fix["package"] == p).sum()), "verified": int(((fix["package"] == p) & (fix["status"] == "verified")).sum())} for p in packages},
        "stages": chk.to_dict(orient="records"),
        "out_of_root_sites": SITES[SITES["stage"].isin(stage_names)].to_dict(orient="records"),
        "dependency_lock": LOCK[LOCK["stage"].isin(stage_names)].to_dict(orient="records"),
        "command": " ".join(argv),
        "result": result,
        "open_issues": issues,
        "follow_up": HANDOFF_FOLLOW_UP.get(card["handoff"], "") if result == "issues" else "",
        "run_id": RUN.run_id,
        "attempt": ATTEMPT["attempt_id"],
        "written_utc": run.utc_stamp(),
    }
    RECEIPT_PATHS.append(RUN.write_json(RUN.dir("receipts") / f"{card['handoff'].lower()}_receipt.json", receipt, role="report"))
    RECEIPT_RESULTS.append({"handoff": card["handoff"], "result": result, "failing_stages": int((~chk["passes"]).sum()), "fixity_failures": int((fix["status"] != "verified").sum()), "issues": len(issues), "follow_up": bool(receipt["follow_up"])})
    print(f"[RECEIPT] handoff={card['handoff']} recipients={','.join(card['recipients'])} packages={len(packages)} result={result} issues={len(issues)} follow_up={'yes' if receipt['follow_up'] else 'none'} path={RECEIPT_PATHS[-1]}")
    for issue in issues:
        print(f"[RECEIPT issue] handoff={card['handoff']} {issue}")
RESULTS = pd.DataFrame(RECEIPT_RESULTS)
display(RESULTS)
stage.done("MEASURED", receipts=len(RECEIPT_PATHS), accepted=int((RESULTS["result"] == "accepted").sum()), with_issues=int((RESULTS["result"] == "issues").sum()), directory=str(RUN.dir("receipts")))

# %% [markdown]
# ## 7. Acceptance & Close-Out
#
# ### 7.1 Acceptance Sheet
#
# The protocol's acceptance criteria, each decided by a measurement above.

# %%
# record every acceptance criterion
disallowed = UNLISTED[~UNLISTED["allowed"]] if len(UNLISTED) else UNLISTED
ACCEPT.record("TH-01", "Every file each package manifest lists verifies on bytes and sha256, no unlisted file beyond the manifest and publication record is present, and each manifest's digest agrees with its publication record where one exists", passed=bool((FIXITY["status"] == "verified").all()) and len(disallowed) == 0 and bool(IDENTITY["record_agrees"].all()), measured=f"files={len(FIXITY)} verified={int((FIXITY['status'] == 'verified').sum())} unlisted_disallowed={len(disallowed)} manifest_digests_agree={int(IDENTITY['record_agrees'].sum())}/{len(IDENTITY)}", evidence=str(FIXITY_PATH))
WRITTEN = [json.loads(path.read_text(encoding="utf-8")) for path in RECEIPT_PATHS]
failing = set(CHECKS.loc[~CHECKS["passes"], "stage"])
view_ok = set(CONSUMER_VIEW["data_mounts"]) == {str(root) for root in (*CONSUMER_MOUNTS, TEAM_ROOT, ATTEMPT_ROOT)}
named = all(any(name in issue for issue in written["open_issues"]) for written in WRITTEN for name in {row["stage"] for row in written["stages"]} & failing)
site_key = ["stage", "layer", "prim", "arc", "target"]
sites_carried = {tuple(site[k] for k in site_key) for written in WRITTEN for site in written["out_of_root_sites"]} == set(SITES[site_key].itertuples(index=False, name=None))
ACCEPT.record("TH-02", "Every stage is received with a consumer's view of the host, and every stage that fails composition, dependencies or the published-root rule is named in the open issues of each receipt that delivers it, with every out-of-root reference site carried in the receipts", passed=view_ok and named and sites_carried, measured=f"stages={len(CHECKS)} failing={len(failing)} composition_errors={int(LOADS['composition_errors'].sum())} real_misses={int((CHECKS['real_misses'] != '').sum())} out_of_root_sites={len(SITES)} data_mounts={','.join(CONSUMER_VIEW['data_mounts'])} named={named} sites_carried={sites_carried}", evidence=str(CHECKS_PATH))
ACCEPT.record("TH-03", "Every stage declares metres, Z up and its default prim", passed=bool(CHECKS["units_axis_ok"].all() and CHECKS["default_prim_ok"].all()), measured=f"units_axis_ok={int(CHECKS['units_axis_ok'].sum())}/{len(CHECKS)} default_prim_ok={int(CHECKS['default_prim_ok'].sum())}/{len(CHECKS)}", evidence=str(CHECKS_PATH))
labels_checked = CHECKS[CHECKS["labels_ok"].notna()]
ACCEPT.record("TH-04", "Every label class present in a stage is declared by its package's label set", passed=bool(len(labels_checked)) and bool(labels_checked["labels_ok"].astype(bool).all()), measured=f"stages_checked={len(labels_checked)} undeclared={';'.join(v for v in labels_checked['undeclared_classes'] if v) or 'none'}", evidence=str(CHECKS_PATH))
receipt_fields = ("producer", "consumer_environment", "inputs", "dependency_lock", "command", "result", "open_issues")
complete = all(all(field in written for field in receipt_fields) for written in WRITTEN) and all(written["follow_up"] for written in WRITTEN if written["result"] == "issues")
ACCEPT.record("TH-05", "A receipt is written for every handoff with producer, consumer environment, inputs, dependency lock, command, result and open issues, and every receipt with issues says what follows", passed=len(RECEIPT_PATHS) == len(HANDOFFS) and complete, measured=f"receipts={len(RECEIPT_PATHS)} of {len(HANDOFFS)} complete={complete} with_issues={sum(w['result'] == 'issues' for w in WRITTEN)}", evidence=str(RUN.dir("receipts")))
expected_results = {card["handoff"]: "accepted" if bool((FIXITY[FIXITY["package"].isin(card["packages"])]["status"] == "verified").all()) and bool(CHECKS[CHECKS["package"].isin(card["packages"])]["passes"].all()) else "issues" for card in HANDOFFS}
agrees = {written["handoff"]: written["result"] == expected_results[written["handoff"]] for written in WRITTEN}
ACCEPT.record("TH-06", "A receipt says accepted only when every file and every stage it delivers passes, and says issues otherwise", passed=bool(agrees) and all(agrees.values()), measured=";".join(f"{w['handoff']}={w['result']} expected={expected_results[w['handoff']]}" for w in WRITTEN), evidence=str(RUN.dir("receipts")))
ACCEPT.record("TH-08", "Inside the container, every module path form the step leaves unresolved fails the dependency rule and every form it resolves passes, each as the case expectations declare", passed=len(CASES) == len(DEPENDENCY_CASES) and bool(CASES["kit_application"].all()) and bool(CASES["as_expected"].all()), measured=";".join(f"{r.case}: unresolved={r.container_unresolved} host_native={r.host_rule_native} dependencies_ok={r.dependencies_ok}" for r in CASES.itertuples()), evidence=str(CASES_PATH))
ACCEPT.record("TH-07", "The published-root rule fails the fixture package with out-of-root references at both sites and passes the clean fixture, with the same loader and rules", passed=bool(FIXTURES["as_expected"].all()) and int(FIXTURES.loc[FIXTURES["fixture"] == "out_of_root", "out_of_root_sites"].iloc[0]) == 2, measured=";".join(f"{r.fixture}: passes={r.passes} sites={r.out_of_root_sites}" for r in FIXTURES.itertuples()), evidence=str(FIXTURES_PATH))
display(ACCEPT.frame())
ACCEPT_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} sheet={ACCEPT_PATH}")

# %% [markdown]
# ### 7.2 Compute Used
#
# Processor, device, device memory, host memory, disk and network across the phases.

# %%
# stop the sampler and plot compute
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.csv")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase of this run", sidecar={"phases": PHASES.to_dict(orient="records"), "samples": int(len(SAMPLES))})
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} csv={TELEMETRY_PATH} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 7.3 Close-Out
#
# The headline and the artifact paths a reviewer needs.

# %%
# close the run
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "packages": len(PACKAGES), "stages": len(RECEIVED), "stages_passing": int(CHECKS["passes"].sum()), "out_of_root_sites": len(SITES), "locked_dependencies": len(LOCK), "files_verified": int((FIXITY["status"] == "verified").sum()), "files": len(FIXITY), "receipts": [str(p) for p in RECEIPT_PATHS], "receipt_results": {w["handoff"]: w["result"] for w in WRITTEN}, "receiving_load_peak_process_mib": DEVICE_MEMORY.get("peak_process_mib"), "receiving_load_elapsed_s": round(STEP.elapsed_s, 1), "acceptance_green": ACCEPT.green, "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[CLOSE artifacts] fixity={FIXITY_PATH} receiving={RECEIPT_RAW} checks={CHECKS_PATH} sites={SITES_PATH} lock={LOCK_PATH} fixtures={FIXTURES_PATH} receipts={','.join(str(p) for p in RECEIPT_PATHS)}")
print(f"[{EXPERIMENT} done] green={ACCEPT.green} files_verified={SUMMARY['files_verified']}/{SUMMARY['files']} stages={len(RECEIVED)} root={RUN.root} elapsed_s={ELAPSED_S:,.1f}")
