# %% [markdown]
# # 1. G1-24 Core Fault Pack V3
# Assemble the JWST core fault pack from the sealed core visual run on JWST scene v4, which renders the anomaly scenes v3 damage re-based onto that scene under fault registry v3, and the sealed temporal episode run under fault registry v2 at its scene v4 pin, the file registry v3 extends. The pack keeps each source's relative layout so truth records, matched captures, camera-model images, commands and temporal streams resolve inside it.
#
# ## Contents
# - [1. G1-24 Core Fault Pack V3](#1-g1-24-core-fault-pack-v3)
# - [2. Setup & Run Contract](#2-setup--run-contract)
# - [3. Visual Source](#3-visual-source)
# - [4. Temporal Source](#4-temporal-source)
# - [5. Coverage & Plausibility](#5-coverage--plausibility)
# - [6. Package](#6-package)
# - [7. Publication Safety & Manifest](#7-publication-safety--manifest)
#
# **Goal:** for task card G1-24, publish a self-contained core pack whose visual cells come from sealed physics drawn on the current JWST scene and whose temporal cells meet the frozen episode budget, with every cell the physics leaves empty named as a gap.
# **Deliverables:** the copied source outputs, both registries, a fail-closed completeness report, a plausibility report, provenance, an explicit empty withheld-scenes list, `REPRODUCE.json` and a SHA-256 manifest.
# **Acceptance:** every filled visual cell carries all four matched purposes with its controls labelled as declared and every visual family is filled or named as a gap; every temporal cell meets its frozen episode budget with one healthy control per episode; every referenced file is packaged; only full-mode Slurm runs from clean commits are accepted; truth stays supervision-only; thermal coupling stays pilot-only.

# %% [markdown]
# ## 2. Setup & Run Contract
# Load the validators, read the knobs and require a full assembly attempt inside Slurm.

# %% [markdown]
# ### 2.1 Imports
# Load the table, plotting and package validators this assembly uses.

# %%
# Load the libraries this assembly uses, each with its role.
import csv  # the pack manifest
import json  # records, handoffs and receipts
import os  # documented knobs
import shutil  # copying the source outputs
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import matplotlib.pyplot as plt  # coverage figure
import pandas as pd  # tables
import yaml  # registry v3
from IPython.display import display  # tables
from tqdm.auto import tqdm  # loop progress

import dtlib  # the package this notebook runs from
from dtlib import fault_episodes as fe  # command-derived event truth
from dtlib import fault_pack as fp  # coverage, command validation, receipts and digests
from dtlib import fault_registry  # registry v2 validation

print(f"[core pack imports] python={sys.version.split()[0]} pandas={pd.__version__} fault_pack={fp.__file__} fault_episodes={fe.__file__}", flush=True)
print(f"[core pack imports] fault_registry={fault_registry.__file__} yaml={yaml.__version__} package={dtlib.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters & Attempt
# The two sources are sealed records; the assembly attempt must be a clean, full-mode attempt allocated for this experiment.

# %%
# Read the knobs and check the assembly attempt.
started = time.perf_counter()
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
STUDY = "semantics_zones_anomalies"
EXPERIMENT = "g1_24_core_fault_pack_v3"
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
if RUN_MODE != "full":
    raise RuntimeError("the core pack is a release assembly and accepts DT_RUN_MODE=full only")
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("run the core-pack notebook inside a Slurm allocation")
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"]).resolve()
VISUAL_ATTEMPT = Path(os.environ["DT_G1_24_CORE_VISUAL_ATTEMPT"]).resolve()
TEMPORAL_ATTEMPT = Path(os.environ["DT_G1_24_CORE_TEMPORAL_ATTEMPT"]).resolve()
ATTEMPT = json.loads((ATTEMPT_ROOT / "attempt.json").read_text(encoding="utf-8"))
ATTEMPT_COMMIT = ATTEMPT.get("source", {}).get("commit")
if not isinstance(ATTEMPT_COMMIT, str) or len(ATTEMPT_COMMIT) != 40 or ATTEMPT["source"].get("dirty") is not False:
    raise ValueError("assembly attempt must be bound to a full, clean source commit")
if ATTEMPT.get("study") != STUDY or ATTEMPT.get("experiment") != EXPERIMENT:
    raise ValueError(f"attempt {ATTEMPT.get('attempt_id')} is not allocated for {STUDY}/{EXPERIMENT}")
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
PACK = OUTPUT_ROOT / "fault_pack_core"
FIGURES = OUTPUT_ROOT / "figures"
if PACK.exists():
    raise FileExistsError(f"refusing to overwrite existing pack output {PACK}")
FIGURES.mkdir(parents=True, exist_ok=True)
REGISTRY_V3 = PACKAGE_ROOT / os.environ.get("DT_CORE_REGISTRY", "config/targets/jwst/fault_registry_v3.yaml")
registry_v3 = yaml.safe_load(REGISTRY_V3.read_text(encoding="utf-8"))
REGISTRY_V2 = PACKAGE_ROOT / registry_v3["extends"]["path"]
registry_v2 = fault_registry.load(REGISTRY_V2)
validation = fault_registry.validate(registry_v2, PACKAGE_ROOT)
if validation["problems"] or registry_v2.get("schema") != "fault_registry_v2" or registry_v2.get("target") != registry_v3["target"]:
    raise RuntimeError(f"registry v2 validation failed: {validation['problems']} schema={registry_v2.get('schema')}")
if fp.sha256_file(REGISTRY_V2) != registry_v3["extends"]["sha256"]:
    raise ValueError(f"registry v3 extends {registry_v3['extends']['sha256'][:12]} but {REGISTRY_V2.name} hashes to {fp.sha256_file(REGISTRY_V2)[:12]}")
print(f"[core pack attempt] {ATTEMPT['attempt_id']} commit {ATTEMPT_COMMIT[:12]} job {os.environ['SLURM_JOB_ID']} out {PACK}", flush=True)
print(f"[core pack registries] visual {REGISTRY_V3.name} ({registry_v3['schema']}, {registry_v3['status']}) extends {REGISTRY_V2.name} ({fp.sha256_file(REGISTRY_V2)[:12]}), the temporal registry", flush=True)


def source_outputs(attempt_root: Path, expected_experiment: str) -> tuple[Path, dict, dict]:
    """The outputs, attempt record and run metadata of a clean, full-mode source attempt for an experiment."""
    attempt = json.loads((attempt_root / "attempt.json").read_text(encoding="utf-8"))
    if attempt.get("study") != STUDY or attempt.get("experiment") != expected_experiment:
        raise ValueError(f"source attempt {attempt.get('attempt_id')} is not {STUDY}/{expected_experiment}")
    source = attempt.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("commit"), str) or len(source["commit"]) != 40 or source.get("dirty") is not False:
        raise ValueError(f"source attempt {attempt.get('attempt_id')} was not allocated from a full, clean commit")
    outputs = attempt_root / "outputs"
    metadata = json.loads((outputs / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("run_mode") != "full" or not metadata.get("slurm_job_id") or metadata.get("attempt_id") != attempt.get("attempt_id"):
        raise ValueError(f"source attempt {attempt.get('attempt_id')} is not a recorded full-mode Slurm run")
    return outputs, attempt, metadata


def relative_file(root: Path, value: str, label: str) -> Path:
    """A file named relative to an output root that exists and stays inside it."""
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be output-relative, received {value!r}")
    path = (root / relative).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or escapes its output root: {value}")
    return path


print(f"[core pack sources] visual {VISUAL_ATTEMPT} temporal {TEMPORAL_ATTEMPT}", flush=True)

# %% [markdown]
# ## 3. Visual Source
# Check the core visual run against registry v3: its metadata, its acceptance, and every file each matched sample names.

# %%
# Validate the visual source and every file it references.
visual_outputs, visual_attempt, visual_metadata = source_outputs(VISUAL_ATTEMPT, "g1_24_core_visual_v4")
if visual_metadata.get("target") != registry_v3["target"] or visual_metadata.get("registry_sha256") != fp.sha256_file(REGISTRY_V3):
    raise ValueError("the visual source ran against a different target or registry")
if visual_metadata.get("clean_memory") is not True:
    raise ValueError("the visual source does not record clean device memory")
acceptance = json.loads((visual_outputs / "visibility_acceptance.json").read_text(encoding="utf-8"))
if acceptance.get("all_passed") is not True:
    raise ValueError("the visual source failed its visibility acceptance")
visual_handoff = json.loads((visual_outputs / "group2_handoff.json").read_text(encoding="utf-8"))
checked = 0
for sample in tqdm(visual_handoff["samples"].values(), desc="visual samples"):
    relative_file(visual_outputs, sample["truth_record"], "visual truth record")
    for view in (sample["healthy_view"], sample["damaged_view"]):
        sidecar_path = relative_file(visual_outputs, f"{sample['render_root']}/{view}.sidecar.json", "capture sidecar")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if "rgb" not in sidecar.get("buffers", {}):
            raise ValueError(f"capture sidecar has no RGB buffer: {sidecar_path}")
        for buffer in sidecar["buffers"].values():
            relative_file(visual_outputs, f"{sample['render_root']}/{buffer['path']}", "capture buffer")
        relative_file(visual_outputs, f"{sample['sensor_root']}/{view}__rgb.npy", "camera-model image")
        checked += 1
visual_coverage = fp.visual_core_coverage(registry_v3, visual_handoff)
print(f"[core pack visual] {visual_attempt['attempt_id']} job {visual_metadata['slurm_job_id']}: {len(visual_handoff['samples'])} samples, {checked} captures with buffers and camera-model images, {len(visual_coverage['cells'])} cells, {len(visual_coverage['gaps'])} gaps, problems {visual_coverage['problems']}", flush=True)
display(pd.DataFrame(visual_coverage["cells"]))
display(pd.DataFrame(visual_coverage["gaps"]))

# %% [markdown]
# ## 4. Temporal Source
# Check every faulted row's command, event-level truth and Parquet streams against its index before packaging; the run is bound to registry v2 and to the sealed encounter and gravity inputs it was generated from.

# %%
# Validate the temporal run's inputs, budget and every episode row.
temporal_outputs, temporal_attempt, temporal_metadata = source_outputs(TEMPORAL_ATTEMPT, "g1_24_core_fault_episodes_v1")
temporal_inputs = json.loads((temporal_outputs / "inputs.json").read_text(encoding="utf-8"))
expected_gravity_hashes = {
    "egm96.json": "1892fbb7cef1ffe10f908fa64c98281f2de5507328670dfd6e7dfd67de7dada7",
    "egm96_coefficients.npy": "3f5467c1671b40ac2b97e15ecc0a38322f6226ca3b7d8b534f7d2a9dcd4cbe79",
}
for filename, expected_hash in expected_gravity_hashes.items():
    if temporal_inputs.get("gravity_model", {}).get(filename, {}).get("sha256") != expected_hash:
        raise ValueError(f"temporal source used an unexpected gravity input: {filename}")
if temporal_inputs.get("encounter_sources", {}).get("jwst") != "5352ff168e9f4ec5a7cbc4f2a1e4266a":
    raise ValueError("temporal source used an unexpected sealed encounter")
target = registry_v2["target"]
if temporal_metadata.get("targets") != [target] or temporal_metadata.get("registry_sha256", {}).get(target) != fp.sha256_file(REGISTRY_V2):
    raise ValueError("temporal source must be a JWST-only run against registry v2")
if temporal_metadata.get("episodes_per_cell", {}).get(target) != int(registry_v2["sample_budget"]["temporal"]["episodes_per_cell"]["value"]):
    raise ValueError("temporal source was not run at the frozen full episode budget")
if temporal_metadata.get("horizon_s", {}).get(target) != float(registry_v2["sample_budget"]["temporal"]["horizon_s"]["value"]):
    raise ValueError("temporal source was not run at the frozen episode horizon")
temporal_index = pd.read_parquet(temporal_outputs / "episodes_index.parquet")
temporal_index = temporal_index.astype(object).where(pd.notna(temporal_index), None)
temporal_rows = temporal_index.to_dict(orient="records")
print(f"[core pack temporal] {temporal_attempt['attempt_id']} job {temporal_metadata['slurm_job_id']}: {len(temporal_rows)} index rows, encounter and gravity pins verified", flush=True)
temporal_truth_records, temporal_commands = {}, {}
for row in tqdm(temporal_rows, desc="temporal rows"):
    if row.get("target") != target:
        continue
    truth = json.loads(relative_file(temporal_outputs, row["record"], "episode truth record").read_text(encoding="utf-8"))
    temporal_truth_records[row["unit_id"]] = truth
    unit = truth.get("unit", {})
    if truth.get("status") != row.get("status") or unit.get("kind") != row.get("kind") or unit.get("family") != row.get("family") or unit.get("severity") != row.get("severity") or unit.get("start_index") != row.get("start_index"):
        raise ValueError(f"episode truth disagrees with the index for {row['unit_id']}")
    for name, digest_name in (("inertial_parquet", "inertial_sha256"), ("state_parquet", "state_sha256")):
        if fp.sha256_file(relative_file(temporal_outputs, row[name], name)) != row[digest_name]:
            raise ValueError(f"episode stream digest mismatch: {row['unit_id']} {name}")
    if row.get("kind") == "faulted":
        command = json.loads(relative_file(temporal_outputs, row["command"], "fault command").read_text(encoding="utf-8"))
        if command.get("family") != row.get("family") or command.get("severity") != row.get("severity") or command.get("registry_sha256") != fp.sha256_file(REGISTRY_V2):
            raise ValueError(f"fault command disagrees with the index or registry for {row['unit_id']}")
        checked_command = fp.validate_temporal_command(registry_v2, command)
        if checked_command["horizon_s"] != float(registry_v2["sample_budget"]["temporal"]["horizon_s"]["value"]):
            raise ValueError(f"fault command horizon differs from the frozen budget: {row['unit_id']}")
        temporal_commands[row["unit_id"]] = checked_command
        if fe.command_event(command, float(truth["start_et"])) not in truth.get("events", []):
            raise ValueError(f"faulted episode {row['unit_id']} is missing command-derived event truth")
temporal_coverage = fp.temporal_coverage(registry_v2, temporal_rows)
print(f"[core pack temporal] {len(temporal_truth_records)} truth records and {len(temporal_commands)} commands checked; {len(temporal_coverage['cells'])} cells, short {len(temporal_coverage['short_cells'])}, missing controls {len(temporal_coverage['cells_missing_healthy_controls'])}, pair mismatches {len(temporal_coverage['counterfactual_pair_mismatches'])}", flush=True)
display(pd.DataFrame(temporal_coverage["cells"]))

# %% [markdown]
# ## 5. Coverage & Plausibility
# Join both halves into one fail-closed completeness report, and record for every cell the physics or the command bounds it rests on and the labels its captures measured.

# %% [markdown]
# ### 5.1 Completeness
# The pack is complete only when both halves meet their budgets and every visual family is filled or named as a gap.

# %%
# Write the completeness report and draw the coverage figure.
print(f"[core pack coverage] joining {len(visual_coverage['cells'])} visual and {len(temporal_coverage['cells'])} temporal cells with {len(visual_coverage['gaps'])} visual gaps", flush=True)
coverage = {"target": target, "visual_registry": REGISTRY_V3.name, "temporal_registry": REGISTRY_V2.name, "explicit_no_fault": registry_v3["no_fault"]["truth"]["fault_present"] is False,
            "visual_pairs_per_variant": registry_v3["sample_budget"]["visual"]["matched_pairs_per_variant"], "cells": visual_coverage["cells"] + temporal_coverage["cells"], "visual_gaps": visual_coverage["gaps"],
            "visual_problems": visual_coverage["problems"], "short_cells": [c for c in visual_coverage["cells"] if not c["met"]] + temporal_coverage["short_cells"],
            "cells_missing_healthy_controls": temporal_coverage["cells_missing_healthy_controls"], "counterfactual_pair_mismatches": temporal_coverage["counterfactual_pair_mismatches"]}
coverage["all_met"] = bool(visual_coverage["all_met"] and temporal_coverage["all_met"] and coverage["explicit_no_fault"])
coverage["status"] = "complete" if coverage["all_met"] else "incomplete"
fp.write_json_atomic(OUTPUT_ROOT / "core_completeness.json", coverage)
cells = pd.DataFrame(coverage["cells"])
gaps = pd.DataFrame(coverage["visual_gaps"])
figure, axis = plt.subplots(figsize=(10, 0.3 * (len(cells) + len(gaps)) + 1.5))
labels = [f"{r.group} {r.family} {r.severity}" for r in cells.itertuples()] + [f"visual gap {r.family} {r.cell}" for r in gaps.itertuples()]
values = list(cells.achieved / cells.frozen) + [0.0] * len(gaps)
axis.barh(labels, values, color=["#76b900" if m else "#d62728" for m in cells.met] + ["#9a9a9a"] * len(gaps))
axis.axvline(1.0, color="#3a3a3a", ls="--")
axis.set_xlabel("achieved over frozen budget (gaps in grey)")
axis.tick_params(axis="y", labelsize=6)
figure.tight_layout()
figure.savefig(FIGURES / "core_coverage.png", dpi=100)
(FIGURES / "core_coverage.sidecar.json").write_text(json.dumps({"cells": coverage["cells"], "gaps": coverage["visual_gaps"]}, indent=2, default=str))
print(f"[core pack coverage] status {coverage['status']}: {len(visual_coverage['cells'])} visual cells, {len(gaps)} visual gaps, {len(temporal_coverage['cells'])} temporal cells; figure {FIGURES / 'core_coverage.png'}", flush=True)
plt.show()
if not coverage["all_met"]:
    raise RuntimeError(f"G1-24 core coverage is incomplete: {coverage['short_cells']} {coverage['visual_problems']} {coverage['cells_missing_healthy_controls']} {coverage['counterfactual_pair_mismatches']}")

# %% [markdown]
# ### 5.2 Plausibility
# A visual cell rests on its sealed physics basis and its captures' labels; a temporal cell's commands must sit inside the registered parameter, onset and duration bounds.

# %%
# Build the plausibility report.
visual_plausibility = []
for sample in tqdm(visual_handoff["samples"].values(), desc="visual plausibility"):
    truth = json.loads(relative_file(visual_outputs, sample["truth_record"], "visual truth record").read_text(encoding="utf-8"))
    visual_plausibility.append({"family": sample["family"], "cell": sample["cell"], "purpose": sample["purpose"], "label": sample["label"], "observable_positive": sample["observable_positive"],
                                "basis": truth["core_cell"]["basis"], "band": truth["core_cell"]["band"], "energy_j": truth["core_cell"]["energy_j"], "characteristic_size_m": truth["characteristic_size_m"],
                                "truth_record": sample["truth_record"]})
temporal_plausibility = []
for family_id, family in tqdm(registry_v2["families"]["temporal"].items(), desc="temporal plausibility"):
    for severity in family["bands"]:
        cell = [row for row in temporal_rows if row.get("target") == target and row.get("kind") == "faulted" and row.get("family") == family_id and row.get("severity") == severity]
        commands = [temporal_commands[row["unit_id"]] for row in cell]
        temporal_plausibility.append({"family": family_id, "severity": severity, "kind": family["kind"], "channel": family["channel"], "parameter": family["parameter"]["name"],
                                      "registered_band": family["bands"][severity], "observed_parameter_min": min(c["value"] for c in commands), "observed_parameter_max": max(c["value"] for c in commands),
                                      "onset_s_min": min(c["onset_s"] for c in commands), "onset_s_max": max(c["onset_s"] for c in commands),
                                      "duration_s_min": min(c["duration_s"] for c in commands), "duration_s_max": max(c["duration_s"] for c in commands),
                                      "faulted_episodes": len(cell), "event_truth_rows": sum(len(temporal_truth_records[row["unit_id"]].get("events", [])) for row in cell),
                                      "reference_runtime": family["injection"].get("reference_runtime")})
detection_summary = pd.read_csv(temporal_outputs / "detection_summary.csv")
plausibility = {"schema": "g1_24_core_plausibility_v2", "status": "checked", "scope": "registered_core_cells_only", "no_fault": registry_v3["no_fault"], "visual": visual_plausibility, "visual_gaps": coverage["visual_gaps"],
                "temporal": temporal_plausibility, "channel_observability": json.loads(detection_summary[detection_summary["target"] == target].to_json(orient="records")),
                "healthy_controls": "one matched no-fault episode per temporal episode; every visual capture has a healthy twin from the same camera, light, exposure and samples",
                "thermal_coupling": "pilot_only_excluded_pending_G1-26_validation",
                "causal_claim": "visual cells rest on sealed physics runs and their labels on measured captures; temporal commands and event truth are checked against registered bounds; no joint visual and thermal causality is claimed"}
fp.write_json_atomic(OUTPUT_ROOT / "plausibility_report.json", plausibility)
print(f"[core pack plausibility] visual rows {len(visual_plausibility)}, temporal cells {len(temporal_plausibility)}, channel rows {len(plausibility['channel_observability'])}", flush=True)
display(pd.DataFrame(visual_plausibility).pivot_table(index=["family", "cell"], columns="purpose", values="label", aggfunc="first"))

# %% [markdown]
# ## 6. Package
# Copy both sources' data outputs without following symlinks, keep their relative layout, rebase the receipts that name attempt paths, and leave operational logs with their sealed sources.

# %%
# Copy the sources and write the pack records.


def copy_output_tree(source: Path, destination: Path) -> int:
    """Copy one output tree, refusing symlinks and incomplete files, and rebasing receipts that name attempt paths."""
    entries = sorted(Path(source).resolve().rglob("*"))
    if any(path.is_symlink() for path in entries) or any(path.is_file() and path.suffix == ".tmp" for path in entries):
        raise ValueError(f"source output {source} holds symlinks or incomplete files")
    destination.mkdir(parents=True)
    copied = 0
    for path in tqdm([p for p in entries if p.is_file() and p.suffix != ".log"], desc=f"copy {destination.parent.name}"):
        target_path = destination / path.relative_to(source)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        relative_source = path.relative_to(source).as_posix()
        if path.name == "capture_report.close.json":
            fp.write_json_atomic(target_path, fp.rebase_capture_close_receipt(path, source))
        elif relative_source == "plan/units.jsonl":
            target_path.write_text(fp.rebase_fault_plan_units(path, source), encoding="utf-8")
        elif relative_source == "run_summary.json" and destination.parent.name == "temporal":
            fp.write_json_atomic(target_path, fp.rebase_temporal_run_summary(path, source))
        else:
            shutil.copy2(path, target_path)
        copied += 1
    return copied


print(f"[core pack copy] copying {visual_outputs} and {temporal_outputs} into {PACK}, logs excluded", flush=True)
PACK.mkdir(parents=True)
(PACK / "registry").mkdir()
shutil.copy2(REGISTRY_V3, PACK / "registry" / REGISTRY_V3.name)
shutil.copy2(REGISTRY_V2, PACK / "registry" / REGISTRY_V2.name)
visual_files = copy_output_tree(visual_outputs, PACK / "visual" / "outputs")
temporal_files = copy_output_tree(temporal_outputs, PACK / "temporal" / "outputs")
fp.write_json_atomic(PACK / "withheld_scenes.json", [])
fp.write_json_atomic(PACK / "core_completeness.json", coverage)
fp.write_json_atomic(PACK / "plausibility_report.json", plausibility)
fp.write_json_atomic(PACK / "provenance.json", {
    "schema": "g1_24_core_pack_provenance_v2", "registries": {"visual": f"registry/{REGISTRY_V3.name}", "temporal": f"registry/{REGISTRY_V2.name}"},
    "registry_sha256": {"visual": fp.sha256_file(REGISTRY_V3), "temporal": fp.sha256_file(REGISTRY_V2)},
    "visual_attempt": {"attempt_id": visual_attempt["attempt_id"], "experiment": visual_attempt["experiment"], "slurm_job_id": visual_metadata["slurm_job_id"], "release": visual_metadata["pins"]["release"], "scene": visual_metadata["pins"]["scene"]},
    "temporal_attempt": {"attempt_id": temporal_attempt["attempt_id"], "experiment": temporal_attempt["experiment"], "slurm_job_id": temporal_metadata["slurm_job_id"]},
    "thermal_coupling": "pilot_only_excluded_pending_G1-26_validation", "excluded_from_package": ["*.log (operational logs remain with the sealed source records)"]})
print(f"[core pack copy] visual {visual_files} files, temporal {temporal_files} files into {PACK}", flush=True)

# %% [markdown]
# ## 7. Publication Safety & Manifest
# Refuse private paths, verify the pinned encounter and gravity inputs, write `REPRODUCE.json`, then hash every packaged file.

# %%
# Scan for private paths, pin the shared inputs, and write the reproduction record and manifest.
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".py", ".txt", ".usda", ".xml", ".yaml", ".yml"}
private_mentions = []
for path in tqdm(sorted(PACK.rglob("*")), desc="private path scan"):
    if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
        mentions = fp.private_paths(path.read_text(encoding="utf-8", errors="strict"))
        if mentions:
            private_mentions.append({"path": str(path.relative_to(PACK)), "private_paths": mentions})
if private_mentions:
    raise ValueError(f"private paths prevent publication: {private_mentions[:10]}")
encounter_record = Path("/data/groups/digital_twin/records/runs/reuse_reproduction/native_observatory_v1__20260924T223821Z__apmc5__ece217")
gravity_root = Path("/data/shared/assets/digital_twin/solar_system_observatory/versions/v4/attempt/inputs/gravity")
encounter_pins = {"manifest_sha256": "04633c8f088fa46534d51e73109d52f2ea70a5c989ebbdc38cf1aac3ab5d89db", "seal_sha256": "ba7f329a21cc756efbe2d8bcd2cdfaf1cb2fe2854645e07381fa9e6e5a0a4531"}
for filename, key in (("manifest.csv", "manifest_sha256"), ("seal.json", "seal_sha256")):
    if fp.sha256_file(encounter_record / filename) != encounter_pins[key]:
        raise ValueError(f"sealed encounter source is missing or changed: {encounter_record / filename}")
shared_inputs = [
    {"path": str(gravity_root / "egm96.json"), "sha256": "865863e4bce40f28975286c943607f402ca876bfaf291ff5f71b978c3a0e65b3"},
    {"path": str(gravity_root / "egm96_coefficients.npy"), "sha256": "3f5467c1671b40ac2b97e15ecc0a38322f6226ca3b7d8b534f7d2a9dcd4cbe79"},
    {"path": str(gravity_root / "egm96.zip"), "sha256": "1f21ab8151c1b9fe25f483a4f6b78acdbf5306daf923725017b83d87a5f33472"},
    *({"path": str(Path(visual_metadata["pins"][name]["versions_path"]) / "PUBLICATION.json"), "sha256": fp.sha256_file(Path(visual_metadata["pins"][name]["versions_path"]) / "PUBLICATION.json")} for name in ("release", "scene")),
]
for pinned in tqdm(shared_inputs[:3], desc="gravity pins"):
    if fp.sha256_file(Path(pinned["path"])) != pinned["sha256"]:
        raise ValueError(f"shared reproduction input is missing or changed: {pinned['path']}")
reproduction = {
    "schema": "jwst-asset-reproduce-v1", "repository": "jwst-inspect/jwst_inspect", "commit": ATTEMPT_COMMIT,
    "entry_point": None,
}
reproduction.update(entry_point=(f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {ATTEMPT_COMMIT} "
                    "&& python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment g1_24_core_fault_pack_v3 "
                    "&& export DT_ATTEMPT_ROOT=<allocated attempt> DT_G1_24_CORE_VISUAL_ATTEMPT=<sealed core visual record>/attempt DT_G1_24_CORE_TEMPORAL_ATTEMPT=<sealed temporal record>/attempt "
                    "&& sbatch sbatch/run_g1_24_core_fault_pack_v3.sbatch"))
reproduction |= {
    "environment": "kernel jwst-dt from the shared Miniforge; pins in environment/jwst-dt.requirements.lock",
    "run_record": f"slurm:{os.environ['SLURM_JOB_ID']}", "inputs": shared_inputs, "attempt_id": ATTEMPT["attempt_id"], "run_mode": RUN_MODE,
    "registry_sha256": {"visual": fp.sha256_file(REGISTRY_V3), "temporal": fp.sha256_file(REGISTRY_V2)},
    "visual_attempt": {"attempt_id": visual_attempt["attempt_id"], "experiment": visual_attempt["experiment"], "commit": visual_attempt["source"]["commit"], "slurm_job_id": visual_metadata["slurm_job_id"],
                       "sealed_record": f"/data/groups/digital_twin/records/runs/{STUDY}/{visual_attempt['attempt_id']}"},
    "temporal_attempt": {"attempt_id": temporal_attempt["attempt_id"], "experiment": temporal_attempt["experiment"], "commit": temporal_attempt["source"]["commit"], "slurm_job_id": temporal_metadata["slurm_job_id"],
                         "sealed_record": f"/data/groups/digital_twin/records/runs/{STUDY}/{temporal_attempt['attempt_id']}"},
    "thermal_coupling": "pilot_only_excluded",
    "source_records": {"encounter": {"sealed_record": str(encounter_record), "attempt_id": encounter_record.name, **encounter_pins}, "gravity_source_asset": "digital_twin/solar_system_observatory/versions/v4"},
}
fp.write_json_atomic(PACK / "REPRODUCE.json", reproduction)
manifest_rows = [{"path": path.relative_to(PACK).as_posix(), "bytes": path.stat().st_size, "sha256": fp.sha256_file(path)} for path in tqdm(sorted(PACK.rglob("*")), desc="manifest") if path.is_file() and path.name != "PACK_MANIFEST.csv"]
with (PACK / "PACK_MANIFEST.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=("path", "bytes", "sha256"))
    writer.writeheader()
    writer.writerows(manifest_rows)
summary = {"status": coverage["status"], "cells": len(coverage["cells"]), "visual_gaps": len(coverage["visual_gaps"]), "files": len(manifest_rows), "bytes": sum(r["bytes"] for r in manifest_rows),
           "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
fp.write_json_atomic(OUTPUT_ROOT / "run_summary.json", summary)
print(f"[g1_24_core_fault_pack_v3 done] {summary}", flush=True)
display(cells)
