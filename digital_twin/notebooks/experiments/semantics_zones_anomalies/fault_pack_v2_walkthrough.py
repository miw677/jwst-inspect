# %% [markdown]
# # 1. Fault Pack v2 Walkthrough
# Follow fault pack v2 from the pinned JWST v2 scene to the anomaly scene with every gated damage built in, through every stage's own notebook and run record, without rerunning any of them.
#
# ## Contents
# - [1. Fault Pack v2 Walkthrough](#1-fault-pack-v2-walkthrough)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Start](#3-start)
# - [4. Flow](#4-flow)
# - [5. Progress](#5-progress)
# - [6. Steps](#6-steps)
# - [7. End](#7-end)
# - [8. Another Telescope](#8-another-telescope)
# - [9. Results & Summary](#9-results--summary)
#
# **Goal:** one place to follow the whole pack: where it starts, how the stages depend on each other, how far each has got, what each found, what the damaged scene looks like, and how to repeat everything for another telescope.
# **Deliverables:** the dependency graph, the checkpoint timeline, the link verification and progress tables, one panel per stage with its key figure and headline numbers, the end scene, the reproduction recipe for the selected target, and a compute plot.
# **Acceptance:** every linked attempt, notebook, table and figure exists and matches its recorded sha256, every cited decision is in the decision log, and in full mode every stage carries a card with a sealed record.
#
# The pipeline comes from `config/fault_pack_v2/pipeline.yaml` and each stage's details from its card under `config/fault_pack_v2/stages/`, written by the lane that owns the stage. Each stage's own executed notebook stays the proof of its run; this notebook links to it.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this notebook uses, each with its role.
print('[fault_pack_v2_walkthrough] Load the libraries this notebook uses, each with its role', flush=True)
import json  # summaries and sidecars
import os  # documented knobs
import subprocess  # device query
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # healthy-against-damaged differences on the allocated GPU
import matplotlib.image as mpimg  # stage figures and renders
import matplotlib.pyplot as plt  # flow graph and panels
import numpy as np  # host arrays
import pandas as pd  # index tables
import psutil  # host resources
import yaml  # damage profiles and preview manifests
from IPython.display import Markdown, display  # generated stage headings and tables
from tqdm.auto import tqdm  # loop progress

import dtlib  # locate the package
from dtlib import damage_sources as ds  # digests
from dtlib import stage_cards as sc  # pipeline, cards and link verification
from dtlib import telemetry  # background compute sampler

print(f"[walkthrough imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} stage_cards={sc.__file__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every path and limit is a knob with its default here; the target knob selects which telescope the reproduction recipe is written for.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
PIPELINE_PATH = PACKAGE_ROOT / os.environ.get("DT_WALKTHROUGH_PIPELINE", "config/fault_pack_v2/pipeline.yaml")
CARDS_DIR = PACKAGE_ROOT / os.environ.get("DT_WALKTHROUGH_CARDS", "config/fault_pack_v2/stages")
PREVIEWS_DIR = PACKAGE_ROOT / os.environ.get("DT_WALKTHROUGH_PREVIEWS", "config/fault_pack_v2/previews")
TARGET = os.environ.get("DT_WALKTHROUGH_TARGET", "jwst")
ASSETS = Path(os.environ.get("DT_SHARED_ASSETS", "/data/shared/assets"))
DECISIONS_PATH = Path(os.environ.get("DT_DECISIONS_FILE", "/data/groups/digital_twin/decisions.md"))
EXECUTIONS = sc.executions_root()
POLL_S = float(os.environ.get("DT_WALKTHROUGH_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
FIG_COLUMNS = int(os.environ.get("DT_WALKTHROUGH_FIG_COLUMNS", "3"))  # images per row in the start and end panels
DIFF_LEVEL = float(os.environ.get("DT_WALKTHROUGH_DIFF_LEVEL", str(1 / 255)))  # smallest per-channel change counted as a changed pixel, one 8-bit level by default
DECISION_CHARS = int(os.environ.get("DT_WALKTHROUGH_DECISION_CHARS", "240"))  # decision text shown per row; the full text stays in the decision log
STRICT = RUN_MODE == "full"  # full mode gates completeness and sealing; test mode reports them
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
TABLES, FIGURES = OUTPUT_ROOT / "tables", OUTPUT_ROOT / "figures"
for folder in tqdm((TABLES, FIGURES), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[walkthrough params] run_mode={RUN_MODE} strict={STRICT} target={TARGET} attempt={ATTEMPT_ROOT}", flush=True)
print(f"[walkthrough params] pipeline={PIPELINE_PATH} cards={CARDS_DIR} previews={PREVIEWS_DIR} executions={EXECUTIONS} assets={ASSETS} decisions={DECISIONS_PATH}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU the image differences run on and start sampling CPU, memory, device, disk and network.

# %%
# Check the allocation and start the sampler.
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
print(f"[walkthrough device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()} smi='{smi}'", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("inputs")
print(f"[walkthrough compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ### 2.4 Pipeline, Cards & Decisions
# Load the pipeline and every stage card, and read the decision log the cards cite.

# %%
# Load the pipeline, the stage cards and the decision log.
pipeline = sc.load_pipeline(PIPELINE_PATH)
stages = {s["id"]: s for s in pipeline["stages"]}
cards = sc.load_cards(CARDS_DIR, pipeline)
decisions = sc.decisions(DECISIONS_PATH)
print(f"[walkthrough pipeline] {len(stages)} stages in dependency order: {', '.join(pipeline['order'])}", flush=True)
print(f"[walkthrough cards] {len(cards)} of {len(stages)} stages carry a card: {sorted(cards)}; pending: {sorted(set(stages) - set(cards))}", flush=True)
print(f"[walkthrough decisions] {len(decisions)} decisions read from {DECISIONS_PATH}", flush=True)


def primary_run(card, target=TARGET):
    """The run a card marks primary for a target, else its first run, else None."""
    runs = card["runs"].get(target, [])
    return next((r for r in runs if r.get("primary")), runs[0] if runs else None)


def decision_text(did):
    """A decision's date and text, shortened for a table row."""
    entry = decisions.get(did)
    return f"{entry['date']} {entry['text'][:DECISION_CHARS]}" if entry else "not in the decision log"


# %% [markdown]
# ## 3. Start
# The pack begins from the published JWST v2 scene. Verify the pin against its publication record and show the healthy views.

# %% [markdown]
# ### 3.1 Pinned Scene
# Read the publication record of the pinned version, check its manifest digest, and check each healthy view against the manifest.

# %%
# Verify the pinned start scene.
start = pipeline["start_scene"]
version_root = ASSETS / start["deliverable"] / "versions" / start["version"]
publication = json.loads((version_root / "PUBLICATION.json").read_text())
manifest_path = version_root / "PUBLICATION_MANIFEST.csv"
manifest_sha = ds.sha256_file(manifest_path)
manifest = pd.read_csv(manifest_path).set_index("path")
print(f"[walkthrough start] {start['deliverable']} {start['version']} at {version_root}; request {publication.get('request_id')}", flush=True)
print(f"[walkthrough start] manifest sha256 {manifest_sha[:16]} against the publication's {publication['manifest_sha256'][:16]}: {'match' if manifest_sha == publication['manifest_sha256'] else 'MISMATCH'}", flush=True)
print(f"[walkthrough start] pin decision {start['pin_decision']}: {decision_text(start['pin_decision'])}", flush=True)
healthy_rows = []
for rel in tqdm(start["healthy_renders"], desc="healthy views"):
    found = ds.sha256_file(version_root / rel)
    healthy_rows.append({"view": rel, "sha256": found, "in_manifest": rel in manifest.index, "match": rel in manifest.index and manifest.loc[rel, "sha256"] == found})
healthy = pd.DataFrame(healthy_rows)
print(f"[walkthrough start] healthy views verified against the manifest: {int(healthy.match.sum())} of {len(healthy)}", flush=True)
display(healthy)

# %% [markdown]
# ### 3.2 Healthy Views
# The healthy scene from the views the end section compares against.

# %%
# Show the healthy views.
print('[fault_pack_v2_walkthrough] Show the healthy views', flush=True)
cols = min(FIG_COLUMNS, len(healthy))
figure, axes = plt.subplots(1, cols, figsize=(5 * cols, 4), squeeze=False)
for axis, rel in zip(axes.ravel(), start["healthy_renders"], strict=False):
    axis.imshow(mpimg.imread(version_root / rel))
    axis.set_title(rel.split("/", 1)[1], fontsize=8)
    axis.axis("off")
figure.tight_layout()
plt.show()
print(f"[walkthrough start] showed {cols} healthy views of {start['deliverable']} {start['version']}", flush=True)

# %% [markdown]
# ## 4. Flow
# How the stages depend on each other, and which checkpoint approved what.

# %% [markdown]
# ### 4.1 Dependency Graph
# Each box is a stage, drawn in the column of its longest upstream chain and coloured by its card's approval state (approved, held, test only, pending, not applicable or stopped), or as having no card yet.

# %%
# Draw the dependency graph from the pipeline and the cards.
print('[fault_pack_v2_walkthrough] Draw the dependency graph from the pipeline and the cards', flush=True)
sampler.set_phase("flow")
cols_of = sc.depth(pipeline["stages"])
rows_of, used = {}, {}
# within a column, stages sit in the order of their upstream stages' mean row, which keeps arrows from crossing where it can
for column in tqdm(sorted(set(cols_of.values())), desc='fault_pack_v2_walkthrough: Draw the dependency graph from th', leave=False):
    members = [sid for sid in pipeline["order"] if cols_of[sid] == column]
    members.sort(key=lambda sid: np.mean([rows_of[u] for u in stages[sid]["upstream"]]) if stages[sid]["upstream"] else 0.0)
    for row, sid in enumerate(members):
        rows_of[sid] = row
    used[column] = len(members)


def status(sid):
    """The approval state the stage's card records, or no card."""
    return cards[sid]["approval"]["state"] if sid in cards else "no card"


colours = dict(zip((*sc.APPROVAL_STATES, "no card"), ("#76b900", "#d9822b", "#c9a227", "#9e9e9e", "#6f9fd8", "#c0392b", "#e6e6e6"), strict=True))
figure, axis = plt.subplots(figsize=(17, 7))
axis.set_xlim(-0.6, max(cols_of.values()) + 0.6)
axis.set_ylim(-max(used.values()) + 0.4, 0.6)
boxes = {sid: axis.text(cols_of[sid], -rows_of[sid], f"{stages[sid]['title']}\n{stages[sid]['owner']}, {stages[sid]['checkpoint'] or 'no checkpoint'}", ha="center", va="center", fontsize=7, zorder=3,
                        bbox={"boxstyle": "round", "fc": colours[status(sid)], "ec": "#3a3a3a", "alpha": 0.95}) for sid in pipeline["order"]}
figure.canvas.draw()
# arrows run from the right edge of the upstream box to the left edge of the stage box
for sid in pipeline["order"]:
    for up in stages[sid]["upstream"]:
        axis.annotate("", xy=(0, 0.5), xycoords=boxes[sid], xytext=(1, 0.5), textcoords=boxes[up], arrowprops={"arrowstyle": "->", "color": "#3a3a3a", "lw": 0.7, "alpha": 0.7}, zorder=1)
for name, colour in colours.items():
    axis.scatter([], [], color=colour, label=name, s=80)
axis.legend(loc="lower right", fontsize=8)
axis.axis("off")
axis.set_title(f"Fault pack v2 stages, {start['deliverable']} {start['version']} to {pipeline['end_scene']['deliverable']} {pipeline['end_scene']['version']}")
figure.tight_layout()
figure.savefig(FIGURES / "flow.png", dpi=110)
(FIGURES / "flow.sidecar.json").write_text(json.dumps({"pipeline": str(PIPELINE_PATH), "pipeline_sha256": ds.sha256_file(PIPELINE_PATH), "status": {sid: status(sid) for sid in pipeline["order"]},
                                                       "column": cols_of, "cards": {sid: c["card_sha256"] for sid, c in cards.items()}}, indent=2))
plt.show()
print(f"[walkthrough flow] wrote {FIGURES / 'flow.png'}; status counts {pd.Series({sid: status(sid) for sid in pipeline['order']}).value_counts().to_dict()}", flush=True)

# %% [markdown]
# ### 4.2 Checkpoint Timeline
# Each checkpoint, the stages it stops, and the decisions their cards cite, with each decision's date and text from the log.

# %%
# Tabulate the checkpoints and their decisions.
timeline_rows = []
for cpt in tqdm(pipeline["checkpoints"], desc='fault_pack_v2_walkthrough: Tabulate the checkpoints and thei', leave=False):
    held = [sid for sid in pipeline["order"] if stages[sid]["checkpoint"] == cpt["id"]]
    cited = sorted({d for sid in held if sid in cards for d in cards[sid]["checkpoint"].get("decisions") or []}, key=lambda d: int(d.rsplit("-", 1)[1]))
    timeline_rows.append({"checkpoint": cpt["id"], "title": cpt["title"], "stages": ", ".join(held), "decisions": ", ".join(cited) or "none yet",
                          "first_date": min((decisions[d]["date"] for d in cited if d in decisions), default=""), "missing_from_log": ", ".join(d for d in cited if d not in decisions)})
timeline = pd.DataFrame(timeline_rows)
timeline.to_csv(TABLES / "checkpoint_timeline.csv", index=False)
print(f"[walkthrough timeline] {len(timeline)} checkpoints; {int((timeline.decisions != 'none yet').sum())} with cited decisions", flush=True)
display(timeline)
cited_all = sorted({d for c in cards.values() for d in c["checkpoint"].get("decisions") or []}, key=lambda d: int(d.rsplit("-", 1)[1]))
display(pd.DataFrame([{"decision": d, "text": decision_text(d)} for d in cited_all]))

# %% [markdown]
# ## 5. Progress
# Verify every link the cards make and tabulate how far each stage has got.

# %% [markdown]
# ### 5.1 Link Verification
# For every run of every card: its attempt or sealed record exists, its executed notebook and proof set are present, and each recorded digest matches the file now.

# %%
# Verify the links of every run.
sampler.set_phase("links")
link_rows, digest_rows = [], []
for sid, card in tqdm(cards.items(), desc="cards"):
    for target, runs in card["runs"].items():
        for run in runs:
            stem = Path(run.get("notebook", card["notebook"])).stem
            root = sc.run_root(run, EXECUTIONS)
            executed = root / "exports" / stem / f"{stem}.ipynb"
            proof = sc.proof_set(PACKAGE_ROOT, run.get("proof_set"))
            checks = sc.verify_digests(root, run.get("digests", {}))
            digest_rows += [{"stage": sid, "target": target, "attempt": run["attempt"], **c} for c in checks]
            link_rows.append({"stage": sid, "target": target, "attempt": run["attempt"], "role": run["role"], "root_exists": root.is_dir(), "sealed": bool(run.get("sealed_record")),
                              "executed_notebook": executed.is_file(), **proof, "digests": len(checks), "digest_mismatches": sum(not c["match"] for c in checks)})
            print(f"[walkthrough links] {sid} {target} {run['attempt']} role={run['role']} root={root.is_dir()} executed={executed.is_file()} proof={proof['proof_set']} digests {len(checks)} mismatches {link_rows[-1]['digest_mismatches']}", flush=True)
links = pd.DataFrame(link_rows)
digests = pd.DataFrame(digest_rows, columns=["stage", "target", "attempt", "artifact", "recorded", "found", "match", "via"])
links.to_csv(TABLES / "links.csv", index=False)
digests.to_csv(TABLES / "digests.csv", index=False)
print(f"[walkthrough links] {len(links)} runs, {len(digests)} digests, {int((~digests.match).sum())} mismatches, {int((digests.via == 'seal_manifest').sum())} matched through the seal manifest's source digest, {int((~links.root_exists).sum())} missing roots", flush=True)
display(links)

# %% [markdown]
# ### 5.2 Progress Table
# One row per pipeline stage: owner, checkpoint, card, primary run for the selected target, gates passed of total, and the failing gates by name.

# %%
# Tabulate progress per stage.
progress_rows, gate_cache = [], {}
for sid in tqdm(pipeline["order"], desc='fault_pack_v2_walkthrough: Tabulate progress per stage', leave=False):
    card = cards.get(sid)
    row = {"stage": sid, "title": stages[sid]["title"], "owner": stages[sid]["owner"], "checkpoint": stages[sid]["checkpoint"], "status": status(sid),
           "approval_detail": (card or {}).get("approval", {}).get("detail", ""), "approval_decisions": ", ".join((card or {}).get("approval", {}).get("decisions", []))}
    run = primary_run(card) if card else None
    if run is not None:
        root = sc.run_root(run, EXECUTIONS)
        gates = sc.read_gates(root, card["gates"]) if card.get("gates") else {"passed": None, "total": None, "failing": []}
        gate_cache[sid] = gates
        row |= {"primary_attempt": run["attempt"], "role": run["role"], "gates_passed": gates["passed"], "gates_total": gates["total"], "failing_gates": "; ".join(gates["failing"]),
                "targets": ", ".join(f"{t} {len(r)}" for t, r in card["runs"].items()), "sealed": any(r.get("sealed_record") for rs in card["runs"].values() for r in rs)}
    progress_rows.append(row)
progress = pd.DataFrame(progress_rows)
progress.to_csv(TABLES / "progress.csv", index=False)
print(f"[walkthrough progress] {len(progress)} stages: {progress.status.value_counts().to_dict()}; gates passed {int(progress.gates_passed.fillna(0).sum())} of {int(progress.gates_total.fillna(0).sum())} over the carded primary runs", flush=True)
display(progress)

# %% [markdown]
# ## 6. Steps
# One panel per stage in dependency order: what it is, its checkpoint decisions, where its notebook and runs are, its headline numbers read from its own artifacts, and its key figure. A stage without a card shows its owner and that it has no card yet.

# %%
# Show one panel per stage, its heading generated from the pipeline.
sampler.set_phase("steps")
headline_rows = []
for index, sid in enumerate(tqdm(pipeline["order"], desc="stage panels"), start=1):
    stage, card = stages[sid], cards.get(sid)
    display(Markdown(f"### 6.{index} {stage['title']}"))
    if card is None:
        display(Markdown(f"No stage card yet. Owner {stage['owner']}; checkpoint {stage['checkpoint'] or 'none'}; upstream {', '.join(stage['upstream']) or 'none'}."))
        print(f"[walkthrough step] {sid} no card, owner {stage['owner']}", flush=True)
        continue
    run = primary_run(card)
    approval = card["approval"]
    lines = [f"Owner {card['owner']}, task card {card['task_card']}, checkpoint {card['checkpoint']['id']}.", f"Notebook `{card['notebook']}`, entry point `{card['entry_point']}`, target knob `{card['target_knob']}`.",
             f"Approval: {approval['state']}" + (f" ({approval['detail']})" if approval.get("detail") else "") + f", decisions {', '.join(approval['decisions']) or 'none'}. {approval.get('note', '')}"]
    print(f"[walkthrough step] {sid} approval {approval['state']} decisions {approval['decisions']}", flush=True)
    lines += [f"{d}: {decision_text(d)}" for d in card["checkpoint"].get("decisions") or []]
    if card.get("note"):
        lines.append(card["note"])
    display(Markdown("\n\n".join(lines)))
    display(links[links.stage == sid][["target", "attempt", "role", "proof_set", "executed_notebook", "sealed", "digest_mismatches"]])
    if run is None:
        print(f"[walkthrough step] {sid} carries no {TARGET} run", flush=True)
        continue
    root = sc.run_root(run, EXECUTIONS)
    for entry in card.get("headline") or []:
        headline_rows.append({"stage": sid, "label": entry["label"], "value": sc.read_value(root, entry), "source": f"{run['attempt']}/{entry['file']}"})
    display(pd.DataFrame([r for r in headline_rows if r["stage"] == sid]))
    if card.get("figure") and (root / card["figure"]).is_file():
        figure, axis = plt.subplots(figsize=(12, 6))
        axis.imshow(mpimg.imread(root / card["figure"]))
        axis.set_title(f"{stage['title']}: {run['attempt']}/{card['figure']}", fontsize=9)
        axis.axis("off")
        plt.show()
    gates = gate_cache.get(sid, {})
    print(f"[walkthrough step] {sid} primary {run['attempt']} gates {gates.get('passed')} of {gates.get('total')} headline values {sum(r['stage'] == sid for r in headline_rows)}", flush=True)
headlines = pd.DataFrame(headline_rows)
headlines.to_csv(TABLES / "headlines.csv", index=False)

# %% [markdown]
# ## 7. End
# The anomaly scene with every gated damage built in, beside the healthy scene from the same view. Until the anomaly scenes are carded, show what the current preview carries and what it leaves out.

# %% [markdown]
# ### 7.1 Combined Scene
# When the anomaly-scene card lists matched healthy and damaged renders, compute their difference on the GPU and show the three side by side.

# %%
# Show the end scene beside the healthy scene, or report it pending.
sampler.set_phase("end")
end_card = cards.get("anomaly_scenes")
end_run = primary_run(end_card) if end_card else None
pairs = (end_card or {}).get("renders") or []
if end_run is None or not pairs:
    print(f"[walkthrough end] the anomaly scenes are not carded with renders yet (owner {stages['anomaly_scenes']['owner']}, checkpoint {stages['anomaly_scenes']['checkpoint']}); section 7.2 shows the current preview inputs", flush=True)
else:
    end_root = sc.run_root(end_run, EXECUTIONS)
    diff_rows = []
    for pair in tqdm(pairs, desc="end views"):
        before = cp.asarray(mpimg.imread(end_root / pair["healthy"])[..., :3], dtype=cp.float32)
        after = cp.asarray(mpimg.imread(end_root / pair["damaged"])[..., :3], dtype=cp.float32)
        if before.shape != after.shape:
            raise RuntimeError(f"{pair['view']}: healthy {before.shape} and damaged {after.shape} renders differ in size")
        change = cp.abs(after - before).max(axis=2)
        diff_rows.append({"view": pair["view"], "changed_pixels": int((change > DIFF_LEVEL).sum()), "max_change": float(change.max()), "pixels": int(change.size)})
        figure, axes = plt.subplots(1, 3, figsize=(16, 5))
        for axis, image, title in zip(axes, (cp.asnumpy(before), cp.asnumpy(after), cp.asnumpy(change)), ("healthy", "damaged", "difference"), strict=True):
            axis.imshow(image, cmap=None if image.ndim == 3 else "magma")
            axis.set_title(f"{pair['view']}: {title}", fontsize=9)
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(FIGURES / f"end_{pair['view']}.png", dpi=110)
        plt.show()
        print(f"[walkthrough end] {pair['view']}: {diff_rows[-1]['changed_pixels']} of {diff_rows[-1]['pixels']} pixels changed by more than {DIFF_LEVEL:.4f}", flush=True)
    pd.DataFrame(diff_rows).to_csv(TABLES / "end_differences.csv", index=False)
    (FIGURES / "end.sidecar.json").write_text(json.dumps({"attempt": end_run["attempt"], "diff_level": DIFF_LEVEL, "views": diff_rows}, indent=2))

# %% [markdown]
# ### 7.2 Preview Inputs & Iterations
# Each preview manifest lists the damage results it builds onto the scene, their approvals and open issues, and the families it leaves out with the reason; preview records added by the composer show how the scene evolved.

# %%
# Show the preview manifests and any preview records.
manifests = sorted(PREVIEWS_DIR.glob("*.yaml"))
for path in tqdm(manifests, desc="preview manifests"):
    m = yaml.safe_load(path.read_text(encoding="utf-8"))
    print(f"[walkthrough preview] {m['preview']} supplied by {m['supplied_by']}, provisional={m['provisional']}, scene {m['scene']['deliverable']} {m['scene']['version']}; {path.name} sha256 {ds.sha256_file(path)[:16]}", flush=True)
    drawn = pd.DataFrame([{"family": f["family"], "site": f["site"], "decisions": ", ".join(f["approval"]["decisions"]), "attempt": f["attempt"],
                           "already_rendered": (f.get("already_rendered") or {}).get("attempt", ""), "open_issues": " | ".join(f.get("open_issues") or [])} for f in m["families"]])
    display(drawn)
    display(pd.DataFrame(m["not_drawn"]))
preview_card = cards.get("previews")
records = [sc.run_root(r, EXECUTIONS) / "outputs/preview_record.json" for rs in (preview_card or {"runs": {}})["runs"].values() for r in rs]
records = [r for r in records if r.is_file()]
print(f"[walkthrough preview] {len(manifests)} manifests, {len(records)} preview records", flush=True)
for rec in records:
    display(pd.json_normalize(json.loads(rec.read_text())))

# %% [markdown]
# ## 8. Another Telescope
# The ordered recipe to rebuild the pack for the selected target from configuration, and what that target still lacks. Set `DT_WALKTHROUGH_TARGET` to change the target.

# %% [markdown]
# ### 8.1 Target Inputs
# A target needs its adapter files, a damage profile and a pinned scene before any stage can run for it.

# %%
# Check the target's configuration.
sampler.set_phase("target")
target_dir = PACKAGE_ROOT / "config/targets" / TARGET
needs = {"damage_profile": target_dir / "damage_profile.yaml", "fault_registry": target_dir / "fault_registry.yaml"}
target_rows = [{"input": name, "path": str(path.relative_to(PACKAGE_ROOT)), "present": path.is_file()} for name, path in needs.items()]
profile = yaml.safe_load(needs["damage_profile"].read_text(encoding="utf-8")) if needs["damage_profile"].is_file() else None
target_table = pd.DataFrame(target_rows)
print(f"[walkthrough target] {TARGET}: {int(target_table.present.sum())} of {len(target_table)} configuration inputs present; damage profile {'read' if profile else 'missing, so no stage can resolve its host and material stack for this target yet'}", flush=True)
display(target_table)
if profile:
    families = profile.get("families", {})
    display(pd.DataFrame([{"family": k, **{f: v.get(f) for f in ("host", "applicable", "reason") if isinstance(v, dict)}} for k, v in families.items()]))

# %% [markdown]
# ### 8.2 Reproduction Recipe
# Every stage in dependency order with its notebook, entry point and target knob, and the runs that already exist for the target.

# %%
# Write the reproduction recipe for the target.
recipe_rows = []
for step, sid in tqdm(enumerate(pipeline["order"], start=1), desc='fault_pack_v2_walkthrough: Write the reproduction recipe for', leave=False):
    card = cards.get(sid)
    runs = card["runs"].get(TARGET, []) if card else []
    recipe_rows.append({"step": step, "stage": sid, "owner": stages[sid]["owner"], "notebook": card["notebook"] if card else "pending card", "entry_point": card["entry_point"] if card else "",
                        "target_knob": card["target_knob"] if card else "", "runs_for_target": ", ".join(r["attempt"] for r in runs), "upstream": ", ".join(stages[sid]["upstream"])})
recipe = pd.DataFrame(recipe_rows)
recipe.to_csv(TABLES / f"reproduction_recipe_{TARGET}.csv", index=False)
print(f"[walkthrough recipe] {TARGET}: {len(recipe)} steps, {int((recipe.runs_for_target != '').sum())} with runs for this target, {int((recipe.notebook == 'pending card').sum())} without a card; {TABLES / f'reproduction_recipe_{TARGET}.csv'}", flush=True)
display(recipe)

# %% [markdown]
# ## 9. Results & Summary
# Headline numbers, GPU cost per stage, this notebook's gates, its compute use and the summary.

# %% [markdown]
# ### 9.1 Headline Results
# Every headline value as read from its stage's own artifact.

# %%
# Show the headline results.
sampler.set_phase("results")
print(f"[walkthrough results] {len(headlines)} headline values from {headlines.stage.nunique() if len(headlines) else 0} stages", flush=True)
display(headlines)

# %% [markdown]
# ### 9.2 GPU Cost Per Stage
# Wall hours per run from the cost columns its card names in its own cost table (`elapsed_s` by default; the scene lanes name `launch_elapsed_s` once per launch), else the scheduler's elapsed time for the run's jobs, summed per stage with the source of each stage's hours.

# %%
# Sum the GPU wall time per stage and record where each run's hours came from.
cost_rows = []
for sid, card in tqdm(cards.items(), desc="cost"):
    for target, runs in card["runs"].items():
        for run in runs:
            got = sc.run_cost(sc.run_root(run, EXECUTIONS), run, card.get("cost"))
            cost_rows.append({"stage": sid, "target": target, "attempt": run["attempt"], "role": run["role"], "gpu_wall_h": None if got["wall_s"] is None else got["wall_s"] / 3600, **got})
            print(f"[walkthrough cost] {sid} {target} {run['attempt']} source={got['source']} wall_s={got['wall_s']} jobs={got['jobs'] or 'none'} {got['cost_note']}", flush=True)
cost = pd.DataFrame(cost_rows)
cost.to_csv(TABLES / "stage_cost.csv", index=False)
per_stage = cost.groupby("stage", sort=False).agg(gpu_wall_h=("gpu_wall_h", lambda v: v.sum(min_count=1)), runs=("attempt", "size"), runs_costed=("gpu_wall_h", "count"),
                                                  sources=("source", lambda v: "; ".join(f"{s} {n}" for s, n in v.value_counts().items())))
per_stage.to_csv(TABLES / "stage_cost_per_stage.csv")
for sid, row in per_stage.iterrows():
    print(f"[walkthrough cost] stage {sid}: {row.gpu_wall_h} h over {row.runs_costed} of {row.runs} runs; sources {row.sources}", flush=True)
print(f"[walkthrough cost] {int(cost.gpu_wall_h.notna().sum())} of {len(cost)} runs costed ({cost.source.value_counts().to_dict()}); GPU wall hours {cost.gpu_wall_h.sum():.2f}", flush=True)
display(per_stage)

# %% [markdown]
# ### 9.3 Gates
# Digests and cited decisions gate in both modes; completeness and sealing gate in full mode and are reported in test mode.

# %%
# Evaluate the gates.
cited_missing = sorted({d for c in cards.values() for d in (c["checkpoint"].get("decisions") or []) + c["approval"]["decisions"] if d not in decisions})
gate_rows = [
    {"gate": "start manifest digest matches its publication record", "value": float(manifest_sha != publication["manifest_sha256"]), "tolerance": 0.0, "gating": True},
    {"gate": "healthy views not matching the pinned manifest", "value": float((~healthy.match).sum()), "tolerance": 0.0, "gating": True},
    {"gate": "linked digests that do not match", "value": float((~digests.match).sum()), "tolerance": 0.0, "gating": True},
    {"gate": "run roots that do not exist", "value": float((~links.root_exists).sum()), "tolerance": 0.0, "gating": True},
    {"gate": "cited decisions missing from the log", "value": float(len(cited_missing)), "tolerance": 0.0, "gating": True},
    {"gate": "stages without a card", "value": float(len(set(stages) - set(cards))), "tolerance": 0.0, "gating": STRICT},
    {"gate": "primary runs without a sealed record", "value": float(sum(not (primary_run(c) or {}).get("sealed_record") for c in cards.values())), "tolerance": 0.0, "gating": STRICT},
]
gates_table = pd.DataFrame(gate_rows)
gates_table["pass"] = gates_table.value <= gates_table.tolerance
gates_table.to_csv(TABLES / "gates.csv", index=False)
gating = gates_table[gates_table.gating]
print(f"[walkthrough gates] gating {int(gating['pass'].sum())} of {len(gating)} pass; reported only {int((~gates_table.gating).sum())}; cited decisions missing {cited_missing}", flush=True)
display(gates_table)

# %% [markdown]
# ### 9.4 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and write the summary and the walkthrough index.

# %%
# Stop the sampler, draw the compute figure and write the summary.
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
index = links.merge(progress[["stage", "status", "checkpoint"]], on="stage", how="left")
index.to_csv(TABLES / "walkthrough_index.csv", index=False)
summary = {"run_mode": RUN_MODE, "target": TARGET, "stages": len(stages), "carded": sorted(cards), "pending": sorted(set(stages) - set(cards)), "runs": len(links), "digests": len(digests),
           "digest_mismatches": int((~digests.match).sum()), "gates_passed": int(gating["pass"].sum()), "gates": len(gating), "pipeline_sha256": ds.sha256_file(PIPELINE_PATH),
           "cards": {sid: c["card_sha256"] for sid, c in cards.items()}, "start_scene": {**start, "manifest_sha256": manifest_sha}, "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
plt.show()
print(f"[fault_pack_v2_walkthrough done] mode={RUN_MODE} target={TARGET} carded {len(cards)} of {len(stages)} stages, {len(links)} runs, {len(digests)} digests ({summary['digest_mismatches']} mismatches), gates {summary['gates_passed']}/{summary['gates']}, elapsed={summary['elapsed_s']}s", flush=True)
