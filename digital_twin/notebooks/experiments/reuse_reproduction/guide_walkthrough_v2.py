# %% [markdown]
# # Guide Walkthrough V2
#
# Reuse and reproduction study, experiment `guide_walkthrough_v2`, task card G1-16. This run executes every Python block of the v2 guides under `docs/guides/v2/` in order, each in a fresh namespace, and records its exit state, printed output and elapsed time, the digest of each guide, and every published file the guides name. The executed notebook is the guide's reproduction record. Protocol `research/studies/reuse_reproduction/protocols/guide_walkthrough_v2.md`.

# %% [markdown]
# ## Contents
#
# - [1. Setup & Provenance](#1-setup--provenance)
# - [2. Parameters](#2-parameters)
# - [3. Guide Inventory](#3-guide-inventory)
# - [4. Block Execution](#4-block-execution)
# - [5. Referenced Files](#5-referenced-files)
# - [6. Acceptance & Close-Out](#6-acceptance--close-out)

# %% [markdown]
# ## 1. Setup & Provenance
#
# ### 1.1 Imports & Environment
#
# The pinned kernel and the package harness.

# %%
# imports
import hashlib  # guide and file digests
import json  # records
import os  # environment knobs and attempt binding
import platform  # runtime identity
import re  # block and path extraction
import subprocess  # each guide block in its own interpreter
import sys  # interpreter identity
import time  # wall-clock per block
from pathlib import Path  # every path in this run

import matplotlib.pyplot as plt  # figures
import pandas as pd  # tables
from IPython.display import display  # dataframe display

import dtlib  # package root
from dtlib import acceptance, allocation, config, figures, perf, report, run, telemetry  # harness

NOTEBOOK_STARTED = time.perf_counter()
EXPERIMENT = "guide_walkthrough_v2"
STUDY = "reuse_reproduction"
TEAM_ROOT = Path(dtlib.__file__).resolve().parents[2]
report.defined("ENV", experiment=EXPERIMENT, study=STUDY, python=platform.python_version(), executable=sys.executable, pandas=pd.__version__, team_root=TEAM_ROOT)

# %% [markdown]
# ### 1.2 Allocation
#
# The guide blocks open stages unloaded and read tables, so the run needs no device arrays; it still runs inside a shard grant so the reproduction record names a scheduled allocation, and it reports the device it was granted.

# %%
# read the granted allocation
GRANTED = allocation.detect()
display(pd.DataFrame([{"job_id": GRANTED.job_id or "absent", "source": GRANTED.source, "shards": GRANTED.shards, "budget_mib": GRANTED.budget_mib, "cpus": GRANTED.cpus, "device_uuid": (GRANTED.device_uuids[0] if GRANTED.device_uuids else "absent")}]).T.rename(columns={0: "value"}))
if not (GRANTED.in_allocation and GRANTED.device_uuids):
    raise RuntimeError(f"no granted device (in_allocation={GRANTED.in_allocation}); run inside a shard grant")
report.defined("ALLOC", in_allocation=GRANTED.in_allocation, budget_mib=GRANTED.budget_mib, device=GRANTED.device_uuids[0])

# %% [markdown]
# ### 1.3 Attempt Binding & Seed
#
# The run binds to the attempt allocated for this experiment and seeds every library from the project seed.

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
# Compute sampling starts here and runs to the close-out cell.

# %%
# start the compute sampler bound to the granted device
SAMPLER = telemetry.Sampler(interval_s=float(os.environ.get("DT_TELEMETRY_INTERVAL_S", "5")), device_uuid=GRANTED.device_uuids[0]).start()
SAMPLER.set_phase("setup")
print(f"[TELEMETRY start] interval_s={SAMPLER.interval_s} device={SAMPLER.device_uuid} phase=setup")

# %% [markdown]
# ## 2. Parameters
#
# Every input and tunable from the common layer and this experiment's layer.

# %%
# resolve and freeze the configuration
K = config.Registry(EXPERIMENT, [TEAM_ROOT / "config" / "common" / "pipeline.yaml", TEAM_ROOT / "config" / "experiments" / f"{EXPERIMENT}.yaml"])
RUN_MODE = K.run_mode
GUIDE_DIR = TEAM_ROOT / K("GUIDE_WALKTHROUGH_DIR", "docs/guides/v2")
PRIVATE = re.compile(K("GUIDE_WALKTHROUGH_PRIVATE_PATTERN", r"/(?:data/scratch2?|home)/[A-Za-z0-9_.-]+"))
FIGURE_DPI = K("GUIDE_WALKTHROUGH_FIGURE_DPI", 150, int)
CONFIG_HASH = K.freeze()
RUN = run.Run.open(EXPERIMENT, WORKSPACE / "runs", CONFIG_HASH, run_mode=RUN_MODE, subdirs=("figures", "tables"), resolved_config_yaml=K.to_yaml())
ACCEPT = acceptance.Sheet(EXPERIMENT)
print(f"[PARAMS] mode={RUN_MODE} guide_dir={GUIDE_DIR} config_hash={CONFIG_HASH[:12]} run={RUN.run_id}")
print(f"[PARAMS] guides_present={GUIDE_DIR.is_dir()} private_pattern={PRIVATE.pattern} figure_dpi={FIGURE_DPI} run_dir={RUN.root}")

# %% [markdown]
# ## 3. Guide Inventory
#
# Each guide's digest, its Python blocks, and every absolute path it names, with any private folder it would leak.

# %%
# inventory the guides and their blocks
SAMPLER.set_phase("inventory")
GUIDES = sorted(GUIDE_DIR.glob("*.md"))
BLOCKS, NAMED = [], []
INVENTORY_STAGE = report.start("INVENTORY", guides=len(GUIDES), guide_dir=GUIDE_DIR)
for guide in report.track(INVENTORY_STAGE, GUIDES, total=len(GUIDES)):
    text = guide.read_text(encoding="utf-8")
    for index, code in enumerate(re.findall(r"```python\n(.*?)```", text, re.S)):
        BLOCKS.append({"guide": guide.name, "block": index, "code": code, "lines": code.count("\n")})
    NAMED += [{"guide": guide.name, "path": p} for p in sorted(set(re.findall(r"/data/[A-Za-z0-9_./-]+", text)))]
INVENTORY = pd.DataFrame([{"guide": g.name, "sha256": hashlib.sha256(g.read_bytes()).hexdigest(), "bytes": g.stat().st_size, "blocks": sum(b["guide"] == g.name for b in BLOCKS), "private_paths": len(PRIVATE.findall(g.read_text(encoding="utf-8")))} for g in GUIDES])
INVENTORY.to_csv(RUN.dir("tables") / "guides.csv", index=False)
display(INVENTORY)
print(f"[INVENTORY] guides={len(GUIDES)} blocks={len(BLOCKS)} named_paths={len(NAMED)} private_paths={int(INVENTORY['private_paths'].sum())}")
INVENTORY_STAGE.done(blocks=len(BLOCKS), named_paths=len(NAMED))

# %% [markdown]
# ## 4. Block Execution
#
# Each block runs from the package root with `src` on the path as its own Python process, the way a reader would paste it, with its printed output captured; a failing block records its traceback and the run continues so every block is judged.

# %%
# execute every guide block in order, each as its own interpreter run of the script a reader would paste
SAMPLER.set_phase("blocks")
os.chdir(TEAM_ROOT)
BLOCK_ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(TEAM_ROOT / "src"), os.environ.get("PYTHONPATH", "")]))}
BLOCK_STAGE = report.start("BLOCKS", blocks=len(BLOCKS), interpreter=sys.executable, cwd=TEAM_ROOT)
RESULTS = []
for block in report.track(BLOCK_STAGE, BLOCKS, total=len(BLOCKS)):
    script = RUN.write_text(RUN.dir("blocks") / f"{Path(block['guide']).stem}_{block['block']:02d}.py", block["code"], role="guide_block", origin="guide")
    started = time.perf_counter()
    done = subprocess.run([sys.executable, str(script)], cwd=TEAM_ROOT, env=BLOCK_ENV, capture_output=True, text=True, check=False)
    status = "PASS" if done.returncode == 0 else "FAIL"
    # a passing block is judged on what it prints; a failing one also keeps its traceback
    output = done.stdout + (done.stderr if done.returncode else "")
    RESULTS.append({"guide": block["guide"], "block": block["block"], "status": status, "returncode": done.returncode, "elapsed_s": round(time.perf_counter() - started, 3), "output_lines": output.count("\n"), "output_sha256": hashlib.sha256(output.encode()).hexdigest(), "output": output})
    print(f"[BLOCK {status}] {block['guide']}#{block['block']} elapsed_s={RESULTS[-1]['elapsed_s']} output_lines={RESULTS[-1]['output_lines']}")
    print("\n".join("    " + line for line in output.splitlines()[:12]))
BLOCK_TABLE = pd.DataFrame(RESULTS)
BLOCK_TABLE.drop(columns=["output"]).to_csv(RUN.dir("tables") / "blocks.csv", index=False)
RUN.write_json(RUN.dir("tables") / "block_outputs.json", RESULTS, role="table")
BLOCK_STAGE.done(passed=int((BLOCK_TABLE["status"] == "PASS").sum()), failed=int((BLOCK_TABLE["status"] == "FAIL").sum()))
display(BLOCK_TABLE.drop(columns=["output"]))

# %% [markdown]
# ## 5. Referenced Files
#
# Every absolute path a guide names must exist; the figure shows each guide's blocks by state and its named paths by existence.

# %%
# check every named path and draw the summary figure
SAMPLER.set_phase("references")
REFS = pd.DataFrame([{**n, "exists": Path(n["path"].rstrip(".,)")).exists()} for n in NAMED])
REFS.to_csv(RUN.dir("tables") / "named_paths.csv", index=False)
display(REFS)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
per_guide = BLOCK_TABLE.groupby(["guide", "status"]).size().unstack(fill_value=0)
per_guide.plot.barh(ax=axes[0], stacked=True, color=[figures.ACCENT if c == "PASS" else "#ff6b6b" for c in per_guide.columns])
axes[0].set_title("guide blocks by state")
refs_guide = REFS.groupby(["guide", "exists"]).size().unstack(fill_value=0)
refs_guide.plot.barh(ax=axes[1], stacked=True, color=["#ff6b6b" if not c else figures.ACCENT for c in refs_guide.columns])
axes[1].set_title("named paths by existence")
FIG_SUMMARY = figures.publish(fig, RUN.dir("figures") / "guide_walkthrough.png", subject="each v2 guide's Python blocks by execution state and its named absolute paths by existence", sidecar={"blocks": BLOCK_TABLE.drop(columns=["output"]).to_dict(orient="records"), "named_paths": REFS.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[REFERENCES] named={len(REFS)} missing={int((~REFS['exists']).sum())} figure={FIG_SUMMARY}")

# %% [markdown]
# ## 6. Acceptance & Close-Out
#
# ### 6.1 Acceptance
#
# The G1-16 acceptance: the guide's own commands run, with no private folder, and every file they name exists.

# %%
# record the acceptance criteria
ACCEPT.record("GW-01", "Every Python block of every v2 guide runs to completion from the package root", passed=bool(len(BLOCK_TABLE)) and bool((BLOCK_TABLE["status"] == "PASS").all()), measured=f"blocks={len(BLOCK_TABLE)} passed={int((BLOCK_TABLE['status'] == 'PASS').sum())}", evidence="tables/blocks.csv")
ACCEPT.record("GW-02", "No guide names a private home or scratch folder", passed=int(INVENTORY["private_paths"].sum()) == 0, measured=f"private_paths={int(INVENTORY['private_paths'].sum())}", evidence="tables/guides.csv")
ACCEPT.record("GW-03", "Every absolute path a guide names exists", passed=bool(REFS["exists"].all()), measured=f"named={len(REFS)} missing={int((~REFS['exists']).sum())}", evidence="tables/named_paths.csv")
display(ACCEPT.frame())
ACCEPTANCE_PATH = RUN.write_json(RUN.dir("reports") / "acceptance.json", ACCEPT.payload(), role="report")
print(f"[ACCEPTANCE] green={ACCEPT.green} counts={ACCEPT.counts} path={ACCEPTANCE_PATH}")

# %% [markdown]
# ### 6.2 Compute
#
# Compute across the phases, from the sampler.

# %%
# stop the sampler and plot compute across the phases
SAMPLES = SAMPLER.stop()
TELEMETRY_PATH = SAMPLER.write(RUN.dir("reports") / "telemetry.parquet")
PHASES = perf.phase_table(SAMPLES)
display(PHASES)
FIGURE_COMPUTE = figures.publish(figures.compute_plot(SAMPLES, title=f"Compute across {EXPERIMENT} phases"), RUN.dir("figures") / "compute_usage.png", subject="processor, device, device memory, host memory, disk and network across every phase", sidecar={"phases": PHASES.to_dict(orient="records")}, dpi=FIGURE_DPI)
print(f"[TELEMETRY] samples={len(SAMPLES)} phases={len(PHASES)} peak_gpu_mib={SAMPLER.peak_gpu_mib():,.0f} figure={FIGURE_COMPUTE}")

# %% [markdown]
# ### 6.3 Close-Out
#
# The headline numbers and the artifact paths a reviewer needs.

# %%
# close the run with the headline numbers and artifact paths
ELAPSED_S = time.perf_counter() - NOTEBOOK_STARTED
SUMMARY = {**RUN.identity(), "attempt": ATTEMPT["attempt_id"], "protocol_sha256": ATTEMPT["protocol_sha256"], "guides": len(GUIDES), "blocks": len(BLOCK_TABLE), "blocks_passed": int((BLOCK_TABLE["status"] == "PASS").sum()),
           "named_paths": len(REFS), "named_missing": int((~REFS["exists"]).sum()), "acceptance_green": ACCEPT.green, "acceptance_counts": ACCEPT.counts, "device_uuid": GRANTED.device_uuids[0], "elapsed_s": round(ELAPSED_S, 1)}
SUMMARY_PATH = RUN.write_json(RUN.dir("reports") / "run_summary.json", SUMMARY, role="report")
display(pd.DataFrame([SUMMARY]).T.rename(columns={0: "value"}))
print(f"[{EXPERIMENT} done] green={ACCEPT.green} blocks={SUMMARY['blocks_passed']}/{SUMMARY['blocks']} named_missing={SUMMARY['named_missing']} elapsed_s={ELAPSED_S:.1f} summary={SUMMARY_PATH}")
