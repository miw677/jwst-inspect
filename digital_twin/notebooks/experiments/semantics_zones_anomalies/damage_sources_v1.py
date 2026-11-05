# %% [markdown]
# # 1. Damage Sources
# Download, digest and read every public source that fault pack v2 calibrates its damage, thermal and fault models on or is judged against, plot the calibration data they hold, gather the real reference imagery, and write the MEM 3 trajectory files for the owner to run. No simulation runs here; this is the CP0 evidence.
#
# ## Contents
# - [1. Damage Sources](#1-damage-sources)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Downloads & Manifest](#3-downloads--manifest)
# - [4. Facts & Tables](#4-facts--tables)
# - [5. Calibration Data](#5-calibration-data)
# - [6. Reference Imagery](#6-reference-imagery)
# - [7. Impact Environment Inputs](#7-impact-environment-inputs)
# - [8. Gaps, Corrections & Staging](#8-gaps-corrections--staging)
#
# **Goal:** one auditable inventory of the measured and published values fault pack v2 rests on, each tied to its document, page and digest.
# **Deliverables:** the raw sources with a sha256 manifest, a facts table with page and snippet for every value, parsed tables, calibration figures with sidecars, a reference image gallery with licences, MEM 3 trajectory files and the administrator copy script.
# **Acceptance:** every catalog fact is found in its own document, every table parses, every figure carries a sidecar, and every gap is named.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import json  # sidecars and run summary
import os  # documented knobs
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # flux and hole-growth curves on the allocated GPU
import matplotlib.pyplot as plt  # calibration and reference figures
import numpy as np  # host-side arrays for plotting
import pandas as pd  # facts, tables and manifest
import psutil  # host resources
import yaml  # source catalog
from dateutil import parser as dateparser  # report dates in the impact record
from IPython.display import display  # tables in the executed notebook
from PIL import Image  # reference image sizes
from scipy.stats import chi2  # exact Poisson intervals
from tqdm.auto import tqdm  # loop progress

import dtlib  # locate the package
from dtlib import damage_sources as ds  # downloads, text, facts, tables and trajectories
from dtlib import telemetry  # background compute sampler

print(f"[sources imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__} yaml={yaml.__version__}", flush=True)
print(f"[sources imports] damage_sources={ds.__file__} telemetry={telemetry.__file__} psutil={psutil.__version__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob is read from the environment with its documented default; the attempt root comes from `tools/allocate_attempt.py`.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
CATALOG_PATH = PACKAGE_ROOT / os.environ.get("DT_DAMAGE_SOURCES", "config/damage/sources_v1.yaml")
CACHE_ATTEMPT = os.environ.get("DT_SOURCES_CACHE_ATTEMPT", "")  # a prior attempt whose verified downloads are reused; empty downloads everything
RENDER_DPI = int(os.environ.get("DT_SOURCES_RENDER_DPI", "110"))
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
MEM_START, MEM_STOP, MEM_STEP = os.environ.get("DT_MEM_START", "2026-10-01"), os.environ.get("DT_MEM_STOP", "2027-10-01"), os.environ.get("DT_MEM_STEP", "1d")
GRUEN_SPEED_KMS = float(os.environ.get("DT_GRUEN_SPEED_KMS", "20"))  # the constant impact speed arXiv:2512.10915 assumes
ENERGY_THRESHOLD_J = float(os.environ.get("DT_IMPACT_ENERGY_THRESHOLD_J", "1"))  # Moorhead et al. 2023: impacts of about 1 J are measurable
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
RAW_DATASET = os.environ.get("DT_RAW_DATASET", "damage_physics")
SHARED_RAW = Path(os.environ.get("DT_SHARED_RAW", "/data/shared/raw"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
RAW, TABLES, FIGURES, REFS, MEM_DIR, ADMIN = (OUTPUT_ROOT / name for name in ("raw", "tables", "figures", "reference_images", "mem3", "admin"))
for folder in tqdm((RAW, TABLES, FIGURES, REFS, MEM_DIR, ADMIN), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[sources params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} catalog={CATALOG_PATH} dpi={RENDER_DPI}", flush=True)
print(f"[sources params] mem_span={MEM_START}..{MEM_STOP} step={MEM_STEP} gruen_speed_kms={GRUEN_SPEED_KMS} energy_threshold_j={ENERGY_THRESHOLD_J}", flush=True)

# %% [markdown]
# ### 2.3 Device & Compute Sampler
# Assert the scheduled GPU the curves run on, and start sampling CPU, memory, device, disk and network for the closing compute figure.

# %%
# Check the allocation and start the sampler.
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
print(f"[sources device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()}", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("downloads")
print(f"[sources compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Downloads & Manifest
# Fetch every catalog source into the attempt, record URL, retrieved-at, bytes and sha256 per file, and display the inventory.

# %% [markdown]
# ### 3.1 Source Catalog
# Read the catalog and show what each source is used for and under which licence.

# %%
# Load the catalog.
catalog = yaml.safe_load(CATALOG_PATH.read_text())
sources = {s["id"]: s for s in catalog["sources"]}
inventory = pd.DataFrame([{"id": s["id"], "group": s["group"], "kind": s["kind"], "citation": s["citation"], "licence": s["licence"], "use": s["use"]} for s in catalog["sources"]])
print(f"[sources catalog] schema={catalog['schema']} sources={len(sources)} groups={sorted(inventory.group.unique())}", flush=True)
display(inventory)

# %% [markdown]
# ### 3.2 Fetch
# Download each source; the large NASA PCoE battery archive is skipped in test mode only.

# %%
# Download every source with a manifest row per file.
suffix = {"pdf": ".pdf", "html": ".html", "zip": ".zip"}
cache = pd.read_csv(Path(CACHE_ATTEMPT) / "outputs/tables/source_manifest.csv") if CACHE_ATTEMPT else None
print(f"[sources fetch] cache attempt={CACHE_ATTEMPT or 'none'} rows={0 if cache is None else len(cache)}", flush=True)
manifest_rows, documents = [], {}
for source in tqdm(catalog["sources"], desc="sources"):
    if RUN_MODE == "test" and source["kind"] == "zip":
        print(f"[sources fetch] test mode skips {source['id']} ({source['kind']})", flush=True)
        continue
    dest = RAW / f"{source['id']}{suffix[source['kind']]}"
    row = ds.fetch_or_reuse(source["url"], dest, cache)
    manifest_rows.append({"source_id": source["id"], **row})
    documents[source["id"]] = dest
manifest = pd.DataFrame(manifest_rows)
manifest.to_csv(TABLES / "source_manifest.csv", index=False)
print(f"[sources fetch] files={len(manifest)} bytes={int(manifest.bytes.sum())} manifest={TABLES / 'source_manifest.csv'}", flush=True)
print(f"[sources fetch] cache hits={int((manifest.cache == 'hit').sum())} downloads={int((manifest.cache == 'miss').sum())}", flush=True)
display(manifest[["source_id", "bytes", "sha256", "retrieved_at_utc", "http_status", "content_type", "cache"]])

# %% [markdown]
# ### 3.3 Fetched Inventory
# Plot the size of every fetched source so a truncated or error-page download stands out.

# %%
# Plot fetched sizes by group.
print(f"[sources fetch] plotting fetched sizes of {len(manifest)} files", flush=True)
manifest["group"] = manifest.source_id.map(lambda i: sources[i]["group"])
figure, axis = plt.subplots(figsize=(11, 5))
order = manifest.sort_values(["group", "bytes"])
axis.barh(order.source_id, order.bytes / 2**20, color="#76b900")
axis.set_xscale("log")
axis.set_xlabel("MiB fetched")
axis.set_title("Fetched damage-physics sources")
figure.tight_layout()
figure.savefig(FIGURES / "source_sizes.png", dpi=110)
ds_side = order[["source_id", "group", "bytes", "sha256"]].to_dict(orient="records")
(FIGURES / "source_sizes.sidecar.json").write_text(json.dumps(ds_side, indent=2))
print(f"[sources fetch] smallest={order.bytes.min()} bytes ({order.iloc[0].source_id}) largest={order.bytes.max()} bytes figure={FIGURES / 'source_sizes.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 4. Facts & Tables
# Read every document's own text, match each catalog fact and record its values, page and snippet; parse the tables the catalog names.

# %% [markdown]
# ### 4.1 Text Extraction
# Extract page texts once per document, PDF in reading order and HTML as visible text.

# %%
# Extract the text of every document.
print(f"[sources text] extracting page text from {len(documents)} documents with pdftotext and BeautifulSoup", flush=True)
sampler.set_phase("facts")
texts = {}
for source_id, path in tqdm(documents.items(), desc="text"):
    if sources[source_id]["kind"] == "zip":
        continue
    texts[source_id] = ds.document_pages(path, sources[source_id]["kind"])
print(f"[sources text] documents={len(texts)} pages={sum(len(p) for p in texts.values())}", flush=True)

# %% [markdown]
# ### 4.2 Facts
# Match each fact; a fact that is not found stops the run.

# %%
# Match every catalog fact in its own document.
fact_rows = []
for source_id, pages in tqdm(list(texts.items()), desc="facts"):
    source = sources[source_id]
    for fact in source.get("facts", []):
        found = ds.find_fact(pages, fact["pattern"], source.get("ocr_fixes"))
        fact_rows.append({"source_id": source_id, "fact": fact["id"], "values": found["groups"], "unit": fact["unit"], "page": found["page"], "meaning": fact["meaning"], "snippet": found["snippet"]})
facts = pd.DataFrame(fact_rows)
facts.to_csv(TABLES / "facts.csv", index=False)
expected = sum(len(sources[i].get("facts", [])) for i in texts)
print(f"[sources facts] matched={len(facts)} of {expected} catalog facts table={TABLES / 'facts.csv'}", flush=True)
pd.set_option("display.max_colwidth", 120)
display(facts[["source_id", "fact", "values", "unit", "page", "meaning"]])

# %% [markdown]
# ### 4.3 Fact Lookup
# Index the facts for the calibration cells, converting matched text to numbers.

# %%
# Build the numeric fact lookup.
def fact(source_id, fact_id):
    """Numeric values of one matched fact."""
    values = facts[(facts.source_id == source_id) & (facts.fact == fact_id)]["values"].iloc[0]
    return [ds.number(v) for v in values]


print(f"[sources lookup] heaney latex damage={fact('heaney_2010', 'latex_damage_um')} um iron damage={fact('heaney_2010', 'iron_damage_um')} um", flush=True)
print(f"[sources lookup] JWST record: {fact('rigby_2023', 'impacts_counted')[0]:.0f} impacts at {fact('rigby_2023', 'hit_rate_per_month')[0]} per month; C3 WFE {fact('rigby_2023', 'c3_wfe_nm')} nm rms", flush=True)

# %% [markdown]
# ### 4.4 Tables
# Parse the tables the catalog names from each document's layout text and save each as CSV.

# %%
# Parse every catalog table.
tables = {}
for source_id, source in tqdm(list(sources.items()), desc="tables"):
    for table in source.get("tables", []):
        layout = "\n".join(ds.pdf_pages(documents[source_id], layout=True))
        frame = ds.PARSERS[table["parser"]](ds.section(layout, table["start"], table["stop"]))
        if frame.empty:
            raise RuntimeError(f"table {source_id}/{table['id']} parsed to no rows")
        table_path = TABLES / f"{source_id}__{table['id']}.csv"
        frame.to_csv(table_path, index=False)
        tables[(source_id, table["id"])] = frame
        print(f"[sources tables] {source_id}/{table['id']} rows={len(frame)} file={table_path}", flush=True)
display(tables[("henninger_1984", "kapton_aluminium_backing")])

# %% [markdown]
# ## 5. Calibration Data
# Plot what the sources measured. These are the targets later checkpoints are judged against, so each figure states exactly which numbers it shows.

# %% [markdown]
# ### 5.1 Gold-On-Beryllium Craters
# Heaney et al. (2010) shot latex and iron particles into a gold-coated beryllium mirror replica and measured the damage diameter of every crater. Compute each population's kinetic-energy range from its stated size, density and speeds, and set the damage diameters against the reported 0.1 µm per nJ relation.

# %%
# Compute energy ranges and plot the measured crater damage.
print("[sources craters] computing kinetic-energy ranges from the stated sizes, densities and speeds of the Heaney populations", flush=True)
sampler.set_phase("calibration")
latex_d = fact("heaney_2010", "latex_grain_um")[0] * 1e-6
latex_rho = fact("heaney_2010", "latex_density")[0] * 1e3
latex_v = np.array(fact("heaney_2010", "latex_speed_kms")) * 1e3
iron_d, iron_d_sd = (v * 1e-6 for v in fact("heaney_2010", "iron_size_um"))
iron_rho = fact("heaney_2010", "iron_density")[0] * 1e3
iron_v = np.array(fact("heaney_2010", "iron_speed_kms")) * 1e3


def energy_nj(diameter_m, density, speed):
    """Kinetic energy in nJ of a sphere of the given diameter and density at the given speed."""
    return 0.5 * density * np.pi * diameter_m**3 / 6 * speed**2 * 1e9


latex_e = energy_nj(latex_d, latex_rho, latex_v)
iron_e = np.array([energy_nj(iron_d - iron_d_sd, iron_rho, iron_v[0]), energy_nj(iron_d + iron_d_sd, iron_rho, iron_v[1])])
latex_dmg, latex_sd = fact("heaney_2010", "latex_damage_um")
iron_dmg, iron_sd = fact("heaney_2010", "iron_damage_um")
slope = fact("heaney_2010", "damage_per_energy")[0]
figure, axis = plt.subplots(figsize=(9, 5.5))
axis.errorbar([np.sqrt(latex_e.prod())], [latex_dmg], yerr=[latex_sd], xerr=[[np.sqrt(latex_e.prod()) - latex_e[0]], [latex_e[1] - np.sqrt(latex_e.prod())]], fmt="o", color="#76b900", capsize=4,
              label=f"latex, {fact('heaney_2010', 'latex_count')[0]:.0f} craters (mean ± sd)")
axis.errorbar([np.sqrt(iron_e.prod())], [iron_dmg], yerr=[iron_sd], xerr=[[np.sqrt(iron_e.prod()) - iron_e[0]], [iron_e[1] - np.sqrt(iron_e.prod())]], fmt="s", color="#3f6300", capsize=4,
              label=f"iron, {fact('heaney_2010', 'iron_count')[0]:.0f} craters (mean ± sd)")
grid = np.logspace(np.log10(latex_e[0] / 3), np.log10(iron_e[1] * 3), 50)
axis.plot(grid, slope * grid, color="#3a3a3a", linestyle=":", label=f"{slope} µm per nJ (as reported)")
axis.set_xscale("log")
axis.set_yscale("log")
axis.set_xlabel("projectile kinetic energy, nJ (ranges from the stated sizes and speeds)")
axis.set_ylabel("crater damage diameter, µm")
axis.set_title("Gold-on-beryllium mirror replica, hypervelocity craters (Heaney et al. 2010, NTRS 20180001144)")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "be_au_craters.png", dpi=120)
be_side = {"latex": {"diameter_um": latex_d * 1e6, "density_kgm3": latex_rho, "speed_kms": (latex_v / 1e3).tolist(), "energy_nj": latex_e.tolist(), "damage_um": [latex_dmg, latex_sd]},
           "iron": {"diameter_um": [iron_d * 1e6, iron_d_sd * 1e6], "density_kgm3": iron_rho, "speed_kms": (iron_v / 1e3).tolist(), "energy_nj": iron_e.tolist(), "damage_um": [iron_dmg, iron_sd]},
           "slope_um_per_nj": slope, "typical_iron_crater_um": dict(zip(["damage", "pit", "depth"], fact("heaney_2010", "typical_iron_crater"), strict=True)),
           "coating_nm": {"oxide": fact("heaney_2010", "oxide_nm")[0], "gold": fact("heaney_2010", "gold_nm")[0]}, "source": "heaney_2010"}
(FIGURES / "be_au_craters.sidecar.json").write_text(json.dumps(be_side, indent=2))
print(f"[sources craters] latex energy {latex_e[0]:.3g}..{latex_e[1]:.3g} nJ damage {latex_dmg} ± {latex_sd} um; iron energy {iron_e[0]:.3g}..{iron_e[1]:.3g} nJ damage {iron_dmg} ± {iron_sd} um", flush=True)
plt.show()

# %% [markdown]
# ### 5.2 The Typical Iron Crater
# Draw the one SPM-profiled iron crater at its measured damage diameter, pit diameter and pit depth: the coating is disrupted over three times the pit width. Only the three measured dimensions are drawn; the profile between them is not invented.

# %%
# Draw the measured dimensions of the profiled crater.
print("[sources craters] drawing the three measured dimensions of the SPM-profiled iron crater", flush=True)
damage, pit, depth = fact("heaney_2010", "typical_iron_crater")
figure, axis = plt.subplots(figsize=(9, 3.2))
axis.axhline(0, color="#3a3a3a", linewidth=1)
axis.plot([-damage / 2, damage / 2], [0.15, 0.15], color="#76b900", linewidth=4, label=f"coating damage diameter {damage} µm")
axis.plot([-pit / 2, pit / 2], [0, 0], color="#3f6300", linewidth=6, label=f"pit diameter {pit} µm")
axis.plot([0, 0], [0, -depth], color="#3f6300", linewidth=2, label=f"pit depth {depth} µm")
axis.set_ylim(-depth * 1.6, 0.6)
axis.set_xlabel("µm")
axis.set_ylabel("µm")
axis.set_title("Measured dimensions of one iron crater on gold-on-beryllium (Heaney et al. 2010, figure 7)")
axis.legend(fontsize=8, loc="lower right")
figure.tight_layout()
figure.savefig(FIGURES / "typical_iron_crater.png", dpi=120)
(FIGURES / "typical_iron_crater.sidecar.json").write_text(json.dumps({"damage_um": damage, "pit_um": pit, "depth_um": depth, "damage_over_pit": damage / pit, "source": "heaney_2010"}, indent=2))
print(f"[sources craters] typical iron crater damage/pit={damage / pit:.2f} depth/pit={depth / pit:.2f}", flush=True)
plt.show()

# %% [markdown]
# ### 5.3 From Microns To Millimetres
# Set the laboratory micron craters beside the millimetre-scale evidence: the Heliospace 8 J impact on a ULE blank, the Watts and McHugh-Richardson predictions for that impact, the estimated C3 energy range and the paper's inference at its upper end. Extrapolating the linear 0.1 µm per nJ relation to joules is drawn too, to show why a physics model is needed between the two scales.

# %%
# Plot the laboratory and millimetre-scale evidence on one energy axis.
print("[sources bridge] placing the lab craters, the Heliospace ULE test, the crater laws and the C3 energy range on one axis", flush=True)
h_energy, h_damage = fact("stray_light_2025", "heliospace_test")
watts_8, mr_8 = fact("stray_light_2025", "laws_at_8j_mm")
c3_lo, c3_hi = fact("stray_light_2025", "c3_energy_j")
c3_inf_mm, c3_inf_e = fact("stray_light_2025", "c3_upper_inferred_mm")
largest_e = fact("moorhead_2023", "largest_energy_j")[0]
largest_lo, largest_hi = fact("moorhead_2023", "largest_energy_range_j")
figure, axis = plt.subplots(figsize=(10, 6))
axis.errorbar([np.sqrt(latex_e.prod()) * 1e-9], [latex_dmg * 1e-3], fmt="o", color="#76b900", label="latex on Au/Be (lab)")
axis.errorbar([np.sqrt(iron_e.prod()) * 1e-9], [iron_dmg * 1e-3], fmt="s", color="#3f6300", label="iron on Au/Be (lab)")
axis.scatter([h_energy], [h_damage], marker="*", s=220, color="#d4a017", zorder=5, label=f"Heliospace {h_energy:.0f} J on ULE: {h_damage} mm (lab)")
axis.scatter([h_energy, h_energy], [watts_8, mr_8], marker="_", s=400, color="#3a3a3a", label=f"Watts {watts_8} mm and MR {mr_8} mm at {h_energy:.0f} J")
axis.axvspan(c3_lo, c3_hi, color="#76b900", alpha=0.15, label=f"C3 energy estimate {c3_lo:.0f} to {c3_hi:.0f} J")
axis.scatter([c3_inf_e], [c3_inf_mm], marker="D", color="#3f6300", label=f"inferred {c3_inf_mm} mm at {c3_inf_e:.0f} J (paper's calibration)")
axis.axvspan(largest_lo, largest_hi, ymin=0, ymax=0.04, color="#3a3a3a", alpha=0.4, label=f"largest JWST impact {largest_e:.0f} J ({largest_lo:.0f} to {largest_hi:.0f} J), Moorhead")
grid_j = np.logspace(-9, 3, 60)
axis.plot(grid_j, slope * grid_j * 1e9 * 1e-3, color="#3a3a3a", linestyle=":", label="0.1 µm/nJ extrapolated (not physical)")
axis.set_xscale("log")
axis.set_yscale("log")
axis.set_ylim(1e-4, 1e4)
axis.set_xlabel("impact energy, J")
axis.set_ylabel("damage diameter, mm")
axis.set_title("Mirror impact damage from microns to millimetres: what is measured and what is inferred")
axis.legend(fontsize=7, loc="upper left")
figure.tight_layout()
figure.savefig(FIGURES / "damage_scale_bridge.png", dpi=120)
(FIGURES / "damage_scale_bridge.sidecar.json").write_text(json.dumps({"heliospace": {"energy_j": h_energy, "damage_mm": h_damage, "target": "ULE blank", "basis": "private communication cited by arXiv:2512.10915"},
                                                                    "laws_at_8j_mm": {"watts": watts_8, "mr": mr_8}, "c3_energy_j": [c3_lo, c3_hi], "c3_inferred": {"energy_j": c3_inf_e, "damage_mm": c3_inf_mm},
                                                                    "largest_jwst_impact_j": [largest_e, largest_lo, largest_hi], "linear_law_at_8j_mm": slope * h_energy * 1e9 * 1e-3}, indent=2))
print(f"[sources bridge] linear law at {h_energy:.0f} J predicts {slope * h_energy * 1e9 * 1e-3:.3g} mm against the measured {h_damage} mm; Watts {watts_8} mm, MR {mr_8} mm", flush=True)
plt.show()

# %% [markdown]
# ### 5.4 The JWST Impact Record
# Plot the cumulative impact counts JWST's wavefront sensing recorded, with Poisson 95% intervals on the implied monthly rate. The counts come from different reports and counting rules, so they are shown side by side rather than fitted.

# %%
# Plot the reported impact counts and their Poisson rate intervals.
window = facts[(facts.source_id == "rigby_2023") & (facts.fact == "window")]["values"].iloc[0]
window_months = (dateparser.parse(window[1]) - dateparser.parse(window[0])).days / (365.25 / 12)
records = [("Moorhead: first months", *fact("moorhead_2023", "first_six_months")[::-1]), ("Rigby: commissioning window", window_months, fact("rigby_2023", "impacts_counted")[0]),
           ("Moorhead: to date", *fact("moorhead_2023", "seventeen_months")[::-1])]
record = pd.DataFrame(records, columns=["report", "months", "impacts"])
record["rate_lo"] = chi2.ppf(0.025, 2 * record.impacts) / 2 / record.months
record["rate_hi"] = chi2.ppf(0.975, 2 * (record.impacts + 1)) / 2 / record.months
record["rate"] = record.impacts / record.months
record.to_csv(TABLES / "jwst_impact_record.csv", index=False)
figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(record.months, record.impacts, color="#76b900", s=60)
for row in record.itertuples():
    axes[0].annotate(row.report, (row.months, row.impacts), fontsize=8, xytext=(4, 4), textcoords="offset points")
axes[0].set_xlabel("months of exposure")
axes[0].set_ylabel("impacts detected by wavefront sensing")
axes[1].errorbar(record.report, record.rate, yerr=[record.rate - record.rate_lo, record.rate_hi - record.rate], fmt="o", color="#3f6300", capsize=5)
axes[1].set_ylabel("impacts per month (Poisson 95%)")
axes[1].tick_params(axis="x", labelsize=8)
figure.suptitle("JWST primary mirror impact record (Rigby et al. 2023; Moorhead et al. 2023)")
figure.tight_layout()
figure.savefig(FIGURES / "jwst_impact_record.png", dpi=120)
(FIGURES / "jwst_impact_record.sidecar.json").write_text(record.to_json(orient="records", indent=2))
print(f"[sources record] Rigby et al. window {window[0]} to {window[1]} = {window_months:.2f} months; rates per month {record.rate.round(2).tolist()}", flush=True)
display(record)
plt.show()

# %% [markdown]
# ### 5.5 Grün Flux Cross-Check
# Evaluate the Grün interplanetary flux with the TM 4527 coefficients on the GPU and convert the 1 J detection threshold into a mass at the assumed constant speed. This preview applies the randomly tumbling-surface flux to the measured unobscured area without directionality; it is not the environment gate, which uses MEM 3's directional flux.

# %%
# Compute the Grün cumulative flux and the implied rate above the energy threshold.
print(f"[sources gruen] evaluating TM 4527 equation 7-4 on the GPU device {cp.cuda.Device().id} over 1e-18 to 10 g", flush=True)
c = {"c0": fact("tm4527", "c0")[0] * 10 ** fact("tm4527", "c0")[1], "c1": fact("tm4527", "c1")[0] * 10 ** fact("tm4527", "c1")[1], "c2": fact("tm4527", "c2")[0],
     "c3": fact("tm4527", "c3")[0] * 10 ** fact("tm4527", "c3")[1], "c4": 10 ** fact("tm4527", "c4")[0], "c5": 10 ** fact("tm4527", "c5")[0],
     "c6": fact("tm4527", "c6")[0] * 10 ** fact("tm4527", "c6")[1], "c7": 10 ** fact("tm4527", "c7")[0]}
p306, q1, p4, p5, q3, p7, q6 = fact("tm4527", "exponents")
c.update({"p1": p306 / 1000, "q1": q1, "p4": p4, "p5": p5, "q3": q3, "p7": p7, "q6": q6})
mass_grid = cp.logspace(-18, 1, 400)
flux = ds.gruen_flux(mass_grid, c, xp=cp)
area_fact = ds.find_fact(texts["rigby_2023"], r"The measured value using the NIRCam pupil imaging lens was ([\d.]+) m2")
area_m2 = float(area_fact["groups"][0])
m_threshold_g = 2 * ENERGY_THRESHOLD_J / (GRUEN_SPEED_KMS * 1e3) ** 2 * 1e3
f_threshold = float(ds.gruen_flux(m_threshold_g, c, xp=cp))
per_year = f_threshold * area_m2
figure, axis = plt.subplots(figsize=(9, 5))
axis.loglog(cp.asnumpy(mass_grid), cp.asnumpy(flux), color="#76b900", label="Grün flux at 1 au, TM 4527 eq. 7-4")
axis.axvline(m_threshold_g, color="#3a3a3a", linestyle=":", label=f"{ENERGY_THRESHOLD_J} J at {GRUEN_SPEED_KMS} km/s = {m_threshold_g:.2e} g")
axis.set_xlabel("mass m, g")
axis.set_ylabel("particles of mass ≥ m per m² per year")
axis.set_title(f"Grün flux: {per_year:.1f} impacts per year above {ENERGY_THRESHOLD_J} J on {area_m2} m² (isotropic preview)")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "gruen_flux.png", dpi=120)
(FIGURES / "gruen_flux.sidecar.json").write_text(json.dumps({"coefficients": c, "speed_kms": GRUEN_SPEED_KMS, "energy_threshold_j": ENERGY_THRESHOLD_J, "mass_threshold_g": m_threshold_g,
                                                            "flux_per_m2_yr": f_threshold, "area_m2": area_m2, "area_source": "rigby_2023 page " + str(area_fact["page"]), "impacts_per_year": per_year,
                                                            "observed_per_year": [float(r * 12) for r in record.rate]}, indent=2))
print(f"[sources gruen] F(m>={m_threshold_g:.2e} g)={f_threshold:.3g} /m2/yr x {area_m2} m2 = {per_year:.1f} /yr against observed {', '.join(f'{r * 12:.0f}' for r in record.rate)} /yr", flush=True)
plt.show()

# %% [markdown]
# ### 5.6 Kapton Hole Growth
# Draw the Neish and Kibe (2001) relation between hole and projectile diameter for Kapton films at 5 km/s, for the JWST layer thicknesses read from the NASA sunshield page, and set the Kent 12.5 µm shots beside it, where the holes matched the projectiles.

# %%
# Plot hole diameter against projectile diameter for the JWST layers.
print("[sources kapton] evaluating the Neish-Kibe relation on the GPU for the JWST layer thicknesses", flush=True)
nk_a, nk_b = fact("neish_kibe_2001", "a_and_b")
nk_c = fact("neish_kibe_2001", "constant")[0]
t_layer1_um = fact("nasa_sunshield", "layer1_mm")[0] * 1e3
t_layers25_um = fact("nasa_sunshield", "layers25_mm")[0] * 1e3
nk_lo, nk_hi = fact("burchell_2026", "neish_kibe_range_um")
hole_over_t = cp.logspace(-1, 2, 300)
proj_over_t = ds.neish_kibe_projectile_over_t(hole_over_t, nk_c, nk_a, nk_b, xp=cp)
shots = tables[("kent_flash_2024", "shots")].dropna(subset=["speed_kms"])
kent_t = fact("kent_flash_2024", "film_um")[0]
figure, axis = plt.subplots(figsize=(9, 5.5))
for thickness, colour in ((t_layer1_um, "#3f6300"), (t_layers25_um, "#76b900")):
    axis.loglog(cp.asnumpy(proj_over_t) * thickness, cp.asnumpy(hole_over_t) * thickness, color=colour, label=f"Neish-Kibe, {thickness:.0f} µm film (JWST layer{' 1-2' if thickness == t_layer1_um else 's 3-5'})")
axis.scatter(shots.projectile_mm * 1e3, shots.projectile_mm * 1e3, color="#d4a017", zorder=5, label=f"Kent shots on {kent_t} µm Kapton: hole = projectile within {fact('kent_flash_2024', 'hole_tracks_projectile')[1]:.0f}%")
lim = [1, 3e3]
axis.plot(lim, lim, color="#3a3a3a", linestyle=":", label="hole = projectile")
axis.set_xlim(*lim)
axis.set_ylim(*lim)
axis.set_xlabel("projectile diameter, µm")
axis.set_ylabel("hole diameter, µm")
axis.set_title(f"Hole growth in Kapton (fit valid for {nk_lo:.0f} to {nk_hi:.0f} µm films at 5 km/s)")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "kapton_hole_growth.png", dpi=120)
(FIGURES / "kapton_hole_growth.sidecar.json").write_text(json.dumps({"neish_kibe": {"constant": nk_c, "A": nk_a, "B": nk_b, "valid_film_um": [nk_lo, nk_hi]}, "jwst_film_um": [t_layer1_um, t_layers25_um],
                                                                    "kent_shots": shots.to_dict(orient="records"), "neish_factor": fact("burchell_2026", "neish_factor")}, indent=2))
print(f"[sources kapton] films {t_layer1_um:.0f} and {t_layers25_um:.0f} um; Neish factor {fact('burchell_2026', 'neish_factor')}; Kent shots={len(shots)}", flush=True)
plt.show()

# %% [markdown]
# ### 5.7 Flight-Returned Hubble Blankets
# Plot the impact features counted in every layer of the Hubble Bay 5 MLI returned after flight: most features stop in the outer layer, a few reach the eighth of seventeen.

# %%
# Plot through-holes and craters per layer and the outer-layer size distribution.
print("[sources mli] plotting the Hubble Bay 5 Table 1 counts", flush=True)
bay5 = tables[("hst_mli_bay5_2019", "features_by_layer")]
per_layer = bay5[bay5.row.isin(["Through-Holes", "Craters"])].pivot(index="layer", columns="row", values="count")
sizes = bay5[(bay5.layer == 1) & ~bay5.row.isin(["Through-Holes", "Craters", "Total Features"])]
figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
per_layer.plot.bar(ax=axes[0], color=["#3f6300", "#76b900"], logy=True)
axes[0].set_xlabel("layer from the outside")
axes[0].set_ylabel("features (log)")
axes[0].set_title(f"Features by layer; deepest reach {fact('hst_mli_bay5_2019', 'deepest')[0]:.0f} of {fact('hst_mli_bay5_2019', 'deepest')[1]:.0f}")
axes[1].bar(sizes.row, sizes["count"], color="#76b900")
axes[1].set_yscale("log")
axes[1].set_xlabel("feature diameter range, µm (layer 1)")
axes[1].tick_params(axis="x", rotation=45, labelsize=8)
axes[1].set_title("Outer-layer feature sizes")
figure.suptitle("HST Bay 5 MLI returned by servicing mission 4 (NASA ODPO 2019)")
figure.tight_layout()
figure.savefig(FIGURES / "hst_bay5_mli.png", dpi=120)
(FIGURES / "hst_bay5_mli.sidecar.json").write_text(bay5.to_json(orient="records", indent=2))
print(f"[sources mli] layer-1 features={int(bay5[(bay5.layer == 1) & (bay5.row == 'Total Features')]['count'].iloc[0])} through-holes by layer={per_layer['Through-Holes'].tolist()}", flush=True)
plt.show()

# %% [markdown]
# ### 5.8 Thermal Targets & Coatings
# Tabulate the published sunshield values the thermal model must reproduce, and plot the measured absorptance and emittance of aluminium-backed Kapton by thickness with the JWST layer thicknesses marked.

# %%
# Show the thermal validation targets and the coating properties.
print("[sources thermal] tabulating the published sunshield targets and the Henninger coating values", flush=True)
thermal = pd.DataFrame([
    {"quantity": "layer 1 maximum (modelled)", "value": fact("nasa_sunshield", "layer1_max_k")[0], "unit": "K", "source": "nasa_sunshield"},
    {"quantity": "layer 5 maximum (modelled)", "value": fact("nasa_sunshield", "layer5_k")[0], "unit": "K", "source": "nasa_sunshield"},
    {"quantity": "layer 5 minimum (modelled)", "value": fact("nasa_sunshield", "layer5_k")[1], "unit": "K", "source": "nasa_sunshield"},
    {"quantity": "solar power on the sun side", "value": fact("menzel_2023", "solar_power_w")[0], "unit": "W", "source": "menzel_2023"},
    {"quantity": "solar impingement reduced to", "value": fact("tfaws_2023", "rejection_w")[1], "unit": "W into the OTE", "source": "tfaws_2023"},
    {"quantity": "layer 1 temperature seen from the bus", "value": fact("tfaws_2023", "layer1_view")[0], "unit": "K", "source": "tfaws_2023"},
    {"quantity": "layer 1 emittance seen from the bus", "value": fact("tfaws_2023", "layer1_view")[1], "unit": "", "source": "tfaws_2023"},
    {"quantity": "Si-Al-Kapton absorptance over emittance at room temperature", "value": fact("tfaws_2023", "si_al_kapton_alpha_over_e")[0], "unit": "", "source": "tfaws_2023"},
    {"quantity": "doped silicon coating", "value": fact("nasa_sunshield", "silicon_nm")[0], "unit": "nm", "source": "nasa_sunshield"},
    {"quantity": "VDA coating", "value": fact("nasa_sunshield", "aluminium_nm")[0], "unit": "nm", "source": "nasa_sunshield"},
    {"quantity": "rip-stop spacing", "value": fact("nasa_sunshield", "ripstop_spacing_ft")[0] * 0.3048, "unit": "m", "source": "nasa_sunshield"}])
thermal.to_csv(TABLES / "thermal_targets.csv", index=False)
display(thermal)
kapton = tables[("henninger_1984", "kapton_aluminium_backing")].copy()
kapton["mil"] = kapton.item.str.extract(r"([\d.]+)").astype(float)
figure, axis = plt.subplots(figsize=(8, 4.5))
axis.plot(kapton.mil * 25.4, kapton.alpha_s, "o-", color="#d4a017", label="solar absorptance (Kapton side)")
axis.plot(kapton.mil * 25.4, kapton.epsilon_n, "s-", color="#76b900", label="normal emittance (Kapton side)")
for thickness in (t_layers25_um, t_layer1_um):
    axis.axvline(thickness, color="#3a3a3a", linestyle=":")
axis.set_xlabel("Kapton thickness, µm (dotted: JWST layers 3-5 and 1-2)")
axis.set_ylabel("value")
axis.set_title("Aluminium-backed Kapton film (Henninger 1984, NASA RP-1121)")
axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "kapton_thermo_optical.png", dpi=120)
(FIGURES / "kapton_thermo_optical.sidecar.json").write_text(kapton.to_json(orient="records", indent=2))
print(f"[sources thermal] targets={len(thermal)} kapton rows={len(kapton)} vapour-deposited rows={len(tables[('henninger_1984', 'vapor_deposited')])}", flush=True)
plt.show()

# %% [markdown]
# ### 5.9 Inspector Fault Data
# Tabulate the flight values for cold-gas leaks, stuck valves and star tracker anomalies, and check the Starling leak's force against its mass rate.

# %%
# Show the inspector-fault flight values and the leak consistency check.
leak_g_h, leak_un = fact("stevenson_2024", "leak_g_per_h")[0], fact("stevenson_2024", "leak_force_un")[0]
implied_exhaust_ms = leak_un * 1e-6 / (leak_g_h * 1e-3 / 3600)
faults = pd.DataFrame([
    {"quantity": "Starling SV1 leak rate", "value": leak_g_h, "unit": "g/h", "source": "stevenson_2024"},
    {"quantity": "Starling SV1 leak force", "value": leak_un, "unit": "µN", "source": "stevenson_2024"},
    {"quantity": "implied leak exhaust speed (force over mass rate)", "value": round(implied_exhaust_ms, 1), "unit": "m/s", "source": "derived"},
    {"quantity": "Starling thrust shortfall, refill valves stuck", "value": fact("stevenson_2024", "stuck_factor")[0], "unit": "times below nominal", "source": "stevenson_2024"},
    {"quantity": "pulses commanded to free the valves", "value": fact("stevenson_2024", "unstick_pulses")[0], "unit": "", "source": "stevenson_2024"},
    {"quantity": "CryoSat nitrogen load", "value": fact("esa_cryosat_2023", "tank_kg")[0], "unit": "kg", "source": "esa_cryosat_2023"},
    {"quantity": "CryoSat nitrogen lost to the leak by November 2023", "value": fact("esa_cryosat_2023", "deficit_kg")[1], "unit": "kg", "source": "esa_cryosat_2023"},
    {"quantity": "star tracker anomalies from SEU", "value": fact("lagadec_star_tracker", "seu_pct")[0], "unit": "%", "source": "lagadec_star_tracker"},
    {"quantity": "star tracker anomalies recovered (reset, transient)", "value": fact("lagadec_star_tracker", "recovered_pct")[0], "unit": "%", "source": "lagadec_star_tracker"},
    {"quantity": "star tracker anomalies with mission impact", "value": fact("lagadec_star_tracker", "mission_impact_pct")[0], "unit": "%", "source": "lagadec_star_tracker"},
    {"quantity": "Aqua tracker background limit violated at sun angle", "value": fact("aqua_lightshade_2003", "violation_angle_deg")[0], "unit": "deg", "source": "aqua_lightshade_2003"},
    {"quantity": "Aqua tracker data ignored", "value": fact("aqua_lightshade_2003", "outage_s")[0], "unit": "s", "source": "aqua_lightshade_2003"},
    {"quantity": "Aqua straylight attenuation against prediction", "value": fact("aqua_lightshade_2003", "prediction_factor")[0], "unit": "times worse", "source": "aqua_lightshade_2003"}])
faults.to_csv(TABLES / "inspector_fault_values.csv", index=False)
display(faults)
print(f"[sources faults] Starling leak {leak_g_h} g/h with {leak_un} uN implies an exhaust speed of {implied_exhaust_ms:.0f} m/s", flush=True)

# %% [markdown]
# ### 5.10 Battery Capacity Fade
# Read discharge capacity per cycle for every NASA PCoE cell and plot the fade curves the power-fault model will be built on.

# %%
# Read and plot the PCoE capacity fade.
sampler.set_phase("battery")
if "pcoe_battery" in documents:
    capacity = ds.pcoe_capacity(documents["pcoe_battery"])
    capacity.to_parquet(TABLES / "pcoe_capacity.parquet", index=False)
    figure, axis = plt.subplots(figsize=(10, 5))
    for cell, group in capacity.dropna(subset=["capacity_ah"]).groupby("cell"):
        if len(group) > 20:
            axis.plot(group.discharge_index, group.capacity_ah, linewidth=0.8, label=f"{cell} ({group.ambient_c.median():.0f} °C)")
    axis.set_xlabel("discharge cycle")
    axis.set_ylabel("capacity, Ah")
    axis.set_title("NASA PCoE Li-ion cells: capacity fade (Saha and Goebel 2007)")
    axis.legend(fontsize=6, ncol=3)
    figure.tight_layout()
    figure.savefig(FIGURES / "pcoe_capacity_fade.png", dpi=120)
    summary = capacity.dropna(subset=["capacity_ah"]).groupby("cell").agg(cycles=("discharge_index", "max"), first_ah=("capacity_ah", "first"), last_ah=("capacity_ah", "last"), ambient_c=("ambient_c", "median")).reset_index()
    (FIGURES / "pcoe_capacity_fade.sidecar.json").write_text(summary.to_json(orient="records", indent=2))
    print(f"[sources battery] cells={capacity.cell.nunique()} discharges={len(capacity)} file={TABLES / 'pcoe_capacity.parquet'}", flush=True)
    display(summary)
    plt.show()
else:
    print("[sources battery] test mode: the PCoE archive was not fetched", flush=True)

# %% [markdown]
# ## 6. Reference Imagery
# Render the figure pages the catalog names and fetch the JWST C3 wavefront image, so every later checkpoint can be judged beside real imagery. Each image keeps its source, page and licence.

# %% [markdown]
# ### 6.1 Figure Pages
# Render each named figure's page from its document.

# %%
# Render the reference figure pages.
print(f"[sources refs] rendering the catalog figure pages at {RENDER_DPI} dpi", flush=True)
sampler.set_phase("references")
reference_rows = []
for source_id, source in tqdm(list(sources.items()), desc="figures"):
    for figure_spec in source.get("figures", []):
        page = ds.caption_page(texts[source_id], figure_spec["caption"])
        out = ds.render_page(documents[source_id], page, REFS / f"{source_id}__{figure_spec['id']}.png", RENDER_DPI)
        width, height = Image.open(out).size
        reference_rows.append({"image": out.name, "source_id": source_id, "page": page, "meaning": figure_spec["meaning"], "licence": source["licence"], "citation": source["citation"], "width": width, "height": height})
        print(f"[sources refs] {out.name} page={page} size={width}x{height}", flush=True)

# %% [markdown]
# ### 6.2 JWST C3 Wavefront Map
# Fetch the content images of the JDox micrometeoroid page and keep the one the catalog names.

# %%
# Fetch the JDox content images.
print("[sources refs] fetching the JDox content images", flush=True)
for source_id, source in tqdm(list(sources.items()), desc="images"):
    for image_spec in source.get("images", []):
        urls = ds.html_images(documents[source_id], source["landing"])
        row = ds.fetch(urls[image_spec["index"]], REFS / f"{source_id}__{image_spec['id']}.png")
        width, height = Image.open(row["path"]).size
        reference_rows.append({"image": Path(row["path"]).name, "source_id": source_id, "page": None, "meaning": image_spec["meaning"], "licence": source["licence"], "citation": source["citation"],
                               "width": width, "height": height, "url": row["url"], "sha256": row["sha256"]})
references = pd.DataFrame(reference_rows)
references.to_csv(TABLES / "reference_images.csv", index=False)
print(f"[sources refs] images={len(references)} table={TABLES / 'reference_images.csv'}", flush=True)
display(references[["image", "source_id", "page", "meaning", "licence"]])

# %% [markdown]
# ### 6.3 Reference Gallery
# Show every reference image in one gallery for the CP0 review.

# %%
# Draw the reference gallery.
print(f"[sources refs] drawing the gallery of {len(references)} reference images", flush=True)
columns = 3
rows = int(np.ceil(len(references) / columns))
figure, axes = plt.subplots(rows, columns, figsize=(15, 5.2 * rows))
for axis in axes.ravel():
    axis.axis("off")
for axis, row in tqdm(list(zip(axes.ravel(), references.itertuples(), strict=False)), desc="gallery"):
    axis.imshow(Image.open(REFS / row.image))
    axis.set_title(f"{row.source_id}{'' if pd.isna(row.page) else f' p{int(row.page)}'}: {row.meaning[:70]}", fontsize=8)
figure.tight_layout()
figure.savefig(FIGURES / "reference_gallery.png", dpi=90)
(FIGURES / "reference_gallery.sidecar.json").write_text(references.to_json(orient="records", indent=2))
print(f"[sources refs] gallery={FIGURES / 'reference_gallery.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 7. Impact Environment Inputs
# Write the JWST and Roman trajectory files MEM 3 needs, from JPL Horizons, in the format the MEM 3 guide states: header lines MEM skips, then Julian date and the heliocentric Cartesian state in km and km/s.

# %% [markdown]
# ### 7.1 Horizons State Vectors
# Query Horizons for both observatories over the declared span.

# %%
# Fetch heliocentric ecliptic state vectors for both targets.
print(f"[sources mem3] querying Horizons for {list(catalog['horizons']['targets'])} from {MEM_START} to {MEM_STOP} at {MEM_STEP}", flush=True)
sampler.set_phase("mem3")
header_lines = {"six": 6}[facts[(facts.source_id == "mem3_guide") & (facts.fact == "header_lines")]["values"].iloc[0][0]]
hz = catalog["horizons"]
trajectories, clips = {}, {}
for target, spec in tqdm(list(hz["targets"].items()), desc="horizons"):
    states, request = ds.horizons_vectors(spec["command"], MEM_START, MEM_STOP, MEM_STEP, hz["center"], hz["ref_plane"], hz["ref_system"])
    name_line = next((line.strip() for line in request["header"].splitlines() if "Target body name" in line), "")
    header = [f"MEM 3 trajectory for {target} (Horizons {spec['command']}) {name_line}", f"origin Sun, axes ecliptic J2000/ICRF, units km and km/s, step {MEM_STEP}",
              f"retrieved {request['retrieved_at_utc']} from {ds.HORIZONS_API}", "columns: Julian date (TDB), x, y, z, vx, vy, vz", "", ""][:header_lines]
    path = ds.write_mem_trajectory(states, MEM_DIR / f"{target}_mem3_trajectory.txt", header)
    (MEM_DIR / f"{target}_horizons_request.json").write_text(json.dumps({k: v for k, v in request.items() if k != "header"} | {"header_excerpt": request["header"][:4000]}, indent=2))
    states.to_csv(TABLES / f"{target}_states.csv", index=False)
    trajectories[target] = states
    clips[target] = request.get("clipped")
    print(f"[sources mem3] {target} states={len(states)} first={states.calendar.iloc[0]} last={states.calendar.iloc[-1]} file={path} sha256={ds.sha256_file(path)[:12]}", flush=True)

# %% [markdown]
# ### 7.2 Trajectory Check
# Plot heliocentric distance and the distance from Earth for both targets, so a trajectory that is not at Sun-Earth L2 shows before the owner runs MEM 3.

# %%
# Plot the trajectories against Earth's heliocentric distance.
print("[sources mem3] fetching Earth from Horizons for the distance check", flush=True)
earth, _ = ds.horizons_vectors("399", MEM_START, MEM_STOP, MEM_STEP, hz["center"], hz["ref_plane"], hz["ref_system"])
figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for target, states in tqdm(list(trajectories.items()), desc="trajectories"):
    joined = states.merge(earth, on="jd_tdb", suffixes=("", "_earth"))
    r_sun = np.sqrt(joined.x_km**2 + joined.y_km**2 + joined.z_km**2) / 1.495978707e8
    r_earth = np.sqrt((joined.x_km - joined.x_km_earth) ** 2 + (joined.y_km - joined.y_km_earth) ** 2 + (joined.z_km - joined.z_km_earth) ** 2) / 1e6
    axes[0].plot(joined.jd_tdb - earth.jd_tdb.iloc[0], r_sun, label=target)
    axes[1].plot(joined.jd_tdb - earth.jd_tdb.iloc[0], r_earth, label=target)
    print(f"[sources mem3] {target} distance from Earth {r_earth.min():.3f}..{r_earth.max():.3f} million km", flush=True)
axes[0].set_ylabel("heliocentric distance, au")
axes[1].set_ylabel("distance from Earth, million km")
for axis in axes:
    axis.set_xlabel(f"days from {MEM_START}")
    axis.legend()
figure.suptitle("Trajectory inputs for MEM 3 (JPL Horizons)")
figure.tight_layout()
figure.savefig(FIGURES / "mem3_trajectories.png", dpi=120)
(FIGURES / "mem3_trajectories.sidecar.json").write_text(json.dumps({t: {"states": len(s), "start": s.calendar.iloc[0], "stop": s.calendar.iloc[-1], "clipped": clips[t]} for t, s in trajectories.items()}, indent=2))
print(f"[sources mem3] clipped spans: { {t: c for t, c in clips.items() if c} }", flush=True)
plt.show()

# %% [markdown]
# ## 8. Gaps, Corrections & Staging
# Name what the sources do not support, correct the plan where they contradict it, and stage the raw sources for the administrator's copy into the shared raw tree.

# %% [markdown]
# ### 8.1 Gaps & Corrections
# List every known gap with the evidence for it.

# %%
# Record the gaps and corrections the sources establish.
print("[sources gaps] recording the gaps and corrections the sources establish", flush=True)
gaps = pd.DataFrame([
    {"item": "C3 damage diameter", "finding": "no published measurement; the 14.11 mm value is a Heliospace 8 J impact on a ULE blank, cited as a private communication in arXiv:2512.10915, used there to infer C3",
     "evidence": f"stray_light_2025 page {facts[(facts.source_id == 'stray_light_2025') & (facts.fact == 'heliospace_test')].page.iloc[0]}", "consequence": "the C3 gate becomes the C3 wavefront change and the Heliospace ULE test, not a C3 crater size"},
    {"item": "Auburn sunshield impact data (Perrygo, Best and Stahl 2001)", "finding": "NTRS 20010072595 carries an abstract only, no downloadable data", "evidence": "NTRS API record with no downloads",
     "consequence": "layer-to-layer debris spray is calibrated on the Kent and Hubble flight data instead, and named as a gap"},
    {"item": "Kauder NASA/TP-2005-212792 tables", "finding": "the text layer uses a shifted font encoding and its numbers do not survive extraction", "evidence": "pdftotext output of the downloaded file",
     "consequence": "coating absorptance and emittance come from Henninger 1984, which parses"},
    {"item": "Heaney latex mean damage", "finding": f"the text gives {latex_dmg} um and the paper's Table 2 gives {fact('heaney_2010', 'table2_damage_um')[0]} um for the same population",
     "evidence": f"heaney_2010 pages {facts[(facts.source_id == 'heaney_2010') & (facts.fact == 'latex_damage_um')].page.iloc[0]} and {facts[(facts.source_id == 'heaney_2010') & (facts.fact == 'table2_damage_um')].page.iloc[0]}",
     "consequence": "both values are carried; the gate uses the text's per-crater statistics"},
    {"item": "MEM 3 mass range", "finding": "MEM models meteoroids of 1 microgram and above and is stated as not appropriate for dust degradation of optics", "evidence": "mem3_guide",
     "consequence": "micron craters use the Grün flux; MEM drives the joule-class impacts"},
    {"item": "MEM 3 access", "finding": "runs only as a NASA web application behind a NASA Guest login", "evidence": "mem3_guide", "consequence": "the owner uploads the trajectory files in mem3/ and returns the outputs"}])
for target, clip in tqdm(list(clips.items()), desc="clips"):
    if clip:
        gaps.loc[len(gaps)] = {"item": f"{target} operational trajectory", "finding": f"Horizons publishes {target} states only to {clip['coverage_end']}; the requested span ran to {clip['requested_stop']}",
                               "evidence": f"mem3/{target}_horizons_request.json", "consequence": "the MEM 3 file covers the published states only; an operational-orbit environment needs a decision (wait for the ephemeris or a stated proxy)"}
gaps.to_csv(TABLES / "gaps_and_corrections.csv", index=False)
display(gaps)
print(f"[sources gaps] items={len(gaps)} table={TABLES / 'gaps_and_corrections.csv'}", flush=True)

# %% [markdown]
# ### 8.2 Raw Staging
# Write the shared-raw manifest rows and the administrator copy script; nothing is copied into the shared tree from this notebook.

# %%
# Write the shared-raw manifest rows and the copy script.
print(f"[sources staging] writing the {RAW_DATASET} manifest rows and the administrator copy script under {ADMIN}", flush=True)
raw_rows = pd.DataFrame([{"dataset": RAW_DATASET, "relpath": f"{RAW_DATASET}/v1/{Path(r.path).name}", "bytes": r.bytes, "sha256": r.sha256, "source_url": r.url, "retrieved_at_utc": r.retrieved_at_utc} for r in manifest.itertuples()])
raw_rows.to_csv(ADMIN / "shared_raw_manifest_rows.csv", index=False)
script = ADMIN / "copy_raw_damage_physics.sh"
script.write_text("\n".join([
    "#!/bin/bash",
    f"# Copy the damage-physics sources of attempt {ATTEMPT_ROOT.name} into {SHARED_RAW}/{RAW_DATASET}/v1 and append their manifest rows (administrator).",
    f"# Review, then run as the owner: sudo bash {script}",
    "set -euo pipefail",
    f"dest={SHARED_RAW}/{RAW_DATASET}/v1",
    'test ! -e "$dest" || { echo "refused: $dest exists; a new version gets a new folder"; exit 1; }',
    'install -d -m 2775 "$dest"',
    f'cp -p {RAW}/* "$dest"/',
    'cd "$dest"',
    *[f"echo '{r.sha256}  {Path(r.path).name}' | sha256sum -c -" for r in manifest.itertuples()],
    f"tail -n +2 {ADMIN / 'shared_raw_manifest_rows.csv'} >> {SHARED_RAW}/manifest.csv",
    'chmod -R a-w "$dest"',
    'echo "[raw copy] done: $(ls "$dest" | wc -l) files"']) + "\n")
script.chmod(0o755)
print(f"[sources staging] rows={len(raw_rows)} bytes={int(raw_rows.bytes.sum())} script={script}", flush=True)

# %% [markdown]
# ### 8.3 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[sources compute] stopping the sampler and drawing the compute figure", flush=True)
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
(FIGURES / "compute_usage.sidecar.json").write_text(compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min())), net_mib=("net_recv_mib", "max")).reset_index().to_json(orient="records", indent=2))
summary = {"sources": len(manifest), "bytes": int(manifest.bytes.sum()), "facts": len(facts), "facts_expected": expected, "tables": len(tables), "references": len(references), "gaps": len(gaps),
           "mem3_files": sorted(p.name for p in MEM_DIR.glob("*_mem3_trajectory.txt")), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2))
print(f"[damage_sources_v1 done] {summary}", flush=True)
plt.show()
