# %% [markdown]
# # 1. SPH Materials
# Build the material models of the mirror crater runs from public data alone: Hugoniot points read from the LASL compendium and checked against their own redundant columns, fitted on the GPU, combined with published Grueneisen, elastic and strength values into Mie-Grueneisen tables in the miluphcuda tabulated format.
#
# ## Contents
# - [1. SPH Materials](#1-sph-materials)
# - [2. Setup & Parameters](#2-setup--parameters)
# - [3. Downloads & Facts](#3-downloads--facts)
# - [4. Hugoniot Data](#4-hugoniot-data)
# - [5. Elastic, Thermal & Strength Constants](#5-elastic-thermal--strength-constants)
# - [6. Equation Of State Tables](#6-equation-of-state-tables)
# - [7. Gates, Gaps & Summary](#7-gates-gaps--summary)
#
# **Goal:** every number a crater run's material model carries traces to a page of a public document or to a fit over published points.
# **Deliverables:** validated Hugoniot point tables, fits with residuals, printed-fit crops, EOS tables, a materials record with provenance, and a gaps table.
# **Acceptance:** the fits reproduce LASL's own printed fits where LASL prints one and the measured pressures at each particle velocity, the tables reproduce their fits and the measured ambient sound speeds, and every derived or substituted value is named.

# %% [markdown]
# ## 2. Setup & Parameters
# Load the libraries, read the knobs, assert the scheduled GPU and start the compute sampler.

# %% [markdown]
# ### 2.1 Imports
# Load the file, table, plotting and GPU APIs this notebook uses.

# %%
# Load the libraries this experiment uses, each with its role.
import json  # materials record and sidecars
import os  # documented knobs
import subprocess  # OCR engine version
import sys  # interpreter version
import time  # elapsed time
from pathlib import Path  # artifact paths

import cupy as cp  # Hugoniot fits and EOS tables on the allocated GPU
import matplotlib.pyplot as plt  # Hugoniot and table figures
import numpy as np  # host arrays for plotting and writing
import pandas as pd  # points, facts and manifest
import psutil  # host resources
import yaml  # source catalog
from IPython.display import Image as ShowImage  # printed-fit crops
from IPython.display import display  # tables in the executed notebook
from tqdm.auto import tqdm  # loop progress

import dtlib  # locate the package
from dtlib import damage_sources as ds  # downloads, text and facts
from dtlib import sph_materials as sm  # Hugoniot parsing, fits and tables
from dtlib import telemetry  # background compute sampler

print(f"[materials imports] python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__} cupy={cp.__version__}", flush=True)
print(f"[materials imports] sph_materials={sm.__file__} damage_sources={ds.__file__} psutil={psutil.__version__}", flush=True)

# %% [markdown]
# ### 2.2 Parameters
# Every knob is read from the environment with its documented default; the attempt root comes from `tools/allocate_attempt.py`.

# %%
# Resolve the parameters and the output tree.
PACKAGE_ROOT = Path(dtlib.__file__).resolve().parents[2]
RUN_MODE = os.environ.get("DT_RUN_MODE", "full")
SEED = int(os.environ.get("DT_SEED", "50"))
ATTEMPT_ROOT = Path(os.environ["DT_ATTEMPT_ROOT"])
CATALOG_PATH = PACKAGE_ROOT / os.environ.get("DT_SPH_MATERIALS", "config/damage/sph_materials_v1.yaml")
POLL_S = float(os.environ.get("DT_SOURCES_POLL_S", "5"))
EXPECTED_GPUS = int(os.environ.get("DT_EXPECTED_GPUS", "1"))
HINGE_POINTS = int(os.environ.get("DT_HUGONIOT_HINGE_POINTS", "400"))
HINGE_MARGIN = float(os.environ.get("DT_HUGONIOT_HINGE_MARGIN_KMS", "0.2"))
PUB_GRID = int(os.environ.get("DT_PUBLISHED_FIT_GRID", "200"))
N_RHO = int(os.environ.get("DT_EOS_N_RHO", "400"))
N_E = int(os.environ.get("DT_EOS_N_E", "300"))
RHO_MIN_FRAC = float(os.environ.get("DT_EOS_RHO_MIN_FRAC", "0.5"))
ETA_SLOPE_FRAC = float(os.environ.get("DT_EOS_ETA_SLOPE_FRAC", "0.9"))
ETA_CAP = float(os.environ.get("DT_EOS_ETA_CAP", "0.65"))
E_MIN = float(os.environ.get("DT_EOS_E_MIN_JKG", "1"))
E_MAX = float(os.environ.get("DT_EOS_E_MAX_JKG", "1e9"))
OUTPUT_ROOT = ATTEMPT_ROOT / "outputs"
RAW, TABLES, FIGURES, EOS, OCR = (OUTPUT_ROOT / name for name in ("raw", "tables", "figures", "eos", "ocr"))
for folder in tqdm((RAW, TABLES, FIGURES, EOS, OCR), desc="folders"):
    folder.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
np.random.seed(SEED)
print(f"[materials params] run_mode={RUN_MODE} seed={SEED} attempt={ATTEMPT_ROOT} catalog={CATALOG_PATH}", flush=True)
print(f"[materials params] hinge_points={HINGE_POINTS} eos_grid={N_RHO}x{N_E} rho_min_frac={RHO_MIN_FRAC} eta_cap={ETA_CAP} e_range=[{E_MIN:g},{E_MAX:g}] J/kg", flush=True)

# %% [markdown]
# ### 2.3 Device, OCR Engine & Compute Sampler
# Assert the scheduled GPU, report the OCR engine that re-reads the scanned tables, and start the compute sampler.

# %%
# Check the allocation and the OCR engine, then start the sampler.
devices = cp.cuda.runtime.getDeviceCount()
if devices != EXPECTED_GPUS:
    raise RuntimeError(f"expected {EXPECTED_GPUS} CUDA device(s) in the allocation, detected {devices}")
props = cp.cuda.runtime.getDeviceProperties(0)
print(f"[materials device] job={os.environ.get('SLURM_JOB_ID', 'absent')} device={props['name'].decode()} vram_gib={props['totalGlobalMem'] / 2**30:.1f} cuda_runtime={cp.cuda.runtime.runtimeGetVersion()}", flush=True)
ocr_version = subprocess.run([sm.TESSERACT, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
print(f"[materials ocr] engine={sm.TESSERACT} version={ocr_version} dpi={sm.OCR_DPI}", flush=True)
sampler = telemetry.Sampler(interval_s=POLL_S).start()
sampler.set_phase("downloads")
print(f"[materials compute] sampling every {POLL_S} s cpus={psutil.cpu_count()} ram_gib={psutil.virtual_memory().total / 2**30:.0f}", flush=True)

# %% [markdown]
# ## 3. Downloads & Facts
# Fetch every catalog source into the attempt with its digest, then read each catalog fact from its own document.

# %% [markdown]
# ### 3.1 Fetch
# Download each source with URL, retrieved-at, bytes and sha256.

# %%
# Load the catalog and download every source.
catalog = yaml.safe_load(CATALOG_PATH.read_text())
sources = {s["id"]: s for s in catalog["sources"]}
suffix = {"pdf": ".pdf", "html": ".html"}
manifest_rows, documents = [], {}
for source in tqdm(catalog["sources"], desc="sources"):
    dest = RAW / f"{source['id']}{suffix[source['kind']]}"
    manifest_rows.append({"source_id": source["id"], **ds.fetch(source["url"], dest)})
    documents[source["id"]] = dest
manifest = pd.DataFrame(manifest_rows)
manifest.to_csv(TABLES / "source_manifest.csv", index=False)
print(f"[materials fetch] files={len(manifest)} bytes={int(manifest.bytes.sum())} manifest={TABLES / 'source_manifest.csv'}", flush=True)
display(manifest[["source_id", "bytes", "sha256", "retrieved_at_utc", "http_status"]])

# %% [markdown]
# ### 3.2 Facts
# Match each catalog fact in its own document; a fact that is not found stops the run.

# %%
# Read every catalog fact with its page and snippet.
sampler.set_phase("facts")
texts = {sid: ds.document_pages(path, sources[sid]["kind"]) for sid, path in tqdm(documents.items(), desc="text")}
fact_rows = []
for source_id, pages in tqdm(list(texts.items()), desc="facts"):
    for item in sources[source_id].get("facts", []):
        found = ds.find_fact(pages, item["pattern"], sources[source_id].get("ocr_fixes"))
        fact_rows.append({"source_id": source_id, "fact": item["id"], "values": found["groups"], "unit": item["unit"], "page": found["page"], "meaning": item["meaning"], "snippet": found["snippet"]})
facts = pd.DataFrame(fact_rows)
facts.to_csv(TABLES / "facts.csv", index=False)
print(f"[materials facts] matched={len(facts)} of {sum(len(s.get('facts', [])) for s in catalog['sources'])} table={TABLES / 'facts.csv'}", flush=True)
pd.set_option("display.max_colwidth", 110)
display(facts[["source_id", "fact", "values", "unit", "page", "meaning"]])


def fact(source_id, fact_id):
    """Numeric values of one matched fact."""
    return [ds.number(v) for v in facts[(facts.source_id == source_id) & (facts.fact == fact_id)]["values"].iloc[0]]


# %% [markdown]
# ## 4. Hugoniot Data
# Read the shock tables of every material from LASL's text layer and from a fresh 400 dpi OCR, keep only rows whose redundant columns agree, fit the shock-particle velocity relation on the GPU, and compare with LASL's own printed fits.

# %% [markdown]
# ### 4.1 Validated Points
# Parse each material section; every kept row satisfies the momentum jump condition or the reported compression, and every rejected row is counted.

# %%
# Parse and validate the Hugoniot points of every material.
sampler.set_phase("hugoniot")
lasl_pdf = documents["lasl_shd"]
points, sections = {}, {}
for mat in tqdm(catalog["lasl_materials"], desc="lasl"):
    best, seen, meta = sm.lasl_points(lasl_pdf, mat["pattern"], OCR)
    best.to_csv(TABLES / f"hugoniot_points_{mat['id']}.csv", index=False)
    seen.to_csv(TABLES / f"hugoniot_rows_seen_{mat['id']}.csv", index=False)
    points[mat["id"]], sections[mat["id"]] = best, meta
    print(f"[materials lasl] {mat['id']} pages={meta['first_page']}-{meta['last_page']} rho0={meta['rho0']} cl={meta['c_long_kms']} cs={meta['c_shear_kms']} rows_seen={meta['rows_seen']} rejected={meta['rows_rejected']} kept={len(best)} status={best.status.value_counts().to_dict()}", flush=True)
summary_points = pd.DataFrame([{"material": k, **{f: v for f, v in m.items() if f != "printed_fits"}, "kept": len(points[k])} for k, m in sections.items()])
display(summary_points)

# %% [markdown]
# ### 4.2 Printed Fits
# Re-read LASL's printed shock-particle velocity fit from an upscaled crop of each page; the crops are shown so no read is trusted unseen.

# %%
# Crop and re-read the printed fits.
printed = {}
for mat in tqdm(catalog["lasl_materials"], desc="printed fits"):
    meta = sections[mat["id"]]
    printed[mat["id"]] = sm.printed_fit_crops(lasl_pdf, meta["first_page"], meta["last_page"], OCR)
    for item in printed[mat["id"]]:
        print(f"[materials printed] {mat['id']} page={item['page']} reread='{item['reread']}' c0={item['c0']} s={item['s']} crop={item['png']}", flush=True)
        display(ShowImage(filename=item["png"], width=420))
print(f"[materials printed] materials with a printed linear fit: {[k for k, v in printed.items() if v]}", flush=True)

# %% [markdown]
# ### 4.3 Sound Speeds & Elastic Limit
# Derive each material's bulk sound speed from LASL's longitudinal and shear sound velocities, the anchor of the low-pressure Hugoniot, and the particle velocity at silica's Hugoniot elastic limit, its first break.

# %%
# Compute the bulk sound speeds and the silica elastic-limit particle velocity.
elastic = {}
for mid, meta in tqdm(sections.items(), desc="moduli"):
    g, k, nu = sm.elastic_from_sound(meta["rho0"], meta["c_long_kms"], meta["c_shear_kms"])
    elastic[mid] = {"shear_pa": g, "bulk_pa": k, "poisson": nu, "bulk_cs_ms": float(np.sqrt(k / (meta["rho0"] * 1e3)))}
    print(f"[materials elastic] {mid} G={g / 1e9:.1f} GPa K={k / 1e9:.1f} GPa nu={nu:.3f} bulk_cs={elastic[mid]['bulk_cs_ms']:.0f} m/s", flush=True)
hel = fact("fused_silica_hel", "hel")[0] * 1e9
up_hel = hel / (sections["fused_silica"]["rho0"] * 1e3 * sections["fused_silica"]["c_long_kms"] * 1e3) / 1e3
print(f"[materials elastic] silica HEL={hel / 1e9} GPa -> particle velocity at the elastic limit {up_hel:.3f} km/s", flush=True)

# %% [markdown]
# ### 4.4 Fits On The GPU
# Fit an unanchored line to every material for the comparison with LASL's printed fits and the slope rule, and the catalog's continuous piecewise model for the tables, its breaks chosen by a GPU grid search.

# %%
# Fit every material's Hugoniot on the device.
fits, fit_rows = {}, []
for mat in tqdm(catalog["lasl_materials"], desc="fits"):
    shock = points[mat["id"]][points[mat["id"]].status != "sound_speed"]
    up, us = cp.asarray(shock.up.values), cp.asarray(shock.us.values)
    linear = sm.fit_hugoniot(up, us, xp=cp)
    anchor = elastic[mat["id"]]["bulk_cs_ms"] / 1e3 if mat["anchor"] == "bulk" else None
    first = up_hel if mat["first_break"] == "hel" else None
    model = sm.fit_hugoniot(up, us, xp=cp, n_breaks=mat["n_breaks"], anchor=anchor, first_break=first, grid_points=HINGE_POINTS, margin=HINGE_MARGIN)
    fits[mat["id"]] = model
    p_fit = sections[mat["id"]]["rho0"] * cp.asnumpy(sm.us_of_up(up, model, cp)) * shock.up.values
    pf = printed[mat["id"]][0] if printed[mat["id"]] else {"c0": None, "s": None}
    fit_rows.append({"material": mat["id"], "n": linear["n"], "c0_kms": linear["c0"], "s": linear["slopes"][0], "sigma_c0": linear["sigma_c0"], "sigma_s": linear["sigma_s1"], "rmse_linear": linear["rmse"], "printed_c0": pf["c0"], "printed_s": pf["s"],
                     "model": model["model"], "anchored": model["anchored"], "model_c0": model["c0"], "slopes": model["slopes"], "breaks": model["breaks"], "rmse_model": model["rmse"],
                     "p_at_up_rms": float(np.sqrt(np.mean(((p_fit - shock.p.values) / shock.p.values) ** 2))), "up_min": float(shock.up.min()), "up_max": float(shock.up.max())})
fit_table = pd.DataFrame(fit_rows)
fit_table.to_csv(TABLES / "hugoniot_fits.csv", index=False)
print(f"[materials fits] device={props['name'].decode()} break_grid={HINGE_POINTS} table={TABLES / 'hugoniot_fits.csv'}", flush=True)
display(fit_table.round(4))

# %% [markdown]
# ### 4.5 Hugoniot Figure
# Plot shock against particle velocity with the chosen fit and the printed fit, and the residuals underneath.

# %%
# Draw the Hugoniot fits and residuals.
print(f"[materials figure] plotting {len(fits)} Hugoniots with residuals", flush=True)
figure, axes = plt.subplots(2, len(fits), figsize=(4.2 * len(fits), 7), gridspec_kw={"height_ratios": [3, 1]})
for col, (mid, fit) in enumerate(fits.items()):
    shock = points[mid][points[mid].status != "sound_speed"]
    grid = np.linspace(0, shock.up.max() * 1.05, 200)
    ax, rax = axes[0, col], axes[1, col]
    for status, marker in (("valid", "o"), ("valid_p", "s"), ("valid_vv0", "^"), ("reconstructed", "x")):
        sel = shock[shock.status == status]
        ax.plot(sel.up, sel.us, marker, ms=4, ls="none", label=status, color="#76b900" if status == "valid" else None)
    ax.plot(grid, cp.asnumpy(sm.us_of_up(cp.asarray(grid), fit, cp)), color="black", lw=1.2, label=f"fit ({fit['model']}{', anchored' if fit['anchored'] else ''})")
    if fit["anchored"]:
        ax.plot([0], [fit["c0"]], "D", color="black", ms=5, label="bulk sound speed")
    if printed[mid] and printed[mid][0]["c0"] is not None:
        ax.plot(grid, printed[mid][0]["c0"] + printed[mid][0]["s"] * grid, "--", color="#3a3a3a", lw=1, label="LASL printed")
    ax.set_title(f"{mid} (rho0={sections[mid]['rho0']} g/cm3)")
    ax.set_xlabel("Up km/s")
    ax.set_ylabel("Us km/s")
    ax.legend(fontsize=6)
    rax.axhline(0, color="black", lw=0.6)
    rax.plot(shock.up, shock.us - cp.asnumpy(sm.us_of_up(cp.asarray(shock.up.values), fit, cp)), "o", ms=3, color="#76b900")
    rax.set_ylabel("residual km/s")
figure.tight_layout()
figure.savefig(FIGURES / "hugoniot_fits.png", dpi=110)
(FIGURES / "hugoniot_fits.sidecar.json").write_text(fit_table.to_json(orient="records", indent=2))
print(f"[materials figure] saved {FIGURES / 'hugoniot_fits.png'} with sidecar", flush=True)
plt.show()

# %% [markdown]
# ### 4.6 Published Fits
# Compare each fit with an independently published Hugoniot where the catalog names one, in shock-velocity space over the particle-velocity range both cover; the published range follows from its stress range and ambient density.

# %%
# Compare the fits with independently published Hugoniots on the device.
published_rows = []
for mat in tqdm([m for m in catalog["lasl_materials"] if "published_fit" in m], desc="published fits"):
    spec = mat["published_fit"]
    pub = fact(spec["source"], spec["fact"])
    stress = fact(spec["source"], spec["stress_range"])
    rho_pub = fact(spec["source"], spec["ambient"])[spec["rho_index"]]
    c0p, sp = pub[spec["c0"]], pub[spec["s"]]
    # particle velocity at a stress p on the published line: rho0*s*up^2 + rho0*c0*up - p = 0, with rho0 in g/cm3 and p in GPa
    up_pub = [(-c0p + np.sqrt(c0p ** 2 + 4 * sp * p / rho_pub)) / (2 * sp) for p in stress]
    row = fit_table.set_index("material").loc[mat["id"]]
    lo, hi = max(up_pub[0], row.up_min), min(up_pub[1], row.up_max)
    if lo >= hi:
        raise RuntimeError(f"{mat['id']}: published range {up_pub} does not overlap the LASL range [{row.up_min}, {row.up_max}]")
    grid = cp.linspace(lo, hi, PUB_GRID)
    us_pub = c0p + sp * grid
    max_rel = float(cp.max(cp.abs(sm.us_of_up(grid, fits[mat["id"]], cp) - us_pub) / us_pub))
    published_rows.append({"material": mat["id"], "source": spec["source"], "pub_c0": c0p, "pub_sigma_c0": pub[spec["c0_sigma"]], "pub_s": sp, "pub_sigma_s": pub[spec["s_sigma"]],
                           "fit_c0": row.c0_kms, "fit_s": row.s, "up_lo": lo, "up_hi": hi, "max_us_rel": max_rel,
                           "c0_sigmas": (row.c0_kms - c0p) / pub[spec["c0_sigma"]], "s_sigmas": (row.s - sp) / pub[spec["s_sigma"]]})
    print(f"[materials published] {mat['id']} vs {spec['source']}: published Us={c0p}+{sp}up, fit Us={row.c0_kms:.3f}+{row.s:.3f}up, overlap up {lo:.3f} to {hi:.3f} km/s, max |dUs|/Us={max_rel:.4f}", flush=True)
published_fits = pd.DataFrame(published_rows, columns=["material", "source", "pub_c0", "pub_sigma_c0", "pub_s", "pub_sigma_s", "fit_c0", "fit_s", "up_lo", "up_hi", "max_us_rel", "c0_sigmas", "s_sigmas"])
published_fits.to_csv(TABLES / "published_fits.csv", index=False)
print(f"[materials published] materials={len(published_fits)} grid={PUB_GRID} table={TABLES / 'published_fits.csv'}", flush=True)
display(published_fits.round(4))

# %% [markdown]
# ## 5. Elastic, Thermal & Strength Constants
# Derive moduli from LASL's measured sound speeds and compare with the independent published values, take Grueneisen parameters from LLNL where published and from thermodynamics or the Hugoniot slope otherwise, and set each material's yield strength from its own source.

# %% [markdown]
# ### 5.1 Elastic Moduli
# Compare the moduli from LASL's sound speeds (section 4.3) with Steinberg's Be shear modulus and Corning's silica moduli.

# %%
# Cross-check the elastic moduli against the independent sources.
sampler.set_phase("constants")
steinberg = fact("vniief_be_strength", "steinberg_be")
corning = {k: fact("corning_7980", k)[0] for k in ("bulk_gpa", "shear_gpa", "poisson", "density")}
print(f"[materials elastic] Steinberg Be G0={steinberg[0]} GPa; Corning 7980 K={corning['bulk_gpa']} G={corning['shear_gpa']} GPa nu={corning['poisson']}", flush=True)
checks = pd.DataFrame([
    {"check": "Be shear modulus", "lasl_sound_speeds": elastic["beryllium"]["shear_pa"] / 1e9, "independent": steinberg[0], "source": "vniief_be_strength (Steinberg S-200 G0)"},
    {"check": "silica shear modulus", "lasl_sound_speeds": elastic["fused_silica"]["shear_pa"] / 1e9, "independent": corning["shear_gpa"], "source": "corning_7980"},
    {"check": "silica bulk modulus", "lasl_sound_speeds": elastic["fused_silica"]["bulk_pa"] / 1e9, "independent": corning["bulk_gpa"], "source": "corning_7980"},
    {"check": "silica Poisson ratio", "lasl_sound_speeds": elastic["fused_silica"]["poisson"], "independent": corning["poisson"], "source": "corning_7980"}])
# a catalog material with published ambient density and sound speeds is checked against moduli derived from them
published_ambient = []
for mat in tqdm([m for m in catalog["lasl_materials"] if "published_ambient" in m], desc="published ambient"):
    spec = mat["published_ambient"]
    amb = fact(spec["source"], spec["fact"])
    g, k, nu = sm.elastic_from_sound(amb[spec["rho_index"]], amb[spec["cl_index"]], amb[spec["cs_index"]])
    print(f"[materials elastic] {mat['id']} published ambient rho={amb[spec['rho_index']]} cl={amb[spec['cl_index']]} cs={amb[spec['cs_index']]} -> G={g / 1e9:.2f} K={k / 1e9:.2f} GPa nu={nu:.3f} ({spec['source']})", flush=True)
    published_ambient += [{"check": f"{mat['id']} shear modulus", "lasl_sound_speeds": elastic[mat["id"]]["shear_pa"] / 1e9, "independent": g / 1e9, "source": spec["source"]},
                          {"check": f"{mat['id']} bulk modulus", "lasl_sound_speeds": elastic[mat["id"]]["bulk_pa"] / 1e9, "independent": k / 1e9, "source": spec["source"]}]
checks = pd.concat([checks, pd.DataFrame(published_ambient, columns=checks.columns)], ignore_index=True)
checks["relative_difference"] = (checks.lasl_sound_speeds - checks.independent) / checks.independent
checks.to_csv(TABLES / "elastic_cross_checks.csv", index=False)
display(checks.round(4))

# %% [markdown]
# ### 5.2 Grueneisen Parameters
# LLNL's reference-density values for Be and Au, the thermodynamic value for fused silica from Corning's expansion, specific heat and bulk modulus, and the Dugdale-MacDonald value from the fitted slope for the polymer and iron; the slope rule is also applied to Be and Au to show its error against LLNL.

# %%
# Assemble the Grueneisen parameter of each material with its route.
gref = fact("llnl_be_au_eos", "gref_be_ni_w_au")
alpha_lin = fact("corning_hpfs_brochure", "cte_5_35c")[0] * 1e-6
cp_silica = fact("corning_hpfs_brochure", "specific_heat")[0] * 1e3
gamma_silica = 3 * alpha_lin * corning["bulk_gpa"] * 1e9 / (corning["density"] * 1e3 * cp_silica)
gamma = {"beryllium": (gref[0], "published: llnl_be_au_eos Table 1 GREF"), "gold": (gref[3], "published: llnl_be_au_eos Table 1 GREF"),
         "fused_silica": (gamma_silica, "derived: 3 alpha K / (rho cp) from corning_7980 and corning_hpfs_brochure")}
for mid in tqdm([m["id"] for m in catalog["lasl_materials"] if m["id"] not in gamma], desc="slope rule"):
    gamma[mid] = (2 * fit_table.set_index("material").loc[mid, "s"] - 1, "derived: Dugdale-MacDonald 2s-1 from the linear LASL fit")
slope_rule = {mid: 2 * fit_table.set_index("material").loc[mid, "s"] - 1 for mid in ("beryllium", "gold")}
gamma_table = pd.DataFrame([{"material": k, "gamma0": v[0], "route": v[1], "slope_rule": slope_rule.get(k)} for k, v in gamma.items()])
gamma_table.to_csv(TABLES / "gruneisen.csv", index=False)
print(f"[materials gamma] slope rule vs LLNL: Be {slope_rule['beryllium']:.3f} vs {gref[0]}, Au {slope_rule['gold']:.3f} vs {gref[3]}; silica thermodynamic {gamma_silica:.4f}", flush=True)
display(gamma_table.round(4))

# %% [markdown]
# ### 5.3 Strength
# Be from Steinberg's initial yield with the work-hardened maximum kept for the bracket run, gold from the 100 nm film hardness through Tabor's factor of three, silica from its Hugoniot elastic limit under uniaxial strain, and the polymer projectile as a fluid.

# %%
# Set each material's von Mises yield strength with its route.
au = fact("au_film_nanoindent", "table2_au")
strength = {"beryllium": (steinberg[1] * 1e9, f"published: Steinberg Y0, Ymax {steinberg[2]} GPa kept for the bracket"),
            "gold": (au[6] * 1e9 / 3, f"derived: film hardness {au[6]} +- {au[7]} GPa / 3 (Tabor)"),
            "fused_silica": (sm.yield_from_hel(hel, corning["poisson"]), f"derived: HEL {hel / 1e9} GPa (1-2nu)/(1-nu), nu={corning['poisson']} from corning_7980"),
            "styrolux": (0.0, "assumed: fluid at impact pressures far above polymer strength"),
            "iron": (None, "not set: iron enters only the later iron-projectile ladder")}
# a material whose catalog entry names a strength route takes it from the catalog: fluid, or a matched fact scaled to Pa
for mat in tqdm([m for m in catalog["lasl_materials"] if "strength" in m], desc="catalog strength"):
    spec = mat["strength"]
    value = {"fluid": lambda: 0.0, "none": lambda: None}.get(spec["route"], lambda: fact(spec["source"], spec["fact"])[spec["index"]] * spec["scale_pa"])()
    strength[mat["id"]] = (value, spec["text"])
    print(f"[materials strength] {mat['id']} from the catalog: {'not set' if value is None else f'{value / 1e9:.4f} GPa'} ({spec['text']})", flush=True)
strength_table = pd.DataFrame([{"material": k, "yield_gpa": None if v[0] is None else v[0] / 1e9, "route": v[1]} for k, v in strength.items()])
strength_table.to_csv(TABLES / "strength.csv", index=False)
print(f"[materials strength] Be Y0={steinberg[1]} GPa Ymax={steinberg[2]} GPa; Au {au[6] / 3:.3f} GPa; silica {strength['fused_silica'][0] / 1e9:.2f} GPa", flush=True)
display(strength_table.round(4))

# %% [markdown]
# ## 6. Equation Of State Tables
# Build each Mie-Grueneisen table on the GPU from its Hugoniot reference and Grueneisen parameter, write it in the miluphcuda tabulated layout, and check it against the points it came from.

# %% [markdown]
# ### 6.1 Table Construction
# The density grid runs from a fraction of the initial density to a compression short of the fit's singular compression (the inverse of its upper slope); the energy grid is logarithmic above zero.

# %%
# Build and write the EOS tables on the device.
sampler.set_phase("eos_tables")
e_grid = np.concatenate([[0.0], np.logspace(np.log10(E_MIN), np.log10(E_MAX), N_E - 1)])
tables, table_rows = {}, []
for mid, fit in tqdm(fits.items(), desc="tables"):
    rho0 = sections[mid]["rho0"] * 1e3
    eta_max = min(ETA_SLOPE_FRAC * sm.singular_eta(fit), ETA_CAP)
    rho_grid = np.linspace(RHO_MIN_FRAC * rho0, rho0 / (1 - eta_max), N_RHO)
    p, csound, cs2 = sm.mie_gruneisen_table(rho0, fit, gamma[mid][0], cp.asarray(rho_grid), cp.asarray(e_grid), xp=cp)
    path = EOS / f"{mid}.table"
    sm.write_eos_table(path, rho_grid, e_grid, cp.asnumpy(p), cp.asnumpy(csound), [f"{mid} Mie-Grueneisen from LASL fit {fit['model']} c0={fit['c0']:.4f} km/s slopes={[round(s, 4) for s in fit['slopes']]} breaks={[round(b, 4) for b in fit['breaks']]} km/s", f"gamma0={gamma[mid][0]:.5f} rho0={rho0:.1f} kg/m3", "columns rho e p T(unused) cs entropy(unused) phase"])
    tables[mid] = {"rho": rho_grid, "e": e_grid, "p": cp.asnumpy(p), "cs": cp.asnumpy(csound)}
    table_rows.append({"material": mid, "path": str(path), "n_rho": N_RHO, "n_e": N_E, "rho_min": rho_grid[0], "rho_max": rho_grid[-1], "eta_max": eta_max, "negative_cs2_cells": int((cs2 < 0).sum()), "sha256": ds.sha256_file(path)})
table_index = pd.DataFrame(table_rows)
table_index.to_csv(TABLES / "eos_tables.csv", index=False)
print(f"[materials tables] wrote {len(table_index)} tables to {EOS} index={TABLES / 'eos_tables.csv'}", flush=True)
display(table_index)

# %% [markdown]
# ### 6.2 Table Against Fit & Data
# Interpolate each table on the fitted Hugoniot at the measured particle velocities (the table's own error), report the pressure at the measured densities as a diagnostic (exaggerated wherever the Hugoniot is steep in density), and compare the ambient table sound speed with the bulk sound speed from LASL's sound velocities.

# %%
# Check every table against its own Hugoniot points and sound speed.
def bilinear(table, rho, e):
    """Bilinear interpolation of a table at scattered (rho, e) points on the device."""
    rg, eg, tv = cp.asarray(table["rho"]), cp.asarray(table["e"]), cp.asarray(table["p"])
    i = cp.clip(cp.searchsorted(rg, rho) - 1, 0, rg.size - 2)
    j = cp.clip(cp.searchsorted(eg, e) - 1, 0, eg.size - 2)
    a, b = (rho - rg[i]) / (rg[i + 1] - rg[i]), (e - eg[j]) / (eg[j + 1] - eg[j])
    return (1 - a) * (1 - b) * tv[i, j] + a * (1 - b) * tv[i + 1, j] + (1 - a) * b * tv[i, j + 1] + a * b * tv[i + 1, j + 1]


check_rows = []
for mid, table in tqdm(tables.items(), desc="table check"):
    shock = points[mid][points[mid].status != "sound_speed"]
    rho0_m = sections[mid]["rho0"] * 1e3
    up_ms = shock.up.values * 1e3
    us_fit = cp.asnumpy(sm.us_of_up(cp.asarray(shock.up.values), fits[mid], cp)) * 1e3
    p_fit = rho0_m * us_fit * up_ms
    p_tab_fit = cp.asnumpy(bilinear(table, cp.asarray(rho0_m / (1 - up_ms / us_fit)), cp.asarray(0.5 * up_ms**2)))
    p_tab_data = cp.asnumpy(bilinear(table, cp.asarray(shock.rho0.values * 1e3 / (1 - shock.up.values / shock.us.values)), cp.asarray(0.5 * up_ms**2))) / 1e9
    i0 = int(np.argmin(abs(table["rho"] - rho0_m)))
    check_rows.append({"material": mid, "points": len(shock), "table_vs_fit_rms": float(np.sqrt(np.mean(((p_tab_fit - p_fit) / p_fit) ** 2))),
                       "fit_vs_points_at_up_rms": float(fit_table.set_index("material").loc[mid, "p_at_up_rms"]),
                       "diagnostic_p_at_rho_rms": float(np.sqrt(np.mean(((p_tab_data - shock.p.values) / shock.p.values) ** 2))),
                       "table_cs0_ms": float(table["cs"][i0, 0]), "lasl_bulk_cs_ms": elastic[mid]["bulk_cs_ms"]})
table_check = pd.DataFrame(check_rows)
table_check["cs0_rel"] = (table_check.table_cs0_ms - table_check.lasl_bulk_cs_ms) / table_check.lasl_bulk_cs_ms
table_check.to_csv(TABLES / "eos_table_checks.csv", index=False)
print(f"[materials check] worst table-vs-fit rms {table_check.table_vs_fit_rms.max():.4f}; worst fit-vs-points {table_check.fit_vs_points_at_up_rms.max():.4f}; worst ambient sound speed {abs(table_check.cs0_rel).max():.4f}", flush=True)
display(table_check.round(4))

# %% [markdown]
# ### 6.3 Pressure Surfaces
# Plot each table's Hugoniot pressure against density with the LASL points over it, and the pressure surface at three energies.

# %%
# Draw the pressure-density checks.
print(f"[materials figure] plotting {len(tables)} table checks", flush=True)
figure, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 4))
for axis, (mid, table) in zip(axes, tables.items(), strict=True):
    rho0 = sections[mid]["rho0"] * 1e3
    p_h, _ = sm.hugoniot_of_eta(np.clip(1 - rho0 / table["rho"], 0, None), rho0, fits[mid])
    axis.plot(table["rho"] / 1e3, p_h / 1e9, color="black", lw=1.2, label="table Hugoniot")
    for k in (0, N_E // 2, N_E - 40):
        axis.plot(table["rho"] / 1e3, table["p"][:, k] / 1e9, lw=0.7, label=f"e={table['e'][k]:.1e} J/kg")
    shock = points[mid][points[mid].status != "sound_speed"]
    axis.plot(shock.rho0 / (1 - shock.up / shock.us), shock.p, "o", ms=3, color="#76b900", label="LASL")
    axis.set_ylim(-0.1 * shock.p.max(), 1.4 * shock.p.max())
    axis.set_xlim(table["rho"][0] / 1e3, min(table["rho"][-1] / 1e3, 1.3 * (shock.rho0 / (1 - shock.up / shock.us)).max()))
    axis.set_title(mid)
    axis.set_xlabel("rho g/cm3")
    axis.set_ylabel("p GPa")
    axis.legend(fontsize=6)
figure.tight_layout()
figure.savefig(FIGURES / "eos_table_checks.png", dpi=110)
(FIGURES / "eos_table_checks.sidecar.json").write_text(table_check.to_json(orient="records", indent=2))
print(f"[materials figure] saved {FIGURES / 'eos_table_checks.png'}", flush=True)
plt.show()

# %% [markdown]
# ## 7. Gates, Gaps & Summary
# Record the materials with their provenance, state the gates, list the gaps, and close the compute record.

# %% [markdown]
# ### 7.1 Materials Record
# One JSON record per material with every value the crater runs read and the route each came from.

# %%
# Write the materials record.
record = {}
for mid in tqdm(fits, desc="record"):
    record[mid] = {"role": next(m["role"] for m in catalog["lasl_materials"] if m["id"] == mid), "rho0_kgm3": sections[mid]["rho0"] * 1e3, "hugoniot": fits[mid], "gamma0": gamma[mid][0], "gamma_route": gamma[mid][1],
                   "shear_pa": elastic[mid]["shear_pa"], "bulk_pa": elastic[mid]["bulk_pa"], "poisson": elastic[mid]["poisson"], "bulk_cs_ms": elastic[mid]["bulk_cs_ms"],
                   "yield_pa": strength[mid][0], "yield_route": strength[mid][1], "eos_table": table_index.set_index("material").loc[mid, "path"], "eos_sha256": table_index.set_index("material").loc[mid, "sha256"],
                   "n_rho": N_RHO, "n_e": N_E, "lasl_pages": [sections[mid]["first_page"], sections[mid]["last_page"]]}
record["beryllium"]["yield_max_pa"] = steinberg[2] * 1e9
(OUTPUT_ROOT / "materials.json").write_text(json.dumps(record, indent=2, default=float))
print(f"[materials record] materials={list(record)} path={OUTPUT_ROOT / 'materials.json'}", flush=True)
print(f"[materials record] Be yield {record['beryllium']['yield_pa'] / 1e9:.2f} to {record['beryllium']['yield_max_pa'] / 1e9:.2f} GPa; silica yield {record['fused_silica']['yield_pa'] / 1e9:.2f} GPa", flush=True)

# %% [markdown]
# ### 7.2 Gates
# The printed-fit gate compares with LASL's own fits, the data gate the fitted pressure at each measured particle velocity, the table gate the table against its fit, the ambient gate the table's sound speed against the measured bulk sound speed, the moduli gate the independent sources, and the published-fit gate any independently published Hugoniot in shock-velocity space.

# %%
# Evaluate the gates.
FIT_TOL = float(os.environ.get("DT_GATE_PRINTED_FIT_TOL", "0.01"))
DATA_TOL = float(os.environ.get("DT_GATE_FIT_POINTS_TOL", "0.05"))
TABLE_TOL = float(os.environ.get("DT_GATE_TABLE_INTERP_TOL", "0.01"))
CS0_TOL = float(os.environ.get("DT_GATE_CS0_TOL", "0.05"))
MODULI_TOL = float(os.environ.get("DT_GATE_MODULI_TOL", "0.05"))
PUB_TOL = float(os.environ.get("DT_GATE_PUBLISHED_FIT_TOL", "0.05"))
gate_rows = []
for row in published_fits.itertuples():
    gate_rows.append({"gate": f"{row.material} fit vs published (max Us rel)", "value": row.max_us_rel, "tolerance": PUB_TOL})
for row in tqdm(fit_table.itertuples(), desc="gates"):
    if row.printed_c0 is not None and not pd.isna(row.printed_c0):
        gate_rows.append({"gate": f"{row.material} fit vs LASL printed", "value": max(abs(row.c0_kms - row.printed_c0) / row.printed_c0, abs(row.s - row.printed_s) / row.printed_s), "tolerance": FIT_TOL})
for row in table_check.itertuples():
    gate_rows.append({"gate": f"{row.material} fit vs points at measured Up (rms)", "value": row.fit_vs_points_at_up_rms, "tolerance": DATA_TOL})
    gate_rows.append({"gate": f"{row.material} table vs fit Hugoniot (rms)", "value": row.table_vs_fit_rms, "tolerance": TABLE_TOL})
    gate_rows.append({"gate": f"{row.material} ambient sound speed vs bulk", "value": abs(row.cs0_rel), "tolerance": CS0_TOL})
for row in checks.itertuples():
    gate_rows.append({"gate": row.check, "value": abs(row.relative_difference), "tolerance": MODULI_TOL})
gates = pd.DataFrame(gate_rows)
gates["pass"] = gates.value <= gates.tolerance
gates.to_csv(TABLES / "gates.csv", index=False)
print(f"[materials gates] passed {int(gates['pass'].sum())} of {len(gates)} (printed {FIT_TOL}, data {DATA_TOL}, table {TABLE_TOL}, ambient {CS0_TOL}, moduli {MODULI_TOL}, published {PUB_TOL})", flush=True)
display(gates.round(4))

# %% [markdown]
# ### 7.3 Gaps
# Name every substitution, derivation and missing value the crater runs inherit.

# %%
# Record the gaps.
print("[materials gaps] recording substitutions, derivations and missing values", flush=True)
gaps = pd.DataFrame([
    {"item": "Be grade and temperature", "finding": "LASL tabulates sintered Be at 1.850 g/cm3 and room temperature; JWST segments are O-30 Be operating at 28 to 50 K", "consequence": "the test-condition run matches the room-temperature laboratory shots; cryogenic strength is a later bracket"},
    {"item": "Be hardening and fracture", "finding": "von Mises plasticity carries one yield value; Steinberg's hardening to Ymax and a Be spall law are not represented", "consequence": "the crater ladder brackets Y0 and Ymax; tension is recorded per particle for spall assessment"},
    {"item": "latex projectile", "finding": "LASL has no solid polystyrene; Styrolux (a styrene-butadiene copolymer) is the closest tabulated polymer", "consequence": "the latex shots use the Styrolux Hugoniot with a slope-rule Grueneisen value"},
    {"item": "gold film strength", "finding": f"no film yield measurement found; yield is hardness/3 from a 100 nm film ({au[6]} +- {au[7]} GPa hardness)", "consequence": "a derived value, bracketed later by the bulk hardness of the same paper"},
    {"item": "silica overcoat", "finding": "elastic, strength and thermal values are bulk fused silica; the overcoat is a 200 nm deposited film", "consequence": "film-specific properties remain an assumption"},
    {"item": "silica fracture statistics", "finding": "NASA's Weibull data are for ground cm-scale disks with unstated ring sizes, so no volume flaw density follows", "consequence": "coating damage is reported against a swept tensile threshold, not a single flaw density"},
    {"item": "iron and polymer Grueneisen", "finding": "no published reference-density value was sourced; the slope rule overestimates Au by the margin shown in 5.2", "consequence": "derived values carried with their route"},
    {"item": "low-pressure Hugoniot", "finding": "silica, the polymer and iron have no LASL points between zero and their first shock state; the anchored first segment joins the measured bulk sound speed to the data, with silica's break at its elastic limit", "consequence": "states in that interval are interpolated, not measured"},
    {"item": "JWST facesheet thickness", "finding": "NASA sources give a 59 mm substrate, 1 mm ribs and 13.8 kg/m2, but no facesheet thickness", "consequence": "the C3-energy run is a half-space; rear-face effects stay open"},
    *[{"item": m["id"], **m["gap"]} for m in catalog["lasl_materials"] if "gap" in m]])
gaps.to_csv(TABLES / "gaps.csv", index=False)
display(gaps)
print(f"[materials gaps] items={len(gaps)} table={TABLES / 'gaps.csv'}", flush=True)

# %% [markdown]
# ### 7.4 Compute Usage & Summary
# Plot CPU, memory, device utilization, device memory, disk and network over the run, shaded by phase, and print the summary.

# %%
# Stop the sampler, draw the compute figure and write the run summary.
print("[materials compute] stopping the sampler and drawing the compute figure", flush=True)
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
(FIGURES / "compute_usage.sidecar.json").write_text(compute.groupby("phase", sort=False).agg(minutes=("minutes", lambda v: float(v.max() - v.min()))).reset_index().to_json(orient="records", indent=2))
summary = {"sources": len(manifest), "facts": len(facts), "materials": list(record), "gates_passed": int(gates["pass"].sum()), "gates": len(gates), "gaps": len(gaps), "elapsed_s": round(time.perf_counter() - started, 1), "attempt": str(ATTEMPT_ROOT)}
(OUTPUT_ROOT / "run_summary.json").write_text(json.dumps(summary, indent=2))
print(f"[sph_materials_v1 done] {summary}", flush=True)
plt.show()
