# JWST-Inspect Data Plan

Data is everything for this project. This plan lists every public dataset, how to
access and download it, its license/provenance, and its size and storage
footprint. It is grounded in the proposal's dataset section
([JWST_Inspect_Harvard_NVIDIA_Final_Proposal.md](JWST_Inspect_Harvard_NVIDIA_Final_Proposal.md))
and made reproducible by the download kit in
[workstation_old (moved to shared folder)/data/](workstation_old%20(moved%20to%20shared%20folder)/data/).

All downloads land under `/data/shared/raw/` on the workstation. Since 2026-08-06
the tree is frozen: root owns every path, directories are `0555` and files `0444`,
so the `jwst` group reads and traverses and nobody but root can create, delete,
rename or overwrite anything (section "Freezing the raw tree" below).
Every file is covered by `/data/shared/raw/manifest.csv` with bytes, sha256,
source URL, and retrieved-at timestamp. A dataset too large to list row by row
(the SPEED+ extraction, the Isaac asset mirror) carries one manifest row whose
source is `local-inventory-of:<tree>` and whose file is a per-file
`relpath,bytes,sha256` inventory of that tree, so coverage stays complete either
way. `gitlab/monorepo/verify_raw_manifest.py` (student path
`data/verify_raw_manifest.py`) checks both directions and fails on either a row
whose file changed or a file no row and no inventory covers.

> Status note: sizes below are the planning estimates from the proposal; the
> *measured* sizes are in `manifest.csv` (per-file sha256).
>
> Measured download (2026-06-27, on the workstation; source of truth
> `/data/shared/raw/manifest.csv`):
> - jwst_geometry: NASA GLB seed (~1.0 MB) + curated visual/STL reference CSV.
> - jwst_imagery_fits: 13 files, ~301 MB - NGC 3132 MIRI i2d (F770W/F1130W/F1280W/F1800W) + the WR 140 MIRI i2d set + the official ERO download script.
> - ifu_cubes: 3 MIRI MRS S3D cubes, ~77 MB - WR 140, Stephan's Quintet, Cas A (NGC 3132/Carina returned no public MIRI/IFU cubes here; widen `IFU_TARGETS`/`IFU_PER_TARGET` to pull more).
> - inspector_refs: curated reference CSV (NTRS papers are citation pages; teams export the PDFs).
> - Total raw: ~378 MB. The 200-600 GB synthetic dataset (Dataset 6) is generated later by the Benchmark Replicator job, not downloaded.
>
> Updated 2026-06-29 (full pull, caps lifted): jwst_imagery_fits 113 files (~3.49 GB
> logical: all public WR 140 MIRI i2d + the NGC 3132 four-filter set + ERO script),
> ifu_cubes 23 MIRI MRS S3D cubes (~3.26 GB; NIRSpec/IFU returned none for these
> targets). Total raw ~6.3 GB logical (~2.6 GB on disk, ZFS lz4). Change scope with
> `WR140_MAX` and `IFU_PER_TARGET` (and `IFU_INSTRUMENT` for NIRSpec).
>
> Updated 2026-07-02 (expanded sources for the max plan; scripts 06-10):
> jwst_geometry +8 files (NASA model A detailed CAD, archive extracted with real
> texture maps, + print-kit STL/USDZ + USDC conversion), jwst_ephemeris 2 CSVs
> (14,602 JPL Horizons states, sun- + earth-centered, 2022-2026 @ 6h),
> env_lighting 9 files (SVS Deep Star Maps 8k/16k EXR, TSIS-1 solar spectrum,
> Au/Al/Si measured optical constants), flight_refs 1 PDF (JWST commissioning
> report incl. the real C3 MMOD strike), jwst_imagery_fits +24 NIRCam I2D
> (NGC 3132, SMACS J0723, Stephan's Quintet), speed_plus 1 zip (~16.9 GB,
> Stanford SLAB SPEED+ v2, CC BY 4.0). Raw tree ~27 GB logical.
>
> Updated 2026-08-06 (full two-way audit of the mirror, `verify_raw_manifest.py`):
> 218 manifest rows, 28.0 GB, all present and sha256-clean, plus two inventoried
> trees, isaac_assets (79,525 files, 104.9 GB) and speed_plus/speedplusv2 (69,497
> files, 17.3 GB), also clean. What the audit found and this plan now reflects:
> 149,000 files were on disk with no sha256 recorded anywhere (the model A archive
> extraction, both bulk trees, three curated CSVs), because the download kit only
> recorded rows inside `fetch()` and wrote everything else silently; the 98 GiB
> Isaac asset mirror was in no dataset list at all; and a 26 MB orphan duplicate of
> the model A stage sat at `jwst_geometry/nasa-jwst-model-a.usdc` referenced by
> nothing and mirrored again into git. The duplicate is deleted, the rest are
> recorded, `lib_data.sh` gained `record()` for locally written files, and the
> verifier is the standing gate.
>
> Updated 2026-08-07 (texture locator for Digital Twin): added section "Raw Tree
> Map And Per-Component Textures" with the annotated `/data/shared/raw/` tree,
> the `sourceimages/` map inventory, the shading-network binding cheat sheet,
> and pointers distinguishing NASA bitmaps from the Blender dome-light stub and
> from `env_lighting` optical constants. Dataset 6 now cross-links that section.

## How to download everything

```bash
# On the workstation, as apmc5 (NOT root), after 70_python_env.sh:
export MAST_PY=/data/shared/env/miniforge3/envs/jwst-astro/bin/python
cd "<buildout kit>/data"    # workstation_old (moved to shared folder)/data in the admin repo
./download_all.sh           # runs 01..10, builds manifest.csv with checksums
cat /data/shared/raw/manifest.csv
```

Each step is idempotent (existing files are kept and re-hashed). Direct, stable
URLs use `curl`; MAST products use `astroquery` via `mast_fetch.py`.

## Datasets

### 1. JWST geometry + visual references
- Purpose: build the JWST OpenUSD target with real composition.
- Sources: NASA 3D Resources GLB (direct), NASA detailed 3D-printing STL (page),
  NASA Webb visual reference pages, Data.gov legacy Maya model.
- Download: `01_jwst_geometry.sh` (GLB direct; visual/STL pages recorded as a
  curated CSV the Digital Twin team selects from).
- Formats: GLB, STL, PNG/JPG, converted USD.
- License: NASA media usage / US Gov public domain.
- Size: ~1 MB GLB seed; 1-5 GB after STL + textures + converted USD + renders.

### 2. Inspector microsat references
- Purpose: design a credible non-contact inspection microsat.
- Sources: NASA NTRS Mini AERCam, NASA NTRS Seeker, SmallSat 2019 Seeker 1.0,
  NASA LICIACube/DART, NASA Astrobee (autonomy context only).
- Download: `02_inspector_refs.sh` (curated CSV of papers/pages; teams export PDFs).
- Formats: papers (PDF), mission pages, student-authored USD asset.
- License: NASA NTRS public / open access.
- Size: <100 MB references; 1-3 GB after the authored USD asset + textures.

### 3. JWST-ERO NGC 3132 MIRI calibrated images
- Purpose: first FITS-to-visualization pipeline; background layers; filter-to-color.
- Source: STScI MAST HLSP `jwst-ero` (direct, stable URLs).
- Download: `03_jwst_fits_ero.sh` (four filters F770W/F1130W/F1280W/F1800W + the
  official multi-file download script).
- Format: calibrated `i2d.fits`.
- License: STScI public.
- Size: ~200-300 MB for the four-filter set.

### 4. WR 140 JWST MIRI imagery
- Purpose: high-contrast visual stress test; glare/shell reference; background variety.
- Source: NASA image page (preview) + STScI MAST (FITS via astroquery).
- Download: `04_wr140_imagery.sh` (MAST `MIRI/IMAGE` `I2D` products; NASA page in CSV).
- Format: FITS (MAST), PNG/TIF previews (NASA).
- License: NASA media usage / STScI public.
- Size: 10 MB-1 GB; up to ~5 GB with extra MAST products.

### 5. JWST IFU spectral cubes (volumetric background)
- Purpose: FITS-to-VDB-to-USD volumetric backgrounds + lighting stressors.
- Source: STScI MAST (MIRI MRS / NIRSpec IFU `S3D` cubes via astroquery).
- Download: `05_ifu_cubes.sh` (a few cubes across WR 140, NGC 3132, Stephan's
  Quintet, Cas A, Carina; target list + per-target cap are env-parameterized).
- Format: `s3d.fits` cubes.
- License: STScI public.
- Size: ~1-6 GB.

### 6. JWST high-detail CAD (NASA 3D Resources model A + 3D-print kit)
- Purpose: hero-fidelity target geometry. Model A is the detailed NASA model
  (Maya source + real texture maps incl. gold reflection and wrinkled-sunshield
  maps); the 3D-print kit STL adds solid part geometry. Supersedes the 1 MB
  model B GLB as the fidelity source; model B remains the light stub seed.
- Sources: NASA 3D Resources model A page, NASA-3D-Resources GitHub, nasa3d
  print kit. License: NASA media usage / US Gov public domain.
- Download: `06_jwst_cad_detail.sh` (stages + extracts the model A archive to
  `jwst_geometry/model_a/src/`; textures are Maya IFF, teams convert to
  PNG/EXR during USD material authoring).
- Archive provenance (verified 2026-08-06): NASA publishes exactly two model A
  files, `James Webb Space Telescope (A).glb` (4,710,016 bytes) and
  `James Webb Space Telescope (A).zip` (117,832,886 bytes, 26 members). Both
  direct asset URLs are now the manifest source for the GLB and the stored ZIP;
  the GLB served bytes matching the stored sha256 exactly, and all 26 ZIP
  members are byte-identical to the extracted tree under `model_a/src/` that
  came from the legacy 7z. NASA ships no `textures/` directory and the GLB
  carries zero image textures (46 constant-color materials).
- `nasa-jwst-model-a.usdc` is a local Blender 5.1.2 export of that GLB, not a
  NASA download and not a conversion of the Maya scene. Its one external asset,
  `./textures/color_0C0C0C.exr`, is the exporter's solid-color stand-in for the
  world background on the `/root/env_light` dome light (1x1 RGBA float, linear
  Rec.709, 0.05087609, RLE). It shipped missing until 2026-08-06 and is
  regenerated by `gitlab/monorepo/rebuild_jwst_model_a_usd.py` under
  `/data/shared/tools/blender-5.1.2-linux-x64/blender`, which reproduces the
  stored stage (3,694 prims, same root children, same dome-light reference).
  The exporter names that file for its scene-linear value scaled by 255 and
  truncated per channel, so `0C` decodes as 12/255; reading the hex as a
  display-referred color and applying the sRGB transfer function (0.003677) is
  wrong by 13.8x, which is the error the Digital Twin week 1-2 report carried
  until 2026-08-06.
- The glTF export carries no texture chains, and until 2026-08-06 that was read
  as the material-to-image assignment having been destroyed. It was not. The
  authoring scene is a Maya binary IFF container that parses without Maya:
  `gitlab/monorepo/recover_maya_shading_network.py` (student path
  `data/recover_maya_shading_network.py`) reads 4,700 nodes and 5,962
  `connectAttr` records out of it and writes
  `jwst_geometry/model_a/shading_network_model_a.json`, the recorded assignment
  of 46 shading groups to their shaders, their per-input images (38 reflection
  environments, 38 bumps, 1 color map, 1 specular-rolloff map) and their 1,541
  mesh memberships, with every one of the 13 referenced images present in
  `src/sourceimages`. The export lost nothing about color either: the delivered
  materials' constant colors are identical to the Maya shaders' colors on all 44
  comparable materials. What the export really dropped is the reflection
  environment and bump chains, plus 4 shapes carrying the one layered
  (two-sided) material, which have no counterpart in the delivered stage and are
  recoverable only by re-exporting from Maya.
- Size: ~540 MB staged (112 MB NASA zip + 66 MB legacy 7z + 295 MB extracted
  Maya scene and sourceimages + GLB/USDC/STL/USDZ/previews + the recovered
  shading network JSON). Every extracted archive member now carries its own
  manifest row; before 2026-08-06 only the archives did, so the Maya scene the
  Digital Twin team reads directly had no recorded sha256.
- Per-component texture location (verified on disk 2026-08-07): the NASA bitmap
  maps live only at
  `/data/shared/raw/jwst_geometry/model_a/src/sourceimages/` (13 IFF/HDR files).
  Component assignment is recorded in
  `jwst_geometry/model_a/shading_network_model_a.json` (46 materials, 1,541 mesh
  memberships). Do not infer map roles from filenames: `refl_gold01` is the
  primary-mirror bump (and SA gold-edge reflection env), not diffuse color; the
  only color/albedo map is `sa_c3` (solar cells). The Model A GLB and the
  Blender `nasa-jwst-model-a.usdc` carry constant-color materials only; the
  small `model_a/textures/color_0C0C0C.exr` is the exporter's dome-light stub,
  not a NASA surface texture. Measured Au/Al/Si n/k for MDL live under
  `env_lighting/optical_constants/` (optics, not bitmaps). Full annotated tree
  and texture-to-component cheat sheet: section "Raw Tree Map And Per-Component
  Textures" below.

### 7. JWST ephemeris (JPL Horizons, object -170)
- Purpose: full orbital mechanics - the real L2 halo trajectory, sun vector over
  mission time (lighting), Earth/Moon geometry, comms-latency distances.
- Source: JPL Horizons API via astroquery (public). Measured pull: 7,301 states
  per center (2022-01-01..2026-12-31 @ 6h), sun- and earth-centered.
- Download: `07_jwst_ephemeris.sh` (`EPH_START/EPH_STOP/EPH_STEP` env knobs).
- Size: ~4 MB CSV.

### 8. Environment lighting + measured material optics
- Purpose: physically correct sun + star-field environment and measured optical
  constants grounding the MDL materials.
- Contents: NASA SVS Deep Star Maps 2020 (8k/16k EXR all-sky + galactic),
  TSIS-1 Hybrid Solar Reference Spectrum CSV (LASP LISIRD), refractiveindex.info
  n/k data for Au (mirror coating), Al and Si (sunshield layer coatings are
  aluminum + doped-silicon on kapton), and the JWST commissioning
  science-performance report (arXiv 2207.05632) documenting the real C3
  segment micrometeoroid strike (grounds the anomaly taxonomy).
- Download: `08_env_lighting.sh` (`STARMAP_RES` env knob).
- Size: ~600 MB (16k EXR dominates).

### 9. SPEED+ spacecraft pose estimation benchmark (Stanford SLAB)
- Purpose: the public benchmark for synthetic-to-real domain gap in spacecraft
  perception; grounds the Benchmark team's domain-gap methodology and gives a
  transfer-evaluation target beyond our own synthetic data.
- Source: Zenodo record 5588480 (v2), license CC BY 4.0 (per record metadata).
- Download: `09_speed_plus.sh` (~16.9 GB zip + extraction).
- Size: ~17 GB compressed, ~34 GB with extraction (measured: 16.9 GB zip, 69,497
  extracted files, 17.3 GB). The extraction is declared by one manifest row
  pointing at `speed_plus/speedplusv2_files.csv`, a per-file sha256 inventory;
  before 2026-08-06 only the zip was recorded and the 69,497 files were unhashed.

### 10. NIRCam ERO imagery (background variety)
- Purpose: higher-resolution near-IR backgrounds + filter variety beyond the
  MIRI-only pull.
- Source: STScI MAST via astroquery; parameterized by `NIRCAM_TARGETS` /
  `NIRCAM_PER_TARGET` (default: NGC 3132, SMACS J0723, Stephan's Quintet).
- Download: `10_nircam_ero.sh`. Measured pull: 24 I2D files, ~2.5 GB.

### 11. Isaac Sim asset mirror (NVIDIA, staged not downloaded per-run)
- Purpose: the Isaac Sim / Omniverse asset pack the Autonomous and Digital Twin
  teams compose against locally instead of streaming from the NVIDIA content CDN
  on every run.
- Source: the five-part complete asset pack for Isaac Sim 6.0.1,
  `https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.1.{001..005}.zip`,
  downloaded 2026-07-07/08 and extracted to `/data/shared/raw/isaac_assets/6.0.1/`.
  The zip parts were removed after extraction; their md5 sums and the script that
  pulled them are kept as `isaac_assets/../provenance/isaac_assets_download_record.txt`
  and `provenance/isaac_assets_fetch_all.sh` in the raw tree, both with manifest
  rows, so the tree is rebuildable from upstream.
- Size: measured 79,525 files, 104.9 GB (97.7 GiB). Declared by one manifest row
  pointing at `isaac_assets/isaac_assets_files.csv`, a per-file sha256 inventory;
  the tree is excluded from the git mirror by `GITLAB_DATA_EXCLUDE`.
- Where this went wrong, recorded rather than papered over: the pack was fetched
  outside the `NN_*.sh` kit, so nothing wrote it into `manifest.csv` and nothing
  listed it in this plan. It sat unmanifested and unmentioned until the
  2026-08-06 audit, and its acquisition record sat in an admin folder that no
  document pointed at. Both are fixed above; the general rule the miss violates
  is that an acquisition outside the kit still has to end with `record()`.

### 12. Synthetic benchmark dataset (generated, not downloaded)
- Purpose: main ML dataset for policy training, perception baselines, anomaly
  detection, and the R2P benchmark.
- Source: generated on the workstation by the Benchmark team via Omniverse
  Replicator + Isaac Sim (`groups/benchmark/src/replicator_generate.py`,
  `groups/benchmark/sbatch/generate_dataset.sbatch`).
- Format: RGB, depth, semantic + instance segmentation, (optional normals/flow),
  camera intrinsics/extrinsics, inspector state, action, reward, lighting/material
  params, anomaly masks, task labels, episode metadata (schema:
  `groups/benchmark/interface/synthetic_schema_v0.json`).
- Size: target 200-600 GB (do not shrink to "make it run" - scale is the point).

## Raw Tree Map And Per-Component Textures

Where to get texture information for each JWST component, and how the raw tree is laid out. Measured against `/data/shared/raw/` and `manifest.csv` on 2026-08-07.

### Texture Sources (What To Open)

- **Bitmap maps (NASA Model A):** `/data/shared/raw/jwst_geometry/model_a/src/sourceimages/` — 13 Maya IFF/HDR files extracted from the NASA Model A zip. Convert to PNG/EXR during USD/MDL authoring (G1-01).
- **Material → texture → mesh assignment:** `/data/shared/raw/jwst_geometry/model_a/shading_network_model_a.json` — recovered from the Maya `.mb` authoring scene; 46 shading groups, roles `reflection_environment` (38), `reflection_normal` (39), `bump` (38), `color` (1), `specular_rolloff` (1), and 1,541 mesh memberships. This is the sole authority for which map binds to which component; do not infer from filenames.
- **Authoring scene:** `/data/shared/raw/jwst_geometry/model_a/src/James Webb Space Telescope.mb` — source of the shading network recovery.
- **Measured optical constants (MDL, not bitmaps):** `/data/shared/raw/env_lighting/optical_constants/` — Au, Al, Si n/k YAML from refractiveindex.info.
- **Not surface textures:** Model A GLB / `nasa-jwst-model-a.usdc` (constant colors only); `model_a/textures/color_0C0C0C.exr` (Blender dome-light 1×1 stub); model B GLB; print-kit STL/USDZ; FITS/IFU science imagery; Isaac and SPEED+ trees.

### Texture To Component Cheat Sheet

| Map | Role in shading network | Typical components |
|---|---|---|
| `09_jwst_a_refl_gold01.iff` | bump / reflection_normal on mirror; reflection_environment on SA gold edge | primary mirror segments; solar-array gold edge |
| `09_jwst_a_shield_wrinkled_v4_2k.iff` | bump / reflection_normal | sunshield pink and silver faces |
| `09_jwst_a_sa_c3.iff` | color (only albedo map in the corpus) | solar-array cells |
| `09_jwst_a_sa_b3.iff` | bump / reflection_normal / specular_rolloff | solar-array cells |
| `09_jwst_a_ssm.iff` | bump / reflection_normal | secondary support / SSM ring |
| `09_jwst_a_f1_b_1k.iff` | bump / reflection_normal | most MLI / pink / black / silver covers |
| `09_jwst_a_f3_b_1k.iff` | bump / reflection_normal | omni-mirror / secondary-ish silver path |
| `09_jwst_a_brushed02_1k.iff` | bump / reflection_normal | aluminum booms, prop structure, graphite |
| `09_jwst_a_refl_pink01.iff` | reflection_environment | pink MLI, bipod, shield pink side |
| `09_jwst_a_refl_silver01.iff` | reflection_environment | silver MLI, core covers, shield silver side |
| `09_jwst_a_refl_black02.iff` | reflection_environment | black MLI, carbon, tower |
| `09_jwst_a_refl_beams01.iff` / `.hdr` | reflection_environment | booms, SSM ring, prop alum, solar cells |

Constant-color-only materials (no maps): black/white paint, baffles, some cleats, `shld_double`, and similar. Base color still comes from the Maya shader `c` parameter in the JSON. Reflection-environment maps are a legacy pre-path-tracing technique; under RTX path tracing they are recorded but deliberately left unbound (Digital Twin plan rev4 / G1-05).

Inspect any material's bindings:

```bash
python3 -c "
import json
d=json.load(open('/data/shared/raw/jwst_geometry/model_a/shading_network_model_a.json'))
for r in d['records']:
    imgs=[(t['role'], t['image']) for t in r['textures']]
    print(r['usd_material_name'], r['mesh_count'], imgs)
"
```

### Annotated Raw Tree

Bulk trees (`isaac_assets` ~80k files, `speed_plus` ~70k files) are summarized; every other path below is listed. Comments describe what each node provides.

```text
/data/shared/raw/                                          # frozen root-owned raw corpus; indexed by manifest.csv
├── manifest.csv                                           # sha256 + source URL + retrieved-at for every file/inventory
│
├── jwst_geometry/                                         # NASA JWST geometry + the texture corpus
│   ├── James_Webb_Space_Telescope_B.glb                   # light stub (~1 MB); no useful textures
│   ├── James_Webb_Space_Telescope_B_preview.png           # preview still for model B
│   ├── curated/
│   │   └── jwst_visual_refs.csv                           # curated links to NASA visual/STL reference pages
│   ├── print_kit/
│   │   ├── All_pieces_with_supports.stl                   # solid 3D-print geometry (no textures)
│   │   └── All_pieces_with_supports.usdz                  # local conversion of the STL
│   └── model_a/                                           # hero-fidelity NASA Model A
│       ├── James_Webb_Space_Telescope_A.glb               # NASA glTF: 46 constant-color mats, zero image textures
│       ├── James_Webb_Space_Telescope_A_preview.png       # preview still
│       ├── James_Webb_Space_Telescope_A_src.7z            # legacy archive of the Maya package
│       ├── nasa-jwst-model-a.usdc                         # local Blender export of the GLB (not Maya)
│       ├── shading_network_model_a.json                   # material↔texture↔mesh map (authority for components)
│       ├── textures/
│       │   └── color_0C0C0C.exr                           # Blender dome-light 1x1 stub only (not NASA surface maps)
│       └── src/                                           # extracted NASA zip contents
│           ├── James_Webb_Space_Telescope_A_src.zip       # NASA zip (geometry + Maya + sourceimages)
│           ├── James Webb Space Telescope.mb              # Maya binary authoring scene (~268 MB)
│           └── sourceimages/                              # NASA texture maps (Maya IFF / HDR)
│               ├── 09_jwst_a_brushed02_1k.iff             # brushed-metal bump (booms, prop alum, graphite)
│               ├── 09_jwst_a_f1_b_1k.iff                   # general foil/MLI bump (most pink/black/silver MLI)
│               ├── 09_jwst_a_f3_b_1k.iff                   # bump for omni-mirror / secondary-ish silver path
│               ├── 09_jwst_a_refl_beams01.hdr              # HDR reflection env (prop alum, solar cells)
│               ├── 09_jwst_a_refl_beams01.iff              # same family, IFF env (booms, SSM ring, etc.)
│               ├── 09_jwst_a_refl_black02.iff              # black MLI / carbon / tower reflection env
│               ├── 09_jwst_a_refl_gold01.iff               # gold: mirror bump + SA gold-edge reflection env
│               ├── 09_jwst_a_refl_pink01.iff               # pink MLI / bipod / shield pink side env
│               ├── 09_jwst_a_refl_silver01.iff             # silver MLI / core covers / shield silver side env
│               ├── 09_jwst_a_sa_b3.iff                     # solar-array bump + specular rolloff
│               ├── 09_jwst_a_sa_c3.iff                     # only color/albedo map (solar cells)
│               ├── 09_jwst_a_shield_wrinkled_v4_2k.iff     # sunshield wrinkle bump (pink + silver layers)
│               ├── 09_jwst_a_ssm.iff                       # secondary-support / SSM ring bump
│               └── .mayaSwatches/                         # Maya thumbnail swatches only (ignore for USD)
│
├── env_lighting/                                          # lighting + measured optics (grounds MDL, not bitmaps)
│   ├── optical_constants/
│   │   ├── Au_Babar.yml / Au_Johnson.yml                  # gold n/k (primary mirror coating)
│   │   ├── Al_Mathewson.yml / Al_McPeak.yml               # aluminum n/k (sunshield / foil coatings)
│   │   └── Si_Aspnes.yml                                  # silicon n/k (doped-Si on Kapton layers)
│   ├── solar/
│   │   └── tsis1_hsrs.csv                                 # TSIS-1 solar spectrum (sun irradiance)
│   └── starmaps/
│       ├── starmap_2020_8k.exr / _16k.exr / _8k_gal.exr   # NASA SVS Deep Star Maps (HDRI env)
│
├── jwst_ephemeris/                                        # JPL Horizons states (sun vector / lighting epoch)
│   ├── jwst_horizons_vectors_sun_*.csv
│   └── jwst_horizons_vectors_earth_*.csv
│
├── jwst_imagery_fits/                                     # STScI science FITS (background / viz context)
│   ├── ngc3132/                                           # MIRI ERO i2d filters
│   ├── wr140/                                             # WR 140 MIRI i2d
│   ├── nircam_ngc3132/ nircam_smacsj072337327/ ...        # NIRCam i2d
│   └── ...
│
├── ifu_cubes/                                             # MIRI MRS S3D spectral cubes (volumetric BG)
│   ├── wr_140/ cas_a/ stephans_quintet/ ngc_3132/ carina_nebula/
│
├── inspector_refs/                                        # inspector microsat heritage refs (not JWST textures)
│   ├── curated/inspector_refs.csv
│   └── jwst_commissioning_performance_2207.05632.pdf      # C3 MMOD strike report (anomaly taxonomy)
│
├── isaac_assets/                                          # NVIDIA Isaac Sim asset mirror (~80k files; not JWST textures)
├── speed_plus/                                            # Stanford SPEED+ pose benchmark (~70k files)
└── provenance/                                            # download records for bulk trees
```

## Storage and scale plan

| Data group | Planning size | Lands in |
|---|---|---|
| JWST GLB seed | ~1 MB | `/data/shared/raw/jwst_geometry/` |
| JWST STL + visual refs | 1-5 GB | `/data/shared/raw/jwst_geometry/` |
| Inspector refs + USD asset | 1-3 GB | `/data/shared/raw/inspector_refs/`, `/data/shared/assets/` |
| NGC 3132 MIRI FITS | 200-300 MB | `/data/shared/raw/jwst_imagery_fits/ngc3132/` |
| WR 140 imagery | up to ~5 GB | `/data/shared/raw/jwst_imagery_fits/wr140/` |
| IFU cubes | 1-6 GB | `/data/shared/raw/ifu_cubes/` |
| Model A detailed CAD + print kit | ~540 MB | `/data/shared/raw/jwst_geometry/model_a/`, `print_kit/` |
| JWST ephemeris (Horizons) | ~4 MB | `/data/shared/raw/jwst_ephemeris/` |
| Star maps + solar spectrum + optics | ~600 MB | `/data/shared/raw/env_lighting/` |
| SPEED+ v2 | ~34 GB extracted | `/data/shared/raw/speed_plus/` |
| NIRCam ERO imagery | ~2.5 GB | `/data/shared/raw/jwst_imagery_fits/nircam_*/` |
| Isaac Sim asset mirror | ~105 GB | `/data/shared/raw/isaac_assets/` |
| Synthetic dataset | 200-600 GB | `/data/shared/datasets/` |
| Checkpoints/logs/renders | 100-300 GB | `/data/shared/checkpoints/`, team dirs |

Plan: at least 1 TB active, 4 TB+ preferred. The workstation's 16 TB NVMe holds
this comfortably; overflow and cold copies go to the NAS. Per-team and per-user
quotas (see [workstation_old (moved to shared folder)/setup/30_storage.sh](workstation_old%20(moved%20to%20shared%20folder)/setup/30_storage.sh))
keep any one user from filling the disk.

## Provenance and reproducibility

- `manifest.csv` (bytes, sha256, URL, retrieved-at) is the source of truth for
  what is on disk and where it came from. A file this kit writes rather than
  downloads (a curated CSV, an archive extraction, a local conversion or
  recovery) is recorded by `record()` in `data/lib_data.sh` with a
  `local-*-from:` source, so "downloaded" and "generated here" are both covered
  and distinguishable.
- `verify_raw_manifest.py` is the gate: it fails on a row whose file is gone,
  resized or rehashed, and equally on a file that no row and no inventory
  covers. Run it after any change to the raw tree, before re-seeding git.
- Selection is parameterized (filters, targets, per-target caps), never a
  handpicked file list, per [.cursor/rules/project.mdc](.cursor/rules/project.mdc).
  One deviation is recorded rather than hidden: the three curated reference CSVs
  (`jwst_visual_refs.csv`, `inspector_refs.csv`, `wr140_refs.csv`) are literal
  URL lists inside their download scripts. They are pointers to public reference
  pages, not selected data, and none of them feeds a metric.
- Re-running `download_all.sh` reproduces the raw tree; re-running the Replicator
  job from its fixed seed reproduces the synthetic dataset.

## Freezing the raw tree

Until 2026-08-06 every subdirectory of `/data/shared/raw` was mode `2775` with
group `jwst`, which means every student on the box could overwrite or delete any
raw file, and nothing would have noticed. The tree is now frozen by
`jwst-raw-lock` (`workstation_old (moved to shared folder)/admin/jwst-raw-lock`, installed at
`/usr/local/sbin/jwst-raw-lock`, knobs in `/etc/jwst/raw-lock.env`), in three
independent layers.

- **Ownership.** `root:jwst`, `0555` directories, `0444` files. Creating,
  deleting, renaming or overwriting anything needs root. Reads and traversal for
  the `jwst` group are unchanged, so every team pipeline keeps working untouched.
- **Snapshot.** Every lock and every unlock takes a ZFS snapshot of the dataset
  holding the tree (`zdata/jwst@jwst-raw-<UTC>`, 12 kept). The pre-change bytes
  survive even a root mistake and restore by copying out of
  `/data/.zfs/snapshot/<snapshot>/shared/raw/...`.
- **Baseline.** A per-file sha256 of every file plus one root hash over
  the whole sorted list, written outside the tree to
  `/data/shared/admin/raw_integrity/` as root-owned `0444`, so a tamper cannot
  rewrite its own evidence. Current baseline `baseline_20260807T030704Z`,
  149,241 files, 150.2 GB, root sha256
  `82253cc6d3267ed679126778a85aa6b08ce6db79218f50bcbae925e9d235ed22`
  (the first, `baseline_20260807T025402Z` at 149,239 files, was superseded the same
  night by the unlock that recorded the Isaac pack's upstream source).

`jwst-raw-verify.timer` runs `jwst-raw-lock verify` daily: it re-hashes the whole
tree against the baseline (about 25 seconds for 150 GB at 12 workers), fails the
unit on any added, removed, resized or rewritten file, and separately reports any
path that has drifted out of the locked ownership and mode. Both the baseline and
the lock refuse to run unless `verify_raw_manifest.py` passes first, so an
incomplete tree can never be frozen and called good.

Changing the data is a deliberate, audited sequence, not an edit:

```bash
sudo jwst-raw-lock unlock --reason "adding the NIRCam F444W pull"
cd "workstation_old (moved to shared folder)/data" && ./10_nircam_ero.sh          # or whatever the change is
sudo jwst-raw-lock lock --baseline
```

Unlock refuses to run without a reason, and every baseline, lock, unlock and
failed verify appends a line to
`/data/shared/admin/raw_integrity/audit.log` with who ran it, when, and the root
hash in force at the time. The download kit checks the lock before its first
write and tells the operator to unlock rather than failing halfway through a
download.

Two consequences worth knowing. The git data mirror copies out of the raw tree
instead of hardlinking into it (hardlinks to root-owned files are refused by
`fs.protected_hardlinks`, and a hardlink would let a git operation reach the
canonical inode); the mirror costs 7.17 GiB of disk and is fully decoupled. And
any tool that expects to write next to the data it reads, an Isaac Sim content
browser writing thumbnails into the asset mirror for instance, will now get a
permission error instead of silently mutating raw; that is the intended behavior
and the daily verify would have caught it either way.
