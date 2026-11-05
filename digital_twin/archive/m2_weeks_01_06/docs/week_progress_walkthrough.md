# Week Progress Walkthrough

- **Team:** Group 1, Digital Twin
- **Audience:** a member who has read the week notebooks and wants to evaluate the increment on disk and in Isaac Sim
- **Companion:** `group1_weeks1_6_findings.md` for the science story, `group1_weeks1_6_report.md` for the certified numbers

## Contents

- [1. What Confused The Review](#1-what-confused-the-review)
- [2. Which Run Folder To Open](#2-which-run-folder-to-open)
- [3. The Increment Is Layers, Not A New Mesh File](#3-the-increment-is-layers-not-a-new-mesh-file)
- [4. Walk The Weeks From Figures First](#4-walk-the-weeks-from-figures-first)
- [5. Run The Contract Validator Yourself](#5-run-the-contract-validator-yourself)
- [6. Open The Scene In Composer Or Isaac Sim](#6-open-the-scene-in-composer-or-isaac-sim)
- [7. Select A Labeled Prim](#7-select-a-labeled-prim)
- [8. Toggle Lighting Live](#8-toggle-lighting-live)
- [9. Toggle The Rebuild Stage Live](#9-toggle-the-rebuild-stage-live)
- [10. What To Look At On The RTX Stream](#10-what-to-look-at-on-the-rtx-stream)
- [11. If Something Does Not Match](#11-if-something-does-not-match)

## 1. What Confused The Review

The NASA file at `/data/shared/raw/jwst_geometry/model_a/nasa-jwst-model-a.usdc` is the source geometry. It is also linked from `/data/shared/assets/nasa-jwst-model-a.usdc`. Opening that file in Isaac Sim shows the delivered export, not the rebuild.

The increment lives in overlay layers that reference that same source and then rename, label, bind, light, and deactivate pieces of it. Loading the source alone cannot show week 2 through week 6, because those weeks did not replace the mesh file.

`runs/` holds every test, retry, and incomplete start. Do not browse that directory as a timeline. Use the certified chain in section 2, then the published release.

## 2. Which Run Folder To Open

The chain ledger is `runs/ledger.csv`. The certified all-green chain is job 3523. Each row names one run directory. Ignore every folder whose name ends in `_test`, ignore `runs/_cache/`, and ignore a `_full` folder that has only `reports/resolved_config.yaml`.

Open these six directories, in order:

- **Week 1:** `runs/20260821T184108Z_week_01_full`
- **Week 2:** `runs/20260821T184743Z_week_02_full`
- **Week 3:** `runs/20260821T185003Z_week_03_full`
- **Week 4:** `runs/20260821T192652Z_week_04_full`
- **Week 5:** `runs/20260821T193657Z_week_05_full`
- **Week 6:** `runs/20260821T202857Z_week_06_full`

Later individual re-runs exist and are also green. Use them only when a figure is missing from the chain folder. The later week 5 folder `runs/20260822T002518Z_week_05_full` is the one to open for the live rebuild-stage variant set, because that is where the eleven-stage `rebuild_stages.usda` was authored and rendered.

Inside any run, start with three files:

- **`reports/acceptance.json`** the week's pass or fail criteria, each with a measured string and an evidence path
- **`reports/run_summary.json`** the compact close-out
- **`figures/`** the pictures the notebook already made, so a first pass does not need Isaac Sim

The published release to open in the viewport is `/data/shared/assets/jwst_inspect_scene_v1.usd`, which composes `/data/shared/assets/jwst_inspect_scene_v1_1/`.

## 3. The Increment Is Layers, Not A New Mesh File

The published root still references the NASA `.usdc` under `/World/Target`. That is intentional. Composition then overlays the rebuild:

- **`layers/primary_mirror_segments.usda`** eighteen named posable prims under `/World/PrimaryMirror/Segment_00` through `Segment_17`
- **`layers/component_subtrees.usda`** the remaining named subtrees
- **`layers/scene_compose_v1.usda`** deactivates the claimed source copies so the viewport shows the rebuilt hierarchy, not a double
- **`layers/semantics_and_zones.usda`** `semantic:class` and `semantic:id` plus the five zones
- **`layers/material_library_model_a.usda`** and the measured material layers
- **`layers/lighting_presets_v1.usda`** the `lighting` variant set on `/World/Environment`
- **`layers/physics_v1.usda`** colliders
- **`layers/topology_repairs.usdc`** the week 5 repair overlay

A Stage panel that still shows only the long Maya paths under `/root/...` means the NASA source was opened, not the published root.

## 4. Walk The Weeks From Figures First

Do this on disk before launching a GPU session. Each step names the figure or report that proves the increment over the previous week.

### 4.1 Week 1 Versus The NASA Export

Week 1 does not yet rebuild the telescope. It writes the contract, converts the maps, and proves the raw import renders at all.

- **`figures/firstlook_pair.png`** the delivered reference above, our conversion below, same twelve cameras. Dark or misoriented views in the bottom row are the finding, not a failed render.
- **`figures/contract_dry_run.png`** and `reports/contract_dry_run.json` the draft contract run against the unrebuilt NASA export. Most checks fail. That failure is the proof the contract discriminates.
- **`figures/converted_map_gallery.png`** the texture conversion that week 2 will bind.

### 4.2 Week 2 Versus Week 1

Week 2 still does not extract segments. It makes the conversion reproducible, binds materials, authors zones, and runs the structural validator.

- **`figures/regeneration_drill.png`** the maps re-convert byte for byte.
- **`figures/material_binding.png`** the authored library against the published maps.
- **`figures/structural_verdict.png`** green pass, amber governed gap, red would be an ungoverned failure. Component and label bars are amber because those prims do not exist yet.
- **`reports/structural_verdict.json`** versus `reports/structural_verdict_broken.json` the two-scene discrimination. Section 5 re-runs this live.
- **`reports/expected_gap_allowlist.json`** each amber field names the week that closes it.

### 4.3 Week 3 Versus Week 2

- **`figures/` segment extraction and `reports/segment_extraction.json`** eighteen posable prims appear. Re-open `reports/contract_v1_verdict.json` and the `component.primary_mirror_segments` field flips from fail to pass. The other component fields stay open.
- **Lighting calibration and the LOD sweep figures** physical sun and a measured noise floor. The scene is now a working compose, not a check overlay.

### 4.4 Week 4 Versus Week 3

- **`reports/contract_v1_1_verdict.json`** `green` is true and `failures` is zero. That is the week the amber gaps close.
- **The twelve-view render montage** color, depth, semantic, and instance together. Labels are now on the composed hierarchy, not only in a draft taxonomy file.

### 4.5 Week 5 Versus Week 4

- **`reports/asset_validator.json`** findings drop because defects were repaired, not excused.
- **`usd/rebuild/rebuild_stages.usda`** the live increment Seema asked to toggle. Eleven named stages on one variant set.
- **`reports/rebuild_stages.json`** mesh counts per stage, so a viewport toggle can be checked against a number.

### 4.6 Week 6 Versus Week 5

- **The published package** under `/data/shared/assets/jwst_inspect_scene_v1_1/`
- **`media/assembly_animation.mp4`** in the week 6 run, plus `docs/assets/assembly_strip.png` if a movie player is not handy
- **`usd/assembly/assembly_stages.usda`** a second live variant set, `assemblyStep`, that adds one named subtree per selection
- **`reports/acceptance_report.json`** the eight-dimension gate on the package, not on a working folder

## 5. Run The Contract Validator Yourself

The structural validator is CPU-only. It does not need Isaac Sim and it does not need a GPU allocation. It opens a USD stage, scores every contract field, prints one line per field, and writes a JSON verdict.

Three states, not two:

- **Pass.** The stage already satisfies the field.
- **Governed gap.** The field fails, and `expected_gap_allowlist.json` names the week that closes it. Week 2 treats that as green for the week, because the missing hierarchy is planned work, not a regression.
- **Ungoverned failure.** The field fails and is not on the allowlist, or a field that already passed is broken. That fails the week.

The two-scene probe in week 2 is how the team proves the third state is reachable. The authored check scene is run against the real contract, then against a copy of that contract with `stage.up_axis` contradicted and `references.max_unresolved` set to an impossible value. The second run must fail more fields than the first, and a strict run (no `--allow-fail`) must exit nonzero.

Activate the shared kernel and run both passes into scratch. Do not write into `runs/`.

```bash
source /data/shared/env/miniforge3/etc/profile.d/conda.sh && conda activate jwst-dt
cd /data/groups/digital_twin
mkdir -p "$HOME/scratch/dt_contract_probe"

PYTHONPATH=src python src/programs/contract_rules.py \
  --stage runs/20260821T184743Z_week_02_full/usd/scene_check_model_a.usda \
  --contract runs/20260821T184743Z_week_02_full/interface/scene_contract_v1_candidate.yaml \
  --out "$HOME/scratch/dt_contract_probe/week02_authored.json" \
  --allow-fail

PYTHONPATH=src python src/programs/contract_rules.py \
  --stage runs/20260821T184743Z_week_02_full/usd/scene_check_model_a.usda \
  --contract runs/20260821T184743Z_week_02_full/reports/contract_broken_probe.yaml \
  --out "$HOME/scratch/dt_contract_probe/week02_broken.json"
```

Read the two JSON files side by side. On the authored pass, `stage.up_axis` passes and the component fields fail. On the broken pass, `stage.up_axis` fails as well, `failures` is larger, and the second command exits nonzero unless `--allow-fail` is added. That is the discrimination. The amber fields on the authored pass are the same names listed in `reports/expected_gap_allowlist.json`.

Then run the frozen contract against a later scene, so the same tool shows the gaps closing:

```bash
PYTHONPATH=src python src/programs/contract_rules.py \
  --stage runs/20260821T185003Z_week_03_full/usd/scene_v1_working.usda \
  --contract interface/scene_contract_v1.yaml \
  --out "$HOME/scratch/dt_contract_probe/week03.json" \
  --allow-fail

PYTHONPATH=src python src/programs/contract_rules.py \
  --stage runs/20260821T192652Z_week_04_full/usd/scene_v1_1_candidate.usda \
  --contract interface/scene_contract_v1.yaml \
  --out "$HOME/scratch/dt_contract_probe/week04.json"

PYTHONPATH=src python src/programs/contract_rules.py \
  --stage /data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda \
  --contract interface/scene_contract_v1.yaml \
  --out "$HOME/scratch/dt_contract_probe/release.json"
```

Watch one field across those files: `component.primary_mirror_segments` is fail in week 2, pass in week 3, and still pass on the release. The remaining component fields stay fail until week 4. If a field that passed in week 4 fails on the release, that is an ungoverned regression, not a governed gap.

`--allow-fail` writes the report and exits zero so a known-open week can be inspected. Omit it when the scene is supposed to be green. A nonzero exit with a JSON that still has `failures` greater than zero is the validator doing its job.

Host-side runs may print `OmniSurface.mdl` or `OmniPBR.mdl` resolve warnings. Those materials resolve inside Kit. They do not change the structural verdict.

## 6. Open The Scene In Composer Or Isaac Sim

Install the Isaac Sim WebRTC Streaming Client once, from `/data/shared/project/assets/tools/` or the NVIDIA download page named in `/data/shared/README.md` section 9.1. Run `jwst-gui doctor` if the session looks wrong.

Start Composer for authoring, or Isaac Sim if the rest of the session is robotics. Both load the same USD.

```bash
JWST_OPEN_STAGE=/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda jwst-gui composer
```

Wait for the READY line. Connect the client to the printed tailnet IP and the printed signal and stream ports, using the IP, not the name `jwst-ws`. If the stage did not auto-open, use File > Open and paste that same path. Do not open `nasa-jwst-model-a.usdc`.

The Stage panel should show `/World`, then `/World/PrimaryMirror`, `/World/Sunshield`, `/World/Bus`, `/World/Environment`, and `/World/Target`. `/World/Target` is the NASA reference. Active rebuilt meshes live under the named component prims, not under the long Maya paths.

Switch the viewport from RTX Real-Time to RTX Path Tracing when judging gold or sunshield glare. Real-Time is for navigation. Path Tracing is what the release renders used.

## 7. Select A Labeled Prim

In the Stage panel expand `/World/PrimaryMirror` and click `Segment_00`.

The Property panel should show, on that prim or on its `Geom` child:

- **`semantic:class`** `primary_mirror_segment`
- **`semantic:id`** the stable integer from `semantic_labels_v1.json`
- **`semantics:labels:class`** the same class as a token array, which is what the renderer reads

Repeat on `/World/Sunshield/Layer_00` for `sunshield_membrane`, and on a bus mesh for `spacecraft_bus`. If those attributes are missing, the NASA source is open, or a rebuild-stage variant that predates semantics is selected.

The authored class list is `/data/shared/assets/jwst_inspect_scene_v1_1/layers/semantics_and_zones.usda`. The consumer table is `interface/semantic_labels_v1.json` in the week 4 or week 6 package.

## 8. Toggle Lighting Live

Select `/World/Environment`. In the Property panel find the variant set named `lighting`.

The three selections are:

- **`mirror_specular`** sun high on the optics side, the glare regime
- **`sunshield_backlit`** sun behind the shield, optics in shadow against the star dome
- **`grazing_relief`** low angle across the primary, segment gaps and layer edges in relief

Each variant carries its own `DistantLight` `Sun`, `DomeLight` `StarDome`, and the `dt:exposure:*` attributes the release was calibrated at. After a switch, wait for path tracing to accumulate. The sun direction and exposure time should change in the Property panel as well as in the viewport.

The same three names are the columns of the week 5 lighting grid in `docs/assets/lighting_presets_grid.png`.

## 9. Toggle The Rebuild Stage Live

The published release is the final compose. It does not carry the `rebuildStage` variant set. Open the week 5 ladder instead:

```bash
JWST_OPEN_STAGE=/data/groups/digital_twin/runs/20260822T002518Z_week_05_full/usd/rebuild/rebuild_stages.usda jwst-gui composer
```

Select `/World`. The variant set is `rebuildStage`. Walk it in this order, which is the increment:

- **`source_reference`** the delivered NASA `.usdc` under the calibrated sun. This is the file that was opened by mistake. Mesh count is in `reports/rebuild_stages.json`.
- **`raw_import`** the GLB conversion before axis and scale correction.
- **`normalized`** same geometry, contract up-axis and envelope.
- **`segments_extracted`** only the eighteen primary segments. The rest of the observatory disappears. That is the week 3 increment, visible in one click.
- **`hierarchy_rebuilt`** named subtrees, source copies deactivated, still unshaded.
- **`topology_repaired`** week 5 repair overlay.
- **`materials_bound`**, **`textures_bound`**, **`semantics_bound`**, **`physics_bound`** appearance, labels, then colliders.
- **`final`** the release candidate.

If a selection does not change the mesh count, the variant did not apply. Re-select `/World` and set `rebuildStage` again. The host already proved each selection changes the active mesh count; the report field is `variant_checks` in `reports/rebuild_stages.json`.

Week 6 authors a second variant layer at `runs/20260821T202857Z_week_06_full/usd/assembly/assembly_stages.usda`. The set is `assemblyStep`. Use that when the question is "add one named subtree at a time" rather than "which rebuild layer is composed."

## 10. What To Look At On The RTX Stream

The stream is a live Kit viewport, not a notebook. After Connect, the useful checks are short.

- **Hierarchy.** Named component prims under `/World`, not only `/root/James_Webb_Space_Telescope_...`.
- **One label.** `Segment_00` carries `semantic:class`.
- **One light switch.** `/World/Environment` `lighting` from `mirror_specular` to `grazing_relief`. The gold should lose the hard glare and the segment gaps should read.
- **One rebuild switch.** On `rebuild_stages.usda`, `segments_extracted` versus `final`. Eighteen plates versus the full observatory.
- **Renderer.** Path Tracing for the gold. The HUD sample count should rise. If the stream freezes on first load, wait for shader compile; the launch terminal keeps logging.

Do not spend the session hunting for week folders inside the viewport. The increment is the variant set and the named prims, not a different `.usdc` on disk.

## 11. If Something Does Not Match

- **The viewport looks like an unlabeled CAD export.** The NASA source is open. Close it and open the published `.usda` or the rebuild-stage layer.
- **Labels are missing on `final` but present on the published release.** Confirm the opened file is `jwst_inspect_scene_v1_1.usda` or the `semantics_bound` / `final` rebuild variant, not `source_reference`.
- **The contract command fails to import `pxr`.** The `jwst-dt` conda env was not activated.
- **Week 2 authored and broken JSON have the same `failures` count.** The broken probe did not load. Check that the second `--contract` path is `contract_broken_probe.yaml`.
- **A brand-new `_full` folder from today is nearly empty.** It is an incomplete start. Stay on the job 3523 chain.

The findings document is the narrative. This walkthrough is the hands-on path through the same artifacts.
