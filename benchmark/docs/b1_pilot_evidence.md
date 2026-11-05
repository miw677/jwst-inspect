# B1 / G2-02 — Two independent 1,000-frame pilots: repeatability evidence

Chloe Seo · 2026-09-24 · CPA **B1** (owner Arturo M. Gamboa, reviewer Crystal Huang) · alignment **G2-02** · status: **complete; awaiting review**

Two independent 1,000-frame full-output runs of the canonical generator, from one pinned
source snapshot and one config, in separate output roots. This document records what was
launched, what completed, what validated, and — artifact by artifact — what regenerated
byte-identically. It does **not** declare B1 passed: the inherited exact-byte gate is unmet
for rendered RGB, and that verdict is retained rather than replaced by a tolerance
(alignment §4.2; `a3b_provisional_handoff.md` §B1 item 5).

## What was run

| | Pilot 1 | Pilot 2 |
|---|---|---|
| sealed records | `/data/groups/benchmark/records/b1_pilots/pilot_1/` | `/data/groups/benchmark/records/b1_pilots/pilot_2/` |
| run id | `run_20260924T042017Z_f3b49a` | `run_20260924T062221Z_1ee744` |
| experiment id | `b1_pilot_1_ec1932a21ba1` | `b1_pilot_2_fb3a5273f5f4` |
| launched by job | 6646 (2 slices) | 6653 (2 slices) |
| resumed by job | 6695 (4 slices) | 6696 (4 slices) |

Each sealed directory holds the complete run directory (`run/`), the launch bundle's config,
contracts and `source_hashes.json` (`bundle/`), the Slurm logs of every attempt (`slurm/`) and a
`manifest.json` with sha256 and byte count for every file; the tree is read-only and readable by
every `jwst-benchmark` member.

Common to both: source pinned at main **`1afadb1`** (each bundle's `source_hashes.json`
hashes every executed file); container `/data/shared/containers/isaac-sim-6.0.1.sqsh`;
config `b1_pilot.yaml` (600 lines; the two copies differ only in `experiment_name` and the
bundle's own root path, so the resolved config hashes in `run_manifest.json` differ while every
setting is identical); scene `group1_camera.usda` (sha256 `8d078b24…0bc18`); seed 50 with `frame_indexed_reseed`; renderer `counterfactual` (every
frame rendered RT and PT; PT at 128 spp, denoiser off, 4 bounces); 1920×1080;
`semantic_labels_v1` and `material_library_v1` pinned by hash in `dataset_contract`;
ingestion gate on. The two bundles differ only in their own path.

## Scientific payload versus run-log boundary

Declared before the comparison was run (session notes, 2026-09-24 morning; not previously
committed — recorded here so the method is reviewable):

| class | artifacts | expected under the exact-byte gate |
|---|---|---|
| payload — scene state | `semantic_segmentation_*.png`, `segmentation_classes_*.json`, `depth_*.npy`, `depth_statistics_*.json`, `bbox_*.json` | identical |
| payload — rendered pixels | `rgb_rt_*.png`, `rgb_pt_*.png` | identical, **required by the gate**; known not to reproduce (Phase 5 determinism diagnostic, PR #48) |
| provenance / run log | `frame_*.json` fields `experiment.experiment_id`, `experiment.run_id`, `dataset_contract.semantic_contract`, `dataset_contract.material_library` (bundle paths); `counterfactual_pair_*.json` fields `realtime.rgb`, `pathtraced.rgb` (output paths); `checkpoint_*.json`; `run_manifest.json`; Slurm logs | may differ |

Every other field of `frame_*.json` and `counterfactual_pair_*.json` is payload
(randomization record, camera pose and intrinsics, material draws, renderer settings).

## Completion and the descriptor wedge

Neither pilot completed in one process. The renderer exhausts RTX resource descriptors
(`[Fatal] [omni.rtx] Out of resource descriptors!`) after a few hundred frames and stops
producing output while the Slurm job stays `RUNNING`. Fourteen fresh-start attempts over
the night wedged at 89–918 frames (median ≈340); none reached 1,000. This is the
capture-lifecycle leak documented in `GPU_parallelism` §11 (job 3985 failed the same way at
4 % VRAM), not a memory-capacity failure; moving to 4 slices did not change the frame rate
(below).

What completed the runs was the repository resume path, not more GPU: `FACTORY_RESUME_RUN_ID`
pins the run directory, `FACTORY_RESUME_SKIP_EXISTING=1` skips frames whose
`checkpoint_NNNN.json` verifies every artifact hash, and the renderer refuses to skip unless
`frame_indexed_reseed` is set. Each pilot was resumed once into its original run directory:

| | process 1 (job, slices) | frames | process 2 (job, slices) | frames |
|---|---|---|---|---|
| Pilot 1 | 6646, 2 | 0–917, wedged | 6695, 4 | 918–999 |
| Pilot 2 | 6653, 2 | 0–553, wedged | 6696, 4 | 554–999 |

Each run directory therefore holds 1,000 uniquely-owned frames, every one with a verified
checkpoint. The wedge left one `*_LdrColor.png` temporary in Pilot 1 and two in Pilot 2;
they were moved to `_stray_wedge_artifacts/` beside the dataset (the nominal validator
correctly flags them as stray). The Slurm logs of the earlier wedged attempts that were not
resumed are sealed under each pilot's `slurm/` folder; their partial run directories were not
sealed.

## Validation

Pilot 1 (job 6695; validators re-run after moving the stray temporary):

- **schema v2: pass** — 1,000 frames, 0 failures (`pilot1_schema_validation.json`).
- **nominal: fail** on three frames — **0186, 0309, 0936**: RT RGB below the inherited 0.5 %
  content floor (`pilot1_nominal_validation.json`). These are near-black real-time renders
  under the pinned `source_lighting` scenario, the same failure class as the 10/1000 frames
  in `pilot1_quality.json`. The scene state for those frames is identical in Pilot 2 (below),
  so the failure is a property of the scenario, not of the run. Reported, not corrected.

Pilot 2 (job 6696; validators re-run after moving the stray temporaries):

- **schema v2: pass** — 1,000 frames, 0 failures (`pilot2_schema_validation.json`).
- **nominal: fail** on the **same three frames, 0186, 0309, 0936**, for the same reason
  (`pilot2_nominal_validation.json`). The failure reproduces exactly across runs.

## Cross-run comparison

Method: sha256 of every required artifact on every frame both runs had completed
(`b1_compare.py`, output `compare_raw.json`); then a JSON pass that drops only the declared
provenance fields (`compare_normalized.json`); then a bbox pass that maps Replicator
semantic ids to class labels before comparing rows (`compare_bbox_labels.json`). Frames
compared: all 1,000.

| artifact | raw bytes identical | payload-normalized identical | note |
|---|---|---|---|
| `semantic_segmentation_*.png` | 1000 / 1000 | — | |
| `segmentation_classes_*.json` | 1000 / 1000 | — | |
| `depth_*.npy` | 1000 / 1000 | — | |
| `depth_statistics_*.json` | 1000 / 1000 | — | |
| `frame_*.json` | 0 / 1000 | **1000 / 1000** | differ only in the 4 declared provenance paths |
| `counterfactual_pair_*.json` | 0 / 1000 | **1000 / 1000** | differ only in the 2 declared output paths |
| `bbox_*.json` | 108 / 1000 | **1000 / 1000** (rows, ids → labels) | see below |
| `refined_bbox_*.json` | — | **1000 / 1000** (excluding source paths) | derived from segmentation; not in the required list |
| `rgb_rt_*.png` | 0 / 1000 | n/a | rendered pixels; gate unmet |
| `rgb_pt_*.png` | 0 / 1000 | n/a | rendered pixels; gate unmet |

**Scene state reproduces exactly.** Segmentation, depth and the full randomization record
are byte-identical on every compared frame, including across Pilot 2's resume boundary
(frame 554), where the second process had skipped 554 frames without rendering them. That is
the property `frame_indexed_reseed` exists to provide, and it held.

**`bbox_*.json` differs in Replicator bookkeeping, not geometry.** The box rows (`data`:
semantic id, x/y min/max, occlusion) are byte-identical on all 554 frames where both pilots
were in their first process. After Pilot 2's resume the id column changes because
`info.idToLabels` assigns semantic ids in prim-registration order, which differs between a
fresh and a resumed process; mapping ids to labels gives identical rows on **1000/1000**
frames. Separately, `info.bboxIds` / `info.primPaths` — Replicator's list of which sunshield
layer prims it credits to each box — differ on 892/1000 frames including 446 of the 554
fresh-vs-fresh frames, with the rows themselves unchanged, so whole-file bytes match on only
108/1000. Neither field is consumed downstream (refined boxes are recomputed from the
segmentation mask and match 1000/1000), but `bbox_*.json` was declared payload and its raw
bytes do **not** reproduce; that is recorded as unmet alongside RGB rather than reclassified.
The fix is cheap — write the class label into each row and drop or sort the prim tables —
and is the second generator follow-up.

**Rendered RGB does not reproduce.** 0/845 frames identical for either renderer, consistent
with the Phase 5 finding (RT and PT both non-deterministic at the pixel level on this
stack). The inherited exact-byte gate is therefore **unmet for RGB**. No tolerance is
proposed here; the formal bar decision belongs to the Program Director (alignment §4.2),
and the per-pixel variation measured in PR #48 is the evidence that decision needs.

## Throughput and output cost

From `checkpoint_*.json` mtimes (median wall clock between consecutive verified frames; each
frame is an RT+PT pair; previews on; recomputed by the evidence notebook, section 5). Pilot 2's
second process paused twice for 15 minutes while running, so it is listed in three stretches;
the two pilots' second processes overlapped in time in part.

| segment | slices | frames | s / frame (median) |
|---|---|---|---|
| Pilot 1, process 1 | 2 | 0–917 | 11.9 |
| Pilot 1, process 2 | 4 | 918–999 | 12.2 |
| Pilot 2, process 1 | 2 | 0–553 | 11.2 |
| Pilot 2, process 2 | 4 | 554–662 | 11.6 |
| Pilot 2, process 2 | 4 | 663–870 | 8.0 |
| Pilot 2, process 2 | 4 | 871–999 | 8.0 |

Doubling slices did not change the frame rate: one 1920×1080 renderer saturates the card
(`render_performance_experiments.md` §8). The faster final stretches of Pilot 2 are the only
segments rendered after Pilot 1's first process had wedged and its second had finished. A resume costs Isaac Sim start-up plus hashing
every completed frame's artifacts (~10 MB each) — about 2 minutes at 918 frames.

Output: **9.73 GB per 1,000 frames** on disk (14 files per frame including previews,
refined boxes and checkpoints); the 9-file required payload is **9.29 GB** (9.3 MB/frame,
identical to within 0.002 % between pilots).

## What this establishes, and what it does not

Establishes: the pinned generator regenerates scene state, labels and depth byte-identically
across independent runs and across a process restart; resume into a run directory is sound
under frame-indexed reseeding; the descriptor wedge is survivable but present; 1,000 frames
cost ≈3 to 3.5 GPU-hours and ≈9.7 GB.

Does not establish: pixel-exact RGB regeneration (gate unmet; decision pending); byte-exact
`bbox_*.json` (rows reproduce, Replicator's id and prim tables do not); acceptable RT
exposure on every frame (3/1000 below floor, reproducibly); that more slices or more workers
are faster for this renderer (they are not). The three content-floor frames and the bbox
table instability are the two concrete generator follow-ups.

## Evidence files

`benchmark/docs/evidence/b1/`: `pilot1_launch_result.json`, `pilot1_nominal_validation.json`,
`pilot1_schema_validation.json`, `pilot1_run_manifest.json`, the same four `pilot2_*` files,
`compare_raw.json`, `compare_normalized.json`, `compare_bbox_labels.json` (all 1,000 frames),
`b1_pilot.yaml`. Raw runs are sealed under `/data/groups/benchmark/records/b1_pilots/` as described above.

## Executed evidence notebook

Every table in this document is recomputed live from the sealed records by
`benchmark/notebooks/b1_pilot_evidence.py` (built with `jwst-nb build`, executed in a one-slice
batch allocation through `benchmark/sbatch/b1_pilot_evidence_notebook.sbatch`). The executed
notebook, its HTML and PDF exports and their manifest are the proof set
`benchmark/docs/notebooks/b1_pilot_evidence_full_c47e4a/` (job 6898). The notebook additionally verifies every
sealed file against its manifest, checks each frame checkpoint's recorded digests against the
bytes on disk, and measures the RGB pixel difference on a fixed frame sample on the GPU.
