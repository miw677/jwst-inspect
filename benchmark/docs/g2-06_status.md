# G2-06 Perception Baseline — Status and Findings

Chloe Seo · Group 2 (Benchmark)

Perception baselines: G2-06 and G2-09 (lead), G2-11S (lead, stretch), G2-10 and G2-12 (support).
Updated 2026-08-20.

## Where things stand

Workstation access is fully set up and the whole Know Before You Read checklist passes — GPU jobs
through Slurm, MLflow, GitLab, the Isaac Sim streaming client. Step 1 of the perception work is
implemented and pushed. The team is not blocked on me; I am partly blocked on rendering.

## The segmentation label flaw (main discussion item)

Every object class in our masks was silently resolving to **background**. `color_map()` did an
exact dict lookup with a `NAME2ID.get(cls, 0)` fallback, and three things break that lookup at once:

- Replicator writes multi-label semantics comma-joined — `"jwst,sunshield_layer"` is not a key.
- Our three generators use three different vocabularies (`optical_telescope` / `jwst,<contract name>`
  / `telescope`), none matching `semantic_labels_v0.json`.
- The two generators render **different scenes**, so the vocabulary difference is an asset-selection
  difference, not a taxonomy gap (see the correction below).

This is worse than missing data — it's **wrong supervision**. The model was being taught that the
primary mirror, radiators, booms and antenna *are* empty space, which is the exact discrimination an
inspection benchmark exists to make. And it failed invisibly: no exception, no warning, just a
clean-looking mIoU that would have had to be retracted.

Measured on the 20-frame factory run: **38.1% of labelled spacecraft pixels collapse to background**,
including `optical_telescope` at **32.69% of object pixels** — the largest single casualty. Only three
object classes survive, one of which (`solar_array`, 0.24%) is IoU noise.

**Counter-intuitive bit worth saying out loud:** `evaluate()` averages IoU only over classes present,
so the 14-class contract isn't mechanically capped — it would actually give a *flattering* number
(three classes, one at 57% dominance). Going native is the harder, more honest number, not the
convenient one.

**The generalisable lesson:** two lookups here fail *open* — resolve to a default rather than raise.
That's how one mismatch survived three generators and a schema review. Proposing a Group 2 convention:
**interface lookups fail loud.** The bbox and anomaly sidecars need the same treatment.

### Asks

| Ask | Owner |
|---|---|
| **Point the factory at `jwst_inspect_scene_v1.usd`** instead of the raw NASA model — makes the emitted vocabulary contract-conformant and retires the alias map | Arturo |
| **Fix the black render** — it is now the critical path, not a side issue | Crystal + Chi Chun |
| Drop the `satellite` whole-vehicle semantic — it overlaps every component | Arturo |
| Fix the malformed `solar_array,satellite` label | Arturo |
| Ratify the core class set for the mIoU ≥ 0.60 bar — 14 classes is unreachable on this data | Yaimara + me |
| Widen viewpoint coverage — sunshield is 57% of object pixels, mirror barely framed | Arturo |

### Correction (2026-08-20, after checking the scene directly)

I first wrote that the contract asks for granularity the asset doesn't have. **That was wrong.**
Group 1's `jwst_inspect_scene_v1.usd` has **13 of the 14 contract classes authored** —
`primary_mirror_segment` (41 prims), `sunshield_layer` (11), `secondary_support_strut` (4),
`instrument_housing` (4), `solar_array` (3), `star_tracker` (3), plus `secondary_mirror`,
`aft_optics`, `backplane`, `spacecraft_bus`, `high_gain_antenna`, `truss`, and the zone prims.
Only `inspector` is missing. The optical assembly is already split five ways.

My claim was true only of the **raw NASA model** (`nasa-jwst-model-a.usdc`) that Arturo's factory
renders, whose CAD group names are `optical_telescope`, `radiators`, `mid_booms`, `core_covers`.
Two scenes, two vocabularies — and I generalised from the wrong one.

**So the real problem is not the taxonomy. It's that we have the right labels with no pixels, and
the right pixels with the wrong labels:**

| | Arturo's factory | Group 1's scene (via Crystal) |
|---|---|---|
| Asset | raw NASA model | `jwst_inspect_scene_v1.usd` |
| Taxonomy | 12 coarse CAD names | **13/14 contract classes** |
| RGB | **valid 1024² colour** | all-zero |
| Classes reaching pixels | 10-12 | **2** (`sunshield_layer` in 60/60 frames, `primary_mirror_segment` in 3) |

Note the last row: even on Group 1's scene, only two classes land in pixels — not because the
taxonomy is thin but because the camera campaign only ever frames the sunshield. **Viewpoint
coverage is the binding constraint on both datasets.**

This makes the black-render bug the highest-value fix in the group: it unlocks contract-conformant
labels and trainable pixels in one move.

## Dataset state

The valid imagery and the working data contract are in different places:

- **Arturo's factory run** (20 frames, in git via LFS) — valid 1024² colour renders, 10 classes with
  real coverage, and `rgb_rt`/`rgb_pt` counterfactual pairs. But flat layout, no episodes.
- **Crystal's 20-episode run** — conforms to the indexer (60 items, 45/9/6 splits), masks fine, but
  **RGB channels are all zero**; only alpha carries structure. Geometry rendered, lighting didn't.
  Nine debug runs (`rgb-debug2`…`rgb-debug10`) have not isolated it yet. The useful lead:
  **Chi Chun's `test_run` is the only run on the box with valid RGB**, so the diff between those
  two configs is where I'd look next.
- Chi Chun's depth RMSE (17.85 m vs 6.0 m threshold) blocks a published v0.1 but **not** my
  RGB→segmentation baseline. Please don't serialise me behind it.

I earlier concluded all RGB was black. That was wrong — I generalised from the runs I could read and
treated permission-denied copies as equivalent. Pulling the LFS bytes showed proper renders.

## Decisions

| | Decision | Why |
|---|---|---|
| D1 | Native taxonomy for Tier 1, not contract-14 | The only taxonomy the *trainable* data carries. **Revised rationale:** not that the contract is unachievable — Group 1 authored 13/14 classes — but that the scene carrying it renders black, and even when it renders, the current camera campaign exposes only 2 of its classes. Both are generation-side. Revisit the moment the render is fixed. |
| D2 | Train on one renderer, hold the other for R2P | `rgb_pt`/`rgb_rt` share geometry and camera — using both is leakage |
| D3 | Alias map is PROVISIONAL, not an interface release | Superseded by `semantic_labels_v1` |
| D4 | Don't touch `semantic_labels_v0.json` / `NAME2ID` | `digital_twin/` is Group 1's tree; fix belongs consumer-side |
| D5 | `decisions.md` entry waits for Step 2 | That log is for experiments with a hypothesis and run id |

Accepted cost of D1: Tier 1 numbers aren't directly comparable to the published contract until the
render bug is fixed. This is expected to be temporary, not a permanent divergence.

## Core class set — needs Yaimara's sign-off

**Proposal: report the G2-06 bar over four object classes** — `sunshield`, `optical_telescope`,
`spacecraft_bus`, `radiators` — with `background` excluded from the headline and reported
separately, and the tail reported per-class but outside the mean.

This isn't a preference, it's what the measurements support. On frozen splits, 3 seeds:

| class | mean IoU | sd | in core? |
|---|---|---|---|
| background | 0.9949 | 0.0007 | no — reported separately |
| optical_telescope | 0.9245 | 0.0097 | **yes** |
| sunshield | 0.9214 | 0.0060 | **yes** |
| spacecraft_bus | 0.8058 | 0.0132 | **yes** |
| radiators | 0.6191 | 0.0118 | **yes** |
| mid_booms | 0.0863 | 0.1088 | no — unstable |
| communications, solar_array, guidance_sensors, propulsion, deployment_structure, satellite_unspecified | 0.0000 | 0.0000 | no — no test support |
| core_covers, cryogenic_system | — | — | no — **zero test pixels, unscorable** |

**mIoU_core = 0.8177 ± 0.0037** (above the 0.60 bar) versus **mIoU_all = 0.3052 ± 0.0089**.
The gap is the whole point: the all-class mean measures class imbalance, not model quality.
Six classes score exactly 0.000 and two cannot be scored at all on a 2-frame test split.

`background` is excluded because it is ~85% of pixels and scores 0.995 — including it reports
the trivial case.

Two things to agree with Yaimara: whether these four are the right set, and whether the tail is
revisited at ~200 frames (I expect `mid_booms` and `communications` to become scorable). The set
is recorded in `benchmark/interface/class_alias_map.json` as PROVISIONAL with the measurements
behind it.

## Steps 1–3 — done

Branch `cseo/perception-multilabel-classes`, MR pending Arturo's review.

**Step 1 — label resolution.** `resolve_class()` splits comma-joined labels, applies an alias map,
warns once per unresolved or ambiguous label. `index_factory()` reads the flat factory layout;
`RENDERER=rt|pt` picks one side of the counterfactual pair. `class_alias_map.json` covers all three
vocabularies. **13 object classes now resolve, up from 0.**

**Step 2 — first baseline on GPU.** MLflow tracking added (there was none, though G2-06 requires it),
plus a label audit that resolves every sidecar once in the parent process. Slurm sized from
measurement: **`--gres=shard:1`** (2.8 GB budget, measured peak 0.78 GB), cores cut from 16 to 6 and
memory from 64 GB to 12 GB.

Two bugs found and fixed along the way:
- **`SEED` also reseeded the splits.** Each seed got different train/val/test (15/3/2, 13/4/3,
  12/5/3), so dispersion measured split variance, and G2-09's "same splits" bar was unevaluable in
  principle. Splits now key on `DATASET_SEED` (the value already frozen in the data card).
  Dispersion fell **3.2x**.
- **`sbatch` couldn't find the source tree.** Slurm copies the script to `/var/spool`, so the
  template's `dirname "$0"` failed instantly. `generate_dataset.sbatch` has the identical bug —
  flagged to Arturo, since his batch generation will fail the same way the first time it goes
  through `sbatch` rather than being run by hand.

**Step 3 — shared metrics module.** `benchmark/src/metrics.py`, imported by Tier 1 and reserved for
Tier 2, G2-10 and the R2P harness. Everything derives from one confusion matrix so IoU, precision,
recall, F1 and pixel accuracy can't disagree. Reports `mIoU_core`, `mIoU_all`, `background_IoU` and
`classes_scored` separately, names any core class missing from a split, and carries a **split
fingerprint** with a `compare_guard()` that refuses to compare runs on different frames — "same
splits" is now checkable rather than assumed. All three seeds share fingerprint `b213686ee02d4c87`.

Bootstrap CIs are implemented but self-flag as unreliable below 10 test frames; at n=2 they're
decoration, and the report says so.

**Tests:** 15/15 label tests, 13/13 metrics tests — the latter verified against hand-computed IoU,
precision and F1 rather than against the module.

## Error analysis — three failure modes (`benchmark/docs/error_analysis.md`)

Measured on a **rotation sweep**: four `DATASET_SEED` values, each training on 14-15 frames,
together holding out all 20 frames — 23 out-of-sample evaluations instead of 2. Diagnostic only;
the reported bar stays on the frozen split and `compare_guard()` blocks cross-comparison.

**1. Class size sets performance, and it's a cliff.** ≥3,900 px/frame → IoU 0.90-0.92;
390-523 px → 0.46-0.47; ≤142 px → **0.0000 for nine classes**. Never detected, not poorly
detected. This is why mIoU_all (0.31) and mIoU_core (0.82) diverge so far.

**2. Missed classes are absorbed by their neighbour, not lost to background.**
`mid_booms → sunshield 70%`, `propulsion → spacecraft_bus 85%`, `core_covers →
optical_telescope 64%`. Consequence worth stating in the paper: **a false negative on a small
component reads as healthy structure**, which is the more dangerous error direction for
inspection. Argues for reporting per-class recall beside mIoU.

**3. A third of the problem was our own preprocessing.** Renders are 1024², training was at 256
— a 16× area reduction. At native resolution **mIoU_core 0.8179 → 0.8705**, `radiators`
0.619 → 0.753, `solar_array` recovers from 0.000 to 0.276. Peak VRAM 2.91 GB, so 2 shards; no
capacity argument against it. Six classes stay at 0.000 even at native — those are genuinely too
rare and need more frames.

Caveat: the resolution sweep is one seed on 2 test frames, and `mid_booms` is non-monotonic
across it (0.459 at 512, 0.249 at 1024). Re-run at 3 seeds before quoting 0.8705.

## To-do

**Mine**
- [ ] **Re-run the resolution sweep at 3 seeds** before quoting mIoU_core 0.8705.
- [ ] **Adopt `IMG_SIZE=1024`** for Tier 1 and Tier 2 — must be a shared preprocessing decision,
      like the splits, settled before Tier 2 exists.
- [ ] **Revisit the rotation sweep at ~200 frames and retire it.** It exists only because a
      2-frame test split can't support a diagnosis; once one held-out split is big enough,
      diagnose on it directly and drop the four-seed workaround.
- [ ] Report per-class recall alongside mIoU (failure mode 2).
- [ ] Detection metrics — G2-06 requires them and there's no coverage yet. Use
      `refined_bbox_*.json` (23 clean boxes); the raw `bbox_*.json` is 31% degenerate. Note in
      the data card that refined boxes are derived *from* the masks, so this is a second view on
      segmentation, not an independent measurement.
- [ ] R2P peek on the held-out `pt` frames — deferred until frame count supports it.

**Asks of others**
- [ ] **Arturo — MR review** on `cseo/perception-multilabel-classes`.
- [ ] **Arturo — `generate_dataset.sbatch` has the same `$0` bug** that broke my runs; his batch
      generation will fail the same way the first time it goes through `sbatch`.
- [ ] **Arturo — viewpoint coverage.** `sunshield` is 57% of object pixels and the mirror is
      clipped in most frames; the randomization ranges are concentrated in one camera regime.
- [ ] **Arturo — ~200 frames.** Six classes are unscorable even at native resolution.
- [ ] **Yaimara — core-4 sign-off** (section above).
- [ ] **Arturo — point the factory at `jwst_inspect_scene_v1.usd`.** Group 1 already authored
      13/14 contract classes; the factory is rendering the raw NASA model instead, which is the
      only reason our vocabulary diverges from the contract.
- [ ] **Chenchen — confirm** `jwst_inspect_scene_v1.usd` is the intended generation source, and
      whether `inspector` (the only unauthored class) is coming.
- [ ] **Group 1 — materials.** `radiators` ↔ `optical_telescope` confusion is specular
      appearance, not size: 13,486 px/frame at native and still only 0.75.

## Environment notes worth keeping

- Tailscale on the Mac drops periodically → `Could not resolve hostname jwst-ws`. Fix:
  `tailscale up --timeout=30s --accept-routes`.
- **MLflow has its own user store** (`--app-name basic-auth`), not PAM. Running `passwd` changes
  Linux/JupyterHub/xrdp but *not* MLflow — they diverge silently and every call 401s. `/health` is
  unauthenticated, so it proves nothing about credentials.
- Streaming client: connect to the **IP** `100.99.81.84`, never `jwst-ws` — the client's own resolver
  can't see Tailscale names. `File > Exit` frees the GPU.
- GPU work outside Slurm is blocked outright, and the shared card is cut into **32 slices of
  ~2.8 GB**. A plain `--gres=gpu:1` is converted to **2 slices** (5.7 GB); 4 are guaranteed, up to
  16 burst when the card is quiet. Ask with `--gres=shard:N` or `jwst-submit --vram 8G`. The
  kickoff plan's throughput baselines were measured on a *whole* card, so don't reuse them for
  sweep sizing without re-measuring. Full rules: `/data/shared/project/slurm_policy.md`.
- `jwst-base` caps torch to your slice budget automatically, so an over-budget job gets its own
  OOM rather than starving a teammate. Our runs peak at 0.78 GB (256px) and 2.91 GB (1024px).

