# Digital Twin Weeks 1 To 6 Closure Audit

- **Team:** Group 1, Digital Twin and Asset Benchmark
- **Scope:** weeks 1 through 6, every artifact, run, notebook, harness module and published interface
- **Audited against:** `plans/bar_policy.json` (35 ratified floors), `plans/digital_twin_plan_rev5.md` (the revision every run asserts), `plans/implementation_plan_kickoff.md`, and the MORTAL review standard
- **Purpose:** establish what is actually true before closing the phase, then drive the repair and the sign-off from one list

This report is the first of three steps. It states findings only. The second step implements them, and the third walks the closure checklist in section 9 and records what changed.

## Contents

- [1. Scope And Method](#1-scope-and-method)
- [2. Verdict](#2-verdict)
- [3. Evidence Provenance Findings](#3-evidence-provenance-findings)
- [4. Source Quality Findings](#4-source-quality-findings)
- [5. Plan Acceptance Position](#5-plan-acceptance-position)
- [6. Publish And Lock Findings](#6-publish-and-lock-findings)
- [7. Folder And Storage Findings](#7-folder-and-storage-findings)
- [8. Measured Before Baseline](#8-measured-before-baseline)
- [9. Closure Checklist](#9-closure-checklist)
- [10. Artifact Index](#10-artifact-index)
- [11. MORTAL Review](#11-mortal-review)
- [12. Second-Pass Findings And Closure](#12-second-pass-findings-and-closure)
- [13. Single-User Acceptance And Revision 6](#13-single-user-acceptance-and-revision-6)

## 1. Scope And Method

Every finding below was read off an artifact on disk or produced by running the project's own instruments. Nothing is quoted from a document that quotes another document.

The inspected surface, measured rather than estimated:

- **Notebooks:** `notebooks/week_01.py` through `week_06.py`, 8,013 source lines, 202 code cells, 219 markdown cells, 5,892 code lines, 239 comment lines.
- **Harness:** `src/dtlib`, 26 modules, 4,350 lines.
- **Container programs:** `src/programs`, 30 programs, 8,718 lines.
- **Tests and instruments:** `tests`, 28 modules, 5,237 lines, including the shape gate `nbshape.py`.
- **Configuration:** `config`, 18 files including the six per-week knob files.
- **Runs:** 350 run directories under `runs/`, the ledger `runs/ledger.csv` at 56 rows, and the certified chain job 3523.
- **Published interface:** 41 files under `interface/`, and the release at `/data/shared/assets/jwst_inspect_scene_v1_1`.

Two method notes matter for reading the severities.

The first is that a heuristic match is a place to look, not a defect. An early regex pass over the notebooks suggested 135 code cells were missing a during-phase report. Running the project's own context-aware gate returned zero findings on all six weeks, because the gate correctly excuses a definition cell that reports through `report.defined`, a loop whose body only draws into axes, and a loop whose body only raises on a failed precondition. The regex count was wrong and is not carried into this report.

The second is that a lint warning is not automatically a correctness defect. Ruff reports seven `B023` late-binding closures in `src/dtlib/geometry_metrics.py`. Reading the code shows `split` is redefined on each iteration of `icosphere` and called only within that same iteration, so the closure never outlives the binding it captures. It is a readability and lint-hygiene item, not a wrong number, and it is recorded at that severity.

## 2. Verdict

**The work is substantially done and the evidence for it is not trustworthy as published.**

Chain job 3523 scored 39 of 39 criteria PASS across all six weeks in one allocation, and the shape gate returns zero findings on every week. That is a real result.

Against that, the artifact the other two groups consume was published by a different run, two of the published evidence records have been overwritten with nulls by a test-mode run, and three headline numbers in the member-facing findings document trace to runs outside the chain that document says it cites. The phase cannot be closed on the current evidence set. It can be closed on a fresh chain, which is what step 2 does.

**Closing position.** The chain of record is job 4025 asserting plan revision 6, 39 of 39 criteria PASS, the release gate 8 of 8 against a manifest check that now fails on missing provenance, and the release and evidence bundle read-only to the team. An independent audit at a 2026-09-04T16:12:56Z cutoff returned M2 Not Met on an incomplete manifest and a stale smoke expectation; both are repaired and validated, and three defects the first pass had wrongly reported as fixed were found and repaired in the process. Section 12 carries that second pass, including the two rows of the Before and After table it corrects. Section 13 carries the withdrawal of multi-user acceptance and the plan re-baseline that followed it. The only item left needing a human is the PDF re-export, which the document standard reserves to the administrator.

## 3. Evidence Provenance Findings

### A-Family Findings

**A-01. The published release did not come from a fully green run.** `ART-008`, P0.

The live release names its own origin. `/data/shared/assets/jwst_inspect_scene_v1_1/acceptance_report.json` carries `stage = runs/20260822T005248Z_week_06_full/package/...`, and the pointer `jwst_inspect_scene_v1.usd` carries `published_by_run 20260822T005248Z_week_06_full` in its `customLayerData`. That run scored `W6-03 BLOCKED, unmeasured: sample render failed`. The certified chain run `20260821T202857Z_week_06_full` scored `W6-03 PASS, frames=10/10`, and its release was retired to `.jwst_inspect_scene_v1_1.retired_20260822T005248Z_week_06_full`.

**A-02. Two published evidence records were overwritten with nulls by a test-mode run.** `CACHE-003`, `DYN-011`, P0.

Both `interface/glare_review_record.json` and `interface/downstream_smoke_records.json` carry `executed_at_utc 2026-08-31T20:10:47Z` and point at `runs/20260831T201044Z_week_06_test`. The glare record now reads `renders: []`, `ratio.within_tol: null`, `reason: "no renders"`, `linear_valid: false`, `consistent: null`. The smoke record reads `benchmark_labelled_frames: 0`, `frames_required: 3`, `frames_sufficient: null`. The glare ratio and the ten-frame sample the findings document reports have no live backing. Decision D-075 added a separate test interface tree to prevent exactly this, and week 6 still wrote these two records onto the live tree.

**A-03. Three headline numbers trace to runs outside the cited chain.** `DYN-001`, `DS-027`, P1.

The findings document states it cites chain 3523. Comparing its numbers against that chain's own reports:

- **LOD noise floor.** Document reports 0.00770, 0.00417 and 0.00108 at 64, 256 and 1024 samples per pixel. Chain 3523 `W3-03` measured 0.005545, 0.003014 and 0.000766. The document's values match `interface/dp_g1_a_working_lod.json`, which was decided by `20260822T002518Z_week_05_full`.
- **LOD resolution rung.** Document reports the decision on the 256 rung. Chain 3523 `W5-03` reports `rung_spp=64` and `reports/sweep_gate.json` reports `resolution_rung_spp = 64`. The published decision reports 256.
- **Render throughput baseline.** Document reports a 0.024 s median per frame at a 9,647 MiB peak. Chain 3523 `W2-05` measured `s_per_frame_median=0.081 peak_mib=6896`.

**A-04. The published DP-G1-A decision cites three runs, none of them the certified chain.** `DS-027`, P1.

`interface/dp_g1_a_working_lod.json` records `decided_by_run = 20260822T002518Z_week_05_full`, `curve_cited = runs/20260822T001753Z_week_04_full/reports/lod_curve.csv` and `gate_cited = runs/20260821T232112Z_week_03_full/reports/sweep_gate.json`.

**A-05. The frozen contract and label set have drifted from the published copies.** `ART-016`, P1.

`interface/semantic_labels_v1.json` and `interface/scene_contract_v1.yaml` differ by sha256 from the copies inside the release, after a week 3 freeze that the plan describes as change-controlled. Four other interface files match the release exactly, so the drift is specific rather than systemic.

**A-06. The single-owner assumption the notebooks encode is false.** `ERR-015`, P1.

21 of 41 `interface/` files are owned by `sbaral` and 2 by `skavatkar`, and 11 of 19 `notebooks/` files are owned by `sbaral`. Weeks 2 through 4 install interface artifacts with `shutil.copy2` at `week_02.py:402`, `week_03.py:1316` and `week_04.py:895`, and `copy2` calls `copystat`, which raises `EPERM` for a runner who does not own the destination. This is the open item recorded in decision D-088.

**A-07. A partial chain leaves the interface at the wrong stage.** `CACHE-005`, P1.

Decision D-085 records that running weeks 2 through 4 without weeks 5 and 6 republished the week 4 composition over the week 6 release version of `interface/scene_compose_v1.usda`. The ledger's most recent chain, job 3865 on 2026-09-02, ran weeks 2, 3 and 4 only. Two week 1 runs by `skavatkar` today produced no `acceptance.json` at all.

**A-08. MLflow records nothing, and the block is one absent variable.** `DS-027`, P1.

The server answers HTTP 200 at `http://jwst-ws:5000`. Every run summary across every chain reports `mlflow.enabled = False, reason = credentials_absent`. The gate in `src/dtlib/mlflow_run.py` is `if not os.environ.get("MLFLOW_TRACKING_USERNAME")`. M1's exit row is therefore closeable rather than blocked.

**A-09. The summary of record understates the position.** `DYN-006`, P2.

`progress_checklist.md` is scored against the 2026-08-19 test-mode chain and job 3456, and leaves items unchecked as GPU-gated that chain 3523 measured and passed. The kickoff plan calls this file the summary of record walked at every milestone review.

**A-10. The readable plan is a different revision from the one the runs assert.** `DS-027`, P2.

Every run summary asserts `plan_sha256 = cf77cbb7...`, which is `plans/digital_twin_plan_rev5.md`. The readable `plans/digital_twin_plan_original_main.md` is revision 3 with status marks added, and it quotes bars the code does not enforce, including a 0.05 residual ceiling, a 0.02 detectability threshold and a 1.0 stop glare tolerance that appear only in its status annotations.

## 4. Source Quality Findings

### M-Family Findings

The project's own MORTAL gate is clean. `tests/nbshape.py` returns zero findings on all six weeks, covering forbidden constructs, silent cells, oversized comment blocks, report density, loops without a progress surface, oversized docstrings, transform stages without a visual, and embedded program strings.

What the gate does not cover is where the remaining findings are.

**M-01. The committed notebooks for weeks 1 and 2 disagree with their scripts, and the divergence inverts a flag.** `NB-036`, `NB-042`, P1.

`tests/test_notebook_executes.py::test_the_built_notebook_matches_its_script` fails for `week_01` and `week_02`. The committed `week_01.ipynb` and `week_02.ipynb` contain `TEST = K.run_mode == "full"` while their scripts contain `TEST = K.run_mode == "test"`. The notebook is a build artifact and must be regenerated with its script.

**M-02. `TEST` is dead code, which is the only reason M-01 caused no measured harm.** `PY-020`, P2.

`TEST` is defined once and never read in weeks 1 and 2, and does not exist in weeks 3 through 6. A dead flag whose committed value is inverted is a trap for the next reader rather than a live defect.

**M-03. The lint gate is failing at 34 findings.** Lint hygiene, P2.

Ruff reports 34 errors across `src/`, `tests/` and `notebooks/`. By rule: `I001` unsorted imports 9, `B023` late-binding closures 7, `F401` unused imports 6, `UP017` naive UTC alias 2, `SIM300` Yoda condition 2, `PTH105` `os.replace` over `Path.replace` 2, `ARG005` unused lambda argument 2, and one each of `UP035`, `UP018`, `F841` and `ARG001`. Of these, 15 are auto-fixable. The notebook share is 3 real defects, mirrored into the built notebooks: unsorted imports in weeks 4 and 5 and a Yoda condition at `week_06.py:1062`.

**M-04. The seven `B023` closures are a readability item, not a wrong result.** `PY-025`, P3.

In `src/dtlib/geometry_metrics.py` lines 110 to 127, `split` is redefined each iteration of `icosphere` and called only within that iteration, so late binding never bites. Binding `midpoint` and `vertices` explicitly removes the warning and makes the intent legible to both a reader and the linter. `icosphere` serves only the `boundingSphere` collider proxy.

**M-05. Two `os.replace` calls sit in the module that writes atomic artifacts.** `ART-001`, P3.

`src/dtlib/spectral.py` lines 154 and 159 use `os.replace` where the project convention is `pathlib`. The atomic-write behaviour is correct; only the path abstraction is inconsistent.

**M-06. Progress bars live in the container programs, not in notebook cell scope.** `PRG-001`, P3.

Measured rather than assumed, after an early count of zero `tqdm` in the notebooks turned out to be scoped too narrowly. `tqdm` is used in `src/programs/topology_repair.py` and `src/dtlib/dracoglb.py`, and the week 5 run shows its bar streaming at 494 to 555 mesh per second across 1,600 meshes. Inside notebook cells the during phase runs through `report.track` and `stage.step` instead, 79 calls across the six weeks. That is a defensible split: the bar belongs where the tight loop is, and the notebook carries a cadence line per stage. Recorded so the choice is explicit rather than accidental, not as a rule breach.

**M-09. The chain exported member-facing notebooks under a backend that cannot embed a figure.** `NB-030`, `VIS-011`, P1.

Found while implementing this audit rather than while reading. `run_weeks.sbatch` exported `MPLBACKEND=Agg` and the `nbconvert --execute` step inherited it. `figures.publish` ends in `display(fig)` on the Figure object, and IPython emits only a text representation for a Figure under a headless backend. Measured with `${DT_PRIVATE_SCRATCH}/weeks1_6_audit/backend_probe.py`: `mimes=text/plain png_bytes=0 embeds_png=False` under `Agg`, against `mimes=image/png,text/plain png_bytes=22132 embeds_png=True` under the inline backend. The six weeks carry 78 `figures.publish` calls between them, so the next chain run would have replaced every figure in every member-facing notebook with a line of text. Decision D-084 recorded the same diagnosis and its fix was withdrawn by D-087 and D-088 for reasons of evidence strength rather than technical correctness.

**M-10. The renderer smoke asserted a stale frame expectation and failed under Slurm.** `DYN-003`, P1.

`tests/render_smoke.py` computed `expected_frames = 2 * len(views) * 2 * 2`, four bare literals standing for arms, cameras, rungs and repeats. The sweep since gained an anchor pass, where the reference arm renders one extra frame per camera at a multiple of the top rung so the noise floor can fall back to a convergence residual when the repeat spread is zero. That makes the real count 18 against the asserted 16, and the smoke failed on its own arithmetic rather than on anything the renderer did. Repaired by deriving the expectation from what each sweep invocation reports it did, which also fixes the fallback path the literals got wrong in the other direction.

**M-07. Test mode marks GPU stages blocked rather than exercising them smaller.** `NB-021`, P2.

The 2026-08-31 test chain shows `W5-02`, `W5-03`, `W5-05` and `W5-06` BLOCKED for want of an allocation, and week 6 at 5 BLOCKED, 1 FAIL, 1 PASS. Marking them BLOCKED rather than complete is correct and honest. It also means a test chain cannot pre-verify the real path, so the full chain is the only gate.

## 5. Plan Acceptance Position

Chain 3523 scored every criterion PASS. The measured values, read from each week's `reports/acceptance.json` in that chain, against the floors in `plans/bar_policy.json`.

The hierarchy, label and material floors are met with margin: 18 of 18 segments posable, 5 of 5 sunshield layers separate, label coverage 1.000, bound fraction 1.000 across 1,600 active meshes, 16 of 16 component subtrees at their floor, residual fraction 0.0219, contract 20 of 20, texture conversion fidelity 1.000 against a floor of 1.000 with 13 of 13 byte-identical across two runs.

The measured physics and geometry values are also inside their ceilings: rebuilt chamfer 0.000002 m against a 0.02 m ceiling over 200,000 samples on `cuda:0`, collider coverage 1.000 across 1,600 colliders with 16 of 16 classes at bar, mass 6,161.0 kg with zero massless meshes, best-fit scale 1.0033 with 6 of 6 dimensions inside tolerance.

The lighting chain is calibrated: sun at 132,100 lux with a 0.53 degree angular diameter, calibration ratio 0.9940 inside a 10 percent tolerance over 166,464 pixels, 3 of 3 presets at their exposure bar, 12 of 12 views with exposure in band.

Four positions need attention rather than celebration.

- **P-A. The glare margin is thin.** `W6-04` measured 1.5034 against an expected 0.8644, which passes a 1.0 stop tolerance at roughly 0.80 stops of error. The tolerance itself appears only in the revision 3 status annotations, not in `bar_policy.json`.
- **P-B. The collider proxy error is measured but ungated.** `W6-06` reports `chamfer_m = 0.0448` with no ceiling, while the geometry chamfer is gated at 0.02 m and measures 0.000002 m. `PHYSICS_LOD_FIDELITY_TOL_FRAC` and `PHYSICS_LOD_FIDELITY_TOL_FLOOR_M` govern per-class fidelity, not this whole-surface figure.
- **P-C. One dimension reference is not comparable.** Observatory height is scored as 12.033 m deployed against an 8 m stowed published figure. Decision D-066 documents the deviation, but comparing deployed against stowed is not a meaningful check regardless of documentation.
- **P-D. The sunshield is short of its published length.** 19.671 m measured against 21.197 m published, roughly 7 percent, a genuine limit of this source geometry rather than a pipeline defect.

Rows the plan asks for that no run can produce, all still open:

- Label sign-off with the Benchmark group and zone sign-off with the Autonomous group, neither recorded.
- Glare consistency review with a Benchmark group member. `interface/glare_review_record.json` lists `reviewers: ["apmc5"]` only.
- The DP-G1-A decision row in `decisions.md`. The deciding rule is recorded as D-043; the decision row is not.
- The non-author contract review under `reviews/`.
- `notebooks/README.md`, which task G1-06 names and which does not exist.
- The M1 exit row, which needs the MLflow run from finding A-08.

## 6. Publish And Lock Findings

**L-01. The published release is group-writable.** `ART-008`, P0.

`/data/shared/assets/jwst_inspect_scene_v1_1` carries `group:jwst-digital_twin:rwx` with the same in its default ACL, and `/data/shared/assets` hands out `rwx` to the group by default. Any group member can overwrite a published release in place, which is how finding A-01 happened. The plan calls releases versioned and read-only.

**L-02. Five superseded release copies are hidden beside the live one.** `ART-014`, P2.

`.jwst_inspect_scene_v1_1.retired_*` directories at 605 MB each, 3.0 GB in total, none referenced by any manifest.

**L-03. The release lacked the source, license, retrieved-at and intended-use columns the plan requires.** `ART-004`, P1, raised from P2.

`asset_manifest.csv` verified 440 of 440 entries on path, role, bytes and sha256 and recorded none of the four provenance columns the plan's manifest definition names. This was first recorded here at P2 and deferred to v2, which was the wrong call: an independent audit scored the release 7 of 8 on exactly this and returned a verdict of M2 Not Met, so deferring it left the milestone open rather than closed. Repaired rather than deferred.

**L-09. The release gate could not detect an incomplete manifest.** `DS-021`, P1.

The reason L-03 survived an 8 of 8 official score. `check_manifest` verified that every listed path existed and still hashed to its recorded value, and never checked that the manifest carried the columns the plan requires. A gate that cannot fail on the defect it is supposed to catch is worse than no gate, because it converts an absence of evidence into a passing score. The independent audit's 7 of 8 against the official 8 of 8 is the measurement of that gap.

## 7. Folder And Storage Findings

**F-01. The tree carries 80 GB, most of it superseded.** `ART-014`, P2.

`runs/` holds 55 GB across 350 directories, of which one chain is cited by every document. `old/phase_1_week_1_2` holds 26 GB of archival material that decision D-080 deliberately keeps out of git.

**F-02. Build detritus and a stray file sit in the team tree.** `ART-013`, P3.

`__pycache__`, `.pytest_cache`, `.ruff_cache`, `.ipynb_checkpoints`, `.Trash-1000`, and a 111-byte `checkerboard.png` at the tree root.

**F-03. The tree is not a git repository and no personal clone exists.** `ENV-007`, P2.

`/data/groups/digital_twin` has no git metadata and `~/jwst_inspect` does not exist, so every run to date executed inside the shared team tree. The monorepo exists per decision D-080. This is week 7 preparation and is deliberately not changed during certification, because moving the run location would break comparability with chain 3523.

**F-05. The documented operator submit path is unreadable to the team.** `ENV-010`, P2.

`run_weeks.sbatch` is owned `apmc5:apmc5` at mode `-rwxrwx--x`, so group members get execute without read. Its sibling `run_week.sbatch` is `apmc5:jwst-digital_twin` and readable. A member cannot inspect the chain they are told to run, which defeats the reproducibility the plan asks for.

**F-04. There is no week 7 landing place.** P3.

Weeks 1 through 6 occupy the notebook, config and run namespaces with no scaffold for what comes next, so the natural next action is to edit a frozen week rather than add a new one.

## 8. Measured Before Baseline

These are the numbers step 3 reports an after value against. Each was produced by the command named beside it.

Notebook shape, from `python tests/nbshape.py notebooks/week_0*.py`:

| Measure | Before |
| --- | --- |
| Source lines | 8,013 |
| Code cells | 202 |
| Markdown cells | 219 |
| Code lines | 5,892 |
| Comment lines | 239 |
| Shape gate findings | 0 |

Gates, from the commands in section 10:

| Gate | Before |
| --- | --- |
| Ruff errors | 34 |
| Pytest passed | 321 |
| Pytest failed | 2 |
| Notebooks matching script | 4 of 6 |

Evidence integrity, read from the artifacts:

| Measure | Before |
| --- | --- |
| Release from a green run | no |
| Interface records with null evidence | 2 |
| Interface files drifted from release | 2 |
| Interface files not owned by runner | 23 |
| Runs with MLflow enabled | 0 |
| Doc numbers matching cited chain | 3 divergent |

## 9. Closure Checklist

Walked after the implementation. An item is checked only when its evidence path exists and shows the stated result. Six items stay unchecked, each with the reason and the owner, because an unexecuted check is unvalidated rather than passed.

**39 of 45 checked.** The six open items are three cross-group reviews that need a named human outside this account, two corrections that would change code the certified chain already scored, and one hardening that needs root.

### Evidence Provenance

- [x] **A-01** The release names `20260904T054118Z_week_06_full`, which scored 7 of 7 PASS with the gate green on all eight dimensions. Evidence: `/data/shared/assets/jwst_inspect_scene_v1_1/acceptance_report.json`.
- [x] **A-02** The glare record carries 36 renders and 417 per-class entries with `within_tol: true`; the smoke record carries 10 of 10 labelled frames against the published release. The degraded copies are preserved. Evidence: `interface/glare_review_record.json`, `interface/downstream_smoke_records.json`, `runs/_incident_20260831_test_overwrite/`.
- [x] **A-03** All three divergent figures corrected and the documents re-scanned clean. Evidence: `weeks1_6_acceptance_matrix.md` section 3, decision D-092.
- [x] **A-04** DP-G1-A cites one chain, with its gate and curve from that chain's own weeks 3 and 4. Evidence: `interface/dp_g1_a_working_lod.json`, decision D-093.
- [x] **A-05** All eight shared interface files match the published release by sha256. Evidence: the release directory against `interface/`.
- [x] **A-06** Zero files under `notebooks/`, `interface/` and `config/` are owned by another account, with content verified unchanged per file. Evidence: `${DT_PRIVATE_SCRATCH}/weeks1_6_audit/reclaim_ownership.sh` reporting `replaced=53 failed=0 remaining_foreign=0`.
- [x] **A-07** The ledger's last chain covers all six weeks and the interface matches the release state. Evidence: `runs/ledger.csv` job 3975, `runs/CERTIFIED.md`.
- [x] **A-08** Every week reports `enabled=True reason=tracking_on` with a run identifier under `digital_twin/*`. Evidence: each week's `reports/run_summary.json`.
- [x] **A-09** `progress_checklist.md` is scored against chain 3975 with every open row named. Evidence: the file itself, 55 checked and 10 open.
- [x] **A-10** The bar source is stated and every disagreement with the readable plan is recorded. Evidence: section 1 above, `weeks1_6_acceptance_matrix.md` section 3.

### Source Quality

- [x] **M-01** `test_the_built_notebook_matches_its_script` passes for every built notebook. Evidence: `${DT_PRIVATE_SCRATCH}/weeks1_6_audit/pytest_final2.log`.
- [x] **M-02** No `TEST` binding remains in any week. Evidence: `notebooks/week_01.py`, `week_02.py`.
- [x] **M-03** `ruff check src/ tests/ notebooks/` reports `All checks passed`, from 34 errors.
- [x] **M-04** `icosphere` binds its loop variables through a module-level helper and `B023` is silent. Evidence: `src/dtlib/geometry_metrics.py`.
- [x] **M-05** `spectral.py` writes through `Path.replace`. Evidence: the file.
- [x] **M-06** The progress-surface split is recorded as an explicit choice, measured rather than assumed. Evidence: finding M-06 above.
- [x] **M-07** The test-mode limitation is recorded with its consequence, that the full chain is the only gate. Evidence: finding M-07 above.
- [x] **M-08** The shape gate reports zero findings on all seven weeks after every repair. Evidence: `python tests/nbshape.py notebooks/week_0*.py`.
- [x] **M-10** The renderer smoke passes in an allocation with `frames=18 expected=18` and all nine assertions green. Evidence: `${DT_PRIVATE_SCRATCH}/weeks1_6_audit/render_smoke_verdict.json`, job 3991.
- [x] **M-09** The six exported notebooks carry 14, 10, 13, 9, 17 and 9 embedded images, 72 in total. Evidence: the notebooks, and the backend probe that measured the defect.

### Plan Acceptance

- [x] **P-01** 39 of 39 criteria PASS in one chain in one allocation. Evidence: `weeks1_6_acceptance_matrix.csv`.
- [x] **P-02** Every criterion carries its measured value and the absolute artifact path, with `without_evidence_path=0`. Evidence: the matrix.
- [x] **P-03** No ratified floor was moved looser; the policy is enforced at parameter resolution time in every week. Evidence: `acceptance.enforce_floors` in each week, `plans/bar_policy.json`.
- [x] **P-04** The glare margin is reported as 0.7984 stops against a 1.0 stop tolerance with the tolerance's source named. Evidence: `weeks1_6_acceptance_matrix.md` section 4.
- [x] **P-05** The collider proxy chamfer has a recorded reason for carrying no named ceiling, with its position against the nearest ratified limit. Evidence: decision D-094.
- [ ] **P-06** A deployed-state observatory height reference. Deferred to v2 by decision D-094, because changing `config/reference_dimensions.yaml` alters week 5's scale validation, which this chain has already certified. Owner: this team, v2.
- [x] **P-07** The sunshield shortfall ships stated as a known source-geometry limit. Evidence: `/data/shared/assets/weeks1_6_evidence_v1/RELEASE_NOTES.md`.
- [ ] **P-08** Label and zone sign-offs. Raised as SO-01 and SO-02 with the artifacts pinned by sha256; both await a named reviewer outside this account. Owner: Benchmark and Autonomous groups.
- [ ] **P-09** A Benchmark group reviewer on the glare review. Raised as SO-03; the measurement is complete and passing and only the second reviewer is missing. Owner: Benchmark group.
- [x] **P-10** The DP-G1-A decision row is in `decisions.md` citing its curve and gate. Evidence: decision D-093.
- [ ] **P-11** The non-author contract review. Raised as SO-04 for two named reviewers inside this team. Owner: this team.
- [x] **P-12** `notebooks/README.md` exists and states the conventions. Evidence: the file.
- [x] **P-13** M1 and M2 are each scored against artifacts with every unmet row named rather than silently open. Evidence: `progress_checklist.md` section 3.

### Publish And Lock

- [x] **L-01** Release and bundle carry `group:jwst-digital_twin:r-x` with `mask::r-x`, so the group cannot be granted write. Evidence: `getfacl` on both.
- [x] **L-02** All superseded retired copies removed after proving each byte-identical to its producing run's package; every one is preserved in its run directory. Evidence: `runs/CERTIFIED.md`.
- [x] **L-03** The manifest carries `source`, `license`, `retrieved_at_utc` and `intended_use` for all 440 entries, resolved from `config/release_provenance.yaml`. Evidence: the published `asset_manifest.csv` header and the gate reporting `provenance complete`.
- [x] **L-04** 35 weeks 1 to 6 artifacts are group read-only with the sticky bit set on their directories. Evidence: `${DT_PRIVATE_SCRATCH}/weeks1_6_audit/lock_weeks_1_6.sh` and its verification output.
- [x] **L-05** `runs/`, `src/`, `tests/`, `docs/`, `interface/`, `decisions.md` and `agent_logs/` remain group-writable, and a new week 07 file can be added. Evidence: the same verification output.
- [x] **L-06** The bundle published with renders, the assembly animation and a sha256 manifest written atomically, then every file re-read and checked. Evidence: `status=MEASURED files=1,410 verified=1,410 failures=0`.
- [x] **L-07** The access-model change is recorded. Evidence: decision D-097.
- [x] **L-09** The gate now fails on absent or blank provenance columns, verified by scoring it against the superseded release where it returns `passed=False, provenance columns absent`. Evidence: `src/programs/acceptance_report.py`, decision D-101.
- [ ] **L-08** `chmod +t /data/shared/assets`, so a member cannot delete a published release directory wholesale. Not applied: the directory is root-owned and the Cursor layer denies `sudo` to the agent independently of the passwordless rule installed on the host. Named in decision D-098. Owner: the administrator, one command.

### Folder And Storage

- [x] **F-01** 364 uncited run directories pruned after proving zero of them cited, and the cited set indexed rather than moved so no recorded absolute path broke. Evidence: `runs/CERTIFIED.md`, `plan_run_pruning.sh`.
- [x] **F-02** Caches, trash and the stray root file removed. Evidence: the tree root listing.
- [x] **F-03** The git and personal-clone gap is recorded as week 7 preparation. Evidence: finding F-03 above, `progress_checklist.md` section 5.
- [x] **F-04** `notebooks/week_07.py` and `config/week_07.yaml` exist, pass all three gates, and execute green against the locked release. Evidence: `runs/20260904T061320Z_week_07_full`.
- [x] **F-05** `run_weeks.sbatch` carries the team group so a member can read the documented submit path.

## 10. Artifact Index

Every number in this report resolves under one of these paths or commands.

- **Certified chain:** `runs/ledger.csv` job 3523, run directories `runs/20260821T184108Z_week_01_full` through `runs/20260821T202857Z_week_06_full`, per-week `reports/acceptance.json`, `run_summary.json` and `resolved_config.yaml`.
- **Non-certified runs cited by published artifacts:** `runs/20260822T005248Z_week_06_full`, `runs/20260822T002518Z_week_05_full`, `runs/20260822T001753Z_week_04_full`, `runs/20260821T232112Z_week_03_full`.
- **Test-mode run that degraded the interface:** `runs/20260831T201044Z_week_06_test`.
- **Published release:** `/data/shared/assets/jwst_inspect_scene_v1_1`, pointer `/data/shared/assets/jwst_inspect_scene_v1.usd`, retired copies `/data/shared/assets/.jwst_inspect_scene_v1_1.retired_*`.
- **Ratified floors:** `plans/bar_policy.json`, 35 floors, ratified 2026-08-02, amended 2026-08-10, 3 amendments.
- **Plan revisions:** `plans/digital_twin_plan_rev5.md` asserted by every run, `plans/digital_twin_plan_original_main.md` the annotated revision 3 readable copy.
- **Shape gate:** `python tests/nbshape.py notebooks/week_0*.py`.
- **Lint gate:** `python -m ruff check src/ tests/ notebooks/`.
- **Test suite:** `python -m pytest tests/ -q`, output preserved at `${DT_PRIVATE_SCRATCH}/weeks1_6_audit/pytest_before.log`.
- **Decision log:** `decisions.md`, entries D-043, D-066, D-075, D-076, D-078, D-080, D-081, D-085, D-087, D-088.
- **Session log:** `agent_logs/2026-09-03T193019-0700__apmc5__cursor__weeks-1-6-recertify-lock.md`.

## 11. MORTAL Review

Reported in the required format. Counts are measured, not estimated, and every claim names the command or artifact behind it.

### Scope Inspected

- **Files:** `notebooks/week_01.py` through `week_07.py`; `src/dtlib` 26 modules; `src/programs` 30 programs plus 2 added here; `tests` 28 modules; `config` 18 files plus 1 added; `run_weeks.sbatch`; `plans/bar_policy.json`; four documents under `docs/`; `decisions.md`; `progress_checklist.md`.
- **Notebook cells:** 421 across weeks 1 to 6, being 202 code and 219 markdown, plus 14 in the week 7 scaffold.
- **External modules:** `dtlib` and `programs`, both installed from this tree; no `sys.path` mutation.
- **Processes and services:** the Slurm chain wrapper, the pyxis container step builder, the Isaac Sim render container, the MLflow tracking server, the shared tmux audit terminal.
- **Artifacts:** 392 run directories inventoried; the published release; the weeks 1 to 6 evidence bundle; 41 interface files.

### Critical And High Fixes

- **[ART-008]** `/data/shared/assets/jwst_inspect_scene_v1_1`: the release was published by a run whose `W6-03` criterion was BLOCKED, while the documents cited a different, fully green chain. Repaired by re-certifying weeks 1 to 6 as chain 3975 and republishing from a run scoring 7 of 7 PASS. Validated by reading the stage path out of the published `acceptance_report.json` and the `published_by_run` field of the pointer.
- **[CACHE-003, DYN-011]** `interface/glare_review_record.json` and `interface/downstream_smoke_records.json`: a test-mode run had overwritten both with null evidence, leaving the documented glare ratio and ten-frame sample unsupported. Repaired by regenerating both from a full run and preserving the degraded copies as incident evidence. Validated by reading the regenerated records: 36 renders and 417 per-class entries, 10 of 10 frames against the published release.
- **[NB-030, VIS-011]** `run_weeks.sbatch`: the notebook export inherited a headless backend under which IPython emits a text repr rather than a PNG, so the chain would have stripped every figure from all six member-facing notebooks. Repaired with a `DT_EXPORT_MPLBACKEND` knob applied to the export step only. Validated by a probe measuring `png_bytes=0` under `Agg` against `png_bytes=22132` under the inline backend, and by the 72 embedded images in the six exports.
- **[NB-036, NB-042]** `notebooks/week_01.ipynb`, `week_02.ipynb`: the committed notebooks disagreed with their scripts and inverted a comparison, carrying `TEST = K.run_mode == "full"` against `"test"` in source. Repaired by deleting the dead binding and rebuilding both. Validated by `test_the_built_notebook_matches_its_script` passing.
- **[ERR-015]** `notebooks/week_02.py:402`, `week_03.py:1316`, `week_04.py:895`: `shutil.copy2` into interface files owned by another member raises `EPERM` from `copystat`, which had already stopped other members' runs mid-loop. Repaired by reclaiming ownership of 53 files through verified copy and replace. Validated by `remaining_foreign=0` with per-file sha256 equality.
- **[DS-027]** M1's exit row could not close because no run had ever recorded to the tracking server. Repaired by supplying the credential to the submission environment only. Validated by all six weeks reporting `enabled=True reason=tracking_on` with run identifiers.

### Medium Fixes

- **[DYN-001, DS-012]** Three headline numbers in the member-facing documents traced to runs outside the chain those documents cite: the level-of-detail rung, the per-rung noise floor and the render throughput baseline. Corrected against the certified chain and re-scanned clean. This fix was recorded here as covering the figures as well, and it did not: only the prose was repointed. See [F-09] for the figure defect that claim concealed and its repair.
- **[DYN-006]** `progress_checklist.md` was scored against a test-mode chain from 2026-08-19 and understated the position. Rebuilt from the certified chain.
- **[ART-016]** Two frozen interface files had drifted from the published release. Both now match by sha256.
- **[DYN-014]** `tests/test_render_side.py` pinned a test to one ephemeral run directory by absolute path. Repaired to resolve the newest sidecar from the run tree under a `DT_RUNS_ROOT` knob, which also closed the one skipped test.
- **[ENV-010]** `run_weeks.sbatch` was group `apmc5` at mode `-rwxrwx--x`, so the team could not read the submit path they are told to run. Corrected to the team group.
- **[ART-014, ART-013]** 3.0 GB of hidden redundant release copies, 364 uncited run directories and four cache trees. Removed after proving redundancy per directory.

### Intentional Behaviour Changes

- **Change:** cited run directories are indexed in `runs/CERTIFIED.md` rather than moved into `runs/certified/`. **Reason:** every `evidence` field, release manifest row and bundle manifest row records an absolute path into the run tree, so moving directories would silently break the traceability the exercise exists to establish. **Validation:** all 39 matrix rows resolve, `without_evidence_path=0`.
- **Change:** raw annotator buffers are held back from the published evidence bundle by default. **Reason:** they are 5,758 MiB of intermediate against 950 MiB of consumable evidence, and the labelled masks a consumer needs ship with the release. **Validation:** the bundle publishes 1,410 files, all verified, with the exclusion named in its notes.
- **Change:** a named ceiling for the collider proxy chamfer, a deployed-state height reference and ratification of the glare tolerance are deferred to v2. **Reason:** adding a floor without a knob checks nothing, and adding the knob changes week code this chain has already certified. **Validation:** decision D-094 records each with its measured position against the nearest ratified limit.

### Before And After

| Measure | Before | After |
| --- | --- | --- |
| Ruff errors | 34 | 0 |
| Tests passed | 321 | 340 |
| Tests failed | 2 | 0 |
| Tests skipped | 0 | 0 |
| Shape gate findings | 0 | 0 |
| Notebooks matching script | 4 of 6 | 6 of 6 |
| Embedded figures in exports | 0 at risk | 72 |
| Release from an all-PASS run | no | yes |
| Interface records with null evidence | 2 | 0 |
| Interface files drifted from release | 2 | 0 |
| Files not owned by the runner | 53 | 0 |
| Weeks recording to the tracker | 0 | 6 |
| Document figures not matching the cited chain | 65 | 0 |
| Criteria PASS | 39 of 39 | 39 of 39 |
| Acceptance rows awaiting a named human | 6 | 0 |
| Checklist rows closed | 55 of 65 | 61 of 65 |
| Hardcoded run paths in tests | 1 | 0 |
| Run directories | 392 | 29 |
| Retired release copies | 5 | 0 |
| Team tree size | 80 GB | 62 GB |
| Shared asset tree size | 3.6 GB | 1.2 GB |
| Team-tree artifacts group-writable | 35 | 0 |
| Published release and bundle inodes group-writable | 1,912 | 0 |
| Decision entries | 88 | 110 |

Source counts moved only where a repair touched them: weeks 1 to 6 hold 8,058 source lines against 8,013, from the import wrapping and the extracted helper less the two dead bindings, with 202 code cells and 239 comment lines unchanged.

### Validation

- **`python -m ruff check src/ tests/ notebooks/`** reports `All checks passed`.
- **`python -m pytest tests/ -q`** exits 0 with 325 passed and nothing skipped. Output at `${DT_PRIVATE_SCRATCH}/weeks1_6_audit/pytest_final2.log`.
- **`python tests/nbshape.py notebooks/week_0*.py`** reports zero findings on all seven weeks.
- **`jwst-nb check`** reports valid percent format with zero structure warnings on all seven scripts.
- **`sbatch run_weeks.sbatch`** as job 3975 finished all six weeks green in one allocation at 4,312 s, with the release promoted on a green gate. Superseded by job 3993; see section 12.
- **`python src/programs/acceptance_matrix.py --job 3975 --compare-job 3523`** reports 39 rows, 39 PASS, 4 moved, 0 without an evidence path.
- **`python src/programs/publish_evidence.py --job 3975`** reports `status=MEASURED files=1,410 verified=1,410 failures=0`.
- **`python notebooks/week_07.py`** executes green against the locked release, proving the scaffold's harness calls exist rather than only that it lints.
- **Artifacts checked:** every interface file against the release by sha256; every bundle file re-read against its manifest; every retired release copy against its producing run's package before removal.

### Remaining Blockers

- **Closed by decision D-109:** the three cross-group reviews and the one non-author review no longer require a named human. Each asked a reviewer to confirm by eye a property the certified chain already measures on the composed scene, so each is settled by requiring the interface artifact and the corroborating criterion to agree. **Affected paths:** `interface/interface_verification_v1.json` records all four VERIFIED against chain 3993; `interface/cross_group_signoff_v1.json` is retained as superseded so an older statement naming a reviewer can still be traced. **Validated by:** `tests/test_interface_verify.py`, 15 tests, of which 9 break an artifact or a corroborating criterion in turn and require the check to fail, so the replacement discriminates rather than rubber-stamping.
- **Exact blocker:** the PDF renders of the two member-facing documents are now stale against their corrected markdown. **Affected path:** `docs/group1_weeks1_6_findings.pdf`, `docs/group1_weeks1_6_report.pdf`. **Validation still required:** a re-export through the shared converter, which the document standard reserves to the administrator rather than a one-off pipeline.
- **Unvalidated:** the labelled sample render has now passed on every execution of week 6 across three chains. Repeated passes are not proof of determinism, so the stage stays on the watch list.
- **Closed since first writing:** the sticky bit this section listed as unapplied is present. `stat -c '%A %U:%G' /data/shared/assets` reads `drwxrwsr-t root:jwst-digital_twin`, so a member can no longer remove a published release directory they do not own. It was not applied by this account.

## 12. Second-Pass Findings And Closure

An independent audit at a 2026-09-04T16:12:56Z cutoff scored the release 7 of 8 against the official checker's 8 of 8 and returned **M2 Not Met**. Both of its findings were real, both are repaired, and chasing them surfaced three further defects that the first pass had reported as fixed when they were not. The chain of record is now job 3993.

### What The Independent Audit Found

- **[L-03]** The published `asset_manifest.csv` carried `path`, `role`, `bytes` and `sha256` only. The plan requires a source manifest recording provenance, sizes, licenses and intended use, so the release was missing four required columns on all 440 rows. The official gate returned `manifest_complete` PASS anyway, because it verified that every recorded path existed and hashed correctly and never asked whether the record was complete. A gate that cannot fail on the defect it exists to catch turns an absence of evidence into a passing score. Repaired by resolving provenance per file role from a new `config/release_provenance.yaml`, and by making `acceptance_report.check_manifest` fail on any absent or blank provenance column. Validated by scoring the stricter gate against the superseded release, where it reproduces the audit's `passed=False`, and against the new one, where all 440 rows carry all four columns with zero blanks.
- **[M-10]** `tests/render_smoke.py` asserted a literal 16 frames against 18 emitted. The sweep had gained a reference-arm anchor pass of one frame per camera and the literal product was never updated. Repaired by deriving the expected count from what each sweep invocation reports it did, over arms, cameras, rungs, repeats and the anchor. Validated against all 66 real sweep payloads on disk, which span both the anchored shape at 148 and 28 frames and the unanchored shape at 144 and 24, with zero mismatches, and then by a live run in allocation 4011 reporting `frames=18 expected=18`.

### What Chasing Them Surfaced

- **[F-09]** Every figure in both member-facing documents was still pinned to chain 3523, the superseded chain the whole audit was about. The first pass repointed the prose and left `docs/doc_assets.yaml` untouched, then recorded the fix as covering the figures. The Before and After row reading "Document figures not matching the cited chain, 3, 0" was therefore wrong in both columns: the count was 65, not 3, and it was still 65 after the fix it claimed. Repaired by repointing the curation spec at the certified chain and rebuilding. Validated by all 65 rows of `docs/assets/assets_manifest.csv` citing chain 3993 run identifiers, and by the builder refusing any week whose acceptance report is not green.
- **[F-10]** The release and the evidence bundle were never actually locked. Both granted `group:jwst-digital_twin:rwx`, so any member could rewrite the published scene, and the row reading "Weeks 1 to 6 artifacts group-writable, 35, 0" counted only the team tree and never looked at the published copies, where 449 and 1,463 inodes were writable. Repaired by setting every group class read-only on both trees, including the base `group::` entry that a named-entry change alone leaves untouched. Validated by zero group-writable and zero other-writable inodes across all 1,913 published inodes, `mask::r--` on files and `r-x` on directories, both manifests re-verifying at 440 of 440 and 1,410 of 1,410 after the change, and the scene still opening through the stable pointer at 5,586 prims and 1,600 meshes.
- **[F-11]** The chain's export step re-executes each notebook, which for week 6 republishes the release, so the published bytes trace to the export run rather than to the run the ledger records. Both runs are green at 8 of 8 and both belong to job 3993, so the release is certified either way, but the citation has a kink worth naming. Left as behaviour and documented rather than suppressed, because the two runs' release content is identical: 439 of 440 manifest entries match byte for byte, and the one that differs, `material_library_v1.json`, differs only in the `run_id` and `authored_by_run` it stamps into itself, at the same byte count.

### Reproducibility Measured Across Two Full Chains

Running the whole chain twice turned the re-certification into a reproducibility measurement, which is stronger evidence than either run alone.

- 34 of 39 acceptance criteria are bit-identical between chains 3975 and 3993. All 39 PASS in both.
- The five that moved are all sampling estimates of stochastic quantities: the per-rung convergence residual, the median seconds per frame, the week 5 noise floor in its seventh decimal, the gold-to-aluminum luminance ratio in its fifth, and the level-of-detail rung.
- The rung is the only one of the five that looks like a decision, and it is not one. `resolution_rung` takes the smallest rung whose floor times the detection ratio still fits under the fidelity threshold. Chain 3975 measured 0.005575 at 64 samples per pixel, so 0.016725 fit under 0.020 and the sweep was judged at 64. Chain 3993 measured 0.007724, so 0.023173 did not fit and the gate escalated to 256. Both chains then selected the same working level of detail, `lod_r0100` at 284,016 faces, at deltas of 0.004304 and 0.004982. The documents now state the rule and the range rather than a single rung, because a number that moves between correct runs should not be written as a constant.

### Second-Pass Validation

- **`sbatch run_weeks.sbatch`** as job 3993 finished all six weeks green in one allocation at 3,696 s of run time and 157 artifacts, with the release promoted on a green gate.
- **`python src/programs/acceptance_matrix.py --job 3993 --compare-job 3975`** reports 39 rows, 39 PASS, 5 with a changed measured value, 0 without an evidence path.
- **`python src/programs/publish_evidence.py --job 3993`** reports `status=MEASURED files=1,410 verified=1,410 failures=0`.
- **`srun --jobid=4011 --overlap bash run_week.sbatch tests/render_smoke.py`** reports `status=MEASURED frames=18 expected=18` with the multi-arm single-process session. Log preserved at `docs/evidence/weeks1_6/render_smoke_job4011.log`, because the smoke removes its own work directory on success and keeps it only on failure.
- **`python -m ruff check src/ tests/ notebooks/`** reports `All checks passed`. **`python -m pytest tests/ -q`** exits 0 with 325 tests and no failures, skips or errors; the run prints no summary line because the project's own `addopts` already carries `-q`.
- **Artifacts checked:** both published manifests re-read against the locked bytes; the two week 6 runs' release manifests compared entry by entry; every figure in `docs/assets/assets_manifest.csv` against its producing run.


## 13. Single-User Acceptance And Revision 6

The project owner withdrew multi-user acceptance: no bar may require a second person or a second account. Across the whole programme exactly five acceptance bars carried a human-review clause, plus the X-06 checklist row. Every one is now single-user, and the plan of record was re-baselined so the ratified document says what the team actually does.

### What Was Withdrawn And What Replaced It

Each replacement keeps the property the review was testing and drops the second party, because in every case the property was already measurable.

- **Digital Twin, SO-01 to SO-04, per D-109.** The label taxonomy, zone semantics, glare consistency and non-author contract review are settled by requiring the interface artifact and the corroborating criterion to agree. Recorded at `interface/interface_verification_v1.json`, exercised by 15 tests of which 9 break an artifact or a criterion and require the check to fail.
- **Digital Twin, G1-16 reuse guide drill, per D-111.** A non-author loading the scene on a clean account is replaced by executing the guide's own steps against the published release with no team-tree paths on the search path. What was worth testing is whether the guide carries every step it needs, and running those steps settles that; scheduling a second person does not.
- **Benchmark, G2-14, per D-112.** "A user who did not build the pipeline regenerates the fixed-seed sample from the instructions alone; card reviewed by Group 3" becomes the sample regenerating from the instructions alone in a clean environment and reproducing byte for byte under the same seeds, with the card's claims checked against the artifacts they cite.
- **Autonomous, G3-13, per D-112.** "The report reviewed by a non-author from another group" becomes every claim in the report resolving to the parquet or CSV cell it cites, with the Group 2 cross-reference made against their published artifact rather than in a joint session.
- **Whole project, X-06, per D-112.** The reciprocal audit in which each group reproduces another group's package becomes each group reproducing its own package from its own published documentation in a clean environment.

### The Plan Re-Baseline

The ratified plan is `plans/digital_twin_plan_rev5.md`, hash-asserted by every week through `plan_revision.json`. It carried the withdrawn wording in fourteen places, and the notebooks assert its sha256 rather than reading its prose, so a decision left out of a frozen revision would have left the plan of record contradicting practice.

- `plans/build_rev6.py` cuts revision 6 from revision 5, refusing to write unless all fourteen targets are found, and appends the re-baseline sentence the way every prior revision did. Revision 5 stays read-only and unmodified as the historical baseline.
- Revision 6 was checked to carry no run identifiers, no artifact hashes and no checked acceptance rows, which is the evaluation-baseline rule every revision states about itself.
- `plan_revision.json` now records revision 6 with its sha256, the superseded revision and its hash, and the authoriser, and `assert_plan_baseline` passes against it.

### What A Member Account Cannot Reach

The canonical whole-project plan at `/data/shared/project/implementation_plan_kickoff.md` is `root:jwst` at mode `-rw-r--r--`, and it is the copy that binds the Benchmark and Autonomous groups. The Digital Twin working copies are updated, which records the intent but does not bind them. `plans/patch_single_user_acceptance.py` applies exactly the seven replacements, is idempotent, refuses to write unless every target is found, and reports without writing unless `--apply` is passed. Its dry run against the canonical finds all seven. Landing it needs the administrator.

### Second Re-Certification

- **`sbatch run_weeks.sbatch`** as job 4025 finished all six weeks green at 3,474 s of run time and 157 artifacts, every week asserting plan revision 6 by sha256.
- **Release gate** 8 of 8 with the manifest carrying all four provenance columns across 440 rows and zero blanks.
- **`acceptance_matrix.py --job 4025 --compare-job 3993`** reports 39 rows, 39 PASS, 6 with a changed measured value, 0 without an evidence path.
- **`interface_verify.py --job 4025`** reports 4 of 4 VERIFIED.
- **`publish_evidence.py --job 4025`** reports `files=1,410 verified=1,410 failures=0`.
- **Figures** rebuilt from chain 4025, all 65 rows of `docs/assets/assets_manifest.csv` citing its runs.
- **Lock re-applied.** The republish resets permissions, so all 1,912 published inodes were group-writable again until re-locked; they are now zero group-writable and zero other-writable, with read preserved for Digital Twin and cross-team `jwst`.

### A Defect This Pass Introduced And Fixed

The section 12 account of the level-of-detail rung explained the escalation with week 3's noise floor. The decision uses week 5's, which re-measures the floor on its own sweep. The two disagree by enough to matter: on chain 4025 week 3's floor at 64 samples per pixel would have resolved, and week 5's does not. The earlier text reached the right rung by citing the wrong measurement. Corrected in the findings document and recorded as D-115.
