# Candidate normalizer: handoff and input contract

**Source preparation only.** `normalize014.py` adapts completed actual root audits; it does not run them. Models, FINAL results and the required new-model native63 replay are not present yet. No candidate payload, acceptance receipt, score, prediction, model, report, PDF or archive was created during preparation. Root remains responsible for independent scientific acceptance. Existing contracts, viewers and PDF sources are untouched by this task.

## CLI

```text
python -B normalize014.py --check-source
python -B normalize014.py --describe-supplement
python -B normalize014.py --supplement ROOT-SUPPLEMENT.json --supplement-sha256 EXACT_SHA --output-dir FRESH-CANDIDATE-DIR --validate-only
```

Remove `--validate-only` only after the real inputs exist and root authorizes candidate materialization. The explicit output directory must not exist. The script verifies all source refs and the current input schema before writing. It writes `CANDIDATE-INPUTS.json`, `CANDIDATE-RECEIPT.json` and small per-cell copies of actual confusion values and actual RGB/prediction/GT source indexes. It does not create or emulate root acceptance, even temporarily, and does not invoke `contracts.validate` with a fabricated receipt. Later root review uses the genuine separate acceptance workflow.

## Exact supplement shape

Top-level keys are exactly `schema`, `contracts_sha256`, `sources`, `metadata`.

- `schema`: `root-report-normalizer014-supplement-v1`.
- `contracts_sha256`: actual current `contracts.py` hash. A contract change fails closed until root refreshes the supplement.
- Every top-level source ref is `{path,sha256,bytes}`. Relative paths resolve beside the supplement; references read from a source JSON resolve beside that source. Actor-facing nested replay refs may be the actual `{path,sha256}` form emitted by the enrichment helper; their bytes are not invented or required to alter the actor contract. Every referenced file must exist and match its hash.

`sources` has exactly these nine refs:

1. `training_audit`: completed output of `audit_training120.py`, including selected complete seed prefix, every selected model's audited identities/DEV replay/initial tensor verification and measured loop timing.
2. `final_pixel_audit`: completed output of `audit_final_pixels014.py`, including every expected2×2 cell, all20 per-view bindings, all10 class rows/nulls, actual confusion values and root-computed primary contrasts.
3. `replay_output`: completed actual `replay_observations.py` output in `qualified_paired_predictions` mode. The original flown-seam reconstruction is explicitly rejected as a substitute.
4. `panel_context`: real `report/context014/PANEL-HISTORY-CONTEXT.json`.
5. `original_flight_context`: real `report/context014/ORIGINAL-FLIGHT-CONTEXT.json`.
6. `all_models_freeze`: actual `ALL-MODELS-FROZEN.json` joined to training audit and FINAL audit.
7. `final_index`: actual source index prepared by `prepare_final_recount_index014.py`, whose hash matches the pixel audit.
8. `replay_contract`: actual enriched `QUALIFIED-PAIRED-REPLAY-INPUTS.json` from `enrich_replay_contract014.py`, with seed/training/render identities and independent actual camera qualification for every retained pose.
9. `replay_implementation`: exact executed `replay_observations.py`, matching its source hash in the actual replay output. Relocation is allowed only by matching the unique basename plus exact content hash, never by relaxing the code pin.

`metadata` has exactly these fields:

- `protocol`: complete current normalized protocol object **except** `expected_seeds` and `default_seeds`. Those two values come exclusively from the actual selected freeze. Include frozen source/split/amendments, all attempted seeds and both-domain statuses including failed/stopped/not-started pairs, their receipts/results, timestamps and current fixed FINAL IDs. The protocol source hash must match the training audit/freeze. A reduced count must remain the complete fixed seed prefix, not a winning-seed substitution.
- `qualification_completion`: all still-missing normalized qualification fields from actual all85/shared-GT acceptance and actual capture provenance. The existing `qualification_subset` is preserved recursively; any attempted change to retained72 component-HDR rows, original failures, thresholds, histories, chronology, diagnostics or native-material limits is refused. Reused old captures need actual original times and reuse authorization; no old capture is silently redated. The current subset is partial, never accepted as complete by default.
- `model_supplements`: one entry for each selected `(seed,training_domain)`; exact keys are `seed`, `training_domain`, `model_key`, `config`, `weights`, `fit_receipt`, `fit_started_utc`, `selection_wall_s`, `timing_availability`, `timing_source`, `chronology_evidence`, `chronology_definition`. Refs use normalized `{path,sha256,bytes}`. Fit receipt hash must equal the audited `MODEL-FREEZE.json`; weights must equal both audit and freeze. For the actual Node120 source, `fit_started_utc` and `selection_wall_s` must both be null and `timing_availability` must be `selection_and_start_not_recorded`. `timing_source` is the actual source receipt; `chronology_evidence` is a nonempty array of actual refs and `chronology_definition` explains what those receipts establish. The normalized training wall is copied from the audit's actual epoch-training total; full fit/other walls remain in the bound audit.
- `cell_supplements`: one entry per actual `(seed,training_domain,evaluation_domain)`; exact keys are those three identity fields plus `scoring_started_utc`, `scoring_wall_s`, `timing_availability`, `timing_source`, `chronology_evidence`, `chronology_definition`. For the actual Node127 source, both per-cell time fields must be null and availability must be `per_cell_not_recorded`. Source/chronology refs and a nonempty chronology definition are required as for models. Audit completion time is not substituted for scoring start.
- `examples`: complete actual normalized example/reference supplement from the current input schema. Fixed85/optional94, frozen selection chronology, actual camera/RGB/shared-GT/prediction/class-map/display refs and actual correctly/missed-region comparisons are required. Optional descriptive best/worst retains the fixed seed50/PT-trained/PT-target rule and root-verified all20 ranking/ties; the adapter neither ranks nor selects examples.
- `timing`, `cost`, `scope`, `provenance`, `reproduction_entry_point`: complete actual current-schema fields. Per-renderer timing scopes must remain separate; pending settled cost remains null. Text and definitions are explicitly root supplied, not inferred from missing outcomes.
- `replay_description`: honest ordinary-language scope statement; proposals are unflown and this is not a new mission/navigation result.
- `replay_extra_evidence`: actual additional normalized refs, or an explicit empty list if none.
- `replay_not_used_for_selection`: explicit root boolean `true` only when supported by the actual frozen protocol/chronology.
- `replay_nonselection_source`: actual normalized ref supporting that declaration; included in candidate replay evidence.

## Mapping and fail-closed behavior

Audited model seed/domain/initial tensor/order/architecture/selected epoch/freeze and measured training time are copied directly. `PT` becomes only the schema domain alias `pt`. Equal1950 updates and the65/20 training/development design are checked against the actual frozen fit and its audit; no fitting occurs.

Every root-recounted cell's metrics, class supports, false positives and nulls are copied without recomputation or rounding. The original confusion values are stored in small JSON refs rather than replaced with scores or dummy matrices. The final index's20 actual RGB/GT/prediction hashes must match the pixel audit. Primary contrasts and mean are copied from the root recount, not calculated as a new result here.

Original-flight context is copied unchanged, including its verified safety/partial geometric coverage and unvalidated image-detail proxy definitions. New replay summary streams map seed/training/render identities to the exact selected weights. All63 actual pose/camera/mask/RGB bindings, all127 decision records and all model-vs-render pairwise identities must be present; the adapter checks source joins and camera-review receipts but never executes the actor or reruns a camera/score audit.

Pairwise rows explicitly carry `training_domain` for the same-model/two-render comparison and `render_domain` for the same-render/two-model comparison; the other field is null. Labels derive from the hash-bound contract's model/stream records, never by parsing display IDs. Same-model rows require identical model ID and weight SHA. Public output shows every same-model comparison, while the appendix retains every stream versus the recorded flight and both pairwise comparison families. These are unflown proposed-action differences on fixed physical states, not flight-benefit estimates.

Schema/source consistency of a candidate is **not scientific acceptance**. No root acceptance file, accepted report flag, browser/PDF operation, remote mutation or ZIP is created. All attempted fits and all diagnostic rows remain available through exact source refs. Missing real fields/files, ambiguous identities, altered history, stale contracts and absent completed replay fail before any output is written.

## Source checks and remaining dependency

### Unavailable timing: explicit amended contract

Root's source inspection establishes that frozen training logs provide total fit wall time and epoch training/epoch wall totals, but no fit-start timestamp or isolated selection wall time. Frozen FINAL scoring provides a total results wall time and completion timestamp, but no per-cell start or wall time. These missing measurements must not be fabricated, apportioned across cells, derived by subtracting elapsed time from completion, or replaced by zero. Actual aggregate timings remain available in their source receipts.

The amended contract permits these four null measurements and requires explicit availability, timing source, nonempty chronology evidence and a chronology definition on each model/cell. This adapter copies those metadata fields unchanged, includes their refs in provenance, verifies their files, and requires the exact unavailable enum/null pair appropriate to the known Node120/127 logs. The contract's `recorded` alternative is not a license to supply invented measurements for these sources. A future source that really records them needs a separately reviewed adapter mapping. No timestamp is calculated from completion minus elapsed wall time, and aggregate scoring time is never apportioned across cells.

Root scientific acceptance remains separate: the semantic validator requires genuine `source_freeze_and_selection_chronology_verified` acceptance and all model freezes before FINAL generation. The adapter does not manufacture this assertion or convert source-consistent chronology evidence into scientific acceptance. Root must supply a supplement pinned to the amended contract hash. No positive candidate build is claimed.

Total qualification wall time was also not instrumented. The current timing object therefore permits `qualification_wall_s:null` only with `qualification_timing_availability:"not_recorded"`, an actual `qualification_timing_source` reference, and explicit `qualification_timing_scope`. The root acceptance helper's short tool wall, a sum of selected checks, or a calendar interval is not substituted for total qualification compute time. The appendix shows "Not recorded" and the supplied scope. Prior contracts, schema and appendix sources are preserved under `report/source-snapshots/before-qualification-timing014-*`. This changes missing-data representation only; scientific qualification and chronology gates remain mandatory.

Actual FINAL generation start was not logged either. The protocol now keeps `FINAL_generation_started_utc:null` with `FINAL_generation_start_availability:"not_recorded"`, nonempty actual `FINAL_generation_chronology_evidence`, and an explicit `FINAL_generation_chronology_definition`. `FINAL_generation_gate_opened_utc` is separately the actual recorded permit timestamp, never a substitute for start. Every selected model freeze and fixed example predeclaration must precede that gate. Source/launch/custody evidence must bind both executed producers' guards that require the exact permit and all-model freeze before generating FINAL data. Root's separate scientific acceptance still verifies that chain. No start is inferred from completion minus wall time, file mtime, or permit time. Any persistence witness must be named as persistence only. Prior sources are retained under `before-FINAL-start-timing014-*`.

Preparation checks: AST/CLI source parsing and supplement-description CLI only; missing-input refusal and structural helper checks use no scientific fixture. No positive candidate build is claimed. Remaining dependency is the actual completed training audit, FINAL pixel recount, qualified actual replay and explicit full root supplement described above. Only `normalize014.py` and this document are owned by this bounded task; no other report or workstream file was edited.
