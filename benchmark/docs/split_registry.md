# Split And Lineage Registry

The registry assigns complete causal families before generation and preserves their ancestry,
partition and seed through generation, resume and consumer loading. This implements G2-17 /
CPA B3. Scientific acceptance is pending: Crystal Huang owns the catalogue and policy;
Yi-wei Liu reviews them. This PR establishes proposals and unresolved placeholders first,
as requested by Crystal (D-chuang-002). A merge does not itself close B3.

## Contents

- [Configuration](#configuration)
- [Initial 10k Campaign Proposal](#initial-10k-campaign-proposal)
- [Generation And Consumers](#generation-and-consumers)
- [Leakage Audits](#leakage-audits)
- [Evaluation And Roman Transfer](#evaluation-and-roman-transfer)
- [Reproduction](#reproduction)
- [Shared Reviewer Paths](#shared-reviewer-paths)
- [Evidence And Limitations](#evidence-and-limitations)
- [Acceptance Decisions](#acceptance-decisions)

## Configuration

[configs/split_registry.json](../configs/split_registry.json) is the single editable
configuration. Its sections have distinct responsibilities:

| Section | Purpose |
| --- | --- |
| catalogue | Four source-backed families that can be validated and compiled |
| policy | Proposed component allocation and acceptance reference |
| provenance | Eleven source pins, published scenario definitions and fault capabilities |
| proposals | Eight unresolved decisions and five non-executable scenario templates |
| campaign_proposal | Editable initial 10k nominal campaign, family budgets and unresolved physical inputs |

Only catalogue and policy compile into a registry. The proposals section and each scenario
template are explicitly non-executable; the compiler rejects an executable placeholder
section. The catalogue validator rejects placeholders supplied as families. Unknown
scientific identities remain unresolved, rather than invented eligible ancestry.

The proposed policy uses seed 50 and target weights 70% train / 15% validation / 15% final_hidden.
The allocation decision references that policy instead of duplicating its values.
Whole connected causal components are assigned together. Shared anomaly realizations,
damage histories, trajectories, environment realizations or capture sessions bind families;
sharing the base asset alone does not. Healthy/damaged controls, renderer pairs and adjacent
windows from the same causal experiment cannot cross partitions. Unknown provenance is
quarantined. Null anomaly/damage fields in the current nominal captures have explicit
nominal explanations; they do not license unknown ancestry in future damaged missions.

| Source | Current role | Demonstrated coverage |
| --- | --- | --- |
| generation-01 | final_hidden | 30 nominal independent views; routing proof, not confidential final evaluation data |
| generation-02 | train | 30 nominal independent views; upstream quality failure retained |
| B1 pilot 1 | quarantine | 1,000 retrospective frames |
| B1 pilot 2 | quarantine | 1,000 retrospective frames; correlated rerun of pilot 1 |

These four rows form three causal components. The two eligible captures yield train 1 /
validation 0 / final_hidden 1, not the target proportions. There are no enrolled fault,
temporal-mission, stress or Roman families. Capture-level trajectory/environment tokens
describe configured nominal captures, not measured flight histories or mission independence.

The pinned Group 1 snapshot is
/data/shared/assets/digital_twin/group1_handoff_20260925_r10/.
Its mission, inspector, label/zone, fault and material definitions support proposals for
nominal missions, degraded sensors, damaged targets, temporal faults and Roman transfer.
Publication does not enroll a family. In this snapshot mli_missing has an implemented
injector; sunshield tear and C3 micrometeoroid injectors are only specified. Attitude-estimate
bias, thrust underperformance and power deviation require Group 3 runtime episodes.
Actual profiles, realization identities, histories, captures and counts must be resolved
before adding catalogue rows.

Compile a revised catalogue against each prior registry using --previous. The preservation
guard refuses changes to an existing family's identity, ancestry, role or split seed.
A changed connected component requires an explicit reviewed migration. Do not cherry-pick family identities or seeds to obtain a desired partition. Original runs retain their original registry IDs; a combined proposal, changed acceptance reference or accepted policy creates a new digest, not permission to relabel existing outputs.

The split seed is derived from the policy seed, assigned role and family ID. A role migration changes the seed and requires rerendering. Evidence locators participate in the catalogue and registry digests, but not in role or seed allocation. The preservation guard permits a locator-only change when both old and new references pin the same SHA256, the new file exists and hashes to that digest, and every other family field is identical. Missing, corrupted or unpinned destinations are rejected. This updates the registry digest without changing the family ID, ancestry, role or seed; historical outputs keep their original registry binding.

Both capture evidence fields now point directly to sealed profiles under /data/groups/benchmark/records/split_registry_7787_jume5fiz/. Their content hashes match the original evidence. New catalogue rows should cite verified team-readable records paths from the start.

The locator migration passed job 7849: 151 tests and a compile against the preceding registry confirmed unchanged family IDs, roles, seeds, components and lineage. Verification and source snapshots are retained at /data/groups/benchmark/records/catalogue_paths_7849_cubg1z7a/.

Keep policy status proposed until the acceptance record identifies scope, configuration
hash, compiled registry ID, restrictions and reviewer decision. Production-mode generation
rejects proposed policies. The alignment's initial adjustment window was September 25;
later amendments must be dated and reviewed, never backdated.

## Initial 10k Campaign Proposal

The configuration now includes a concrete starting plan: **20 new nominal capture
families, each targeting 500 valid complete frames**. A frame includes its paired RT/PT
outputs; it is not counted twice. Historical pilots and the two existing smokes contribute
zero frames to this new 10,000-frame target.

This is an editable research proposal, not a demand to settle every future scenario now.
It uses the current nominal camera-view capability and proposes 1920x1080 paired rendering.
Temporal missions, faults, stress cases and Roman transfer remain separate extensions.
Twenty families and equal budgets are operational starting choices, not a statistical
power result. All splits use the same required-output and quality policy.

With the existing policy seed and the fixed sequential family IDs, the initial preview is:

| Preview role | Families | Target valid frames |
| --- | --- | --- |
| train | 12 | 6,000 |
| validation | 5 | 2,500 |
| final_hidden | 3 | 1,500 |
| Total | 20 | 10,000 |

The realized proposal is 60/25/15; policy weights remain the proposed 70/15/15 targets.
No IDs or seeds were searched to force those proportions. Multiple validation families
make development comparisons possible once their actual independence is established.

Generate the reviewable plan with the existing CLI:

~~~bash
python benchmark/src/validation/validate_split_registry.py campaign-plan \
  --settings benchmark/configs/split_registry.json \
  --output /path/to/new/campaign_preview.json
~~~

The preview includes every planned family, assumed component, proposed role, derived seed
and valid-frame budget, plus shared output assumptions and unresolved fields. It uses the
same component-allocation function as the real registry. It never manufactures asset
digests or physical ancestry and is rejected as an executable registry.

Edit campaign_proposal in the existing settings file for later iterations. A shared
planning_group co-locates related proposed families; missing partitions are reported, not
silently repaired. Scene/profile/quality hashes, actual capture/environment/trajectory
identities and acceptance references remain explicit placeholders. Planning groups assume
independence; a different ID or seed does not prove it.

To turn the plan into runs, resolve those physical inputs, add the planned IDs as real
catalogue rows while preserving published rows, and compile with the previous-registry
guards. Compare the actual component assignments with the preview: newly discovered
shared ancestry can change routing and requires a reviewed plan revision. Preserve the
original seed/IDs; do not relabel existing captures or search for desired allocations.
Freeze the applicable quality and repeatability decisions, and resolve final-set access
before confidential generation.

A 500-frame family budget is not a single-process requirement. Use existing checkpoint
resume/watchdog support, preserving family/config/seed across retries. Retain rejected
frames and replace only within the same family; measure yield and capacity before sizing
production. Allocation previews remain non-executable and production_ready=false until
the real catalogue and acceptance requirements are addressed.

Campaign-proposal validation passed job 7798: 138 tests, deterministic preview, and
byte-identical recompilation of the existing real registry with the preservation guard.
Metadata-only evidence and source snapshots: /data/groups/benchmark/records/campaign_proposal_7798_01su1zet/.
No new frames were generated and no production acceptance was recorded.

## Generation And Consumers

The reusable API is [src/generation/split_registry.py](../src/generation/split_registry.py):
build_registry, validate_registry, bind_config, check_binding, frame_lineage,
audit_lineage, export_run, load_consumer and validate_consumer. The two versioned
[registry](../interface/split_registry_v1.schema.json) and
[lineage record](../interface/split_lineage_record_v1.schema.json) schemas describe different
interfaces; they are not task-specific copies.

Preparation takes --split-registry and --split-family together. It binds the source asset,
physical generation profile and derived seed. Changed bindings cannot resume the same run.
Both viewport and annotator capture preserve identical frame/pair lineage. Completed runs export split_lineage.json plus record-ID-keyed splits.json. Record IDs include
run and frame identity to avoid basename collisions. The rich manifest binds every record
to both renderer images and the complete checkpoint artifact set; consumers verify hashes,
frame/pair lineage, required supervision and path containment before indexing.

Set B3_MANIFEST explicitly for the Factory perception loader. A nearby split_lineage.json without that opt-in fails with an actionable error; it is neither silently adopted nor bypassed through legacy splitting. Training maps train to train and
validation to val; final_hidden, Roman and quarantine records are refused. Only RGB pixels
are model inputs; segmentation supervision is separate. Metadata, labels and routing
identifiers must not become model features. Consult the G2-16 field-privilege register
before adding a feature. Legacy development hash splits remain outside B3 acceptance.
Existing B3_* environment controls remain compatible despite the purpose-based filenames.

For the smoke batch, B3_CAPTURE=annotator selects persistent capture; the default remains viewport. Registered frame shards use the existing run_frame_shards.sbatch launcher. After all shards finish, finalize_run.py verifies the bound run, checks all frame checkpoints, runs the validators and exports split_lineage.json and splits.json. Individual shards do not export partial membership. A nominal quality failure remains a failure in the manifest; a lineage-export rejection marks launch_result.json failed and propagates the error.

## Leakage Audits

The metadata audit checks parent closure, cycles, shared observations/realizations and
trajectory co-location. RT/PT images share a frame and realization; correlated rerenders
stay together even when image bytes differ.

The image audit decodes full-resolution RGB, then performs GPU mean pooling, global
centering, normalization and cosine screening. B3_DESCRIPTOR_SIDE defaults to 32 and
B3_NEAR_COSINE to 0.999. These are proposed candidate-screen settings, not calibrated
independence thresholds. Exact duplicates are reported separately; constant descriptors and
unresolved cross-split candidates require review. Known rerenders are positive controls,
not a false-positive calibration across independent missions. B3_FILENAME_PATTERN controls
the filename leakage screen.

Cache reuse requires matching input, settings (including filename pattern), source and output
identities. It rechecks every current image's size and SHA256. A mismatch fails rather than
overwriting evidence. Actual CLI controls cover unchanged reuse, changed filename policy,
fresh-policy evaluation, same-size image mutation, missing image, corrupted candidate and
duplicate files, and restored reuse. Controls modify private copies of real inputs.

## Evaluation And Roman Transfer

Final evaluation follows the published checkpoint freeze, separately from development.
Before locking the final set, record accepted registry/dataset versions, checkpoint hashes,
frozen preprocessing and thresholds, metric protocol, evaluator and access location.
Verify access from evaluator and developer accounts through the administrator workflow.
The development loader is an application guard, not operating-system confidentiality.
If one account acts as both developer and steward, document the procedural separation
and its limitation.

Run the frozen evaluation once per declared comparison; retain jobs, input hashes, metrics
and access decisions. Hidden labels/results cannot guide checkpoint selection or retuning.
Corrections require documented versioned addenda and justified reruns. Re-audit each release
and final freeze; an accepted label or merge cannot substitute for an actual access check.

Roman imagery/episodes never enter JWST training, validation or checkpoint selection.
Roman families route to roman_quarantine and are refused by the development consumer.
Permitted geometry can validate the scene pipeline and ontology without Roman performance
selection. Zero-shot evaluation uses a frozen JWST checkpoint. Any adaptation track is
separately named and evaluated on additional disjoint Roman episodes. No general bypass
flag exposes these roles to development. Record public-pretraining provenance; unknown
training corpora mean unknown contamination. This evidence work trains no model.

## Reproduction

Run from the personal checkout. Metadata compilation needs no GPU:

~~~bash
python benchmark/src/validation/validate_split_registry.py compile \
  --settings benchmark/configs/split_registry.json \
  --previous /path/to/prior/registry.json \
  --output /path/to/new/registry.json
~~~

Repeat --previous for multiple source registries. Other subcommands are inventory,
prepare-registry, collection, check, consumer, image-leakage and cache; --help gives
their arguments. The separate audit_split_images.py remains the reusable GPU audit.

[sbatch/split_registry_smoke.sbatch](../sbatch/split_registry_smoke.sbatch) prepares a nominal
profile, derives a proposed registry and executes the registered full-output smoke.
Set B3_ATTEMPT to a new permitted run root. Defaults remain 30 frames at 1920x1080 with
inherited renderer settings; record any changes.

[sbatch/split_registry_evidence.sbatch](../sbatch/split_registry_evidence.sbatch) compiles the
configuration, verifies sealed pilots, runs regression tests, compares GPU batches, exercises
leakage/cache/consumer controls and executes the
[B3 evidence notebook](../notebooks/b3_split_lineage_evidence.py).
Set B3_EVIDENCE_ROOT to a fresh collection containing generation-01 and generation-02 copies.
Use fresh output directories after changes; never mutate retained records.
Python environments, pilot locations, audit ladder, decoding workers and notebook stall
window are configurable. Notebook dependencies are in
[split_registry_evidence_requirements.txt](../notebooks/split_registry_evidence_requirements.txt).
The notebook is the task-specific execution report. The [retained proof set](notebooks/b3_split_lineage_evidence_full_1cd9c5/) contains the executed notebook, HTML, PDF and manifest; raw run evidence remains in records.

Review follow-up job 7822 passed all 138 tests and exercised explicit manifest selection against both retained captures: the actual development loader accepted 30 train frames, rejected the held-out family, and refused nearby manifests without explicit opt-in. Its receipts remain retained at /data/groups/benchmark/records/split_followups_7822_cj4roneh/.

After PRs #69 and #74 merged, integration job 7841 rendered a new pre-generation-bound 30-frame annotator smoke with two workers and four GPU slices. Job 7844 passed all 149 tests, finalized all 30 records and verified consumer rejection of the final_hidden family. Job 7846 confirmed that removing pair lineage makes finalization fail without emitting a split manifest, refreshed consumer receipts, screened the combined 90-record/180-image collection and executed the full-mode notebook with seed 50. There were zero cross-split similarity candidates at the proposed settings; this is screening evidence, not proof of independence. The earlier training capture's nominal quality failure remains unchanged.

The current notebook, HTML, standard nbconvert PDF and manifest are linked above; all 19 PDF pages were visually reviewed. Raw evidence, source snapshots and scheduler records are sealed at /data/groups/benchmark/records/split_shards_7846_h8gbpkyn/ (sealed_manifest.json SHA256 927822f371b1dd9dba39d4ce68074f375733b491a6602f37deab04a14c7b5d01). Earlier failed verification setups (7842 and 7845) are retained alongside the corrected successful runs. Historical pilot screening measurements retain their original job IDs. The extra smoke is integration evidence only; the proposed catalogue and production acceptance are unchanged.

### Shared Reviewer Paths

Use /data/groups/benchmark/records/split_shards_7846_h8gbpkyn/ to inspect the current evidence. Its directory and file ACLs grant the jwst and jwst-benchmark groups traversal and read access. Personal scratch directories are execution locations, not reviewer entry points.

The executed notebook preserves its original runtime paths. To open any file it reports under /data/scratch/chuang/benchmark/split-shards-h8gbpkyn/, use the identical relative path under /data/groups/benchmark/records/split_shards_7846_h8gbpkyn/. The sealed_manifest.json verifies the retained bytes against the execution copy. For example, the current notebook input receipt is /data/groups/benchmark/records/split_shards_7846_h8gbpkyn/notebook/notebook_inputs.json. Retention does not rewrite historical receipts or their embedded paths; copying a run for replay can require the existing relocation workflow.

The catalogue evidence fields and provenance.evidence_locators now both use shared retained profile paths. Historical registries retain their original locators; the content-verified preservation rule above allows the current settings to compile against those prior registries without changing assignments.

### Optional MLflow Summary

After validation and notebook export, the evidence job calls the existing
src/validation/log_run_to_mlflow.py with --split-evidence. It logs to
benchmark/split-registry: producing commit, settings/registry hashes, role counts,
audit metrics, preserved upstream quality failures and evidence location. Only a compact
summary is uploaded; raw captures and hidden labels remain in their existing locations.
The registry and retained receipts remain authoritative.

MLFLOW_ENABLED=0 disables tracking. HTTP tracking requires configured
MLFLOW_TRACKING_USERNAME/PASSWORD, either in the environment or the existing private
~/.mlflow_auth file. Missing credentials or an unavailable server produce a not_tracked
receipt; partial upload failures record failed plus the run ID when available.
No credential values are printed. The wrapper caps this optional step at
MLFLOW_LOG_TIMEOUT_SECONDS (default 60 seconds, then a five-second kill grace).
Failure or timeout leaves the already completed validation intact and prints a warning;
a killed process may leave no receipt.

initial/mlflow_receipt.json records tracking status and the summary. Reusing a successful
receipt skips a duplicate upload; different evidence requires a new receipt path.
An interrupted upload without a completed receipt may leave a partial MLflow run.
For post-hoc logging, supply --split-evidence, --settings (the matching snapshot),
--git-commit (the full producing commit), --job-id and --receipt (a new writable path).
Existing Factory run arguments and behavior are unchanged. Scientific acceptance is
always recorded as not_claimed.

The tracking addition passed job 7792: 134 regression tests and real MLflow SDK
logging/readback against private SQLite-backed storage, including duplicate-upload prevention
and an unreachable HTTP endpoint. Shell checks confirmed logger failure/timeout exits zero
while a prior validation failure still exits nonzero. Shared-service upload was not tested:
configured credentials were unavailable. Validation receipts are retained at
/data/groups/benchmark/records/split_tracking_7792_8cq3emot/. Initial job 7791 failed because a temporary test
launcher misspelled an environment variable; the corrected launcher passed.

## Evidence And Limitations

Retained original and cache-hardening evidence:
 /data/groups/benchmark/records/b3_split_lineage_7765_lpm67zpr/
(manifest SHA256 3ffe97f15f3196b82a03ff772a4f3773253385c36ee61bb43cd9826365813cac).
The original catalogue proposal is retained at
/data/groups/benchmark/records/b3_initial_catalogue_proposal_ikk2gwja/
(manifest SHA256 3d0cd7bf8df4c3470ffa47f474e0f08a3efde834ba8ff02348efb0af8c7a8a81).
Historical source snapshots and commands keep their original filenames.

Job 7765 passed 126 benchmark tests, screened all 4,000 historical pilot RGB images
(1,970 similarity candidates including 1,000 known repeated realizations; zero exact
duplicate groups), passed real consumer and deliberately leaked image controls, and passed
nine CLI cache controls. Every one of the 1,970 candidate pairs joins images of the same
realization (RT/PT of one frame, or the same frame in the two pilots); no pair joins
different realizations at the proposed threshold. The 60-record/120-image generated collection had zero cross-split
candidates at the proposed setting. An executed notebook and reviewed figures retain the
measurements, including the batch 8/16/32 comparison. Those observations do not establish
universal independence or production coverage.

The held-out smoke passed rendering, schema and nominal validation (job 7654).
The training smoke rendered 30 schema-valid frames (job 7676) but exited 1:
frame 0 RT nonblack fraction 0.00306664737654321 was below 0.005. Earlier mount and empty-buffer
failures remain in the original record. The threshold, pixels and failure are preserved.
Structural consumer proof does not accept these pixels as training data or satisfy B2.
PR #84's proposed quality policy for different pilots does not retroactively waive this
capture's gate; Chi Chun must disposition the applicable profile.

The consolidated command workflow passed job **7787** (COMPLETED 0): **129 tests**,
the full pilot batch ladder, both real consumer proofs, deliberately leaked image controls,
nine cache controls, generated collection audit, and notebook/HTML execution. All eleven
source pins and preservation against three original registries passed. No images were
rerendered. The notebook's two figures were visually reviewed.

Current consolidation evidence is retained at /data/groups/benchmark/records/split_registry_7787_jume5fiz/.
Its manifest records sizes, hashes and the mapping from the execution directory.
Older evidence remains immutable; earlier figures and command names describe those runs.

## Acceptance Decisions

Detailed proposals, decision owners, open questions and empty acceptance references live
once in the configuration's proposals section.

| Decision | Stakeholders | Gate |
| --- | --- | --- |
| Initial scope, allocation and coverage exclusions | Crystal + Yi-wei | Catalogue/policy acceptance and B3 closure decision |
| Mission/fault ancestry and stress representation | Crystal + Yi-wei; Arturo, Chi Chun, Group 1/3 for relevant inputs | Enrolling executable families; current three-weight allocator does not implement a separate stress role |
| Screening calibration and candidate disposition | Yi-wei + Crystal | Dataset-release audit acceptance |
| Steward, access location and restrictions | Crystal + Yi-wei; administrator for permissions | Final-set lock |
| Consumer handoff | Chloe, Arturo, designated Group 3 receiver | Receiving-owner acceptance |
| G2-01/G2-16 predecessor dispositions | Relevant owners/receivers; Crystal + Yi-wei | Dependency completion claim; A3b remains pending |
| Smoke image-quality disposition | Chi Chun | Quality-accepted training-data claim |

Resolve a scenario's scientific fields, add validated catalogue rows in a reviewed revision,
rerun preservation/audit guards, and record acceptance against exact hashes. Changing a
placeholder's status alone is insufficient. Neither a limited nominal scope nor broad
mission coverage is presumed. Full production data, model training and November evaluation
are later work; the reviewer must explicitly decide whether the initial scope satisfies B3.

Agent-log intake currently fails with KeyError: ended_pacific because the scope index has UTC
column names while intake expects Pacific names. Closed logs remain intact; administrator
compatibility repair is required before claiming a custodian receipt. A1 stays accepted;
no B1 repeatability criterion, operational sensor integration or downstream approval changes.
