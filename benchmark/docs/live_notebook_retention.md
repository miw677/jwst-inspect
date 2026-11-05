# Live Notebook Retention & Review

We retain the files listed below at their existing paths under `/data/groups/benchmark/notebooks/`, including their checkpoint copies. They remain historical or unreviewed material, not approved active source or new G2-03 acceptance evidence. Do not delete, move, rename, overwrite or promote them until review is complete and their disposition is explicitly agreed.

## Contents

- [Publication Behavior](#publication-behavior)
- [Notebook Files](#notebook-files)
- [Checkpoint Files](#checkpoint-files)
- [Review Requirements](#review-requirements)

## Publication Behavior

Benchmark uses the source-entrance publication model. `/opt/jwst-gittemu/libexec/gitemu_publish_team.sh` selects `MODE=entrance` for Benchmark; `entrance()` in `gitemu_publish_source.py` updates the group's `source` symlink and `SOURCE_GENERATION.json`, leaving sibling directories alone. The live generation record identifies `gitemu-source-entrance-v1`, and the `notebooks` directory resolves independently of `source`.

The earlier PR warning that these files would be retired or overwritten was based on applying `jwst-publish-preflight`'s root-materialization assumptions to this source-entrance layout. That displacement prediction does not apply to the verified Benchmark publication path. Keep the files at their present paths; no publisher change, generated notebook commit or retirement approval is needed for this retention. Recheck this distinction before any future change to publication mode.

Git carries this review note, not copies of executed notebooks or checkpoint payloads. Retention does not authorize running from the shared tree. Develop and execute reviewed source from the personal clone using the applicable scheduled run path.

## Notebook Files

Paths in this section are relative to `/data/groups/benchmark/notebooks/`. Every review remains pending.

- [ ] **`Untitled.ipynb`:** empty scratch notebook; retain until its owner confirms disposition.
- [ ] **`factory_group1_integration_walkthrough.py`:** historical source differing from the Git archive by an older import path; retain without replacing the corrected Git version.
- [ ] **`factory_group1_integration_walkthrough.ipynb`:** historical execution with a missing `pxr` import; retain the failed-run record.
- [ ] **`factory_pipeline_walkthrough.py`:** byte-identical to the Git archive copy; review duplicate disposition without modifying either copy.
- [ ] **`factory_pipeline_walkthrough.ipynb`:** executed historical notebook whose cell sources match the archived Git notebook; retain outputs as historical evidence.
- [ ] **`semantic_freeze_alignment.md`:** historical note with an older source path than the Git documentation; retain for comparison.
- [ ] **`validate_factory.py`:** untracked historical validation source; review imports, schema assumptions and thresholds before considering any source adoption.
- [ ] **`validate_factory_v0.ipynb`:** executed historical schema validation with a saved passing summary; retain with its original scope and provenance.
- [ ] **`validate_factory_v1.ipynb`:** executed historical validation with a saved failing summary and permission errors; retain the failure evidence.
- [ ] **`fidelity_gap.ipynb`:** historical execution whose code cells match Git; its documentation contains an older source path. Retain the live copy without replacing current Git source.

## Checkpoint Files

Paths in this section are relative to `/data/groups/benchmark/notebooks/.ipynb_checkpoints/`. Checkpoint filenames alone do not establish that a copy is redundant.

- [ ] **`Untitled-checkpoint.ipynb`:** empty checkpoint; retain pending owner review.
- [ ] **`factory_group1_integration_walkthrough-checkpoint.ipynb`:** same cell sources as the live notebook, without its failed execution output.
- [ ] **`factory_group1_integration_walkthrough-checkpoint.py`:** byte-identical to the live script; review as a duplicate.
- [ ] **`factory_pipeline_walkthrough-checkpoint.ipynb`:** distinct historical version with a job-launching path and saved outputs; do not activate automatically.
- [ ] **`factory_pipeline_walkthrough-checkpoint.py`:** distinct historical source with the older job-launching path; review scheduler and path assumptions before reuse.
- [ ] **`fidelity_gap-checkpoint.ipynb`:** same cell sources as the live fidelity notebook; review output and metadata differences before deduplication.
- [ ] **`semantic_freeze_alignment-checkpoint.md`:** byte-identical to the live historical note; review as a duplicate.
- [ ] **`validate_factory-checkpoint.py`:** byte-identical to the live validation script; review as a duplicate.
- [ ] **`validate_factory_v0-checkpoint.ipynb`:** historical variant using a different manifest path; retain separately until reviewed.
- [ ] **`validate_factory_v1-checkpoint.ipynb`:** historical variant with different manifest and validation thresholds; retain separately until reviewed.

## Review Requirements

- [ ] **Ownership:** identify the relevant author or custodian with Crystal (`chuang`) and Chloe (`cseo`); filesystem ownership alone is not authorship.
- [ ] **Source:** compare unique scripts and notebook cell sources against current Git paths, imports, contracts and scheduler rules before proposing a separate source change.
- [ ] **Evidence:** identify input manifests, run identities and execution context before treating historical outputs as supporting evidence for a current claim.
- [ ] **Disposition:** record an explicit decision for each file. Until then, preserve its existing path and bytes, including duplicate, empty and failed-run copies.
- [ ] **Acceptance:** keep this historical-file review separate from the provisional G2-03 quality policy and its required reassessment at v2 handover, after additions or changes, or on other-group comments.
