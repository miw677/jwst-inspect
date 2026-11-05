# G2-15: Factory source layout migration

Status: workstation nominal smoke passed for job **5595** on 2026-09-19;
receiver access, MR scope review and team promotion remain pending.
See the [recorded evidence](../evidence/a1_layout_smoke_5595.md).

The published [G2-15 recovery index](../recovery_ledger.md) consolidates the evidence,
legacy-task inventory, source map and remaining owner actions. The purpose/run
output change is a separate follow-up branch and is not certified by job 5595.

## Source map

| Original | Candidate | Treatment |
|---|---|---|
| `factory-advanced-engineering-baseline/factory/` | `benchmark/src/generation/factory/` | Exact Python copies; same Factory implementation |
| Factory `scripts/generate_dataset.py`, `scripts/run_shared_job.py` | `benchmark/src/generation/` | Paths adapted for the new bundle |
| `benchmark/notebooks/prepare_group1_shared_run.py` | `benchmark/src/generation/prepare_group1_shared_run.py` | Copies only the new layout into a run bundle |
| Semantic/camera adapters in `benchmark/src/` | `benchmark/src/generation/` | Interface lookup depth adjusted |
| Perception baseline, metrics, fidelity evaluator in `benchmark/src/` | `benchmark/src/perception/` | Interface lookup depth adjusted where needed |
| Validators, comparison, telemetry and metric/label tests in `benchmark/src/` | `benchmark/src/validation/` | Test imports adjusted where needed |
| Factory config | `benchmark/configs/jwst_advanced_engineering.yaml` | Shared checkout default replaces private home path; preparation overrides it |
| Factory shared-review launcher | `benchmark/sbatch/group1_review.sbatch` | New launcher targets the copied bundle; existing jobs have utility paths updated |

The [copy manifest](../../qa/layout_copy_manifest.json) records each source and
destination SHA-256 at migration time. Flat `benchmark/src/` files are moved,
with their original hashes checked against the recorded Git revision. The two
original Factory directories remain intact. Run
`python benchmark/qa/check_layout.py` before reviewing the copy. If code changes,
review the difference and update the record; do not silently overwrite changes
in either directory.

## Entry points and preserved evidence

- Candidate execution: [pipeline walkthrough](../../notebooks/pipeline_walkthrough.ipynb).
- Existing verified workflow: [workflow selector](../../notebooks/G2_04_1_README.md).
- Existing results: [integration report](../semantic_integration.md) and
  [30-frame data card](../../interface/data_card_group1_nominal_30.md).
- Existing reports and executed notebook outputs are preserved; superseded notebooks are indexed in the archive. They refer to their
  original source revisions and have not been rerun by copying them.
- The older `benchmark/src/generation/legacy/replicator_generate.py` remains historical. It is not
  the generator behind the copied advanced Factory.

## Promotion gates

1. Verify copy hashes, imports, interface paths, bundle preparation and local
   validation tests. Inspect the diff for unintended behavior changes.
2. On the workstation, prepare a new nominal 30-frame bundle using the new
   walkthrough. Check that the source manifest points only to the candidate tree.
3. Submit the copied `group1_review.sbatch` launcher. Record the source revision,
   container, job ID, bundle and run location, ingestion result, nominal validation
   result, output hashes and sample views. A failed smoke keeps promotion pending.
4. Confirm a receiving teammate can read the relevant source and shared outputs.
5. Review and merge the tested revision; then designate this layout as canonical
   in the Group 2 entry point and G2-15 recovery ledger. Keep the original Factory as
   a historical snapshot. New development should follow the promoted tree.

These gates verify source relocation within G2-15. Full schema and rejecting-record
validation belong to G2-01/02, measurement contracts to G2-16, and dataset/release
acceptance to G2-04/14. Record those remaining tests in the
[G2-15 recovery ledger](../recovery_ledger.md) with their owners; relocation alone
does not complete G2-15.

## Workstation and release locations

The proposed shared checkout is `/data/groups/benchmark/jwst_inspect`, on `main`
after merge. Test unmerged code from a separate checkout and record the revision;
do not switch the shared main checkout to the review branch.

Development bundles and datasets stay under `/data/groups/benchmark/runs/`.
No checkout, dataset, or historical directory has been moved by this migration.
Creating `/data/groups/benchmark/archive/` and retiring old workstation files
requires a separately verified inventory and restore check.

`/data/shared/datasets/<version>/` is the later release location. A frozen data
card, dataset manifest, fixed-seed sample and walkthrough belong there when the
release is accepted; this source reorganization does not publish a dataset.
