# Factory source-relocation smoke evidence

Recorded 2026-09-19. **Launch, live ingestion and nominal validation passed** for
the copied Factory layout and a configured 30-frame nominal Group 1 sample.
This verifies execution after relocation; team promotion and receiver access
remain pending.

## Provenance

| Field | Recorded value |
|---|---|
| Source revision printed by the workstation | `d1c6eef0cfcdef165ef8b63885e75877bb85d138` |
| Executed-notebook evidence commit | `da0cd8b` |
| Job | `5595` (submitted from the terminal, as reported by Crystal) |
| Run | `run_20260919T171712Z_2ee8c0` |
| Container | `/data/shared/containers/isaac-sim-6.0.1.sqsh` |
| Host Python | `/data/shared/env/miniforge3/envs/jwst-dt/bin/python` |
| Prepared attempt | `/data/groups/benchmark/runs/integration/g2_04_1/a1_layout_smoke_01` |
| Run directory | `/data/groups/benchmark/runs/experiments/g2_04_1_group1_nominal_30_da244e0d1b37/runs/run_20260919T171712Z_2ee8c0` |
| Dataset | `dataset/` beneath that run directory |

The [executed pipeline walkthrough](../../notebooks/archive/pipeline_smoke/pipeline_walkthrough_job5595.ipynb)
contains the preparation, source verification and report checks. Its submission
cell printed the command; the job was then submitted separately from the terminal.

## Results and limits

| Check | Evidence |
|---|---|
| Preparation | Exit code 0; new `benchmark/src/generation/prepare_group1_shared_run.py` invoked |
| Adapter | 1,600 attributed meshes; zero unmatched/mismatched; 16 generated path rules |
| Declared but absent class | `inspector_body`; one of 17 declared classes, not present in the published hierarchy |
| Bundle source integrity | Notebook verified 38 files against `source_hashes.json` before submission |
| Launcher | `launch_result.json`: `pass` |
| Live ingestion | `ingestion_validation.json`: `pass` |
| Nominal artifacts | `nominal_validation.json`: `pass`; preparation requested 30 frames |
| Visual review | Displayed frame 0000 RT/PT and semantic mask: object placement appears consistent; mask populated; RGB has bright surfaces and dark regions |

All three JSON reports are under the run directory above. Bundle provenance is
in `provenance.json`, source hashes in `source_hashes.json`, and the terminal log
is `slurm-5595.out` under the prepared attempt.

The saved reports were independently retrieved over SSH on 2026-09-19.
The published [artifact integrity record](a1_layout_smoke_5595/artifact_integrity.json)
records source paths and SHA-256 hashes. The live-ingestion report confirms
**1,600 meshes and 5,127 binding checks**, with no issues, for this run.
The [dataset hash manifest](a1_layout_smoke_5595/dataset_hashes.json) inventories
**390 files / 145,009,892 bytes**. Hash calculation is not an additional
schema, appearance or production-acceptance test.

## Evidence storage

Full reports, resolved configuration, provenance and source manifests remain on
shared workstation storage. The roots are listed in the provenance table above:

| File | Location beneath the recorded root |
|---|---|
| `launch_result.json` | run directory |
| `ingestion_validation.json` | run directory |
| `nominal_validation.json` | run directory |
| `run_manifest.json` | run directory |
| `provenance.json` | prepared attempt |
| `source_hashes.json` | prepared attempt |
| `group1_smoke.yaml` | prepared attempt |

The repository retains this review summary and two audit manifests only:
artifact paths/checksums and the dataset file/hash inventory. These manifests
were created during the evidence audit, rather than emitted by the run, and
remain here so the only recorded copy is not lost. Full report/config copies
are omitted. Reading those originals requires shared workstation access;
relative repository links do not grant that access. The summary and retained manifests are self-contained in the merged tree;
retrieving the originals uses the recorded workstation paths, not branch history.

The provenance records a modified lighting notebook and an untracked config in
the older Factory directory at preparation time. This is not a clean-checkout
claim. The prepared bundle's source hashes, rather than the commit alone,
identify its copied code. The executed notebook records verifying those 38 files
before submission. Raw ingestion source/live snapshots and the dataset remain
at their original workstation locations for the saved-evidence recheck.

Nominal success does not establish appearance quality, full-output schema
acceptance, rejecting metadata fixtures, Group 3 consumption, reproducibility or
a production release. The visual review covers the displayed frame, not all 30.

## Remaining G2-15 handoff checks

- Published: the result summary, original artifact paths and integrity manifests are linked from the [G2-15 index](../recovery_ledger.md).
- Confirm a receiving teammate can read the merged source and shared run artifacts.
- Finalize MR scope and review the revision to be merged; promote the tested layout
  after acceptance. Both original Factory directories remain preserved.
