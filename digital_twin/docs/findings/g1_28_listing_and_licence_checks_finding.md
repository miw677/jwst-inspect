# G1-28 Listing And Licence Checks Finding

For G1-28 we extended the provenance check, which GATE-09 runs on every staged release through the named checks, with two rows the card's acceptance asks for: every distributed file listed once in the manifest at a path inside the package, and no licence left unknown or shipped as something other than what the release provenance declares. We ran both on the published JWST v2 and Roman v4, once more with the setting the release clearance will use, and against one injected defect of each refused kind on a copy of JWST v2.

## Contents

- [1. Answer](#1-answer)
- [2. What Changed](#2-what-changed)
- [3. The Run](#3-the-run)
- [4. Results](#4-results)
- [5. What It Means For The Source Review](#5-what-it-means-for-the-source-review)
- [6. Limits](#6-limits)
- [7. Evidence](#7-evidence)

## 1. Answer

Both current releases list every file they ship exactly once and disclose their one open licence, so both pass the two new rows and the named checks stay green. The open licence is the same in both: every file derived from the measured lighting corpus, `env_lighting`, carries "pending license review", 455 of 456 files in JWST v2 and 452 of 453 in Roman v4. With the release-clearance setting that refuses pending licences, both releases fail on exactly that and nothing else. The October 23 source review is what has to dispose of `env_lighting` before the November 6 clearance can pass.

## 2. What Changed

- **`manifest_lists_each_file_once`:** a new row of `src/programs/provenance_check.py`. It fails on a path listed more than once, a listed path that is absolute or climbs out of the package, a listed file that is not shipped, and a shipped file that is not listed. The manifest itself and the publication's own records are the only files not listed (`DT_GATE_UNLISTED_FILES`).
- **`licences_are_disposed`:** a new row. It fails on a licence that names no licence (`DT_GATE_LICENCE_PLACEHOLDERS`: unknown, TBD and similar), on a derived file whose licence differs from what its role's rule in the target's `release_provenance.yaml` produces, on an upstream marked pending that the provenance does not list in `license_review_owed_for`, and, when `DT_GATE_ALLOW_PENDING_LICENCE=0`, on any file still pending. The default allows pending licences, because the plan schedules their review before the final release.
- **Named checks:** `src/programs/named_checks.py` passes the target's `release_provenance.yaml` from the root it reads, which in the release gate is the run's own source tree, so the licence row compares the candidate with the provenance it was built from.
- **Tests:** `tests/test_provenance_check.py` adds a fixture for each refusal on the published JWST v2 manifest (duplicate, unshipped, unlisted, escaping, placeholder, an upstream under review shipped as public domain, an undisclosed pending upstream, a role without a rule, the clearance setting); `tests/test_named_checks.py` checks the comparison reaches the named checks.

## 3. The Run

- **Run of record:** job 25902 on the `cpu` partition, 35 s, at commit `d85dbd63` with a clean tree, after the merge of `main`, as experiment `listing_licence_checks_v1` of the `reuse_reproduction` study under its protocol, with `sbatch/run_g1_28_listing_licence_checks.sbatch`. The checks read CSV, JSON and YAML, walk the package tree, copy one package and read USD layer metadata; nothing renders or computes on images, meshes or tensors.
- **First run:** job 24496, 41 s, at commit `92698ec8` before the merge, without the controls; it measured the same counts.
- **Named checks:** `programs.named_checks` exactly as GATE-09 calls it, on the published version directories, with the gate's default frame graph (`frame_reference/versions/v1`) and anomaly set (`jwst_anomaly_scenes/versions/v1`, the set JWST v2 was built with; Roman has none).
- **Provenance check alone:** on both releases with `--provenance` naming the target's `release_provenance.yaml`, then again with `DT_GATE_ALLOW_PENDING_LICENCE=0`.
- **Controls:** `tools/g1_28_listing_controls.py` copies JWST v2 into the attempt, picks four derived rows with the project seed, injects a duplicated row, a row whose path leaves the package, a deleted listed file, a shipped file not listed, a public-domain statement on a file whose upstream is under review and a placeholder licence, judges the copy with the function the gate calls, and passes only when each defect is named by the row that must refuse it.

## 4. Results

- **JWST v2:** named checks green, 5 of 5. Listing: 456 shipped, 456 listed, none duplicated, escaping, missing or unlisted. Licences: 456 statements, no placeholder, none differing from the declaration, none undisclosed, 455 carrying "pending license review" for `env_lighting`.
- **Roman v4:** named checks green, 4 of 5 with fault truth not judged (no anomaly set). Listing: 453 shipped and listed, nothing duplicated, escaping, missing or unlisted. Licences: 453 statements, 452 pending for `env_lighting`, nothing else.
- **Release-clearance setting:** both fail `licences_are_disposed` and nothing else, on 455 and 452 files pending for `env_lighting`; the provenance check exits 1 on each.
- **The one file per release not pending** is `REPRODUCE.json`, which staging writes rather than derives; its licence is "project documentation, no upstream licence".
- **Controls:** all six injected defects named. The listing row on the copy measured 456 shipped, 457 listed, 1 duplicated, 1 escaping, 1 missing and 1 unlisted; the licence row 1 placeholder and 2 differing, since the placeholder also differs from the declaration. Each refusal the unit fixtures exercise therefore also fires on a real release.

## 5. What It Means For The Source Review

- **The open item is one upstream:** `env_lighting`, whose three sources the release provenance names: NASA SVS Deep Star Maps 2020, the TSIS-1 Hybrid Solar Reference Spectrum via LASP LISIRD, and refractiveindex.info optical constants for gold, aluminium and silicon. The data plan states no licence for them (section 8).
- **What the review has to produce:** a licence per source in `plans/data_plan.md` and in both targets' `release_provenance.yaml`, or a lawful acquisition recipe where redistribution is not allowed, as G1-28's work statement requires.
- **What follows:** once the provenance names a licence, the published v2 and v4 manifests no longer match it and the licence row reports them as differing, so each target needs a new release version built from the updated provenance before the clearance. Setting `DT_GATE_ALLOW_PENDING_LICENCE=0` in the gate at the November 6 clearance then refuses any release still pending.

## 6. Limits

- **The release gate itself was not re-run.** GATE-09 reads the named checks' verdict, and the run exercised the named checks through the entry the gate calls, on the published releases the gate staged; a full gate run needs a candidate chain on the team card.
- **Licence correctness is not judged.** The row compares the manifest with the declared provenance and refuses placeholders and silent substitutions; whether a declared licence is right is the source review's call.
- **Earlier releases:** JWST v1.1 and Roman v0.2 pass both new rows and still fail only `paths_are_declared`, as before.

## 7. Evidence

- **Run of record:** `records/runs/reuse_reproduction/listing_licence_checks_v1__20261025T040715Z__apmc5__275af1`, seal manifest `a0277477cbce0c30`: `outputs/reports/named_jwst.json`, `named_roman.json`, `provenance_jwst.json`, `provenance_roman.json`, `clearance_jwst.json`, `clearance_roman.json`, `controls_jwst.json`, `exit_codes.csv`, `sacct_25902.psv`, and a log per step under `logs/`.
- **First run:** `records/runs/reuse_reproduction/snapshots_2026-10-20/g1_28_checks_job24496`, seal manifest `867f19107cfd9a40`.
- **Scheduler:** `sacct -j 25902` (COMPLETED, 00:00:35, `cpu`) and `sacct -j 24496` (COMPLETED, 00:00:41, `cpu`).
- **Protocol and experiment:** `research/studies/reuse_reproduction/protocols/listing_licence_checks_v1.md` and `experiments/listing_licence_checks_v1.yaml`.
- **Releases judged:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2` and `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4`.
- **Declarations:** `config/targets/jwst/release_provenance.yaml` and `config/targets/roman/release_provenance.yaml`, both `license_review_status: pending`, owed for `env_lighting`.
